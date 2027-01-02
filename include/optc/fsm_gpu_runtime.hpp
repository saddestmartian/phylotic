#pragma once
// Track D5 Shared Runtime Helper for TVD=0 JSON Schema FSM GPU Masking (`fsm_gpu_runtime.hpp`)
// Pure C++20 + `<cuda_runtime.h>` (ZERO `<<<>>>` kernel launches — safe to include from MSVC `.cpp` runners!).
//
// Guarantees:
//   - 0 bytes VRAM & 0 CPU allocations on runners that never serve a `response_format` request.
//   - Immutable `VocabIndex` built lazily ONCE per runner (~15 ms once, ~0.00 ms per subsequent request).
//   - Single canonical thinking/channel prefix configuration across Qwen4, Flash-Next, Nano, and Muse.

#include "json_schema_fsm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace optc {

class FsmVocabCache {
public:
    JsonSchemaFsm::SharedVocabIndex get_or_build(
        const ITokenizer& tok,
        const std::vector<int32_t>* runner_eos_ids = nullptr)
    {
        std::lock_guard<std::mutex> lk(mu_);
        const bool eos_same =
            (runner_eos_ids == nullptr || runner_eos_ids->empty())
                ? eos_ids_.empty()
                : (eos_ids_ == *runner_eos_ids);
        if (tok_ptr_ == &tok && idx_ && idx_->vocab_size == tok.vocab_size() && eos_same) {
            return idx_;
        }
        tok_ptr_ = &tok;
        if (runner_eos_ids != nullptr && !runner_eos_ids->empty()) {
            eos_ids_ = *runner_eos_ids;
        } else {
            eos_ids_.clear();
        }
        idx_ = JsonSchemaFsm::build_vocab_index(tok, runner_eos_ids);
        return idx_;
    }

    void reset() {
        std::lock_guard<std::mutex> lk(mu_);
        tok_ptr_ = nullptr;
        eos_ids_.clear();
        idx_.reset();
    }

private:
    std::mutex mu_;
    const ITokenizer* tok_ptr_ = nullptr;
    std::vector<int32_t> eos_ids_;
    JsonSchemaFsm::SharedVocabIndex idx_;
};

// Creates and configures a `JsonSchemaFsm` for the given runner family, chat template mode, and tokenizer.
inline std::unique_ptr<JsonSchemaFsm> create_configured_fsm(
    const ResponseFormatSpec& spec,
    const ITokenizer& tok,
    FsmVocabCache& vcache,
    const char* arch_family,
    bool enable_thinking,
    bool use_raw_prompt,
    std::string* err_out = nullptr,
    const std::vector<int32_t>* runner_eos_ids = nullptr)
{
    if (!spec.active()) return nullptr;
    auto fsm = JsonSchemaFsm::compile(spec, nullptr, err_out);
    if (!fsm) return nullptr;
    fsm->bind_vocab_index(tok, vcache.get_or_build(tok, runner_eos_ids));

    if (!use_raw_prompt && enable_thinking && arch_family != nullptr) {
        const std::string_view fam(arch_family);
        if (fam == "qwen4_exp" || fam == "flash_next_exl3" || fam == "minimax_m2" || fam == "afmoe") {
            // Qwen4 / MiniMax-M2 chat templates pre-open `<think>\n` when enable_thinking == true.
            fsm->allow_thinking_prefix("</think>");
        } else if (fam == "nemochonk_latent_moe") {
            // MistralChatTemplate ends at `[/INST]` without pre-opening `[THINK]`: allow OPTIONAL `[THINK]...[/THINK]`.
            const int32_t open_tid = tok.token_to_id("[THINK]");
            if (open_tid >= 0) {
                fsm->allow_optional_thinking_token(open_tid, "[/THINK]");
            }
        } else if (fam == "dense_hybrid") {
            // MuseChatTemplate ends at `<|start|>assistant`; allow channel reasoning until `to=user<|message|>`.
            if (tok.token_to_id("<|message|>") >= 0) {
                fsm->allow_thinking_prefix("to=user<|message|>");
            }
        }
    }
    return fsm;
}

// Lazily allocated pinned-host + device bitmask buffer for single-row and batched [T, ceil(V/32)] masking.
// Allocates ZERO bytes until the first active `response_format` request arrives.
class FsmGpuMaskBuffer {
public:
    FsmGpuMaskBuffer() = default;
    ~FsmGpuMaskBuffer() { release(); }

    FsmGpuMaskBuffer(const FsmGpuMaskBuffer&) = delete;
    FsmGpuMaskBuffer& operator=(const FsmGpuMaskBuffer&) = delete;

    void release() noexcept {
        if (d_mask_) {
            (void)cudaFree(d_mask_);
            d_mask_ = nullptr;
        }
        if (d_active_) {
            (void)cudaFree(d_active_);
            d_active_ = nullptr;
        }
        if (h_mask_) {
            (void)cudaFreeHost(h_mask_);
            h_mask_ = nullptr;
        }
        if (h_active_) {
            (void)cudaFreeHost(h_active_);
            h_active_ = nullptr;
        }
        cap_rows_ = 0;
        cap_words_per_row_ = 0;
    }

    // Computes the allowed-token bitmask for a single FSM and uploads it asynchronously to GPU on `stream`.
    // Fails closed (throws `std::runtime_error`) if the FSM is dead/unsatisfiable (0 allowed tokens) or CUDA upload fails,
    // guaranteeing TVD=0 (never silently falls back to unconstrained sampling).
    const uint32_t* upload_single(JsonSchemaFsm& fsm, int vocab_size, cudaStream_t stream) {
        if (vocab_size <= 0) {
            throw std::runtime_error("FsmGpuMaskBuffer::upload_single: invalid vocab_size");
        }
        if (fsm.is_dead() || fsm.is_finished()) {
            throw std::runtime_error("FsmGpuMaskBuffer::upload_single: FSM is dead or already finished");
        }
        const size_t n_words = (static_cast<size_t>(vocab_size) + 31u) / 32u;
        if (!ensure_capacity(1u, n_words)) {
            throw std::runtime_error("FsmGpuMaskBuffer::upload_single: GPU/pinned mask allocation failed");
        }

        const size_t allowed = fsm.compute_allowed_mask(tmp_mask_);
        if (allowed == 0u || tmp_mask_.empty()) {
            throw std::runtime_error("FsmGpuMaskBuffer::upload_single: FSM has 0 allowed tokens (unsatisfiable schema)");
        }

        const size_t copy_words = (std::min)(n_words, tmp_mask_.size());
        std::memcpy(h_mask_, tmp_mask_.data(), copy_words * sizeof(uint32_t));
        if (copy_words < n_words) {
            std::memset(h_mask_ + copy_words, 0, (n_words - copy_words) * sizeof(uint32_t));
        }
        const cudaError_t err = cudaMemcpyAsync(d_mask_, h_mask_, n_words * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("FsmGpuMaskBuffer::upload_single: cudaMemcpyAsync failed: ") + cudaGetErrorString(err));
        }
        return d_mask_;
    }

    struct BatchUpload {
        const uint32_t* d_masks  = nullptr;
        const uint8_t*  d_active = nullptr;
        size_t          mask_row_stride = 0;
        int             n_active_rows   = 0;
    };

    // Computes and uploads batched bitmasks for `row_fsms.size()` emission rows.
    // Rows with `row_fsms[r] == nullptr` have `d_active[r] = 0` (untouched by GPU kernel).
    // Fails closed (throws `std::runtime_error`) if any non-null FSM is dead/unsatisfiable or CUDA upload fails.
    BatchUpload upload_batch(
        const std::vector<JsonSchemaFsm*>& row_fsms,
        int vocab_size,
        cudaStream_t stream)
    {
        BatchUpload res;
        if (row_fsms.empty() || vocab_size <= 0) return res;
        const size_t n_rows = row_fsms.size();
        const size_t n_words = (static_cast<size_t>(vocab_size) + 31u) / 32u;

        int any_active = 0;
        for (JsonSchemaFsm* f : row_fsms) {
            if (f != nullptr) {
                if (f->is_dead() || f->is_finished()) {
                    throw std::runtime_error("FsmGpuMaskBuffer::upload_batch: active slot FSM is dead or already finished");
                }
                ++any_active;
            }
        }
        if (any_active == 0) return res;
        if (!ensure_capacity(n_rows, n_words)) {
            throw std::runtime_error("FsmGpuMaskBuffer::upload_batch: GPU/pinned mask allocation failed");
        }

        int actual_active = 0;
        for (size_t r = 0; r < n_rows; ++r) {
            JsonSchemaFsm* f = row_fsms[r];
            if (f == nullptr) {
                h_active_[r] = 0u;
                continue;
            }
            const size_t allowed = f->compute_allowed_mask(tmp_mask_);
            if (allowed == 0u || tmp_mask_.empty()) {
                throw std::runtime_error("FsmGpuMaskBuffer::upload_batch: active slot FSM has 0 allowed tokens (unsatisfiable schema)");
            }
            uint32_t* dst = h_mask_ + r * n_words;
            const size_t copy_words = (std::min)(n_words, tmp_mask_.size());
            std::memcpy(dst, tmp_mask_.data(), copy_words * sizeof(uint32_t));
            if (copy_words < n_words) {
                std::memset(dst + copy_words, 0, (n_words - copy_words) * sizeof(uint32_t));
            }
            h_active_[r] = 1u;
            ++actual_active;
        }
        if (actual_active == 0) return res;

        const size_t total_mask_bytes = n_rows * n_words * sizeof(uint32_t);
        const cudaError_t err1 = cudaMemcpyAsync(d_mask_, h_mask_, total_mask_bytes, cudaMemcpyHostToDevice, stream);
        if (err1 != cudaSuccess) {
            throw std::runtime_error(std::string("FsmGpuMaskBuffer::upload_batch: mask H2D failed: ") + cudaGetErrorString(err1));
        }
        const cudaError_t err2 = cudaMemcpyAsync(d_active_, h_active_, n_rows * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);
        if (err2 != cudaSuccess) {
            // Drain the first in-flight H2D DMA before throwing so `h_mask_` is never overwritten while read by GPU.
            (void)cudaStreamSynchronize(stream);
            throw std::runtime_error(std::string("FsmGpuMaskBuffer::upload_batch: active H2D failed: ") + cudaGetErrorString(err2));
        }

        res.d_masks = d_mask_;
        res.d_active = d_active_;
        res.mask_row_stride = n_words;
        res.n_active_rows = actual_active;
        return res;
    }

    // Computes and uploads batched bitmasks for speculative verification FSM snapshots
    // `[S_0, S_1, ..., S_{T-1}]` on `stream`. Fails closed (throws `std::runtime_error`)
    // if `row_states.size() != expected_rows` (when `expected_rows > 0`), if row 0 is
    // finished/dead, or if any non-finished row is dead or has 0 allowed tokens.
    // Only rows with `r > 0 && st.finished_eos` (immediately following a speculated EOS)
    // are marked inactive (`d_active[r] = 0`).
    // Reuses `base_fsm`'s shared VocabIndex and O(1) MaskLruCache without mutating `base_fsm`.
    BatchUpload upload_spec_snapshots(
        const JsonSchemaFsm& base_fsm,
        const std::vector<JsonFsmSnapshot>& row_states,
        int vocab_size,
        cudaStream_t stream,
        size_t expected_rows = 0u)
    {
        BatchUpload res;
        if (expected_rows > 0u && row_states.size() != expected_rows) {
            throw std::runtime_error("FsmGpuMaskBuffer::upload_spec_snapshots: row_states size mismatch");
        }
        if (row_states.empty() || vocab_size <= 0) {
            throw std::runtime_error("FsmGpuMaskBuffer::upload_spec_snapshots: empty row_states or invalid vocab_size");
        }
        const size_t n_rows = row_states.size();
        const size_t n_words = (static_cast<size_t>(vocab_size) + 31u) / 32u;
        if (row_states[0].dead || row_states[0].finished_eos) {
            throw std::runtime_error("FsmGpuMaskBuffer::upload_spec_snapshots: row 0 FSM is dead or already finished");
        }
        if (!ensure_capacity(n_rows, n_words)) {
            throw std::runtime_error("FsmGpuMaskBuffer::upload_spec_snapshots: GPU/pinned mask allocation failed");
        }

        int actual_active = 0;
        for (size_t r = 0; r < n_rows; ++r) {
            const JsonFsmSnapshot& st = row_states[r];
            if (st.dead) {
                throw std::runtime_error("FsmGpuMaskBuffer::upload_spec_snapshots: speculative row FSM is dead");
            }
            if (st.finished_eos) {
                if (r == 0u) {
                    throw std::runtime_error("FsmGpuMaskBuffer::upload_spec_snapshots: row 0 FSM already finished");
                }
                h_active_[r] = 0u;
                continue;
            }
            const size_t allowed = base_fsm.compute_allowed_mask_for_snapshot(st, tmp_mask_);
            if (allowed == 0u || tmp_mask_.empty()) {
                throw std::runtime_error("FsmGpuMaskBuffer::upload_spec_snapshots: active speculative row has 0 allowed tokens");
            }
            uint32_t* dst = h_mask_ + r * n_words;
            const size_t copy_words = (std::min)(n_words, tmp_mask_.size());
            std::memcpy(dst, tmp_mask_.data(), copy_words * sizeof(uint32_t));
            if (copy_words < n_words) {
                std::memset(dst + copy_words, 0, (n_words - copy_words) * sizeof(uint32_t));
            }
            h_active_[r] = 1u;
            ++actual_active;
        }
        if (actual_active == 0) {
            throw std::runtime_error("FsmGpuMaskBuffer::upload_spec_snapshots: no active rows");
        }

        const size_t total_mask_bytes = n_rows * n_words * sizeof(uint32_t);
        const cudaError_t err1 = cudaMemcpyAsync(d_mask_, h_mask_, total_mask_bytes, cudaMemcpyHostToDevice, stream);
        if (err1 != cudaSuccess) {
            throw std::runtime_error(std::string("FsmGpuMaskBuffer::upload_spec_snapshots: mask H2D failed: ") + cudaGetErrorString(err1));
        }
        const cudaError_t err2 = cudaMemcpyAsync(d_active_, h_active_, n_rows * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);
        if (err2 != cudaSuccess) {
            (void)cudaStreamSynchronize(stream);
            throw std::runtime_error(std::string("FsmGpuMaskBuffer::upload_spec_snapshots: active H2D failed: ") + cudaGetErrorString(err2));
        }

        res.d_masks = d_mask_;
        res.d_active = d_active_;
        res.mask_row_stride = n_words;
        res.n_active_rows = actual_active;
        return res;
    }

    struct BatchSpecRowMaskEntry {
        const JsonSchemaFsm*   fsm                     = nullptr; // nullptr => unconstrained row (`d_active = 0`)
        const JsonFsmSnapshot* snapshot                = nullptr; // non-null => mask this snapshot; null => `fsm->snapshot()`
        bool                   allow_finished_inactive = false;   // true ONLY for speculated rows `j > 0` after EOS
    };

    // Batched grammar-collapsed speculation: computes and uploads per-row bitmasks for a mixed
    // batch of speculative FSM slots and unconstrained slots (`rows[r].fsm == nullptr` -> `d_active[r] = 0`).
    // Returns empty `BatchUpload` (0 bytes allocated) if every row has `fsm == nullptr`.
    // Fails closed (throws `std::runtime_error`) if any FSM row is dead, finished when not allowed,
    // has 0 allowed tokens, or if CUDA upload fails.
    BatchUpload upload_batch_spec_rows(
        const std::vector<BatchSpecRowMaskEntry>& rows,
        int vocab_size,
        cudaStream_t stream)
    {
        BatchUpload res;
        if (rows.empty() || vocab_size <= 0) return res;
        const size_t n_rows = rows.size();
        const size_t n_words = (static_cast<size_t>(vocab_size) + 31u) / 32u;

        // Resolve/cache each active row snapshot once (avoids cloning `e.fsm->snapshot()` twice per row).
        std::vector<JsonFsmSnapshot> cached_snaps(n_rows);
        std::vector<uint8_t>         row_has_active_fsm(n_rows, 0u);
        int any_fsm_row = 0;
        for (size_t r = 0; r < n_rows; ++r) {
            const auto& e = rows[r];
            if (e.fsm == nullptr) continue;
            const JsonFsmSnapshot& st = (e.snapshot != nullptr)
                ? *e.snapshot
                : (cached_snaps[r] = e.fsm->snapshot());
            if (st.dead) {
                throw std::runtime_error("FsmGpuMaskBuffer::upload_batch_spec_rows: active FSM row is dead");
            }
            if (st.finished_eos && !e.allow_finished_inactive) {
                throw std::runtime_error("FsmGpuMaskBuffer::upload_batch_spec_rows: anchor FSM row already finished");
            }
            if (!st.finished_eos) {
                row_has_active_fsm[r] = 1u;
                ++any_fsm_row;
            }
        }
        if (any_fsm_row == 0) return res;
        if (!ensure_capacity(n_rows, n_words)) {
            throw std::runtime_error("FsmGpuMaskBuffer::upload_batch_spec_rows: GPU/pinned mask allocation failed");
        }

        int actual_active = 0;
        for (size_t r = 0; r < n_rows; ++r) {
            if (!row_has_active_fsm[r]) {
                h_active_[r] = 0u;
                continue;
            }
            const auto& e = rows[r];
            const JsonFsmSnapshot& st = (e.snapshot != nullptr) ? *e.snapshot : cached_snaps[r];
            const size_t allowed = e.fsm->compute_allowed_mask_for_snapshot(st, tmp_mask_);
            if (allowed == 0u || tmp_mask_.empty()) {
                throw std::runtime_error("FsmGpuMaskBuffer::upload_batch_spec_rows: active FSM row has 0 allowed tokens");
            }
            uint32_t* dst = h_mask_ + r * n_words;
            const size_t copy_words = (std::min)(n_words, tmp_mask_.size());
            std::memcpy(dst, tmp_mask_.data(), copy_words * sizeof(uint32_t));
            if (copy_words < n_words) {
                std::memset(dst + copy_words, 0, (n_words - copy_words) * sizeof(uint32_t));
            }
            h_active_[r] = 1u;
            ++actual_active;
        }
        if (actual_active == 0) return res;

        const size_t total_mask_bytes = n_rows * n_words * sizeof(uint32_t);
        const cudaError_t err1 = cudaMemcpyAsync(d_mask_, h_mask_, total_mask_bytes, cudaMemcpyHostToDevice, stream);
        if (err1 != cudaSuccess) {
            throw std::runtime_error(std::string("FsmGpuMaskBuffer::upload_batch_spec_rows: mask H2D failed: ") + cudaGetErrorString(err1));
        }
        const cudaError_t err2 = cudaMemcpyAsync(d_active_, h_active_, n_rows * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);
        if (err2 != cudaSuccess) {
            (void)cudaStreamSynchronize(stream);
            throw std::runtime_error(std::string("FsmGpuMaskBuffer::upload_batch_spec_rows: active H2D failed: ") + cudaGetErrorString(err2));
        }

        res.d_masks = d_mask_;
        res.d_active = d_active_;
        res.mask_row_stride = n_words;
        res.n_active_rows = actual_active;
        return res;
    }

private:
    bool ensure_capacity(size_t rows, size_t words_per_row) {
        if (rows <= cap_rows_ && words_per_row <= cap_words_per_row_ &&
            d_mask_ && d_active_ && h_mask_ && h_active_) {
            return true;
        }
        const size_t new_rows = (std::max)(rows, cap_rows_);
        const size_t new_words = (std::max)(words_per_row, cap_words_per_row_);
        // Synchronize device before freeing previous buffers in case an async H2D from a prior step was still reading them.
        if (d_mask_ || h_mask_) {
            (void)cudaDeviceSynchronize();
        }
        release();
        const size_t mask_bytes = new_rows * new_words * sizeof(uint32_t);
        if (cudaMalloc(&d_mask_, mask_bytes) != cudaSuccess ||
            cudaMalloc(&d_active_, new_rows * sizeof(uint8_t)) != cudaSuccess ||
            cudaMallocHost(&h_mask_, mask_bytes) != cudaSuccess ||
            cudaMallocHost(&h_active_, new_rows * sizeof(uint8_t)) != cudaSuccess) {
            release();
            return false;
        }
        cap_rows_ = new_rows;
        cap_words_per_row_ = new_words;
        return true;
    }

    uint32_t* d_mask_   = nullptr;
    uint8_t*  d_active_ = nullptr;
    uint32_t* h_mask_   = nullptr;
    uint8_t*  h_active_ = nullptr;
    size_t    cap_rows_ = 0;
    size_t    cap_words_per_row_ = 0;
    std::vector<uint32_t> tmp_mask_;
};

} // namespace optc
