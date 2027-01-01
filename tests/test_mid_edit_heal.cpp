// Pure-CPU L0 unit tests for `include/optc/mid_edit_heal.hpp`
#include "optc/mid_edit_heal.hpp"

#include <cstdio>
#include <vector>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                            \
        }                                                                        \
    } while (0)

int main() {
    using namespace optc::mid_edit;

    auto make_seq = [](int32_t n) {
        std::vector<int32_t> v(static_cast<size_t>(n));
        for (int32_t i = 0; i < n; ++i) v[static_cast<size_t>(i)] = 1000 + (i * 37) % 199999;
        return v;
    };

    MidEditHealConfig cfg;
    cfg.enabled = true;
    cfg.heal_buffer = 0;
    cfg.ckpt_stride = 4096;
    cfg.max_edit_tokens = 2048;
    cfg.min_tail_tokens = 4096;
    cfg.sanitize();

    const std::vector<int32_t> ckpts_64k = {
        0, 4096, 8192, 12288, 16384, 20480, 24576, 28672,
        32768, 36864, 40960, 45056, 49152, 53248, 57344, 61440, 65008, 65024
    };

    // 1. Default disabled fails closed
    {
        MidEditHealConfig off_cfg;
        auto old_t = make_seq(65024);
        auto new_t = old_t;
        new_t[16400] ^= 7;
        auto p = detect_mid_edit_splice_plan(old_t, new_t, ckpts_64k, off_cfg);
        CHECK(!p.valid);
        CHECK(p.reject_reason == MidEditRejectReason::Disabled);
    }

    // 2. Single-span 64-tok edit at 16K with identical suffix -> exact splice (strict < new_n leaves 16 fresh logit tokens!)
    {
        auto old_t = make_seq(65024);
        auto new_t = old_t;
        for (int i = 16384; i < 16448; ++i) new_t[static_cast<size_t>(i)] += 1;
        auto p = detect_mid_edit_splice_plan(old_t, new_t, ckpts_64k, cfg);
        CHECK(p.valid);
        CHECK(p.edit_start == 16384);
        CHECK(p.edit_end == 16448);
        CHECK(p.ckpt_edit_pos == 16384);
        CHECK(p.ckpt_tail_pos == 65008);
        CHECK(p.recompute_edit_tokens == 64);
        CHECK(p.recompute_tail_tokens == 16);
        CHECK(p.skipped_tokens == 65008 - 16448);
    }

    // 3. Multi-turn agentic edit: 64-tok edit at 16K + brand-new 120-tok user query at 65024!
    {
        auto old_t = make_seq(65100);
        auto new_t = old_t;
        for (int i = 16390; i < 16440; ++i) new_t[static_cast<size_t>(i)] += 9;
        new_t.resize(65144);
        for (int i = 65024; i < 65144; ++i) new_t[static_cast<size_t>(i)] = 500000 + i;
        auto p = detect_mid_edit_splice_plan(old_t, new_t, ckpts_64k, cfg);
        CHECK(p.valid);
        CHECK(p.edit_start == 16384);
        CHECK(p.edit_end == 16448);
        CHECK(p.ckpt_edit_pos == 16384);
        CHECK(p.ckpt_tail_pos == 65024);
        CHECK(p.recompute_edit_tokens == 64);
        CHECK(p.recompute_tail_tokens == 120);
        CHECK(p.skipped_tokens == 65024 - 16448);
    }

    // 4. DMTP drafter freshness constraint (requires new_n - ckpt_tail >= 2048 OR exact_dmtp_ckpt_pos)
    {
        auto old_t = make_seq(65100);
        auto new_t = old_t;
        for (int i = 16384; i < 16448; ++i) new_t[static_cast<size_t>(i)] += 5;
        for (int i = 65024; i < 65100; ++i) new_t[static_cast<size_t>(i)] = 700000 + i;
        // Without exact DMTP ckpt at 65024, must step back to 61440 (65100 - 61440 = 3660 >= 2048!)
        auto p = detect_mid_edit_splice_plan(old_t, new_t, ckpts_64k, cfg, /*min_tail_recompute_for_drafter=*/2048, /*exact_dmtp_ckpt_pos=*/-1);
        CHECK(p.valid);
        CHECK(p.ckpt_tail_pos == 61440);
        CHECK(p.recompute_tail_tokens == 65100 - 61440);
        CHECK(p.skipped_tokens == 61440 - 16448);
    }

    // 5. Length-changing edit (insertion of +16 tokens at 16K) -> MUST fail closed!
    {
        auto old_t = make_seq(65024);
        std::vector<int32_t> new_t;
        new_t.insert(new_t.end(), old_t.begin(), old_t.begin() + 16384);
        for (int i = 0; i < 16; ++i) new_t.push_back(99999 + i);
        new_t.insert(new_t.end(), old_t.begin() + 16384, old_t.end());
        auto p = detect_mid_edit_splice_plan(old_t, new_t, ckpts_64k, cfg);
        CHECK(!p.valid);
        CHECK(p.reject_reason == MidEditRejectReason::EditTooLarge ||
              p.reject_reason == MidEditRejectReason::NoEditAnchorMatch);
    }

    // 6. Multi-span edit (edits at BOTH 16K AND 40K) -> MUST fail closed!
    {
        auto old_t = make_seq(65024);
        auto new_t = old_t;
        for (int i = 16384; i < 16448; ++i) new_t[static_cast<size_t>(i)] += 1;
        for (int i = 40960; i < 41024; ++i) new_t[static_cast<size_t>(i)] += 1;
        auto p = detect_mid_edit_splice_plan(old_t, new_t, ckpts_64k, cfg);
        CHECK(!p.valid);
        CHECK(p.reject_reason == MidEditRejectReason::SecondEditInTail);
    }

    // 7. Oversized edit (> max_edit_tokens = 2048) -> MUST fail closed!
    {
        auto old_t = make_seq(65024);
        auto new_t = old_t;
        for (int i = 16384; i < 16384 + 3000; ++i) new_t[static_cast<size_t>(i)] += 1;
        auto p = detect_mid_edit_splice_plan(old_t, new_t, ckpts_64k, cfg);
        CHECK(!p.valid);
        CHECK(p.reject_reason == MidEditRejectReason::EditTooLarge);
    }

    // 8. Pure prefix extension -> NOT a mid-edit (handled by normal exact prefix extension)
    {
        auto old_t = make_seq(65024);
        auto new_t = old_t;
        new_t.push_back(42);
        auto p = detect_mid_edit_splice_plan(old_t, new_t, ckpts_64k, cfg);
        CHECK(!p.valid);
        CHECK(p.reject_reason == MidEditRejectReason::NoDivergenceOrPureExtension);
    }

    // 9. Strict env/int parsers + RAM-bounded stride scaling
    {
        CHECK(parse_env_bool_strict("1") == true);
        CHECK(parse_env_bool_strict(" true ") == true);
        CHECK(parse_env_bool_strict("OFF") == false);
        CHECK(parse_env_bool_strict("garbage") == false);
        CHECK(parse_env_bool_strict("-1") == false);

        int32_t v = -1;
        CHECK(parse_nonneg_int_strict("256", v) && v == 256);
        CHECK(!parse_nonneg_int_strict("-5", v));
        CHECK(!parse_nonneg_int_strict("12abc", v));

        // 256K prompt with 62 MiB/ckpt & 1024 MiB cap (<=14 periodic ckpts) -> auto-scales stride to 32768!
        const int32_t eff = compute_effective_ckpt_stride(262144, 62ULL << 20, cfg);
        CHECK(eff >= 16384 && (eff % 512) == 0);
        CHECK(static_cast<size_t>(262144 / eff) * (62ULL << 20) <= (1024ULL << 20));
    }

    // 10. Empty, equal, and short prompt edge cases
    {
        auto empty = std::vector<int32_t>{};
        auto p_empty = detect_mid_edit_splice_plan(empty, empty, ckpts_64k, cfg);
        CHECK(!p_empty.valid && p_empty.reject_reason == MidEditRejectReason::PromptTooShort);

        auto short_seq = make_seq(2048);
        auto p_short = detect_mid_edit_splice_plan(short_seq, short_seq, ckpts_64k, cfg);
        CHECK(!p_short.valid && p_short.reject_reason == MidEditRejectReason::PromptTooShort);

        auto full = make_seq(65024);
        auto p_eq = detect_mid_edit_splice_plan(full, full, ckpts_64k, cfg);
        CHECK(!p_eq.valid && p_eq.reject_reason == MidEditRejectReason::NoDivergenceOrPureExtension);
    }

    // 11. TailTooShort, InsufficientSpeedup, NoEditCheckpoint, NoTailCheckpoint
    {
        auto old_t = make_seq(65024);
        // Edit near end: only 2048 tokens left (< min_tail_tokens=4096) -> TailTooShort
        auto near_t = old_t;
        for (int i = 62912; i < 62976; ++i) near_t[static_cast<size_t>(i)] += 1;
        auto p_tail = detect_mid_edit_splice_plan(old_t, near_t, ckpts_64k, cfg);
        CHECK(!p_tail.valid && p_tail.reject_reason == MidEditRejectReason::TailTooShort);

        // No checkpoints available -> NoEditCheckpoint
        auto ed = old_t;
        for (int i = 16384; i < 16448; ++i) ed[static_cast<size_t>(i)] += 1;
        auto p_no_ed = detect_mid_edit_splice_plan(old_t, ed, {}, cfg);
        CHECK(!p_no_ed.valid && p_no_ed.reject_reason == MidEditRejectReason::NoEditCheckpoint);

        // Only edit checkpoint, no tail checkpoint -> NoTailCheckpoint
        auto p_no_tl = detect_mid_edit_splice_plan(old_t, ed, {0, 16384}, cfg);
        CHECK(!p_no_tl.valid && p_no_tl.reject_reason == MidEditRejectReason::NoTailCheckpoint);

        // InsufficientSpeedup: edit at 16K, only tail ckpt at 24576 -> skips ~8K but recomputes ~40.5K (>= half!)
        auto p_slow = detect_mid_edit_splice_plan(old_t, ed, {0, 16384, 24576}, cfg);
        CHECK(!p_slow.valid && p_slow.reject_reason == MidEditRejectReason::InsufficientSpeedup);
    }

    // 12. edit_start == 0, deletion shift, and heal_buffer > 0
    {
        auto old_t = make_seq(65024);
        // Edit at very start [0..64) using implicit ckpt 0
        auto ed0 = old_t;
        for (int i = 0; i < 64; ++i) ed0[static_cast<size_t>(i)] += 3;
        auto p0 = detect_mid_edit_splice_plan(old_t, ed0, ckpts_64k, cfg);
        CHECK(p0.valid && p0.edit_start == 0 && p0.ckpt_edit_pos == 0 && p0.edit_end == 64);

        // Deletion of 16 tokens at 16K -> shifts tail -> MUST fail closed!
        std::vector<int32_t> del_t;
        del_t.insert(del_t.end(), old_t.begin(), old_t.begin() + 16384);
        del_t.insert(del_t.end(), old_t.begin() + 16400, old_t.end());
        auto p_del = detect_mid_edit_splice_plan(old_t, del_t, ckpts_64k, cfg);
        CHECK(!p_del.valid);

        // heal_buffer = 256
        MidEditHealConfig hcfg = cfg;
        hcfg.heal_buffer = 256;
        auto ed16 = old_t;
        for (int i = 16384; i < 16448; ++i) ed16[static_cast<size_t>(i)] += 7;
        auto ph = detect_mid_edit_splice_plan(old_t, ed16, ckpts_64k, hcfg);
        CHECK(ph.valid && ph.heal_end == 16448 + 256 && ph.recompute_edit_tokens == 64 + 256);
    }

    // 13. Signed int32 overflow safety & unsanitized compute_effective_ckpt_stride / parser edge cases
    {
        MidEditHealConfig big_cfg = cfg;
        big_cfg.min_tail_tokens = (std::numeric_limits<int32_t>::max)();
        auto old_t = make_seq(65024);
        auto ed = old_t;
        ed[16400] += 1;
        auto p_ov = detect_mid_edit_splice_plan(old_t, ed, ckpts_64k, big_cfg);
        CHECK(!p_ov.valid && p_ov.reject_reason == MidEditRejectReason::PromptTooShort);

        MidEditHealConfig unsan;
        unsan.ckpt_stride = 0;
        unsan.max_ram_mb = 0;
        CHECK(compute_effective_ckpt_stride(0, 62ULL << 20, unsan) == 512);
        CHECK(compute_effective_ckpt_stride(65536, 0, unsan) == 512);
        CHECK(compute_effective_ckpt_stride(65536, 62ULL << 20, unsan) >= 512);

        int32_t v = -1;
        CHECK(!parse_nonneg_int_strict("", v));
        CHECK(!parse_nonneg_int_strict("   ", v));
        CHECK(!parse_nonneg_int_strict("999999999999999", v));
        CHECK(parse_nonneg_int_strict("  4096  ", v) && v == 4096);
    }

    std::printf("[PASS] test_mid_edit_heal: ALL 13 pure-CPU L0 policy checks passed!\n");
    return 0;
}
