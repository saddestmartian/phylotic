// Pure C++20 L0 CPU Unit & Stress Test for Multi-Branch Radix Prefix Pool
// (`tests/test_radix_prefix_pool.cpp`) — ZERO CUDA required!
//
// Verifies:
//   1. `prefix_hash` bit-exact compatibility with `hash_kv_prefix_block` (single/chained/mid-edge split).
//   2. Multi-branch fork splitting (4+ branches sharing system prompt, mid-edge splits,
//      terminating at split point, exact-match updates, partial prefix matches, move-only payloads).
//   3. Pin/unpin ancestor protection (tight-budget eviction refuses pinned branch & shared
//      ancestors, evicts unpinned sibling leaf first in strict LRU order with hit-refresh,
//      protects pinned branch across mid-edge split, rejects invalid unpins, evicts leaf-first
//      after unpin back to budget).
//   4. Chunk-aligned (`chunk_tokens = 512`) VMM page chain retrieval (`chain_page_ids`),
//      unaligned query truncation, `deepest_disk_hash`, `0 B` idle VRAM trim + solo variable-length
//      (`chunk_tokens = 1`) fork parity.
//   5. 2,000-step randomized stress test (both `chunk_tokens = 1` and `chunk_tokens = 512`)
//      verifying every tree invariant, arena free-list reuse, zero dangling NodeIds, and
//      strict `0 B` idle RAM/VRAM after `clear()`.

#include "optc/radix_prefix_pool.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace optc;

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

// Exact reference copy of `optc::hash_kv_prefix_block` from `include/optc/paged_kv_pool.hpp`
// (reproduced locally so this L0 test has zero CUDA header dependencies).
static uint64_t ref_hash_kv_prefix_block(uint64_t parent_hash, const int32_t* tokens, int n_tokens) noexcept {
    uint64_t h = parent_hash ^ 0xCBF29CE484222325ULL;
    h ^= static_cast<uint64_t>(n_tokens) * 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < n_tokens; ++i) {
        uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])) + 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        h ^= x ^ (x >> 31);
        h *= 0x100000001B3ULL;
    }
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33;
    return h;
}

static std::vector<int32_t> make_seq(int32_t base, size_t len) {
    std::vector<int32_t> out(len);
    for (size_t i = 0; i < len; ++i) {
        out[i] = base + static_cast<int32_t>(i);
    }
    return out;
}

static std::vector<int32_t> concat_vecs(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    std::vector<int32_t> out;
    out.reserve(a.size() + b.size());
    out.insert(out.end(), a.begin(), a.end());
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

static void test_hash_compatibility_and_split_invariance() {
    const auto blk0 = make_seq(1000, 512);
    const auto blk1 = make_seq(2000, 512);
    const auto blk2 = make_seq(3000, 512);
    const auto all3 = concat_vecs(concat_vecs(blk0, blk1), blk2);

    const uint64_t ref_h0 = ref_hash_kv_prefix_block(0ULL, blk0.data(), 512);
    const uint64_t ref_h1 = ref_hash_kv_prefix_block(ref_h0, blk1.data(), 512);
    const uint64_t ref_h2 = ref_hash_kv_prefix_block(ref_h1, blk2.data(), 512);

    CHECK(radix_hash_prefix_block(0ULL, blk0.data(), 512) == ref_h0);
    CHECK(radix_hash_prefix_block(ref_h0, blk1.data(), 512) == ref_h1);
    CHECK(radix_hash_chained(0ULL, all3.data(), all3.size(), 512) == ref_h2);

    // Insert 3 blocks as one compressed edge, then split at block 0 by inserting another branch.
    RadixPrefixPool<int> pool(/*chunk_tokens=*/512);
    const auto n_all3 = pool.insert(all3, 30, 300, 3000, /*kv_page_id=*/3, "disk_all3");
    CHECK(n_all3 != pool.kInvalidNode);
    CHECK(pool.get_node(n_all3)->prefix_hash == ref_h2);

    const auto alt_blk1 = make_seq(9000, 512);
    const auto fork_seq = concat_vecs(blk0, alt_blk1);
    const auto n_fork = pool.insert(fork_seq, 20, 200, 2000, /*kv_page_id=*/4, "disk_fork");
    CHECK(n_fork != pool.kInvalidNode);

    const auto* child_all3 = pool.get_node(n_all3);
    CHECK(child_all3 != nullptr);
    CHECK(child_all3->prefix_hash == ref_h2); // Unchanged after mid-edge split!

    const auto split_id = child_all3->parent;
    CHECK(split_id != pool.kRootNode);
    CHECK(pool.get_node(split_id)->prefix_hash == ref_h0);
    CHECK(pool.get_node(n_fork)->prefix_hash == ref_hash_kv_prefix_block(ref_h0, alt_blk1.data(), 512));
    CHECK(pool.verify_invariants());

    std::printf("[PASS] 1/5 hash_kv_prefix_block bit-exact compatibility & split invariance\n");
}

static void test_multi_branch_forks_splits_and_updates() {
    RadixPrefixPool<std::string> pool(/*chunk_tokens=*/1);
    CHECK(pool.verify_invariants());

    // Empty insert rejected cleanly.
    const std::vector<int32_t> empty;
    CHECK(pool.insert(empty, std::string("bad"), 10) == pool.kInvalidNode);
    CHECK(pool.node_count() == 0);

    // Shared 10-token system prompt + 4 diverging conversation/tool branches.
    const std::vector<int32_t> sys = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    const auto b1 = concat_vecs(sys, {101, 102, 103, 104});
    const auto b2 = concat_vecs(sys, {101, 102, 203, 204}); // Forks mid-edge inside b1!
    const auto b3 = concat_vecs(sys, {301, 302});           // Forks at end of sys!
    const auto b4 = concat_vecs(sys, {401, 402, 403});      // 4th branch at end of sys!
    const auto b5 = std::vector<int32_t>{1, 2, 3, 4, 5};    // Terminates RIGHT AT mid-edge of sys!

    const auto id1 = pool.insert(b1, std::string("branch1"), 1000, 100, 11, "hash_b1");
    const auto id2 = pool.insert(b2, std::string("branch2"), 2000, 200, 12, "hash_b2");
    const auto id3 = pool.insert(b3, std::string("branch3"), 3000, 300, 13, "hash_b3");
    const auto id4 = pool.insert(b4, std::string("branch4"), 4000, 400, 14, "hash_b4");
    const auto id5 = pool.insert(b5, std::string("sys_half"), 500, 50, 10, "hash_half");

    CHECK(pool.verify_invariants());
    CHECK(pool.reconstruct_tokens(id1) == b1);
    CHECK(pool.reconstruct_tokens(id2) == b2);
    CHECK(pool.reconstruct_tokens(id3) == b3);
    CHECK(pool.reconstruct_tokens(id4) == b4);
    CHECK(pool.reconstruct_tokens(id5) == b5);
    CHECK(pool.total_ram_bytes() == 10500);
    CHECK(pool.total_vram_bytes() == 1050);

    // Query extending b2: matches full b2 and collects page chain {10 (sys_half), 12 (b2)}.
    const auto q_b2_ext = concat_vecs(b2, {999, 1000});
    const auto m_b2 = pool.match_longest(q_b2_ext);
    CHECK(m_b2.matched_tokens == b2.size());
    CHECK(m_b2.deepest_node == id2);
    CHECK(m_b2.deepest_with_payload_node == id2);
    CHECK(m_b2.matched_payload_tokens == b2.size());
    CHECK(m_b2.chain_page_ids.size() == 2 && m_b2.chain_page_ids[0] == 10 && m_b2.chain_page_ids[1] == 12);
    CHECK(m_b2.deepest_disk_hash == "hash_b2");
    CHECK(*pool.get_payload(id2) == "branch2");

    // Query stopping at an internal split node without payload (`sys + {101, 102}`):
    // deepest_node is the split node (depth 12), deepest_with_payload_node falls back to id5 (depth 5)!
    const auto q_split = concat_vecs(sys, {101, 102, 777});
    const auto m_split = pool.match_longest(q_split);
    CHECK(m_split.matched_tokens == 12);
    CHECK(m_split.deepest_node != pool.kRootNode);
    CHECK(m_split.deepest_node_tokens == 12);
    CHECK(!pool.get_node(m_split.deepest_node)->payload.has_value());
    CHECK(m_split.deepest_with_payload_node == id5);
    CHECK(m_split.matched_payload_tokens == 5);
    CHECK(m_split.deepest_disk_hash == "hash_half");

    // Exact-match update on existing internal split node (`sys`): attaches payload & updates bytes.
    const auto id_sys = pool.insert(sys, std::string("sys_full"), 800, 80, 15, "hash_sys");
    CHECK(pool.verify_invariants());
    CHECK(pool.reconstruct_tokens(id_sys) == sys);
    CHECK(pool.total_ram_bytes() == 11300);
    CHECK(pool.total_vram_bytes() == 1130);

    // Exact-match overwrite on `id3`: replaces payload & adjusts RAM/VRAM deltas accurately.
    const auto id3_again = pool.insert(b3, std::string("branch3_v2"), 1500, 150, 23, "hash_b3_v2");
    CHECK(id3_again == id3);
    CHECK(*pool.get_payload(id3) == "branch3_v2");
    CHECK(pool.total_ram_bytes() == 11300 - 3000 + 1500);
    CHECK(pool.total_vram_bytes() == 1130 - 300 + 150);
    CHECK(pool.verify_invariants());

    // Partial mid-edge match starting from root (only first 3 tokens of `id5` match):
    // matched_tokens == 3, deepest_node == kRootNode, deepest_with_payload_node == kInvalidNode -> miss!
    const auto hits_before   = pool.stats().hits;
    const auto misses_before = pool.stats().misses;
    const std::vector<int32_t> q_partial = {1, 2, 3, 999};
    const auto m_partial = pool.match_longest(q_partial);
    CHECK(m_partial.matched_tokens == 3);
    CHECK(m_partial.deepest_node == pool.kRootNode);
    CHECK(m_partial.deepest_with_payload_node == pool.kInvalidNode);
    CHECK(m_partial.matched_payload_tokens == 0);
    CHECK(m_partial.chain_page_ids.empty());
    CHECK(m_partial.deepest_disk_hash.empty());
    CHECK(pool.stats().hits == hits_before);
    CHECK(pool.stats().misses == misses_before + 1);

    // Verify move-only payload (`std::unique_ptr<int>`) compiles & works cleanly.
    RadixPrefixPool<std::unique_ptr<int>> move_pool(1);
    const auto mp_id = move_pool.insert(sys, std::make_unique<int>(42), 64, 0);
    CHECK(mp_id != move_pool.kInvalidNode);
    CHECK(**move_pool.get_payload(mp_id) == 42);
    int moved_out = 0;
    move_pool.clear([&](auto& evicted) {
        if (evicted.payload.has_value()) {
            auto ptr = std::move(*evicted.payload);
            moved_out = *ptr;
        }
    });
    CHECK(moved_out == 42);
    CHECK(move_pool.verify_invariants());

    std::printf("[PASS] 2/5 multi-branch forks, mid-edge splits, exact updates & partial matches\n");
}

static void test_pin_unpin_and_leaf_first_lru_eviction() {
    RadixPrefixPool<int> pool(/*chunk_tokens=*/1);

    const std::vector<int32_t> sys = {10, 20, 30, 40};
    const auto id_sys = pool.insert(sys, 1, 1000, 100, 1);

    const auto branch_a = concat_vecs(sys, {1, 2, 3});
    const auto branch_b = concat_vecs(sys, {4, 5, 6});
    const auto branch_c = concat_vecs(sys, {7, 8, 9});
    const auto id_a = pool.insert(branch_a, 2, 1000, 100, 2); // oldest leaf
    const auto id_b = pool.insert(branch_b, 3, 1000, 100, 3); // middle leaf
    const auto id_c = pool.insert(branch_c, 4, 1000, 100, 4); // newest leaf

    CHECK(pool.verify_invariants());
    CHECK(pool.stats().evictable_leaves == 3);
    CHECK(pool.stats().pinned_nodes == 0);

    // Pin branch_a twice (simulating 2 concurrent requests sharing branch_a).
    CHECK(pool.pin(id_a));
    CHECK(pool.pin(id_a));
    CHECK(pool.verify_invariants());
    CHECK(pool.stats().evictable_leaves == 2); // Only b and c are evictable.
    CHECK(pool.stats().pinned_nodes == 2);     // id_a and shared ancestor id_sys!
    CHECK(pool.get_node(id_a)->pin_count == 2);
    CHECK(pool.get_node(id_sys)->pin_count == 2);

    // Erroneous unpin on ancestor `id_sys` (never directly pinned!) MUST fail without mutation.
    CHECK(!pool.unpin(id_sys));
    CHECK(pool.get_node(id_sys)->pin_count == 2);
    CHECK(pool.verify_invariants());

    // Refresh `branch_b` via match_longest so `branch_c` becomes OLDER than `branch_b`!
    const auto mb = pool.match_longest(branch_b);
    CHECK(mb.deepest_node == id_b);

    // Mid-edge split of pinned `branch_a` (`sys + {1, 99}`): new split node MUST inherit pin_count=2!
    const auto branch_a2 = concat_vecs(sys, {1, 99});
    const auto id_a2 = pool.insert(branch_a2, 5, 500, 50, 5);
    CHECK(pool.verify_invariants());
    const auto split_a = pool.get_node(id_a)->parent;
    CHECK(split_a != id_sys);
    CHECK(pool.get_node(split_a)->pin_count == 2);
    CHECK(pool.stats().pinned_nodes == 3); // id_sys, split_a, id_a

    // Attempt aggressive eviction to (0, 0):
    // Must evict ONLY unpinned leaves in strict oldest-LRU order: id_c, then id_b, then id_a2!
    // Must REFUSE to evict id_a, split_a, or id_sys!
    std::vector<RadixPrefixPool<int>::NodeId> evicted_order;
    std::vector<int32_t> released_pages;
    const size_t n_evicted_1 = pool.evict_to_budget(0, 0, [&](const auto& node) {
        evicted_order.push_back(node.id);
        if (node.kv_page_id >= 0) released_pages.push_back(node.kv_page_id);
        CHECK(pool.verify_invariants()); // Pool is already consistent inside callback!
    });
    CHECK(n_evicted_1 == 3);
    CHECK(evicted_order.size() == 3);
    CHECK(evicted_order[0] == id_c);
    CHECK(evicted_order[1] == id_b);
    CHECK(evicted_order[2] == id_a2);
    CHECK(pool.is_alive(id_a) && pool.is_alive(split_a) && pool.is_alive(id_sys));
    CHECK(pool.stats().evictable_leaves == 0);
    CHECK(pool.total_ram_bytes() == 2000);  // id_sys + id_a
    CHECK(pool.total_vram_bytes() == 200);
    CHECK(pool.verify_invariants());

    // First unpin on id_a leaves pin_count == 1 -> still protected!
    CHECK(pool.unpin(id_a));
    CHECK(pool.evict_to_budget(0, 0) == 0);
    CHECK(pool.is_alive(id_a));

    // Second unpin on id_a drops pin_count -> 0 -> now evictable leaf-first: id_a -> split_a -> id_sys!
    CHECK(pool.unpin(id_a));
    CHECK(!pool.unpin(id_a)); // Double-unpin rejected safely!
    CHECK(pool.stats().pinned_nodes == 0);
    CHECK(pool.stats().evictable_leaves == 1); // Only id_a is a leaf right now.

    evicted_order.clear();
    const size_t n_evicted_2 = pool.evict_to_budget(0, 0, [&](const auto& node) {
        evicted_order.push_back(node.id);
    });
    CHECK(n_evicted_2 == 3);
    CHECK(evicted_order[0] == id_a);
    CHECK(evicted_order[1] == split_a);
    CHECK(evicted_order[2] == id_sys);
    CHECK(pool.node_count() == 0);
    CHECK(pool.total_ram_bytes() == 0);
    CHECK(pool.total_vram_bytes() == 0);
    CHECK(pool.verify_invariants());

    std::printf("[PASS] 3/5 pin/unpin ancestor protection & leaf-first LRU eviction\n");
}

static void test_chunk_512_vmm_chains_and_solo_parity() {
    // 1. Chunk-aligned (`chunk_tokens = 512`) VMM CoW page pool mode.
    RadixPrefixPool<int> batch_pool(/*chunk_tokens=*/512);

    const auto p0 = make_seq(0, 512);
    const auto p1 = make_seq(512, 512);
    const auto p2a = make_seq(1024, 512);
    const auto p2b = make_seq(2048, 512);
    const auto short_toks = make_seq(0, 300);

    // Fewer than 512 tokens -> ignored safely.
    CHECK(batch_pool.insert(short_toks, 0, 0, 4096, 99) == batch_pool.kInvalidNode);

    const auto seq_0   = p0;
    const auto seq_01  = concat_vecs(p0, p1);
    const auto seq_01a = concat_vecs(seq_01, p2a);
    const auto seq_01b = concat_vecs(seq_01, p2b);

    const auto n0   = batch_pool.insert(seq_0,   std::nullopt, 0, 2097152, /*kv_page_id=*/10, "l3_p0");
    const auto n01  = batch_pool.insert(seq_01,  100,          4096, 2097152, /*kv_page_id=*/11, "l3_p01");
    const auto n01a = batch_pool.insert(seq_01a, 101,          4096, 2097152, /*kv_page_id=*/12, "l3_p01a");
    const auto n01b = batch_pool.insert(seq_01b, 102,          4096, 2097152, /*kv_page_id=*/13, "");
    CHECK(n0 != batch_pool.kInvalidNode && n01 != batch_pool.kInvalidNode);
    CHECK(n01a != batch_pool.kInvalidNode && n01b != batch_pool.kInvalidNode);
    CHECK(batch_pool.verify_invariants());

    // Query with trailing 250 unaligned tokens after seq_01a -> matches exact 1536 aligned tokens & page chain {10, 11, 12}.
    const auto q_unaligned = concat_vecs(seq_01a, make_seq(7777, 250));
    const auto m_a = batch_pool.match_longest(q_unaligned);
    CHECK(m_a.matched_tokens == 1536);
    CHECK(m_a.deepest_node == n01a);
    CHECK(m_a.deepest_with_payload_node == n01a);
    CHECK(m_a.matched_payload_tokens == 1536);
    CHECK(m_a.chain_page_ids.size() == 3);
    CHECK(m_a.chain_page_ids[0] == 10 && m_a.chain_page_ids[1] == 11 && m_a.chain_page_ids[2] == 12);
    CHECK(m_a.deepest_disk_hash == "l3_p01a");

    // Query branch b (no disk_hash on leaf -> inherits deepest_disk_hash "l3_p01" from ancestor!).
    const auto m_b = batch_pool.match_longest(seq_01b);
    CHECK(m_b.matched_tokens == 1536);
    CHECK(m_b.chain_page_ids.size() == 3);
    CHECK(m_b.chain_page_ids[0] == 10 && m_b.chain_page_ids[1] == 11 && m_b.chain_page_ids[2] == 13);
    CHECK(m_b.deepest_disk_hash == "l3_p01");

    // Enforce strict `0 B` idle VRAM by releasing all weak VMM page handles while preserving RAM/L3 metadata.
    std::vector<int32_t> freed_vmm_pages;
    const size_t rel_cnt = batch_pool.release_all_vram_handles([&](const auto& node) {
        if (node.kv_page_id >= 0) freed_vmm_pages.push_back(node.kv_page_id);
    });
    CHECK(rel_cnt == 4);
    CHECK(freed_vmm_pages.size() == 4);
    CHECK(batch_pool.total_vram_bytes() == 0);
    CHECK(batch_pool.total_ram_bytes() == 3u * 4096u); // RAM checkpoints preserved!
    CHECK(batch_pool.verify_invariants());

    const auto m_after_trim = batch_pool.match_longest(seq_01a);
    CHECK(m_after_trim.matched_tokens == 1536);
    CHECK(m_after_trim.chain_page_ids.empty()); // Weak VRAM handles detached!
    CHECK(m_after_trim.deepest_disk_hash == "l3_p01a");

    // 2. Solo variable-length (`chunk_tokens = 1`) fork parity against chunk_tokens = 512 on identical sequences.
    RadixPrefixPool<int> solo_pool(/*chunk_tokens=*/1);
    const auto s0   = solo_pool.insert(seq_0,   std::nullopt, 0, 0, 10, "l3_p0");
    const auto s01  = solo_pool.insert(seq_01,  100, 4096, 0, 11, "l3_p01");
    const auto s01a = solo_pool.insert(seq_01a, 101, 4096, 0, 12, "l3_p01a");
    const auto s01b = solo_pool.insert(seq_01b, 102, 4096, 0, 13, "");
    CHECK(s0 != solo_pool.kInvalidNode && s01 != solo_pool.kInvalidNode);
    CHECK(s01a != solo_pool.kInvalidNode && s01b != solo_pool.kInvalidNode);

    // Also fork mid-page at token 700 (something ONLY solo chunk_tokens=1 supports!).
    auto mid_fork = std::vector<int32_t>(seq_01.begin(), seq_01.begin() + 700);
    mid_fork.push_back(55555);
    mid_fork.push_back(55556);
    const auto smid = solo_pool.insert(mid_fork, 200, 1024, 0, -1, "l3_mid");
    CHECK(smid != solo_pool.kInvalidNode);
    CHECK(solo_pool.verify_invariants());

    const auto ms_a = solo_pool.match_longest(q_unaligned);
    CHECK(ms_a.matched_tokens == m_a.matched_tokens);
    CHECK(ms_a.matched_payload_tokens == m_a.matched_payload_tokens);
    CHECK(ms_a.chain_page_ids == m_a.chain_page_ids);
    CHECK(ms_a.deepest_disk_hash == m_a.deepest_disk_hash);

    const auto ms_mid = solo_pool.match_longest(mid_fork);
    CHECK(ms_mid.matched_tokens == 702);
    CHECK(ms_mid.deepest_with_payload_node == smid);
    CHECK(ms_mid.deepest_disk_hash == "l3_mid");

    std::printf("[PASS] 4/5 chunk_tokens=512 VMM page chains, 0 B idle VRAM & solo fork parity\n");
}

static void run_stress_suite(size_t chunk_tokens, uint64_t seed, int iterations) {
    RadixPrefixPool<uint64_t> pool(chunk_tokens);
    std::mt19937_64 rng(seed);

    // Small alphabet of chunks guarantees dense multi-branch overlap & frequent mid-edge splits!
    constexpr int kNumChunkVariants = 6;
    std::vector<std::vector<int32_t>> chunk_vocab(kNumChunkVariants);
    for (int v = 0; v < kNumChunkVariants; ++v) {
        chunk_vocab[static_cast<size_t>(v)] = make_seq(v * 10000 + 1, chunk_tokens);
    }

    auto make_random_tokens = [&](int max_chunks) -> std::vector<int32_t> {
        const int n_chunks = 1 + static_cast<int>(rng() % static_cast<uint64_t>(max_chunks));
        std::vector<int32_t> out;
        out.reserve(static_cast<size_t>(n_chunks) * chunk_tokens);
        // Bias early chunks heavily so prefixes share deep common ancestors.
        for (int c = 0; c < n_chunks; ++c) {
            const int idx = (c < 2) ? static_cast<int>(rng() % 2u)
                                    : static_cast<int>(rng() % static_cast<uint64_t>(kNumChunkVariants));
            const auto& ch = chunk_vocab[static_cast<size_t>(idx)];
            out.insert(out.end(), ch.begin(), ch.end());
        }
        return out;
    };

    std::vector<RadixPrefixPool<uint64_t>::NodeId> pinned_handles;
    std::unordered_set<int32_t> live_pages;
    int32_t next_page_id = 1;
    size_t peak_arena = 0;

    for (int step = 0; step < iterations; ++step) {
        const uint64_t op = rng() % 100u;

        if (op < 45u) {
            // Insert / split / exact-update.
            const auto toks = make_random_tokens(8);
            const size_t ram_b  = 64u + static_cast<size_t>(rng() % 2048u);
            const bool has_vram = (rng() % 2u) == 0u;
            const size_t vram_b = has_vram ? (128u + static_cast<size_t>(rng() % 4096u)) : 0u;
            const int32_t pid   = has_vram ? next_page_id++ : -1;

            // If overwriting an existing node with a page_id, track old page release.
            const auto pre_match = pool.match_longest(toks);
            if (pre_match.deepest_node != pool.kRootNode &&
                pre_match.deepest_node_tokens == toks.size())
            {
                const int32_t old_pid = pool.get_node(pre_match.deepest_node)->kv_page_id;
                if (old_pid >= 0) live_pages.erase(old_pid);
            }

            const auto nid = pool.insert(
                toks,
                static_cast<uint64_t>(step),
                ram_b,
                vram_b,
                pid,
                (step % 5 == 0) ? ("disk_" + std::to_string(step)) : "");
            CHECK(nid != pool.kInvalidNode);
            if (pid >= 0) live_pages.insert(pid);
            CHECK(pool.reconstruct_tokens(nid) == toks);
        } else if (op < 65u) {
            // Longest prefix match.
            const auto toks = make_random_tokens(9);
            const auto m = pool.match_longest(toks);
            CHECK(m.matched_tokens <= toks.size());
            CHECK((m.matched_tokens % chunk_tokens) == 0);
            if (m.deepest_node != pool.kRootNode) {
                CHECK(pool.is_alive(m.deepest_node));
                CHECK(m.deepest_node_tokens <= m.matched_tokens);
                const auto recon = pool.reconstruct_tokens(m.deepest_node);
                CHECK(recon.size() == m.deepest_node_tokens);
                CHECK(std::equal(recon.begin(), recon.end(), toks.begin()));
            }
            if (m.deepest_with_payload_node != pool.kInvalidNode) {
                CHECK(pool.is_alive(m.deepest_with_payload_node));
                CHECK(pool.get_payload(m.deepest_with_payload_node) != nullptr);
                CHECK(m.matched_payload_tokens <= m.deepest_node_tokens);
            }
        } else if (op < 78u) {
            // Pin a random matched or existing live node.
            const auto toks = make_random_tokens(7);
            const auto m = pool.match_longest(toks);
            if (m.deepest_node != pool.kRootNode) {
                CHECK(pool.pin(m.deepest_node));
                pinned_handles.push_back(m.deepest_node);
            }
        } else if (op < 88u) {
            // Unpin a previously pinned handle.
            if (!pinned_handles.empty()) {
                const size_t idx = static_cast<size_t>(rng() % pinned_handles.size());
                const auto nid = pinned_handles[idx];
                CHECK(pool.is_alive(nid)); // Pinned node must NEVER have been evicted!
                CHECK(pool.unpin(nid));
                pinned_handles[idx] = pinned_handles.back();
                pinned_handles.pop_back();
            }
        } else {
            // Leaf-first LRU eviction under tight random RAM/VRAM budget.
            const size_t max_ram  = static_cast<size_t>(rng() % 8192u);
            const size_t max_vram = static_cast<size_t>(rng() % 8192u);
            pool.evict_to_budget(max_ram, max_vram, [&](const auto& evicted) {
                CHECK(evicted.pin_count == 0);
                if (evicted.kv_page_id >= 0) {
                    CHECK(live_pages.erase(evicted.kv_page_id) == 1);
                }
            });
            // Every pinned handle MUST still be alive after eviction!
            for (const auto nid : pinned_handles) {
                CHECK(pool.is_alive(nid));
                CHECK(pool.get_node(nid)->pin_count > 0);
            }
            // If evictable leaves remain, both budgets MUST be satisfied!
            if (pool.evictable_leaf_count() > 0) {
                CHECK(pool.total_ram_bytes() <= max_ram);
                CHECK(pool.total_vram_bytes() <= max_vram);
            }
        }

        peak_arena = (std::max)(peak_arena, pool.arena_capacity());
        if ((step % 10) == 0 || step == iterations - 1) {
            CHECK(pool.verify_invariants());
        }
    }

    // Verify free-list reuse kept arena bounded well below total insertions!
    CHECK(peak_arena < static_cast<size_t>(iterations));

    // Clear must release every remaining weak VRAM page handle and restore strict 0 B idle VRAM & RAM.
    const size_t remaining_before_clear = pool.node_count();
    const size_t cleared = pool.clear([&](const auto& evicted) {
        if (evicted.kv_page_id >= 0) {
            CHECK(live_pages.erase(evicted.kv_page_id) == 1);
        }
    });
    CHECK(cleared == remaining_before_clear);
    CHECK(live_pages.empty());
    CHECK(pool.node_count() == 0);
    CHECK(pool.pinned_node_count() == 0);
    CHECK(pool.evictable_leaf_count() == 0);
    CHECK(pool.total_ram_bytes() == 0);
    CHECK(pool.total_vram_bytes() == 0);
    CHECK(pool.verify_invariants());
}

static void test_stress_2000_ops() {
    run_stress_suite(/*chunk_tokens=*/1,   /*seed=*/0xD3A20001ULL, /*iterations=*/2000);
    run_stress_suite(/*chunk_tokens=*/512, /*seed=*/0xD3A20512ULL, /*iterations=*/2000);
    std::printf("[PASS] 5/5 2,000-op stress tests (chunk=1 & chunk=512), invariants & 0 B idle VRAM\n");
}

int main() {
    test_hash_compatibility_and_split_invariance();
    test_multi_branch_forks_splits_and_updates();
    test_pin_unpin_and_leaf_first_lru_eviction();
    test_chunk_512_vmm_chains_and_solo_parity();
    test_stress_2000_ops();
    std::printf("ALL RADIX PREFIX POOL TESTS PASSED!\n");
    return 0;
}
