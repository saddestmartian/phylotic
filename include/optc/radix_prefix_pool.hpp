#pragma once
// Phylotic Track D (D3a-2) — Multi-Branch Radix Prefix Pool (`include/optc/radix_prefix_pool.hpp`)
// Pure C++20 header-only — ZERO CUDA headers, ZERO OS headers, L0 CPU testable!
//
// Design:
//   - Compressed token/chunk radix tree (`RadixPrefixPool<PayloadT>`) with configurable
//     `chunk_tokens` (`1` for arbitrary solo conversation/tool-branch forks; `512` for VMM
//     paged CoW batch blocks).
//   - Arena-indexed `uint32_t NodeId` storage with reusable free-list for evicted nodes
//     (zero raw-pointer chasing, cache-friendly, deterministic).
//   - `prefix_hash` uses the exact same chained FNV-1a + SplitMix64 algorithm as
//     `optc::hash_kv_prefix_block` in `include/optc/paged_kv_pool.hpp` (without including CUDA
//     headers or introducing ODR conflicts when both headers are included together).
//   - Automatic mid-edge splitting on branch forks preserving child subtrees, pin counts,
//     chained prefix hashes, and payload integrity.
//   - Ancestor-propagated `pin()` / `unpin()` protecting active branches and their shared
//     system/conversation ancestors from eviction.
//   - Leaf-first LRU eviction (`evict_to_budget`) evicting ONLY `children.empty() && pin_count == 0`
//     nodes oldest `lru_tick` first and promoting parents to evictable leaves when their last
//     child is evicted.
//   - Strict `0 B` idle VRAM guarantee: the pool holds metadata/RAM payloads only; VRAM pages
//     are weak `kv_page_id` handles released via `on_evict_cb` / `release_all_vram_handles`.
//
// Thread-safety:
//   Not internally locked (matching standard containers and allowing eviction callbacks to inspect
//   pool stats safely without deadlock). Callers synchronize concurrent mutations externally.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace optc {

// Deterministic 64-bit chained FNV-1a + SplitMix64 hash bit-identical to
// `optc::hash_kv_prefix_block` in `include/optc/paged_kv_pool.hpp`.
// Named distinctly to avoid ODR redefinition when both headers are included in the same TU.
inline uint64_t radix_hash_prefix_block(
    uint64_t parent_hash,
    const int32_t* tokens,
    size_t n_tokens) noexcept
{
    uint64_t h = parent_hash ^ 0xCBF29CE484222325ULL;
    h ^= static_cast<uint64_t>(n_tokens) * 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < n_tokens; ++i) {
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

// Computes a chunk-chained prefix hash from `parent_hash` over `tokens[0..n_tokens)`.
// Because hashing advances in fixed `chunk_tokens` steps, splitting an edge at any chunk
// boundary leaves the existing child's `prefix_hash` bit-identical, and for `chunk_tokens == 512`
// every full 512-token block matches `VmmPagedBlockPool`'s chained `hash_kv_prefix_block`.
inline uint64_t radix_hash_chained(
    uint64_t parent_hash,
    const int32_t* tokens,
    size_t n_tokens,
    size_t chunk_tokens) noexcept
{
    const size_t step = (chunk_tokens == 0) ? 1u : chunk_tokens;
    uint64_t h = parent_hash;
    size_t off = 0;
    while (off + step <= n_tokens) {
        h = radix_hash_prefix_block(h, tokens + off, step);
        off += step;
    }
    if (off < n_tokens) {
        h = radix_hash_prefix_block(h, tokens + off, n_tokens - off);
    }
    return h;
}

struct RadixPrefixPoolStats {
    size_t   node_count       = 0; // Live non-root nodes in the radix tree
    size_t   evictable_leaves = 0; // Live leaves with children.empty() && pin_count == 0
    size_t   pinned_nodes     = 0; // Live non-root nodes with pin_count > 0
    size_t   total_ram_bytes  = 0; // Sum of ram_bytes across all live nodes
    size_t   total_vram_bytes = 0; // Sum of vram_bytes across all live nodes
    uint64_t hits             = 0; // match_longest calls reaching at least one stored node
    uint64_t misses           = 0; // match_longest calls reaching no stored node
};

template <typename PayloadT>
class RadixPrefixPool {
public:
    using NodeId = uint32_t;
    static constexpr NodeId kRootNode    = 0u;
    static constexpr NodeId kInvalidNode = (std::numeric_limits<uint32_t>::max)();

    struct Node {
        NodeId id = kInvalidNode;
        NodeId parent = kInvalidNode;
        uint64_t edge_key = 0;
        uint64_t namespace_salt = 0;  // Non-zero ONLY on direct children of kRootNode for isolated namespaces
        std::vector<int32_t> edge_tokens;
        size_t depth_tokens = 0;
        uint64_t prefix_hash = 0;
        std::unordered_map<uint64_t, NodeId> children;
        uint32_t pin_count = 0;       // Active pin count propagated from self + descendants
        uint32_t self_pin_count = 0;  // Direct pin() count placed on this node
        uint64_t lru_tick = 0;
        size_t ram_bytes = 0;
        size_t vram_bytes = 0;
        std::optional<PayloadT> payload;
        int32_t kv_page_id = -1;
        std::string disk_hash;
        bool alive = false;
        bool in_evictable_set = false;
    };

    struct MatchResult {
        size_t matched_tokens = 0;                      // Longest common prefix in tokens (chunk-aligned)
        NodeId deepest_node = kRootNode;                // Deepest fully-matched node (kRootNode if none)
        NodeId deepest_with_payload_node = kInvalidNode;// Deepest fully-matched node carrying a payload
        size_t matched_payload_tokens = 0;              // Token depth of deepest_with_payload_node (0 if none)
        std::vector<int32_t> chain_page_ids;            // Ordered kv_page_id (>= 0) along root..deepest_node
        std::string deepest_disk_hash;                  // Deepest non-empty disk_hash along root..deepest_node
        size_t deepest_node_tokens = 0;                 // Token depth of deepest_node
    };

    explicit RadixPrefixPool(size_t chunk_tokens = 1)
        : chunk_tokens_((chunk_tokens == 0) ? 1u : chunk_tokens)
    {
        init_root();
    }

    size_t chunk_tokens() const noexcept { return chunk_tokens_; }
    size_t total_ram_bytes() const noexcept { return total_ram_bytes_; }
    size_t total_vram_bytes() const noexcept { return total_vram_bytes_; }
    size_t node_count() const noexcept { return live_node_count_; }
    size_t evictable_leaf_count() const noexcept { return evictable_leaves_.size(); }
    size_t pinned_node_count() const noexcept { return pinned_nodes_; }
    size_t arena_capacity() const noexcept { return nodes_.size(); }
    size_t free_list_size() const noexcept { return free_list_.size(); }

    RadixPrefixPoolStats stats() const noexcept {
        RadixPrefixPoolStats s;
        s.node_count       = live_node_count_;
        s.evictable_leaves = evictable_leaves_.size();
        s.pinned_nodes     = pinned_nodes_;
        s.total_ram_bytes  = total_ram_bytes_;
        s.total_vram_bytes = total_vram_bytes_;
        s.hits             = hits_;
        s.misses           = misses_;
        return s;
    }

    bool is_alive(NodeId id) const noexcept {
        return id < nodes_.size() && nodes_[id].alive;
    }

    const Node* get_node(NodeId id) const noexcept {
        if (!is_alive(id)) return nullptr;
        return &nodes_[id];
    }

    PayloadT* get_payload(NodeId id) noexcept {
        if (!is_alive(id) || !nodes_[id].payload.has_value()) return nullptr;
        return &(*nodes_[id].payload);
    }

    const PayloadT* get_payload(NodeId id) const noexcept {
        if (!is_alive(id) || !nodes_[id].payload.has_value()) return nullptr;
        return &(*nodes_[id].payload);
    }

    bool set_disk_hash(NodeId id, std::string disk_hash) {
        if (id == kRootNode || !is_alive(id)) return false;
        nodes_[id].disk_hash = std::move(disk_hash);
        return true;
    }

    bool set_kv_page_id(NodeId id, int32_t kv_page_id, size_t vram_bytes) {
        if (id == kRootNode || !is_alive(id)) return false;
        total_vram_bytes_ -= nodes_[id].vram_bytes;
        nodes_[id].kv_page_id = kv_page_id;
        nodes_[id].vram_bytes = vram_bytes;
        total_vram_bytes_ += vram_bytes;
        return true;
    }

    // Reconstructs the full token sequence from root to `id`.
    std::vector<int32_t> reconstruct_tokens(NodeId id) const {
        if (!is_alive(id) || id == kRootNode) return {};
        std::vector<NodeId> chain;
        NodeId cur = id;
        while (cur != kInvalidNode && cur != kRootNode) {
            chain.push_back(cur);
            cur = nodes_[cur].parent;
        }
        std::vector<int32_t> out;
        out.reserve(nodes_[id].depth_tokens);
        for (size_t i = chain.size(); i-- > 0;) {
            const auto& edge = nodes_[chain[i]].edge_tokens;
            out.insert(out.end(), edge.begin(), edge.end());
        }
        return out;
    }

    // Inserts or updates a prefix entry at `tokens` (aligned down to a multiple of `chunk_tokens`).
    // Automatically splits an existing edge mid-way when a new branch forks mid-edge, preserving
    // child subtrees, pin counts, chained prefix hashes, and payload integrity.
    // Returns `kInvalidNode` if fewer than `chunk_tokens` tokens are supplied.
    NodeId insert(
        std::span<const int32_t> tokens,
        std::optional<PayloadT> payload,
        size_t ram_bytes,
        size_t vram_bytes = 0,
        int32_t kv_page_id = -1,
        std::string disk_hash = "",
        uint64_t namespace_salt = 0ULL)
    {
        const size_t aligned_len = (tokens.size() / chunk_tokens_) * chunk_tokens_;
        if (aligned_len == 0) {
            return kInvalidNode;
        }

        NodeId cur = kRootNode;
        size_t pos = 0;

        while (pos < aligned_len) {
            const uint64_t key = make_edge_key_for_parent(cur, tokens.data() + pos, namespace_salt);
            auto it = nodes_[cur].children.find(key);
            if (it == nodes_[cur].children.end()) {
                // Case A: Attach new leaf directly under `cur`.
                const NodeId child_id = alloc_node();
                const uint64_t parent_hash = (cur == kRootNode) ? namespace_salt : nodes_[cur].prefix_hash;
                const size_t parent_depth  = nodes_[cur].depth_tokens;

                if (nodes_[cur].in_evictable_set) {
                    remove_from_evictable(cur);
                }

                Node& child = nodes_[child_id];
                child.parent         = cur;
                child.edge_key       = key;
                child.namespace_salt = (cur == kRootNode) ? namespace_salt : 0ULL;
                child.edge_tokens.assign(tokens.data() + pos, tokens.data() + aligned_len);
                child.depth_tokens = parent_depth + child.edge_tokens.size();
                child.prefix_hash  = radix_hash_chained(
                    parent_hash, child.edge_tokens.data(), child.edge_tokens.size(), chunk_tokens_);
                child.pin_count      = 0;
                child.self_pin_count = 0;
                child.lru_tick       = next_tick();
                child.ram_bytes      = ram_bytes;
                child.vram_bytes     = vram_bytes;
                child.payload        = std::move(payload);
                child.kv_page_id     = kv_page_id;
                child.disk_hash      = std::move(disk_hash);

                nodes_[cur].children.emplace(key, child_id);
                ++live_node_count_;
                total_ram_bytes_  += ram_bytes;
                total_vram_bytes_ += vram_bytes;

                add_to_evictable(child_id);
                touch_ancestors(cur);
                return child_id;
            }

            const NodeId child_id = it->second;
            if (cur == kRootNode && nodes_[child_id].namespace_salt != namespace_salt) {
                // Fail-closed on 64-bit hash collision across distinct namespace salts.
                return kInvalidNode;
            }
            const size_t common = common_chunk_prefix(
                nodes_[child_id].edge_tokens,
                tokens.data() + pos,
                aligned_len - pos);

            if (common == 0) {
                // Only reachable on an astronomically rare 64-bit hash collision for chunk_tokens > 1.
                // Refuse mutation rather than corrupting the colliding child edge.
                return kInvalidNode;
            }

            if (common == nodes_[child_id].edge_tokens.size()) {
                // Case B1: Full edge match — descend into `child_id`.
                pos += common;
                cur = child_id;
                continue;
            }

            // Case B2: Mid-edge split at offset `common` (0 < common < child.edge_tokens.size()).
            const NodeId split_id = alloc_node();
            const uint64_t parent_hash = (cur == kRootNode) ? namespace_salt : nodes_[cur].prefix_hash;
            const size_t parent_depth  = nodes_[cur].depth_tokens;

            // Split `child_id`'s edge into [0..common) for `split_id` and [common..end) for `child_id`.
            std::vector<int32_t> upper_tokens(
                nodes_[child_id].edge_tokens.begin(),
                nodes_[child_id].edge_tokens.begin() + static_cast<std::ptrdiff_t>(common));
            nodes_[child_id].edge_tokens.erase(
                nodes_[child_id].edge_tokens.begin(),
                nodes_[child_id].edge_tokens.begin() + static_cast<std::ptrdiff_t>(common));

            const uint64_t split_hash = radix_hash_chained(
                parent_hash, upper_tokens.data(), upper_tokens.size(), chunk_tokens_);
            const uint64_t lower_key = make_edge_key(nodes_[child_id].edge_tokens.data());
            const uint32_t inherited_pins = nodes_[child_id].pin_count;

            // Populate `split_id` (inserted between `cur` and `child_id`).
            Node& split_node = nodes_[split_id];
            split_node.parent         = cur;
            split_node.edge_key       = key;
            split_node.namespace_salt = (cur == kRootNode) ? namespace_salt : 0ULL;
            split_node.edge_tokens    = std::move(upper_tokens);
            split_node.depth_tokens   = parent_depth + common;
            split_node.prefix_hash    = split_hash;
            split_node.pin_count      = inherited_pins;
            split_node.self_pin_count = 0;
            split_node.lru_tick       = next_tick();
            split_node.ram_bytes      = 0;
            split_node.vram_bytes     = 0;
            split_node.payload        = std::nullopt;
            split_node.kv_page_id     = -1;
            split_node.disk_hash.clear();

            if (inherited_pins > 0) {
                ++pinned_nodes_;
            }

            // Reparent `child_id` under `split_id` (preserves child's subtree, pin counts,
            // prefix_hash, depth_tokens, payload, ram/vram bytes, kv_page_id, disk_hash, lru_tick).
            nodes_[cur].children[key]       = split_id;
            nodes_[child_id].parent         = split_id;
            nodes_[child_id].edge_key       = lower_key;
            nodes_[child_id].namespace_salt = 0ULL;
            nodes_[split_id].children.emplace(lower_key, child_id);
            ++live_node_count_;

            const size_t new_pos = pos + common;
            if (new_pos == aligned_len) {
                // Inserted prefix terminates right at the new internal split node.
                Node& sn = nodes_[split_id];
                sn.ram_bytes  = ram_bytes;
                sn.vram_bytes = vram_bytes;
                sn.payload    = std::move(payload);
                sn.kv_page_id = kv_page_id;
                sn.disk_hash  = std::move(disk_hash);
                total_ram_bytes_  += ram_bytes;
                total_vram_bytes_ += vram_bytes;
                touch_ancestors(cur);
                return split_id;
            }

            // Inserted prefix diverges at `new_pos`: attach new leaf sibling under `split_id`.
            const NodeId new_leaf_id = alloc_node();
            const uint64_t new_key   = make_edge_key(tokens.data() + new_pos);
            const uint64_t s_hash    = nodes_[split_id].prefix_hash;
            const size_t   s_depth   = nodes_[split_id].depth_tokens;

            Node& leaf = nodes_[new_leaf_id];
            leaf.parent       = split_id;
            leaf.edge_key     = new_key;
            leaf.edge_tokens.assign(tokens.data() + new_pos, tokens.data() + aligned_len);
            leaf.depth_tokens = s_depth + leaf.edge_tokens.size();
            leaf.prefix_hash  = radix_hash_chained(
                s_hash, leaf.edge_tokens.data(), leaf.edge_tokens.size(), chunk_tokens_);
            leaf.pin_count      = 0;
            leaf.self_pin_count = 0;
            leaf.lru_tick       = next_tick();
            leaf.ram_bytes      = ram_bytes;
            leaf.vram_bytes     = vram_bytes;
            leaf.payload        = std::move(payload);
            leaf.kv_page_id     = kv_page_id;
            leaf.disk_hash      = std::move(disk_hash);

            nodes_[split_id].children.emplace(new_key, new_leaf_id);
            ++live_node_count_;
            total_ram_bytes_  += ram_bytes;
            total_vram_bytes_ += vram_bytes;

            add_to_evictable(new_leaf_id);
            touch_ancestors(split_id);
            return new_leaf_id;
        }

        // Case C: Exact match on existing node `cur` — update payload, metadata, and byte accounting.
        Node& target = nodes_[cur];
        total_ram_bytes_  -= target.ram_bytes;
        total_vram_bytes_ -= target.vram_bytes;
        target.ram_bytes   = ram_bytes;
        target.vram_bytes  = vram_bytes;
        total_ram_bytes_  += ram_bytes;
        total_vram_bytes_ += vram_bytes;
        target.payload     = std::move(payload);
        target.kv_page_id  = kv_page_id;
        target.disk_hash   = std::move(disk_hash);
        touch_node(cur);
        touch_ancestors(target.parent);
        return cur;
    }

    // Walks the longest matching prefix of `tokens` (aligned to `chunk_tokens`), refreshing
    // LRU recency on every fully-matched node along the path.
    MatchResult match_longest(std::span<const int32_t> tokens, uint64_t namespace_salt = 0ULL) {
        MatchResult res;
        const size_t aligned_len = (tokens.size() / chunk_tokens_) * chunk_tokens_;
        if (aligned_len == 0) {
            ++misses_;
            return res;
        }

        NodeId cur = kRootNode;
        size_t pos = 0;

        while (pos < aligned_len) {
            const uint64_t key = make_edge_key_for_parent(cur, tokens.data() + pos, namespace_salt);
            auto it = nodes_[cur].children.find(key);
            if (it == nodes_[cur].children.end()) {
                break;
            }
            const NodeId child_id = it->second;
            if (cur == kRootNode && nodes_[child_id].namespace_salt != namespace_salt) {
                break;
            }
            const auto& edge = nodes_[child_id].edge_tokens;
            const size_t common = common_chunk_prefix(edge, tokens.data() + pos, aligned_len - pos);
            if (common == 0) {
                break;
            }
            res.matched_tokens += common;
            if (common < edge.size()) {
                // Partial mid-edge match: matched_tokens includes common prefix,
                // while deepest_node stays at the deepest fully-matched node (`cur`).
                break;
            }

            pos += common;
            cur = child_id;
            touch_node(cur);

            const Node& matched = nodes_[cur];
            res.deepest_node        = cur;
            res.deepest_node_tokens = matched.depth_tokens;
            if (matched.payload.has_value()) {
                res.deepest_with_payload_node = cur;
                res.matched_payload_tokens    = matched.depth_tokens;
            }
            if (matched.kv_page_id >= 0) {
                res.chain_page_ids.push_back(matched.kv_page_id);
            }
            if (!matched.disk_hash.empty()) {
                res.deepest_disk_hash = matched.disk_hash;
            }
        }

        if (res.deepest_node != kRootNode) {
            ++hits_;
        } else {
            ++misses_;
        }
        return res;
    }

    // Pins `node_id` and propagates pin counts up to root so active branches and their shared
    // ancestors can NEVER be evicted. Returns false if `node_id` is invalid, dead, or root.
    bool pin(NodeId node_id) {
        if (node_id == kRootNode || !is_alive(node_id)) {
            return false;
        }
        ++nodes_[node_id].self_pin_count;
        NodeId cur = node_id;
        while (cur != kInvalidNode && cur != kRootNode) {
            Node& n = nodes_[cur];
            if (n.pin_count == 0) {
                ++pinned_nodes_;
                if (n.in_evictable_set) {
                    remove_from_evictable(cur);
                }
            }
            ++n.pin_count;
            cur = n.parent;
        }
        return true;
    }

    // Releases one direct pin on `node_id` and decrements propagated pin counts up to root.
    // Promotes any newly unpinned leaf back into the evictable leaf set.
    // Returns false with zero mutation if `node_id` has no active direct pin.
    bool unpin(NodeId node_id) {
        if (node_id == kRootNode || !is_alive(node_id) || nodes_[node_id].self_pin_count == 0) {
            return false;
        }
        --nodes_[node_id].self_pin_count;
        NodeId cur = node_id;
        while (cur != kInvalidNode && cur != kRootNode) {
            Node& n = nodes_[cur];
            if (n.pin_count > 0) {
                --n.pin_count;
                if (n.pin_count == 0) {
                    --pinned_nodes_;
                    if (n.children.empty()) {
                        add_to_evictable(cur);
                    }
                }
            }
            cur = n.parent;
        }
        return true;
    }

    // Leaf-first LRU eviction: evicts ONLY nodes with `children.empty() && pin_count == 0`,
    // oldest `lru_tick` first, until `total_ram_bytes() <= max_ram_bytes &&
    // total_vram_bytes() <= max_vram_bytes` or no evictable leaves remain.
    // Promotes a parent to an evictable leaf as soon as its last child is evicted (if unpinned).
    // Invokes `on_evict_cb(evicted_node)` after detaching the node from the tree so pool stats
    // and invariants are already consistent inside the callback.
    template <typename EvictFn>
    size_t evict_to_budget(size_t max_ram_bytes, size_t max_vram_bytes, EvictFn&& on_evict_cb) {
        size_t evicted_count = 0;
        while ((total_ram_bytes_ > max_ram_bytes || total_vram_bytes_ > max_vram_bytes) &&
               !evictable_leaves_.empty())
        {
            const auto oldest_it = evictable_leaves_.begin();
            const NodeId victim_id = oldest_it->id;
            evictable_leaves_.erase(oldest_it);

            Node evicted = detach_and_free_leaf(victim_id);
            ++evicted_count;
            on_evict_cb(evicted);
        }
        return evicted_count;
    }

    size_t evict_to_budget(size_t max_ram_bytes, size_t max_vram_bytes) {
        return evict_to_budget(max_ram_bytes, max_vram_bytes, [](const Node&) {});
    }

    // Detaches weak VRAM page handles across all live nodes (enforcing `0 B` idle VRAM) while
    // retaining RAM payloads and L3 `disk_hash` metadata in the radix tree.
    template <typename ReleaseFn>
    size_t release_all_vram_handles(ReleaseFn&& on_release_cb) {
        size_t released = 0;
        for (size_t i = 1; i < nodes_.size(); ++i) {
            Node& n = nodes_[i];
            if (!n.alive) continue;
            if (n.kv_page_id >= 0 || n.vram_bytes > 0) {
                const Node snap = n;
                total_vram_bytes_ -= n.vram_bytes;
                n.vram_bytes = 0;
                n.kv_page_id = -1;
                ++released;
                on_release_cb(snap);
            }
        }
        return released;
    }

    // Clears the entire pool in leaf-first (post-order) order, invoking `on_evict_cb` on every
    // live non-root node (including pinned nodes) and guaranteeing `0 B` RAM & `0 B` VRAM.
    template <typename EvictFn>
    size_t clear(EvictFn&& on_evict_cb) {
        // Collect post-order traversal (children before parents) from root.
        std::vector<NodeId> post_order;
        post_order.reserve(live_node_count_);

        struct Frame {
            NodeId id;
            bool expanded;
        };
        std::vector<Frame> stack;
        stack.reserve(live_node_count_ + 1);
        for (const auto& kv : nodes_[kRootNode].children) {
            stack.push_back(Frame{kv.second, false});
        }
        while (!stack.empty()) {
            const Frame f = stack.back();
            stack.pop_back();
            if (f.expanded) {
                post_order.push_back(f.id);
            } else {
                stack.push_back(Frame{f.id, true});
                for (const auto& kv : nodes_[f.id].children) {
                    stack.push_back(Frame{kv.second, false});
                }
            }
        }

        // Reset root and pool state BEFORE firing callbacks so pool is already empty & consistent.
        std::vector<Node> evicted_nodes;
        evicted_nodes.reserve(post_order.size());
        for (const NodeId id : post_order) {
            evicted_nodes.push_back(std::move(nodes_[id]));
        }

        nodes_.clear();
        free_list_.clear();
        evictable_leaves_.clear();
        live_node_count_  = 0;
        pinned_nodes_     = 0;
        total_ram_bytes_  = 0;
        total_vram_bytes_ = 0;
        init_root();

        for (auto& evicted : evicted_nodes) {
            on_evict_cb(evicted);
        }
        return evicted_nodes.size();
    }

    size_t clear() {
        return clear([](const Node&) {});
    }

    // Comprehensive structural invariant verifier (intended for L0 unit & stress tests).
    bool verify_invariants() const noexcept {
        if (nodes_.empty()) return false;
        const Node& root = nodes_[kRootNode];
        if (!root.alive || root.id != kRootNode || root.parent != kInvalidNode ||
            !root.edge_tokens.empty() || root.depth_tokens != 0 || root.prefix_hash != 0 ||
            root.pin_count != 0 || root.self_pin_count != 0 || root.ram_bytes != 0 ||
            root.vram_bytes != 0 || root.in_evictable_set)
        {
            return false;
        }

        size_t alive_non_root = 0;
        size_t sum_ram        = 0;
        size_t sum_vram       = 0;
        size_t pinned_cnt     = 0;
        size_t evictable_cnt  = 0;

        for (size_t i = 1; i < nodes_.size(); ++i) {
            const Node& n = nodes_[i];
            if (!n.alive) {
                if (n.in_evictable_set) return false;
                continue;
            }
            ++alive_non_root;
            if (n.id != static_cast<NodeId>(i)) return false;
            if (n.parent >= nodes_.size() || !nodes_[n.parent].alive) return false;
            if (n.edge_tokens.empty() || (n.edge_tokens.size() % chunk_tokens_) != 0) return false;
            if (n.parent != kRootNode && n.namespace_salt != 0ULL) return false;
            if (n.edge_key != make_edge_key_for_parent(n.parent, n.edge_tokens.data(), n.namespace_salt)) return false;

            const Node& p = nodes_[n.parent];
            auto pit = p.children.find(n.edge_key);
            if (pit == p.children.end() || pit->second != n.id) return false;

            if (n.depth_tokens != p.depth_tokens + n.edge_tokens.size()) return false;
            const uint64_t parent_seed = (n.parent == kRootNode) ? n.namespace_salt : p.prefix_hash;
            const uint64_t expected_hash = radix_hash_chained(
                parent_seed, n.edge_tokens.data(), n.edge_tokens.size(), chunk_tokens_);
            if (n.prefix_hash != expected_hash) return false;

            uint64_t child_pin_sum = 0;
            for (const auto& ckv : n.children) {
                const NodeId cid = ckv.second;
                if (cid == kRootNode || cid >= nodes_.size() || !nodes_[cid].alive) return false;
                if (nodes_[cid].parent != n.id || nodes_[cid].edge_key != ckv.first) return false;
                child_pin_sum += nodes_[cid].pin_count;
            }
            if (static_cast<uint64_t>(n.pin_count) !=
                static_cast<uint64_t>(n.self_pin_count) + child_pin_sum)
            {
                return false;
            }

            if (n.pin_count > 0) ++pinned_cnt;
            sum_ram  += n.ram_bytes;
            sum_vram += n.vram_bytes;

            const bool should_be_evictable = (n.children.empty() && n.pin_count == 0);
            if (n.in_evictable_set != should_be_evictable) return false;
            if (should_be_evictable) {
                ++evictable_cnt;
                if (evictable_leaves_.find(EvictKey{n.lru_tick, n.id}) == evictable_leaves_.end()) {
                    return false;
                }
            }
        }

        // Verify root children symmetry.
        for (const auto& ckv : root.children) {
            const NodeId cid = ckv.second;
            if (cid == kRootNode || cid >= nodes_.size() || !nodes_[cid].alive) return false;
            if (nodes_[cid].parent != kRootNode || nodes_[cid].edge_key != ckv.first) return false;
        }

        if (alive_non_root != live_node_count_) return false;
        if (sum_ram != total_ram_bytes_) return false;
        if (sum_vram != total_vram_bytes_) return false;
        if (pinned_cnt != pinned_nodes_) return false;
        if (evictable_cnt != evictable_leaves_.size()) return false;

        // Verify evictable_leaves_ has no stale entries.
        for (const EvictKey& ek : evictable_leaves_) {
            if (ek.id == kRootNode || ek.id >= nodes_.size()) return false;
            const Node& n = nodes_[ek.id];
            if (!n.alive || !n.in_evictable_set || n.lru_tick != ek.lru_tick ||
                !n.children.empty() || n.pin_count != 0)
            {
                return false;
            }
        }

        // Verify free_list_ disjointness and arena accounting.
        if (1u + live_node_count_ + free_list_.size() != nodes_.size()) return false;
        std::vector<uint8_t> seen_free(nodes_.size(), 0);
        for (const NodeId fid : free_list_) {
            if (fid == kRootNode || fid >= nodes_.size() || nodes_[fid].alive || seen_free[fid]) {
                return false;
            }
            seen_free[fid] = 1;
        }

        // Reachability check from root (no cycles, no orphaned subtrees).
        std::vector<uint8_t> visited(nodes_.size(), 0);
        std::vector<NodeId> stack;
        stack.push_back(kRootNode);
        visited[kRootNode] = 1;
        size_t visited_count = 0;
        while (!stack.empty()) {
            const NodeId u = stack.back();
            stack.pop_back();
            ++visited_count;
            for (const auto& ckv : nodes_[u].children) {
                const NodeId v = ckv.second;
                if (visited[v]) return false;
                visited[v] = 1;
                stack.push_back(v);
            }
        }
        return visited_count == (1u + live_node_count_);
    }

private:
    struct EvictKey {
        uint64_t lru_tick = 0;
        NodeId id = kInvalidNode;
        bool operator<(const EvictKey& o) const noexcept {
            return (lru_tick != o.lru_tick) ? (lru_tick < o.lru_tick) : (id < o.id);
        }
    };

    void init_root() {
        Node root;
        root.id           = kRootNode;
        root.parent       = kInvalidNode;
        root.depth_tokens = 0;
        root.prefix_hash  = 0;
        root.alive        = true;
        nodes_.push_back(std::move(root));
    }

    uint64_t next_tick() noexcept {
        return ++tick_counter_;
    }

    uint64_t make_edge_key(const int32_t* first_chunk) const noexcept {
        if (chunk_tokens_ == 1u) {
            return static_cast<uint64_t>(static_cast<uint32_t>(first_chunk[0]));
        }
        return radix_hash_prefix_block(0ULL, first_chunk, chunk_tokens_);
    }

    uint64_t make_edge_key_for_parent(NodeId parent_id, const int32_t* first_chunk, uint64_t namespace_salt) const noexcept {
        if (parent_id != kRootNode || namespace_salt == 0ULL) {
            return make_edge_key(first_chunk);
        }
        return radix_hash_prefix_block(namespace_salt ^ 0x544C5F4544474531ULL, first_chunk, chunk_tokens_);
    }

    size_t common_chunk_prefix(
        const std::vector<int32_t>& edge,
        const int32_t* query,
        size_t query_len) const noexcept
    {
        const size_t max_cmp = (std::min)(edge.size(), query_len);
        size_t common = 0;
        while (common + chunk_tokens_ <= max_cmp &&
               std::equal(edge.data() + common,
                          edge.data() + common + chunk_tokens_,
                          query + common))
        {
            common += chunk_tokens_;
        }
        return common;
    }

    NodeId alloc_node() {
        NodeId id = kInvalidNode;
        if (!free_list_.empty()) {
            id = free_list_.back();
            free_list_.pop_back();
            nodes_[id] = Node{};
        } else {
            id = static_cast<NodeId>(nodes_.size());
            nodes_.emplace_back();
        }
        nodes_[id].id    = id;
        nodes_[id].alive = true;
        return id;
    }

    void free_node(NodeId id) {
        nodes_[id] = Node{};
        nodes_[id].id    = kInvalidNode;
        nodes_[id].alive = false;
        free_list_.push_back(id);
    }

    void add_to_evictable(NodeId id) {
        Node& n = nodes_[id];
        if (!n.in_evictable_set && id != kRootNode && n.children.empty() && n.pin_count == 0) {
            evictable_leaves_.insert(EvictKey{n.lru_tick, id});
            n.in_evictable_set = true;
        }
    }

    void remove_from_evictable(NodeId id) {
        Node& n = nodes_[id];
        if (n.in_evictable_set) {
            evictable_leaves_.erase(EvictKey{n.lru_tick, id});
            n.in_evictable_set = false;
        }
    }

    void touch_node(NodeId id) {
        if (id == kRootNode || !is_alive(id)) return;
        Node& n = nodes_[id];
        const bool was_evictable = n.in_evictable_set;
        if (was_evictable) {
            evictable_leaves_.erase(EvictKey{n.lru_tick, id});
        }
        n.lru_tick = next_tick();
        if (was_evictable) {
            evictable_leaves_.insert(EvictKey{n.lru_tick, id});
        }
    }

    void touch_ancestors(NodeId start_id) {
        NodeId cur = start_id;
        while (cur != kInvalidNode && cur != kRootNode) {
            touch_node(cur);
            cur = nodes_[cur].parent;
        }
    }

    // Assumes `victim_id` has ALREADY been removed from `evictable_leaves_`.
    Node detach_and_free_leaf(NodeId victim_id) {
        Node& victim = nodes_[victim_id];
        victim.in_evictable_set = false;
        const NodeId parent_id  = victim.parent;
        const uint64_t ekey     = victim.edge_key;

        if (parent_id != kInvalidNode && is_alive(parent_id)) {
            nodes_[parent_id].children.erase(ekey);
        }

        total_ram_bytes_  -= victim.ram_bytes;
        total_vram_bytes_ -= victim.vram_bytes;
        --live_node_count_;

        Node evicted = std::move(victim);
        free_node(victim_id);

        // Promote parent to evictable leaf if its last child was evicted and it is unpinned.
        if (parent_id != kInvalidNode && parent_id != kRootNode && is_alive(parent_id)) {
            if (nodes_[parent_id].children.empty() && nodes_[parent_id].pin_count == 0) {
                add_to_evictable(parent_id);
            }
        }

        return evicted;
    }

    size_t chunk_tokens_ = 1u;
    std::vector<Node> nodes_;
    std::vector<NodeId> free_list_;
    std::set<EvictKey> evictable_leaves_;
    size_t live_node_count_  = 0;
    size_t pinned_nodes_     = 0;
    size_t total_ram_bytes_  = 0;
    size_t total_vram_bytes_ = 0;
    uint64_t tick_counter_   = 0;
    uint64_t hits_           = 0;
    uint64_t misses_         = 0;
};

} // namespace optc
