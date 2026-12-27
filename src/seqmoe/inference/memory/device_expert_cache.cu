// Offloading steps of the router hook. The Python side is in device_expert_cache.py, and
// hook_qwen3.py defines the order of the calls. Each layer runs the steps in these kernels:
//
//   before_load_kernel   Step 2  advance_clock
//                        Step 3  settle_prefetch
//                        Step 4  lookup
//                        Step 5  unpin_locked
//                        Step 6  alloc_miss
//   miss_load_kernel     Step 6  the load itself (miss_loader.cu)
//   prefetch_kernel      Step 7  only on the last layer of a predictor's layer range
//   after_load_kernel    Step 8  unpin_active
//                        Step 9  map_slots
//
// All kernels run on the compute stream between the router and the experts of a layer, so a slot is
// never reused while a queued experts kernel still reads it. Nothing in the sequence allocates
// memory or synchronizes with the host, so it can be captured into a CUDA graph. Every kernel
// except miss_load_kernel is a single block.
//
// Buffers shared with the prefetch worker, in pinned and mapped host memory (prefetch_worker.py):
//
//   gen_pos                    written by advance_clock, read by the worker
//   pause_for_miss             set by alloc_miss, cleared by unpin_active
//   generated_prefetch_tasks   written by prefetch_kernel: payload, fence, ticket; then `tasks_seq`
//   finished_prefetch_tasks    written by the worker, read by settle_prefetch;
//                              one word per slot, `ticket << 1 | dropped`
//
// On the GPU side, only these kernels write to the buffers. No torch copy does, which keeps the
// copy engine free for the prefetch transfers.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace {

using u64 = unsigned long long;  // the 64-bit type supported by min() and __shfl_xor_sync()

constexpr int kThreads = 1024;
constexpr int kWarps = kThreads / 32;
constexpr unsigned kFullMask = 0xffffffffu;

// Victim selection holds the keys of all slots in registers, up to 8 per thread.
constexpr int kMaxSlotsPerThread = 8;
constexpr int kMaxSlots = kThreads * kMaxSlotsPerThread;
// Up to this many victims are selected by repeated argmin, more by radix select.
constexpr int kSmallK = 8;

// Slot states.
constexpr int32_t kUnused = 0;   // unbound, empty
constexpr int32_t kUsed = 1;     // bound, evictable
constexpr int32_t kFetch = 2;    // unbound, transfer in flight, not evictable
constexpr int32_t kCompute = 3;  // bound, held for computation, not evictable

// Sticky error flags, read once per request by DeviceExpertCache.check_errors.
constexpr int kErrAllocExhausted = 0;
constexpr int kErrUnboundExpert = 1;
constexpr int kNumErr = 2;

// Hit statistics, accumulated by lookup and cleared for each request by DeviceCacheOps.reset.
// Lookups count the distinct active experts of each layer, hits count those already bound.
constexpr int kStatPrefillHits = 0;
constexpr int kStatPrefillLookups = 1;
constexpr int kStatDecodeHits = 2;
constexpr int kStatDecodeLookups = 3;
constexpr int kNumStats = 4;

// Layout of a generated_prefetch_tasks record in int32 words.
constexpr int kTaskWords = 4;
constexpr int kTaskGid = 0;
constexpr int kTaskGenPos = 1;
constexpr int kTaskConf = 2;    // float32, bit-cast
constexpr int kTaskTicket = 3;  // written last

// Victim keys, see victim_key.
constexpr u64 kNoKey = ~0ull;
constexpr int kSlotBits = 20;
constexpr u64 kSlotMask = (1ull << kSlotBits) - 1;

// Maximum number of resident expert parameters. They are not offloaded (`skip_offload_params` in
// MODEL_CONFIG, e.g. block-FP8 scales): the device holds them for all experts, and step 9 copies
// those of the active experts into the slot table read by the experts module.
constexpr int kMaxResidentBanks = 4;

struct Params {
  // The cache tables.
  int32_t* e2s;           // [layer_num * num_experts] global expert id -> slot, -1 unbound
  int32_t* s2e;           // [num_slots] slot -> global expert id, -1 unbound
  int32_t* slot_state;    // [num_slots]
  const float* priority;  // [layer_num * num_experts] eviction priority, higher is kept
  int32_t* err;           // [kNumErr]

  // The global clock.
  int64_t* step_idx;      // [1] forward passes so far (the prefill is step 1)
  int32_t* current_pos;   // [1] step_idx * layer_num + layer_idx, device copy of gen_pos

  // The active experts of the current layer, written by step 4 and read by steps 5, 8 and 9.
  int32_t* active;        // [num_experts] 0 / 1

  // Hit statistics, written by step 4.
  int64_t* hit_stats;     // [kNumStats]

  // Predictor recall: the experts predicted for the next step of each layer, best first, and how
  // often the expert at each rank was active. Updated by step 4 during decoding only.
  const int32_t* ranked_preds;  // [layer_num, num_ranks] expert ids, -1 if none
  int64_t* rank_hits;           // [num_ranks]

  // The request buffer of the miss loader: [0, E) global expert ids, [E, 2E) slots, [2E] count.
  int32_t* miss;

  // The prefetch protocol, device side.
  int32_t* prefetch_locked;  // [layer_num, preds_topk] experts held by the last plan, -1 if none
  int32_t* ticket_of_slot;   // [num_slots] ticket a FETCH slot waits for, 0 otherwise
  int32_t* next_ticket;      // [1] last ticket handed out
  int32_t* pending_gid;      // [num_slots] global id of the expert a FETCH slot is receiving
  int32_t* pending_pos;      // [num_slots] position at which that expert is needed

  // The prefetch protocol, shared region in pinned and mapped host memory.
  int32_t* gen_pos;
  int32_t* pause_for_miss;
  int32_t* tasks_seq;
  int32_t* tasks;
  const int32_t* finished;

  // The resident expert parameters, used by step 9. Each bank has a master table with one row per
  // global expert id and a slot table read by the experts module. Rows consist of 16-byte words.
  const uint4* resident_master[kMaxResidentBanks];  // [layer_num * num_experts, words]
  uint4* resident_slots[kMaxResidentBanks];         // [num_slots, words]
  int32_t resident_words[kMaxResidentBanks];
  int32_t n_resident;

  int32_t layer_num;
  int32_t num_experts;
  int32_t num_slots;
  int32_t preds_topk;
  int32_t num_ranks;
};

// ------------------------------------------------------------------ Helpers

// Volatile accesses to mapped host memory, which are never cached.
__device__ __forceinline__ int32_t load_volatile(const int32_t* p) {
  return *reinterpret_cast<const volatile int32_t*>(p);
}

__device__ __forceinline__ void store_volatile(int32_t* p, int32_t v) {
  *reinterpret_cast<volatile int32_t*>(p) = v;
}

// Computes the exclusive prefix sum of one int per thread across the block. Every thread must call
// it.
__device__ int block_exclusive_scan(int v, int& total) {
  __shared__ int warp_sums[kWarps];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;

  int x = v;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int y = __shfl_up_sync(kFullMask, x, off);
    if (lane >= off) x += y;
  }
  if (lane == 31) warp_sums[warp] = x;
  __syncthreads();

  if (warp == 0) {
    int s = lane < kWarps ? warp_sums[lane] : 0;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int y = __shfl_up_sync(kFullMask, s, off);
      if (lane >= off) s += y;
    }
    if (lane < kWarps) warp_sums[lane] = s;
  }
  __syncthreads();

  const int prefix = (warp > 0 ? warp_sums[warp - 1] : 0) + x - v;
  total = warp_sums[kWarps - 1];
  __syncthreads();  // warp_sums is reused by the next call
  return prefix;
}

// Returns the minimum of one key per thread across the block. Every thread must call it.
__device__ u64 block_min(u64 v) {
  __shared__ u64 warp_min[kWarps];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = min(v, __shfl_xor_sync(kFullMask, v, off));
  if (lane == 0) warp_min[warp] = v;
  __syncthreads();

  if (warp == 0) {
    v = lane < kWarps ? warp_min[lane] : kNoKey;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = min(v, __shfl_xor_sync(kFullMask, v, off));
    if (lane == 0) warp_min[0] = v;
  }
  __syncthreads();
  v = warp_min[0];
  __syncthreads();
  return v;
}

// Maps a float to a uint32 with the same ordering.
__device__ __forceinline__ uint32_t order_float(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Encodes the eviction cost of `slot` as the key [class][priority][slot]. UNUSED slots come first,
// followed by USED slots in the order of their expert's priority (probabilistic Belady). FETCH and
// COMPUTE slots are never candidates. The slot bits make the keys distinct and break ties towards
// the lowest slot.
__device__ __forceinline__ u64 victim_key(const Params& p, int slot) {
  const int32_t state = p.slot_state[slot];
  if (state == kUnused) return static_cast<u64>(slot);
  if (state == kUsed) {
    const int32_t gid = p.s2e[slot];
    const float prio = gid >= 0 ? p.priority[gid] : 0.f;
    return (1ull << 62) | (static_cast<u64>(order_float(prio)) << kSlotBits) |
           static_cast<u64>(slot);
  }
  return kNoKey;
}

// Returns the k-th smallest key in the block (1-based), by radix select on 8-bit digits from the
// most significant one down.
__device__ u64 radix_kth(const u64 (&keys)[kMaxSlotsPerThread], int k) {
  __shared__ int hist[256];
  __shared__ int sel_digit;
  __shared__ int sel_below;

  u64 prefix = 0;
  u64 mask = 0;
  int rank = k;
  for (int shift = 56; shift >= 0; shift -= 8) {
    for (int b = threadIdx.x; b < 256; b += kThreads) hist[b] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kMaxSlotsPerThread; ++j) {
      if (keys[j] != kNoKey && (keys[j] & mask) == prefix) {
        atomicAdd(&hist[(keys[j] >> shift) & 0xff], 1);
      }
    }
    __syncthreads();

    if (threadIdx.x < 32) {
      // Lane l owns the bins [8l, 8l + 8).
      const int lane = threadIdx.x;
      int local[8];
      int sum = 0;
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        local[b] = hist[lane * 8 + b];
        sum += local[b];
      }
      int incl = sum;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(kFullMask, incl, off);
        if (lane >= off) incl += y;
      }
      const int excl = incl - sum;
      if (excl < rank && rank <= incl) {
        int below = excl;
        for (int b = 0; b < 8; ++b) {
          if (rank <= below + local[b]) {
            sel_digit = lane * 8 + b;
            sel_below = below;
            break;
          }
          below += local[b];
        }
      }
    }
    __syncthreads();
    prefix |= static_cast<u64>(sel_digit) << shift;
    mask |= 0xffull << shift;
    rank -= sel_below;
    __syncthreads();  // sel_digit / sel_below are rewritten by the next pass
  }
  return prefix;
}

// Writes the k slots with the lowest eviction cost to out[0, k), where k <= kThreads. If there are
// fewer candidates, the remaining entries are -1. Returns the number of slots found. Every thread
// must call it.
__device__ int select_victims(const Params& p, int k, int* out) {
  u64 keys[kMaxSlotsPerThread];
  int mine = 0;
#pragma unroll
  for (int j = 0; j < kMaxSlotsPerThread; ++j) {
    const int slot = static_cast<int>(threadIdx.x) + j * kThreads;
    keys[j] = slot < p.num_slots ? victim_key(p, slot) : kNoKey;
    mine += keys[j] != kNoKey;
  }
  int n_candidates;
  block_exclusive_scan(mine, n_candidates);
  const int found = min(k, n_candidates);

  if (found <= kSmallK) {
    // Small k, typical of decoding: repeated argmin.
    for (int i = 0; i < found; ++i) {
      u64 m = kNoKey;
#pragma unroll
      for (int j = 0; j < kMaxSlotsPerThread; ++j) m = min(m, keys[j]);
      m = block_min(m);
#pragma unroll
      for (int j = 0; j < kMaxSlotsPerThread; ++j) {
        if (keys[j] == m) keys[j] = kNoKey;
      }
      if (threadIdx.x == 0) out[i] = static_cast<int>(m & kSlotMask);
    }
  } else {
    // Take all candidates, or the k smallest.
    const u64 threshold = found == n_candidates ? kNoKey - 1 : radix_kth(keys, found);
    int take = 0;
#pragma unroll
    for (int j = 0; j < kMaxSlotsPerThread; ++j) take += keys[j] != kNoKey && keys[j] <= threshold;
    int total;
    int pos = block_exclusive_scan(take, total);
#pragma unroll
    for (int j = 0; j < kMaxSlotsPerThread; ++j) {
      if (keys[j] != kNoKey && keys[j] <= threshold) out[pos++] = static_cast<int>(keys[j] & kSlotMask);
    }
  }
  for (int i = found + static_cast<int>(threadIdx.x); i < k; i += kThreads) out[i] = -1;
  __syncthreads();
  return found;
}

// Evicts the expert bound to `slot`, if any, by clearing its entries in e2s and s2e.
__device__ __forceinline__ void unbind_if_used(const Params& p, int slot) {
  if (p.slot_state[slot] == kUsed) {
    const int32_t old = p.s2e[slot];
    if (old >= 0) p.e2s[old] = -1;
    p.s2e[slot] = -1;
  }
}

// ------------------------------------------------------------------ Steps

// Every thread of the block calls every step. The steps communicate through the tables, so the
// kernels must place a __syncthreads() between them.

// Step 2: advances the global clock, gen_pos = step_idx * layer_num + layer_idx. The clock is
// written on the device, so it follows the progress of the GPU. `current_pos` is its device copy.
__device__ void advance_clock(const Params& p, int layer_idx) {
  if (threadIdx.x != 0) return;
  int64_t step = *p.step_idx;
  if (layer_idx == 0) {
    step += 1;
    *p.step_idx = step;
  }
  const int32_t now = static_cast<int32_t>(step * p.layer_num + layer_idx);
  *p.current_pos = now;
  store_volatile(p.gen_pos, now);
}

// Step 3: settles the finished prefetches. Experts that arrived in time are bound and held
// (COMPUTE), late ones are bound as USED, and redundant or dropped ones free their slot. A FETCH
// slot is settled only if its finished word carries the ticket of its task.
__device__ void settle_prefetch(const Params& p) {
  const int32_t now = *p.current_pos;
  for (int slot = threadIdx.x; slot < p.num_slots; slot += kThreads) {
    if (p.slot_state[slot] != kFetch) continue;
    const int32_t expected = p.ticket_of_slot[slot];
    if (expected <= 0) continue;
    const int32_t word = load_volatile(p.finished + slot);
    if ((word >> 1) != expected) continue;

    p.ticket_of_slot[slot] = 0;
    if (word & 1) {  // dropped by the worker
      p.slot_state[slot] = kUnused;
      continue;
    }
    const int32_t gid = p.pending_gid[slot];
    // The expert has already been bound by another load, so this copy is redundant.
    if (atomicCAS(p.e2s + gid, -1, slot) != -1) {
      p.slot_state[slot] = kUnused;
      continue;
    }
    p.s2e[slot] = gid;
    p.slot_state[slot] = p.pending_pos[slot] >= now ? kCompute : kUsed;
  }
}

// Step 4: looks up the active experts of the layer. Hits are held (COMPUTE), and misses are written
// to the request buffer of the miss loader. The step also accumulates the hit statistics,
// separately for prefill and decode, and the ranks at which the active experts were predicted.
__device__ void lookup(const Params& p, int layer_idx, const int64_t* router_indices, int n) {
  __shared__ int act[kThreads];
  const int E = p.num_experts;
  for (int e = threadIdx.x; e < E; e += kThreads) act[e] = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < n; i += kThreads) {
    const int64_t e = router_indices[i];
    if (e >= 0 && e < E) act[e] = 1;
  }
  __syncthreads();

  int is_miss = 0;
  int32_t gid = -1;
  if (static_cast<int>(threadIdx.x) < E) {
    const int a = act[threadIdx.x];
    p.active[threadIdx.x] = a;
    if (a) {
      gid = layer_idx * E + static_cast<int>(threadIdx.x);
      const int32_t slot = p.e2s[gid];
      if (slot >= 0) {
        if (p.slot_state[slot] == kUsed) p.slot_state[slot] = kCompute;
      } else {
        is_miss = 1;
      }
    }
  }
  const bool is_prefill = *p.step_idx == 1;
  // Each rank is updated by a single thread, so no atomics are needed.
  if (!is_prefill && static_cast<int>(threadIdx.x) < p.num_ranks) {
    const int32_t e = p.ranked_preds[layer_idx * p.num_ranks + static_cast<int>(threadIdx.x)];
    if (e >= 0 && e < E && act[e]) p.rank_hits[threadIdx.x] += 1;
  }

  int n_miss;
  const int pos = block_exclusive_scan(is_miss, n_miss);
  if (is_miss) p.miss[pos] = gid;
  int n_active;
  block_exclusive_scan(gid >= 0 ? 1 : 0, n_active);
  if (threadIdx.x == 0) {
    p.miss[2 * E] = n_miss;
    // The kernel is a single block and ordered by the stream, so no atomics are needed.
    p.hit_stats[is_prefill ? kStatPrefillHits : kStatDecodeHits] += n_active - n_miss;
    p.hit_stats[is_prefill ? kStatPrefillLookups : kStatDecodeLookups] += n_active;
  }
}

// Step 5: releases the experts predicted for this layer that the router did not select.
__device__ void unpin_locked(const Params& p, int layer_idx) {
  const int j = threadIdx.x;
  if (j >= p.preds_topk) return;
  // Skip the -1 padding before adding the base of the layer.
  const int32_t e = p.prefetch_locked[layer_idx * p.preds_topk + j];
  if (e < 0 || e >= p.num_experts) return;
  if (p.active[e]) return;
  const int32_t slot = p.e2s[layer_idx * p.num_experts + e];
  if (slot >= 0 && p.slot_state[slot] == kCompute) p.slot_state[slot] = kUsed;
}

// Step 6: allocates, binds and holds a slot for every miss, and writes the slots to the request
// buffer read by the load kernel. If there are misses, the prefetch worker is paused until step 8.
__device__ void alloc_miss(const Params& p) {
  __shared__ int victims[kThreads];
  const int E = p.num_experts;
  const int n = p.miss[2 * E];
  if (n <= 0) return;

  select_victims(p, n, victims);

  const int i = threadIdx.x;
  if (i < n) {
    const int32_t gid = p.miss[i];
    const int victim = victims[i];
    p.miss[E + i] = victim;
    if (victim < 0) {
      // No slot is available: record an error. The load kernel skips the slot -1.
      atomicOr(p.err + kErrAllocExhausted, 1);
    } else {
      unbind_if_used(p, victim);
      p.e2s[gid] = victim;
      p.s2e[victim] = gid;
      p.slot_state[victim] = kCompute;
    }
  }
  if (threadIdx.x == 0) {
    store_volatile(p.pause_for_miss, 1);
    __threadfence_system();
  }
}

// Step 7: prefetches the predicted experts, on the last layer of a predictor's layer range
// [lo, hi). A resident expert is held for the next step. A missing one gets a FETCH slot and a task
// for the prefetch worker. Each task record is published as payload, fence and ticket, and the
// doorbell follows after the last one.
__global__ void prefetch_kernel(Params p, int layer_idx, int lo, int hi,
                                const int64_t* indices, const float* conf) {
  __shared__ int victims[kThreads];
  const int topk = p.preds_topk;
  const int E = p.num_experts;
  const int total = (hi - lo) * topk;
  const int c = threadIdx.x;

  int is_miss = 0;
  int32_t gid = -1;
  int target_layer = -1;
  float confidence = 0.f;
  if (c < total) {
    target_layer = lo + c / topk;
    const int32_t e = static_cast<int32_t>(indices[c]);
    confidence = conf[c];
    p.prefetch_locked[lo * topk + c] = e;
    if (e >= 0 && e < E) {
      gid = target_layer * E + e;
      const int32_t slot = p.e2s[gid];
      if (slot >= 0) {
        // An active expert of this layer is already COMPUTE, and step 8 keeps it held.
        if (p.slot_state[slot] == kUsed) p.slot_state[slot] = kCompute;
      } else {
        is_miss = 1;
      }
    }
  }
  // All holds must be visible in slot_state before victims are selected.
  __syncthreads();

  int n_miss;
  const int rank = block_exclusive_scan(is_miss, n_miss);
  if (n_miss == 0) return;

  const int32_t base = *p.next_ticket;
  const int64_t step = *p.step_idx;
  select_victims(p, n_miss, victims);

  if (is_miss) {
    const int victim = victims[rank];
    if (victim < 0) {
      atomicOr(p.err + kErrAllocExhausted, 1);
    } else {
      unbind_if_used(p, victim);
      p.slot_state[victim] = kFetch;
      // The deadline is the layer of the expert in the next step.
      const int32_t pos = static_cast<int32_t>((step + 1) * p.layer_num + target_layer);
      const int32_t ticket = base + 1 + rank;
      p.ticket_of_slot[victim] = ticket;
      p.pending_gid[victim] = gid;
      p.pending_pos[victim] = pos;

      int32_t* record = p.tasks + static_cast<int64_t>(victim) * kTaskWords;
      store_volatile(record + kTaskGid, gid);
      store_volatile(record + kTaskGenPos, pos);
      store_volatile(record + kTaskConf, __float_as_int(confidence));
      __threadfence_system();
      store_volatile(record + kTaskTicket, ticket);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const int32_t last = base + n_miss;
    *p.next_ticket = last;
    __threadfence_system();
    store_volatile(p.tasks_seq, last);
  }
}

// Step 8: releases the active experts of the layer, except those predicted for the next step, and
// resumes the prefetch worker.
__device__ void unpin_active(const Params& p, int layer_idx, bool is_trigger) {
  if (threadIdx.x == 0) {
    store_volatile(p.pause_for_miss, 0);
    __threadfence_system();
  }
  const int e = threadIdx.x;
  if (e >= p.num_experts || !p.active[e]) return;
  if (is_trigger) {
    const int32_t* row = p.prefetch_locked + layer_idx * p.preds_topk;
    for (int j = 0; j < p.preds_topk; ++j) {
      if (row[j] == e) return;
    }
  }
  const int32_t slot = p.e2s[layer_idx * p.num_experts + e];
  if (slot >= 0 && p.slot_state[slot] == kCompute) p.slot_state[slot] = kUsed;
}

// Step 9: maps router_indices from expert ids to slot ids, in place. An unbound expert records an
// error and is mapped to slot 0. The step also copies the resident parameters of the active experts
// from the master tables to their slots. For small n (decode), one warp handles each entry.
// Otherwise, the active experts are compacted and each is copied once.
__device__ void map_slots(const Params& p, int layer_idx, int64_t* router_indices, int n) {
  const int E = p.num_experts;

  if (p.n_resident > 0 && n <= kWarps) {  // same outcome for all threads
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= n) return;
    const int64_t e = router_indices[warp];
    int32_t gid = -1, slot = -1;
    if (e >= 0 && e < E) {
      gid = layer_idx * E + static_cast<int>(e);
      slot = p.e2s[gid];
    }
    if (slot >= 0) {  // repeated experts write identical rows, which is harmless
      for (int b = 0; b < p.n_resident; ++b) {
        const int words = p.resident_words[b];
        for (int w = lane; w < words; w += 32)
          p.resident_slots[b][static_cast<int64_t>(slot) * words + w] =
              p.resident_master[b][static_cast<int64_t>(gid) * words + w];
      }
    }
    __syncwarp();  // all lanes must read router_indices[warp] before it is overwritten
    if (lane == 0) {
      if (slot < 0) {
        atomicOr(p.err + kErrUnboundExpert, 1);
        slot = 0;
      }
      router_indices[warp] = slot;
    }
    return;
  }

  for (int i = threadIdx.x; i < n; i += kThreads) {
    const int64_t e = router_indices[i];
    int32_t slot = -1;
    if (e >= 0 && e < E) slot = p.e2s[layer_idx * E + static_cast<int>(e)];
    if (slot < 0) {
      atomicOr(p.err + kErrUnboundExpert, 1);
      slot = 0;
    }
    router_indices[i] = slot;
  }

  if (p.n_resident == 0) return;  // same outcome for all threads, as the scan below requires

  __shared__ int32_t take_gid[kThreads];
  __shared__ int32_t take_slot[kThreads];
  int32_t gid = -1, slot = -1;
  if (static_cast<int>(threadIdx.x) < E && p.active[threadIdx.x]) {
    gid = layer_idx * E + static_cast<int>(threadIdx.x);
    slot = p.e2s[gid];  // skipped below if unbound; the error is already recorded
  }
  int n_take;
  const int pos = block_exclusive_scan(slot >= 0 ? 1 : 0, n_take);
  if (slot >= 0) {
    take_gid[pos] = gid;
    take_slot[pos] = slot;
  }
  __syncthreads();

  for (int b = 0; b < p.n_resident; ++b) {
    const int words = p.resident_words[b];
    for (int i = threadIdx.x; i < n_take * words; i += kThreads) {
      const int r = i / words;
      const int w = i - r * words;
      p.resident_slots[b][static_cast<int64_t>(take_slot[r]) * words + w] =
          p.resident_master[b][static_cast<int64_t>(take_gid[r]) * words + w];
    }
  }
}

// ------------------------------------------------------------------ Kernels

// Steps 2-6, up to the load of the misses. Steps 3 and 5 are needed only with prefetching.
__global__ void before_load_kernel(Params p, int layer_idx, const int64_t* router_indices, int n,
                                   bool is_prefetch) {
  // Step 2: advance the global clock.
  advance_clock(p, layer_idx);
  __syncthreads();

  // Step 3: settle the prefetches finished by the worker.
  if (is_prefetch) settle_prefetch(p);
  __syncthreads();

  // Step 4: look up the active experts, hold the hits and list the misses.
  lookup(p, layer_idx, router_indices, n);
  __syncthreads();

  // Step 5: release the predicted experts that the router did not select.
  if (is_prefetch) unpin_locked(p, layer_idx);
  __syncthreads();

  // Step 6: allocate a slot for every miss, to be filled by miss_load_kernel.
  alloc_miss(p);
}

// Steps 8-9, after the load of the misses and the prefetch.
__global__ void after_load_kernel(Params p, int layer_idx, bool is_trigger,
                                  int64_t* router_indices, int n) {
  // Step 8: release the active experts.
  unpin_active(p, layer_idx, is_trigger);
  __syncthreads();

  // Step 9: map router_indices from expert ids to slot ids.
  map_slots(p, layer_idx, router_indices, n);
}

// ------------------------------------------------------------------ Host side

// Returns the tensor stored under `key`, after checking its device, dtype, layout and size.
at::Tensor take_tensor(const py::dict& tensors, const char* key, at::ScalarType dtype,
                       int64_t numel, int device_index) {
  TORCH_CHECK(tensors.contains(key), "DeviceCacheOps: missing tensor '", key, "'");
  at::Tensor t = tensors[key].cast<at::Tensor>();
  TORCH_CHECK(t.is_cuda() && t.get_device() == device_index,
              "DeviceCacheOps: '", key, "' must be on cuda:", device_index);
  TORCH_CHECK(t.scalar_type() == dtype, "DeviceCacheOps: '", key, "' is ", t.scalar_type(),
              ", expected ", dtype);
  TORCH_CHECK(t.is_contiguous(), "DeviceCacheOps: '", key, "' must be contiguous");
  TORCH_CHECK(t.numel() == numel, "DeviceCacheOps: '", key, "' has ", t.numel(),
              " elements, expected ", numel);
  return t;
}

// Returns the device pointer of a shared buffer, after checking its alignment.
int32_t* take_mapped(const py::dict& mapped, const char* key) {
  TORCH_CHECK(mapped.contains(key), "DeviceCacheOps: missing mapped pointer '", key, "'");
  const int64_t ptr = mapped[key].cast<int64_t>();
  TORCH_CHECK(ptr != 0 && ptr % 4 == 0, "DeviceCacheOps: mapped pointer '", key,
              "' is null or misaligned");
  return reinterpret_cast<int32_t*>(ptr);
}

}  // namespace

// Holds the pointers used by the kernels. Each method launches one kernel on the current torch
// stream.
class DeviceCacheOps {
 public:
  DeviceCacheOps(const py::dict& tensors, const py::dict& mapped, int64_t layer_num,
                 int64_t num_experts, int64_t num_slots, int64_t preds_topk,
                 int64_t num_ranks, int64_t device_index, const py::list& resident)
      : device_index_(static_cast<int>(device_index)) {
    TORCH_CHECK(layer_num > 0, "layer_num must be positive");
    TORCH_CHECK(num_experts > 0 && num_experts <= kThreads,
                "num_experts must be in [1, ", kThreads, "], got ", num_experts);
    TORCH_CHECK(num_slots > 0 && num_slots <= kMaxSlots,
                "num_slots must be in [1, ", kMaxSlots, "], got ", num_slots);
    TORCH_CHECK(preds_topk > 0 && preds_topk <= num_experts,
                "preds_topk must be in [1, num_experts], got ", preds_topk);
    TORCH_CHECK(num_ranks > 0 && num_ranks <= num_experts,
                "num_ranks must be in [1, num_experts], got ", num_ranks);
    TORCH_CHECK(layer_num * num_experts < INT32_MAX, "too many experts for int32 ids");

    const int64_t n_gid = layer_num * num_experts;
    const auto i32 = at::kInt;
    auto take = [&](const char* key, at::ScalarType dtype, int64_t numel) {
      keep_.push_back(take_tensor(tensors, key, dtype, numel, device_index_));
      return keep_.back().data_ptr();
    };
    p_.e2s = static_cast<int32_t*>(take("e2s", i32, n_gid));
    p_.s2e = static_cast<int32_t*>(take("s2e", i32, num_slots));
    p_.slot_state = static_cast<int32_t*>(take("slot_state", i32, num_slots));
    p_.priority = static_cast<const float*>(take("priority", at::kFloat, n_gid));
    p_.err = static_cast<int32_t*>(take("err", i32, kNumErr));
    p_.step_idx = static_cast<int64_t*>(take("step_idx", at::kLong, 1));
    p_.current_pos = static_cast<int32_t*>(take("current_pos", i32, 1));
    p_.active = static_cast<int32_t*>(take("active", i32, num_experts));
    p_.hit_stats = static_cast<int64_t*>(take("hit_stats", at::kLong, kNumStats));
    p_.ranked_preds =
        static_cast<const int32_t*>(take("ranked_preds", i32, layer_num * num_ranks));
    p_.rank_hits = static_cast<int64_t*>(take("rank_hits", at::kLong, num_ranks));
    p_.miss = static_cast<int32_t*>(take("miss", i32, 2 * num_experts + 1));
    p_.prefetch_locked =
        static_cast<int32_t*>(take("prefetch_locked", i32, layer_num * preds_topk));
    p_.ticket_of_slot = static_cast<int32_t*>(take("ticket_of_slot", i32, num_slots));
    p_.next_ticket = static_cast<int32_t*>(take("next_ticket", i32, 1));
    p_.pending_gid = static_cast<int32_t*>(take("pending_gid", i32, num_slots));
    p_.pending_pos = static_cast<int32_t*>(take("pending_pos", i32, num_slots));

    p_.gen_pos = take_mapped(mapped, "gen_pos");
    p_.pause_for_miss = take_mapped(mapped, "pause_for_miss");
    p_.tasks_seq = take_mapped(mapped, "tasks_seq");
    p_.tasks = take_mapped(mapped, "tasks");
    p_.finished = take_mapped(mapped, "finished");

    p_.layer_num = static_cast<int32_t>(layer_num);
    p_.num_experts = static_cast<int32_t>(num_experts);
    p_.num_slots = static_cast<int32_t>(num_slots);
    p_.preds_topk = static_cast<int32_t>(preds_topk);
    p_.num_ranks = static_cast<int32_t>(num_ranks);

    // One (master, slots) pair per resident expert parameter to copy. The list may be empty.
    TORCH_CHECK(static_cast<int64_t>(resident.size()) <= kMaxResidentBanks, "at most ",
                kMaxResidentBanks, " resident expert params, got ", resident.size());
    p_.n_resident = 0;
    for (const auto& item : resident) {
      const int b = p_.n_resident;
      const py::tuple bank = item.cast<py::tuple>();
      TORCH_CHECK(bank.size() == 2, "resident bank ", b, " must be (master, slots)");
      const at::Tensor master = bank[0].cast<at::Tensor>();
      const at::Tensor slots = bank[1].cast<at::Tensor>();
      for (const at::Tensor* t : {&master, &slots}) {
        TORCH_CHECK(t->is_cuda() && t->get_device() == device_index_, "resident bank ", b,
                    " must be on cuda:", device_index_);
        TORCH_CHECK(t->is_contiguous() && t->dim() >= 1, "resident bank ", b,
                    " must be contiguous");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0, "resident bank ", b,
                    " must be 16-byte aligned");
      }
      TORCH_CHECK(master.scalar_type() == slots.scalar_type(), "resident bank ", b,
                  ": master is ", master.scalar_type(), ", slots ", slots.scalar_type());
      TORCH_CHECK(master.size(0) == n_gid && slots.size(0) == num_slots, "resident bank ", b,
                  " must be [layer_num * num_experts, ...] and [num_slots, ...], got ",
                  master.sizes(), " and ", slots.sizes());
      const int64_t row_bytes = master.numel() / n_gid * master.element_size();
      TORCH_CHECK(row_bytes > 0 && row_bytes == slots.numel() / num_slots * slots.element_size(),
                  "resident bank ", b, ": master and slot rows differ in size");
      TORCH_CHECK(row_bytes % 16 == 0, "resident bank ", b, ": a row is ", row_bytes,
                  " bytes, the copy needs a multiple of 16");
      keep_.push_back(master);
      keep_.push_back(slots);
      p_.resident_master[b] = reinterpret_cast<const uint4*>(master.data_ptr());
      p_.resident_slots[b] = reinterpret_cast<uint4*>(slots.data_ptr());
      p_.resident_words[b] = static_cast<int32_t>(row_bytes / 16);
      ++p_.n_resident;
    }
  }

  // Steps 2-6.
  void before_load(int64_t layer_idx, const at::Tensor& router_indices, bool is_prefetch) {
    check_layer(layer_idx);
    const int n = check_router_indices(router_indices);
    Launch launch(device_index_);
    before_load_kernel<<<1, kThreads, 0, launch.stream>>>(
        p_, static_cast<int>(layer_idx), router_indices.data_ptr<int64_t>(), n, is_prefetch);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  // Step 7.
  void prefetch(int64_t layer_idx, int64_t lo, int64_t hi, const at::Tensor& indices,
                const at::Tensor& conf) {
    check_layer(layer_idx);
    TORCH_CHECK(0 <= lo && lo < hi && hi <= p_.layer_num, "bad window [", lo, ", ", hi, ")");
    const int64_t total = (hi - lo) * p_.preds_topk;
    TORCH_CHECK(total <= kThreads, "a window of ", hi - lo, " layers x ", p_.preds_topk,
                " experts exceeds ", kThreads, " predictions");
    check_device_tensor(indices, at::kLong, "indices");
    check_device_tensor(conf, at::kFloat, "conf");
    TORCH_CHECK(indices.numel() == total && conf.numel() == total,
                "indices / conf must hold ", total, " predictions, got ", indices.numel(),
                " / ", conf.numel());
    Launch launch(device_index_);
    prefetch_kernel<<<1, kThreads, 0, launch.stream>>>(
        p_, static_cast<int>(layer_idx), static_cast<int>(lo), static_cast<int>(hi),
        indices.data_ptr<int64_t>(), conf.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  // Steps 8-9.
  void after_load(int64_t layer_idx, bool is_trigger, const at::Tensor& router_indices) {
    check_layer(layer_idx);
    const int n = check_router_indices(router_indices);
    Launch launch(device_index_);
    after_load_kernel<<<1, kThreads, 0, launch.stream>>>(
        p_, static_cast<int>(layer_idx), is_trigger, router_indices.data_ptr<int64_t>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

 private:
  // Selects the device and holds the current stream for one launch.
  struct Launch {
    explicit Launch(int device_index)
        : guard(static_cast<c10::DeviceIndex>(device_index)),
          stream(at::cuda::getCurrentCUDAStream(device_index)) {}
    c10::cuda::CUDAGuard guard;
    cudaStream_t stream;
  };

  void check_layer(int64_t layer_idx) const {
    TORCH_CHECK(0 <= layer_idx && layer_idx < p_.layer_num, "layer_idx ", layer_idx,
                " out of range ", p_.layer_num);
  }

  void check_device_tensor(const at::Tensor& t, at::ScalarType dtype, const char* name) const {
    TORCH_CHECK(t.is_cuda() && t.get_device() == device_index_, name, " must be on cuda:",
                device_index_);
    TORCH_CHECK(t.scalar_type() == dtype, name, " is ", t.scalar_type(), ", expected ", dtype);
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  }

  int check_router_indices(const at::Tensor& router_indices) const {
    check_device_tensor(router_indices, at::kLong, "router_indices");
    TORCH_CHECK(router_indices.numel() < INT32_MAX, "too many router indices");
    return static_cast<int>(router_indices.numel());
  }

  Params p_{};
  std::vector<at::Tensor> keep_;  // keeps the tensors behind the pointers in p_ alive
  const int device_index_;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "the router hook's offloading steps";

  py::class_<DeviceCacheOps>(m, "DeviceCacheOps")
      .def(py::init<const py::dict&, const py::dict&, int64_t, int64_t, int64_t, int64_t,
                    int64_t, int64_t, const py::list&>(),
           py::arg("tensors"), py::arg("mapped"), py::arg("layer_num"),
           py::arg("num_experts"), py::arg("num_slots"), py::arg("preds_topk"),
           py::arg("num_ranks"), py::arg("device_index"), py::arg("resident"))
      .def("before_load", &DeviceCacheOps::before_load, py::arg("layer_idx"),
           py::arg("router_indices"), py::arg("is_prefetch"))
      .def("prefetch", &DeviceCacheOps::prefetch, py::arg("layer_idx"), py::arg("lo"),
           py::arg("hi"), py::arg("indices"), py::arg("conf"))
      .def("after_load", &DeviceCacheOps::after_load, py::arg("layer_idx"),
           py::arg("is_trigger"), py::arg("router_indices"));

  // The layouts, which device_expert_cache.py checks against its own definitions.
  m.attr("SLOT_STATE_UNUSED") = kUnused;
  m.attr("SLOT_STATE_USED") = kUsed;
  m.attr("SLOT_STATE_FETCH") = kFetch;
  m.attr("SLOT_STATE_COMPUTE") = kCompute;
  m.attr("ERR_ALLOC_EXHAUSTED") = kErrAllocExhausted;
  m.attr("ERR_UNBOUND_EXPERT") = kErrUnboundExpert;
  m.attr("N_ERR") = kNumErr;
  m.attr("STAT_PREFILL_HITS") = kStatPrefillHits;
  m.attr("STAT_PREFILL_LOOKUPS") = kStatPrefillLookups;
  m.attr("STAT_DECODE_HITS") = kStatDecodeHits;
  m.attr("STAT_DECODE_LOOKUPS") = kStatDecodeLookups;
  m.attr("N_STATS") = kNumStats;
  m.attr("TASK_WORDS") = kTaskWords;
  m.attr("TASK_GID") = kTaskGid;
  m.attr("TASK_GEN_POS") = kTaskGenPos;
  m.attr("TASK_CONF") = kTaskConf;
  m.attr("TASK_TICKET") = kTaskTicket;
  m.attr("MAX_SLOTS") = kMaxSlots;
  m.attr("MAX_PREDICTIONS") = kThreads;
  m.attr("MAX_RESIDENT_BANKS") = kMaxResidentBanks;
}
