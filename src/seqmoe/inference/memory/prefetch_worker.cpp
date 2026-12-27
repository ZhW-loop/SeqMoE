// Native backend of PrefetchWorker (see prefetch_worker.py).
//
// The worker thread communicates with the GPU through pinned host memory that is mapped into the
// device address space:
//
//   gen_pos                    GPU -> CPU   current position, step_idx * layer_num + layer_idx
//   pause_for_miss             GPU -> CPU   non-zero while a demand load is running
//   generated_prefetch_tasks   GPU -> CPU   one record per slot {gid, gen_pos, conf, ticket},
//                                           plus a doorbell; the ticket is written last
//   finished_prefetch_tasks    CPU -> GPU   one word per slot, `ticket << 1 | dropped`
//
// A slot has at most one task at a time, and every published task gets exactly one finished word.
// The thread polls the doorbell, schedules the queued tasks (Algorithm 1), copies the experts and
// reports their completion, without taking the GIL.

#include <torch/extension.h>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

// Layout of a generated_prefetch_tasks record in int32 words.
constexpr int kTaskWords = 4;
constexpr int kTaskGid = 0;
constexpr int kTaskGenPos = 1;
constexpr int kTaskConf = 2;    // float32, bit-cast
constexpr int kTaskTicket = 3;  // written last

// The memory range of one parameter of an expert or a slot.
struct ResolvedAddr {
  char* ptr;
  size_t nbytes;
  bool is_cuda;
  bool is_pinned;
  at::ScalarType dtype;
};

// One entry per parameter of an expert or a slot, stored inline for up to 4 parameters.
using AddrVec = c10::SmallVector<ResolvedAddr, 4>;

// Converts an AddressInfo to a raw pointer, with the checks that a raw memcpy requires.
ResolvedAddr resolve_addr(py::handle addr) {
  const auto tensor = addr.attr("ptr").cast<at::Tensor>();
  const auto offset = addr.attr("offset").cast<int64_t>();
  const auto length = addr.attr("length").cast<int64_t>();

  TORCH_CHECK(tensor.dim() == 1, "AddressInfo.ptr must be 1d, got ", tensor.dim(), "d");
  TORCH_CHECK(tensor.is_contiguous(), "AddressInfo.ptr must be contiguous");
  TORCH_CHECK(length >= 0 && offset >= 0 && offset + length <= tensor.numel(),
              "[", offset, ", ", offset + length, ") out of range ", tensor.numel());

  const int64_t itemsize = tensor.element_size();
  ResolvedAddr out;
  out.ptr = static_cast<char*>(tensor.data_ptr()) + offset * itemsize;
  out.nbytes = static_cast<size_t>(length) * static_cast<size_t>(itemsize);
  out.is_cuda = tensor.is_cuda();
  out.is_pinned = !out.is_cuda && tensor.is_pinned();
  out.dtype = tensor.scalar_type();
  return out;
}

void resolve_addr_list(py::handle list_obj, AddrVec& out) {
  const auto seq = list_obj.cast<py::sequence>();
  const size_t n = py::len(seq);
  out.clear();
  out.reserve(n);
  for (size_t i = 0; i < n; ++i) out.push_back(resolve_addr(seq[i]));
}

inline std::chrono::duration<double> seconds(double s) {
  return std::chrono::duration<double>(s);
}

// Returns the device address of a host allocation, or 0 if it has no device mapping. In that case
// the CUDA error is cleared, not raised.
int64_t pinned_device_pointer(int64_t host_ptr) {
  void* alias = nullptr;
  const cudaError_t status =
      cudaHostGetDevicePointer(&alias, reinterpret_cast<void*>(host_ptr), 0);
  if (status != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return reinterpret_cast<int64_t>(alias);
}

// All accesses to the shared region go through these atomic loads and stores.
inline int32_t load_acquire(const int32_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline void store_release(int32_t* p, int32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#else
  std::this_thread::yield();
#endif
}

// A task read from generated_prefetch_tasks.
struct Task {
  int32_t slot;
  int32_t gid;
  int32_t gen_pos;  // deadline, i.e. the position of the layer that needs the expert
  int32_t ticket;
  float confidence;
};

// A task in the min-heap of the greedy selection (Algorithm 1, lines 6-10), ordered by
// (confidence, -deadline). `index` is its position in pending_.
struct HeapEntry {
  double confidence;
  int64_t neg_gen_pos;
  size_t index;
};

// Turns std::push_heap into a min-heap, with the entry to evict at the front.
struct HeapGreater {
  bool operator()(const HeapEntry& a, const HeapEntry& b) const {
    if (a.confidence != b.confidence) return a.confidence > b.confidence;
    if (a.neg_gen_pos != b.neg_gen_pos) return a.neg_gen_pos > b.neg_gen_pos;
    return a.index > b.index;
  }
};

class PrefetchWorkerNative {
 public:
  PrefetchWorkerNative(int64_t layer_num, int64_t num_experts, int64_t num_slots,
                       int64_t device_index, uint64_t stream_handle, double poll_us,
                       double pause_timeout_us, double budget_init, double budget_ema_alpha)
      : layer_num_(layer_num),
        num_experts_(num_experts),
        num_slots_(num_slots),
        device_index_(device_index),
        stream_(reinterpret_cast<cudaStream_t>(stream_handle)),
        poll_(poll_us * 1e-6),
        pause_timeout_(pause_timeout_us * 1e-6),
        budget_init_(budget_init),
        budget_ema_alpha_(budget_ema_alpha),
        budget_avg_(budget_init),
        budget_cur_(budget_init) {
    TORCH_CHECK(layer_num > 0 && num_experts > 0 && num_slots > 0,
                "layer_num, num_experts and num_slots must be positive");
    TORCH_CHECK(poll_us > 0., "poll_us must be positive");
    TORCH_CHECK(pause_timeout_us > 0., "pause_timeout_us must be positive");
    TORCH_CHECK(budget_init > 0., "budget_init must be positive");
    TORCH_CHECK(budget_ema_alpha > 0. && budget_ema_alpha <= 1.,
                "budget_ema_alpha must be in (0, 1]");
    seen_ticket_.assign(static_cast<size_t>(num_slots), 0);
  }

  PrefetchWorkerNative(const PrefetchWorkerNative&) = delete;
  PrefetchWorkerNative& operator=(const PrefetchWorkerNative&) = delete;

  ~PrefetchWorkerNative() {
    join_worker();
    // Ignore driver errors during interpreter shutdown.
    cudaGetLastError();
  }

  // Sets the host addresses of the shared buffers.
  void bind_region(int64_t gen_pos, int64_t pause_for_miss, int64_t tasks_seq, int64_t tasks,
                   int64_t finished) {
    TORCH_CHECK(!thread_.joinable(), "bind the region before starting the worker");
    for (const int64_t ptr : {gen_pos, pause_for_miss, tasks_seq, tasks, finished}) {
      TORCH_CHECK(ptr != 0 && ptr % 4 == 0, "shared region pointer is null or misaligned");
    }
    gen_pos_ = reinterpret_cast<const int32_t*>(gen_pos);
    pause_for_miss_ = reinterpret_cast<const int32_t*>(pause_for_miss);
    tasks_seq_ = reinterpret_cast<const int32_t*>(tasks_seq);
    tasks_ = reinterpret_cast<const int32_t*>(tasks);
    finished_ = reinterpret_cast<int32_t*>(finished);
  }

  // Resolves the host addresses of all experts, by global id, and the device addresses of all
  // slots.
  void bind_addresses(const py::sequence& src_by_gid, const py::sequence& dst_by_slot) {
    TORCH_CHECK(!thread_.joinable(), "bind the addresses before starting the worker");
    TORCH_CHECK(static_cast<int64_t>(py::len(src_by_gid)) == layer_num_ * num_experts_,
                "expected ", layer_num_ * num_experts_, " expert address lists, got ",
                py::len(src_by_gid));
    TORCH_CHECK(static_cast<int64_t>(py::len(dst_by_slot)) == num_slots_, "expected ",
                num_slots_, " slot address lists, got ", py::len(dst_by_slot));

    src_by_gid_.assign(py::len(src_by_gid), AddrVec());
    dst_by_slot_.assign(py::len(dst_by_slot), AddrVec());
    for (size_t i = 0; i < src_by_gid_.size(); ++i) resolve_addr_list(src_by_gid[i], src_by_gid_[i]);
    for (size_t i = 0; i < dst_by_slot_.size(); ++i) resolve_addr_list(dst_by_slot[i], dst_by_slot_[i]);

    // All experts and slots share one layout, so checking against slot 0 is sufficient.
    const AddrVec& ref = dst_by_slot_.front();
    for (const AddrVec& dst : dst_by_slot_) {
      TORCH_CHECK(dst.size() == ref.size(), "slot address lists differ in length");
      for (const auto& a : dst) TORCH_CHECK(a.is_cuda, "a slot address is not on the device");
    }
    bool warned = false;
    for (const AddrVec& src : src_by_gid_) {
      TORCH_CHECK(src.size() == ref.size(), "expert and slot address lists differ in length");
      for (size_t i = 0; i < src.size(); ++i) {
        TORCH_CHECK(!src[i].is_cuda, "an expert's source address is on the device");
        // A raw memcpy cannot convert dtypes.
        TORCH_CHECK(src[i].dtype == ref[i].dtype, "dtype mismatch: ", src[i].dtype, " vs ",
                    ref[i].dtype);
        TORCH_CHECK(src[i].nbytes == ref[i].nbytes, "size mismatch: ", src[i].nbytes,
                    " vs ", ref[i].nbytes, " bytes");
        if (!src[i].is_pinned && !warned) {
          TORCH_WARN_ONCE("prefetch worker source is not pinned, the transfer will not overlap");
          warned = true;
        }
      }
    }
  }

  // Starts the worker thread. Both bind functions must have been called.
  void start() {
    TORCH_CHECK(!thread_.joinable(), "prefetch worker thread is already running");
    TORCH_CHECK(tasks_ != nullptr, "bind_region() has not been called");
    TORCH_CHECK(!src_by_gid_.empty(), "bind_addresses() has not been called");
    clear_error();
    stop_.store(false, std::memory_order_relaxed);
    {
      const std::lock_guard<std::mutex> guard(done_mu_);
      thread_done_ = false;
    }
    thread_ = std::thread(&PrefetchWorkerNative::worker_loop, this);
  }

  // Stops the worker thread, waiting at most `timeout` seconds, or forever if it is not positive.
  void stop(double timeout) {
    if (!thread_.joinable()) return;
    stop_.store(true, std::memory_order_relaxed);

    bool done = true;
    {
      const py::gil_scoped_release no_gil;
      std::unique_lock<std::mutex> lock(done_mu_);
      if (timeout > 0.) {
        done = done_cv_.wait_for(lock, seconds(timeout), [this] { return thread_done_; });
      } else {
        done_cv_.wait(lock, [this] { return thread_done_; });
      }
    }

    // The thread stays joinable, so the destructor can still join it.
    TORCH_CHECK(done, "prefetch worker thread did not stop within ", timeout, "s");

    {
      const py::gil_scoped_release no_gil;
      thread_.join();
    }
  }

  // Restores the initial state. The caller is responsible for clearing the shared region.
  void reset() {
    TORCH_CHECK(!thread_.joinable(), "prefetch worker thread must be stopped before reset");
    pending_.clear();
    std::fill(seen_ticket_.begin(), seen_ticket_.end(), 0);
    last_seq_ = 0;
    budget_avg_ = budget_init_;
    budget_cur_ = budget_init_;
    budget_pos_ = 0;
    budget_idle_ = false;
    n_collected_.store(0, std::memory_order_relaxed);
    n_done_.store(0, std::memory_order_relaxed);
    n_dropped_.store(0, std::memory_order_relaxed);
    n_pause_waits_.store(0, std::memory_order_relaxed);
    n_pause_timeouts_.store(0, std::memory_order_relaxed);
    pause_ns_.store(0, std::memory_order_relaxed);
    pending_size_.store(0, std::memory_order_relaxed);
    clear_error();
  }

  // Throws the first error of the worker thread, if any, and clears it.
  void raise_if_failed() {
    if (!failed_.load(std::memory_order_acquire)) return;
    std::string message;
    {
      const std::lock_guard<std::mutex> guard(err_mu_);
      message = error_;
      error_.clear();
    }
    failed_.store(false, std::memory_order_release);
    TORCH_CHECK(false, "prefetch worker thread failed: ", message);
  }

  bool is_running() const { return thread_.joinable(); }

  // Returns the counters since the last reset(). Safe to call while the thread is running.
  py::dict stats() const {
    py::dict out;
    out["collected"] = n_collected_.load(std::memory_order_relaxed);
    out["done"] = n_done_.load(std::memory_order_relaxed);
    out["dropped"] = n_dropped_.load(std::memory_order_relaxed);
    out["pending"] = pending_size_.load(std::memory_order_relaxed);
    out["pause_waits"] = n_pause_waits_.load(std::memory_order_relaxed);
    out["pause_timeouts"] = n_pause_timeouts_.load(std::memory_order_relaxed);
    out["pause_ms"] = static_cast<double>(pause_ns_.load(std::memory_order_relaxed)) / 1e6;
    return out;
  }

 private:
  // Collects the new tasks from generated_prefetch_tasks. If the doorbell has changed, every slot
  // whose ticket differs from the last one seen holds a new task.
  void collect() {
    const int32_t seq = load_acquire(tasks_seq_);
    if (seq == last_seq_) return;
    last_seq_ = seq;

    const int32_t n_gid = static_cast<int32_t>(layer_num_ * num_experts_);
    for (int64_t slot = 0; slot < num_slots_; ++slot) {
      const int32_t* record = tasks_ + slot * kTaskWords;
      const int32_t ticket = load_acquire(record + kTaskTicket);
      if (ticket == 0 || ticket == seen_ticket_[static_cast<size_t>(slot)]) continue;

      Task task;
      task.slot = static_cast<int32_t>(slot);
      task.ticket = ticket;
      task.gid = load_acquire(record + kTaskGid);
      task.gen_pos = load_acquire(record + kTaskGenPos);
      const int32_t conf_bits = load_acquire(record + kTaskConf);
      std::memcpy(&task.confidence, &conf_bits, sizeof(float));
      seen_ticket_[static_cast<size_t>(slot)] = ticket;

      if (task.gid < 0 || task.gid >= n_gid) {
        // The ticket is written last, so the record is complete and must be corrupted.
        set_error("generated_prefetch_tasks holds an out-of-range expert id " +
                  std::to_string(task.gid) + " on slot " + std::to_string(slot));
        continue;
      }
      pending_.push_back(task);
      n_collected_.fetch_add(1, std::memory_order_relaxed);
    }
    pending_size_.store(static_cast<int64_t>(pending_.size()), std::memory_order_relaxed);
  }

  // Reports a finished or dropped task to the GPU.
  void publish(const Task& task, bool dropped) {
    store_release(finished_ + task.slot, (task.ticket << 1) | (dropped ? 1 : 0));
  }

  // Algorithm 1, lines 1-3. When the GPU enters a new layer, updates B_avg with a moving average of
  // the transfers issued per layer (B_avg - B_cur) and resets B_cur to B_avg. Layers in which the
  // queue ran empty are excluded, because they do not reflect the available bandwidth.
  void refresh_budget(int64_t current_gen_pos) {
    const int64_t n_layers = current_gen_pos - budget_pos_;
    if (n_layers == 0) return;
    if (n_layers > 0 && !budget_idle_) {
      const double issued = (budget_avg_ - budget_cur_) / static_cast<double>(n_layers);
      budget_avg_ = std::max(
          0., (1. - budget_ema_alpha_) * budget_avg_ + budget_ema_alpha_ * issued);
    }
    budget_cur_ = budget_avg_;
    budget_pos_ = current_gen_pos;
    budget_idle_ = false;
  }

  // Returns the number of transfers that can finish before deadline ddl:
  // C(ddl) = max(1, B_cur) + B_avg * (ddl - pos - 1).
  double capacity(int64_t gen_pos, int64_t current_gen_pos) const {
    return std::max(1., budget_cur_) +
           budget_avg_ * static_cast<double>(gen_pos - current_gen_pos - 1);
  }

  // Algorithm 1: prefetch scheduling as job sequencing with deadlines.
  //
  // Each task has a confidence and a deadline, the gen_pos of the layer that needs the expert. A
  // matroid greedy selects the set of tasks with the highest total confidence in which at most
  // C(ddl) tasks are due by any deadline ddl. Among them, the task with the earliest deadline is
  // transferred next. Returns false if there is no task.
  bool select_task(Task& out) {
    const int64_t current_gen_pos = load_acquire(gen_pos_);
    refresh_budget(current_gen_pos);

    if (pending_.empty()) {
      budget_idle_ = true;
      return false;
    }

    // Line 4: drop the tasks due in this layer or the next, which cannot arrive in time.
    const int64_t horizon = current_gen_pos + 1;
    size_t alive = 0;
    for (size_t i = 0; i < pending_.size(); ++i) {
      const Task task = pending_[i];
      if (task.gen_pos <= horizon) {
        publish(task, /*dropped=*/true);
        n_dropped_.fetch_add(1, std::memory_order_relaxed);
        continue;
      }
      pending_[alive++] = task;
    }
    pending_.resize(alive);

    if (pending_.empty()) {
      pending_size_.store(0, std::memory_order_relaxed);
      budget_idle_ = true;
      return false;
    }

    // Line 5: sort by deadline, then confidence, then slot, which gives a deterministic order.
    std::sort(pending_.begin(), pending_.end(), [](const Task& a, const Task& b) {
      if (a.gen_pos != b.gen_pos) return a.gen_pos < b.gen_pos;
      if (a.confidence != b.confidence) return a.confidence > b.confidence;
      return a.slot < b.slot;
    });

    // Lines 6-10: select the feasible set with the highest confidence.
    heap_.clear();
    for (size_t i = 0; i < pending_.size(); ++i) {
      const Task& task = pending_[i];
      heap_.push_back(HeapEntry{task.confidence, -static_cast<int64_t>(task.gen_pos), i});
      std::push_heap(heap_.begin(), heap_.end(), HeapGreater{});
      if (static_cast<double>(heap_.size()) > capacity(task.gen_pos, current_gen_pos)) {
        std::pop_heap(heap_.begin(), heap_.end(), HeapGreater{});
        heap_.pop_back();
      }
    }

    // Line 11: pick the earliest deadline, i.e. the smallest index, from the selected set. The set
    // is not empty, because C(ddl) >= 1.
    TORCH_CHECK(!heap_.empty(), "joint prefetch scheduling retained no task");
    size_t best = std::numeric_limits<size_t>::max();
    for (const auto& entry : heap_) best = std::min(best, entry.index);

    out = pending_[best];
    pending_[best] = pending_.back();
    pending_.pop_back();
    pending_size_.store(static_cast<int64_t>(pending_.size()), std::memory_order_relaxed);

    // Line 12: consume one unit of the budget.
    budget_cur_ -= 1.;
    return true;
  }

  // Waits, up to a timeout, while the GPU loads missed experts, so that the demand load gets the
  // full transfer bandwidth.
  void wait_pause() {
    if (load_acquire(pause_for_miss_) == 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    const auto deadline = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                   pause_timeout_);
    n_pause_waits_.fetch_add(1, std::memory_order_relaxed);
    while (load_acquire(pause_for_miss_) != 0 && !stop_.load(std::memory_order_relaxed)) {
      for (int i = 0; i < 64; ++i) cpu_relax();
      if (std::chrono::steady_clock::now() > deadline) {
        n_pause_timeouts_.fetch_add(1, std::memory_order_relaxed);
        break;
      }
    }
    pause_ns_.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count(),
                        std::memory_order_relaxed);
  }

  // Copies one expert, one parameter at a time, so that a demand load can run in between. Returns
  // false after a CUDA error.
  bool run_copy(const Task& task) {
    const AddrVec& src = src_by_gid_[static_cast<size_t>(task.gid)];
    const AddrVec& dst = dst_by_slot_[static_cast<size_t>(task.slot)];
    for (size_t i = 0; i < src.size(); ++i) {
      wait_pause();
      cudaError_t status = cudaMemcpyAsync(dst[i].ptr, src[i].ptr, src[i].nbytes,
                                           cudaMemcpyHostToDevice, stream_);
      if (status != cudaSuccess) {
        set_error(std::string("cudaMemcpyAsync: ") + cudaGetErrorString(status));
        return false;
      }
      status = cudaStreamSynchronize(stream_);
      if (status != cudaSuccess) {
        set_error(std::string("cudaStreamSynchronize: ") + cudaGetErrorString(status));
        return false;
      }
    }
    return true;
  }

  // Main loop of the worker thread. It runs without the GIL and must not use the Python API.
  void worker_loop() {
    const cudaError_t status = cudaSetDevice(static_cast<int>(device_index_));
    if (status != cudaSuccess) {
      set_error(std::string("cudaSetDevice: ") + cudaGetErrorString(status));
      mark_done();
      return;
    }

    try {
      while (!stop_.load(std::memory_order_relaxed)) {
        collect();

        Task task;
        if (!select_task(task)) {
          // Idle until the next poll of the doorbell.
          std::this_thread::sleep_for(poll_);
          continue;
        }
        if (!run_copy(task)) break;
        publish(task, /*dropped=*/false);
        n_done_.fetch_add(1, std::memory_order_relaxed);
      }
    } catch (const std::exception& e) {
      set_error(std::string("unexpected exception: ") + e.what());
    } catch (...) {
      set_error("unexpected exception");
    }

    mark_done();
  }

  void join_worker() noexcept {
    if (!thread_.joinable()) return;
    stop_.store(true, std::memory_order_relaxed);
    thread_.join();
  }

  void mark_done() {
    {
      const std::lock_guard<std::mutex> guard(done_mu_);
      thread_done_ = true;
    }
    done_cv_.notify_all();
  }

  void clear_error() {
    {
      const std::lock_guard<std::mutex> guard(err_mu_);
      error_.clear();
    }
    failed_.store(false, std::memory_order_release);
  }

  // Records an error for raise_if_failed(). Only the first one is kept.
  void set_error(std::string message) {
    {
      const std::lock_guard<std::mutex> guard(err_mu_);
      if (error_.empty()) error_ = std::move(message);
    }
    failed_.store(true, std::memory_order_release);
  }

  const int64_t layer_num_;
  const int64_t num_experts_;
  const int64_t num_slots_;
  const int64_t device_index_;
  const cudaStream_t stream_;
  const std::chrono::duration<double> poll_;
  const std::chrono::duration<double> pause_timeout_;
  const double budget_init_;
  const double budget_ema_alpha_;

  // The shared region.
  const int32_t* gen_pos_ = nullptr;
  const int32_t* pause_for_miss_ = nullptr;
  const int32_t* tasks_seq_ = nullptr;
  const int32_t* tasks_ = nullptr;
  int32_t* finished_ = nullptr;

  // Resolved in bind_addresses().
  std::vector<AddrVec> src_by_gid_;
  std::vector<AddrVec> dst_by_slot_;

  std::atomic<bool> stop_{false};

  std::mutex err_mu_;
  std::string error_;
  std::atomic<bool> failed_{false};

  std::mutex done_mu_;
  std::condition_variable done_cv_;
  bool thread_done_ = true;

  std::thread thread_;

  // Used only by the worker thread, and by reset() while the worker is stopped.
  std::vector<Task> pending_;
  std::vector<int32_t> seen_ticket_;
  int32_t last_seq_ = 0;

  // Budget and heap of the scheduler, with the same restriction.
  double budget_avg_;        // B_avg: average number of transfers per layer
  double budget_cur_;        // B_cur: budget left in the current layer
  int64_t budget_pos_ = 0;   // position at which B_cur was last reset
  bool budget_idle_ = false; // whether the queue ran empty in the current layer
  std::vector<HeapEntry> heap_;

  std::atomic<int64_t> n_collected_{0};
  std::atomic<int64_t> n_done_{0};
  std::atomic<int64_t> n_dropped_{0};
  std::atomic<int64_t> n_pause_waits_{0};
  std::atomic<int64_t> n_pause_timeouts_{0};
  std::atomic<int64_t> pause_ns_{0};
  std::atomic<int64_t> pending_size_{0};
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "native prefetch worker backend for seqmoe";

  py::class_<PrefetchWorkerNative>(m, "PrefetchWorkerNative")
      .def(py::init<int64_t, int64_t, int64_t, int64_t, uint64_t, double, double, double,
                    double>(),
           py::arg("layer_num"), py::arg("num_experts"), py::arg("num_slots"),
           py::arg("device_index"), py::arg("stream_handle"), py::arg("poll_us"),
           py::arg("pause_timeout_us"), py::arg("budget_init") = 2.,
           py::arg("budget_ema_alpha") = 0.1)
      .def("bind_region", &PrefetchWorkerNative::bind_region, py::arg("gen_pos"),
           py::arg("pause_for_miss"), py::arg("tasks_seq"), py::arg("tasks"),
           py::arg("finished"))
      .def("bind_addresses", &PrefetchWorkerNative::bind_addresses, py::arg("src_by_gid"),
           py::arg("dst_by_slot"))
      .def("start", &PrefetchWorkerNative::start)
      .def("stop", &PrefetchWorkerNative::stop, py::arg("timeout"))
      .def("reset", &PrefetchWorkerNative::reset)
      .def("raise_if_failed", &PrefetchWorkerNative::raise_if_failed)
      .def("is_running", &PrefetchWorkerNative::is_running)
      .def("stats", &PrefetchWorkerNative::stats);

  m.def("pinned_device_pointer", &pinned_device_pointer, py::arg("host_ptr"),
        "device-visible alias of a host pointer, 0 if it is not mapped");

  // The record layout, which prefetch_worker.py checks against its own definition.
  m.attr("TASK_WORDS") = kTaskWords;
  m.attr("TASK_GID") = kTaskGid;
  m.attr("TASK_GEN_POS") = kTaskGenPos;
  m.attr("TASK_CONF") = kTaskConf;
  m.attr("TASK_TICKET") = kTaskTicket;
}
