#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/hsa_ext_amd_aie.h>

namespace glimmer385::npu {

// Maximum pooled tensor arguments per queue ring slot (2 * N uint64: N VAs then N byte sizes).
inline constexpr std::size_t kMaxPooledKernargs = 16;
inline constexpr std::size_t kKernargSlotBytes = kMaxPooledKernargs * 2 * sizeof(uint64_t);

// ROCR submits all packets pending up to the rung write index as one ERT command chain.
// Keep batches strictly below the firmware chain limit (~40 observed on NPU2).
inline constexpr uint32_t kDefaultDoorbellBatch = 32;

struct ArgPair {
    uint64_t va = 0;
    uint64_t nbytes = 0;
};

class NpuHsaContext;

// Coherent virtual-memory buffer.
// - alloc_buffer(): backed by AIE data pool (REC_GRANULE != 0) for CPU + AIE access.
// - alloc_shared_buffer(): prefers CPU coarse-grained pool (full gfx1151 L2 caching for
//   read-only .g385 weights; falls back to gpu_coarse then cpu_fine) mapped RW to {CPU, GPU, AIE}.
// - alloc_shared_coherent_buffer(): explicitly backed by CPU fine-grained pool mapped RW to
//   {CPU, GPU, AIE} for hardware-coherent mutable NPU <-> GPU scratch/outputs.
class NpuBuffer {
public:
    NpuBuffer() = default;
    ~NpuBuffer();

    NpuBuffer(const NpuBuffer&) = delete;
    NpuBuffer& operator=(const NpuBuffer&) = delete;
    NpuBuffer(NpuBuffer&& other) noexcept;
    NpuBuffer& operator=(NpuBuffer&& other) noexcept;

    void* data() const noexcept { return va_; }
    uint64_t va() const noexcept { return reinterpret_cast<uint64_t>(va_); }
    std::size_t size() const noexcept { return logical_size_; }
    std::size_t mapped_size() const noexcept { return mapped_size_; }
    bool valid() const noexcept { return va_ != nullptr; }

    ArgPair as_arg() const noexcept { return {va(), static_cast<uint64_t>(logical_size_)}; }

    template <typename T>
    T* as() const noexcept {
        return reinterpret_cast<T*>(va_);
    }

    // Grant RW access to an additional HSA agent. Note: on ROCm 10.2, granting GPU access
    // to an AIE data-pool handle (alloc_buffer()) still faults on gfx1151; use
    // alloc_shared_buffer() (read-only weights, cpu_coarse preferred) or
    // alloc_shared_coherent_buffer() (mutable NPU<->GPU buffers, cpu_fine) for zero-copy sharing.
    void grant_agent_access(hsa_agent_t agent);

private:
    friend class NpuHsaContext;
    NpuBuffer(NpuHsaContext* ctx, hsa_amd_vmem_alloc_handle_t handle, void* va,
              std::size_t logical_size, std::size_t mapped_size,
              std::vector<hsa_agent_t> access_agents) noexcept;

    void reset() noexcept;

    NpuHsaContext* ctx_ = nullptr;
    hsa_amd_vmem_alloc_handle_t handle_{};
    void* va_ = nullptr;
    std::size_t logical_size_ = 0;
    std::size_t mapped_size_ = 0;
    std::vector<hsa_agent_t> access_agents_;
};

// Allocation in the AIE device heap (REC_GRANULE == 0, backed by AMDXDNA_BO_DEV).
// Required by amdxdna for PDI and instruction sequence buffers.
class NpuDevBuffer {
public:
    NpuDevBuffer() = default;
    ~NpuDevBuffer();

    NpuDevBuffer(const NpuDevBuffer&) = delete;
    NpuDevBuffer& operator=(const NpuDevBuffer&) = delete;
    NpuDevBuffer(NpuDevBuffer&& other) noexcept;
    NpuDevBuffer& operator=(NpuDevBuffer&& other) noexcept;

    void* data() const noexcept { return ptr_; }
    uint64_t addr() const noexcept { return reinterpret_cast<uint64_t>(ptr_); }
    std::size_t size() const noexcept { return size_; }
    bool valid() const noexcept { return ptr_ != nullptr; }

private:
    friend class NpuHsaContext;
    NpuDevBuffer(void* ptr, std::size_t size) noexcept : ptr_(ptr), size_(size) {}
    void reset() noexcept;

    void* ptr_ = nullptr;
    std::size_t size_ = 0;
};

// Loaded AIE2P PDI + instruction sequence resident in the device heap.
// Each loaded kernel carries a unique, monotonically increasing id_ so freed+reallocated
// device heap addresses never alias in NpuHsaContext::active_kernel_id_.
class NpuKernel {
public:
    NpuKernel() = default;
    NpuKernel(NpuKernel&& other) noexcept;
    NpuKernel& operator=(NpuKernel&& other) noexcept;
    NpuKernel(const NpuKernel&) = delete;
    NpuKernel& operator=(const NpuKernel&) = delete;

    uint64_t id() const noexcept { return id_; }
    void* pdi_addr() const noexcept { return pdi_.data(); }
    uint64_t insts_addr() const noexcept { return insts_.addr(); }
    uint64_t insts_size() const noexcept { return static_cast<uint64_t>(insts_.size()); }
    uint64_t pdi_size() const noexcept { return static_cast<uint64_t>(pdi_.size()); }
    bool valid() const noexcept { return id_ != 0 && pdi_.valid() && insts_.valid(); }

private:
    friend class NpuHsaContext;
    NpuKernel(uint64_t id, NpuDevBuffer pdi, NpuDevBuffer insts) noexcept
        : id_(id), pdi_(std::move(pdi)), insts_(std::move(insts)) {}

    uint64_t id_ = 0;
    NpuDevBuffer pdi_;
    NpuDevBuffer insts_;
};

struct DispatchItem {
    const NpuKernel* kernel = nullptr;
    std::span<const ArgPair> args;
};

struct DeviceInfo {
    std::string name;
    uint32_t queue_size = 0;
    std::size_t data_pool_granule = 0;
    std::size_t data_pool_size = 0;
    std::size_t dev_pool_size = 0;
    uint64_t timestamp_freq = 0;
    uint64_t signal_max_wait = 0;
};

// Zero-XRT C++20 dispatcher targeting the AMD XDNA 2 (aie2p) HSA agent via hsa_ext_amd_aie.h.
// Single in-order queue: callers must serialize dispatches.
class NpuHsaContext {
public:
    NpuHsaContext();
    ~NpuHsaContext();

    NpuHsaContext(const NpuHsaContext&) = delete;
    NpuHsaContext& operator=(const NpuHsaContext&) = delete;

    const DeviceInfo& info() const noexcept { return info_; }
    hsa_agent_t aie_agent() const noexcept { return aie_agent_; }
    hsa_agent_t cpu_agent() const noexcept { return cpu_agent_; }
    hsa_agent_t gpu_agent() const noexcept { return gpu_agent_; }
    hsa_amd_memory_pool_t data_pool() const noexcept { return data_pool_; }
    hsa_amd_memory_pool_t dev_pool() const noexcept { return dev_pool_; }
    std::size_t live_buffer_count() const noexcept {
        return live_buffers_.load(std::memory_order_relaxed);
    }

    // Memory allocation.
    NpuBuffer alloc_buffer(std::size_t nbytes);
    // Zero-copy CPU + GPU (gfx1151) + NPU (aie2p) buffer mapped RW to all three engines.
    // Prefers CPU coarse-grained pool (falls back to gpu_coarse -> cpu_fine) to keep gfx1151 L2
    // caching enabled — ideal for read-only .g385 weight tensors.
    NpuBuffer alloc_shared_buffer(std::size_t nbytes);
    // Explicitly CPU fine-grained (HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) zero-copy buffer
    // mapped RW to {CPU, GPU, AIE} for hardware-coherent mutable activation/output scratch
    // (e.g., y_bf16, x_q, x_scale, x_sum) shared across NPU and GPU.
    NpuBuffer alloc_shared_coherent_buffer(std::size_t nbytes);
    NpuDevBuffer alloc_dev(std::size_t nbytes);

    // Load aiecc --get-pdi / --get-npu-insts artifacts into device heap.
    NpuKernel load_pdi_insts(const std::string& pdi_path, const std::string& insts_path);

    // Signal helpers.
    hsa_signal_t create_signal(hsa_signal_value_t initial = 0);
    void destroy_signal(hsa_signal_t signal) noexcept;
    void wait_signal(hsa_signal_t signal, uint64_t timeout_ns = 0);

    // Explicitly switch active PDI context (drains + recreates queue). Normally called
    // automatically by dispatch_* when kernel.id() != active_kernel_id_.
    void prepare_kernel(const NpuKernel& kernel);

    // Synchronous single-packet dispatch (uses internal reusable completion signal).
    void dispatch_sync(const NpuKernel& kernel, std::span<const ArgPair> args,
                       uint64_t timeout_ns = 0);

    // Asynchronous single-packet dispatch writing completion to caller-provided signal.
    // Contract:
    //   - Caller must pre-arm `signal >= 1` (or pass handle `{0}`).
    //   - Caller must keep strictly `< info().queue_size` uncompleted async dispatches in flight
    //     so per-slot kernarg_pool_ entries are never overwritten while hardware reads them.
    //   - Caller must wait for all in-flight async signals before switching kernels/PDIs or
    //     destroying NpuHsaContext.
    //   - Rejects args.size() > kMaxPooledKernargs before touching the queue.
    void dispatch_async(const NpuKernel& kernel, std::span<const ArgPair> args,
                        hsa_signal_t signal);

    // Synchronous chained dispatch: rings doorbell every `doorbell_batch` packets
    // (clamped to min(kDefaultDoorbellBatch=32, info().queue_size)).
    // Splits mixed-kernel spans cleanly (recreating queue on PDI change) and caps each
    // same-kernel sub-run to `info().queue_size` so wait_signal() always completes before
    // any kernarg_pool_ ring slot can be overwritten.
    void dispatch_chain_sync(std::span<const DispatchItem> items,
                             uint32_t doorbell_batch = kDefaultDoorbellBatch,
                             uint64_t timeout_ns = 0);

    // Convenience: repeat the same kernel + args `count` times as a hardware command chain.
    void dispatch_repeat_sync(const NpuKernel& kernel, std::span<const ArgPair> args,
                              std::size_t count,
                              uint32_t doorbell_batch = kDefaultDoorbellBatch,
                              uint64_t timeout_ns = 0);

    // Query/count how many queue recreations occurred due to PDI switches.
    uint64_t queue_recreate_count() const noexcept { return queue_recreate_count_; }

private:
    friend class NpuBuffer;

    static void check(hsa_status_t status, const char* what);
    static void queue_error_cb(hsa_status_t status, hsa_queue_t* source, void* data);

    void create_queue(uint32_t min_queue_size);
    void destroy_queue() noexcept;
    void drain_and_recreate_queue();

    void set_vmem_access(void* va, std::size_t mapped_size,
                         std::span<const hsa_agent_t> agents,
                         hsa_access_permission_t perm);
    void release_vmem(hsa_amd_vmem_alloc_handle_t handle, void* va, std::size_t mapped_size,
                      std::span<const hsa_agent_t> agents) noexcept;

    void wait_for_queue_slot(uint64_t wr_idx);
    uint64_t enqueue_packet(const NpuKernel& kernel, std::span<const ArgPair> args,
                            hsa_signal_t signal, std::vector<NpuBuffer>& overflow_keepalive);
    void ring_doorbell(uint64_t wr_idx);
    void ensure_usable() const;
    void handle_dispatch_failure(bool has_unrung, std::vector<NpuBuffer>& overflow) noexcept;

    NpuBuffer alloc_shared_from_pool(hsa_amd_memory_pool_t pool, std::size_t granule,
                                     std::size_t nbytes, const char* tag);

    hsa_agent_t aie_agent_{};
    hsa_agent_t cpu_agent_{};
    hsa_agent_t gpu_agent_{};
    hsa_amd_memory_pool_t data_pool_{};
    hsa_amd_memory_pool_t dev_pool_{};
    hsa_amd_memory_pool_t cpu_shared_pool_{};
    std::size_t cpu_shared_granule_ = 0;
    hsa_amd_memory_pool_t cpu_fine_pool_{};
    std::size_t cpu_fine_granule_ = 0;
    DeviceInfo info_{};

    uint32_t min_queue_size_ = 0;
    hsa_queue_t* queue_ = nullptr;
    hsa_amd_aie_kernel_dispatch_packet_t* queue_packets_ = nullptr;
    NpuBuffer kernarg_pool_;
    hsa_signal_t completion_signal_{};
    bool signal_published_ = false;
    uint64_t active_kernel_id_ = 0;
    uint64_t queue_recreate_count_ = 0;

    std::atomic<bool> queue_faulted_{false};
    std::atomic<int32_t> queue_fault_status_{0};
    std::atomic<std::size_t> live_buffers_{0};

    // Overflow kernarg buffers retained if a dispatch fails while hardware may still read them.
    std::vector<NpuBuffer> poisoned_keepalive_;
    bool poisoned_ = false;
    std::string poison_reason_;
    bool initialized_ = false;

    static std::atomic<uint64_t> next_kernel_id_;
};

} // namespace glimmer385::npu
