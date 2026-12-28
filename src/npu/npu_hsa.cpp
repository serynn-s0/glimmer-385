#include "glimmer385/npu_hsa.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace glimmer385::npu {

std::atomic<uint64_t> NpuHsaContext::next_kernel_id_{1};

namespace {

// AQL dispatch header: READY packet type (0) with system-scope acquire/release fences.
// System scope ensures producer->consumer ordering across CPU/GPU/NPU unified memory.
constexpr uint16_t make_aie_dispatch_header() noexcept {
    return static_cast<uint16_t>(
        (HSA_AMD_AIE_PACKET_TYPE_READY << HSA_PACKET_HEADER_TYPE) |
        (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
        (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
}

constexpr uint32_t make_aie_full_header() noexcept {
    return static_cast<uint32_t>(make_aie_dispatch_header()) |
           (static_cast<uint32_t>(HSA_AMD_AIE_PACKET_OPCODE_KMQ) << 16);
}

constexpr uint32_t kDispatchFullHeader = make_aie_full_header();
constexpr uint32_t kInvalidFullHeader = static_cast<uint32_t>(HSA_AMD_AIE_PACKET_TYPE_INVALID);
constexpr uint64_t kWaitForever = std::numeric_limits<uint64_t>::max();

std::vector<uint8_t> read_binary_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open NPU artifact: " + path);
    }
    const std::streamsize size = ifs.tellg();
    if (size <= 0) {
        throw std::runtime_error("Empty or invalid NPU artifact: " + path);
    }
    std::vector<uint8_t> buf(static_cast<std::size_t>(size));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), size)) {
        throw std::runtime_error("Failed to read NPU artifact: " + path);
    }
    return buf;
}

std::size_t align_up(std::size_t value, std::size_t align) noexcept {
    return ((value + align - 1) / align) * align;
}

struct PoolSearchState {
    bool want_dev_heap = false;
    hsa_amd_memory_pool_t found{};
    std::size_t size = 0;
    std::size_t granule = 0;
};

hsa_status_t find_pool_cb(hsa_amd_memory_pool_t pool, void* data) {
    auto* state = static_cast<PoolSearchState*>(data);

    hsa_amd_segment_t seg{};
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) !=
        HSA_STATUS_SUCCESS) {
        return HSA_STATUS_SUCCESS;
    }
    if (seg != HSA_AMD_SEGMENT_GLOBAL) {
        return HSA_STATUS_SUCCESS;
    }

    uint32_t flags = 0;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) !=
        HSA_STATUS_SUCCESS) {
        return HSA_STATUS_SUCCESS;
    }
    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) == 0) {
        return HSA_STATUS_SUCCESS;
    }

    // ROCR distinguishes the AIE device heap (AMDXDNA_BO_DEV, required for PDI/insts)
    // by REC_GRANULE == 0, while the regular shared data pool reports REC_GRANULE != 0.
    std::size_t rec_granule = 0;
    if (hsa_amd_memory_pool_get_info(
            pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_REC_GRANULE, &rec_granule) !=
        HSA_STATUS_SUCCESS) {
        return HSA_STATUS_SUCCESS;
    }
    if ((rec_granule == 0) != state->want_dev_heap) {
        return HSA_STATUS_SUCCESS;
    }

    std::size_t sz = 0;
    std::size_t gran = 0;
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SIZE, &sz);
    hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_GRANULE, &gran);

    state->found = pool;
    state->size = sz;
    state->granule = gran;
    return HSA_STATUS_INFO_BREAK;
}

struct AgentSearchState {
    hsa_agent_t aie{};
    hsa_agent_t cpu{};
    hsa_agent_t gpu{};
};

hsa_status_t find_agents_cb(hsa_agent_t agent, void* data) {
    auto* state = static_cast<AgentSearchState*>(data);
    hsa_device_type_t type{};
    const hsa_status_t s = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
    if (s != HSA_STATUS_SUCCESS) {
        return s;
    }
    if (type == HSA_DEVICE_TYPE_AIE && state->aie.handle == 0) {
        state->aie = agent;
    } else if (type == HSA_DEVICE_TYPE_CPU && state->cpu.handle == 0) {
        state->cpu = agent;
    } else if (type == HSA_DEVICE_TYPE_GPU && state->gpu.handle == 0) {
        state->gpu = agent;
    }
    return HSA_STATUS_SUCCESS;
}

} // namespace

// --- NpuBuffer ---

NpuBuffer::NpuBuffer(NpuHsaContext* ctx, hsa_amd_vmem_alloc_handle_t handle, void* va,
                     std::size_t logical_size, std::size_t mapped_size,
                     std::vector<hsa_agent_t> access_agents) noexcept
    : ctx_(ctx),
      handle_(handle),
      va_(va),
      logical_size_(logical_size),
      mapped_size_(mapped_size),
      access_agents_(std::move(access_agents)) {
    if (ctx_) {
        ctx_->live_buffers_.fetch_add(1, std::memory_order_relaxed);
    }
}

NpuBuffer::~NpuBuffer() { reset(); }

NpuBuffer::NpuBuffer(NpuBuffer&& other) noexcept
    : ctx_(other.ctx_),
      handle_(other.handle_),
      va_(other.va_),
      logical_size_(other.logical_size_),
      mapped_size_(other.mapped_size_),
      access_agents_(std::move(other.access_agents_)) {
    other.ctx_ = nullptr;
    other.handle_ = {};
    other.va_ = nullptr;
    other.logical_size_ = 0;
    other.mapped_size_ = 0;
}

NpuBuffer& NpuBuffer::operator=(NpuBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        ctx_ = other.ctx_;
        handle_ = other.handle_;
        va_ = other.va_;
        logical_size_ = other.logical_size_;
        mapped_size_ = other.mapped_size_;
        access_agents_ = std::move(other.access_agents_);
        other.ctx_ = nullptr;
        other.handle_ = {};
        other.va_ = nullptr;
        other.logical_size_ = 0;
        other.mapped_size_ = 0;
    }
    return *this;
}

void NpuBuffer::grant_agent_access(hsa_agent_t agent) {
    if (!ctx_ || !va_ || agent.handle == 0) {
        return;
    }
    for (const auto& existing : access_agents_) {
        if (existing.handle == agent.handle) {
            return;
        }
    }
    std::vector<hsa_agent_t> updated = access_agents_;
    updated.push_back(agent);
    ctx_->set_vmem_access(va_, mapped_size_, updated, HSA_ACCESS_PERMISSION_RW);
    access_agents_ = std::move(updated);
}

void NpuBuffer::reset() noexcept {
    if (ctx_) {
        if (va_ != nullptr || handle_.handle != 0) {
            ctx_->release_vmem(handle_, va_, mapped_size_, access_agents_);
        }
        ctx_->live_buffers_.fetch_sub(1, std::memory_order_relaxed);
    }
    ctx_ = nullptr;
    handle_ = {};
    va_ = nullptr;
    logical_size_ = 0;
    mapped_size_ = 0;
    access_agents_.clear();
}

// --- NpuDevBuffer ---

NpuDevBuffer::~NpuDevBuffer() { reset(); }

NpuDevBuffer::NpuDevBuffer(NpuDevBuffer&& other) noexcept : ptr_(other.ptr_), size_(other.size_) {
    other.ptr_ = nullptr;
    other.size_ = 0;
}

NpuDevBuffer& NpuDevBuffer::operator=(NpuDevBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        ptr_ = other.ptr_;
        size_ = other.size_;
        other.ptr_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

void NpuDevBuffer::reset() noexcept {
    if (ptr_ != nullptr) {
        hsa_amd_memory_pool_free(ptr_);
        ptr_ = nullptr;
        size_ = 0;
    }
}

// --- NpuKernel ---

NpuKernel::NpuKernel(NpuKernel&& other) noexcept
    : id_(other.id_), pdi_(std::move(other.pdi_)), insts_(std::move(other.insts_)) {
    other.id_ = 0;
}

NpuKernel& NpuKernel::operator=(NpuKernel&& other) noexcept {
    if (this != &other) {
        id_ = other.id_;
        pdi_ = std::move(other.pdi_);
        insts_ = std::move(other.insts_);
        other.id_ = 0;
    }
    return *this;
}

// --- NpuHsaContext ---

void NpuHsaContext::check(hsa_status_t status, const char* what) {
    if (status == HSA_STATUS_SUCCESS) {
        return;
    }
    const char* msg = nullptr;
    hsa_status_string(status, &msg);
    std::ostringstream oss;
    oss << what << " failed (hsa status " << static_cast<int>(status) << ": "
        << (msg ? msg : "unknown") << ")";
    throw std::runtime_error(oss.str());
}

void NpuHsaContext::queue_error_cb(hsa_status_t status, hsa_queue_t* /*source*/, void* data) {
    auto* self = static_cast<NpuHsaContext*>(data);
    if (self != nullptr) {
        self->queue_fault_status_.store(static_cast<int32_t>(status), std::memory_order_relaxed);
        self->queue_faulted_.store(true, std::memory_order_release);
    }
}

void NpuHsaContext::create_queue(uint32_t min_queue_size) {
    queue_faulted_.store(false, std::memory_order_relaxed);
    queue_fault_status_.store(0, std::memory_order_relaxed);
    check(hsa_queue_create(aie_agent_, min_queue_size, HSA_QUEUE_TYPE_SINGLE,
                           &NpuHsaContext::queue_error_cb, this, 0, 0, &queue_),
          "hsa_queue_create");
    if (kernarg_pool_.valid() &&
        static_cast<std::size_t>(queue_->size) * kKernargSlotBytes > kernarg_pool_.size()) {
        const uint32_t bad_sz = queue_->size;
        destroy_queue();
        std::ostringstream oss;
        oss << "Recreated queue size " << bad_sz << " exceeds allocated kernarg_pool_ capacity";
        throw std::runtime_error(oss.str());
    }
    info_.queue_size = queue_->size;
    queue_packets_ = reinterpret_cast<hsa_amd_aie_kernel_dispatch_packet_t*>(queue_->base_address);
    // Mark every ring slot INVALID before first publication.
    for (uint32_t i = 0; i < info_.queue_size; ++i) {
        queue_packets_[i].full_header = kInvalidFullHeader;
    }
}

void NpuHsaContext::destroy_queue() noexcept {
    if (queue_ != nullptr) {
        hsa_queue_inactivate(queue_);
        hsa_queue_destroy(queue_);
        queue_ = nullptr;
        queue_packets_ = nullptr;
    }
    active_kernel_id_ = 0;
}

void NpuHsaContext::drain_and_recreate_queue() {
    ensure_usable();
    if (queue_ != nullptr) {
        const uint64_t wr = hsa_queue_load_write_index_relaxed(queue_);
        while (hsa_queue_load_read_index_scacquire(queue_) < wr) {
            ensure_usable();
            std::this_thread::yield();
        }
        destroy_queue();
    }
    try {
        create_queue(min_queue_size_);
    } catch (...) {
        poisoned_ = true;
        try {
            poison_reason_ = "queue recreation failed during PDI switch";
        } catch (...) {
        }
        throw;
    }
    ++queue_recreate_count_;
}

NpuHsaContext::NpuHsaContext() {
    check(hsa_init(), "hsa_init");
    initialized_ = true;

    try {
        check(hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &info_.timestamp_freq),
              "hsa_system_get_info(TIMESTAMP_FREQUENCY)");
        check(hsa_system_get_info(HSA_SYSTEM_INFO_SIGNAL_MAX_WAIT, &info_.signal_max_wait),
              "hsa_system_get_info(SIGNAL_MAX_WAIT)");

        AgentSearchState agents{};
        check(hsa_iterate_agents(find_agents_cb, &agents), "hsa_iterate_agents");
        if (agents.aie.handle == 0) {
            throw std::runtime_error("No HSA AIE agent (HSA_DEVICE_TYPE_AIE) found");
        }
        if (agents.cpu.handle == 0) {
            throw std::runtime_error("No HSA CPU agent found");
        }
        aie_agent_ = agents.aie;
        cpu_agent_ = agents.cpu;
        gpu_agent_ = agents.gpu;

        char name_buf[64] = {};
        check(hsa_agent_get_info(aie_agent_, HSA_AGENT_INFO_NAME, name_buf),
              "hsa_agent_get_info(NAME)");
        info_.name = name_buf;

        PoolSearchState data_search{false, {}, 0, 0};
        hsa_status_t s =
            hsa_amd_agent_iterate_memory_pools(aie_agent_, find_pool_cb, &data_search);
        if (s != HSA_STATUS_SUCCESS && s != HSA_STATUS_INFO_BREAK) {
            check(s, "hsa_amd_agent_iterate_memory_pools(data)");
        }
        if (data_search.found.handle == 0) {
            throw std::runtime_error("No coarse-grained AIE data pool (REC_GRANULE != 0) found");
        }
        data_pool_ = data_search.found;
        info_.data_pool_size = data_search.size;
        info_.data_pool_granule = data_search.granule;

        PoolSearchState dev_search{true, {}, 0, 0};
        s = hsa_amd_agent_iterate_memory_pools(aie_agent_, find_pool_cb, &dev_search);
        if (s != HSA_STATUS_SUCCESS && s != HSA_STATUS_INFO_BREAK) {
            check(s, "hsa_amd_agent_iterate_memory_pools(dev)");
        }
        if (dev_search.found.handle == 0) {
            throw std::runtime_error("No AIE device heap pool (REC_GRANULE == 0) found");
        }
        dev_pool_ = dev_search.found;
        info_.dev_pool_size = dev_search.size;

        // Discover best zero-copy CPU+GPU+NPU shared pool (prefer COARSE_GRAINED so gfx1151
        // keeps L2 caching enabled; FINE_GRAINED causes ~-32% GPU K5 regression).
        // Candidate priority: CPU COARSE_GRAINED -> GPU COARSE_GRAINED -> CPU FINE_GRAINED.
        struct SharedPoolCand {
            hsa_amd_memory_pool_t pool{};
            std::size_t granule = 0;
            const char* label = "";
        };
        auto find_global_pool_by_flag = [](hsa_agent_t agent, uint32_t want_flag,
                                           uint32_t forbid_flag,
                                           SharedPoolCand& out) {
            struct Search {
                uint32_t want;
                uint32_t forbid;
                hsa_amd_memory_pool_t found{};
                std::size_t granule = 0;
            } st{want_flag, forbid_flag, {}, 0};
            auto cb = [](hsa_amd_memory_pool_t pool, void* data) -> hsa_status_t {
                auto* p = static_cast<Search*>(data);
                hsa_amd_segment_t seg{};
                uint32_t flags = 0;
                if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) !=
                        HSA_STATUS_SUCCESS ||
                    seg != HSA_AMD_SEGMENT_GLOBAL) {
                    return HSA_STATUS_SUCCESS;
                }
                if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) !=
                        HSA_STATUS_SUCCESS ||
                    (flags & p->want) == 0 || (flags & p->forbid) != 0) {
                    return HSA_STATUS_SUCCESS;
                }
                bool alloc_allowed = false;
                if (hsa_amd_memory_pool_get_info(
                        pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc_allowed) !=
                        HSA_STATUS_SUCCESS ||
                    !alloc_allowed) {
                    return HSA_STATUS_SUCCESS;
                }
                std::size_t rec_granule = 0;
                if (hsa_amd_memory_pool_get_info(
                        pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_REC_GRANULE, &rec_granule) !=
                        HSA_STATUS_SUCCESS ||
                    rec_granule == 0) {
                    return HSA_STATUS_SUCCESS;
                }
                std::size_t gran = 0;
                hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_GRANULE, &gran);
                p->found = pool;
                p->granule = gran;
                return HSA_STATUS_INFO_BREAK;
            };
            const hsa_status_t rs = hsa_amd_agent_iterate_memory_pools(agent, cb, &st);
            if (rs == HSA_STATUS_SUCCESS || rs == HSA_STATUS_INFO_BREAK) {
                out.pool = st.found;
                out.granule = st.granule;
            }
        };

        SharedPoolCand cands[3]{};
        cands[0].label = "cpu_coarse";
        find_global_pool_by_flag(cpu_agent_, HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED,
                                 HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT, cands[0]);
        cands[1].label = "gpu_coarse";
        if (gpu_agent_.handle != 0) {
            find_global_pool_by_flag(gpu_agent_, HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED,
                                     HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT, cands[1]);
        }
        cands[2].label = "cpu_fine";
        find_global_pool_by_flag(cpu_agent_, HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED,
                                 HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT, cands[2]);

        // Probe candidates in priority order to verify vmem creation + {cpu, gpu, aie} RW mapping.
        if (gpu_agent_.handle != 0) {
            const hsa_amd_memory_access_desc_t probe_rw[3] = {
                {HSA_ACCESS_PERMISSION_RW, cpu_agent_},
                {HSA_ACCESS_PERMISSION_RW, gpu_agent_},
                {HSA_ACCESS_PERMISSION_RW, aie_agent_},
            };
            const hsa_amd_memory_access_desc_t probe_none[3] = {
                {HSA_ACCESS_PERMISSION_NONE, cpu_agent_},
                {HSA_ACCESS_PERMISSION_NONE, gpu_agent_},
                {HSA_ACCESS_PERMISSION_NONE, aie_agent_},
            };
            for (std::size_t ci = 0; ci < 3; ++ci) {
                if (ci == 1 && cpu_shared_pool_.handle != 0) continue;
                const auto& cand = cands[ci];
                if (cand.pool.handle == 0) continue;
                const std::size_t probe_sz = cand.granule ? cand.granule : 4096;
                hsa_amd_vmem_alloc_handle_t h{};
                void* va = nullptr;
                if (hsa_amd_vmem_handle_create(cand.pool, probe_sz, MEMORY_TYPE_PINNED, 0, &h) !=
                    HSA_STATUS_SUCCESS) {
                    continue;
                }
                bool ok = false;
                if (hsa_amd_vmem_address_reserve_align(&va, probe_sz, 0, 0,
                                                       HSA_AMD_VMEM_ADDRESS_NO_REGISTER) ==
                    HSA_STATUS_SUCCESS) {
                    if (hsa_amd_vmem_map(va, probe_sz, 0, h, 0) == HSA_STATUS_SUCCESS) {
                        if (hsa_amd_vmem_set_access(va, probe_sz, probe_rw, 3) ==
                            HSA_STATUS_SUCCESS) {
                            ok = true;
                            hsa_amd_vmem_set_access(va, probe_sz, probe_none, 3);
                        }
                        hsa_amd_vmem_unmap(va, probe_sz);
                    }
                    hsa_amd_vmem_address_free(va, probe_sz);
                }
                hsa_amd_vmem_handle_release(h);
                if (ok) {
                    if (cpu_shared_pool_.handle == 0) {
                        cpu_shared_pool_ = cand.pool;
                        cpu_shared_granule_ = cand.granule;
                        std::fprintf(stderr, "[npu_hsa] shared pool selected: %s (granule=%zu B)\n",
                                     cand.label, cand.granule);
                    }
                    if (ci == 2 && cpu_fine_pool_.handle == 0) {
                        cpu_fine_pool_ = cand.pool;
                        cpu_fine_granule_ = cand.granule;
                        std::fprintf(stderr, "[npu_hsa] shared coherent pool available: %s (granule=%zu B)\n",
                                     cand.label, cand.granule);
                    }
                    if (cpu_shared_pool_.handle != 0 && cpu_fine_pool_.handle != 0) {
                        break;
                    }
                }
            }
        }

        check(hsa_agent_get_info(aie_agent_, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &min_queue_size_),
              "hsa_agent_get_info(QUEUE_MIN_SIZE)");

        create_queue(min_queue_size_);
        kernarg_pool_ = alloc_buffer(kKernargSlotBytes * info_.queue_size);
        completion_signal_ = create_signal(0);
    } catch (...) {
        destroy_queue();
        kernarg_pool_.reset();
        if (completion_signal_.handle != 0) {
            hsa_signal_destroy(completion_signal_);
            completion_signal_ = {};
        }
        if (initialized_) {
            hsa_shut_down();
            initialized_ = false;
        }
        throw;
    }
}

NpuHsaContext::~NpuHsaContext() {
    // Strict teardown order: stop/destroy queue FIRST so no hardware reader touches
    // kernarg_pool_ or signals, then free kernarg_pool_/keepalives, then destroy signals,
    // finally hsa_shut_down().
    destroy_queue();
    kernarg_pool_.reset();
    poisoned_keepalive_.clear();
    if (!signal_published_ && completion_signal_.handle != 0) {
        hsa_signal_destroy(completion_signal_);
    }
    completion_signal_ = {};

    const std::size_t leaked = live_buffers_.load(std::memory_order_relaxed);
    if (leaked != 0) {
        std::fprintf(stderr,
                     "WARNING: NpuHsaContext destroyed with %zu live NpuBuffer(s) remaining\n",
                     leaked);
    }
    if (initialized_) {
        hsa_shut_down();
        initialized_ = false;
    }
}

void NpuHsaContext::set_vmem_access(void* va, std::size_t mapped_size,
                                    std::span<const hsa_agent_t> agents,
                                    hsa_access_permission_t perm) {
    std::vector<hsa_amd_memory_access_desc_t> descs;
    descs.reserve(agents.size());
    for (const auto& ag : agents) {
        descs.push_back({perm, ag});
    }
    check(hsa_amd_vmem_set_access(va, mapped_size, descs.data(), descs.size()),
          "hsa_amd_vmem_set_access");
}

void NpuHsaContext::release_vmem(hsa_amd_vmem_alloc_handle_t handle, void* va,
                                 std::size_t mapped_size,
                                 std::span<const hsa_agent_t> agents) noexcept {
    // Access must be revoked BEFORE unmapping, otherwise ROCR refuses unmap/address_free.
    // Fixed stack buffer avoids any heap allocation inside noexcept teardown.
    if (va != nullptr && !agents.empty()) {
        hsa_amd_memory_access_desc_t stack_descs[8];
        for (std::size_t off = 0; off < agents.size(); off += 8) {
            const std::size_t chunk = std::min<std::size_t>(8, agents.size() - off);
            for (std::size_t i = 0; i < chunk; ++i) {
                stack_descs[i] = {HSA_ACCESS_PERMISSION_NONE, agents[off + i]};
            }
            hsa_amd_vmem_set_access(va, mapped_size, stack_descs, chunk);
        }
    }
    if (va != nullptr) {
        hsa_amd_vmem_unmap(va, mapped_size);
        hsa_amd_vmem_address_free(va, mapped_size);
    }
    if (handle.handle != 0) {
        hsa_amd_vmem_handle_release(handle);
    }
}

NpuBuffer NpuHsaContext::alloc_buffer(std::size_t nbytes) {
    if (nbytes == 0) {
        throw std::invalid_argument("alloc_buffer size must be > 0");
    }
    const std::size_t gran = info_.data_pool_granule ? info_.data_pool_granule : 4096;
    const std::size_t mapped = align_up(nbytes, gran);
    hsa_amd_vmem_alloc_handle_t handle{};
    check(hsa_amd_vmem_handle_create(data_pool_, mapped, MEMORY_TYPE_PINNED, 0, &handle),
          "hsa_amd_vmem_handle_create");

    std::vector<hsa_agent_t> access_agents = {cpu_agent_, aie_agent_};
    void* va = nullptr;
    bool reserved = false;
    bool mapped_ok = false;
    try {
        check(hsa_amd_vmem_address_reserve_align(&va, mapped, 0, 0,
                                                 HSA_AMD_VMEM_ADDRESS_NO_REGISTER),
              "hsa_amd_vmem_address_reserve_align");
        reserved = true;
        check(hsa_amd_vmem_map(va, mapped, 0, handle, 0), "hsa_amd_vmem_map");
        mapped_ok = true;
        set_vmem_access(va, mapped, access_agents, HSA_ACCESS_PERMISSION_RW);
    } catch (...) {
        if (mapped_ok) {
            release_vmem(handle, va, mapped, access_agents);
        } else {
            if (reserved) {
                hsa_amd_vmem_address_free(va, mapped);
            }
            hsa_amd_vmem_handle_release(handle);
        }
        throw;
    }
    return NpuBuffer(this, handle, va, nbytes, mapped, std::move(access_agents));
}

NpuBuffer NpuHsaContext::alloc_shared_from_pool(hsa_amd_memory_pool_t pool, std::size_t granule,
                                                 std::size_t nbytes, const char* tag) {
    if (nbytes == 0) {
        throw std::invalid_argument(std::string(tag) + " size must be > 0");
    }
    if (pool.handle == 0 || gpu_agent_.handle == 0) {
        throw std::runtime_error(std::string(tag) + ": required global pool or GPU HSA agent unavailable");
    }
    const std::size_t gran = granule ? granule : 4096;
    const std::size_t mapped = align_up(nbytes, gran);
    hsa_amd_vmem_alloc_handle_t handle{};
    check(hsa_amd_vmem_handle_create(pool, mapped, MEMORY_TYPE_PINNED, 0, &handle),
          "hsa_amd_vmem_handle_create(shared)");

    std::vector<hsa_agent_t> access_agents = {cpu_agent_, gpu_agent_, aie_agent_};
    void* va = nullptr;
    bool reserved = false;
    bool mapped_ok = false;
    try {
        check(hsa_amd_vmem_address_reserve_align(&va, mapped, 0, 0,
                                                 HSA_AMD_VMEM_ADDRESS_NO_REGISTER),
              "hsa_amd_vmem_address_reserve_align(shared)");
        reserved = true;
        check(hsa_amd_vmem_map(va, mapped, 0, handle, 0), "hsa_amd_vmem_map(shared)");
        mapped_ok = true;
        set_vmem_access(va, mapped, access_agents, HSA_ACCESS_PERMISSION_RW);
    } catch (...) {
        if (mapped_ok) {
            release_vmem(handle, va, mapped, access_agents);
        } else {
            if (reserved) {
                hsa_amd_vmem_address_free(va, mapped);
            }
            hsa_amd_vmem_handle_release(handle);
        }
        throw;
    }
    return NpuBuffer(this, handle, va, nbytes, mapped, std::move(access_agents));
}

NpuBuffer NpuHsaContext::alloc_shared_buffer(std::size_t nbytes) {
    return alloc_shared_from_pool(cpu_shared_pool_, cpu_shared_granule_, nbytes,
                                  "alloc_shared_buffer");
}

NpuBuffer NpuHsaContext::alloc_shared_coherent_buffer(std::size_t nbytes) {
    return alloc_shared_from_pool(cpu_fine_pool_, cpu_fine_granule_, nbytes,
                                  "alloc_shared_coherent_buffer");
}

NpuDevBuffer NpuHsaContext::alloc_dev(std::size_t nbytes) {
    if (nbytes == 0) {
        throw std::invalid_argument("alloc_dev size must be > 0");
    }
    void* ptr = nullptr;
    check(hsa_amd_memory_pool_allocate(dev_pool_, nbytes, 0, &ptr),
          "hsa_amd_memory_pool_allocate(dev_pool)");
    if (ptr == nullptr) {
        throw std::runtime_error("hsa_amd_memory_pool_allocate(dev_pool) returned null");
    }
    return NpuDevBuffer(ptr, nbytes);
}

NpuKernel NpuHsaContext::load_pdi_insts(const std::string& pdi_path,
                                        const std::string& insts_path) {
    const auto pdi_bytes = read_binary_file(pdi_path);
    const auto insts_bytes = read_binary_file(insts_path);
    if ((insts_bytes.size() % 4) != 0) {
        throw std::runtime_error("insts.bin length is not a multiple of 4 bytes: " + insts_path);
    }
    NpuDevBuffer pdi = alloc_dev(pdi_bytes.size());
    std::memcpy(pdi.data(), pdi_bytes.data(), pdi_bytes.size());
    NpuDevBuffer insts = alloc_dev(insts_bytes.size());
    std::memcpy(insts.data(), insts_bytes.data(), insts_bytes.size());
    const uint64_t id = next_kernel_id_.fetch_add(1, std::memory_order_relaxed);
    return NpuKernel(id, std::move(pdi), std::move(insts));
}

hsa_signal_t NpuHsaContext::create_signal(hsa_signal_value_t initial) {
    hsa_signal_t sig{};
    check(hsa_signal_create(initial, 0, nullptr, &sig), "hsa_signal_create");
    return sig;
}

void NpuHsaContext::destroy_signal(hsa_signal_t signal) noexcept {
    if (signal.handle != 0) {
        hsa_signal_destroy(signal);
    }
}

void NpuHsaContext::wait_signal(hsa_signal_t signal, uint64_t timeout_ns) {
    constexpr uint64_t kMaxSliceNs = 100ull * 1000 * 1000; // 100 ms
    const uint64_t clamped_timeout_ns =
        std::min<uint64_t>(timeout_ns, static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
    const bool bounded = (clamped_timeout_ns > 0);
    const auto deadline =
        bounded ? (std::chrono::steady_clock::now() + std::chrono::nanoseconds(clamped_timeout_ns))
                : std::chrono::steady_clock::time_point::max();
    const uint64_t max_ticks = info_.signal_max_wait ? info_.signal_max_wait : kWaitForever;

    while (true) {
        ensure_usable();
        uint64_t slice_ns = kMaxSliceNs;
        if (bounded) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                throw std::runtime_error("HSA AIE signal wait timed out");
            }
            const auto rem_ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count();
            slice_ns = std::min<uint64_t>(kMaxSliceNs, static_cast<uint64_t>(std::max<int64_t>(1, rem_ns)));
        }
        uint64_t wait_ticks = static_cast<uint64_t>((static_cast<double>(slice_ns) * 1e-9) *
                                                    static_cast<double>(info_.timestamp_freq));
        if (wait_ticks > max_ticks) {
            wait_ticks = max_ticks;
        }
        if (wait_ticks == 0) {
            wait_ticks = 1;
        }

        const hsa_signal_value_t val = hsa_signal_wait_scacquire(
            signal, HSA_SIGNAL_CONDITION_LT, 1, wait_ticks, HSA_WAIT_STATE_BLOCKED);
        ensure_usable();
        if (val == 0) {
            return;
        }
        if (val < 0) {
            std::ostringstream oss;
            oss << "HSA AIE completion signal faulted with negative value " << val;
            throw std::runtime_error(oss.str());
        }
        if (bounded && std::chrono::steady_clock::now() >= deadline) {
            std::ostringstream oss;
            oss << "HSA AIE signal wait timed out (remaining=" << val << ")";
            throw std::runtime_error(oss.str());
        }
    }
}

void NpuHsaContext::ensure_usable() const {
    if (poisoned_) {
        throw std::runtime_error("NpuHsaContext poisoned: " + poison_reason_);
    }
    if (queue_faulted_.load(std::memory_order_acquire)) {
        const auto st = static_cast<hsa_status_t>(queue_fault_status_.load(std::memory_order_relaxed));
        const char* msg = nullptr;
        hsa_status_string(st, &msg);
        std::ostringstream oss;
        oss << "HSA AIE queue async error (status " << static_cast<int>(st) << ": "
            << (msg ? msg : "unknown") << ")";
        throw std::runtime_error(oss.str());
    }
    if (queue_ == nullptr) {
        throw std::runtime_error("NpuHsaContext has no active queue");
    }
}

void NpuHsaContext::prepare_kernel(const NpuKernel& kernel) {
    ensure_usable();
    if (!kernel.valid()) {
        throw std::invalid_argument("prepare_kernel called with invalid NpuKernel");
    }
    if (active_kernel_id_ != 0 && kernel.id() != active_kernel_id_) {
        // Switching PDIs (including a freed+reallocated kernel at the same pdi_addr) on a queue
        // that previously ran a chained batch can stall amdxdna fw 1.1.2.65 hwctx. Draining and
        // recreating the queue guarantees a clean hardware context per PDI.
        drain_and_recreate_queue();
    }
    active_kernel_id_ = kernel.id();
}

void NpuHsaContext::wait_for_queue_slot(uint64_t wr_idx) {
    const uint64_t qsize = info_.queue_size;
    while (wr_idx - hsa_queue_load_read_index_scacquire(queue_) >= qsize) {
        ensure_usable();
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

uint64_t NpuHsaContext::enqueue_packet(const NpuKernel& kernel, std::span<const ArgPair> args,
                                       hsa_signal_t signal,
                                       std::vector<NpuBuffer>& overflow_keepalive) {
    ensure_usable();
    if (!kernel.valid()) {
        throw std::invalid_argument("Dispatch attempted with invalid NpuKernel");
    }

    const std::size_t n = args.size();
    if (n > std::numeric_limits<uint16_t>::max()) {
        throw std::invalid_argument("Too many kernel arguments");
    }

    // Wait for a free ring slot before reserving write index (single-producer contract).
    const uint64_t peek_wr = hsa_queue_load_write_index_relaxed(queue_);
    wait_for_queue_slot(peek_wr);

    void* ka_ptr = nullptr;
    if (n > kMaxPooledKernargs) {
        overflow_keepalive.push_back(alloc_buffer(2 * n * sizeof(uint64_t)));
        ka_ptr = overflow_keepalive.back().data();
    }

    const uint64_t wr_idx = hsa_queue_add_write_index_relaxed(queue_, 1);
    const uint64_t slot = wr_idx % info_.queue_size;
    if (n > 0 && ka_ptr == nullptr) {
        ka_ptr = static_cast<uint8_t*>(kernarg_pool_.data()) + slot * kKernargSlotBytes;
    }

    // Kernarg layout required by hsa_ext_amd_aie.h:
    //   [0 .. N-1]   = device VAs
    //   [N .. 2N-1]  = logical argument sizes in bytes
    if (n > 0) {
        auto* ka = reinterpret_cast<uint64_t*>(ka_ptr);
        for (std::size_t i = 0; i < n; ++i) {
            ka[i] = args[i].va;
            ka[n + i] = args[i].nbytes;
        }
    }

    // Atomic AQL packet publication: write payload fields [4..63] FIRST while header remains
    // INVALID, then publish header+opcode [0..3] LAST with release semantics.
    hsa_amd_aie_kernel_dispatch_packet_t* dst = &queue_packets_[slot];
    __atomic_store_n(&dst->full_header, kInvalidFullHeader, __ATOMIC_RELAXED);
    dst->count = 24;
    dst->reserved0 = 0;
    dst->reserved1 = 0;
    dst->completion_signal = signal;
    dst->reserved2 = 0;
    const uint64_t insts = kernel.insts_addr();
    dst->insts_addr_low = static_cast<uint32_t>(insts & 0xFFFFFFFFu);
    dst->insts_addr_high = static_cast<uint32_t>(insts >> 32);
    dst->num_kernargs = static_cast<uint16_t>(n);
    dst->reserved3 = 0;
    dst->kernarg_address = ka_ptr;
    dst->insts_size = kernel.insts_size();
    dst->pdi_addr = kernel.pdi_addr();
    dst->pdi_patch_offset = 0; // PDI + standalone instruction sequence mode.

    __atomic_store_n(&dst->full_header, kDispatchFullHeader, __ATOMIC_RELEASE);
    return wr_idx;
}

void NpuHsaContext::ring_doorbell(uint64_t wr_idx) {
    hsa_signal_store_screlease(queue_->doorbell_signal, static_cast<hsa_signal_value_t>(wr_idx));
}

void NpuHsaContext::handle_dispatch_failure(bool has_unrung,
                                            std::vector<NpuBuffer>& overflow) noexcept {
    if (has_unrung || signal_published_ || queue_faulted_.load(std::memory_order_acquire)) {
        poisoned_ = true;
        try {
            poison_reason_ =
                has_unrung ? "dispatch failed with un-rung packets in queue"
                           : "dispatch failed while packets were in flight (or queue faulted)";
        } catch (...) {
        }
        if (queue_ != nullptr) {
            hsa_queue_inactivate(queue_);
        }
        // Never unmap overflow kernarg buffers while hardware might still read them.
        try {
            for (auto& buf : overflow) {
                poisoned_keepalive_.push_back(std::move(buf));
            }
        } catch (...) {
            // Deliberately avoid freeing overflow buffers if keepalive push fails.
            for (auto& buf : overflow) {
                buf.ctx_ = nullptr;
                buf.va_ = nullptr;
                buf.handle_ = {};
            }
        }
        overflow.clear();
        if (signal_published_) {
            // Abandon in-flight signal so nothing can ever rearm it; avoid allocating inside
            // noexcept cleanup — mark null and let caller observe poisoned_ state.
            completion_signal_ = {};
            signal_published_ = false;
        }
    }
}

void NpuHsaContext::dispatch_async(const NpuKernel& kernel, std::span<const ArgPair> args,
                                   hsa_signal_t signal) {
    // Reject >kMaxPooledKernargs BEFORE touching the queue or doorbell (prevents UAF on return).
    if (args.size() > kMaxPooledKernargs) {
        throw std::invalid_argument(
            "dispatch_async does not support >kMaxPooledKernargs arguments");
    }
    prepare_kernel(kernel);
    std::vector<NpuBuffer> overflow;
    bool rung = false;
    try {
        const uint64_t wr_idx = enqueue_packet(kernel, args, signal, overflow);
        ring_doorbell(wr_idx);
        rung = true;
    } catch (...) {
        if (!rung) {
            // Caller owns async signal; poison & inactivate queue without touching completion_signal_.
            handle_dispatch_failure(true, overflow);
        }
        throw;
    }
}

void NpuHsaContext::dispatch_sync(const NpuKernel& kernel, std::span<const ArgPair> args,
                                  uint64_t timeout_ns) {
    prepare_kernel(kernel);
    hsa_signal_store_screlease(completion_signal_, 1);
    signal_published_ = false;
    std::vector<NpuBuffer> overflow;
    bool has_unrung = false;
    try {
        const uint64_t wr_idx = enqueue_packet(kernel, args, completion_signal_, overflow);
        has_unrung = true;
        signal_published_ = true;
        ring_doorbell(wr_idx);
        has_unrung = false;
        wait_signal(completion_signal_, timeout_ns);
        signal_published_ = false;
    } catch (...) {
        handle_dispatch_failure(has_unrung, overflow);
        throw;
    }
}

void NpuHsaContext::dispatch_chain_sync(std::span<const DispatchItem> items,
                                        uint32_t doorbell_batch, uint64_t timeout_ns) {
    ensure_usable();
    if (items.empty()) {
        return;
    }
    const uint32_t batch = std::max<uint32_t>(
        1, std::min<uint32_t>({doorbell_batch, kDefaultDoorbellBatch, info_.queue_size}));

    // Split into contiguous same-kernel runs capped at info_.queue_size so:
    //   1) each PDI switch cleanly drains & recreates the queue, and
    //   2) wait_signal() confirms completion before any kernarg_pool_ ring slot is reused.
    std::size_t idx = 0;
    while (idx < items.size()) {
        if (!items[idx].kernel || !items[idx].kernel->valid()) {
            throw std::invalid_argument("Null or invalid kernel in dispatch_chain_sync");
        }
        const uint64_t run_id = items[idx].kernel->id();
        const std::size_t max_end =
            std::min(items.size(), idx + static_cast<std::size_t>(info_.queue_size));
        std::size_t end = idx + 1;
        while (end < max_end && items[end].kernel != nullptr &&
               items[end].kernel->id() == run_id) {
            ++end;
        }
        const std::size_t run_len = end - idx;
        prepare_kernel(*items[idx].kernel);

        hsa_signal_store_screlease(completion_signal_, static_cast<hsa_signal_value_t>(run_len));
        signal_published_ = false;

        std::vector<NpuBuffer> overflow;
        uint32_t pending = 0;
        uint64_t last_wr = 0;
        try {
            for (std::size_t i = idx; i < end; ++i) {
                last_wr = enqueue_packet(*items[i].kernel, items[i].args, completion_signal_,
                                         overflow);
                if (++pending == batch) {
                    signal_published_ = true;
                    ring_doorbell(last_wr);
                    pending = 0;
                }
            }
            if (pending > 0) {
                signal_published_ = true;
                ring_doorbell(last_wr);
                pending = 0;
            }
            wait_signal(completion_signal_, timeout_ns);
            signal_published_ = false;
        } catch (...) {
            handle_dispatch_failure(pending > 0, overflow);
            throw;
        }
        idx = end;
    }
}

void NpuHsaContext::dispatch_repeat_sync(const NpuKernel& kernel, std::span<const ArgPair> args,
                                         std::size_t count, uint32_t doorbell_batch,
                                         uint64_t timeout_ns) {
    std::vector<DispatchItem> items(count, DispatchItem{&kernel, args});
    dispatch_chain_sync(items, doorbell_batch, timeout_ns);
}

} // namespace glimmer385::npu
