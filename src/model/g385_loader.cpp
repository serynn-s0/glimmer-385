#include "glimmer385/g385_loader.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace glimmer385 {

namespace {

class ScopedFd {
public:
    explicit ScopedFd(int fd) noexcept : fd_(fd) {}
    ~ScopedFd() {
        if (fd_ >= 0) ::close(fd_);
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    int get() const noexcept { return fd_; }

private:
    int fd_ = -1;
};

void pread_exact(int fd, void* dst, std::size_t nbytes, uint64_t offset) {
    auto* out = static_cast<uint8_t*>(dst);
    std::size_t done = 0;
    while (done < nbytes) {
        // Cap each syscall at 64 MiB to stay well below SSIZE_MAX and keep large reads snappy.
        const std::size_t chunk = std::min<std::size_t>(nbytes - done, 64ull * 1024 * 1024);
        const ssize_t r = ::pread(fd, out + done, chunk, static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("pread failed: ") + std::strerror(errno));
        }
        if (r == 0) {
            throw std::runtime_error("pread hit unexpected EOF");
        }
        done += static_cast<std::size_t>(r);
    }
}

bool checked_mul(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    const unsigned __int128 prod =
        static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
    if (prod > static_cast<unsigned __int128>(UINT64_MAX)) return false;
    out = static_cast<uint64_t>(prod);
    return true;
}

bool range_in_payload(const G385Header& hdr, uint64_t off, uint64_t bytes) noexcept {
    if (off < hdr.data_offset) return false;
    if (off > hdr.total_file_bytes) return false;
    return bytes <= hdr.total_file_bytes - off;
}

std::string layer_tensor_name(uint32_t layer_idx, std::string_view suffix,
                              std::string_view prefix = "layers.") {
    std::string s;
    s.reserve(prefix.size() + 4 + suffix.size());
    s.append(prefix);
    s.append(std::to_string(layer_idx));
    s.append(suffix);
    return s;
}

void validate_no_overlaps(const std::vector<G385TensorDesc>& descs) {
    struct Span {
        uint64_t begin;
        uint64_t end;
    };
    std::vector<Span> spans;
    spans.reserve(descs.size() * 3);
    for (const auto& d : descs) {
        if (d.data_bytes > 0) spans.push_back({d.data_offset, d.data_offset + d.data_bytes});
        if (d.scale_bytes > 0) spans.push_back({d.scale_offset, d.scale_offset + d.scale_bytes});
        if (d.offset_bytes > 0) spans.push_back({d.offset_offset, d.offset_offset + d.offset_bytes});
    }
    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) {
        return (a.begin != b.begin) ? (a.begin < b.begin) : (a.end < b.end);
    });
    for (std::size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].begin < spans[i - 1].end) {
            throw std::runtime_error("g385 container has overlapping tensor payload ranges");
        }
    }
}

uint32_t compute_tensor_crc32(const G385Model& model, const G385TensorDesc& desc) {
    uint32_t crc = 0u;
    if (desc.data_bytes > 0) {
        crc = g385_crc32_update(crc, model.ptr_at_file_offset(desc.data_offset), desc.data_bytes);
    }
    if (desc.scale_bytes > 0) {
        crc = g385_crc32_update(crc, model.ptr_at_file_offset(desc.scale_offset), desc.scale_bytes);
    }
    if (desc.offset_bytes > 0) {
        crc = g385_crc32_update(crc, model.ptr_at_file_offset(desc.offset_offset), desc.offset_bytes);
    }
    return crc;
}

}  // namespace

bool g385_validate_header(const G385Header& hdr, uint64_t file_size, std::string& err) {
    if (std::memcmp(hdr.magic, kG385Magic.data(), kG385Magic.size()) != 0) {
        err = "invalid .g385 magic bytes";
        return false;
    }
    if (hdr.version != kG385Version) {
        err = "unsupported .g385 version: " + std::to_string(hdr.version);
        return false;
    }
    if (hdr.header_size != sizeof(G385Header)) {
        err = "unexpected header_size: " + std::to_string(hdr.header_size);
        return false;
    }
    const auto role = static_cast<G385Role>(hdr.role);
    if (role != G385Role::TARGET_LLM && role != G385Role::DFLASH2_DRAFTER &&
        role != G385Role::VISION_ENCODER) {
        err = "invalid .g385 role: " + std::to_string(hdr.role);
        return false;
    }
    if (hdr.tensor_table_offset != sizeof(G385Header)) {
        err = "unexpected tensor_table_offset: " + std::to_string(hdr.tensor_table_offset);
        return false;
    }
    if (hdr.tensor_count == 0) {
        err = "header tensor_count must be > 0";
        return false;
    }
    if (hdr.params.num_layers > kG385LayerMaskWords * 64) {
        err = "header num_layers exceeds layer_is_global_mask capacity: " +
              std::to_string(hdr.params.num_layers);
        return false;
    }
    if (hdr.params.dflash_num_target_layers > kG385MaxTargetLayers) {
        err = "header dflash_num_target_layers exceeds capacity: " +
              std::to_string(hdr.params.dflash_num_target_layers);
        return false;
    }
    if (hdr.params.norm_weight_mode > static_cast<uint32_t>(G385NormMode::PREFOLDED_BF16_PLUS_ONE)) {
        err = "invalid norm_weight_mode: " + std::to_string(hdr.params.norm_weight_mode);
        return false;
    }
    if (hdr.total_file_bytes != file_size) {
        err = "file size mismatch: header=" + std::to_string(hdr.total_file_bytes) +
              " actual=" + std::to_string(file_size);
        return false;
    }
    uint64_t table_bytes = 0;
    if (!checked_mul(hdr.tensor_count, sizeof(G385TensorDesc), table_bytes)) {
        err = "tensor table size overflow";
        return false;
    }
    if (table_bytes > hdr.total_file_bytes ||
        hdr.tensor_table_offset > hdr.total_file_bytes - table_bytes) {
        err = "tensor table extends past end of file";
        return false;
    }
    const uint64_t table_end = hdr.tensor_table_offset + table_bytes;
    if (!g385_is_aligned(hdr.data_offset, kG385PageAlign)) {
        err = "header data_offset is not 4096-byte aligned";
        return false;
    }
    if (hdr.data_offset < table_end || hdr.data_offset >= hdr.total_file_bytes) {
        err = "header data_offset out of bounds or empty payload";
        return false;
    }
    return true;
}

bool g385_validate_tensor_desc(const G385Header& hdr, const G385TensorDesc& desc, std::string& err) {
    const auto name = g385_tensor_name(desc);
    if (name.empty()) {
        err = "tensor descriptor has empty name";
        return false;
    }
    if (std::memchr(desc.name, '\0', kG385MaxNameLen) == nullptr) {
        err = "tensor descriptor name is not NUL-terminated";
        return false;
    }
    const auto dt = static_cast<G385DType>(desc.dtype);
    if (dt == G385DType::INVALID) {
        err = "tensor '" + std::string(name) + "' has INVALID dtype";
        return false;
    }
    if (desc.ndims == 0 || desc.ndims > kG385MaxDims) {
        err = "tensor '" + std::string(name) + "' has invalid ndims=" + std::to_string(desc.ndims);
        return false;
    }
    uint64_t numel = 1;
    for (uint32_t i = 0; i < desc.ndims; ++i) {
        if (desc.shape[i] == 0) {
            err = "tensor '" + std::string(name) + "' has zero dimension";
            return false;
        }
        if (!checked_mul(numel, desc.shape[i], numel)) {
            err = "tensor '" + std::string(name) + "' numel overflow";
            return false;
        }
    }
    for (uint32_t i = desc.ndims; i < kG385MaxDims; ++i) {
        if (desc.shape[i] != 0) {
            err = "tensor '" + std::string(name) + "' has non-zero unused shape dimension";
            return false;
        }
    }
    if (!g385_is_aligned(desc.data_offset, kG385PageAlign)) {
        err = "tensor '" + std::string(name) + "' data_offset is not 4096-byte aligned";
        return false;
    }
    if (!range_in_payload(hdr, desc.data_offset, desc.data_bytes)) {
        err = "tensor '" + std::string(name) + "' data range out of bounds";
        return false;
    }

    const uint32_t expected_gs = g385_dtype_group_size(dt);
    if (desc.group_size != expected_gs) {
        err = "tensor '" + std::string(name) + "' group_size mismatch: got " +
              std::to_string(desc.group_size) + " expected " + std::to_string(expected_gs);
        return false;
    }

    if (g385_is_quantized_4bit(dt)) {
        if (desc.ndims != 2) {
            err = "4-bit tensor '" + std::string(name) + "' must be 2D";
            return false;
        }
        const uint64_t n = desc.shape[0];
        const uint64_t k = desc.shape[1];
        if (k % expected_gs != 0) {
            err = "4-bit tensor '" + std::string(name) + "' K not divisible by group_size";
            return false;
        }
        const uint64_t active_row_bytes = k / 2;
        if (desc.packed_row_stride_bytes < active_row_bytes ||
            (desc.packed_row_stride_bytes % 16) != 0) {
            err = "4-bit tensor '" + std::string(name) +
                  "' has invalid packed_row_stride_bytes=" +
                  std::to_string(desc.packed_row_stride_bytes);
            return false;
        }
        const bool is_padded = desc.packed_row_stride_bytes > active_row_bytes;
        const bool has_pad_flag = (desc.flags & G385_TENSOR_FLAG_ROW_PADDED) != 0;
        if (is_padded != has_pad_flag) {
            err = "4-bit tensor '" + std::string(name) +
                  "' ROW_PADDED flag disagrees with packed_row_stride_bytes";
            return false;
        }
        const uint64_t ng = k / expected_gs;
        uint64_t expect_data = 0;
        uint64_t expect_meta = 0;
        if (!checked_mul(n, desc.packed_row_stride_bytes, expect_data) ||
            !checked_mul(n, ng * sizeof(uint16_t), expect_meta)) {
            err = "4-bit tensor '" + std::string(name) + "' byte size overflow";
            return false;
        }
        if (desc.data_bytes != expect_data || desc.scale_bytes != expect_meta ||
            desc.offset_bytes != expect_meta) {
            err = "4-bit tensor '" + std::string(name) + "' byte size mismatch";
            return false;
        }
        if (!g385_is_aligned(desc.scale_offset, kG385TensorAlign) ||
            !g385_is_aligned(desc.offset_offset, kG385TensorAlign)) {
            err = "4-bit tensor '" + std::string(name) + "' scale/offset not 64-byte aligned";
            return false;
        }
        if (!range_in_payload(hdr, desc.scale_offset, desc.scale_bytes) ||
            !range_in_payload(hdr, desc.offset_offset, desc.offset_bytes)) {
            err = "4-bit tensor '" + std::string(name) + "' scale/offset out of bounds";
            return false;
        }
    } else if (dt == G385DType::INT8_SYM_GS32) {
        if (desc.ndims != 2) {
            err = "INT8_SYM_GS32 tensor '" + std::string(name) + "' must be 2D";
            return false;
        }
        const uint64_t n = desc.shape[0];
        const uint64_t k = desc.shape[1];
        if (k % 32 != 0) {
            err = "INT8_SYM_GS32 tensor '" + std::string(name) + "' K not divisible by 32";
            return false;
        }
        uint64_t expect_meta = 0;
        if (!checked_mul(n, (k / 32) * sizeof(uint16_t), expect_meta)) {
            err = "INT8_SYM_GS32 tensor '" + std::string(name) + "' scale size overflow";
            return false;
        }
        if (desc.packed_row_stride_bytes != 0 ||
            (desc.flags & G385_TENSOR_FLAG_ROW_PADDED) != 0) {
            err = "INT8_SYM_GS32 tensor '" + std::string(name) +
                  "' must not set packed_row_stride_bytes or ROW_PADDED";
            return false;
        }
        if (desc.data_bytes != numel || desc.scale_bytes != expect_meta ||
            desc.offset_bytes != 0 || desc.offset_offset != 0) {
            err = "INT8_SYM_GS32 tensor '" + std::string(name) + "' byte size mismatch";
            return false;
        }
        if (!g385_is_aligned(desc.scale_offset, kG385TensorAlign) ||
            !range_in_payload(hdr, desc.scale_offset, desc.scale_bytes)) {
            err = "INT8_SYM_GS32 tensor '" + std::string(name) + "' scale alignment/bounds invalid";
            return false;
        }
    } else {
        const std::size_t elem_bytes = g385_scalar_bytes(dt);
        if (elem_bytes == 0) {
            err = "tensor '" + std::string(name) + "' has unknown scalar dtype";
            return false;
        }
        uint64_t expect_data = 0;
        if (!checked_mul(numel, elem_bytes, expect_data)) {
            err = "tensor '" + std::string(name) + "' byte size overflow";
            return false;
        }
        if (desc.packed_row_stride_bytes != 0 ||
            (desc.flags & G385_TENSOR_FLAG_ROW_PADDED) != 0) {
            err = "unquantized tensor '" + std::string(name) +
                  "' must not set packed_row_stride_bytes or ROW_PADDED";
            return false;
        }
        if (desc.data_bytes != expect_data || desc.scale_offset != 0 || desc.scale_bytes != 0 ||
            desc.offset_offset != 0 || desc.offset_bytes != 0) {
            err = "tensor '" + std::string(name) + "' unexpected byte sizes or aux offsets";
            return false;
        }
    }
    return true;
}

FQ4TensorView FQ4TensorView::slice_rows(uint64_t row_start, uint64_t row_count) const {
    if (!valid()) {
        throw std::runtime_error("FQ4TensorView::slice_rows on invalid view");
    }
    if (row_start > n || row_count > n - row_start || row_count == 0) {
        throw std::out_of_range("FQ4TensorView::slice_rows range out of bounds");
    }
    const uint64_t packed_stride = packed_row_stride_bytes;
    const uint64_t meta_stride = k / group_size;
    FQ4TensorView out;
    out.weight_packed = weight_packed + row_start * packed_stride;
    out.weight_scale = weight_scale + row_start * meta_stride;
    out.weight_offset = weight_offset + row_start * meta_stride;
    out.n = row_count;
    out.k = k;
    out.group_size = group_size;
    out.packed_row_stride_bytes = packed_row_stride_bytes;
    out.flags = (row_start != 0 || row_count != n)
                    ? (flags & ~(G385_TENSOR_FLAG_FUSED_QKV_GATE | G385_TENSOR_FLAG_FUSED_QKV))
                    : flags;
    out.dtype = dtype;
    return out;
}

G385Model::~G385Model() {
    reset();
}

G385Model::G385Model(G385Model&& other) noexcept
    : header_(other.header_),
      descs_(std::move(other.descs_)),
      name_index_(std::move(other.name_index_)),
      mode_(other.mode_),
      shared_buf_(std::move(other.shared_buf_)),
      mmap_ptr_(other.mmap_ptr_),
      mmap_len_(other.mmap_len_),
      payload_base_(other.payload_base_),
      payload_bytes_(other.payload_bytes_) {
    other.mmap_ptr_ = nullptr;
    other.mmap_len_ = 0;
    other.payload_base_ = nullptr;
    other.payload_bytes_ = 0;
    other.header_ = {};
}

G385Model& G385Model::operator=(G385Model&& other) noexcept {
    if (this != &other) {
        reset();
        header_ = other.header_;
        descs_ = std::move(other.descs_);
        name_index_ = std::move(other.name_index_);
        mode_ = other.mode_;
        shared_buf_ = std::move(other.shared_buf_);
        mmap_ptr_ = other.mmap_ptr_;
        mmap_len_ = other.mmap_len_;
        payload_base_ = other.payload_base_;
        payload_bytes_ = other.payload_bytes_;
        other.mmap_ptr_ = nullptr;
        other.mmap_len_ = 0;
        other.payload_base_ = nullptr;
        other.payload_bytes_ = 0;
        other.header_ = {};
    }
    return *this;
}

void G385Model::reset() noexcept {
    name_index_.clear();
    descs_.clear();
    if (mmap_ptr_ != nullptr) {
        ::munmap(mmap_ptr_, mmap_len_);
        mmap_ptr_ = nullptr;
        mmap_len_ = 0;
    }
    shared_buf_ = {};
    payload_base_ = nullptr;
    payload_bytes_ = 0;
    header_ = {};
}

void G385Model::build_index() {
    name_index_.clear();
    name_index_.reserve(descs_.size());
    for (std::size_t i = 0; i < descs_.size(); ++i) {
        const auto name = g385_tensor_name(descs_[i]);
        auto [it, inserted] = name_index_.emplace(name, i);
        if (!inserted) {
            throw std::runtime_error("duplicate tensor name in .g385: " + std::string(name));
        }
    }
}

G385Model G385Model::load_mmap(const std::string& path, G385LoadOptions opts) {
    opts.mode = G385LoadMode::MMAP_READONLY;
    return load(path, nullptr, opts);
}

G385Model G385Model::load(const std::string& path,
                          npu::NpuHsaContext* npu_ctx,
                          G385LoadOptions opts) {
    if (opts.mode == G385LoadMode::SHARED_POOL && npu_ctx == nullptr) {
        throw std::invalid_argument("G385Model::load: SHARED_POOL requires non-null NpuHsaContext");
    }

    const int raw_fd = ::open(path.c_str(), O_RDONLY);
    if (raw_fd < 0) {
        throw std::runtime_error("failed to open .g385 file '" + path + "': " + std::strerror(errno));
    }
    ScopedFd fd(raw_fd);

    struct stat st{};
    if (::fstat(fd.get(), &st) != 0) {
        throw std::runtime_error("fstat failed on '" + path + "': " + std::strerror(errno));
    }
    if (st.st_size < static_cast<off_t>(sizeof(G385Header))) {
        throw std::runtime_error(".g385 file too small: " + path);
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);

    G385Model model;
    model.mode_ = opts.mode;

    pread_exact(fd.get(), &model.header_, sizeof(G385Header), 0);

    std::string err;
    if (!g385_validate_header(model.header_, file_size, err)) {
        throw std::runtime_error("invalid .g385 header in '" + path + "': " + err);
    }

    const std::size_t table_bytes =
        static_cast<std::size_t>(model.header_.tensor_count) * sizeof(G385TensorDesc);
    const std::size_t table_end = sizeof(G385Header) + table_bytes;

    // Read header + tensor table contiguously to verify header_crc32.
    std::vector<uint8_t> meta(table_end);
    std::memcpy(meta.data(), &model.header_, sizeof(G385Header));
    if (table_bytes > 0) {
        pread_exact(fd.get(), meta.data() + sizeof(G385Header), table_bytes, sizeof(G385Header));
    }

    const uint32_t expected_hdr_crc = model.header_.header_crc32;
    std::memset(meta.data() + offsetof(G385Header, header_crc32), 0, sizeof(uint32_t));
    const uint32_t actual_hdr_crc = g385_crc32(meta.data(), meta.size());
    if (actual_hdr_crc != expected_hdr_crc) {
        throw std::runtime_error("header CRC-32 mismatch in '" + path + "'");
    }

    model.descs_.resize(model.header_.tensor_count);
    if (table_bytes > 0) {
        std::memcpy(model.descs_.data(), meta.data() + sizeof(G385Header), table_bytes);
    }
    for (const auto& desc : model.descs_) {
        if (!g385_validate_tensor_desc(model.header_, desc, err)) {
            throw std::runtime_error("invalid tensor descriptor in '" + path + "': " + err);
        }
    }
    validate_no_overlaps(model.descs_);
    model.build_index();

    const uint64_t payload_bytes = file_size - model.header_.data_offset;
    model.payload_bytes_ = static_cast<std::size_t>(payload_bytes);

    if (opts.mode == G385LoadMode::SHARED_POOL) {
        if (payload_bytes > 0) {
            model.shared_buf_ = npu_ctx->alloc_shared_buffer(static_cast<std::size_t>(payload_bytes));
            const uint64_t base_va = model.shared_buf_.va();
            if (!g385_is_aligned(base_va, kG385PageAlign)) {
                throw std::runtime_error("alloc_shared_buffer() returned non-4096-byte-aligned VA");
            }
            pread_exact(fd.get(), model.shared_buf_.data(), static_cast<std::size_t>(payload_bytes),
                        model.header_.data_offset);
            model.payload_base_ = static_cast<const uint8_t*>(model.shared_buf_.data());
        } else {
            throw std::runtime_error(".g385 file has empty payload: " + path);
        }
    } else {
        void* mapped = ::mmap(nullptr, static_cast<std::size_t>(file_size), PROT_READ, MAP_PRIVATE,
                              fd.get(), 0);
        if (mapped == MAP_FAILED) {
            throw std::runtime_error("mmap failed on '" + path + "': " + std::strerror(errno));
        }
        model.mmap_ptr_ = mapped;
        model.mmap_len_ = static_cast<std::size_t>(file_size);
        model.payload_base_ = static_cast<const uint8_t*>(mapped) + model.header_.data_offset;
        if (!g385_is_aligned(reinterpret_cast<uint64_t>(model.payload_base_), kG385PageAlign)) {
            throw std::runtime_error("mmap payload base is not 4096-byte aligned");
        }
    }

    if (opts.verify_payload_crc) {
        if ((model.header_.header_flags & G385_HEADER_FLAG_HAS_PAYLOAD_CRC32) == 0) {
            throw std::runtime_error(
                "verify_payload_crc requested but header lacks payload CRC-32: " + path);
        }
        const uint32_t actual = g385_crc32(model.payload_base_, model.payload_bytes_);
        if (actual != model.header_.payload_crc32) {
            throw std::runtime_error("payload CRC-32 mismatch in '" + path + "'");
        }
    }
    if (opts.verify_tensor_crc) {
        model.verify_all_tensor_crcs();
    }

    return model;
}

const G385TensorDesc* G385Model::find_desc(std::string_view name) const noexcept {
    const auto it = name_index_.find(name);
    return (it == name_index_.end()) ? nullptr : &descs_[it->second];
}

const void* G385Model::ptr_at_file_offset(uint64_t file_offset) const {
    if (payload_base_ == nullptr || file_offset < header_.data_offset ||
        file_offset >= header_.total_file_bytes) {
        throw std::out_of_range("g385 ptr_at_file_offset out of payload bounds");
    }
    return payload_base_ + (file_offset - header_.data_offset);
}

FQ4TensorView G385Model::get_fq4(std::string_view name) const {
    const G385TensorDesc* d = find_desc(name);
    if (!d) {
        throw std::runtime_error("missing tensor in .g385: " + std::string(name));
    }
    const auto dt = static_cast<G385DType>(d->dtype);
    if (!g385_is_fq4(dt)) {
        throw std::runtime_error("tensor '" + std::string(name) + "' is not fractional_q4 (got " +
                                 g385_dtype_name(dt) + ")");
    }
    FQ4TensorView view;
    view.weight_packed = static_cast<const uint8_t*>(ptr_at_file_offset(d->data_offset));
    view.weight_scale = static_cast<const __half*>(ptr_at_file_offset(d->scale_offset));
    view.weight_offset = static_cast<const __half*>(ptr_at_file_offset(d->offset_offset));
    view.n = d->shape[0];
    view.k = d->shape[1];
    view.group_size = d->group_size;
    view.packed_row_stride_bytes = d->packed_row_stride_bytes;
    view.flags = d->flags;
    view.dtype = dt;
    return view;
}

Int4AffineTensorView G385Model::get_int4_affine(std::string_view name) const {
    const G385TensorDesc* d = find_desc(name);
    if (!d) {
        throw std::runtime_error("missing tensor in .g385: " + std::string(name));
    }
    const auto dt = static_cast<G385DType>(d->dtype);
    if (dt != G385DType::INT4_AFFINE_GS32) {
        throw std::runtime_error("tensor '" + std::string(name) +
                                 "' is not INT4_AFFINE_GS32 (got " + g385_dtype_name(dt) + ")");
    }
    Int4AffineTensorView view;
    view.weight_packed = static_cast<const uint8_t*>(ptr_at_file_offset(d->data_offset));
    view.weight_scale = static_cast<const __half*>(ptr_at_file_offset(d->scale_offset));
    view.weight_min = static_cast<const __half*>(ptr_at_file_offset(d->offset_offset));
    view.n = d->shape[0];
    view.k = d->shape[1];
    view.group_size = d->group_size;
    view.packed_row_stride_bytes = d->packed_row_stride_bytes;
    view.flags = d->flags;
    return view;
}

Int8SymTensorView G385Model::get_int8_sym(std::string_view name) const {
    const G385TensorDesc* d = find_desc(name);
    if (!d) {
        throw std::runtime_error("missing tensor in .g385: " + std::string(name));
    }
    const auto dt = static_cast<G385DType>(d->dtype);
    if (dt != G385DType::INT8_SYM_GS32) {
        throw std::runtime_error("tensor '" + std::string(name) + "' is not INT8_SYM_GS32 (got " +
                                 g385_dtype_name(dt) + ")");
    }
    Int8SymTensorView view;
    view.weight = static_cast<const int8_t*>(ptr_at_file_offset(d->data_offset));
    view.weight_scale = static_cast<const __half*>(ptr_at_file_offset(d->scale_offset));
    view.n = d->shape[0];
    view.k = d->shape[1];
    view.group_size = d->group_size;
    view.flags = d->flags;
    return view;
}

BF16TensorView G385Model::get_bf16(std::string_view name) const {
    const G385TensorDesc* d = find_desc(name);
    if (!d) {
        throw std::runtime_error("missing tensor in .g385: " + std::string(name));
    }
    const auto dt = static_cast<G385DType>(d->dtype);
    if (dt != G385DType::BF16) {
        throw std::runtime_error("tensor '" + std::string(name) + "' is not BF16 (got " +
                                 g385_dtype_name(dt) + ")");
    }
    BF16TensorView view;
    view.data = static_cast<const __hip_bfloat16*>(ptr_at_file_offset(d->data_offset));
    std::memcpy(view.shape, d->shape, sizeof(view.shape));
    view.ndims = d->ndims;
    view.flags = d->flags;
    return view;
}

TargetModelView G385Model::target_view() const {
    if (role() != G385Role::TARGET_LLM) {
        throw std::runtime_error("target_view() called on non-TARGET_LLM container");
    }
    TargetModelView v;
    v.embed_tokens = get_fq4("embed_tokens");
    v.lm_head = get_fq4("lm_head");
    v.final_norm = get_bf16("norm.weight");
    v.layers.resize(params().num_layers);
    for (uint32_t l = 0; l < params().num_layers; ++l) {
        auto& lv = v.layers[l];
        lv.input_layernorm = get_bf16(layer_tensor_name(l, ".input_layernorm.weight"));
        lv.post_attention_layernorm =
            get_bf16(layer_tensor_name(l, ".post_attention_layernorm.weight"));
        lv.pre_feedforward_layernorm =
            get_bf16(layer_tensor_name(l, ".pre_feedforward_layernorm.weight"));
        lv.post_feedforward_layernorm =
            get_bf16(layer_tensor_name(l, ".post_feedforward_layernorm.weight"));
        lv.qkv_gate_proj = get_fq4(layer_tensor_name(l, ".self_attn.qkv_gate_proj"));
        lv.o_proj = get_fq4(layer_tensor_name(l, ".self_attn.o_proj"));
        lv.mlp_gate_proj = get_fq4(layer_tensor_name(l, ".mlp.gate_proj"));
        lv.mlp_up_proj = get_fq4(layer_tensor_name(l, ".mlp.up_proj"));
        lv.mlp_down_proj = get_fq4(layer_tensor_name(l, ".mlp.down_proj"));
        lv.is_global_nope = g385_layer_is_global(params(), l);
    }
    return v;
}

DFlash2ModelView G385Model::dflash2_view() const {
    if (role() != G385Role::DFLASH2_DRAFTER) {
        throw std::runtime_error("dflash2_view() called on non-DFLASH2_DRAFTER container");
    }
    DFlash2ModelView v;
    v.fc = get_fq4("fc");
    v.hidden_norm = get_bf16("hidden_norm.weight");
    v.final_norm = get_bf16("norm.weight");
    v.selector_hidden_proj = get_bf16("candidate_selector.hidden_projection.weight");
    v.selector_prev_codebook = get_bf16("candidate_selector.predecessor_codebook");
    v.selector_next_codebook = get_bf16("candidate_selector.successor_codebook");
    v.layers.resize(params().num_layers);
    for (uint32_t l = 0; l < params().num_layers; ++l) {
        auto& lv = v.layers[l];
        lv.input_layernorm = get_bf16(layer_tensor_name(l, ".input_layernorm.weight"));
        lv.post_attention_layernorm =
            get_bf16(layer_tensor_name(l, ".post_attention_layernorm.weight"));
        lv.q_norm = get_bf16(layer_tensor_name(l, ".self_attn.q_norm.weight"));
        lv.k_norm = get_bf16(layer_tensor_name(l, ".self_attn.k_norm.weight"));
        lv.attention_conv_base = get_bf16(layer_tensor_name(l, ".attention_conv.base_kernel"));
        lv.attention_conv_proj =
            get_bf16(layer_tensor_name(l, ".attention_conv.kernel_projection.weight"));
        lv.mlp_conv_base = get_bf16(layer_tensor_name(l, ".mlp_conv.base_kernel"));
        lv.mlp_conv_proj = get_bf16(layer_tensor_name(l, ".mlp_conv.kernel_projection.weight"));
        lv.qkv_proj = get_fq4(layer_tensor_name(l, ".self_attn.qkv_proj"));
        lv.o_proj = get_fq4(layer_tensor_name(l, ".self_attn.o_proj"));
        lv.mlp_gate_proj = get_fq4(layer_tensor_name(l, ".mlp.gate_proj"));
        lv.mlp_up_proj = get_fq4(layer_tensor_name(l, ".mlp.up_proj"));
        lv.mlp_down_proj = get_fq4(layer_tensor_name(l, ".mlp.down_proj"));
    }
    return v;
}

VisionModelView G385Model::vision_view() const {
    if (role() != G385Role::VISION_ENCODER) {
        throw std::runtime_error("vision_view() called on non-VISION_ENCODER container");
    }
    VisionModelView v;
    v.ln_pre_weight = get_bf16("vision_tower.ln_pre.weight");
    v.ln_pre_bias = get_bf16("vision_tower.ln_pre.bias");
    v.ln_post_weight = get_bf16("vision_tower.ln_post.weight");
    v.ln_post_bias = get_bf16("vision_tower.ln_post.bias");
    v.patch_embedding = get_bf16("vision_tower.patch_embedder.patch_embedding.weight");
    v.position_embedding_table =
        get_bf16("vision_tower.patch_embedder.position_embedding_table.weight");
    v.adapter_fc1 = get_bf16("vision_adapter.fc1.weight");
    v.adapter_fc2 = get_bf16("vision_adapter.fc2.weight");
    v.vision_projection = get_bf16("vision_projection.weight");
    v.layers.resize(params().num_layers);
    for (uint32_t l = 0; l < params().num_layers; ++l) {
        auto& lv = v.layers[l];
        constexpr std::string_view kPfx = "vision_tower.layers.";
        lv.norm1_weight = get_bf16(layer_tensor_name(l, ".norm1.weight", kPfx));
        lv.norm1_bias = get_bf16(layer_tensor_name(l, ".norm1.bias", kPfx));
        lv.norm2_weight = get_bf16(layer_tensor_name(l, ".norm2.weight", kPfx));
        lv.norm2_bias = get_bf16(layer_tensor_name(l, ".norm2.bias", kPfx));
        lv.q_proj = get_int4_affine(layer_tensor_name(l, ".attn.q_proj", kPfx));
        lv.q_bias = get_bf16(layer_tensor_name(l, ".attn.q_proj.bias", kPfx));
        lv.k_proj = get_int4_affine(layer_tensor_name(l, ".attn.k_proj", kPfx));
        lv.k_bias = get_bf16(layer_tensor_name(l, ".attn.k_proj.bias", kPfx));
        lv.v_proj = get_int8_sym(layer_tensor_name(l, ".attn.v_proj", kPfx));
        lv.v_bias = get_bf16(layer_tensor_name(l, ".attn.v_proj.bias", kPfx));
        lv.out_proj = get_int4_affine(layer_tensor_name(l, ".attn.proj", kPfx));
        lv.out_bias = get_bf16(layer_tensor_name(l, ".attn.proj.bias", kPfx));
        lv.fc1 = get_int4_affine(layer_tensor_name(l, ".mlp.fc1", kPfx));
        lv.fc1_bias = get_bf16(layer_tensor_name(l, ".mlp.fc1.bias", kPfx));
        lv.fc2 = get_int8_sym(layer_tensor_name(l, ".mlp.fc2", kPfx));
        lv.fc2_bias = get_bf16(layer_tensor_name(l, ".mlp.fc2.bias", kPfx));
    }
    return v;
}

void G385Model::verify_all_tensor_crcs() const {
    for (const auto& desc : descs_) {
        if (desc.tensor_crc32 == 0) continue;
        const uint32_t actual = compute_tensor_crc32(*this, desc);
        if (actual != desc.tensor_crc32) {
            throw std::runtime_error("tensor CRC-32 mismatch for '" +
                                     std::string(g385_tensor_name(desc)) + "'");
        }
    }
}

}  // namespace glimmer385
