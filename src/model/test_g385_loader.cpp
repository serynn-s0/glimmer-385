#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "glimmer385/g385_format.hpp"
#include "glimmer385/g385_loader.hpp"
#include "glimmer385/gpu_kernels.hpp"
#include "glimmer385/npu_hsa.hpp"

using namespace glimmer385;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        std::exit(1);
    }
}

void check_ptr_align(const void* ptr, std::size_t align, const std::string& label) {
    const auto addr = reinterpret_cast<uintptr_t>(ptr);
    require((addr & (align - 1)) == 0,
            label + " not aligned to " + std::to_string(align) + " bytes (addr=" +
                std::to_string(addr) + ")");
}

void verify_common_alignments(const G385Model& model) {
    check_ptr_align(model.payload_base(), kG385PageAlign, "payload_base");
    for (const auto& d : model.tensors()) {
        const std::string name(g385_tensor_name(d));
        check_ptr_align(model.ptr_at_file_offset(d.data_offset), kG385PageAlign,
                        name + ".data");
        if (d.scale_bytes > 0) {
            check_ptr_align(model.ptr_at_file_offset(d.scale_offset), kG385TensorAlign,
                            name + ".scale");
        }
        if (d.offset_bytes > 0) {
            check_ptr_align(model.ptr_at_file_offset(d.offset_offset), kG385TensorAlign,
                            name + ".offset");
        }
    }
}

// Direct gfx1151 CU kernel dereference test on zero-copy SHARED_POOL pointers (NO weight copy!).
// Executes gemv_fq4_w4a8_f32 directly against view.{weight_packed,weight_scale,weight_offset}
// with view.packed_row_stride_bytes and compares ALL N output elements against FP64 CPU reference.
void test_gpu_gemv_zero_copy(const FQ4TensorView& view, const char* label) {
    const int n = static_cast<int>(view.n);
    const int k = static_cast<int>(view.k);
    const int gs = static_cast<int>(view.group_size);
    const int stride = static_cast<int>(view.packed_row_stride_bytes);
    const int ng = k / gs;
    const int half_k = k / 2;

    std::vector<int8_t> h_xeven(half_k), h_xodd(half_k);
    std::vector<int32_t> h_xsum(ng, 0);
    const __half h_xscale = __float2half(0.015625f);  // exact power of 2: 2^-6
    const float x_scale_f = __half2float(h_xscale);

    uint32_t rng = 0x12345678u;
    for (int col = 0; col < k; ++col) {
        rng = rng * 1664525u + 1013904223u;
        const int8_t qv = static_cast<int8_t>(static_cast<int>((rng >> 24) % 255u) - 127);
        if ((col & 1) == 0) {
            h_xeven[col / 2] = qv;
        } else {
            h_xodd[col / 2] = qv;
        }
        h_xsum[col / gs] += static_cast<int32_t>(qv);
    }

    int8_t* d_xeven = nullptr;
    int8_t* d_xodd = nullptr;
    __half* d_xscale = nullptr;
    int32_t* d_xsum = nullptr;
    float* d_y = nullptr;

    auto hip_ok = [](hipError_t e, const char* what) {
        require(e == hipSuccess, std::string(what) + ": " + hipGetErrorString(e));
    };
    hip_ok(hipMalloc(&d_xeven, half_k * sizeof(int8_t)), "hipMalloc x_even");
    hip_ok(hipMalloc(&d_xodd, half_k * sizeof(int8_t)), "hipMalloc x_odd");
    hip_ok(hipMalloc(&d_xscale, sizeof(__half)), "hipMalloc x_scale");
    hip_ok(hipMalloc(&d_xsum, ng * sizeof(int32_t)), "hipMalloc x_sum");
    hip_ok(hipMalloc(&d_y, n * sizeof(float)), "hipMalloc y");

    hip_ok(hipMemcpy(d_xeven, h_xeven.data(), half_k, hipMemcpyHostToDevice), "H2D x_even");
    hip_ok(hipMemcpy(d_xodd, h_xodd.data(), half_k, hipMemcpyHostToDevice), "H2D x_odd");
    hip_ok(hipMemcpy(d_xscale, &h_xscale, sizeof(__half), hipMemcpyHostToDevice), "H2D x_scale");
    hip_ok(hipMemcpy(d_xsum, h_xsum.data(), ng * sizeof(int32_t), hipMemcpyHostToDevice), "H2D x_sum");

    hip_ok(gpu::gemv_fq4_w4a8_f32(
               view.weight_packed, view.weight_scale, view.weight_offset,
               d_xeven, d_xodd, d_xscale, d_xsum, d_y,
               n, k, gs, nullptr, stride),
           "gemv_fq4_w4a8_f32 launch on SHARED_POOL");
    hip_ok(hipDeviceSynchronize(), "hipDeviceSynchronize after GEMV");

    std::vector<float> h_y_gpu(n);
    hip_ok(hipMemcpy(h_y_gpu.data(), d_y, n * sizeof(float), hipMemcpyDeviceToHost), "D2H y");

    (void)hipFree(d_xeven);
    (void)hipFree(d_xodd);
    (void)hipFree(d_xscale);
    (void)hipFree(d_xsum);
    (void)hipFree(d_y);

    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    double worst_row_ref = 0.0;
    for (int row = 0; row < n; ++row) {
        const uint8_t* w_row = view.weight_packed + static_cast<std::size_t>(row) * stride;
        const __half* s_row = view.weight_scale + static_cast<std::size_t>(row) * ng;
        const __half* o_row = view.weight_offset + static_cast<std::size_t>(row) * ng;
        double ref = 0.0;
        for (int g = 0; g < ng; ++g) {
            int64_t dot = 0;
            const int base_byte = (g * gs) / 2;
            const int n_bytes = gs / 2;
            for (int b = 0; b < n_bytes; ++b) {
                const uint8_t packed = w_row[base_byte + b];
                const int64_t q_even = packed & 0x0F;
                const int64_t q_odd = packed >> 4;
                dot += q_even * h_xeven[base_byte + b] + q_odd * h_xodd[base_byte + b];
            }
            const double w_scale = __half2float(s_row[g]);
            const double w_offset = __half2float(o_row[g]);
            ref += (w_scale * static_cast<double>(x_scale_f)) *
                   (static_cast<double>(dot) + w_offset * static_cast<double>(h_xsum[g]));
        }
        const double abs_err = std::fabs(static_cast<double>(h_y_gpu[row]) - ref);
        const double rel_err = abs_err / (std::fabs(ref) + 1e-6);
        if (abs_err > max_abs_err) {
            max_abs_err = abs_err;
            worst_row_ref = ref;
        }
        if (rel_err > max_rel_err) max_rel_err = rel_err;
        // Standard FP32-vs-FP64 tolerance (handles near-zero cancellation across 26 groups).
        require(abs_err <= 1e-4 + 1e-4 * std::fabs(ref),
                std::string("GPU GEMV zero-copy parity failed for ") + label +
                    " row=" + std::to_string(row) + " gpu=" + std::to_string(h_y_gpu[row]) +
                    " ref=" + std::to_string(ref) + " abs_err=" + std::to_string(abs_err));
    }

    std::printf("  GPU GEMV zero-copy %s (N=%d K=%d stride=%d): max_abs_err=%.3e (at ref=%.3e) max_rel_err=%.3e\n",
                label, n, k, stride, max_abs_err, worst_row_ref, max_rel_err);
}

void test_dflash2(const std::string& path, npu::NpuHsaContext* npu_ctx, bool force_mmap) {
    std::printf("=== Testing DFLASH2 (%s) load: %s ===\n",
                force_mmap ? "MMAP_READONLY" : "SHARED_POOL", path.c_str());
    G385LoadOptions opts;
    opts.mode = force_mmap ? G385LoadMode::MMAP_READONLY : G385LoadMode::SHARED_POOL;
    opts.verify_payload_crc = true;
    opts.verify_tensor_crc = true;

    G385Model model = G385Model::load(path, npu_ctx, opts);
    require(model.role() == G385Role::DFLASH2_DRAFTER, "expected DFLASH2_DRAFTER role");
    require(model.params().hidden_size == 6656, "dflash2 hidden_size != 6656");
    require(model.params().intermediate_size == 19968, "dflash2 intermediate_size != 19968");
    require(model.params().num_layers == 5, "dflash2 num_layers != 5");
    require(model.params().num_q_heads == 32, "dflash2 num_q_heads != 32");
    require(model.params().num_kv_heads == 8, "dflash2 num_kv_heads != 8");
    require(model.params().head_dim == 128, "dflash2 head_dim != 128");
    require(model.params().dflash_block_size == 16, "dflash2 block_size != 16");
    require(model.params().dflash_mask_token_id == 201818, "dflash2 mask_token_id != 201818");
    require(model.params().dflash_num_target_layers == 5, "dflash2 target_layer count != 5");
    const uint32_t expected_tids[5] = {1, 13, 25, 37, 49};
    for (int i = 0; i < 5; ++i) {
        require(model.params().dflash_target_layer_ids[i] == expected_tids[i],
                "dflash2 target_layer_id mismatch");
        require(g385_dflash_target_input_layer(model.params(), i) == expected_tids[i] + 1u,
                "dflash2 target input layer helper mismatch");
    }
    require(model.params().norm_weight_mode == static_cast<uint32_t>(G385NormMode::RAW_BF16_DIRECT),
            "dflash2 norm_weight_mode mismatch");
    require(model.tensors().size() == 71, "dflash2 tensor_count != 71");

    verify_common_alignments(model);

    const DFlash2ModelView view = model.dflash2_view();
    require(view.fc.n == 6656 && view.fc.k == 33280 && view.fc.group_size == 256,
            "dflash2 fc shape mismatch");
    require(view.fc.packed_row_stride_bytes == 16640, "dflash2 fc stride mismatch");
    require(view.layers.size() == 5, "dflash2 layers size mismatch");
    for (uint32_t l = 0; l < 5; ++l) {
        const auto& lv = view.layers[l];
        require(lv.qkv_proj.n == 6144 && lv.qkv_proj.k == 6656, "dflash2 qkv_proj shape mismatch");
        require(lv.qkv_proj.packed_row_stride_bytes == 3328, "dflash2 qkv_proj stride mismatch");
        require((lv.qkv_proj.flags & G385_TENSOR_FLAG_FUSED_QKV) != 0,
                "dflash2 qkv_proj missing FUSED_QKV flag");
        // Verify pow2-stride +128 B padding on o_proj (K=4096 -> K/2=2048 -> 2176 B)
        require(lv.o_proj.n == 6656 && lv.o_proj.k == 4096, "dflash2 o_proj shape mismatch");
        require(lv.o_proj.packed_row_stride_bytes == 2176, "dflash2 o_proj stride != 2176");
        require((lv.o_proj.flags & G385_TENSOR_FLAG_ROW_PADDED) != 0,
                "dflash2 o_proj missing ROW_PADDED flag");
        for (uint64_t r = 0; r < lv.o_proj.n; ++r) {
            const uint8_t* pad = lv.o_proj.weight_packed + r * 2176 + 2048;
            for (std::size_t b = 0; b < kG385Pow2StridePadBytes; ++b) {
                require(pad[b] == 0, "dflash2 o_proj trailing pad byte != 0");
            }
        }
        require(lv.mlp_down_proj.packed_row_stride_bytes == 9984,
                "dflash2 down_proj stride mismatch");
        require(!lv.input_layernorm.needs_plus_one(), "dflash2 input_layernorm should not +1");
        require(!lv.post_attention_layernorm.needs_plus_one(),
                "dflash2 post_attention_layernorm should not +1");
        auto q = lv.qkv_proj.slice_rows(0, 4096);
        auto k = lv.qkv_proj.slice_rows(4096, 1024);
        auto v = lv.qkv_proj.slice_rows(5120, 1024);
        require((q.flags & G385_TENSOR_FLAG_FUSED_QKV) == 0, "slice q kept stale FUSED_QKV");
        require((k.flags & G385_TENSOR_FLAG_FUSED_QKV) == 0, "slice k kept stale FUSED_QKV");
        require((v.flags & G385_TENSOR_FLAG_FUSED_QKV) == 0, "slice v kept stale FUSED_QKV");
        check_ptr_align(q.weight_packed, kG385PageAlign, "q.weight_packed");
        check_ptr_align(k.weight_packed, kG385PageAlign, "k.weight_packed");
        check_ptr_align(v.weight_packed, kG385PageAlign, "v.weight_packed");
        check_ptr_align(q.weight_scale, kG385TensorAlign, "q.weight_scale");
        check_ptr_align(k.weight_scale, kG385TensorAlign, "k.weight_scale");
        check_ptr_align(v.weight_scale, kG385TensorAlign, "v.weight_scale");
    }

    if (!force_mmap) {
        // Real gfx1151 CU kernel execution directly on zero-copy SHARED_POOL pointers!
        test_gpu_gemv_zero_copy(view.layers[0].qkv_proj, "dflash2.l0.qkv_proj");
        test_gpu_gemv_zero_copy(view.layers[0].o_proj, "dflash2.l0.o_proj_padded");
    }

    std::printf("PASS DFLASH2: tensors=%zu payload_bytes=%zu va=%p payload_crc32=0x%08x\n",
                model.tensors().size(), model.payload_bytes(), model.payload_base(),
                model.header().payload_crc32);
}

void test_vision(const std::string& path) {
    std::printf("=== Testing VISION MMAP_READONLY load: %s ===\n", path.c_str());
    G385LoadOptions opts;
    opts.verify_payload_crc = true;
    opts.verify_tensor_crc = true;

    G385Model model = G385Model::load_mmap(path, opts);
    require(model.role() == G385Role::VISION_ENCODER, "expected VISION_ENCODER role");
    require(model.params().hidden_size == 1536, "vision hidden_size != 1536");
    require(model.params().intermediate_size == 8960, "vision intermediate_size != 8960");
    require(model.params().num_layers == 50, "vision num_layers != 50");
    require(model.tensors().size() == 809, "vision tensor_count != 809");

    verify_common_alignments(model);
    const VisionModelView view = model.vision_view();
    require(view.layers.size() == 50, "vision layers size != 50");
    require(view.layers[0].q_proj.valid(), "vision q_proj Int4AffineTensorView invalid");
    require(view.layers[0].q_proj.group_size == 32, "vision q_proj group_size != 32");
    require(view.layers[0].v_proj.group_size == 32, "vision v_proj group_size != 32");
    require(view.vision_projection.shape[0] == 6656 && view.vision_projection.shape[1] == 4096,
            "vision_projection shape mismatch");

    // Verify get_fq4 rejects INT4_AFFINE_GS32 (prevents weight_min/weight_offset aliasing).
    bool rejected = false;
    try {
        (void)model.get_fq4("vision_tower.layers.0.attn.q_proj");
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "get_fq4() MUST reject INT4_AFFINE_GS32 tensors");

    std::printf("PASS VISION: tensors=%zu payload_bytes=%zu payload_crc32=0x%08x\n",
                model.tensors().size(), model.payload_bytes(), model.header().payload_crc32);
}

void test_target(const std::string& path, npu::NpuHsaContext* npu_ctx, bool force_mmap) {
    std::printf("=== Testing TARGET_LLM (%s) load: %s ===\n",
                force_mmap ? "MMAP_READONLY" : "SHARED_POOL", path.c_str());
    G385LoadOptions opts;
    opts.mode = (!force_mmap && npu_ctx != nullptr) ? G385LoadMode::SHARED_POOL
                                                    : G385LoadMode::MMAP_READONLY;
    opts.verify_payload_crc = true;
    opts.verify_tensor_crc = true;

    G385Model model = G385Model::load(path, npu_ctx, opts);
    require(model.role() == G385Role::TARGET_LLM, "expected TARGET_LLM role");
    require(model.params().norm_weight_mode ==
                static_cast<uint32_t>(G385NormMode::RAW_BF16_PLUS_ONE_LAYER_NORMS),
            "target norm_weight_mode mismatch");
    require(std::fabs(model.params().output_multiplier - 0.19611613513818404) < 1e-15,
            "target output_multiplier mismatch");
    require(std::fabs(model.params().qk_scale_factor - 3.87f) < 1e-5f,
            "target qk_scale_factor mismatch");
    require(std::fabs(model.params().final_logit_softcapping - 20.0f) < 1e-5f,
            "target final_logit_softcapping mismatch");

    verify_common_alignments(model);
    const TargetModelView view = model.target_view();
    require(!view.final_norm.needs_plus_one(), "target final_norm MUST NOT +1");

    const uint64_t q_dim = static_cast<uint64_t>(model.params().num_q_heads) * model.params().head_dim;
    const uint64_t kv_dim = static_cast<uint64_t>(model.params().num_kv_heads) * model.params().head_dim;
    for (uint32_t l = 0; l < model.params().num_layers; ++l) {
        const auto& lv = view.layers[l];
        require(lv.input_layernorm.needs_plus_one(), "target input_layernorm must +1");
        require(lv.post_attention_layernorm.needs_plus_one(),
                "target post_attention_layernorm must +1");
        require(lv.pre_feedforward_layernorm.needs_plus_one(),
                "target pre_feedforward_layernorm must +1");
        require(lv.post_feedforward_layernorm.needs_plus_one(),
                "target post_feedforward_layernorm must +1");
        require((lv.qkv_gate_proj.flags & G385_TENSOR_FLAG_FUSED_QKV_GATE) != 0,
                "target qkv_gate_proj missing fused flag");
        require(lv.is_global_nope == (l % 4 == 3), "target is_global_nope mismatch");

        // Verify qkv_gate_proj row slicing clears fused flags and preserves alignment.
        auto sq = lv.qkv_gate_proj.slice_rows(0, q_dim);
        auto sk = lv.qkv_gate_proj.slice_rows(q_dim, kv_dim);
        auto sv = lv.qkv_gate_proj.slice_rows(q_dim + kv_dim, kv_dim);
        auto sg = lv.qkv_gate_proj.slice_rows(q_dim + 2 * kv_dim, q_dim);
        for (const auto* s : {&sq, &sk, &sv, &sg}) {
            require((s->flags & G385_TENSOR_FLAG_FUSED_QKV_GATE) == 0,
                    "target qkv_gate_proj slice kept stale fused flag");
            check_ptr_align(s->weight_packed, 16, "target slice weight_packed");
        }

        // Verify o_proj stride & zero trailing pad bytes when ROW_PADDED.
        const uint32_t expected_o_stride = g385_recommended_packed_stride(lv.o_proj.k);
        require(lv.o_proj.packed_row_stride_bytes == expected_o_stride,
                "target o_proj packed_row_stride_bytes mismatch");
        if (expected_o_stride > lv.o_proj.k / 2) {
            require((lv.o_proj.flags & G385_TENSOR_FLAG_ROW_PADDED) != 0,
                    "target o_proj missing ROW_PADDED flag");
            const uint64_t active = lv.o_proj.k / 2;
            const std::size_t pad_len = expected_o_stride - active;
            for (uint64_t r = 0; r < lv.o_proj.n; ++r) {
                const uint8_t* pad = lv.o_proj.weight_packed + r * expected_o_stride + active;
                for (std::size_t b = 0; b < pad_len; ++b) {
                    require(pad[b] == 0, "target o_proj trailing pad byte != 0");
                }
            }
        }
    }
    std::printf("PASS TARGET_LLM: tensors=%zu layers=%u payload_bytes=%zu payload_crc32=0x%08x\n",
                model.tensors().size(), model.params().num_layers, model.payload_bytes(),
                model.header().payload_crc32);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string dflash_path;
        std::string vision_path;
        std::string target_path;
        bool force_mmap = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--dflash2" && i + 1 < argc) {
                dflash_path = argv[++i];
            } else if (arg == "--vision" && i + 1 < argc) {
                vision_path = argv[++i];
            } else if (arg == "--target" && i + 1 < argc) {
                target_path = argv[++i];
            } else if (arg == "--mmap") {
                force_mmap = true;
            } else {
                std::fprintf(stderr, "Usage: %s [--mmap] [--dflash2 p] [--vision p] [--target p]\n",
                             argv[0]);
                return 2;
            }
        }

        if (dflash_path.empty() && vision_path.empty() && target_path.empty()) {
            std::fprintf(stderr, "Error: no model path specified.\n"
                                 "Usage: %s [--mmap] [--dflash2 p] [--vision p] [--target p]\n",
                         argv[0]);
            return 2;
        }

        if (!force_mmap && (!dflash_path.empty() || !target_path.empty())) {
            npu::NpuHsaContext npu_ctx;
            if (!dflash_path.empty()) test_dflash2(dflash_path, &npu_ctx, false);
            if (!target_path.empty()) test_target(target_path, &npu_ctx, false);
        } else {
            if (!dflash_path.empty()) test_dflash2(dflash_path, nullptr, true);
            if (!target_path.empty()) test_target(target_path, nullptr, true);
        }
        if (!vision_path.empty()) {
            test_vision(vision_path);
        }
        std::printf("ALL G385 LOADER CHECKS PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 1;
    }
}
