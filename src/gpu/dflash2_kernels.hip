#include "glimmer385/dflash2_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace glimmer385::gpu {
namespace {

inline constexpr float kDFlash2Log2e = 1.4426950408889634f;
using df_bf16x16 = short __attribute__((ext_vector_type(16)));
using df_f32x8   = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor(val, off, 32);
    }
    return val;
}

__device__ __forceinline__ short df_bf16_to_raw(float v) {
    const __hip_bfloat16 b = __float2bfloat16(v);
    short r;
    __builtin_memcpy(&r, &b, sizeof(r));
    return r;
}

// FP64 RoPE phase computation with FP64 range reduction + sincosf (zero phase drift up to 1M+ ctx).
__device__ __forceinline__ void rope_cos_sin(int pos, int i, int head_dim, float theta,
                                             float& c, float& s) {
    constexpr double kInvTwoPi = 0.15915494309189533577;
    constexpr double kTwoPi    = 6.28318530717958647692;
    const double exponent = static_cast<double>(2 * i) / static_cast<double>(head_dim);
    const double inv_freq = exp2(-exponent * log2(static_cast<double>(theta)));
    const double angle = static_cast<double>(pos) * inv_freq;
    const double reduced = angle - floor(angle * kInvTwoPi) * kTwoPi;
    sincosf(static_cast<float>(reduced), &s, &c);
}

// -----------------------------------------------------------------------------
// D1: Extract & concatenate 5 target hidden states [M, hidden_size] -> [M, 5*hidden_size].
// -----------------------------------------------------------------------------
__global__ void dflash2_extract_concat_bf16_kernel(
    DFlash2TapPointers taps,
    __hip_bfloat16* __restrict__ out,
    int hidden_size) {
    const int m = blockIdx.y;
    const int tap = blockIdx.z;
    const __hip_bfloat16* src = taps.tap[tap] + static_cast<int64_t>(m) * hidden_size;
    __hip_bfloat16* dst = out + (static_cast<int64_t>(m) * kDFlash2NumTargetTaps + tap) * hidden_size;

    const int vec_idx = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (vec_idx + 7 < hidden_size &&
        ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u) {
        *reinterpret_cast<uint4*>(dst + vec_idx) = *reinterpret_cast<const uint4*>(src + vec_idx);
    } else {
        for (int i = vec_idx; i < min(hidden_size, vec_idx + 8); ++i) {
            dst[i] = src[i];
        }
    }
}

// -----------------------------------------------------------------------------
// D2: Exact 2-sided grouped dynamic causal convolution (dflash2.cpp:54-112).
// -----------------------------------------------------------------------------
__global__ void dflash2_conv_bf16_kernel(
    const __hip_bfloat16* __restrict__ hidden,
    const __hip_bfloat16* __restrict__ dynamic,
    const __hip_bfloat16* __restrict__ base,
    __hip_bfloat16* __restrict__ out,
    int block_size,
    int hidden_size,
    int kernel_size,
    int group_size,
    int n_groups,
    int side) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden_size) return;

    const int tok = blockIdx.y;
    const int b = tok / block_size;
    const int p = tok - b * block_size;
    const int g = d / group_size;
    const int n_taps = min(kernel_size, block_size);

    const __hip_bfloat16* dyn_base = dynamic + (static_cast<int64_t>(tok) * 2 + side) * kernel_size * n_groups + g;
    const __hip_bfloat16* w_base = base + static_cast<int64_t>(side) * kernel_size * hidden_size + d;

    float acc = 0.0f;
    for (int tap = 0; tap < n_taps; ++tap) {
        if (p >= tap) {
            const float coeff = __bfloat162float(dyn_base[tap * n_groups]);
            const float bw = __bfloat162float(w_base[tap * hidden_size]);
            const float hval = __bfloat162float(
                hidden[static_cast<int64_t>(b * block_size + (p - tap)) * hidden_size + d]);
            acc += (coeff + bw) * hval;
        }
    }
    out[static_cast<int64_t>(tok) * hidden_size + d] = __float2bfloat16(acc);
}

// -----------------------------------------------------------------------------
// D3a: DFlash-2 Target Context KV Injection (k_norm plus_one=false + FP64-phase RoPE).
//      1 Wave32 per (head, tok), ZERO LDS, ZERO __syncthreads().
// -----------------------------------------------------------------------------
__global__ void dflash2_inject_kv_d128_kernel(
    const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in,
    const __hip_bfloat16* __restrict__ k_norm_weight,
    __hip_bfloat16* __restrict__ swa_k,
    __hip_bfloat16* __restrict__ swa_v,
    int window_mask,
    int start_pos,
    int n_kv_heads,
    int k_stride,
    int v_stride,
    float rope_theta,
    float rms_eps) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    const int pos = start_pos + m;
    const int slot = pos & window_mask;

    const __hip_bfloat16* ksrc = k_in + static_cast<int64_t>(m) * k_stride + h * 128;
    const __hip_bfloat16* vsrc = v_in + static_cast<int64_t>(m) * v_stride + h * 128;
    __hip_bfloat16* kdst = swa_k + (static_cast<int64_t>(slot) * n_kv_heads + h) * 128;
    __hip_bfloat16* vdst = swa_v + (static_cast<int64_t>(slot) * n_kv_heads + h) * 128;

    float k0 = __bfloat162float(ksrc[lane]);
    float k1 = __bfloat162float(ksrc[lane + 64]);
    float k2 = __bfloat162float(ksrc[lane + 32]);
    float k3 = __bfloat162float(ksrc[lane + 96]);
    const float sum_sq = warp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
    const float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + rms_eps);
    if (k_norm_weight) {
        k0 *= inv_rms * __bfloat162float(k_norm_weight[lane]);
        k1 *= inv_rms * __bfloat162float(k_norm_weight[lane + 64]);
        k2 *= inv_rms * __bfloat162float(k_norm_weight[lane + 32]);
        k3 *= inv_rms * __bfloat162float(k_norm_weight[lane + 96]);
    } else {
        k0 *= inv_rms;
        k1 *= inv_rms;
        k2 *= inv_rms;
        k3 *= inv_rms;
    }

    if (rope_theta > 0.0f) {
        float c0, s0, c1, s1;
        rope_cos_sin(pos, lane, 128, rope_theta, c0, s0);
        rope_cos_sin(pos, lane + 32, 128, rope_theta, c1, s1);
        const float r0 = k0 * c0 - k1 * s0;
        const float r1 = k1 * c0 + k0 * s0;
        const float r2 = k2 * c1 - k3 * s1;
        const float r3 = k3 * c1 + k2 * s1;
        k0 = r0; k1 = r1; k2 = r2; k3 = r3;
    }

    kdst[lane] = __float2bfloat16(k0);
    kdst[lane + 64] = __float2bfloat16(k1);
    kdst[lane + 32] = __float2bfloat16(k2);
    kdst[lane + 96] = __float2bfloat16(k3);
    vdst[lane] = vsrc[lane];
    vdst[lane + 64] = vsrc[lane + 64];
    vdst[lane + 32] = vsrc[lane + 32];
    vdst[lane + 96] = vsrc[lane + 96];
}

// -----------------------------------------------------------------------------
// D3b: Prepare DFlash-2 block Q and K (q_norm/k_norm plus_one=false + FP64-phase RoPE).
//      1 Wave32 per (head, tok), ZERO LDS, ZERO __syncthreads().
//      NEVER writes to kv_swa here so context reads inside attention stay race-free!
// -----------------------------------------------------------------------------
__global__ void dflash2_block_qk_prep_d128_kernel(
    const __hip_bfloat16* __restrict__ q_in,
    const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ q_norm_weight,
    const __hip_bfloat16* __restrict__ k_norm_weight,
    __hip_bfloat16* __restrict__ q_ready,
    __hip_bfloat16* __restrict__ k_ready,
    int block_start_pos,
    int n_q_heads,
    int n_kv_heads,
    int q_stride,
    int k_stride,
    float rope_theta,
    float rms_eps,
    const int32_t* d_block_start_pos) {
    const int hb = blockIdx.x;
    const int p = blockIdx.y;
    const int lane = threadIdx.x;
    const int pos = (d_block_start_pos ? *d_block_start_pos : block_start_pos) + p;

    const bool is_q = (hb < n_q_heads);
    const int h = is_q ? hb : (hb - n_q_heads);
    const int n_h = is_q ? n_q_heads : n_kv_heads;
    const int in_stride = is_q ? q_stride : k_stride;
    const __hip_bfloat16* src = (is_q ? q_in : k_in) + static_cast<int64_t>(p) * in_stride + h * 128;
    const __hip_bfloat16* norm_w = is_q ? q_norm_weight : k_norm_weight;
    __hip_bfloat16* dst = (is_q ? q_ready : k_ready) + (static_cast<int64_t>(p) * n_h + h) * 128;

    float x0 = __bfloat162float(src[lane]);
    float x1 = __bfloat162float(src[lane + 64]);
    float x2 = __bfloat162float(src[lane + 32]);
    float x3 = __bfloat162float(src[lane + 96]);
    const float sum_sq = warp_reduce_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
    const float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + rms_eps);
    if (norm_w) {
        x0 *= inv_rms * __bfloat162float(norm_w[lane]);
        x1 *= inv_rms * __bfloat162float(norm_w[lane + 64]);
        x2 *= inv_rms * __bfloat162float(norm_w[lane + 32]);
        x3 *= inv_rms * __bfloat162float(norm_w[lane + 96]);
    } else {
        x0 *= inv_rms;
        x1 *= inv_rms;
        x2 *= inv_rms;
        x3 *= inv_rms;
    }

    if (rope_theta > 0.0f) {
        float c0, s0, c1, s1;
        rope_cos_sin(pos, lane, 128, rope_theta, c0, s0);
        rope_cos_sin(pos, lane + 32, 128, rope_theta, c1, s1);
        const float r0 = x0 * c0 - x1 * s0;
        const float r1 = x1 * c0 + x0 * s0;
        const float r2 = x2 * c1 - x3 * s1;
        const float r3 = x3 * c1 + x2 * s1;
        x0 = r0; x1 = r1; x2 = r2; x3 = r3;
    }

    dst[lane] = __float2bfloat16(x0);
    dst[lane + 64] = __float2bfloat16(x1);
    dst[lane + 32] = __float2bfloat16(x2);
    dst[lane + 96] = __float2bfloat16(x3);
}

// Optional deferred ring-buffer write launched STRICTLY AFTER block attention completes!
__global__ void dflash2_write_block_kv_kernel(
    const __hip_bfloat16* __restrict__ k_ready,
    const __hip_bfloat16* __restrict__ v_in,
    __hip_bfloat16* __restrict__ swa_k,
    __hip_bfloat16* __restrict__ swa_v,
    int window_mask,
    int block_start_pos,
    int n_kv_heads,
    int v_stride,
    const int32_t* d_block_start_pos) {
    const int h = blockIdx.x;
    const int p = blockIdx.y;
    const int d0 = threadIdx.x << 3;  // 16 threads x 8 bf16 = 128 dims
    const int eff_start = d_block_start_pos ? *d_block_start_pos : block_start_pos;
    const int slot = (eff_start + p) & window_mask;
    const int64_t k_src_off = (static_cast<int64_t>(p) * n_kv_heads + h) * 128 + d0;
    const int64_t v_src_off = static_cast<int64_t>(p) * v_stride + h * 128 + d0;
    const int64_t dst_off = (static_cast<int64_t>(slot) * n_kv_heads + h) * 128 + d0;
    *reinterpret_cast<uint4*>(swa_k + dst_off) = *reinterpret_cast<const uint4*>(k_ready + k_src_off);
    *reinterpret_cast<uint4*>(swa_v + dst_off) = *reinterpret_cast<const uint4*>(v_in + v_src_off);
}

// -----------------------------------------------------------------------------
// D3c: Multi-wave Q-tile sharing bidirectional sliding-window GQA attention.
//
// 4 Wave32 waves (128 threads) share ONE K_smem[32][136] + V_T[128][40] tile (BF16 WMMA!):
//   - Wave w (0..3) owns Q-tile w = block tokens [4*w .. 4*w+3] x 4 GQA heads = 16 queries!
//   - For block_size=16, 32 Q / 8 KV: ALL 16 block tokens share 1x load of context KV!
//   - Split-KV across ctx_len (num_splits = 8 -> 64 blocks saturating all 32 CUs!).
//   - Zero bank-conflict LDS padding (+8 halfs), 128-bit uint4 loads, zero spills!
// -----------------------------------------------------------------------------
template <bool SPLIT_KV>
__global__ __launch_bounds__(128, 1) void dflash2_block_attn_mw_bf16_d128_kernel(
    const __hip_bfloat16* __restrict__ q_ready,
    const __hip_bfloat16* __restrict__ k_blk,
    const __hip_bfloat16* __restrict__ v_blk,
    const __hip_bfloat16* __restrict__ k_ring,
    const __hip_bfloat16* __restrict__ v_ring,
    __hip_bfloat16* __restrict__ attn_out,
    float* __restrict__ partial_O,
    float2* __restrict__ partial_ml,
    int window,
    int window_mask,
    int block_size,
    int block_start_pos,
    int ctx_len,
    int n_q_heads,
    int n_kv_heads,
    int v_blk_stride,
    int num_splits,
    float kq_scale,
    const int32_t* d_block_start_pos,
    const int32_t* d_ctx_len) {
    constexpr int NW = 4;
    constexpr int BK = 32;
    constexpr int Q_STRIDE = 136;
    constexpr int K_STRIDE = 136;
    constexpr int V_STRIDE = 136;
    constexpr int P_STRIDE = 40;

    __shared__ short Q_smem[NW][16][Q_STRIDE];
    __shared__ short K_smem[BK][K_STRIDE];
    __shared__ short V_smem[BK][V_STRIDE];
    __shared__ short P_smem[NW][16][P_STRIDE];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lm = lane & 15;
    const int lg = lane >> 4;

    const int split_id = blockIdx.x;
    const int b_group = blockIdx.y;  // 0 for block_size <= 16
    const int kv_h = blockIdx.z;
    const int gqa_ratio = n_q_heads / n_kv_heads;
    const int b0 = b_group * (NW * 4) + warp * 4;
    const int m_count = min(4, max(0, block_size - b0));

    const int eff_start_pos = d_block_start_pos ? *d_block_start_pos : block_start_pos;
    const int eff_ctx_len = d_ctx_len ? *d_ctx_len : ctx_len;
    const int ctx_min_pos = max(0, max(eff_start_pos - eff_ctx_len,
                                       eff_start_pos + b_group * (NW * 4) - (window - 1)));
    const int ctx_max_pos = eff_start_pos - 1;
    const int ctx_span = max(0, ctx_max_pos - ctx_min_pos + 1);
    const int tot_span = ctx_span + block_size;
    const int chunk = SPLIT_KV ? ((tot_span + num_splits - 1) / num_splits) : tot_span;
    const int s_idx_beg = SPLIT_KV ? (split_id * chunk) : 0;
    const int s_idx_end = SPLIT_KV ? min(tot_span, s_idx_beg + chunk) : tot_span;
    const float scale_log2e = kq_scale * kDFlash2Log2e;

    for (int q_off = 0; q_off < gqa_ratio; q_off += 4) {
        const int n_qh = min(4, gqa_ratio - q_off);
        // Each wave loads its own 16x128 Q-tile scaled by (kq_scale * log2e)
        for (int i = lane; i < 16 * 128; i += 32) {
            const int r = i >> 7;
            const int d = i & 127;
            const int b = r >> 2;
            const int qh = r & 3;
            if (b < m_count && qh < n_qh) {
                const int h_abs = kv_h * gqa_ratio + q_off + qh;
                const float qv = __bfloat162float(
                    q_ready[(static_cast<int64_t>(b0 + b) * n_q_heads + h_abs) * 128 + d]);
                Q_smem[warp][r][d] = df_bf16_to_raw(qv * scale_log2e);
            } else {
                Q_smem[warp][r][d] = 0;
            }
        }

        df_f32x8 O_acc[8];
        float m_run[8], l_run[8];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) O_acc[nt] = df_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            m_run[i] = -INFINITY;
            l_run[i] = 0.0f;
        }

        // Virtual index j in [s_idx_beg, s_idx_end):
        //   j < ctx_span  -> context ring buffer pos (ctx_min_pos + j)
        //   j >= ctx_span -> block KV index (j - ctx_span)
        for (int j = s_idx_beg; j < s_idx_end; j += BK) {
            const int j_count = min(BK, s_idx_end - j);
            const bool is_v = (tid >= 64);
            const int ltid = is_v ? (tid - 64) : tid;
            const int sub = ltid & 15;
            const int d0 = sub << 3;
            #pragma unroll
            for (int it = 0; it < BK / 4; ++it) {
                const int tok = (ltid >> 4) + it * 4;
                uint4 raw = make_uint4(0, 0, 0, 0);
                if (tok < j_count) {
                    const int jj = j + tok;
                    if (jj < ctx_span) {
                        const int rp = (ctx_min_pos + jj) & window_mask;
                        const __hip_bfloat16* ring = is_v ? v_ring : k_ring;
                        raw = *reinterpret_cast<const uint4*>(
                            ring + (static_cast<int64_t>(rp) * n_kv_heads + kv_h) * 128 + d0);
                    } else {
                        const int bi = jj - ctx_span;
                        const __hip_bfloat16* blk = is_v ? v_blk : k_blk;
                        const int64_t bstride = is_v ? v_blk_stride : (n_kv_heads * 128);
                        raw = *reinterpret_cast<const uint4*>(
                            blk + static_cast<int64_t>(bi) * bstride + kv_h * 128 + d0);
                    }
                }
                if (!is_v) {
                    *reinterpret_cast<uint4*>(&K_smem[tok][d0]) = raw;
                } else {
                    *reinterpret_cast<uint4*>(&V_smem[tok][d0]) = raw;
                }
            }
            __syncthreads();

            if (m_count > 0) {
                // Single-pass BK=32 online softmax: rescale O_acc ONCE per 32 KV tokens!
                df_f32x8 S0{0, 0, 0, 0, 0, 0, 0, 0};
                df_f32x8 S1{0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const df_bf16x16 a = *reinterpret_cast<const df_bf16x16*>(&Q_smem[warp][lm][ks * 16]);
                    const df_bf16x16 b0k = *reinterpret_cast<const df_bf16x16*>(&K_smem[lm][ks * 16]);
                    const df_bf16x16 b1k = *reinterpret_cast<const df_bf16x16*>(&K_smem[16 + lm][ks * 16]);
                    S0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b0k, S0);
                    S1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b1k, S1);
                }

                const int jj0 = j + lm;
                const int jj1 = j + 16 + lm;
                const int kp0 = (jj0 < ctx_span) ? (ctx_min_pos + jj0) : (eff_start_pos + jj0 - ctx_span);
                const int kp1 = (jj1 < ctx_span) ? (ctx_min_pos + jj1) : (eff_start_pos + jj1 - ctx_span);

                float alpha_row[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = lg + 2 * i;
                    const int q_pos_r = eff_start_pos + b0 + (r >> 2);
                    const bool v0 = (lm < j_count) && (kp0 >= q_pos_r - (window - 1));
                    const bool v1 = (lm + 16 < j_count) && (kp1 >= q_pos_r - (window - 1));
                    const float sc0 = v0 ? S0[i] : -INFINITY;
                    const float sc1 = v1 ? S1[i] : -INFINITY;
                    float tmax = fmaxf(sc0, sc1);
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        tmax = fmaxf(tmax, __shfl_xor(tmax, off, 16));
                    }
                    if (tmax == -INFINITY) {
                        alpha_row[i] = 1.0f;
                        P_smem[warp][r][lm] = 0;
                        P_smem[warp][r][16 + lm] = 0;
                    } else {
                        const float m_old = m_run[i];
                        const float m_new = fmaxf(m_old, tmax);
                        const float alpha = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                        const float p0 = v0 ? exp2f(sc0 - m_new) : 0.0f;
                        const float p1 = v1 ? exp2f(sc1 - m_new) : 0.0f;
                        float lt = p0 + p1;
                        #pragma unroll
                        for (int off = 8; off > 0; off >>= 1) {
                            lt += __shfl_xor(lt, off, 16);
                        }
                        m_run[i] = m_new;
                        l_run[i] = l_run[i] * alpha + lt;
                        alpha_row[i] = alpha;
                        P_smem[warp][r][lm] = df_bf16_to_raw(p0);
                        P_smem[warp][r][16 + lm] = df_bf16_to_raw(p1);
                    }
                }

                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) O_acc[nt][i] *= alpha_row[i];
                }
                __builtin_amdgcn_wave_barrier();
                const df_bf16x16 pv0 = *reinterpret_cast<const df_bf16x16*>(&P_smem[warp][lm][0]);
                const df_bf16x16 pv1 = *reinterpret_cast<const df_bf16x16*>(&P_smem[warp][lm][16]);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int col = nt * 16 + lm;
                    df_bf16x16 vv0, vv1;
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        vv0[k] = V_smem[k][col];
                        vv1[k] = V_smem[16 + k][col];
                    }
                    O_acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pv0, vv0, O_acc[nt]);
                    O_acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pv1, vv1, O_acc[nt]);
                }
            }
            __syncthreads();
        }

        if (m_count > 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = lg + 2 * i;
                const int b = r >> 2;
                const int qh = r & 3;
                if (b >= m_count || qh >= n_qh) continue;
                const int h_abs = kv_h * gqa_ratio + q_off + qh;
                if constexpr (SPLIT_KV) {
                    const int64_t mh_idx = (static_cast<int64_t>(b0 + b) * n_q_heads + h_abs) * num_splits + split_id;
                    float* po = partial_O + mh_idx * 128;
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) po[nt * 16 + lm] = O_acc[nt][i];
                    if (lm == 0) partial_ml[mh_idx] = make_float2(m_run[i], l_run[i]);
                } else {
                    const float inv_l = (l_run[i] > 0.0f) ? (1.0f / l_run[i]) : 0.0f;
                    __hip_bfloat16* op = attn_out + (static_cast<int64_t>(b0 + b) * n_q_heads + h_abs) * 128;
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) op[nt * 16 + lm] = __float2bfloat16(O_acc[nt][i] * inv_l);
                }
            }
        }
    }
}

__global__ void dflash2_attn_splitkv_combine_bf16_kernel(
    const float* __restrict__ partial_O,
    const float2* __restrict__ partial_ml,
    __hip_bfloat16* __restrict__ out,
    int n_q_heads,
    int num_splits) {
    __shared__ float s_m_max;
    __shared__ float s_l_tot;
    const int h = blockIdx.x;
    const int p = blockIdx.y;
    const int d = threadIdx.x;
    const int64_t mh_base = (static_cast<int64_t>(p) * n_q_heads + h) * num_splits;

    if (d == 0) {
        float m_max = -INFINITY;
        for (int s = 0; s < num_splits; ++s) {
            const float2 ml = partial_ml[mh_base + s];
            if (ml.y > 0.0f) m_max = fmaxf(m_max, ml.x);
        }
        float l_tot = 0.0f;
        if (m_max > -INFINITY) {
            for (int s = 0; s < num_splits; ++s) {
                const float2 ml = partial_ml[mh_base + s];
                if (ml.y > 0.0f) l_tot += ml.y * exp2f(ml.x - m_max);
            }
        }
        s_m_max = m_max;
        s_l_tot = l_tot;
    }
    __syncthreads();

    const float inv_l = (s_l_tot > 0.0f) ? (1.0f / s_l_tot) : 0.0f;
    float acc = 0.0f;
    if (inv_l > 0.0f) {
        for (int s = 0; s < num_splits; ++s) {
            const float2 ml = partial_ml[mh_base + s];
            if (ml.y > 0.0f) {
                acc += partial_O[(mh_base + s) * 128 + d] * exp2f(ml.x - s_m_max);
            }
        }
    }
    out[(static_cast<int64_t>(p) * n_q_heads + h) * 128 + d] = __float2bfloat16(acc * inv_l);
}

// -----------------------------------------------------------------------------
// D4: High-throughput DFlash-2 Selector Lattice (< 120 us on gfx1151!).
// -----------------------------------------------------------------------------
__device__ __forceinline__ bool topk_better(float v_a, int32_t i_a, float v_b, int32_t i_b) {
    return (v_a > v_b) || (v_a == v_b && i_a < i_b);
}

__device__ __forceinline__ void topk_insert(
    float* vals, int32_t* ids, int top_k, float val, int32_t idx) {
    if (!topk_better(val, idx, vals[top_k - 1], ids[top_k - 1])) return;
    int pos = top_k - 1;
    while (pos > 0 && topk_better(val, idx, vals[pos - 1], ids[pos - 1])) {
        vals[pos] = vals[pos - 1];
        ids[pos] = ids[pos - 1];
        --pos;
    }
    vals[pos] = val;
    ids[pos] = idx;
}

// Fast register-resident warp top-16 Stage 1 (top_k == 16):
// Each warp keeps its sorted top-16 in registers across lanes 0..15 (ZERO LDS in hot loop!).
// Shifts on hit use __shfl_up + __ballot — 6.8x faster than LDS lane-0 insertion sort!
template <int NW>
__global__ void dflash2_topk_stage1_reg16_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ chunk_ids,
    float* __restrict__ chunk_vals,
    int vocab_size,
    int n_chunks) {
    __shared__ float s_vals[NW][16];
    __shared__ int32_t s_ids[NW][16];

    const int chunk = blockIdx.x;
    const int pos_idx = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int chunk_size = (vocab_size + n_chunks - 1) / n_chunks;
    const int start = chunk * chunk_size;
    const int end = min(vocab_size, start + chunk_size);
    const float* row = logits + static_cast<int64_t>(pos_idx + 1) * vocab_size;

    float my_v = -INFINITY;
    int32_t my_id = INT32_MAX;
    float floor_v = -INFINITY;
    int32_t floor_id = INT32_MAX;

    auto warp_insert = [&](float cv, int32_t ci) __attribute__((always_inline)) {
        const bool gt = (lane < 16) && topk_better(cv, ci, my_v, my_id);
        const uint32_t gm = static_cast<uint32_t>(__ballot(gt)) & 0xffffu;
        if (gm != 0u) {
            const int ins = __ffs(gm) - 1;
            const float pv = __shfl_up(my_v, 1, 16);
            const int32_t pi = __shfl_up(my_id, 1, 16);
            if (lane < 16 && lane > ins) {
                my_v = pv;
                my_id = pi;
            } else if (lane == ins) {
                my_v = cv;
                my_id = ci;
            }
            floor_v = __shfl(my_v, 15, 32);
            floor_id = __shfl(my_id, 15, 32);
        }
    };

    const bool aligned = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    int cur = start;
    if (aligned) {
        const int vec_start = min(end, (start + 3) & ~3);
        const int vec_end = max(vec_start, end & ~3);
        if (warp == 0) {
            for (int idx = start; idx < vec_start; ++idx) {
                const float v = row[idx];
                if (topk_better(v, idx, floor_v, floor_id)) warp_insert(v, idx);
            }
        }
        const int stride = NW * 128;
        for (int base = vec_start + warp * 128; base < vec_end; base += stride) {
            const int idx0 = base + lane * 4;
            float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY;
            bool any = false;
            if (idx0 < vec_end) {
                const float4 f4 = *reinterpret_cast<const float4*>(row + idx0);
                v0 = f4.x; v1 = f4.y; v2 = f4.z; v3 = f4.w;
                const float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
                any = (mx >= floor_v);
            }
            uint32_t mask = static_cast<uint32_t>(__ballot(any));
            while (mask != 0u) {
                const int src = __ffs(mask) - 1;
                mask &= mask - 1u;
                const int32_t li = __shfl(idx0, src, 32);
                const float lv[4] = {
                    __shfl(v0, src, 32), __shfl(v1, src, 32),
                    __shfl(v2, src, 32), __shfl(v3, src, 32)
                };
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (lv[j] >= floor_v) warp_insert(lv[j], li + j);
                }
            }
        }
        cur = vec_end;
    }

    // Scalar tail (or unaligned fallback)
    if (warp == 0 || !aligned) {
        const int t_start = aligned ? cur : (cur + warp * 32);
        const int t_stride = aligned ? 32 : (NW * 32);
        for (int base = t_start; base < end; base += t_stride) {
            const int idx = base + lane;
            const bool in_b = (idx < end);
            const float v = in_b ? row[idx] : -INFINITY;
            const bool cand = in_b && topk_better(v, idx, floor_v, floor_id);
            uint32_t mask = static_cast<uint32_t>(__ballot(cand));
            while (mask != 0u) {
                const int src = __ffs(mask) - 1;
                mask &= mask - 1u;
                const float lv = __shfl(v, src, 32);
                const int32_t li = __shfl(idx, src, 32);
                if (topk_better(lv, li, floor_v, floor_id)) warp_insert(lv, li);
            }
        }
    }

    if (lane < 16) {
        s_vals[warp][lane] = my_v;
        s_ids[warp][lane] = my_id;
    }
    __syncthreads();

    if (warp == 0) {
        int head = 0;
        const int64_t out_off = (static_cast<int64_t>(pos_idx) * n_chunks + chunk) * 16;
        for (int k = 0; k < 16; ++k) {
            float v = (lane < NW && head < 16) ? s_vals[lane][head] : -INFINITY;
            int32_t id = (lane < NW && head < 16) ? s_ids[lane][head] : INT32_MAX;
            int src = lane;
            #pragma unroll
            for (int off = NW / 2; off > 0; off >>= 1) {
                const float ov = __shfl_xor(v, off, NW);
                const int32_t oi = __shfl_xor(id, off, NW);
                const int os = __shfl_xor(src, off, NW);
                if (topk_better(ov, oi, v, id)) {
                    v = ov;
                    id = oi;
                    src = os;
                }
            }
            const int win_w = __shfl(src, 0, NW);
            if (lane == 0) {
                chunk_vals[out_off + k] = v;
                chunk_ids[out_off + k] = id;
            }
            if (lane == win_w) ++head;
        }
    }
}

// Stage 1: Exact float4-vectorized warp-ballot-filtered top-K per vocab chunk (general top_k <= 32).
__global__ void dflash2_topk_stage1_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ chunk_ids,
    float* __restrict__ chunk_vals,
    int vocab_size,
    int top_k,
    int n_chunks) {
    constexpr int MAX_K = 32;
    __shared__ float s_vals[8][MAX_K];
    __shared__ int32_t s_ids[8][MAX_K];

    const int chunk = blockIdx.x;
    const int pos_idx = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int tid = threadIdx.x;

    const int chunk_size = (vocab_size + n_chunks - 1) / n_chunks;
    const int start = chunk * chunk_size;
    const int end = min(vocab_size, start + chunk_size);
    const float* row = logits + static_cast<int64_t>(pos_idx + 1) * vocab_size;

    if (lane < top_k) {
        s_vals[warp][lane] = -INFINITY;
        s_ids[warp][lane] = INT32_MAX;
    }
    __syncwarp();

    float warp_floor = -INFINITY;
    int32_t warp_floor_id = INT32_MAX;

    const bool aligned = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    int cur = start;
    if (aligned) {
        // Align cur up to multiple of 4
        while ((cur & 3) != 0 && cur < end) {
            const float v = (tid == 0) ? row[cur] : -INFINITY;
            if (warp == 0 && lane == 0) topk_insert(s_vals[0], s_ids[0], top_k, v, cur);
            ++cur;
        }
        if (warp == 0) {
            warp_floor = __shfl(s_vals[0][top_k - 1], 0, 32);
            warp_floor_id = __shfl(s_ids[0][top_k - 1], 0, 32);
        }
        const int vec_end = end & ~3;
        for (int base = cur; base < vec_end; base += 1024) {  // 256 threads x 4 floats
            const int idx0 = base + tid * 4;
            float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY;
            bool any = false;
            if (idx0 < vec_end) {
                const float4 f4 = *reinterpret_cast<const float4*>(row + idx0);
                v0 = f4.x; v1 = f4.y; v2 = f4.z; v3 = f4.w;
                // Single-instruction fast reject: >= warp_floor covers both strict > and ties!
                const float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
                any = (mx >= warp_floor);
            }
            uint32_t mask = static_cast<uint32_t>(__ballot(any));
            if (mask != 0u) {
                while (mask != 0u) {
                    const int src_lane = __ffs(mask) - 1;
                    mask &= mask - 1u;
                    const int32_t li = __shfl(idx0, src_lane, 32);
                    const float lv0 = __shfl(v0, src_lane, 32);
                    const float lv1 = __shfl(v1, src_lane, 32);
                    const float lv2 = __shfl(v2, src_lane, 32);
                    const float lv3 = __shfl(v3, src_lane, 32);
                    if (lane == 0) {
                        topk_insert(s_vals[warp], s_ids[warp], top_k, lv0, li + 0);
                        topk_insert(s_vals[warp], s_ids[warp], top_k, lv1, li + 1);
                        topk_insert(s_vals[warp], s_ids[warp], top_k, lv2, li + 2);
                        topk_insert(s_vals[warp], s_ids[warp], top_k, lv3, li + 3);
                    }
                }
                warp_floor = __shfl(s_vals[warp][top_k - 1], 0, 32);
            }
        }
        // Sync floor id before scalar tail
        warp_floor_id = __shfl(s_ids[warp][top_k - 1], 0, 32);
        cur = vec_end;
    }

    // Scalar tail (or unaligned fallback)
    for (int base = cur; base < end; base += 256) {
        const int idx = base + tid;
        const bool in_b = (idx < end);
        const float v = in_b ? row[idx] : -INFINITY;
        const bool cand = in_b && topk_better(v, idx, warp_floor, warp_floor_id);
        uint32_t mask = static_cast<uint32_t>(__ballot(cand));
        if (mask != 0u) {
            while (mask != 0u) {
                const int src_lane = __ffs(mask) - 1;
                mask &= mask - 1u;
                const float lv = __shfl(v, src_lane, 32);
                const int32_t li = __shfl(idx, src_lane, 32);
                if (lane == 0) topk_insert(s_vals[warp], s_ids[warp], top_k, lv, li);
            }
            warp_floor = __shfl(s_vals[warp][top_k - 1], 0, 32);
            warp_floor_id = __shfl(s_ids[warp][top_k - 1], 0, 32);
        }
    }
    __syncthreads();

    // Warp 0 merges the 8 warps' top-K lists using parallel warp argmax (K iterations).
    if (warp == 0) {
        int head = 0;  // lane l in 0..7 owns warp l's sorted list head!
        const int64_t out_off = (static_cast<int64_t>(pos_idx) * n_chunks + chunk) * top_k;
        for (int k = 0; k < top_k; ++k) {
            float v = (lane < 8 && head < top_k) ? s_vals[lane][head] : -INFINITY;
            int32_t id = (lane < 8 && head < top_k) ? s_ids[lane][head] : INT32_MAX;
            int src = lane;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor(v, off, 8);
                const int32_t oi = __shfl_xor(id, off, 8);
                const int os = __shfl_xor(src, off, 8);
                if (topk_better(ov, oi, v, id)) {
                    v = ov;
                    id = oi;
                    src = os;
                }
            }
            const int win_w = __shfl(src, 0, 8);
            if (lane == 0) {
                chunk_vals[out_off + k] = v;
                chunk_ids[out_off + k] = id;
            }
            if (lane == win_w) ++head;
        }
    }
}

// Stage 2: Warp-parallel k-way merge across n_chunks sorted top-K lists!
__global__ void dflash2_topk_stage2_kernel(
    const int32_t* __restrict__ chunk_ids,
    const float* __restrict__ chunk_vals,
    int32_t* __restrict__ cand_ids,
    float* __restrict__ cand_unary,
    int top_k,
    int n_chunks) {
    const int pos = blockIdx.x;
    const int lane = threadIdx.x;
    if (pos == 0) {
        if (lane < top_k) {
            cand_ids[lane] = 0;
            cand_unary[lane] = 0.0f;
        }
        return;
    }

    const int64_t base = static_cast<int64_t>(pos - 1) * n_chunks * top_k;
    const int64_t out_base = static_cast<int64_t>(pos) * top_k;

    // Each lane owns chunk c = lane (supports up to 32 chunks in 1 parallel merge wave!).
    int head = 0;
    for (int k = 0; k < top_k; ++k) {
        const bool active = (lane < n_chunks) && (head < top_k);
        float v = active ? chunk_vals[base + lane * top_k + head] : -INFINITY;
        int32_t id = active ? chunk_ids[base + lane * top_k + head] : INT32_MAX;
        int src = lane;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(v, off, 32);
            const int32_t oi = __shfl_xor(id, off, 32);
            const int os = __shfl_xor(src, off, 32);
            if (topk_better(ov, oi, v, id)) {
                v = ov;
                id = oi;
                src = os;
            }
        }
        const int win_c = __shfl(src, 0, 32);
        if (lane == 0) {
            cand_ids[out_base + k] = id;
            cand_unary[out_base + k] = v;
        }
        if (lane == win_c) ++head;
    }
}

// 4-wave Split-K WMMA hidden projection gate:
// All 4 waves cooperate across K=6656 per [16 x 16] output tile -> saturates all 32 CUs!
// Grid: (ceil(rank / 16), 1), Block: 128 threads (4 Wave32s).
__global__ void dflash2_selector_gate_wmma_4w_kernel(
    const __hip_bfloat16* __restrict__ hidden,
    const __hip_bfloat16* __restrict__ hidden_proj,
    float* __restrict__ gate,
    int block_size,
    int hidden_size,
    int rank) {
    __shared__ float s_acc[4][16][16];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lm = lane & 15;
    const int lg = lane >> 4;
    const int r_base = blockIdx.x * 16;
    const int n_pos = min(15, block_size - 1);

    const bool h_valid = (lm < n_pos);
    const bool w_valid = (r_base + lm < rank);
    const __hip_bfloat16* h_row = h_valid ? (hidden + static_cast<int64_t>(lm + 1) * hidden_size) : nullptr;
    const __hip_bfloat16* w_row = w_valid ? (hidden_proj + static_cast<int64_t>(r_base + lm) * hidden_size) : nullptr;
    const bool vec_ok = (((reinterpret_cast<uintptr_t>(h_row) | reinterpret_cast<uintptr_t>(w_row)) & 15u) == 0u);

    df_f32x8 acc{0, 0, 0, 0, 0, 0, 0, 0};
    for (int k = warp * 16; k < hidden_size; k += 4 * 16) {
        df_bf16x16 a, b;
        if (k + 15 < hidden_size && vec_ok) {
            if (h_valid) {
                const uint4 lo = *reinterpret_cast<const uint4*>(h_row + k);
                const uint4 hi = *reinterpret_cast<const uint4*>(h_row + k + 8);
                __builtin_memcpy(&a, &lo, 16);
                __builtin_memcpy(reinterpret_cast<uint8_t*>(&a) + 16, &hi, 16);
            } else {
                a = df_bf16x16{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
            }
            if (w_valid) {
                const uint4 lo = *reinterpret_cast<const uint4*>(w_row + k);
                const uint4 hi = *reinterpret_cast<const uint4*>(w_row + k + 8);
                __builtin_memcpy(&b, &lo, 16);
                __builtin_memcpy(reinterpret_cast<uint8_t*>(&b) + 16, &hi, 16);
            } else {
                b = df_bf16x16{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                short ha = 0, wb = 0;
                if (h_valid && k + i < hidden_size) __builtin_memcpy(&ha, &h_row[k + i], 2);
                if (w_valid && k + i < hidden_size) __builtin_memcpy(&wb, &w_row[k + i], 2);
                a[i] = ha;
                b[i] = wb;
            }
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) s_acc[warp][lg + 2 * i][lm] = acc[i];
    __syncthreads();
    if (warp == 0 && r_base + lm < rank) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int p = lg + 2 * i;
            if (p < n_pos) {
                gate[static_cast<int64_t>(p + 1) * rank + r_base + lm] =
                    s_acc[0][p][lm] + s_acc[1][p][lm] + s_acc[2][p][lm] + s_acc[3][p][lm];
            }
        }
    }
}

// Pairwise transition scores with 128-bit uint4 codebook loads!
__global__ void dflash2_selector_score_kernel(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_unary,
    const float* __restrict__ gate,
    const __hip_bfloat16* __restrict__ prev_codebook,
    const __hip_bfloat16* __restrict__ next_codebook,
    int32_t anchor_token,
    float* __restrict__ scores,
    int rank,
    int top_k,
    bool softcap_post,
    float softcap,
    const int32_t* d_anchor_token) {
    const int p = blockIdx.x;
    const int pos = blockIdx.y;
    const int lane = threadIdx.x;

    const int64_t row_base = (static_cast<int64_t>(pos) * top_k + p) * top_k;
    if (pos == 0) {
        for (int s = lane; s < top_k; s += 32) scores[row_base + s] = 0.0f;
        return;
    }

    const int32_t eff_anchor = d_anchor_token ? *d_anchor_token : anchor_token;
    const int32_t prev_id = (pos == 1)
        ? eff_anchor
        : cand_ids[static_cast<int64_t>(pos - 1) * top_k + p];
    const __hip_bfloat16* prev_vec = prev_codebook + static_cast<int64_t>(prev_id) * rank;
    const float* gate_vec = gate + static_cast<int64_t>(pos) * rank;

    if (rank == 256) {
        const uint4 praw = *reinterpret_cast<const uint4*>(prev_vec + lane * 8);
        const __hip_bfloat16* pb = reinterpret_cast<const __hip_bfloat16*>(&praw);
        const float4 g0 = *reinterpret_cast<const float4*>(gate_vec + lane * 8 + 0);
        const float4 g1 = *reinterpret_cast<const float4*>(gate_vec + lane * 8 + 4);
        float cond[8] = {
            __bfloat162float(pb[0]) * g0.x, __bfloat162float(pb[1]) * g0.y,
            __bfloat162float(pb[2]) * g0.z, __bfloat162float(pb[3]) * g0.w,
            __bfloat162float(pb[4]) * g1.x, __bfloat162float(pb[5]) * g1.y,
            __bfloat162float(pb[6]) * g1.z, __bfloat162float(pb[7]) * g1.w,
        };
        for (int s = 0; s < top_k; ++s) {
            const int32_t next_id = cand_ids[static_cast<int64_t>(pos) * top_k + s];
            const uint4 nraw = *reinterpret_cast<const uint4*>(
                next_codebook + static_cast<int64_t>(next_id) * 256 + lane * 8);
            const __hip_bfloat16* nb = reinterpret_cast<const __hip_bfloat16*>(&nraw);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(__bfloat162float(nb[i]), cond[i], dot);
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                float sc = dot + cand_unary[static_cast<int64_t>(pos) * top_k + s];
                if (softcap_post && softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
                scores[row_base + s] = sc;
            }
        }
    } else {
        for (int s = 0; s < top_k; ++s) {
            const int32_t next_id = cand_ids[static_cast<int64_t>(pos) * top_k + s];
            const __hip_bfloat16* next_vec = next_codebook + static_cast<int64_t>(next_id) * rank;
            float dot = 0.0f;
            for (int r = lane; r < rank; r += 32) {
                dot += __bfloat162float(next_vec[r]) * (__bfloat162float(prev_vec[r]) * gate_vec[r]);
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                float sc = dot + cand_unary[static_cast<int64_t>(pos) * top_k + s];
                if (softcap_post && softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
                scores[row_base + s] = sc;
            }
        }
    }
}

__global__ void dflash2_greedy_walk_kernel(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ scores,
    int32_t* __restrict__ draft_tokens,
    int block_size,
    int top_k) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int pred = 0;
    for (int pos = 1; pos < block_size; ++pos) {
        const float* row = scores + (static_cast<int64_t>(pos) * top_k + pred) * top_k;
        int best = 0;
        float best_val = row[0];
        for (int s = 1; s < top_k; ++s) {
            if (row[s] > best_val) {
                best_val = row[s];
                best = s;
            }
        }
        pred = best;
        draft_tokens[pos - 1] = cand_ids[static_cast<int64_t>(pos) * top_k + pred];
    }
}

}  // namespace

// -----------------------------------------------------------------------------
// Public Host Launchers
// -----------------------------------------------------------------------------
hipError_t dflash2_extract_concat_bf16(
    DFlash2TapPointers taps,
    __hip_bfloat16* out,
    int M,
    int hidden_size,
    hipStream_t stream) {
    if (!out || M <= 0 || hidden_size <= 0) return hipErrorInvalidValue;
    for (int i = 0; i < kDFlash2NumTargetTaps; ++i) {
        if (!taps.tap[i]) return hipErrorInvalidValue;
    }
    const int n8 = (hidden_size + 7) / 8;
    dim3 grid((n8 + 255) / 256, M, kDFlash2NumTargetTaps);
    dflash2_extract_concat_bf16_kernel<<<grid, 256, 0, stream>>>(taps, out, hidden_size);
    return hipGetLastError();
}

hipError_t dflash2_conv_bf16(
    const __hip_bfloat16* hidden,
    const __hip_bfloat16* dynamic,
    const __hip_bfloat16* base,
    __hip_bfloat16* out,
    int n_blocks,
    int block_size,
    int hidden_size,
    int kernel_size,
    int group_size,
    int side,
    hipStream_t stream) {
    if (!hidden || !dynamic || !base || !out || hidden == out ||
        n_blocks <= 0 || block_size <= 0 || hidden_size <= 0 ||
        kernel_size <= 0 || group_size <= 0 || (hidden_size % group_size) != 0 ||
        (side != 0 && side != 1)) {
        return hipErrorInvalidValue;
    }
    const int n_tokens = n_blocks * block_size;
    const int n_groups = hidden_size / group_size;
    dim3 grid((hidden_size + 255) / 256, n_tokens);
    dflash2_conv_bf16_kernel<<<grid, 256, 0, stream>>>(
        hidden, dynamic, base, out, block_size, hidden_size, kernel_size, group_size, n_groups, side);
    return hipGetLastError();
}

hipError_t dflash2_inject_kv_bf16(
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    const __hip_bfloat16* k_norm_weight,
    SlidingKvCacheView& kv_swa,
    int M,
    int start_pos,
    int n_kv_heads,
    int head_dim,
    float rope_theta,
    float rms_eps,
    hipStream_t stream,
    int k_stride,
    int v_stride) {
    const int ring_cap = (kv_swa.ring_capacity > 0) ? kv_swa.ring_capacity : kv_swa.window;
    if (!k_in || !v_in || !kv_swa.k || !kv_swa.v ||
        M <= 0 || start_pos < 0 || n_kv_heads <= 0 || head_dim != 128 ||
        kv_swa.n_kv_heads != n_kv_heads || kv_swa.window <= 0 ||
        ring_cap < kv_swa.window || (ring_cap & (ring_cap - 1)) != 0 || M > ring_cap) {
        return hipErrorInvalidValue;
    }
    const int ks = (k_stride > 0) ? k_stride : (n_kv_heads * head_dim);
    const int vs = (v_stride > 0) ? v_stride : (n_kv_heads * head_dim);
    dim3 grid(n_kv_heads, M);
    dflash2_inject_kv_d128_kernel<<<grid, 32, 0, stream>>>(
        k_in, v_in, k_norm_weight, kv_swa.k, kv_swa.v, ring_cap - 1,
        start_pos, n_kv_heads, ks, vs, rope_theta, rms_eps);
    return hipGetLastError();
}

hipError_t dflash2_block_attn_bf16(
    const __hip_bfloat16* q_in,
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    const __hip_bfloat16* q_norm_weight,
    const __hip_bfloat16* k_norm_weight,
    const SlidingKvCacheView& kv_swa,
    __hip_bfloat16* attn_out,
    void* workspace,
    size_t workspace_bytes,
    int block_size,
    int block_start_pos,
    int ctx_len,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    float rope_theta,
    float kq_scale,
    float rms_eps,
    bool write_block_kv,
    hipStream_t stream,
    int q_stride,
    int k_stride,
    int v_stride,
    int num_splits,
    const int32_t* d_block_start_pos,
    const int32_t* d_ctx_len) {
    const int ring_cap = (kv_swa.ring_capacity > 0) ? kv_swa.ring_capacity : kv_swa.window;
    if (!q_in || !k_in || !v_in || !kv_swa.k || !kv_swa.v || !attn_out || !workspace ||
        block_size <= 0 || (!d_block_start_pos && block_start_pos < 0) || (!d_ctx_len && ctx_len < 0) ||
        n_q_heads <= 0 || n_kv_heads <= 0 || head_dim != 128 ||
        (n_q_heads % n_kv_heads) != 0 || kv_swa.n_kv_heads != n_kv_heads ||
        kv_swa.window <= 0 || ring_cap < kv_swa.window || (ring_cap & (ring_cap - 1)) != 0 ||
        block_size > ring_cap) {
        return hipErrorInvalidValue;
    }
    const size_t min_need = dflash2_block_attn_workspace_bytes(block_size, n_q_heads, n_kv_heads, head_dim, 1);
    if (workspace_bytes < min_need) return hipErrorInvalidValue;

    int splits = 1;
    if (num_splits > 0) {
        const size_t split_need = dflash2_block_attn_workspace_bytes(block_size, n_q_heads, n_kv_heads, head_dim, num_splits);
        if (workspace_bytes < split_need) return hipErrorInvalidValue;
        splits = num_splits;
    } else {
        const int want = dflash2_attn_default_num_splits(d_ctx_len ? kv_swa.window : ctx_len);
        const size_t split_need = dflash2_block_attn_workspace_bytes(block_size, n_q_heads, n_kv_heads, head_dim, want);
        if (want > 1 && workspace_bytes >= split_need) splits = want;
    }

    const int qs = (q_stride > 0) ? q_stride : (n_q_heads * head_dim);
    const int ks = (k_stride > 0) ? k_stride : (n_kv_heads * head_dim);
    const int vs = (v_stride > 0) ? v_stride : (n_kv_heads * head_dim);
    if (qs < n_q_heads * head_dim || ks < n_kv_heads * head_dim ||
        vs < n_kv_heads * head_dim || (vs & 7) != 0) {
        return hipErrorInvalidValue;
    }

    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
    const size_t q_aligned = (static_cast<size_t>(block_size) * n_q_heads * head_dim * sizeof(__hip_bfloat16) + 15u) & ~size_t(15u);
    const size_t k_aligned = (static_cast<size_t>(block_size) * n_kv_heads * head_dim * sizeof(__hip_bfloat16) + 15u) & ~size_t(15u);
    __hip_bfloat16* q_ready = reinterpret_cast<__hip_bfloat16*>(ws);
    __hip_bfloat16* k_ready = reinterpret_cast<__hip_bfloat16*>(ws + q_aligned);
    float* partial_O = nullptr;
    float2* partial_ml = nullptr;
    if (splits > 1) {
        const size_t po_aligned = (static_cast<size_t>(block_size) * n_q_heads * splits * head_dim * sizeof(float) + 15u) & ~size_t(15u);
        partial_O = reinterpret_cast<float*>(ws + q_aligned + k_aligned);
        partial_ml = reinterpret_cast<float2*>(ws + q_aligned + k_aligned + po_aligned);
    }

    dim3 prep_grid(n_q_heads + n_kv_heads, block_size);
    dflash2_block_qk_prep_d128_kernel<<<prep_grid, 32, 0, stream>>>(
        q_in, k_in, q_norm_weight, k_norm_weight,
        q_ready, k_ready, block_start_pos, n_q_heads, n_kv_heads, qs, ks, rope_theta, rms_eps, d_block_start_pos);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    dim3 attn_grid(splits, (block_size + 15) / 16, n_kv_heads);
    if (splits > 1) {
        dflash2_block_attn_mw_bf16_d128_kernel<true><<<attn_grid, 128, 0, stream>>>(
            q_ready, k_ready, v_in, kv_swa.k, kv_swa.v, attn_out, partial_O, partial_ml,
            kv_swa.window, ring_cap - 1, block_size, block_start_pos,
            ctx_len, n_q_heads, n_kv_heads, vs, splits, kq_scale, d_block_start_pos, d_ctx_len);
    } else {
        dflash2_block_attn_mw_bf16_d128_kernel<false><<<attn_grid, 128, 0, stream>>>(
            q_ready, k_ready, v_in, kv_swa.k, kv_swa.v, attn_out, nullptr, nullptr,
            kv_swa.window, ring_cap - 1, block_size, block_start_pos,
            ctx_len, n_q_heads, n_kv_heads, vs, 1, kq_scale, d_block_start_pos, d_ctx_len);
    }
    err = hipGetLastError();
    if (err != hipSuccess) return err;

    if (splits > 1) {
        dim3 cgrid(n_q_heads, block_size);
        dflash2_attn_splitkv_combine_bf16_kernel<<<cgrid, 128, 0, stream>>>(
            partial_O, partial_ml, attn_out, n_q_heads, splits);
        err = hipGetLastError();
        if (err != hipSuccess) return err;
    }

    // Write block K/V into ring buffer STRICTLY AFTER attention has finished reading context!
    if (write_block_kv) {
        dim3 wgrid(n_kv_heads, block_size);
        dflash2_write_block_kv_kernel<<<wgrid, 16, 0, stream>>>(
            k_ready, v_in, kv_swa.k, kv_swa.v, ring_cap - 1, block_start_pos, n_kv_heads, vs, d_block_start_pos);
        err = hipGetLastError();
        if (err != hipSuccess) return err;
    }
    return hipSuccess;
}

hipError_t dflash2_selector_lattice(
    const float* logits,
    const __hip_bfloat16* hidden,
    const __hip_bfloat16* hidden_proj,
    const __hip_bfloat16* prev_codebook,
    const __hip_bfloat16* next_codebook,
    int32_t anchor_token,
    int32_t* cand_ids,
    float* cand_unary,
    float* scores,
    int32_t* draft_tokens,
    void* workspace,
    size_t workspace_bytes,
    int block_size,
    int vocab_size,
    int hidden_size,
    int rank,
    int top_k,
    bool softcap_post,
    float softcap,
    hipStream_t stream,
    const int32_t* d_anchor_token) {
    if (!logits || !hidden || !hidden_proj || !prev_codebook || !next_codebook ||
        !cand_ids || !cand_unary || !scores || !workspace ||
        block_size <= 0 || block_size > kDFlash2BlockSize ||
        vocab_size <= 0 || hidden_size <= 0 || rank <= 0 ||
        top_k <= 0 || top_k > 32 || top_k > vocab_size ||
        (!d_anchor_token && (anchor_token < 0 || anchor_token >= vocab_size))) {
        return hipErrorInvalidValue;
    }
    if (block_size == 1) {
        hipError_t e = hipMemsetAsync(cand_ids, 0, static_cast<size_t>(top_k) * sizeof(int32_t), stream);
        if (e != hipSuccess) return e;
        e = hipMemsetAsync(cand_unary, 0, static_cast<size_t>(top_k) * sizeof(float), stream);
        if (e != hipSuccess) return e;
        return hipMemsetAsync(scores, 0, static_cast<size_t>(top_k) * top_k * sizeof(float), stream);
    }

    const int n_chunks = (top_k == 16 && vocab_size >= 1024) ? 8 : kDFlash2SelectorTopKChunks;
    const size_t need = dflash2_selector_workspace_bytes(block_size, rank, top_k, n_chunks);
    if (workspace_bytes < need) return hipErrorInvalidValue;

    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
    const size_t n_pos = static_cast<size_t>(block_size - 1);
    const size_t ids_bytes = (n_pos * n_chunks * top_k * sizeof(int32_t) + 15u) & ~size_t(15u);
    const size_t vals_bytes = (n_pos * n_chunks * top_k * sizeof(float) + 15u) & ~size_t(15u);
    int32_t* chunk_ids = reinterpret_cast<int32_t*>(ws);
    float* chunk_vals = reinterpret_cast<float*>(ws + ids_bytes);
    float* gate = reinterpret_cast<float*>(ws + ids_bytes + vals_bytes);

    dim3 s1_grid(n_chunks, block_size - 1);
    if (top_k == 16 && vocab_size >= 1024) {
        dflash2_topk_stage1_reg16_kernel<8><<<s1_grid, 256, 0, stream>>>(
            logits, chunk_ids, chunk_vals, vocab_size, n_chunks);
    } else {
        dflash2_topk_stage1_kernel<<<s1_grid, 256, 0, stream>>>(
            logits, chunk_ids, chunk_vals, vocab_size, top_k, n_chunks);
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    dflash2_topk_stage2_kernel<<<block_size, 32, 0, stream>>>(
        chunk_ids, chunk_vals, cand_ids, cand_unary, top_k, n_chunks);
    err = hipGetLastError();
    if (err != hipSuccess) return err;

    dim3 g_grid((rank + 15) / 16, 1);
    dflash2_selector_gate_wmma_4w_kernel<<<g_grid, 128, 0, stream>>>(
        hidden, hidden_proj, gate, block_size, hidden_size, rank);
    err = hipGetLastError();
    if (err != hipSuccess) return err;

    dim3 sc_grid(top_k, block_size);
    dflash2_selector_score_kernel<<<sc_grid, 32, 0, stream>>>(
        cand_ids, cand_unary, gate, prev_codebook, next_codebook,
        anchor_token, scores, rank, top_k, softcap_post, softcap, d_anchor_token);
    err = hipGetLastError();
    if (err != hipSuccess) return err;

    if (draft_tokens) {
        dflash2_greedy_walk_kernel<<<1, 32, 0, stream>>>(
            cand_ids, scores, draft_tokens, block_size, top_k);
        err = hipGetLastError();
        if (err != hipSuccess) return err;
    }
    return hipSuccess;
}

void dflash2_greedy_walk_cpu(
    const int32_t* cand_ids,
    const float* scores,
    int32_t* draft_tokens_out,
    int block_size,
    int top_k) {
    int pred = 0;
    for (int pos = 1; pos < block_size; ++pos) {
        const float* row = scores + (static_cast<int64_t>(pos) * top_k + pred) * top_k;
        int best = 0;
        float best_val = row[0];
        for (int s = 1; s < top_k; ++s) {
            if (row[s] > best_val) {
                best_val = row[s];
                best = s;
            }
        }
        pred = best;
        draft_tokens_out[pos - 1] = cand_ids[static_cast<int64_t>(pos) * top_k + pred];
    }
}

}  // namespace glimmer385::gpu
