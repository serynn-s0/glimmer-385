#include "glimmer385/npu_hsa.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using glimmer385::npu::ArgPair;
using glimmer385::npu::NpuBuffer;
using glimmer385::npu::NpuHsaContext;
using glimmer385::npu::NpuKernel;

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_us(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

struct LatencyStats {
    double min_us = 0.0;
    double median_us = 0.0;
    double p95_us = 0.0;
    double mean_us = 0.0;
};

LatencyStats summarize(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    const std::size_t n = samples.size();
    LatencyStats st{};
    if (n == 0) {
        return st;
    }
    st.min_us = samples.front();
    st.median_us = (n % 2 == 1) ? samples[n / 2] : 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
    st.p95_us = samples[std::min<std::size_t>(n - 1, static_cast<std::size_t>(0.95 * n))];
    st.mean_us = std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(n);
    return st;
}

bool file_exists(const std::string& path) {
    std::ifstream ifs(path);
    return ifs.good();
}

bool check_passthrough(NpuHsaContext& ctx, const std::string& name, const std::string& dir,
                       std::size_t nbytes, int warmup, int iters, int chain_batch = 0) {
    std::cout << "\n=== " << name << " (" << (nbytes / (1024.0 * 1024.0)) << " MiB / " << nbytes
              << " B) ===\n";

    NpuKernel kernel = ctx.load_pdi_insts(dir + "/main.pdi", dir + "/insts.bin");
    NpuBuffer in_buf = ctx.alloc_buffer(nbytes);
    NpuBuffer out_buf = ctx.alloc_buffer(nbytes);

    const std::size_t nwords = nbytes / sizeof(uint32_t);
    uint32_t* in_ptr = in_buf.as<uint32_t>();
    uint32_t* out_ptr = out_buf.as<uint32_t>();
    for (std::size_t i = 0; i < nwords; ++i) {
        in_ptr[i] = static_cast<uint32_t>(i * 2654435761u ^ 0xA5C35A3Cu);
        out_ptr[i] = 0xDEADBEEFu;
    }

    auto verify_out = [&](const char* phase) -> bool {
        std::size_t mismatches = 0;
        std::size_t first_bad = 0;
        for (std::size_t i = 0; i < nwords; ++i) {
            if (out_ptr[i] != in_ptr[i]) {
                if (mismatches == 0) {
                    first_bad = i;
                }
                ++mismatches;
            }
        }
        if (mismatches == 0) {
            std::cout << "  Correctness (" << phase << "): PASS (0 mismatches / " << nwords
                      << " uint32 words)\n";
            return true;
        }
        std::cout << "  Correctness (" << phase << "): FAIL (" << mismatches << " / " << nwords
                  << ", first idx=" << first_bad << ": got 0x" << std::hex << out_ptr[first_bad]
                  << " expected 0x" << in_ptr[first_bad] << std::dec << ")\n";
        return false;
    };

    const ArgPair args[2] = {in_buf.as_arg(), out_buf.as_arg()};
    ctx.dispatch_sync(kernel, args);
    if (!verify_out("single")) {
        return false;
    }

    for (int i = 0; i < warmup; ++i) {
        ctx.dispatch_sync(kernel, args);
    }

    std::vector<double> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        const auto t0 = Clock::now();
        ctx.dispatch_sync(kernel, args);
        const auto t1 = Clock::now();
        times.push_back(elapsed_us(t0, t1));
    }
    const LatencyStats st = summarize(times);
    const double rw_bytes = 2.0 * static_cast<double>(nbytes);
    const double gbps_med = (rw_bytes / (st.median_us * 1e-6)) / 1e9;
    const double gbps_max = (rw_bytes / (st.min_us * 1e-6)) / 1e9;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  Single dispatch (n=" << iters << "): min=" << st.min_us
              << " us, median=" << st.median_us << " us, p95=" << st.p95_us
              << " us, mean=" << st.mean_us << " us\n";
    if (nbytes >= 1024 * 1024) {
        std::cout << "  DMA R+W Bandwidth: median=" << gbps_med << " GB/s, peak=" << gbps_max
                  << " GB/s\n";
    }

    if (chain_batch > 0) {
        const int repeats = 10;
        std::vector<double> per_disp;
        per_disp.reserve(repeats);
        ctx.dispatch_repeat_sync(kernel, args, static_cast<std::size_t>(chain_batch),
                                 static_cast<uint32_t>(chain_batch));
        for (int r = 0; r < repeats; ++r) {
            const auto t0 = Clock::now();
            ctx.dispatch_repeat_sync(kernel, args, static_cast<std::size_t>(chain_batch),
                                     static_cast<uint32_t>(chain_batch));
            const auto t1 = Clock::now();
            per_disp.push_back(elapsed_us(t0, t1) / static_cast<double>(chain_batch));
        }
        // Re-poison and verify chained execution wrote exact output.
        std::fill_n(out_ptr, nwords, 0xCAFEBABEu);
        ctx.dispatch_repeat_sync(kernel, args, static_cast<std::size_t>(chain_batch),
                                 static_cast<uint32_t>(chain_batch));
        if (!verify_out("chained")) {
            return false;
        }
        const LatencyStats cst = summarize(per_disp);
        std::cout << "  Chained batch=" << chain_batch << ": min=" << cst.min_us
                  << " us/disp, median=" << cst.median_us << " us/disp, mean=" << cst.mean_us
                  << " us/disp\n";
    }

    return true;
}

int parse_json_int(const std::string& path, const std::string& key) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Failed to open meta.json: " + path);
    }
    const std::string content((std::istreambuf_iterator<char>(ifs)),
                              std::istreambuf_iterator<char>());
    const std::string needle = "\"" + key + "\"";
    auto pos = content.find(needle);
    if (pos == std::string::npos) {
        throw std::runtime_error("Key '" + key + "' not found in " + path);
    }
    pos = content.find(':', pos + needle.size());
    if (pos == std::string::npos) {
        throw std::runtime_error("Malformed JSON for key '" + key + "' in " + path);
    }
    return std::stoi(content.substr(pos + 1));
}

bool bench_gemm_i8(NpuHsaContext& ctx, const std::string& name, const std::string& dir,
                   int warmup, int iters, int chain_count) {
    const std::string meta_path = dir + "/meta.json";
    const int M = parse_json_int(meta_path, "M");
    const int K = parse_json_int(meta_path, "K");
    const int N = parse_json_int(meta_path, "N");
    const int tm = parse_json_int(meta_path, "tile_m");
    const int tk = parse_json_int(meta_path, "tile_k");
    const int tn = parse_json_int(meta_path, "tile_n");
    const int n_rows = parse_json_int(meta_path, "n_rows");
    const int n_cols = parse_json_int(meta_path, "n_cols");
    const int r_mm = parse_json_int(meta_path, "mmul_r");
    const int s_mm = parse_json_int(meta_path, "mmul_s");
    const int t_mm = parse_json_int(meta_path, "mmul_t");

    const int m_tpr = M / (n_rows * tm);
    const int n_tpc = N / (n_cols * tn);
    const int k_tiles = K / tk;
    const int c_tile = tm * tn;

    const std::size_t a_bytes = static_cast<std::size_t>(M) * K;
    const std::size_t b_bytes = static_cast<std::size_t>(K) * N;
    const std::size_t c_bytes = static_cast<std::size_t>(M) * N * sizeof(int32_t);

    std::cout << "\n=== " << name << " (M=" << M << ", K=" << K << ", N=" << N
              << ", tile=" << tm << "x" << tk << "x" << tn << ", grid=" << n_rows << "x"
              << n_cols << " [" << (n_rows * n_cols) << " cores]) ===\n";

    NpuKernel kernel = ctx.load_pdi_insts(dir + "/main.pdi", dir + "/insts.bin");
    NpuBuffer a_buf = ctx.alloc_buffer(a_bytes);
    NpuBuffer b_buf = ctx.alloc_buffer(b_bytes);
    NpuBuffer c_buf = ctx.alloc_buffer(c_bytes);

    int8_t* a_ptr = a_buf.as<int8_t>();
    int8_t* b_ptr = b_buf.as<int8_t>();
    int32_t* c_ptr = c_buf.as<int32_t>();

    // Full signed INT8 range [-127, 127]. Max |acc| for K=4096 is 66,060,288 << INT32_MAX.
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(-127, 127);

    std::vector<int8_t> A_lin(a_bytes);
    std::vector<int8_t> B_lin(b_bytes);
    for (auto& v : A_lin) {
        v = static_cast<int8_t>(dist(rng));
    }
    for (auto& v : B_lin) {
        v = static_cast<int8_t>(dist(rng));
    }

    const int tm_m = tm / r_mm;
    const int tk_s = tk / s_mm;
    const int tn_t = tn / t_mm;
    std::size_t idx = 0;
    for (int r = 0; r < n_rows; ++r) {
        for (int m_it = 0; m_it < m_tpr; ++m_it) {
            const int m_base = (r * m_tpr + m_it) * tm;
            for (int kt = 0; kt < k_tiles; ++kt) {
                const int k_base = kt * tk;
                for (int mi = 0; mi < tm_m; ++mi) {
                    for (int ki = 0; ki < tk_s; ++ki) {
                        for (int ii = 0; ii < r_mm; ++ii) {
                            for (int jj = 0; jj < s_mm; ++jj) {
                                a_ptr[idx++] =
                                    A_lin[static_cast<std::size_t>(m_base + mi * r_mm + ii) * K +
                                          (k_base + ki * s_mm + jj)];
                            }
                        }
                    }
                }
            }
        }
    }

    idx = 0;
    for (int c = 0; c < n_cols; ++c) {
        for (int n_it = 0; n_it < n_tpc; ++n_it) {
            const int n_base = (c * n_tpc + n_it) * tn;
            for (int kt = 0; kt < k_tiles; ++kt) {
                const int k_base = kt * tk;
                for (int ki = 0; ki < tk_s; ++ki) {
                    for (int ni = 0; ni < tn_t; ++ni) {
                        for (int ii = 0; ii < s_mm; ++ii) {
                            for (int jj = 0; jj < t_mm; ++jj) {
                                b_ptr[idx++] =
                                    B_lin[static_cast<std::size_t>(k_base + ki * s_mm + ii) * N +
                                          (n_base + ni * t_mm + jj)];
                            }
                        }
                    }
                }
            }
        }
    }

    const bool full_check = (static_cast<double>(M) * K * N) <= 6.0e8;
    const std::size_t c_row_elems = static_cast<std::size_t>(n_rows) * c_tile;
    const std::size_t c_col_stride = static_cast<std::size_t>(m_tpr) * n_tpc * c_row_elems;

    auto verify_c = [&](const char* phase) -> bool {
        std::size_t mismatches = 0;
        std::size_t checked = 0;
        int32_t first_got = 0, first_ref = 0;
        int bad_r = 0, bad_c = 0;

        auto check_coord = [&](int row, int col, int32_t got) {
            int64_t acc = 0;
            const int8_t* a_row = A_lin.data() + static_cast<std::size_t>(row) * K;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<int64_t>(a_row[k]) *
                       static_cast<int64_t>(B_lin[static_cast<std::size_t>(k) * N + col]);
            }
            const int32_t ref = static_cast<int32_t>(acc);
            ++checked;
            if (got != ref) {
                if (mismatches == 0) {
                    first_got = got;
                    first_ref = ref;
                    bad_r = row;
                    bad_c = col;
                }
                ++mismatches;
            }
        };

        for (int c = 0; c < n_cols; ++c) {
            for (int m_it = 0; m_it < m_tpr; ++m_it) {
                for (int n_it = 0; n_it < n_tpc; ++n_it) {
                    const int mn_idx = m_it * n_tpc + n_it;
                    for (int r = 0; r < n_rows; ++r) {
                        const std::size_t base = static_cast<std::size_t>(c) * c_col_stride +
                                                 static_cast<std::size_t>(mn_idx) * c_row_elems +
                                                 static_cast<std::size_t>(r) * c_tile;
                        const int m_base = (r * m_tpr + m_it) * tm;
                        const int n_base = (c * n_tpc + n_it) * tn;
                        for (int mi = 0; mi < tm_m; ++mi) {
                            for (int ni = 0; ni < tn_t; ++ni) {
                                if (full_check) {
                                    for (int ii = 0; ii < r_mm; ++ii) {
                                        for (int jj = 0; jj < t_mm; ++jj) {
                                            const std::size_t off =
                                                base +
                                                static_cast<std::size_t>(mi * tn_t + ni) *
                                                    (r_mm * t_mm) +
                                                static_cast<std::size_t>(ii * t_mm + jj);
                                            check_coord(m_base + mi * r_mm + ii,
                                                        n_base + ni * t_mm + jj, c_ptr[off]);
                                        }
                                    }
                                } else {
                                    // Vary intra-tile offset across micro-tiles so all 64 lanes
                                    // of the 8x8 tile are verified across the matrix.
                                    const int start_i = (mi + c) % 4;
                                    const int start_j = (ni + r) % 4;
                                    for (int ii = start_i; ii < r_mm; ii += 4) {
                                        for (int jj = start_j; jj < t_mm; jj += 4) {
                                            const std::size_t off =
                                                base +
                                                static_cast<std::size_t>(mi * tn_t + ni) *
                                                    (r_mm * t_mm) +
                                                static_cast<std::size_t>(ii * t_mm + jj);
                                            check_coord(m_base + mi * r_mm + ii,
                                                        n_base + ni * t_mm + jj, c_ptr[off]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if (mismatches == 0) {
            std::cout << "  Correctness (" << phase << "): PASS (0 mismatches / " << checked
                      << (full_check ? " ALL" : " lane-varied across all 32c")
                      << " INT32 outputs exact vs INT64 ref)\n";
            return true;
        }
        std::cout << "  Correctness (" << phase << "): FAIL (" << mismatches << " / " << checked
                  << ", first at (" << bad_r << "," << bad_c << "): got " << first_got
                  << " expected " << first_ref << ")\n";
        return false;
    };

    const ArgPair args[3] = {a_buf.as_arg(), b_buf.as_arg(), c_buf.as_arg()};
    std::memset(c_ptr, 0xCC, c_bytes);
    ctx.dispatch_sync(kernel, args);
    if (!verify_c("single")) {
        return false;
    }

    const double total_ops = 2.0 * static_cast<double>(M) * static_cast<double>(K) *
                             static_cast<double>(N);
    constexpr double kTheoreticalTops = 50.0;

    for (int i = 0; i < warmup; ++i) {
        ctx.dispatch_sync(kernel, args);
    }

    std::vector<double> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        const auto t0 = Clock::now();
        ctx.dispatch_sync(kernel, args);
        const auto t1 = Clock::now();
        times.push_back(elapsed_us(t0, t1));
    }
    const LatencyStats st = summarize(times);
    const double tops_med = (total_ops / (st.median_us * 1e-6)) / 1e12;
    const double tops_max = (total_ops / (st.min_us * 1e-6)) / 1e12;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  Single dispatch (n=" << iters << "): min=" << st.min_us
              << " us, median=" << st.median_us << " us, p95=" << st.p95_us
              << " us, mean=" << st.mean_us << " us\n";
    std::cout << "  GEMM Throughput (single): median=" << tops_med << " TOPS ("
              << (100.0 * tops_med / kTheoreticalTops) << "% of 50 TOPS), peak=" << tops_max
              << " TOPS (" << (100.0 * tops_max / kTheoreticalTops) << "%)\n";

    if (chain_count > 0) {
        const uint32_t batch = static_cast<uint32_t>(std::min(chain_count, 32));
        ctx.dispatch_repeat_sync(kernel, args, static_cast<std::size_t>(chain_count), batch);
        const int repeats = 5;
        std::vector<double> chain_us;
        chain_us.reserve(repeats);
        for (int r = 0; r < repeats; ++r) {
            const auto t0 = Clock::now();
            ctx.dispatch_repeat_sync(kernel, args, static_cast<std::size_t>(chain_count), batch);
            const auto t1 = Clock::now();
            chain_us.push_back(elapsed_us(t0, t1) / static_cast<double>(chain_count));
        }
        std::memset(c_ptr, 0xCC, c_bytes);
        ctx.dispatch_repeat_sync(kernel, args, static_cast<std::size_t>(chain_count), batch);
        if (!verify_c("chained")) {
            return false;
        }
        const LatencyStats cst = summarize(chain_us);
        const double c_tops_med = (total_ops / (cst.median_us * 1e-6)) / 1e12;
        const double c_tops_max = (total_ops / (cst.min_us * 1e-6)) / 1e12;
        std::cout << "  Chained batch=" << chain_count << ": min=" << cst.min_us
                  << " us/disp, median=" << cst.median_us << " us/disp\n";
        std::cout << "  GEMM Throughput (chained): median=" << c_tops_med << " TOPS ("
                  << (100.0 * c_tops_med / kTheoreticalTops) << "% of 50 TOPS), peak=" << c_tops_max
                  << " TOPS (" << (100.0 * c_tops_max / kTheoreticalTops) << "%)\n";
    }
    return true;
}

bool bench_gemm_peak(NpuHsaContext& ctx, const std::string& name, const std::string& dir,
                     int warmup, int iters, int chain_count) {
    const std::string meta_path = dir + "/meta.json";
    const int tm = parse_json_int(meta_path, "tile_m");
    const int tk = parse_json_int(meta_path, "tile_k");
    const int tn = parse_json_int(meta_path, "tile_n");
    const int repeat_k = parse_json_int(meta_path, "repeat_k");
    const int n_rows = parse_json_int(meta_path, "n_rows");
    const int n_cols = parse_json_int(meta_path, "n_cols");
    const int r_mm = parse_json_int(meta_path, "mmul_r");
    const int s_mm = parse_json_int(meta_path, "mmul_s");
    const int t_mm = parse_json_int(meta_path, "mmul_t");

    const std::size_t a_elems = static_cast<std::size_t>(tm) * tk;
    const std::size_t b_elems = static_cast<std::size_t>(tk) * tn;
    const std::size_t c_tile = static_cast<std::size_t>(tm) * tn;
    const std::size_t c_elems = static_cast<std::size_t>(n_rows) * n_cols * c_tile;

    std::cout << "\n=== " << name << " (tile=" << tm << "x" << tk << "x" << tn
              << ", repeat_k=" << repeat_k << ", grid=" << n_rows << "x" << n_cols << " ["
              << (n_rows * n_cols) << " cores], SRAM-stationary) ===\n";

    NpuKernel kernel = ctx.load_pdi_insts(dir + "/main.pdi", dir + "/insts.bin");
    NpuBuffer a_buf = ctx.alloc_buffer(a_elems);
    NpuBuffer b_buf = ctx.alloc_buffer(b_elems);
    NpuBuffer c_buf = ctx.alloc_buffer(c_elems * sizeof(int32_t));

    // Full signed INT8 range [-127, 127]. Max |acc| = 64 * 127 * 127 * 1024 = 1.057e9 < INT32_MAX.
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> dist(-127, 127);
    std::vector<int8_t> A_lin(a_elems), B_lin(b_elems);
    for (auto& v : A_lin) v = static_cast<int8_t>(dist(rng));
    for (auto& v : B_lin) v = static_cast<int8_t>(dist(rng));

    int8_t* a_ptr = a_buf.as<int8_t>();
    int8_t* b_ptr = b_buf.as<int8_t>();
    int32_t* c_ptr = c_buf.as<int32_t>();

    const int tm_m = tm / r_mm, tk_s = tk / s_mm, tn_t = tn / t_mm;
    std::size_t idx = 0;
    for (int mi = 0; mi < tm_m; ++mi)
        for (int ki = 0; ki < tk_s; ++ki)
            for (int ii = 0; ii < r_mm; ++ii)
                for (int jj = 0; jj < s_mm; ++jj)
                    a_ptr[idx++] = A_lin[(mi * r_mm + ii) * tk + (ki * s_mm + jj)];
    idx = 0;
    for (int ki = 0; ki < tk_s; ++ki)
        for (int ni = 0; ni < tn_t; ++ni)
            for (int ii = 0; ii < s_mm; ++ii)
                for (int jj = 0; jj < t_mm; ++jj)
                    b_ptr[idx++] = B_lin[(ki * s_mm + ii) * tn + (ni * t_mm + jj)];

    std::vector<int32_t> ref_tile(c_tile);
    for (int mi = 0; mi < tm_m; ++mi) {
        for (int ni = 0; ni < tn_t; ++ni) {
            for (int ii = 0; ii < r_mm; ++ii) {
                for (int jj = 0; jj < t_mm; ++jj) {
                    const int row = mi * r_mm + ii;
                    const int col = ni * t_mm + jj;
                    int64_t acc = 0;
                    for (int k = 0; k < tk; ++k) {
                        acc += static_cast<int64_t>(A_lin[row * tk + k]) *
                               static_cast<int64_t>(B_lin[k * tn + col]);
                    }
                    ref_tile[(mi * tn_t + ni) * (r_mm * t_mm) + ii * t_mm + jj] =
                        static_cast<int32_t>(acc * repeat_k);
                }
            }
        }
    }

    auto verify_all = [&](const char* phase) -> bool {
        std::size_t mismatches = 0, checked = 0;
        int bad_core = 0;
        std::size_t bad_idx = 0;
        int32_t bad_got = 0, bad_ref = 0;
        for (int core = 0; core < n_rows * n_cols; ++core) {
            for (std::size_t i = 0; i < c_tile; ++i) {
                ++checked;
                const int32_t got = c_ptr[core * c_tile + i];
                if (got != ref_tile[i]) {
                    if (mismatches == 0) {
                        bad_core = core;
                        bad_idx = i;
                        bad_got = got;
                        bad_ref = ref_tile[i];
                    }
                    ++mismatches;
                }
            }
        }
        if (mismatches == 0) {
            std::cout << "  Correctness (" << phase << "): PASS (0 mismatches / " << checked
                      << " ALL 32-core INT32 outputs exact vs INT64 ref)\n";
            return true;
        }
        std::cout << "  Correctness (" << phase << "): FAIL (" << mismatches << " / " << checked
                  << ", first core=" << bad_core << " idx=" << bad_idx << ": got " << bad_got
                  << " expected " << bad_ref << ")\n";
        return false;
    };

    const ArgPair args[3] = {a_buf.as_arg(), b_buf.as_arg(), c_buf.as_arg()};
    std::memset(c_ptr, 0xCC, c_elems * sizeof(int32_t));
    ctx.dispatch_sync(kernel, args);
    if (!verify_all("single")) {
        return false;
    }

    const double total_ops = static_cast<double>(n_rows * n_cols) * repeat_k *
                             (2.0 * static_cast<double>(tm) * tk * tn);
    constexpr double kTheoreticalTops = 50.0;

    for (int i = 0; i < warmup; ++i) ctx.dispatch_sync(kernel, args);
    std::vector<double> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        const auto t0 = Clock::now();
        ctx.dispatch_sync(kernel, args);
        const auto t1 = Clock::now();
        times.push_back(elapsed_us(t0, t1));
    }
    const LatencyStats st = summarize(times);
    const double tops_med = (total_ops / (st.median_us * 1e-6)) / 1e12;
    const double tops_max = (total_ops / (st.min_us * 1e-6)) / 1e12;
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  Single dispatch (n=" << iters << "): min=" << st.min_us
              << " us, median=" << st.median_us << " us, p95=" << st.p95_us
              << " us, mean=" << st.mean_us << " us\n";
    std::cout << "  Silicon Peak INT8 TOPS (single): median=" << tops_med << " TOPS ("
              << (100.0 * tops_med / kTheoreticalTops) << "% of 50 TOPS), peak=" << tops_max
              << " TOPS (" << (100.0 * tops_max / kTheoreticalTops) << "%)\n";

    if (chain_count > 0) {
        const uint32_t batch = static_cast<uint32_t>(std::min(chain_count, 32));
        ctx.dispatch_repeat_sync(kernel, args, static_cast<std::size_t>(chain_count), batch);
        const int repeats = 5;
        std::vector<double> chain_us;
        chain_us.reserve(repeats);
        for (int r = 0; r < repeats; ++r) {
            const auto t0 = Clock::now();
            ctx.dispatch_repeat_sync(kernel, args, static_cast<std::size_t>(chain_count), batch);
            const auto t1 = Clock::now();
            chain_us.push_back(elapsed_us(t0, t1) / static_cast<double>(chain_count));
        }
        std::memset(c_ptr, 0xCC, c_elems * sizeof(int32_t));
        ctx.dispatch_repeat_sync(kernel, args, static_cast<std::size_t>(chain_count), batch);
        if (!verify_all("chained")) {
            return false;
        }
        const LatencyStats cst = summarize(chain_us);
        const double c_tops_med = (total_ops / (cst.median_us * 1e-6)) / 1e12;
        const double c_tops_max = (total_ops / (cst.min_us * 1e-6)) / 1e12;
        std::cout << "  Chained batch=" << chain_count << ": min=" << cst.min_us
                  << " us/disp, median=" << cst.median_us << " us/disp\n";
        std::cout << "  Silicon Peak INT8 TOPS (chained): median=" << c_tops_med << " TOPS ("
                  << (100.0 * c_tops_med / kTheoreticalTops) << "% of 50 TOPS), peak=" << c_tops_max
                  << " TOPS (" << (100.0 * c_tops_max / kTheoreticalTops) << "%)\n";
    }
    return true;
}

// 10x multi-PDI switching stress test: cycles 1-col chain -> 8-col -> gemm_i8 chain ->
// regpeak chain -> 1-col, freeing & reloading kernels each iteration to stress both
// queue recreation and pdi_addr aliasing protection.
bool stress_pdi_switching(NpuHsaContext& ctx, const std::string& kernel_root, int rounds) {
    std::cout << "\n=== Stress Test: " << rounds
              << "x Multi-PDI Switching (reload + chain + bit-exact verify) ===\n";
    const uint64_t start_recreates = ctx.queue_recreate_count();
    const uint64_t timeout_ns = 5ull * 1000 * 1000 * 1000; // 5 s per op

    const std::string d1 = kernel_root + "/passthrough_1col_4k";
    const std::string d8 = kernel_root + "/passthrough_8col_16m";
    const std::string dg = kernel_root + "/gemm_i8_512x1024x1024";
    const std::string dr = kernel_root + "/gemm_i8_regpeak_r1024";
    for (const auto& d : {d1, d8, dg, dr}) {
        if (!file_exists(d + "/main.pdi")) {
            std::cerr << "  FAIL: missing stress kernel artifact " << d << "/main.pdi\n";
            return false;
        }
    }

    NpuBuffer p4_in = ctx.alloc_buffer(4096);
    NpuBuffer p4_out = ctx.alloc_buffer(4096);
    NpuBuffer p16_in = ctx.alloc_buffer(16ull * 1024 * 1024);
    NpuBuffer p16_out = ctx.alloc_buffer(16ull * 1024 * 1024);
    NpuBuffer ga = ctx.alloc_buffer(512ull * 1024);
    NpuBuffer gb = ctx.alloc_buffer(1024ull * 1024);
    NpuBuffer gc = ctx.alloc_buffer(512ull * 1024 * 4);
    NpuBuffer ra = ctx.alloc_buffer(64ull * 64);
    NpuBuffer rb = ctx.alloc_buffer(64ull * 64);
    NpuBuffer rc = ctx.alloc_buffer(32ull * 64 * 64 * 4);

    for (std::size_t i = 0; i < 1024; ++i) p4_in.as<uint32_t>()[i] = static_cast<uint32_t>(i ^ 0x5A3Cu);
    for (std::size_t i = 0; i < 4ull * 1024 * 1024; ++i) {
        p16_in.as<uint32_t>()[i] = static_cast<uint32_t>(i * 17u ^ 0x12345678u);
    }
    // Use small known constants for fast exact verification in stress loop.
    std::memset(ga.data(), 1, ga.size());
    std::memset(gb.data(), 2, gb.size());
    std::memset(ra.data(), 3, ra.size());
    std::memset(rb.data(), 5, rb.size());

    const ArgPair a4[2] = {p4_in.as_arg(), p4_out.as_arg()};
    const ArgPair a16[2] = {p16_in.as_arg(), p16_out.as_arg()};
    const ArgPair ag[3] = {ga.as_arg(), gb.as_arg(), gc.as_arg()};
    const ArgPair ar[3] = {ra.as_arg(), rb.as_arg(), rc.as_arg()};

    const int32_t gemm_expected = 1024 * 1 * 2;
    const int32_t regpeak_expected = 64 * 3 * 5 * 1024;

    int passed = 0;
    for (int round = 0; round < rounds; ++round) {
        {
            NpuKernel k1 = ctx.load_pdi_insts(d1 + "/main.pdi", d1 + "/insts.bin");
            std::memset(p4_out.data(), 0xCC, p4_out.size());
            ctx.dispatch_repeat_sync(k1, a4, 8, 8, timeout_ns);
            if (std::memcmp(p4_in.data(), p4_out.data(), p4_in.size()) != 0) {
                std::cerr << "  FAIL round " << round << " (1-col chain mismatch)\n";
                return false;
            }
        }
        {
            NpuKernel k8 = ctx.load_pdi_insts(d8 + "/main.pdi", d8 + "/insts.bin");
            std::memset(p16_out.data(), 0xCC, p16_out.size());
            ctx.dispatch_sync(k8, a16, timeout_ns);
            if (std::memcmp(p16_in.data(), p16_out.data(), p16_in.size()) != 0) {
                std::cerr << "  FAIL round " << round << " (8-col 16M mismatch)\n";
                return false;
            }
        }
        {
            NpuKernel kg = ctx.load_pdi_insts(dg + "/main.pdi", dg + "/insts.bin");
            std::memset(gc.data(), 0xCC, gc.size());
            ctx.dispatch_repeat_sync(kg, ag, 4, 4, timeout_ns);
            for (std::size_t i = 0; i < 512ull * 1024; ++i) {
                if (gc.as<int32_t>()[i] != gemm_expected) {
                    std::cerr << "  FAIL round " << round << " (gemm mismatch at " << i << ")\n";
                    return false;
                }
            }
        }
        {
            NpuKernel kr = ctx.load_pdi_insts(dr + "/main.pdi", dr + "/insts.bin");
            std::memset(rc.data(), 0xCC, rc.size());
            ctx.dispatch_repeat_sync(kr, ar, 4, 4, timeout_ns);
            for (std::size_t i = 0; i < 32ull * 64 * 64; ++i) {
                if (rc.as<int32_t>()[i] != regpeak_expected) {
                    std::cerr << "  FAIL round " << round << " (regpeak mismatch at " << i << ")\n";
                    return false;
                }
            }
        }
        {
            NpuKernel k1b = ctx.load_pdi_insts(d1 + "/main.pdi", d1 + "/insts.bin");
            std::memset(p4_out.data(), 0xCC, p4_out.size());
            ctx.dispatch_sync(k1b, a4, timeout_ns);
            if (std::memcmp(p4_in.data(), p4_out.data(), p4_in.size()) != 0) {
                std::cerr << "  FAIL round " << round << " (trailing 1-col mismatch)\n";
                return false;
            }
        }
        ++passed;
    }

    const uint64_t recreates = ctx.queue_recreate_count() - start_recreates;
    std::cout << "  Stress result: PASS (" << passed << "/" << rounds
              << " rounds, 0 timeouts, 0 mismatches, queue recreations=" << recreates << ")\n";
    return true;
}

} // namespace

int main(int argc, char** argv) {
    const std::string kernel_root =
        (argc > 1) ? argv[1] : "/home/leo/projects/glimmer-385/build/npu_kernels";
    const std::string filter = (argc > 2) ? argv[2] : "all";
    auto want = [&](const char* tag) { return filter == "all" || filter == tag; };

    try {
        NpuHsaContext ctx;
        const auto& info = ctx.info();
        std::cout << "=== glimmer-385 XDNA 2 (aie2p) HSA Bring-Up & Roofline ===\n";
        std::cout << "  Agent:          " << info.name << "\n";
        std::cout << "  Queue size:     " << info.queue_size << "\n";
        std::cout << "  Data pool:      " << (info.data_pool_size / (1024.0 * 1024.0 * 1024.0))
                  << " GiB (granule=" << info.data_pool_granule << " B)\n";
        std::cout << "  Device heap:    " << (info.dev_pool_size / (1024.0 * 1024.0)) << " MiB\n";
        std::cout << "  Timestamp freq: " << info.timestamp_freq << " Hz\n";
        std::cout << "  GPU agent:      " << (ctx.gpu_agent().handle != 0 ? "found" : "none")
                  << "\n";

        bool ok = true;
        int ran = 0;

        auto require_and_run = [&](const std::string& dir, auto&& fn) {
            if (!file_exists(dir + "/main.pdi") || !file_exists(dir + "/insts.bin")) {
                std::cerr << "ERROR: missing required kernel artifact in " << dir << "\n";
                ok = false;
                return;
            }
            ++ran;
            ok &= fn(dir);
        };

        if (want("lat")) {
            require_and_run(kernel_root + "/passthrough_1col_4k", [&](const std::string& dir) {
                return check_passthrough(ctx, "Kernel 1A: Passthrough 1-col 4 KiB (Dispatch Latency)",
                                         dir, 4096, 20, 200, 32);
            });
        }

        if (want("dma")) {
            for (const auto& [kname, sz, ch] :
                 std::vector<std::tuple<const char*, std::size_t, int>>{
                     {"passthrough_8col_16m", 16ull * 1024 * 1024, 16},
                     {"passthrough_8col_64m", 64ull * 1024 * 1024, 8},
                     {"passthrough_8col_128m", 128ull * 1024 * 1024, 0},
                 }) {
                require_and_run(kernel_root + "/" + kname, [&](const std::string& dir) {
                    return check_passthrough(ctx, std::string("Kernel 1B: ") + kname + " (DMA BW)",
                                             dir, sz, 5, 25, ch);
                });
            }
        }

        if (want("dma16")) {
            require_and_run(kernel_root + "/passthrough_16ch_128m", [&](const std::string& dir) {
                return check_passthrough(ctx, "Kernel 1C: passthrough_16ch_128m (16-ch DMA BW)",
                                         dir, 128ull * 1024 * 1024, 5, 25, 8);
            });
        }

        if (want("gemm")) {
            for (const auto& [kname, w, it, ch] :
                 std::vector<std::tuple<const char*, int, int, int>>{
                     {"gemm_i8_512x1024x1024", 10, 50, 32},
                     {"gemm_i8_1024x2048x2048", 5, 25, 16},
                     {"gemm_i8_1024x4096x2048", 5, 20, 16},
                 }) {
                require_and_run(kernel_root + "/" + kname, [&](const std::string& dir) {
                    return bench_gemm_i8(ctx, std::string("Kernel 2: 32-Core ") + kname, dir, w, it,
                                         ch);
                });
            }
        }

        if (want("peak")) {
            require_and_run(kernel_root + "/gemm_i8_peak_r1024", [&](const std::string& dir) {
                return bench_gemm_peak(ctx, "Kernel 2P: 32-Core SRAM-Stationary INT8 GEMM", dir, 5,
                                       25, 16);
            });
        }

        if (want("regpeak")) {
            require_and_run(kernel_root + "/gemm_i8_regpeak_r1024", [&](const std::string& dir) {
                return bench_gemm_peak(ctx, "Kernel 2R: 32-Core Register-Resident INT8 GEMM", dir,
                                       5, 25, 16);
            });
        }

        if (want("stress")) {
            ++ran;
            ok &= stress_pdi_switching(ctx, kernel_root, 10);
        }

        if (ran == 0) {
            std::cerr << "ERROR: no tests matched filter '" << filter << "'\n";
            return 1;
        }

        std::cout << "\nOverall status: " << (ok ? "PASS" : "FAIL") << " (ran=" << ran << ")\n";
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "FATAL: " << e.what() << "\n";
        return 2;
    }
}
