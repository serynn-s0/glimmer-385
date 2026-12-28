// Minimal AIE2P peak INT8->INT32 4x(8x8x8) register-resident microbenchmark kernel.
// Keeps 4 accumulator tiles (dm0..dm3) strictly in registers across the entire repeat_k loop
// with zero stack spills and zero C load/store inside the loop to isolate true silicon peak.

#define NOCPP
#include <aie_api/aie.hpp>
#include <stdint.h>

#ifndef TILE_M
#define TILE_M 64
#endif
#ifndef TILE_K
#define TILE_K 64
#endif
#ifndef TILE_N
#define TILE_N 64
#endif
#ifndef REPEAT_K
#define REPEAT_K 1024
#endif

extern "C" {

void matmul_i8_i32_stationary(const int8 *__restrict pA,
                              const int8 *__restrict pB,
                              int32 *__restrict pC) {
  using MMUL = aie::mmul<8, 8, 8, int8, int8, accauto>;
  constexpr unsigned rowA = TILE_M / 8;
  constexpr unsigned colA = TILE_K / 8;
  constexpr unsigned colB = TILE_N / 8;

  for (unsigned z = 0; z < rowA; z += 2) {
    const int8 *__restrict pAz = pA + (z * colA) * MMUL::size_A;
    int32 *__restrict pC1 = pC + (z * colB) * MMUL::size_C;
    int32 *__restrict pC2 = pC + ((z + 1) * colB) * MMUL::size_C;

    for (unsigned j = 0; j < colB; j += 2) {
      MMUL C00, C01, C10, C11;
      C00 = MMUL(aie::zeros<int32, MMUL::size_C>());
      C01 = MMUL(aie::zeros<int32, MMUL::size_C>());
      C10 = MMUL(aie::zeros<int32, MMUL::size_C>());
      C11 = MMUL(aie::zeros<int32, MMUL::size_C>());

      // Prevent LLVM/Peano from folding identical repeat iterations into a multiply/shift
      // by hiding the trip count behind a single volatile read OUTSIDE the loop
      // (Peano's GlobalISel rejects inline asm; zero loads inside the hot loop).
      volatile unsigned v_reps = REPEAT_K;
      const unsigned reps = v_reps;
      #pragma clang loop unroll(disable)
      for (unsigned rep = 0; rep < reps; ++rep) {
        const int8 *__restrict pA1 = pAz;
        const int8 *__restrict pA2 = pAz + colA * MMUL::size_A;
        const int8 *__restrict pB1 = pB + j * MMUL::size_B;
        const int8 *__restrict pB2 = pB1 + MMUL::size_B;

        for (unsigned k = 0; k < colA; ++k)
          chess_prepare_for_pipelining chess_loop_range(4, ) {
          auto A0 = aie::load_v<MMUL::size_A>(pA1); pA1 += MMUL::size_A;
          auto A1 = aie::load_v<MMUL::size_A>(pA2); pA2 += MMUL::size_A;
          auto B0 = aie::load_v<MMUL::size_B>(pB1); pB1 += MMUL::size_B * colB;
          auto B1 = aie::load_v<MMUL::size_B>(pB2); pB2 += MMUL::size_B * colB;
          C00.mac(A0, B0);
          C01.mac(A0, B1);
          C10.mac(A1, B0);
          C11.mac(A1, B1);
        }
      }

      aie::store_v(pC1, C00.template to_vector<int32>());
      pC1 += MMUL::size_C;
      aie::store_v(pC1, C01.template to_vector<int32>());
      pC1 += MMUL::size_C;
      aie::store_v(pC2, C10.template to_vector<int32>());
      pC2 += MMUL::size_C;
      aie::store_v(pC2, C11.template to_vector<int32>());
      pC2 += MMUL::size_C;
    }
  }
}

} // extern "C"
