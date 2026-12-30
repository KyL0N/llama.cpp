#pragma once

#include "rv64_swar.h"

#if defined(GGML_RV64_SWAR)

#define GGML_RV64_SWAR_SGEMM 1

namespace {

struct rv64_unpacked_q8_0 {
    uint64_t be[4];
    uint64_t bo[4];
    int32_t  sum_u8;
    float    d;
};

struct rv64_unpacked_q8_K {
    uint64_t be[32];
    uint64_t bo[32];
    int16_t  bsums[16];
    float    d;
};

// 4 KiB L1d-resident compile-time LUT: maps 8-bit Q5_0 qh byte -> (even, odd) 16-bit lane bit-4 masks.
// Shifts 8 scatter multiplies per block off Pipe B onto Pipe A L1d loads (+31% faster Q5_0 on dual-issue U74).
struct rv64_q5_qh_lut_t {
    uint64_t data[256][2];
    constexpr rv64_q5_qh_lut_t() : data{} {
        for (int b = 0; b < 256; ++b) {
            data[b][0] = (((uint64_t) b & 0x55ULL) * 0x0000400100040010ULL) & 0x0010001000100010ULL;
            data[b][1] = ((((uint64_t) b >> 1) & 0x55ULL) * 0x0000400100040010ULL) & 0x0010001000100010ULL;
        }
    }
};
static constexpr rv64_q5_qh_lut_t k_rv64_q5_qh_lut{};

static inline void rv64_unpack_q8_0_tile(const block_q8_0 * GGML_RESTRICT src, rv64_unpacked_q8_0 * GGML_RESTRICT dst, int64_t nb) {
    for (int64_t ib = 0; ib < nb; ++ib) {
        uint64_t y0, y1, y2, y3;
        ggml_rv64_load_u64x4(src[ib].qs, &y0, &y1, &y2, &y3);
        ggml_rv64_unpack_y8(y0, &dst[ib].be[0], &dst[ib].bo[0]);
        ggml_rv64_unpack_y8(y1, &dst[ib].be[1], &dst[ib].bo[1]);
        ggml_rv64_unpack_y8(y2, &dst[ib].be[2], &dst[ib].bo[2]);
        ggml_rv64_unpack_y8(y3, &dst[ib].be[3], &dst[ib].bo[3]);
        const uint64_t bsum = (dst[ib].be[0] + dst[ib].bo[0])
                            + (dst[ib].be[1] + dst[ib].bo[1])
                            + (dst[ib].be[2] + dst[ib].bo[2])
                            + (dst[ib].be[3] + dst[ib].bo[3]);
        dst[ib].sum_u8 = (int32_t) ggml_rv64_hsum16x4(bsum);
        dst[ib].d      = GGML_CPU_FP16_TO_FP32(src[ib].d);
    }
}

static inline void rv64_unpack_q8_K_tile(const block_q8_K * GGML_RESTRICT src, rv64_unpacked_q8_K * GGML_RESTRICT dst, int64_t nb) {
    for (int64_t ib = 0; ib < nb; ++ib) {
        const int8_t * q8 = src[ib].qs;
        for (int g = 0; g < 8; ++g) {
            uint64_t y0, y1, y2, y3;
            ggml_rv64_load_u64x4(q8 + g * 32, &y0, &y1, &y2, &y3);
            ggml_rv64_unpack_y8(y0, &dst[ib].be[g * 4 + 0], &dst[ib].bo[g * 4 + 0]);
            ggml_rv64_unpack_y8(y1, &dst[ib].be[g * 4 + 1], &dst[ib].bo[g * 4 + 1]);
            ggml_rv64_unpack_y8(y2, &dst[ib].be[g * 4 + 2], &dst[ib].bo[g * 4 + 2]);
            ggml_rv64_unpack_y8(y3, &dst[ib].be[g * 4 + 3], &dst[ib].bo[g * 4 + 3]);
        }
        memcpy(dst[ib].bsums, src[ib].bsums, sizeof(dst[ib].bsums));
        dst[ib].d = src[ib].d;
    }
}

static inline void rv64_thread_rows(int64_t m, int ith, int nth, int64_t & m_start, int64_t & m_end) {
    // Align row slices to 16 floats (64B = 1 cache line) to eliminate false sharing on C
    const int64_t step     = (m >= (int64_t) nth * 16) ? 16 : 1;
    const int64_t n_chunks = (m + step - 1) / step;
    const int64_t c0       = (n_chunks * ith) / nth;
    const int64_t c1       = (n_chunks * (ith + 1)) / nth;
    m_start = c0 * step;
    m_end   = c1 * step;
    if (m_end > m) {
        m_end = m;
    }
}

// ============================================================================
// L1d-cache-tiled SWAR GEMV/GEMM for Q4_0 x Q8_0 and Q5_0 x Q8_0
// Tile KB_Q0 = 32 blocks (1024 elems): 4 unpacked tokens = 9.0 KiB (< 32 KiB L1d)
// ============================================================================
class tinyBLAS_Q0_RV64 {
public:
    static constexpr int64_t KB = 32;

    static void gemm_q4_0(
            int64_t m, int64_t n, int64_t k,
            const block_q4_0 * GGML_RESTRICT A, int64_t lda,
            const block_q8_0 * GGML_RESTRICT B, int64_t ldb,
            float * GGML_RESTRICT C, int64_t ldc,
            int ith, int nth) {
        int64_t m0, m1;
        rv64_thread_rows(m, ith, nth, m0, m1);
        if (m0 >= m1) return;

        rv64_unpacked_q8_0 u[4][KB];
        const uint64_t m4 = 0x000F000F000F000FULL;

        int64_t j = 0;
        for (; j + 4 <= n; j += 4) {
            for (int64_t k0 = 0; k0 < k; k0 += KB) {
                const int64_t kb = (k - k0 < KB) ? (k - k0) : KB;
                for (int t = 0; t < 4; ++t) {
                    rv64_unpack_q8_0_tile(B + (j + t) * ldb + k0, u[t], kb);
                }

                for (int64_t i = m0; i < m1; ++i) {
                    const block_q4_0 * GGML_RESTRICT row = A + i * lda + k0;
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

                    for (int64_t ib = 0; ib < kb; ++ib) {
                        ggml_rv64_prefetch_r(&row[ib], 192);
                        uint64_t x0, x1;
                        ggml_rv64_load_u64x2(row[ib].qs, &x0, &x1);

                        const uint64_t a0e =  x0        & m4, a0o = (x0 >>  8) & m4;
                        const uint64_t a1e =  x1        & m4, a1o = (x1 >>  8) & m4;
                        const uint64_t a2e = (x0 >>  4) & m4, a2o = (x0 >> 12) & m4;
                        const uint64_t a3e = (x1 >>  4) & m4, a3o = (x1 >> 12) & m4;

                        const uint64_t asum = (a0e + a0o) + (a1e + a1o) + (a2e + a2o) + (a3e + a3o);
                        const int32_t  a_bias = 32768 - (int32_t) (ggml_rv64_hsum16x4(asum) << 7);
                        const float    dx = GGML_CPU_FP16_TO_FP32(row[ib].d);

                        #define RV64_Q40_ACC(U, ACC) do { \
                            const uint64_t p_lo = a0e * (U).be[0] + a0o * (U).bo[0] + a1e * (U).be[1] + a1o * (U).bo[1]; \
                            const uint64_t p_hi = a2e * (U).be[2] + a2o * (U).bo[2] + a3e * (U).be[3] + a3o * (U).bo[3]; \
                            const int32_t  sumi = (int32_t) ((p_lo >> 48) + (p_hi >> 48)) + a_bias - ((U).sum_u8 << 3); \
                            (ACC) += (float) sumi * (dx * (U).d); \
                        } while (0)

                        RV64_Q40_ACC(u[0][ib], s0);
                        RV64_Q40_ACC(u[1][ib], s1);
                        RV64_Q40_ACC(u[2][ib], s2);
                        RV64_Q40_ACC(u[3][ib], s3);
                        #undef RV64_Q40_ACC
                    }

                    if (k0 == 0) {
                        C[(j + 0) * ldc + i] = s0;
                        C[(j + 1) * ldc + i] = s1;
                        C[(j + 2) * ldc + i] = s2;
                        C[(j + 3) * ldc + i] = s3;
                    } else {
                        C[(j + 0) * ldc + i] += s0;
                        C[(j + 1) * ldc + i] += s1;
                        C[(j + 2) * ldc + i] += s2;
                        C[(j + 3) * ldc + i] += s3;
                    }
                }
            }
        }

        for (; j < n; ++j) {
            for (int64_t k0 = 0; k0 < k; k0 += KB) {
                const int64_t kb = (k - k0 < KB) ? (k - k0) : KB;
                rv64_unpack_q8_0_tile(B + j * ldb + k0, u[0], kb);

                int64_t i = m0;
                for (; i + 2 <= m1; i += 2) {
                    const block_q4_0 * GGML_RESTRICT r0 = A + (i + 0) * lda + k0;
                    const block_q4_0 * GGML_RESTRICT r1 = A + (i + 1) * lda + k0;
                    float s0 = 0.0f, s1 = 0.0f;

                    for (int64_t ib = 0; ib < kb; ++ib) {
                        ggml_rv64_prefetch_r(&r0[ib], 192);
                        ggml_rv64_prefetch_r(&r1[ib], 192);
                        const uint64_t b0e = u[0][ib].be[0], b0o = u[0][ib].bo[0];
                        const uint64_t b1e = u[0][ib].be[1], b1o = u[0][ib].bo[1];
                        const uint64_t b2e = u[0][ib].be[2], b2o = u[0][ib].bo[2];
                        const uint64_t b3e = u[0][ib].be[3], b3o = u[0][ib].bo[3];
                        const int32_t  bu  = 32768 - (u[0][ib].sum_u8 << 3);
                        const float    dy  = u[0][ib].d;

                        #define RV64_Q40_DEC_ROW(ROW, ACC) do { \
                            uint64_t x0, x1; \
                            ggml_rv64_load_u64x2((ROW)[ib].qs, &x0, &x1); \
                            const uint64_t a0e =  x0        & m4, a0o = (x0 >>  8) & m4; \
                            const uint64_t a1e =  x1        & m4, a1o = (x1 >>  8) & m4; \
                            const uint64_t a2e = (x0 >>  4) & m4, a2o = (x0 >> 12) & m4; \
                            const uint64_t a3e = (x1 >>  4) & m4, a3o = (x1 >> 12) & m4; \
                            const uint64_t p_lo = a0e * b0e + a0o * b0o + a1e * b1e + a1o * b1o; \
                            const uint64_t p_hi = a2e * b2e + a2o * b2o + a3e * b3e + a3o * b3o; \
                            const uint64_t asum = (a0e + a0o) + (a1e + a1o) + (a2e + a2o) + (a3e + a3o); \
                            const int32_t  sumi = (int32_t) ((p_lo >> 48) + (p_hi >> 48)) \
                                                - (int32_t) (ggml_rv64_hsum16x4(asum) << 7) + bu; \
                            (ACC) += (float) sumi * (GGML_CPU_FP16_TO_FP32((ROW)[ib].d) * dy); \
                        } while (0)

                        RV64_Q40_DEC_ROW(r0, s0);
                        RV64_Q40_DEC_ROW(r1, s1);
                        #undef RV64_Q40_DEC_ROW
                    }

                    if (k0 == 0) {
                        C[j * ldc + i + 0] = s0;
                        C[j * ldc + i + 1] = s1;
                    } else {
                        C[j * ldc + i + 0] += s0;
                        C[j * ldc + i + 1] += s1;
                    }
                }
                for (; i < m1; ++i) {
                    const block_q4_0 * GGML_RESTRICT row = A + i * lda + k0;
                    float s0 = 0.0f;

                    for (int64_t ib = 0; ib < kb; ++ib) {
                        ggml_rv64_prefetch_r(&row[ib], 192);
                        uint64_t x0, x1;
                        ggml_rv64_load_u64x2(row[ib].qs, &x0, &x1);

                        const uint64_t a0e =  x0        & m4, a0o = (x0 >>  8) & m4;
                        const uint64_t a1e =  x1        & m4, a1o = (x1 >>  8) & m4;
                        const uint64_t a2e = (x0 >>  4) & m4, a2o = (x0 >> 12) & m4;
                        const uint64_t a3e = (x1 >>  4) & m4, a3o = (x1 >> 12) & m4;

                        const uint64_t p_lo = a0e * u[0][ib].be[0] + a0o * u[0][ib].bo[0]
                                            + a1e * u[0][ib].be[1] + a1o * u[0][ib].bo[1];
                        const uint64_t p_hi = a2e * u[0][ib].be[2] + a2o * u[0][ib].bo[2]
                                            + a3e * u[0][ib].be[3] + a3o * u[0][ib].bo[3];
                        const uint64_t asum = (a0e + a0o) + (a1e + a1o) + (a2e + a2o) + (a3e + a3o);
                        const int32_t  sumi = (int32_t) ((p_lo >> 48) + (p_hi >> 48))
                                            - (int32_t) (ggml_rv64_hsum16x4(asum) << 7)
                                            - (u[0][ib].sum_u8 << 3) + 32768;
                        s0 += (float) sumi * (GGML_CPU_FP16_TO_FP32(row[ib].d) * u[0][ib].d);
                    }

                    if (k0 == 0) {
                        C[j * ldc + i] = s0;
                    } else {
                        C[j * ldc + i] += s0;
                    }
                }
            }
        }
    }

    static void gemm_q5_0(
            int64_t m, int64_t n, int64_t k,
            const block_q5_0 * GGML_RESTRICT A, int64_t lda,
            const block_q8_0 * GGML_RESTRICT B, int64_t ldb,
            float * GGML_RESTRICT C, int64_t ldc,
            int ith, int nth) {
        int64_t m0, m1;
        rv64_thread_rows(m, ith, nth, m0, m1);
        if (m0 >= m1) return;

        rv64_unpacked_q8_0 u[4][KB];
        const uint64_t m4 = 0x000F000F000F000FULL;

        int64_t j = 0;
        for (; j + 4 <= n; j += 4) {
            for (int64_t k0 = 0; k0 < k; k0 += KB) {
                const int64_t kb = (k - k0 < KB) ? (k - k0) : KB;
                for (int t = 0; t < 4; ++t) {
                    rv64_unpack_q8_0_tile(B + (j + t) * ldb + k0, u[t], kb);
                }

                for (int64_t i = m0; i < m1; ++i) {
                    const block_q5_0 * GGML_RESTRICT row = A + i * lda + k0;
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

                    for (int64_t ib = 0; ib < kb; ++ib) {
                        ggml_rv64_prefetch_r(&row[ib], 192);
                        uint32_t qh;
                        memcpy(&qh, row[ib].qh, sizeof(qh));
                        uint64_t x0, x1;
                        ggml_rv64_load_u64x2(row[ib].qs, &x0, &x1);

                        const uint64_t * h0 = k_rv64_q5_qh_lut.data[qh & 0xFFu];
                        const uint64_t * h1 = k_rv64_q5_qh_lut.data[(qh >> 8) & 0xFFu];
                        const uint64_t * h2 = k_rv64_q5_qh_lut.data[(qh >> 16) & 0xFFu];
                        const uint64_t * h3 = k_rv64_q5_qh_lut.data[(qh >> 24) & 0xFFu];
                        const uint64_t a0e = ( x0        & m4) | h0[0];
                        const uint64_t a0o = ((x0 >>  8) & m4) | h0[1];
                        const uint64_t a1e = ( x1        & m4) | h1[0];
                        const uint64_t a1o = ((x1 >>  8) & m4) | h1[1];
                        const uint64_t a2e = ((x0 >>  4) & m4) | h2[0];
                        const uint64_t a2o = ((x0 >> 12) & m4) | h2[1];
                        const uint64_t a3e = ((x1 >>  4) & m4) | h3[0];
                        const uint64_t a3o = ((x1 >> 12) & m4) | h3[1];

                        const uint64_t asum = (a0e + a0o) + (a1e + a1o) + (a2e + a2o) + (a3e + a3o);
                        const int32_t  a_bias = 65536 - (int32_t) (ggml_rv64_hsum16x4(asum) << 7);
                        const float    dx = GGML_CPU_FP16_TO_FP32(row[ib].d);

                        #define RV64_Q50_ACC(U, ACC) do { \
                            const uint64_t dot_u = ((a0e * (U).be[0] + a0o * (U).bo[0]) >> 48) \
                                                 + ((a1e * (U).be[1] + a1o * (U).bo[1]) >> 48) \
                                                 + ((a2e * (U).be[2] + a2o * (U).bo[2]) >> 48) \
                                                 + ((a3e * (U).be[3] + a3o * (U).bo[3]) >> 48); \
                            const int32_t  sumi  = (int32_t) dot_u + a_bias - ((U).sum_u8 << 4); \
                            (ACC) += (float) sumi * (dx * (U).d); \
                        } while (0)

                        RV64_Q50_ACC(u[0][ib], s0);
                        RV64_Q50_ACC(u[1][ib], s1);
                        RV64_Q50_ACC(u[2][ib], s2);
                        RV64_Q50_ACC(u[3][ib], s3);
                        #undef RV64_Q50_ACC
                    }

                    if (k0 == 0) {
                        C[(j + 0) * ldc + i] = s0;
                        C[(j + 1) * ldc + i] = s1;
                        C[(j + 2) * ldc + i] = s2;
                        C[(j + 3) * ldc + i] = s3;
                    } else {
                        C[(j + 0) * ldc + i] += s0;
                        C[(j + 1) * ldc + i] += s1;
                        C[(j + 2) * ldc + i] += s2;
                        C[(j + 3) * ldc + i] += s3;
                    }
                }
            }
        }

        for (; j < n; ++j) {
            for (int64_t k0 = 0; k0 < k; k0 += KB) {
                const int64_t kb = (k - k0 < KB) ? (k - k0) : KB;
                rv64_unpack_q8_0_tile(B + j * ldb + k0, u[0], kb);

                for (int64_t i = m0; i < m1; ++i) {
                    const block_q5_0 * GGML_RESTRICT row = A + i * lda + k0;
                    float s0 = 0.0f;

                    for (int64_t ib = 0; ib < kb; ++ib) {
                        ggml_rv64_prefetch_r(&row[ib], 192);
                        uint32_t qh;
                        memcpy(&qh, row[ib].qh, sizeof(qh));
                        uint64_t x0, x1;
                        ggml_rv64_load_u64x2(row[ib].qs, &x0, &x1);

                        const uint64_t * h0 = k_rv64_q5_qh_lut.data[qh & 0xFFu];
                        const uint64_t * h1 = k_rv64_q5_qh_lut.data[(qh >> 8) & 0xFFu];
                        const uint64_t * h2 = k_rv64_q5_qh_lut.data[(qh >> 16) & 0xFFu];
                        const uint64_t * h3 = k_rv64_q5_qh_lut.data[(qh >> 24) & 0xFFu];
                        const uint64_t a0e = ( x0        & m4) | h0[0];
                        const uint64_t a0o = ((x0 >>  8) & m4) | h0[1];
                        const uint64_t a1e = ( x1        & m4) | h1[0];
                        const uint64_t a1o = ((x1 >>  8) & m4) | h1[1];
                        const uint64_t a2e = ((x0 >>  4) & m4) | h2[0];
                        const uint64_t a2o = ((x0 >> 12) & m4) | h2[1];
                        const uint64_t a3e = ((x1 >>  4) & m4) | h3[0];
                        const uint64_t a3o = ((x1 >> 12) & m4) | h3[1];

                        const uint64_t dot_u = ((a0e * u[0][ib].be[0] + a0o * u[0][ib].bo[0]) >> 48)
                                             + ((a1e * u[0][ib].be[1] + a1o * u[0][ib].bo[1]) >> 48)
                                             + ((a2e * u[0][ib].be[2] + a2o * u[0][ib].bo[2]) >> 48)
                                             + ((a3e * u[0][ib].be[3] + a3o * u[0][ib].bo[3]) >> 48);
                        const uint64_t asum = (a0e + a0o) + (a1e + a1o) + (a2e + a2o) + (a3e + a3o);
                        const int32_t  sumi = (int32_t) dot_u
                                            - (int32_t) (ggml_rv64_hsum16x4(asum) << 7)
                                            - (u[0][ib].sum_u8 << 4) + 65536;
                        s0 += (float) sumi * (GGML_CPU_FP16_TO_FP32(row[ib].d) * u[0][ib].d);
                    }

                    if (k0 == 0) {
                        C[j * ldc + i] = s0;
                    } else {
                        C[j * ldc + i] += s0;
                    }
                }
            }
        }
    }

    // Q8_0 x Q8_0 prefill GEMM (n >= 4): shares x[ib].qs loads across 4 tokens + zicbop prefetch
    static void gemm_q8_0_prefill(
            int64_t m, int64_t n, int64_t k,
            const block_q8_0 * GGML_RESTRICT A, int64_t lda,
            const block_q8_0 * GGML_RESTRICT B, int64_t ldb,
            float * GGML_RESTRICT C, int64_t ldc,
            int ith, int nth) {
        int64_t m0, m1;
        rv64_thread_rows(m, ith, nth, m0, m1);
        if (m0 >= m1) return;

        int64_t j = 0;
        for (; j + 4 <= n; j += 4) {
            const block_q8_0 * b0 = B + (j + 0) * ldb;
            const block_q8_0 * b1 = B + (j + 1) * ldb;
            const block_q8_0 * b2 = B + (j + 2) * ldb;
            const block_q8_0 * b3 = B + (j + 3) * ldb;

            for (int64_t i = m0; i < m1; ++i) {
                const block_q8_0 * GGML_RESTRICT row = A + i * lda;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

                for (int64_t ib = 0; ib < k; ++ib) {
                    ggml_rv64_prefetch_r(&row[ib], 256);
                    const int8_t * px = row[ib].qs;
                    const int8_t * p0 = b0[ib].qs;
                    const int8_t * p1 = b1[ib].qs;
                    const int8_t * p2 = b2[ib].qs;
                    const int8_t * p3 = b3[ib].qs;

                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    for (int l = 0; l < QK8_0; ++l) {
                        const int32_t xv = px[l];
                        d0 += xv * p0[l];
                        d1 += xv * p1[l];
                        d2 += xv * p2[l];
                        d3 += xv * p3[l];
                    }

                    const float dx = GGML_CPU_FP16_TO_FP32(row[ib].d);
                    s0 += (float) d0 * (dx * GGML_CPU_FP16_TO_FP32(b0[ib].d));
                    s1 += (float) d1 * (dx * GGML_CPU_FP16_TO_FP32(b1[ib].d));
                    s2 += (float) d2 * (dx * GGML_CPU_FP16_TO_FP32(b2[ib].d));
                    s3 += (float) d3 * (dx * GGML_CPU_FP16_TO_FP32(b3[ib].d));
                }

                C[(j + 0) * ldc + i] = s0;
                C[(j + 1) * ldc + i] = s1;
                C[(j + 2) * ldc + i] = s2;
                C[(j + 3) * ldc + i] = s3;
            }
        }

        for (; j < n; ++j) {
            const block_q8_0 * b0 = B + j * ldb;
            for (int64_t i = m0; i < m1; ++i) {
                const block_q8_0 * GGML_RESTRICT row = A + i * lda;
                float s0 = 0.0f;
                for (int64_t ib = 0; ib < k; ++ib) {
                    ggml_rv64_prefetch_r(&row[ib], 256);
                    int32_t sumi = 0;
                    for (int l = 0; l < QK8_0; ++l) {
                        sumi += row[ib].qs[l] * b0[ib].qs[l];
                    }
                    s0 += (float) sumi * (GGML_CPU_FP16_TO_FP32(row[ib].d) * GGML_CPU_FP16_TO_FP32(b0[ib].d));
                }
                C[j * ldc + i] = s0;
            }
        }
    }
};

// ============================================================================
// L1d-cache-tiled SWAR GEMV/GEMM for Q4_K / Q5_K / Q6_K x Q8_K
// Tile KB_QK = 4 blocks (1024 elems): 4 unpacked tokens = 8.8 KiB (< 32 KiB L1d)
// ============================================================================
class tinyBLAS_QK_RV64 {
public:
    static constexpr int64_t KB = 4;

    static inline void unpack_q45k_scales(const uint8_t sc[12], uint32_t utmp[4]) {
        constexpr uint32_t kmask1 = 0x3f3f3f3f;
        constexpr uint32_t kmask2 = 0x0f0f0f0f;
        constexpr uint32_t kmask3 = 0x03030303;
        memcpy(utmp, sc, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
    }

    static void gemm_q4_K(
            int64_t m, int64_t n, int64_t k,
            const block_q4_K * GGML_RESTRICT A, int64_t lda,
            const block_q8_K * GGML_RESTRICT B, int64_t ldb,
            float * GGML_RESTRICT C, int64_t ldc,
            int ith, int nth) {
        int64_t m0, m1;
        rv64_thread_rows(m, ith, nth, m0, m1);
        if (m0 >= m1) return;

        rv64_unpacked_q8_K u[4][KB];
        const uint64_t m4 = 0x000F000F000F000FULL;

        int64_t j = 0;
        for (; j + 4 <= n; j += 4) {
            for (int64_t k0 = 0; k0 < k; k0 += KB) {
                const int64_t kb = (k - k0 < KB) ? (k - k0) : KB;
                for (int t = 0; t < 4; ++t) {
                    rv64_unpack_q8_K_tile(B + (j + t) * ldb + k0, u[t], kb);
                }

                for (int64_t i = m0; i < m1; ++i) {
                    const block_q4_K * GGML_RESTRICT row = A + i * lda + k0;
                    float s[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

                    for (int64_t ib = 0; ib < kb; ++ib) {
                        ggml_rv64_prefetch_r(&row[ib], 256);
                        uint32_t utmp[4];
                        unpack_q45k_scales(row[ib].scales, utmp);
                        const uint8_t * scales = (const uint8_t *) &utmp[0];
                        const uint8_t * mins   = (const uint8_t *) &utmp[2];

                        int32_t sumi_mins[4] = { 0, 0, 0, 0 };
                        for (int t = 0; t < 4; ++t) {
                            int32_t sm = 0;
                            for (int g = 0; g < QK_K / 16; ++g) {
                                sm += u[t][ib].bsums[g] * mins[g / 2];
                            }
                            sumi_mins[t] = sm;
                        }

                        int32_t block_sumi[4] = { 0, 0, 0, 0 };
                        const uint8_t * q4 = row[ib].qs;

                        for (int chunk = 0; chunk < QK_K / 64; ++chunk) {
                            uint64_t x0, x1, x2, x3;
                            ggml_rv64_load_u64x4_aligned(q4 + chunk * 32, &x0, &x1, &x2, &x3);

                            // Low nibbles (32 elems)
                            {
                                const uint64_t a0e =  x0       & m4, a0o = (x0 >>  8) & m4;
                                const uint64_t a1e =  x1       & m4, a1o = (x1 >>  8) & m4;
                                const uint64_t a2e =  x2       & m4, a2o = (x2 >>  8) & m4;
                                const uint64_t a3e =  x3       & m4, a3o = (x3 >>  8) & m4;
                                const uint64_t asum = (a0e + a0o) + (a1e + a1o) + (a2e + a2o) + (a3e + a3o);
                                const int32_t  a_bias = -(int32_t) (ggml_rv64_hsum16x4(asum) << 7);
                                const int32_t  sc = scales[2 * chunk + 0];
                                const int      uo = chunk * 8;
                                for (int t = 0; t < 4; ++t) {
                                    const uint64_t * be = &u[t][ib].be[uo];
                                    const uint64_t * bo = &u[t][ib].bo[uo];
                                    const uint64_t d0 = (a0e * be[0] + a0o * bo[0] + a1e * be[1] + a1o * bo[1]) >> 48;
                                    const uint64_t d1 = (a2e * be[2] + a2o * bo[2] + a3e * be[3] + a3o * bo[3]) >> 48;
                                    block_sumi[t] += sc * ((int32_t) (d0 + d1) + a_bias);
                                }
                            }
                            // High nibbles (32 elems)
                            {
                                const uint64_t a0e = (x0 >> 4) & m4, a0o = (x0 >> 12) & m4;
                                const uint64_t a1e = (x1 >> 4) & m4, a1o = (x1 >> 12) & m4;
                                const uint64_t a2e = (x2 >> 4) & m4, a2o = (x2 >> 12) & m4;
                                const uint64_t a3e = (x3 >> 4) & m4, a3o = (x3 >> 12) & m4;
                                const uint64_t asum = (a0e + a0o) + (a1e + a1o) + (a2e + a2o) + (a3e + a3o);
                                const int32_t  a_bias = -(int32_t) (ggml_rv64_hsum16x4(asum) << 7);
                                const int32_t  sc = scales[2 * chunk + 1];
                                const int      uo = chunk * 8 + 4;
                                for (int t = 0; t < 4; ++t) {
                                    const uint64_t * be = &u[t][ib].be[uo];
                                    const uint64_t * bo = &u[t][ib].bo[uo];
                                    const uint64_t d0 = (a0e * be[0] + a0o * bo[0] + a1e * be[1] + a1o * bo[1]) >> 48;
                                    const uint64_t d1 = (a2e * be[2] + a2o * bo[2] + a3e * be[3] + a3o * bo[3]) >> 48;
                                    block_sumi[t] += sc * ((int32_t) (d0 + d1) + a_bias);
                                }
                            }
                        }

                        const float dx    = GGML_CPU_FP16_TO_FP32(row[ib].d);
                        const float dminx = GGML_CPU_FP16_TO_FP32(row[ib].dmin);
                        for (int t = 0; t < 4; ++t) {
                            const float dy = u[t][ib].d;
                            s[t] += (dx * dy) * block_sumi[t] - (dminx * dy) * sumi_mins[t];
                        }
                    }

                    if (k0 == 0) {
                        for (int t = 0; t < 4; ++t) C[(j + t) * ldc + i] = s[t];
                    } else {
                        for (int t = 0; t < 4; ++t) C[(j + t) * ldc + i] += s[t];
                    }
                }
            }
        }

        for (; j < n; ++j) {
            for (int64_t k0 = 0; k0 < k; k0 += KB) {
                const int64_t kb = (k - k0 < KB) ? (k - k0) : KB;
                rv64_unpack_q8_K_tile(B + j * ldb + k0, u[0], kb);

                for (int64_t i = m0; i < m1; ++i) {
                    const block_q4_K * GGML_RESTRICT row = A + i * lda + k0;
                    float s0 = 0.0f;

                    for (int64_t ib = 0; ib < kb; ++ib) {
                        ggml_rv64_prefetch_r(&row[ib], 256);
                        uint32_t utmp[4];
                        unpack_q45k_scales(row[ib].scales, utmp);
                        const uint8_t * scales = (const uint8_t *) &utmp[0];
                        const uint8_t * mins   = (const uint8_t *) &utmp[2];

                        int32_t sumi_mins = 0;
                        for (int g = 0; g < QK_K / 16; ++g) {
                            sumi_mins += u[0][ib].bsums[g] * mins[g / 2];
                        }

                        int32_t block_sumi = 0;
                        const uint8_t * q4 = row[ib].qs;

                        for (int chunk = 0; chunk < QK_K / 64; ++chunk) {
                            uint64_t x0, x1, x2, x3;
                            ggml_rv64_load_u64x4_aligned(q4 + chunk * 32, &x0, &x1, &x2, &x3);

                            const uint64_t * be0 = &u[0][ib].be[chunk * 8];
                            const uint64_t * bo0 = &u[0][ib].bo[chunk * 8];
                            {
                                const uint64_t a0e =  x0       & m4, a0o = (x0 >>  8) & m4;
                                const uint64_t a1e =  x1       & m4, a1o = (x1 >>  8) & m4;
                                const uint64_t a2e =  x2       & m4, a2o = (x2 >>  8) & m4;
                                const uint64_t a3e =  x3       & m4, a3o = (x3 >>  8) & m4;
                                const uint64_t d0  = (a0e * be0[0] + a0o * bo0[0] + a1e * be0[1] + a1o * bo0[1]) >> 48;
                                const uint64_t d1  = (a2e * be0[2] + a2o * bo0[2] + a3e * be0[3] + a3o * bo0[3]) >> 48;
                                const uint64_t asum = (a0e + a0o) + (a1e + a1o) + (a2e + a2o) + (a3e + a3o);
                                block_sumi += (int32_t) scales[2 * chunk + 0] * ((int32_t) (d0 + d1) - (int32_t) (ggml_rv64_hsum16x4(asum) << 7));
                            }
                            const uint64_t * be1 = be0 + 4;
                            const uint64_t * bo1 = bo0 + 4;
                            {
                                const uint64_t a0e = (x0 >> 4) & m4, a0o = (x0 >> 12) & m4;
                                const uint64_t a1e = (x1 >> 4) & m4, a1o = (x1 >> 12) & m4;
                                const uint64_t a2e = (x2 >> 4) & m4, a2o = (x2 >> 12) & m4;
                                const uint64_t a3e = (x3 >> 4) & m4, a3o = (x3 >> 12) & m4;
                                const uint64_t d0  = (a0e * be1[0] + a0o * bo1[0] + a1e * be1[1] + a1o * bo1[1]) >> 48;
                                const uint64_t d1  = (a2e * be1[2] + a2o * bo1[2] + a3e * be1[3] + a3o * bo1[3]) >> 48;
                                const uint64_t asum = (a0e + a0o) + (a1e + a1o) + (a2e + a2o) + (a3e + a3o);
                                block_sumi += (int32_t) scales[2 * chunk + 1] * ((int32_t) (d0 + d1) - (int32_t) (ggml_rv64_hsum16x4(asum) << 7));
                            }
                        }

                        const float dy = u[0][ib].d;
                        s0 += (GGML_CPU_FP16_TO_FP32(row[ib].d) * dy) * block_sumi
                            - (GGML_CPU_FP16_TO_FP32(row[ib].dmin) * dy) * sumi_mins;
                    }

                    if (k0 == 0) {
                        C[j * ldc + i] = s0;
                    } else {
                        C[j * ldc + i] += s0;
                    }
                }
            }
        }
    }

    static void gemm_q5_K(
            int64_t m, int64_t n, int64_t k,
            const block_q5_K * GGML_RESTRICT A, int64_t lda,
            const block_q8_K * GGML_RESTRICT B, int64_t ldb,
            float * GGML_RESTRICT C, int64_t ldc,
            int ith, int nth) {
        int64_t m0, m1;
        rv64_thread_rows(m, ith, nth, m0, m1);
        if (m0 >= m1) return;

        rv64_unpacked_q8_K u[4][KB];
        const uint64_t m4 = 0x000F000F000F000FULL;
        const uint64_t m1b = 0x0001000100010001ULL;

        int64_t j = 0;
        for (; j + 4 <= n; j += 4) {
            for (int64_t k0 = 0; k0 < k; k0 += KB) {
                const int64_t kb = (k - k0 < KB) ? (k - k0) : KB;
                for (int t = 0; t < 4; ++t) {
                    rv64_unpack_q8_K_tile(B + (j + t) * ldb + k0, u[t], kb);
                }

                for (int64_t i = m0; i < m1; ++i) {
                    const block_q5_K * GGML_RESTRICT row = A + i * lda + k0;
                    float s[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

                    for (int64_t ib = 0; ib < kb; ++ib) {
                        ggml_rv64_prefetch_r(&row[ib], 256);
                        uint32_t utmp[4];
                        unpack_q45k_scales(row[ib].scales, utmp);
                        const uint8_t * scales = (const uint8_t *) &utmp[0];
                        const uint8_t * mins   = (const uint8_t *) &utmp[2];

                        uint64_t h0, h1, h2, h3;
                        ggml_rv64_load_u64x4_aligned(row[ib].qh, &h0, &h1, &h2, &h3);

                        int32_t sumi_mins[4] = { 0, 0, 0, 0 };
                        for (int t = 0; t < 4; ++t) {
                            int32_t sm = 0;
                            for (int g = 0; g < QK_K / 16; ++g) {
                                sm += u[t][ib].bsums[g] * mins[g / 2];
                            }
                            sumi_mins[t] = sm;
                        }

                        int32_t block_sumi[4] = { 0, 0, 0, 0 };
                        const uint8_t * q4 = row[ib].qs;

                        for (int chunk = 0; chunk < QK_K / 64; ++chunk) {
                            uint64_t x0, x1, x2, x3;
                            ggml_rv64_load_u64x4_aligned(q4 + chunk * 32, &x0, &x1, &x2, &x3);

                            for (int half = 0; half < 2; ++half) {
                                const int hi_sh = half * 4;
                                const int qh_sh = 2 * chunk + half;
                                const uint64_t a0e = ((x0 >> hi_sh)       & m4) | (((h0 >> qh_sh)       & m1b) << 4);
                                const uint64_t a0o = ((x0 >> (hi_sh + 8)) & m4) | (((h0 >> (qh_sh + 8)) & m1b) << 4);
                                const uint64_t a1e = ((x1 >> hi_sh)       & m4) | (((h1 >> qh_sh)       & m1b) << 4);
                                const uint64_t a1o = ((x1 >> (hi_sh + 8)) & m4) | (((h1 >> (qh_sh + 8)) & m1b) << 4);
                                const uint64_t a2e = ((x2 >> hi_sh)       & m4) | (((h2 >> qh_sh)       & m1b) << 4);
                                const uint64_t a2o = ((x2 >> (hi_sh + 8)) & m4) | (((h2 >> (qh_sh + 8)) & m1b) << 4);
                                const uint64_t a3e = ((x3 >> hi_sh)       & m4) | (((h3 >> qh_sh)       & m1b) << 4);
                                const uint64_t a3o = ((x3 >> (hi_sh + 8)) & m4) | (((h3 >> (qh_sh + 8)) & m1b) << 4);
                                const uint64_t asum = (a0e + a0o) + (a1e + a1o) + (a2e + a2o) + (a3e + a3o);
                                const int32_t  a_bias = -(int32_t) (ggml_rv64_hsum16x4(asum) << 7);
                                const int32_t  sc = scales[qh_sh];
                                const int      uo = chunk * 8 + half * 4;

                                for (int t = 0; t < 4; ++t) {
                                    const uint64_t * be = &u[t][ib].be[uo];
                                    const uint64_t * bo = &u[t][ib].bo[uo];
                                    const uint64_t dot = ((a0e * be[0] + a0o * bo[0]) >> 48)
                                                       + ((a1e * be[1] + a1o * bo[1]) >> 48)
                                                       + ((a2e * be[2] + a2o * bo[2]) >> 48)
                                                       + ((a3e * be[3] + a3o * bo[3]) >> 48);
                                    block_sumi[t] += sc * ((int32_t) dot + a_bias);
                                }
                            }
                        }

                        const float dx    = GGML_CPU_FP16_TO_FP32(row[ib].d);
                        const float dminx = GGML_CPU_FP16_TO_FP32(row[ib].dmin);
                        for (int t = 0; t < 4; ++t) {
                            const float dy = u[t][ib].d;
                            s[t] += (dx * dy) * block_sumi[t] - (dminx * dy) * sumi_mins[t];
                        }
                    }

                    if (k0 == 0) {
                        for (int t = 0; t < 4; ++t) C[(j + t) * ldc + i] = s[t];
                    } else {
                        for (int t = 0; t < 4; ++t) C[(j + t) * ldc + i] += s[t];
                    }
                }
            }
        }

        for (; j < n; ++j) {
            for (int64_t k0 = 0; k0 < k; k0 += KB) {
                const int64_t kb = (k - k0 < KB) ? (k - k0) : KB;
                rv64_unpack_q8_K_tile(B + j * ldb + k0, u[0], kb);

                for (int64_t i = m0; i < m1; ++i) {
                    const block_q5_K * GGML_RESTRICT row = A + i * lda + k0;
                    float s0 = 0.0f;

                    for (int64_t ib = 0; ib < kb; ++ib) {
                        ggml_rv64_prefetch_r(&row[ib], 256);
                        uint32_t utmp[4];
                        unpack_q45k_scales(row[ib].scales, utmp);
                        const uint8_t * scales = (const uint8_t *) &utmp[0];
                        const uint8_t * mins   = (const uint8_t *) &utmp[2];

                        uint64_t h0, h1, h2, h3;
                        ggml_rv64_load_u64x4_aligned(row[ib].qh, &h0, &h1, &h2, &h3);

                        int32_t sumi_mins = 0;
                        for (int g = 0; g < QK_K / 16; ++g) {
                            sumi_mins += u[0][ib].bsums[g] * mins[g / 2];
                        }

                        int32_t block_sumi = 0;
                        const uint8_t * q4 = row[ib].qs;

                        for (int chunk = 0; chunk < QK_K / 64; ++chunk) {
                            uint64_t x0, x1, x2, x3;
                            ggml_rv64_load_u64x4_aligned(q4 + chunk * 32, &x0, &x1, &x2, &x3);

                            for (int half = 0; half < 2; ++half) {
                                const int hi_sh = half * 4;
                                const int qh_sh = 2 * chunk + half;
                                const uint64_t a0e = ((x0 >> hi_sh)       & m4) | (((h0 >> qh_sh)       & m1b) << 4);
                                const uint64_t a0o = ((x0 >> (hi_sh + 8)) & m4) | (((h0 >> (qh_sh + 8)) & m1b) << 4);
                                const uint64_t a1e = ((x1 >> hi_sh)       & m4) | (((h1 >> qh_sh)       & m1b) << 4);
                                const uint64_t a1o = ((x1 >> (hi_sh + 8)) & m4) | (((h1 >> (qh_sh + 8)) & m1b) << 4);
                                const uint64_t a2e = ((x2 >> hi_sh)       & m4) | (((h2 >> qh_sh)       & m1b) << 4);
                                const uint64_t a2o = ((x2 >> (hi_sh + 8)) & m4) | (((h2 >> (qh_sh + 8)) & m1b) << 4);
                                const uint64_t a3e = ((x3 >> hi_sh)       & m4) | (((h3 >> qh_sh)       & m1b) << 4);
                                const uint64_t a3o = ((x3 >> (hi_sh + 8)) & m4) | (((h3 >> (qh_sh + 8)) & m1b) << 4);
                                const uint64_t * be = &u[0][ib].be[chunk * 8 + half * 4];
                                const uint64_t * bo = &u[0][ib].bo[chunk * 8 + half * 4];
                                const uint64_t dot = ((a0e * be[0] + a0o * bo[0]) >> 48)
                                                   + ((a1e * be[1] + a1o * bo[1]) >> 48)
                                                   + ((a2e * be[2] + a2o * bo[2]) >> 48)
                                                   + ((a3e * be[3] + a3o * bo[3]) >> 48);
                                const uint64_t asum = (a0e + a0o) + (a1e + a1o) + (a2e + a2o) + (a3e + a3o);
                                block_sumi += (int32_t) scales[qh_sh] * ((int32_t) dot - (int32_t) (ggml_rv64_hsum16x4(asum) << 7));
                            }
                        }

                        const float dy = u[0][ib].d;
                        s0 += (GGML_CPU_FP16_TO_FP32(row[ib].d) * dy) * block_sumi
                            - (GGML_CPU_FP16_TO_FP32(row[ib].dmin) * dy) * sumi_mins;
                    }

                    if (k0 == 0) {
                        C[j * ldc + i] = s0;
                    } else {
                        C[j * ldc + i] += s0;
                    }
                }
            }
        }
    }

    static void gemm_q6_K(
            int64_t m, int64_t n, int64_t k,
            const block_q6_K * GGML_RESTRICT A, int64_t lda,
            const block_q8_K * GGML_RESTRICT B, int64_t ldb,
            float * GGML_RESTRICT C, int64_t ldc,
            int ith, int nth) {
        int64_t m0, m1;
        rv64_thread_rows(m, ith, nth, m0, m1);
        if (m0 >= m1) return;

        rv64_unpacked_q8_K u[4][KB];
        const uint64_t m4 = 0x000F000F000F000FULL;
        const uint64_t m2 = 0x0003000300030003ULL;

        #define RV64_Q6K_SUB16_4T(QL0, QL1, QH0, QH1, QL_SH, QH_SH, IS, UO) do { \
            const uint64_t a0e = (((QL0) >> (QL_SH))       & m4) | ((((QH0) >> (QH_SH))       & m2) << 4); \
            const uint64_t a0o = (((QL0) >> ((QL_SH) + 8)) & m4) | ((((QH0) >> ((QH_SH) + 8)) & m2) << 4); \
            const uint64_t a1e = (((QL1) >> (QL_SH))       & m4) | ((((QH1) >> (QH_SH))       & m2) << 4); \
            const uint64_t a1o = (((QL1) >> ((QL_SH) + 8)) & m4) | ((((QH1) >> ((QH_SH) + 8)) & m2) << 4); \
            const int32_t  a_bias = -(int32_t) (ggml_rv64_hsum16x4(a0e + a0o + a1e + a1o) << 7); \
            const int32_t  sc = row[ib].scales[(IS)]; \
            for (int t = 0; t < 4; ++t) { \
                const uint64_t * be = &u[t][ib].be[(UO)]; \
                const uint64_t * bo = &u[t][ib].bo[(UO)]; \
                const uint64_t dot = ((a0e * be[0]) >> 48) + ((a0o * bo[0]) >> 48) \
                                   + ((a1e * be[1]) >> 48) + ((a1o * bo[1]) >> 48); \
                block_sumi[t] += sc * ((int32_t) dot + a_bias - 32 * (int32_t) u[t][ib].bsums[(IS)]); \
            } \
        } while (0)

        #define RV64_Q6K_SUB16_1T(QL0, QL1, QH0, QH1, QL_SH, QH_SH, IS, UO) do { \
            const uint64_t a0e = (((QL0) >> (QL_SH))       & m4) | ((((QH0) >> (QH_SH))       & m2) << 4); \
            const uint64_t a0o = (((QL0) >> ((QL_SH) + 8)) & m4) | ((((QH0) >> ((QH_SH) + 8)) & m2) << 4); \
            const uint64_t a1e = (((QL1) >> (QL_SH))       & m4) | ((((QH1) >> (QH_SH))       & m2) << 4); \
            const uint64_t a1o = (((QL1) >> ((QL_SH) + 8)) & m4) | ((((QH1) >> ((QH_SH) + 8)) & m2) << 4); \
            const uint64_t * be = &u[0][ib].be[(UO)]; \
            const uint64_t * bo = &u[0][ib].bo[(UO)]; \
            const uint64_t dot = ((a0e * be[0]) >> 48) + ((a0o * bo[0]) >> 48) \
                               + ((a1e * be[1]) >> 48) + ((a1o * bo[1]) >> 48); \
            const int32_t  sub = (int32_t) dot - (int32_t) (ggml_rv64_hsum16x4(a0e + a0o + a1e + a1o) << 7) \
                               - 32 * (int32_t) u[0][ib].bsums[(IS)]; \
            block_sumi += (int32_t) row[ib].scales[(IS)] * sub; \
        } while (0)

        int64_t j = 0;
        for (; j + 4 <= n; j += 4) {
            for (int64_t k0 = 0; k0 < k; k0 += KB) {
                const int64_t kb = (k - k0 < KB) ? (k - k0) : KB;
                for (int t = 0; t < 4; ++t) {
                    rv64_unpack_q8_K_tile(B + (j + t) * ldb + k0, u[t], kb);
                }

                for (int64_t i = m0; i < m1; ++i) {
                    const block_q6_K * GGML_RESTRICT row = A + i * lda + k0;
                    float s[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

                    for (int64_t ib = 0; ib < kb; ++ib) {
                        ggml_rv64_prefetch_r(&row[ib], 256);
                        int32_t block_sumi[4] = { 0, 0, 0, 0 };
                        const uint8_t * ql = row[ib].ql;
                        const uint8_t * qh = row[ib].qh;

                        for (int half = 0; half < QK_K / 128; ++half) {
                            uint64_t qlA[4], qlB[4], qhW[4];
                            ggml_rv64_load_u64x4(ql,      &qlA[0], &qlA[1], &qlA[2], &qlA[3]);
                            ggml_rv64_load_u64x4(ql + 32, &qlB[0], &qlB[1], &qlB[2], &qlB[3]);
                            ggml_rv64_load_u64x4(qh,      &qhW[0], &qhW[1], &qhW[2], &qhW[3]);
                            const int is0 = half * 8;
                            const int uo0 = half * 16;

                            RV64_Q6K_SUB16_4T(qlA[0], qlA[1], qhW[0], qhW[1], 0, 0, is0 + 0, uo0 +  0);
                            RV64_Q6K_SUB16_4T(qlA[2], qlA[3], qhW[2], qhW[3], 0, 0, is0 + 1, uo0 +  2);
                            RV64_Q6K_SUB16_4T(qlB[0], qlB[1], qhW[0], qhW[1], 0, 2, is0 + 2, uo0 +  4);
                            RV64_Q6K_SUB16_4T(qlB[2], qlB[3], qhW[2], qhW[3], 0, 2, is0 + 3, uo0 +  6);
                            RV64_Q6K_SUB16_4T(qlA[0], qlA[1], qhW[0], qhW[1], 4, 4, is0 + 4, uo0 +  8);
                            RV64_Q6K_SUB16_4T(qlA[2], qlA[3], qhW[2], qhW[3], 4, 4, is0 + 5, uo0 + 10);
                            RV64_Q6K_SUB16_4T(qlB[0], qlB[1], qhW[0], qhW[1], 4, 6, is0 + 6, uo0 + 12);
                            RV64_Q6K_SUB16_4T(qlB[2], qlB[3], qhW[2], qhW[3], 4, 6, is0 + 7, uo0 + 14);

                            ql += 64;
                            qh += 32;
                        }

                        const float dx = GGML_CPU_FP16_TO_FP32(row[ib].d);
                        for (int t = 0; t < 4; ++t) {
                            s[t] += (dx * u[t][ib].d) * block_sumi[t];
                        }
                    }

                    if (k0 == 0) {
                        for (int t = 0; t < 4; ++t) C[(j + t) * ldc + i] = s[t];
                    } else {
                        for (int t = 0; t < 4; ++t) C[(j + t) * ldc + i] += s[t];
                    }
                }
            }
        }

        for (; j < n; ++j) {
            for (int64_t k0 = 0; k0 < k; k0 += KB) {
                const int64_t kb = (k - k0 < KB) ? (k - k0) : KB;
                rv64_unpack_q8_K_tile(B + j * ldb + k0, u[0], kb);

                for (int64_t i = m0; i < m1; ++i) {
                    const block_q6_K * GGML_RESTRICT row = A + i * lda + k0;
                    float s0 = 0.0f;

                    for (int64_t ib = 0; ib < kb; ++ib) {
                        ggml_rv64_prefetch_r(&row[ib], 256);
                        int32_t block_sumi = 0;
                        const uint8_t * ql = row[ib].ql;
                        const uint8_t * qh = row[ib].qh;

                        for (int half = 0; half < QK_K / 128; ++half) {
                            uint64_t qlA[4], qlB[4], qhW[4];
                            ggml_rv64_load_u64x4(ql,      &qlA[0], &qlA[1], &qlA[2], &qlA[3]);
                            ggml_rv64_load_u64x4(ql + 32, &qlB[0], &qlB[1], &qlB[2], &qlB[3]);
                            ggml_rv64_load_u64x4(qh,      &qhW[0], &qhW[1], &qhW[2], &qhW[3]);
                            const int is0 = half * 8;
                            const int uo0 = half * 16;

                            RV64_Q6K_SUB16_1T(qlA[0], qlA[1], qhW[0], qhW[1], 0, 0, is0 + 0, uo0 +  0);
                            RV64_Q6K_SUB16_1T(qlA[2], qlA[3], qhW[2], qhW[3], 0, 0, is0 + 1, uo0 +  2);
                            RV64_Q6K_SUB16_1T(qlB[0], qlB[1], qhW[0], qhW[1], 0, 2, is0 + 2, uo0 +  4);
                            RV64_Q6K_SUB16_1T(qlB[2], qlB[3], qhW[2], qhW[3], 0, 2, is0 + 3, uo0 +  6);
                            RV64_Q6K_SUB16_1T(qlA[0], qlA[1], qhW[0], qhW[1], 4, 4, is0 + 4, uo0 +  8);
                            RV64_Q6K_SUB16_1T(qlA[2], qlA[3], qhW[2], qhW[3], 4, 4, is0 + 5, uo0 + 10);
                            RV64_Q6K_SUB16_1T(qlB[0], qlB[1], qhW[0], qhW[1], 4, 6, is0 + 6, uo0 + 12);
                            RV64_Q6K_SUB16_1T(qlB[2], qlB[3], qhW[2], qhW[3], 4, 6, is0 + 7, uo0 + 14);

                            ql += 64;
                            qh += 32;
                        }

                        s0 += (GGML_CPU_FP16_TO_FP32(row[ib].d) * u[0][ib].d) * block_sumi;
                    }

                    if (k0 == 0) {
                        C[j * ldc + i] = s0;
                    } else {
                        C[j * ldc + i] += s0;
                    }
                }
            }
        }

        #undef RV64_Q6K_SUB16_4T
        #undef RV64_Q6K_SUB16_1T
    }
};

} // namespace

#endif
