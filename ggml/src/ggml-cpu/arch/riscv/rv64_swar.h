#pragma once

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if defined(__riscv) && (__riscv_xlen == 64) && !defined(__riscv_v) && !defined(__riscv_xtheadvector) && \
    (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))

#define GGML_RV64_SWAR 1

static inline uint64_t ggml_rv64_bswap64(uint64_t v) {
    return __builtin_bswap64(v);
}

static inline void ggml_rv64_prefetch_r(const void * p, size_t offset) {
#if defined(__riscv_zicbop)
    __builtin_prefetch((const char *) p + offset, 0, 3);
#else
    (void) p;
    (void) offset;
#endif
}

// Strict-bounds, zero-unaligned-trap loaders for 2-byte aligned quantization blocks.
// Many RV64GC cores (e.g. SiFive U74) trap unaligned 64-bit loads to M-mode (~700 cycles).
static inline void ggml_rv64_load_u64x2(const void * p, uint64_t * o0, uint64_t * o1) {
    const uintptr_t addr = (uintptr_t) p;
    switch (addr & 7) {
        case 0: {
            const uint64_t * q = (const uint64_t *) p;
            *o0 = q[0];
            *o1 = q[1];
            return;
        }
        case 4: {
            const uint32_t * q = (const uint32_t *) p;
            const uint64_t a = q[0];
            const uint64_t b = *(const uint64_t *) (q + 1);
            const uint64_t c = q[3];
            *o0 = a | (b << 32);
            *o1 = (b >> 32) | (c << 32);
            return;
        }
        case 2: {
            const uint16_t * h = (const uint16_t *) p;
            const uint64_t a = h[0];
            const uint64_t b = *(const uint32_t *) (h + 1);
            const uint64_t c = *(const uint64_t *) (h + 3);
            const uint64_t d = h[7];
            *o0 = a | (b << 16) | (c << 48);
            *o1 = (c >> 16) | (d << 48);
            return;
        }
        case 6: {
            const uint16_t * h = (const uint16_t *) p;
            const uint64_t a = h[0];
            const uint64_t b = *(const uint64_t *) (h + 1);
            const uint64_t c = *(const uint32_t *) (h + 5);
            const uint64_t d = h[7];
            *o0 = a | (b << 16);
            *o1 = (b >> 48) | (c << 16) | (d << 48);
            return;
        }
        default: {
            memcpy(o0, p, 8);
            memcpy(o1, (const uint8_t *) p + 8, 8);
            return;
        }
    }
}

static inline void ggml_rv64_load_u64x4(const void * p, uint64_t * o0, uint64_t * o1, uint64_t * o2, uint64_t * o3) {
    const uintptr_t addr = (uintptr_t) p;
    switch (addr & 7) {
        case 0: {
            const uint64_t * q = (const uint64_t *) p;
            *o0 = q[0];
            *o1 = q[1];
            *o2 = q[2];
            *o3 = q[3];
            return;
        }
        case 4: {
            const uint32_t * q = (const uint32_t *) p;
            const uint64_t a  = q[0];
            const uint64_t b0 = *(const uint64_t *) (q + 1);
            const uint64_t b1 = *(const uint64_t *) (q + 3);
            const uint64_t b2 = *(const uint64_t *) (q + 5);
            const uint64_t c  = q[7];
            *o0 = a | (b0 << 32);
            *o1 = (b0 >> 32) | (b1 << 32);
            *o2 = (b1 >> 32) | (b2 << 32);
            *o3 = (b2 >> 32) | (c  << 32);
            return;
        }
        case 2: {
            const uint16_t * h = (const uint16_t *) p;
            const uint64_t a  = h[0];
            const uint64_t b  = *(const uint32_t *) (h + 1);
            const uint64_t c0 = *(const uint64_t *) (h + 3);
            const uint64_t c1 = *(const uint64_t *) (h + 7);
            const uint64_t c2 = *(const uint64_t *) (h + 11);
            const uint64_t d  = h[15];
            *o0 = a | (b << 16) | (c0 << 48);
            *o1 = (c0 >> 16) | (c1 << 48);
            *o2 = (c1 >> 16) | (c2 << 48);
            *o3 = (c2 >> 16) | (d  << 48);
            return;
        }
        case 6: {
            const uint16_t * h = (const uint16_t *) p;
            const uint64_t a  = h[0];
            const uint64_t c0 = *(const uint64_t *) (h + 1);
            const uint64_t c1 = *(const uint64_t *) (h + 5);
            const uint64_t c2 = *(const uint64_t *) (h + 9);
            const uint64_t c3 = *(const uint32_t *) (h + 13);
            const uint64_t d  = h[15];
            *o0 = a | (c0 << 16);
            *o1 = (c0 >> 48) | (c1 << 16);
            *o2 = (c1 >> 48) | (c2 << 16);
            *o3 = (c2 >> 48) | (c3 << 16) | (d << 48);
            return;
        }
        default: {
            const uint8_t * b = (const uint8_t *) p;
            memcpy(o0, b +  0, 8);
            memcpy(o1, b +  8, 8);
            memcpy(o2, b + 16, 8);
            memcpy(o3, b + 24, 8);
            return;
        }
    }
}

// Fast-path aligned loader for naturally 8-byte aligned blocks (block_q4_K = 144B, block_q5_K = 176B)
static inline void ggml_rv64_load_u64x4_aligned(const void * p, uint64_t * o0, uint64_t * o1, uint64_t * o2, uint64_t * o3) {
    if (__builtin_expect(((uintptr_t) p & 7) == 0, 1)) {
        const uint64_t * q = (const uint64_t *) p;
        *o0 = q[0];
        *o1 = q[1];
        *o2 = q[2];
        *o3 = q[3];
        return;
    }
    ggml_rv64_load_u64x4(p, o0, o1, o2, o3);
}

// Scatter 4 bits at positions {0, 2, 4, 6} into bit positions {4, 20, 36, 52}
static inline uint64_t ggml_rv64_scatter4_bit4(uint64_t bits) {
    return ((bits & 0x55ULL) * 0x0000400100040010ULL) & 0x0010001000100010ULL;
}

static inline uint32_t ggml_rv64_hsum16x4(uint64_t v) {
    return (uint32_t) ((v * 0x0001000100010001ULL) >> 48);
}

// Bias signed int8 -> unsigned [0, 255] via XOR 0x80 and reverse lane order for
// single-multiply 4-lane SWAR dot product in bits [63:48].
static inline void ggml_rv64_unpack_y8(uint64_t y_word, uint64_t * b_even, uint64_t * b_odd) {
    const uint64_t u = y_word ^ 0x8080808080808080ULL;
    const uint64_t r = ggml_rv64_bswap64(u);
    *b_odd  = r & 0x00FF00FF00FF00FFULL;
    *b_even = (r >> 8) & 0x00FF00FF00FF00FFULL;
}

#endif
