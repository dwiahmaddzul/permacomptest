// PermaCompTest compute kernels.
//
// One source, three builds (see build.sh):
//   kernels-scalar.wasm   MVP WebAssembly, no SIMD, no auto-vectorisation
//   kernels-simd.wasm     WebAssembly SIMD128 (+ bulk memory)
//   kernels-relaxed.wasm  SIMD128 + relaxed SIMD (fused multiply-add, int8 dot)
//
// Every kernel works on buffers taken from a tiny bump allocator, so the module
// needs no libc and imports nothing. Each *_init() resets the heap, so only one
// benchmark is "live" per instance at a time.
//
// Kernels:
//   gemm_*   C = A x B, f32, n x n, register-blocked (4 x 8 with SIMD, 4 x 4 scalar)
//   dot8_*   int8 dot product, int32 accumulation (quantised-inference proxy)
//   bw_*     memory bandwidth: streaming read and copy over a large buffer
//
// SPDX-License-Identifier: MIT

#include <stdint.h>
#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

#define EXPORT(name) __attribute__((export_name(#name)))
// Compiler barrier: stops LLVM from hoisting identical work out of the reps loop.
#define BARRIER() __asm__ __volatile__("" ::: "memory")

extern unsigned char __heap_base;
static uintptr_t heap_top;

static void heap_reset(void) { heap_top = (uintptr_t)&__heap_base; }

static void *alloc(uint32_t bytes) {
  if (!heap_top) heap_reset();
  uintptr_t p = (heap_top + 63u) & ~(uintptr_t)63u;
  uintptr_t end = p + bytes;
  if (end < p) return 0;
  uintptr_t have = (uintptr_t)__builtin_wasm_memory_size(0) * 65536u;
  if (end > have) {
    uintptr_t pages = (end - have + 65535u) / 65536u;
    if (__builtin_wasm_memory_grow(0, pages) == (uintptr_t)-1) return 0;
  }
  heap_top = end;
  return (void *)p;
}

static uint32_t rng = 0x9E3779B9u;
static uint32_t next_u32(void) {
  rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
  return rng;
}

EXPORT(variant) int variant(void) {
#if defined(__wasm_relaxed_simd__)
  return 2;
#elif defined(__wasm_simd128__)
  return 1;
#else
  return 0;
#endif
}

EXPORT(heap_bytes) uint32_t heap_bytes(void) {
  return (uint32_t)__builtin_wasm_memory_size(0) * 65536u;
}

// ---------------------------------------------------------------- GEMM (f32)
static float *GA, *GB, *GC;
static int GN;

EXPORT(gemm_init) int gemm_init(int n) {
  if (n < 8 || (n & 7)) return 0;
  heap_reset();
  uint32_t bytes = (uint32_t)n * (uint32_t)n * 4u;
  GA = (float *)alloc(bytes);
  GB = (float *)alloc(bytes);
  GC = (float *)alloc(bytes);
  if (!GA || !GB || !GC) return 0;
  GN = n;
  rng = 0x12345678u;
  for (int i = 0; i < n * n; i++) {
    GA[i] = (float)(next_u32() >> 8) * (1.0f / 16777216.0f) - 0.5f;
    GB[i] = (float)(next_u32() >> 8) * (1.0f / 16777216.0f) - 0.5f;
    GC[i] = 0.0f;
  }
  return 1;
}

// Flops of one gemm_run(1) call: 2 * n^3
EXPORT(gemm_flops) double gemm_flops(void) { return 2.0 * (double)GN * GN * GN; }

EXPORT(gemm_c) float *gemm_c(void) { return GC; }
EXPORT(gemm_a) float *gemm_a(void) { return GA; }
EXPORT(gemm_b) float *gemm_b(void) { return GB; }

#if defined(__wasm_simd128__)
#if defined(__wasm_relaxed_simd__)
#define MADD(acc, x, y) acc = wasm_f32x4_relaxed_madd(x, y, acc)
#else
#define MADD(acc, x, y) acc = wasm_f32x4_add(acc, wasm_f32x4_mul(x, y))
#endif

EXPORT(gemm_run) float gemm_run(int reps) {
  const int n = GN;
  for (int r = 0; r < reps; r++) {
    BARRIER();
    for (int i = 0; i < n; i += 4) {
      const float *a0 = GA + (i + 0) * n;
      const float *a1 = GA + (i + 1) * n;
      const float *a2 = GA + (i + 2) * n;
      const float *a3 = GA + (i + 3) * n;
      for (int j = 0; j < n; j += 8) {
        v128_t c00 = wasm_f32x4_splat(0.0f), c01 = c00, c10 = c00, c11 = c00;
        v128_t c20 = c00, c21 = c00, c30 = c00, c31 = c00;
        const float *b = GB + j;
        for (int k = 0; k < n; k++) {
          const v128_t b0 = wasm_v128_load(b);
          const v128_t b1 = wasm_v128_load(b + 4);
          b += n;
          const v128_t x0 = wasm_f32x4_splat(a0[k]);
          const v128_t x1 = wasm_f32x4_splat(a1[k]);
          const v128_t x2 = wasm_f32x4_splat(a2[k]);
          const v128_t x3 = wasm_f32x4_splat(a3[k]);
          MADD(c00, x0, b0); MADD(c01, x0, b1);
          MADD(c10, x1, b0); MADD(c11, x1, b1);
          MADD(c20, x2, b0); MADD(c21, x2, b1);
          MADD(c30, x3, b0); MADD(c31, x3, b1);
        }
        float *c = GC + i * n + j;
        wasm_v128_store(c, c00); wasm_v128_store(c + 4, c01); c += n;
        wasm_v128_store(c, c10); wasm_v128_store(c + 4, c11); c += n;
        wasm_v128_store(c, c20); wasm_v128_store(c + 4, c21); c += n;
        wasm_v128_store(c, c30); wasm_v128_store(c + 4, c31);
      }
    }
  }
  return GC[(n / 2) * n + n / 3];
}
#else
EXPORT(gemm_run) float gemm_run(int reps) {
  const int n = GN;
  for (int r = 0; r < reps; r++) {
    BARRIER();
    for (int i = 0; i < n; i += 4) {
      const float *a0 = GA + (i + 0) * n;
      const float *a1 = GA + (i + 1) * n;
      const float *a2 = GA + (i + 2) * n;
      const float *a3 = GA + (i + 3) * n;
      for (int j = 0; j < n; j += 4) {
        float c00 = 0, c01 = 0, c02 = 0, c03 = 0, c10 = 0, c11 = 0, c12 = 0, c13 = 0;
        float c20 = 0, c21 = 0, c22 = 0, c23 = 0, c30 = 0, c31 = 0, c32 = 0, c33 = 0;
        const float *b = GB + j;
        for (int k = 0; k < n; k++) {
          const float b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3];
          b += n;
          const float x0 = a0[k], x1 = a1[k], x2 = a2[k], x3 = a3[k];
          c00 += x0 * b0; c01 += x0 * b1; c02 += x0 * b2; c03 += x0 * b3;
          c10 += x1 * b0; c11 += x1 * b1; c12 += x1 * b2; c13 += x1 * b3;
          c20 += x2 * b0; c21 += x2 * b1; c22 += x2 * b2; c23 += x2 * b3;
          c30 += x3 * b0; c31 += x3 * b1; c32 += x3 * b2; c33 += x3 * b3;
        }
        float *c = GC + i * n + j;
        c[0] = c00; c[1] = c01; c[2] = c02; c[3] = c03; c += n;
        c[0] = c10; c[1] = c11; c[2] = c12; c[3] = c13; c += n;
        c[0] = c20; c[1] = c21; c[2] = c22; c[3] = c23; c += n;
        c[0] = c30; c[1] = c31; c[2] = c32; c[3] = c33;
      }
    }
  }
  return GC[(n / 2) * n + n / 3];
}
#endif

// ------------------------------------------------------- int8 dot product
// X is signed int8 in [-64, 63]; Y is int8 in [0, 127] so that the relaxed
// i8 x i7 dot instruction gives the same, deterministic answer on all CPUs.
static int8_t *DX, *DY;
static int DL;

EXPORT(dot8_init) int dot8_init(int len) {
  if (len < 64 || (len & 63)) return 0;
  heap_reset();
  DX = (int8_t *)alloc((uint32_t)len);
  DY = (int8_t *)alloc((uint32_t)len);
  if (!DX || !DY) return 0;
  DL = len;
  rng = 0xCAFEBABEu;
  for (int i = 0; i < len; i++) {
    DX[i] = (int8_t)((int)(next_u32() & 127u) - 64);
    DY[i] = (int8_t)(next_u32() & 127u);
  }
  return 1;
}

// Ops of one dot8_run(1) call: one multiply + one add per element
EXPORT(dot8_ops) double dot8_ops(void) { return 2.0 * (double)DL; }

#if defined(__wasm_simd128__)
EXPORT(dot8_run) int32_t dot8_run(int reps) {
  int32_t total = 0;
  for (int r = 0; r < reps; r++) {
    BARRIER();
    v128_t acc0 = wasm_i32x4_splat(0), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    for (int i = 0; i < DL; i += 32) {
      const v128_t x0 = wasm_v128_load(DX + i), y0 = wasm_v128_load(DY + i);
      const v128_t x1 = wasm_v128_load(DX + i + 16), y1 = wasm_v128_load(DY + i + 16);
#if defined(__wasm_relaxed_simd__)
      acc0 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x0, y0, acc0);
      acc1 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x1, y1, acc1);
#else
      acc0 = wasm_i32x4_add(acc0, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(x0), wasm_i16x8_extend_low_i8x16(y0)));
      acc1 = wasm_i32x4_add(acc1, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(x0), wasm_i16x8_extend_high_i8x16(y0)));
      acc2 = wasm_i32x4_add(acc2, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(x1), wasm_i16x8_extend_low_i8x16(y1)));
      acc3 = wasm_i32x4_add(acc3, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(x1), wasm_i16x8_extend_high_i8x16(y1)));
#endif
    }
    const v128_t s = wasm_i32x4_add(wasm_i32x4_add(acc0, acc1), wasm_i32x4_add(acc2, acc3));
    total += wasm_i32x4_extract_lane(s, 0) + wasm_i32x4_extract_lane(s, 1) +
             wasm_i32x4_extract_lane(s, 2) + wasm_i32x4_extract_lane(s, 3);
  }
  return total;
}
#else
EXPORT(dot8_run) int32_t dot8_run(int reps) {
  int32_t total = 0;
  for (int r = 0; r < reps; r++) {
    BARRIER();
    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int i = 0; i < DL; i += 4) {
      a0 += (int32_t)DX[i] * DY[i];
      a1 += (int32_t)DX[i + 1] * DY[i + 1];
      a2 += (int32_t)DX[i + 2] * DY[i + 2];
      a3 += (int32_t)DX[i + 3] * DY[i + 3];
    }
    total += a0 + a1 + a2 + a3;
  }
  return total;
}
#endif

// ------------------------------------------------------ memory bandwidth
static uint8_t *BS, *BD;
static uint32_t BBYTES;

EXPORT(bw_init) int bw_init(uint32_t bytes) {
  if (bytes < 4096 || (bytes & 255)) return 0;
  heap_reset();
  BS = (uint8_t *)alloc(bytes);
  BD = (uint8_t *)alloc(bytes);
  if (!BS || !BD) return 0;
  BBYTES = bytes;
  uint32_t *s = (uint32_t *)BS, *d = (uint32_t *)BD;
  for (uint32_t i = 0; i < bytes / 4; i++) { s[i] = i * 2654435761u; d[i] = 0; }
  return 1;
}

EXPORT(bw_bytes) double bw_bytes(void) { return (double)BBYTES; }

// Streaming read of the whole source buffer; returns a checksum.
EXPORT(bw_read) uint32_t bw_read(int reps) {
  uint32_t total = 0;
  for (int r = 0; r < reps; r++) {
    BARRIER();
#if defined(__wasm_simd128__)
    v128_t a0 = wasm_i32x4_splat(0), a1 = a0, a2 = a0, a3 = a0;
    for (uint32_t i = 0; i < BBYTES; i += 64) {
      a0 = wasm_i32x4_add(a0, wasm_v128_load(BS + i));
      a1 = wasm_i32x4_add(a1, wasm_v128_load(BS + i + 16));
      a2 = wasm_i32x4_add(a2, wasm_v128_load(BS + i + 32));
      a3 = wasm_i32x4_add(a3, wasm_v128_load(BS + i + 48));
    }
    const v128_t s = wasm_i32x4_add(wasm_i32x4_add(a0, a1), wasm_i32x4_add(a2, a3));
    total += (uint32_t)(wasm_i32x4_extract_lane(s, 0) ^ wasm_i32x4_extract_lane(s, 3));
#else
    const uint32_t *p = (const uint32_t *)BS;
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (uint32_t i = 0; i < BBYTES / 4; i += 4) {
      a0 += p[i]; a1 += p[i + 1]; a2 += p[i + 2]; a3 += p[i + 3];
    }
    total += a0 ^ a1 ^ a2 ^ a3;
#endif
  }
  return total;
}

// Copy source to destination (memory.copy when bulk memory is available).
EXPORT(bw_copy) uint32_t bw_copy(int reps) {
  for (int r = 0; r < reps; r++) {
    BARRIER();
#if defined(__wasm_bulk_memory__)
    __builtin_memcpy(BD, BS, BBYTES);
#else
    const uint32_t *s = (const uint32_t *)BS;
    uint32_t *d = (uint32_t *)BD;
    for (uint32_t i = 0; i < BBYTES / 4; i += 4) {
      d[i] = s[i]; d[i + 1] = s[i + 1]; d[i + 2] = s[i + 2]; d[i + 3] = s[i + 3];
    }
#endif
  }
  return BD[BBYTES / 2];
}
