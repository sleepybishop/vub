#include "vub_math.h"
#include <float.h>
#include <math.h>
#include <pthread.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) ||             \
    defined(_M_IX86)
#define VUB_ARCH_X86 1
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64) || defined(__ARM_NEON)
#define VUB_ARCH_ARM 1
#include <arm_neon.h>
#endif

/* check whether float SIMD accumulation stays free of underflow and overflow */
static int float_accumulation_safe(double magnitude, int dim) {
  return magnitude >= (double)FLT_MIN * (dim > 0 ? dim : 1) * 8.0 &&
         magnitude <= (double)FLT_MAX / 8.0;
}

/* check squared distance in double so sqrtf cannot hide float underflow */
static int float_distance_safe(float distance, int dim) {
  return isfinite(distance) && (double)distance * (double)distance >=
                                   (double)FLT_MIN * (dim > 0 ? dim : 1) * 8.0;
}

static float clamp_finite_float(double value) {
  if (value > (double)FLT_MAX)
    return FLT_MAX;
  if (value < -(double)FLT_MAX)
    return -FLT_MAX;
  return (float)value;
}

static float bounded_cosine(double dot, double norm_a, double norm_b) {
  if (norm_a == 0.0 || norm_b == 0.0) {
    return 0.0f;
  }
  double score = dot / (norm_a * norm_b);
  if (score > 1.0)
    score = 1.0;
  if (score < -1.0)
    score = -1.0;
  return (float)score;
}

static float finish_cosine(const float *a, const float *b, int dim, float dot,
                           float squared_a, float squared_b) {
  double norm_a, norm_b;
  if (float_accumulation_safe(squared_a, dim) &&
      float_accumulation_safe(squared_b, dim) && isfinite(dot)) {
    norm_a = sqrt((double)squared_a);
    norm_b = sqrt((double)squared_b);
    if (float_accumulation_safe(norm_a * norm_b, dim)) {
      return bounded_cosine(dot, norm_a, norm_b);
    }
  }
  double wide_dot = 0.0, wide_a = 0.0, wide_b = 0.0;
  int i;
  for (i = 0; i < dim; i++) {
    wide_dot += (double)a[i] * b[i];
    wide_a += (double)a[i] * a[i];
    wide_b += (double)b[i] * b[i];
  }
  return bounded_cosine(wide_dot, sqrt(wide_a), sqrt(wide_b));
}

/* scalar reference kernels */
static float compute_dot_product_ref(const float *a, const float *b, int dim) {
  float dot = 0.0f;
  int i;
  for (i = 0; i < dim; i++) {
    dot += a[i] * b[i];
  }
  return dot;
}

static float compute_euclidean_distance_ref(const float *a, const float *b,
                                            int dim) {
  float sum = 0.0f;
  int i;
  for (i = 0; i < dim; i++) {
    float diff = a[i] - b[i];
    sum += diff * diff;
  }
  return sqrtf(sum);
}

static float compute_cosine_similarity_ref(const float *a, const float *b,
                                           int dim) {
  float dot = compute_dot_product_ref(a, b, dim);
  float squared_a = compute_dot_product_ref(a, a, dim);
  float squared_b = compute_dot_product_ref(b, b, dim);
  return finish_cosine(a, b, dim, dot, squared_a, squared_b);
}

static float compute_sq8_raw_dot_ref(const float *a, const int8_t *q, int dim) {
  float dot = 0.0f;
  int i;
  for (i = 0; i < dim; i++) {
    dot += a[i] * (float)q[i];
  }
  return dot;
}

static float compute_sq8_euclidean_distance_ref(const float *a, const int8_t *q,
                                                int dim, float scale) {
  float sum = 0.0f;
  int i;
  for (i = 0; i < dim; i++) {
    float diff = a[i] - (float)q[i] * scale;
    sum += diff * diff;
  }
  return sqrtf(sum);
}

/* AVX2 and AVX-512 kernels */
#if defined(VUB_ARCH_X86)
__attribute__((target("avx2,fma"))) static inline float hsum256_ps(__m256 v) {
  __m128 low = _mm256_castps256_ps128(v);
  __m128 high = _mm256_extractf128_ps(v, 1);
  __m128 sum128 = _mm_add_ps(low, high);
  __m128 shuf = _mm_movehdup_ps(sum128);
  __m128 sums = _mm_add_ps(sum128, shuf);
  shuf = _mm_movehl_ps(shuf, sums);
  sums = _mm_add_ss(sums, shuf);
  return _mm_cvtss_f32(sums);
}

__attribute__((target("avx2,fma"))) static float
compute_dot_product_avx2(const float *a, const float *b, int dim) {
  __m256 s0 = _mm256_setzero_ps();
  __m256 s1 = _mm256_setzero_ps();
  __m256 s2 = _mm256_setzero_ps();
  __m256 s3 = _mm256_setzero_ps();
  int i = 0;
  for (; i <= dim - 32; i += 32) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i]), _mm256_loadu_ps(&b[i]), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i + 8]), _mm256_loadu_ps(&b[i + 8]),
                         s1);
    s2 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i + 16]),
                         _mm256_loadu_ps(&b[i + 16]), s2);
    s3 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i + 24]),
                         _mm256_loadu_ps(&b[i + 24]), s3);
  }
  s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
  for (; i <= dim - 8; i += 8) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i]), _mm256_loadu_ps(&b[i]), s0);
  }
  float dot = hsum256_ps(s0);
  for (; i < dim; i++) {
    dot += a[i] * b[i];
  }
  return dot;
}

__attribute__((target("avx2,fma"))) static float
compute_euclidean_distance_avx2(const float *a, const float *b, int dim) {
  __m256 s0 = _mm256_setzero_ps();
  __m256 s1 = _mm256_setzero_ps();
  __m256 s2 = _mm256_setzero_ps();
  __m256 s3 = _mm256_setzero_ps();
  int i = 0;
  for (; i <= dim - 32; i += 32) {
    __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(&a[i]), _mm256_loadu_ps(&b[i]));
    __m256 d1 =
        _mm256_sub_ps(_mm256_loadu_ps(&a[i + 8]), _mm256_loadu_ps(&b[i + 8]));
    __m256 d2 =
        _mm256_sub_ps(_mm256_loadu_ps(&a[i + 16]), _mm256_loadu_ps(&b[i + 16]));
    __m256 d3 =
        _mm256_sub_ps(_mm256_loadu_ps(&a[i + 24]), _mm256_loadu_ps(&b[i + 24]));
    s0 = _mm256_fmadd_ps(d0, d0, s0);
    s1 = _mm256_fmadd_ps(d1, d1, s1);
    s2 = _mm256_fmadd_ps(d2, d2, s2);
    s3 = _mm256_fmadd_ps(d3, d3, s3);
  }
  s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
  for (; i <= dim - 8; i += 8) {
    __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(&a[i]), _mm256_loadu_ps(&b[i]));
    s0 = _mm256_fmadd_ps(d0, d0, s0);
  }
  float dist_sq = hsum256_ps(s0);
  for (; i < dim; i++) {
    float diff = a[i] - b[i];
    dist_sq += diff * diff;
  }
  return sqrtf(dist_sq);
}

__attribute__((target("avx2,fma"))) static float
compute_cosine_similarity_avx2(const float *a, const float *b, int dim) {
  __m256 dot0 = _mm256_setzero_ps();
  __m256 dot1 = _mm256_setzero_ps();
  __m256 na0 = _mm256_setzero_ps();
  __m256 na1 = _mm256_setzero_ps();
  __m256 nb0 = _mm256_setzero_ps();
  __m256 nb1 = _mm256_setzero_ps();
  int i = 0;
  for (; i <= dim - 16; i += 16) {
    __m256 va0 = _mm256_loadu_ps(&a[i]);
    __m256 vb0 = _mm256_loadu_ps(&b[i]);
    __m256 va1 = _mm256_loadu_ps(&a[i + 8]);
    __m256 vb1 = _mm256_loadu_ps(&b[i + 8]);
    dot0 = _mm256_fmadd_ps(va0, vb0, dot0);
    dot1 = _mm256_fmadd_ps(va1, vb1, dot1);
    na0 = _mm256_fmadd_ps(va0, va0, na0);
    na1 = _mm256_fmadd_ps(va1, va1, na1);
    nb0 = _mm256_fmadd_ps(vb0, vb0, nb0);
    nb1 = _mm256_fmadd_ps(vb1, vb1, nb1);
  }
  dot0 = _mm256_add_ps(dot0, dot1);
  na0 = _mm256_add_ps(na0, na1);
  nb0 = _mm256_add_ps(nb0, nb1);
  for (; i <= dim - 8; i += 8) {
    __m256 va = _mm256_loadu_ps(&a[i]);
    __m256 vb = _mm256_loadu_ps(&b[i]);
    dot0 = _mm256_fmadd_ps(va, vb, dot0);
    na0 = _mm256_fmadd_ps(va, va, na0);
    nb0 = _mm256_fmadd_ps(vb, vb, nb0);
  }
  float dot = hsum256_ps(dot0);
  float norm_a = hsum256_ps(na0);
  float norm_b = hsum256_ps(nb0);
  for (; i < dim; i++) {
    dot += a[i] * b[i];
    norm_a += a[i] * a[i];
    norm_b += b[i] * b[i];
  }
  return finish_cosine(a, b, dim, dot, norm_a, norm_b);
}

__attribute__((target("avx2,fma"))) static float
compute_sq8_raw_dot_avx2(const float *a, const int8_t *q, int dim) {
  __m256 s0 = _mm256_setzero_ps();
  __m256 s1 = _mm256_setzero_ps();
  __m256 s2 = _mm256_setzero_ps();
  __m256 s3 = _mm256_setzero_ps();
  int i = 0;
  for (; i <= dim - 32; i += 32) {
    __m256 q0 = _mm256_cvtepi32_ps(
        _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)&q[i])));
    __m256 q1 = _mm256_cvtepi32_ps(
        _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)&q[i + 8])));
    __m256 q2 = _mm256_cvtepi32_ps(
        _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)&q[i + 16])));
    __m256 q3 = _mm256_cvtepi32_ps(
        _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)&q[i + 24])));
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i]), q0, s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i + 8]), q1, s1);
    s2 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i + 16]), q2, s2);
    s3 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i + 24]), q3, s3);
  }
  s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
  for (; i <= dim - 8; i += 8) {
    __m256 q0 = _mm256_cvtepi32_ps(
        _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)&q[i])));
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i]), q0, s0);
  }
  float dot = hsum256_ps(s0);
  for (; i < dim; i++) {
    dot += a[i] * (float)q[i];
  }
  return dot;
}

__attribute__((target("avx2,fma"))) static float
compute_sq8_euclidean_distance_avx2(const float *a, const int8_t *q, int dim,
                                    float scale) {
  __m256 vscale = _mm256_set1_ps(scale);
  __m256 s0 = _mm256_setzero_ps();
  __m256 s1 = _mm256_setzero_ps();
  __m256 s2 = _mm256_setzero_ps();
  __m256 s3 = _mm256_setzero_ps();
  int i = 0;
  for (; i <= dim - 32; i += 32) {
    __m256 q0 = _mm256_cvtepi32_ps(
        _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)&q[i])));
    __m256 q1 = _mm256_cvtepi32_ps(
        _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)&q[i + 8])));
    __m256 q2 = _mm256_cvtepi32_ps(
        _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)&q[i + 16])));
    __m256 q3 = _mm256_cvtepi32_ps(
        _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)&q[i + 24])));
    __m256 d0 = _mm256_fnmadd_ps(q0, vscale, _mm256_loadu_ps(&a[i]));
    __m256 d1 = _mm256_fnmadd_ps(q1, vscale, _mm256_loadu_ps(&a[i + 8]));
    __m256 d2 = _mm256_fnmadd_ps(q2, vscale, _mm256_loadu_ps(&a[i + 16]));
    __m256 d3 = _mm256_fnmadd_ps(q3, vscale, _mm256_loadu_ps(&a[i + 24]));
    s0 = _mm256_fmadd_ps(d0, d0, s0);
    s1 = _mm256_fmadd_ps(d1, d1, s1);
    s2 = _mm256_fmadd_ps(d2, d2, s2);
    s3 = _mm256_fmadd_ps(d3, d3, s3);
  }
  s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
  for (; i <= dim - 8; i += 8) {
    __m256 q0 = _mm256_cvtepi32_ps(
        _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)&q[i])));
    __m256 d0 = _mm256_fnmadd_ps(q0, vscale, _mm256_loadu_ps(&a[i]));
    s0 = _mm256_fmadd_ps(d0, d0, s0);
  }
  float dist_sq = hsum256_ps(s0);
  for (; i < dim; i++) {
    float diff = a[i] - (float)q[i] * scale;
    dist_sq += diff * diff;
  }
  return sqrtf(dist_sq);
}

__attribute__((target("avx512f"))) static float
compute_dot_product_avx512(const float *a, const float *b, int dim) {
  __m512 s0 = _mm512_setzero_ps();
  __m512 s1 = _mm512_setzero_ps();
  __m512 s2 = _mm512_setzero_ps();
  __m512 s3 = _mm512_setzero_ps();
  int i = 0;
  for (; i <= dim - 64; i += 64) {
    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(&a[i]), _mm512_loadu_ps(&b[i]), s0);
    s1 = _mm512_fmadd_ps(_mm512_loadu_ps(&a[i + 16]),
                         _mm512_loadu_ps(&b[i + 16]), s1);
    s2 = _mm512_fmadd_ps(_mm512_loadu_ps(&a[i + 32]),
                         _mm512_loadu_ps(&b[i + 32]), s2);
    s3 = _mm512_fmadd_ps(_mm512_loadu_ps(&a[i + 48]),
                         _mm512_loadu_ps(&b[i + 48]), s3);
  }
  s0 = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
  for (; i <= dim - 16; i += 16) {
    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(&a[i]), _mm512_loadu_ps(&b[i]), s0);
  }
  float dot = _mm512_reduce_add_ps(s0);
  for (; i < dim; i++) {
    dot += a[i] * b[i];
  }
  return dot;
}

__attribute__((target("avx512f"))) static float
compute_euclidean_distance_avx512(const float *a, const float *b, int dim) {
  __m512 s0 = _mm512_setzero_ps();
  __m512 s1 = _mm512_setzero_ps();
  __m512 s2 = _mm512_setzero_ps();
  __m512 s3 = _mm512_setzero_ps();
  int i = 0;
  for (; i <= dim - 64; i += 64) {
    __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(&a[i]), _mm512_loadu_ps(&b[i]));
    __m512 d1 =
        _mm512_sub_ps(_mm512_loadu_ps(&a[i + 16]), _mm512_loadu_ps(&b[i + 16]));
    __m512 d2 =
        _mm512_sub_ps(_mm512_loadu_ps(&a[i + 32]), _mm512_loadu_ps(&b[i + 32]));
    __m512 d3 =
        _mm512_sub_ps(_mm512_loadu_ps(&a[i + 48]), _mm512_loadu_ps(&b[i + 48]));
    s0 = _mm512_fmadd_ps(d0, d0, s0);
    s1 = _mm512_fmadd_ps(d1, d1, s1);
    s2 = _mm512_fmadd_ps(d2, d2, s2);
    s3 = _mm512_fmadd_ps(d3, d3, s3);
  }
  s0 = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
  for (; i <= dim - 16; i += 16) {
    __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(&a[i]), _mm512_loadu_ps(&b[i]));
    s0 = _mm512_fmadd_ps(d0, d0, s0);
  }
  float dist_sq = _mm512_reduce_add_ps(s0);
  for (; i < dim; i++) {
    float diff = a[i] - b[i];
    dist_sq += diff * diff;
  }
  return sqrtf(dist_sq);
}

__attribute__((target("avx512f"))) static float
compute_cosine_similarity_avx512(const float *a, const float *b, int dim) {
  __m512 dot0 = _mm512_setzero_ps();
  __m512 dot1 = _mm512_setzero_ps();
  __m512 na0 = _mm512_setzero_ps();
  __m512 na1 = _mm512_setzero_ps();
  __m512 nb0 = _mm512_setzero_ps();
  __m512 nb1 = _mm512_setzero_ps();
  int i = 0;
  for (; i <= dim - 32; i += 32) {
    __m512 va0 = _mm512_loadu_ps(&a[i]);
    __m512 vb0 = _mm512_loadu_ps(&b[i]);
    __m512 va1 = _mm512_loadu_ps(&a[i + 16]);
    __m512 vb1 = _mm512_loadu_ps(&b[i + 16]);
    dot0 = _mm512_fmadd_ps(va0, vb0, dot0);
    dot1 = _mm512_fmadd_ps(va1, vb1, dot1);
    na0 = _mm512_fmadd_ps(va0, va0, na0);
    na1 = _mm512_fmadd_ps(va1, va1, na1);
    nb0 = _mm512_fmadd_ps(vb0, vb0, nb0);
    nb1 = _mm512_fmadd_ps(vb1, vb1, nb1);
  }
  dot0 = _mm512_add_ps(dot0, dot1);
  na0 = _mm512_add_ps(na0, na1);
  nb0 = _mm512_add_ps(nb0, nb1);
  for (; i <= dim - 16; i += 16) {
    __m512 va = _mm512_loadu_ps(&a[i]);
    __m512 vb = _mm512_loadu_ps(&b[i]);
    dot0 = _mm512_fmadd_ps(va, vb, dot0);
    na0 = _mm512_fmadd_ps(va, va, na0);
    nb0 = _mm512_fmadd_ps(vb, vb, nb0);
  }
  float dot = _mm512_reduce_add_ps(dot0);
  float norm_a = _mm512_reduce_add_ps(na0);
  float norm_b = _mm512_reduce_add_ps(nb0);
  for (; i < dim; i++) {
    dot += a[i] * b[i];
    norm_a += a[i] * a[i];
    norm_b += b[i] * b[i];
  }
  return finish_cosine(a, b, dim, dot, norm_a, norm_b);
}

__attribute__((target("avx512f"))) static float
compute_sq8_raw_dot_avx512(const float *a, const int8_t *q, int dim) {
  __m512 s0 = _mm512_setzero_ps();
  __m512 s1 = _mm512_setzero_ps();
  __m512 s2 = _mm512_setzero_ps();
  __m512 s3 = _mm512_setzero_ps();
  int i = 0;
  for (; i <= dim - 64; i += 64) {
    __m512 q0 = _mm512_cvtepi32_ps(
        _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)&q[i])));
    __m512 q1 = _mm512_cvtepi32_ps(
        _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)&q[i + 16])));
    __m512 q2 = _mm512_cvtepi32_ps(
        _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)&q[i + 32])));
    __m512 q3 = _mm512_cvtepi32_ps(
        _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)&q[i + 48])));
    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(&a[i]), q0, s0);
    s1 = _mm512_fmadd_ps(_mm512_loadu_ps(&a[i + 16]), q1, s1);
    s2 = _mm512_fmadd_ps(_mm512_loadu_ps(&a[i + 32]), q2, s2);
    s3 = _mm512_fmadd_ps(_mm512_loadu_ps(&a[i + 48]), q3, s3);
  }
  s0 = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
  for (; i <= dim - 16; i += 16) {
    __m512 q0 = _mm512_cvtepi32_ps(
        _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)&q[i])));
    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(&a[i]), q0, s0);
  }
  float dot = _mm512_reduce_add_ps(s0);
  for (; i < dim; i++) {
    dot += a[i] * (float)q[i];
  }
  return dot;
}

__attribute__((target("avx512f"))) static float
compute_sq8_euclidean_distance_avx512(const float *a, const int8_t *q, int dim,
                                      float scale) {
  __m512 vscale = _mm512_set1_ps(scale);
  __m512 s0 = _mm512_setzero_ps();
  __m512 s1 = _mm512_setzero_ps();
  __m512 s2 = _mm512_setzero_ps();
  __m512 s3 = _mm512_setzero_ps();
  int i = 0;
  for (; i <= dim - 64; i += 64) {
    __m512 q0 = _mm512_cvtepi32_ps(
        _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)&q[i])));
    __m512 q1 = _mm512_cvtepi32_ps(
        _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)&q[i + 16])));
    __m512 q2 = _mm512_cvtepi32_ps(
        _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)&q[i + 32])));
    __m512 q3 = _mm512_cvtepi32_ps(
        _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)&q[i + 48])));
    __m512 d0 = _mm512_fnmadd_ps(q0, vscale, _mm512_loadu_ps(&a[i]));
    __m512 d1 = _mm512_fnmadd_ps(q1, vscale, _mm512_loadu_ps(&a[i + 16]));
    __m512 d2 = _mm512_fnmadd_ps(q2, vscale, _mm512_loadu_ps(&a[i + 32]));
    __m512 d3 = _mm512_fnmadd_ps(q3, vscale, _mm512_loadu_ps(&a[i + 48]));
    s0 = _mm512_fmadd_ps(d0, d0, s0);
    s1 = _mm512_fmadd_ps(d1, d1, s1);
    s2 = _mm512_fmadd_ps(d2, d2, s2);
    s3 = _mm512_fmadd_ps(d3, d3, s3);
  }
  s0 = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
  for (; i <= dim - 16; i += 16) {
    __m512 q0 = _mm512_cvtepi32_ps(
        _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)&q[i])));
    __m512 d0 = _mm512_fnmadd_ps(q0, vscale, _mm512_loadu_ps(&a[i]));
    s0 = _mm512_fmadd_ps(d0, d0, s0);
  }
  float dist_sq = _mm512_reduce_add_ps(s0);
  for (; i < dim; i++) {
    float diff = a[i] - (float)q[i] * scale;
    dist_sq += diff * diff;
  }
  return sqrtf(dist_sq);
}
#endif

/* ARM NEON kernels */
#if defined(VUB_ARCH_ARM)
static inline float hsum_neon_f32(float32x4_t v) {
  float32x2_t pair = vadd_f32(vget_low_f32(v), vget_high_f32(v));
  return vget_lane_f32(vpadd_f32(pair, pair), 0);
}

static float compute_dot_product_neon(const float *a, const float *b, int dim) {
  float32x4_t s0 = vdupq_n_f32(0.0f);
  float32x4_t s1 = vdupq_n_f32(0.0f);
  float32x4_t s2 = vdupq_n_f32(0.0f);
  float32x4_t s3 = vdupq_n_f32(0.0f);
  int i = 0;
  for (; i <= dim - 16; i += 16) {
    s0 = vmlaq_f32(s0, vld1q_f32(&a[i]), vld1q_f32(&b[i]));
    s1 = vmlaq_f32(s1, vld1q_f32(&a[i + 4]), vld1q_f32(&b[i + 4]));
    s2 = vmlaq_f32(s2, vld1q_f32(&a[i + 8]), vld1q_f32(&b[i + 8]));
    s3 = vmlaq_f32(s3, vld1q_f32(&a[i + 12]), vld1q_f32(&b[i + 12]));
  }
  s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
  for (; i <= dim - 4; i += 4) {
    s0 = vmlaq_f32(s0, vld1q_f32(&a[i]), vld1q_f32(&b[i]));
  }
  float dot = hsum_neon_f32(s0);
  for (; i < dim; i++) {
    dot += a[i] * b[i];
  }
  return dot;
}

static float compute_euclidean_distance_neon(const float *a, const float *b,
                                             int dim) {
  float32x4_t s0 = vdupq_n_f32(0.0f);
  float32x4_t s1 = vdupq_n_f32(0.0f);
  float32x4_t s2 = vdupq_n_f32(0.0f);
  float32x4_t s3 = vdupq_n_f32(0.0f);
  int i = 0;
  for (; i <= dim - 16; i += 16) {
    float32x4_t d0 = vsubq_f32(vld1q_f32(&a[i]), vld1q_f32(&b[i]));
    float32x4_t d1 = vsubq_f32(vld1q_f32(&a[i + 4]), vld1q_f32(&b[i + 4]));
    float32x4_t d2 = vsubq_f32(vld1q_f32(&a[i + 8]), vld1q_f32(&b[i + 8]));
    float32x4_t d3 = vsubq_f32(vld1q_f32(&a[i + 12]), vld1q_f32(&b[i + 12]));
    s0 = vmlaq_f32(s0, d0, d0);
    s1 = vmlaq_f32(s1, d1, d1);
    s2 = vmlaq_f32(s2, d2, d2);
    s3 = vmlaq_f32(s3, d3, d3);
  }
  s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
  for (; i <= dim - 4; i += 4) {
    float32x4_t d0 = vsubq_f32(vld1q_f32(&a[i]), vld1q_f32(&b[i]));
    s0 = vmlaq_f32(s0, d0, d0);
  }
  float dist_sq = hsum_neon_f32(s0);
  for (; i < dim; i++) {
    float diff = a[i] - b[i];
    dist_sq += diff * diff;
  }
  return sqrtf(dist_sq);
}

static float compute_cosine_similarity_neon(const float *a, const float *b,
                                            int dim) {
  float32x4_t dot0 = vdupq_n_f32(0.0f);
  float32x4_t dot1 = vdupq_n_f32(0.0f);
  float32x4_t na0 = vdupq_n_f32(0.0f);
  float32x4_t na1 = vdupq_n_f32(0.0f);
  float32x4_t nb0 = vdupq_n_f32(0.0f);
  float32x4_t nb1 = vdupq_n_f32(0.0f);
  int i = 0;
  for (; i <= dim - 8; i += 8) {
    float32x4_t va0 = vld1q_f32(&a[i]);
    float32x4_t vb0 = vld1q_f32(&b[i]);
    float32x4_t va1 = vld1q_f32(&a[i + 4]);
    float32x4_t vb1 = vld1q_f32(&b[i + 4]);
    dot0 = vmlaq_f32(dot0, va0, vb0);
    dot1 = vmlaq_f32(dot1, va1, vb1);
    na0 = vmlaq_f32(na0, va0, va0);
    na1 = vmlaq_f32(na1, va1, va1);
    nb0 = vmlaq_f32(nb0, vb0, vb0);
    nb1 = vmlaq_f32(nb1, vb1, vb1);
  }
  dot0 = vaddq_f32(dot0, dot1);
  na0 = vaddq_f32(na0, na1);
  nb0 = vaddq_f32(nb0, nb1);
  for (; i <= dim - 4; i += 4) {
    float32x4_t va = vld1q_f32(&a[i]);
    float32x4_t vb = vld1q_f32(&b[i]);
    dot0 = vmlaq_f32(dot0, va, vb);
    na0 = vmlaq_f32(na0, va, va);
    nb0 = vmlaq_f32(nb0, vb, vb);
  }
  float dot = hsum_neon_f32(dot0);
  float norm_a = hsum_neon_f32(na0);
  float norm_b = hsum_neon_f32(nb0);
  for (; i < dim; i++) {
    dot += a[i] * b[i];
    norm_a += a[i] * a[i];
    norm_b += b[i] * b[i];
  }
  return finish_cosine(a, b, dim, dot, norm_a, norm_b);
}

static float compute_sq8_raw_dot_neon(const float *a, const int8_t *q,
                                      int dim) {
  float32x4_t s0 = vdupq_n_f32(0.0f);
  float32x4_t s1 = vdupq_n_f32(0.0f);
  int i = 0;
  for (; i <= dim - 8; i += 8) {
    int8x8_t q8 = vld1_s8(&q[i]);
    int16x8_t q16 = vmovl_s8(q8);
    float32x4_t qf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
    float32x4_t qf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
    s0 = vmlaq_f32(s0, vld1q_f32(&a[i]), qf0);
    s1 = vmlaq_f32(s1, vld1q_f32(&a[i + 4]), qf1);
  }
  float dot = hsum_neon_f32(vaddq_f32(s0, s1));
  for (; i < dim; i++) {
    dot += a[i] * (float)q[i];
  }
  return dot;
}

static float compute_sq8_euclidean_distance_neon(const float *a,
                                                 const int8_t *q, int dim,
                                                 float scale) {
  float32x4_t vscale = vdupq_n_f32(scale);
  float32x4_t s0 = vdupq_n_f32(0.0f);
  float32x4_t s1 = vdupq_n_f32(0.0f);
  int i = 0;
  for (; i <= dim - 8; i += 8) {
    int8x8_t q8 = vld1_s8(&q[i]);
    int16x8_t q16 = vmovl_s8(q8);
    float32x4_t qf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
    float32x4_t qf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
    float32x4_t d0 = vmlsq_f32(vld1q_f32(&a[i]), qf0, vscale);
    float32x4_t d1 = vmlsq_f32(vld1q_f32(&a[i + 4]), qf1, vscale);
    s0 = vmlaq_f32(s0, d0, d0);
    s1 = vmlaq_f32(s1, d1, d1);
  }
  float dist_sq = hsum_neon_f32(vaddq_f32(s0, s1));
  for (; i < dim; i++) {
    float diff = a[i] - (float)q[i] * scale;
    dist_sq += diff * diff;
  }
  return sqrtf(dist_sq);
}
#endif

/* SIMD dispatch function pointers */
static float (*fn_compute_dot_product)(const float *, const float *,
                                       int) = compute_dot_product_ref;
static float (*fn_compute_euclidean_distance)(
    const float *, const float *, int) = compute_euclidean_distance_ref;
static float (*fn_compute_cosine_similarity)(
    const float *, const float *, int) = compute_cosine_similarity_ref;
static float (*fn_compute_sq8_raw_dot)(const float *, const int8_t *,
                                       int) = compute_sq8_raw_dot_ref;
static float (*fn_compute_sq8_euclidean_distance)(const float *, const int8_t *,
                                                  int, float) =
    compute_sq8_euclidean_distance_ref;

static pthread_once_t math_once = PTHREAD_ONCE_INIT;
static unsigned int math_initialized;

static void initialize_math_dispatch(void) {
#if defined(VUB_ARCH_X86)
  if (__builtin_cpu_supports("avx512f")) {
    fn_compute_dot_product = compute_dot_product_avx512;
    fn_compute_euclidean_distance = compute_euclidean_distance_avx512;
    fn_compute_cosine_similarity = compute_cosine_similarity_avx512;
    fn_compute_sq8_raw_dot = compute_sq8_raw_dot_avx512;
    fn_compute_sq8_euclidean_distance = compute_sq8_euclidean_distance_avx512;
  } else if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
    fn_compute_dot_product = compute_dot_product_avx2;
    fn_compute_euclidean_distance = compute_euclidean_distance_avx2;
    fn_compute_cosine_similarity = compute_cosine_similarity_avx2;
    fn_compute_sq8_raw_dot = compute_sq8_raw_dot_avx2;
    fn_compute_sq8_euclidean_distance = compute_sq8_euclidean_distance_avx2;
  }
#elif defined(VUB_ARCH_ARM)
  fn_compute_dot_product = compute_dot_product_neon;
  fn_compute_euclidean_distance = compute_euclidean_distance_neon;
  fn_compute_cosine_similarity = compute_cosine_similarity_neon;
  fn_compute_sq8_raw_dot = compute_sq8_raw_dot_neon;
  fn_compute_sq8_euclidean_distance = compute_sq8_euclidean_distance_neon;
#endif
  __atomic_store_n(&math_initialized, 1U, __ATOMIC_RELEASE);
}

static inline void ensure_math_dispatch(void) {
  if (!__atomic_load_n(&math_initialized, __ATOMIC_ACQUIRE)) {
    pthread_once(&math_once, initialize_math_dispatch);
  }
}

void vub_math_init(void) { ensure_math_dispatch(); }

float vub_compute_dot_product(const float *a, const float *b, int dim) {
  if (dim <= 0)
    return 0.0f;
  ensure_math_dispatch();
  float dot = fn_compute_dot_product(a, b, dim);
  if (isfinite(dot)) {
    return dot;
  }
  double wide_dot = 0.0;
  int i;
  for (i = 0; i < dim; i++) {
    wide_dot += (double)a[i] * (double)b[i];
  }
  return clamp_finite_float(wide_dot);
}

float vub_compute_euclidean_distance(const float *a, const float *b, int dim) {
  if (dim <= 0)
    return 0.0f;
  ensure_math_dispatch();
  float dist = fn_compute_euclidean_distance(a, b, dim);
  if (float_distance_safe(dist, dim)) {
    return dist;
  }
  if (dist == 0.0f && memcmp(a, b, (size_t)dim * sizeof(float)) == 0) {
    return 0.0f;
  }
  double wide_sum = 0.0;
  int i;
  for (i = 0; i < dim; i++) {
    double diff = (double)a[i] - (double)b[i];
    wide_sum += diff * diff;
  }
  return clamp_finite_float(sqrt(wide_sum));
}

float vub_compute_cosine_similarity(const float *a, const float *b, int dim) {
  if (dim <= 0)
    return 0.0f;
  ensure_math_dispatch();
  return fn_compute_cosine_similarity(a, b, dim);
}

double vub_compute_vector_norm(const float *a, int dim) {
  if (dim <= 0)
    return 0.0;
  ensure_math_dispatch();
  float squared_norm = fn_compute_dot_product(a, a, dim);
  if (float_accumulation_safe(squared_norm, dim)) {
    return sqrt((double)squared_norm);
  }
  double squared = 0.0;
  int i;
  for (i = 0; i < dim; i++) {
    squared += (double)a[i] * (double)a[i];
  }
  return sqrt(squared);
}

float vub_compute_cosine_similarity_with_norms(const float *a, const float *b,
                                               int dim, double norm_a,
                                               double norm_b) {
  if (dim <= 0 || !(norm_a > 0.0) || !(norm_b > 0.0) || !isfinite(norm_a) ||
      !isfinite(norm_b)) {
    return 0.0f;
  }
  ensure_math_dispatch();
  if (float_accumulation_safe(norm_a * norm_b, dim)) {
    float dot = fn_compute_dot_product(a, b, dim);
    if (isfinite(dot)) {
      return bounded_cosine(dot, norm_a, norm_b);
    }
  }
  double dot = 0.0;
  int i;
  for (i = 0; i < dim; i++) {
    dot += (double)a[i] * (double)b[i];
  }
  return bounded_cosine(dot, norm_a, norm_b);
}

void vub_quantize_sq8(const float *src, int8_t *dst, int dim, double *out_scale,
                      double *out_norm) {
  if (dim <= 0) {
    if (out_scale)
      *out_scale = 0.0;
    if (out_norm)
      *out_norm = 0.0;
    return;
  }
  double max_abs = 0.0;
  int i;
  for (i = 0; i < dim; i++) {
    if (!isfinite(src[i])) {
      memset(dst, 0, (size_t)dim);
      if (out_scale)
        *out_scale = 0.0;
      if (out_norm)
        *out_norm = 0.0;
      return;
    }
    double v = fabs((double)src[i]);
    if (v > max_abs)
      max_abs = v;
  }
  if (max_abs == 0.0) {
    memset(dst, 0, (size_t)dim);
    if (out_scale)
      *out_scale = 0.0;
    if (out_norm)
      *out_norm = 0.0;
    return;
  }
  double scale = max_abs / 127.0;
  double inv_scale = 127.0 / max_abs;
  int64_t sq_sum = 0;
  for (i = 0; i < dim; i++) {
    double scaled = (double)src[i] * inv_scale;
    int qi = (int)(scaled >= 0.0 ? (scaled + 0.5) : (scaled - 0.5));
    if (qi > 127)
      qi = 127;
    else if (qi < -127)
      qi = -127;
    dst[i] = (int8_t)qi;
    sq_sum += (int64_t)qi * (int64_t)qi;
  }
  if (out_scale)
    *out_scale = scale;
  if (out_norm)
    *out_norm = scale * sqrt((double)sq_sum);
}

double vub_compute_sq8_norm(const int8_t *q, int dim, double scale) {
  if (dim <= 0 || scale <= 0.0)
    return 0.0;
  int64_t sq_sum = 0;
  int i;
  for (i = 0; i < dim; i++) {
    int64_t qi = (int64_t)q[i];
    sq_sum += qi * qi;
  }
  return scale * sqrt((double)sq_sum);
}

float vub_compute_sq8_dot_product(const float *a, const int8_t *q, int dim,
                                  double scale) {
  if (dim <= 0 || scale == 0.0 || !isfinite(scale))
    return 0.0f;
  ensure_math_dispatch();
  float raw_dot = fn_compute_sq8_raw_dot(a, q, dim);
  if (isfinite(raw_dot) &&
      fabs((double)raw_dot) >= (double)FLT_MIN * (dim > 0 ? dim : 1) * 8.0) {
    return clamp_finite_float((double)raw_dot * scale);
  }
  double wide_raw = 0.0;
  int i;
  for (i = 0; i < dim; i++) {
    wide_raw += (double)a[i] * (double)q[i];
  }
  return clamp_finite_float(wide_raw * scale);
}

float vub_compute_sq8_euclidean_distance(const float *a, const int8_t *q,
                                         int dim, double scale) {
  if (dim <= 0)
    return 0.0f;
  ensure_math_dispatch();
  if (scale == 0.0 ||
      (scale >= (double)FLT_MIN * 256.0 && scale <= (double)FLT_MAX / 256.0)) {
    float dist = fn_compute_sq8_euclidean_distance(a, q, dim, (float)scale);
    if (float_distance_safe(dist, dim)) {
      return dist;
    }
  }
  double wide_sum = 0.0;
  int i;
  for (i = 0; i < dim; i++) {
    double diff = (double)a[i] - (double)q[i] * scale;
    wide_sum += diff * diff;
  }
  return clamp_finite_float(sqrt(wide_sum));
}

float vub_compute_sq8_cosine_similarity_with_norms(const float *a,
                                                   const int8_t *q, int dim,
                                                   double norm_a, double norm_q,
                                                   double scale) {
  if (dim <= 0 || !(norm_a > 0.0) || !(norm_q > 0.0) || !(scale > 0.0) ||
      !isfinite(norm_a) || !isfinite(norm_q) || !isfinite(scale)) {
    return 0.0f;
  }
  ensure_math_dispatch();
  if (norm_a >= (double)FLT_MIN * (dim > 0 ? dim : 1) * 8.0 &&
      norm_a <= (double)FLT_MAX / 1024.0) {
    float raw_dot = fn_compute_sq8_raw_dot(a, q, dim);
    if (isfinite(raw_dot)) {
      return bounded_cosine((double)raw_dot * scale, norm_a, norm_q);
    }
  }
  double wide_raw = 0.0;
  int i;
  for (i = 0; i < dim; i++) {
    wide_raw += (double)a[i] * (double)q[i];
  }
  return bounded_cosine(wide_raw * scale, norm_a, norm_q);
}
