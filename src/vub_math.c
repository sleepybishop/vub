#include "vub_math.h"
#include <math.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) ||             \
    defined(_M_IX86)
#define VUB_ARCH_X86 1
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64) || defined(__arm__) ||         \
    defined(_M_ARM)
#define VUB_ARCH_ARM 1
#include <arm_neon.h>
#endif

/* reference implementations */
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
  float norm_a = sqrtf(compute_dot_product_ref(a, a, dim));
  float norm_b = sqrtf(compute_dot_product_ref(b, b, dim));
  if (norm_a == 0.0f || norm_b == 0.0f) {
    return 0.0f;
  }
  return dot / (norm_a * norm_b);
}

static float compute_sq8_dot_product_ref(const float *a, const uint8_t *q,
                                         int dim) {
  const float inv_scale = 1.0f / 127.5f;
  float dot = 0.0f;
  int i;
  for (i = 0; i < dim; i++) {
    float deq = ((float)q[i] - 127.5f) * inv_scale;
    dot += a[i] * deq;
  }
  return dot;
}

static float compute_sq8_euclidean_distance_ref(const float *a,
                                                const uint8_t *q, int dim) {
  const float inv_scale = 1.0f / 127.5f;
  float sum = 0.0f;
  int i;
  for (i = 0; i < dim; i++) {
    float deq = ((float)q[i] - 127.5f) * inv_scale;
    float diff = a[i] - deq;
    sum += diff * diff;
  }
  return sqrtf(sum);
}

/* AVX2 and AVX-512 implementations */
#if defined(VUB_ARCH_X86)
__attribute__((target("avx2,fma"))) static float
compute_dot_product_avx2(const float *a, const float *b, int dim) {
  __m256 sum = _mm256_setzero_ps();
  int i = 0;
  for (; i <= dim - 8; i += 8) {
    __m256 va = _mm256_loadu_ps(&a[i]);
    __m256 vb = _mm256_loadu_ps(&b[i]);
    sum = _mm256_fmadd_ps(va, vb, sum);
  }
  float res[8];
  _mm256_storeu_ps(res, sum);
  float dot =
      res[0] + res[1] + res[2] + res[3] + res[4] + res[5] + res[6] + res[7];
  for (; i < dim; i++) {
    dot += a[i] * b[i];
  }
  return dot;
}

__attribute__((target("avx2,fma"))) static float
compute_euclidean_distance_avx2(const float *a, const float *b, int dim) {
  __m256 sum = _mm256_setzero_ps();
  int i = 0;
  for (; i <= dim - 8; i += 8) {
    __m256 va = _mm256_loadu_ps(&a[i]);
    __m256 vb = _mm256_loadu_ps(&b[i]);
    __m256 diff = _mm256_sub_ps(va, vb);
    sum = _mm256_fmadd_ps(diff, diff, sum);
  }
  float res[8];
  _mm256_storeu_ps(res, sum);
  float dist_sq =
      res[0] + res[1] + res[2] + res[3] + res[4] + res[5] + res[6] + res[7];
  for (; i < dim; i++) {
    float diff = a[i] - b[i];
    dist_sq += diff * diff;
  }
  return sqrtf(dist_sq);
}

__attribute__((target("avx2,fma"))) static float
compute_cosine_similarity_avx2(const float *a, const float *b, int dim) {
  __m256 dot_sum = _mm256_setzero_ps();
  __m256 norm_a_sum = _mm256_setzero_ps();
  __m256 norm_b_sum = _mm256_setzero_ps();
  int i = 0;
  for (; i <= dim - 8; i += 8) {
    __m256 va = _mm256_loadu_ps(&a[i]);
    __m256 vb = _mm256_loadu_ps(&b[i]);
    dot_sum = _mm256_fmadd_ps(va, vb, dot_sum);
    norm_a_sum = _mm256_fmadd_ps(va, va, norm_a_sum);
    norm_b_sum = _mm256_fmadd_ps(vb, vb, norm_b_sum);
  }
  float res_dot[8], res_na[8], res_nb[8];
  _mm256_storeu_ps(res_dot, dot_sum);
  _mm256_storeu_ps(res_na, norm_a_sum);
  _mm256_storeu_ps(res_nb, norm_b_sum);
  float dot = res_dot[0] + res_dot[1] + res_dot[2] + res_dot[3] + res_dot[4] +
              res_dot[5] + res_dot[6] + res_dot[7];
  float norm_a = res_na[0] + res_na[1] + res_na[2] + res_na[3] + res_na[4] +
                 res_na[5] + res_na[6] + res_na[7];
  float norm_b = res_nb[0] + res_nb[1] + res_nb[2] + res_nb[3] + res_nb[4] +
                 res_nb[5] + res_nb[6] + res_nb[7];
  for (; i < dim; i++) {
    dot += a[i] * b[i];
    norm_a += a[i] * a[i];
    norm_b += b[i] * b[i];
  }
  norm_a = sqrtf(norm_a);
  norm_b = sqrtf(norm_b);
  if (norm_a == 0.0f || norm_b == 0.0f)
    return 0.0f;
  return dot / (norm_a * norm_b);
}

__attribute__((target("avx2,fma"))) static float
compute_sq8_dot_product_avx2(const float *a, const uint8_t *q, int dim) {
  const float inv_scale = 1.0f / 127.5f;
  __m256 vscale = _mm256_set1_ps(inv_scale);
  __m256 vbias = _mm256_set1_ps(-1.0f);
  __m256 sum = _mm256_setzero_ps();
  int i = 0;
  for (; i <= dim - 8; i += 8) {
    __m256 va = _mm256_loadu_ps(&a[i]);
    __m128i vq8 = _mm_loadl_epi64((const __m128i *)&q[i]);
    __m256i vq32 = _mm256_cvtepu8_epi32(vq8);
    __m256 vqf = _mm256_cvtepi32_ps(vq32);
    __m256 vdeq = _mm256_fmadd_ps(vqf, vscale, vbias);
    sum = _mm256_fmadd_ps(va, vdeq, sum);
  }
  float res[8];
  _mm256_storeu_ps(res, sum);
  float dot =
      res[0] + res[1] + res[2] + res[3] + res[4] + res[5] + res[6] + res[7];
  for (; i < dim; i++) {
    float deq = ((float)q[i] - 127.5f) * inv_scale;
    dot += a[i] * deq;
  }
  return dot;
}

__attribute__((target("avx2,fma"))) static float
compute_sq8_euclidean_distance_avx2(const float *a, const uint8_t *q, int dim) {
  const float inv_scale = 1.0f / 127.5f;
  __m256 vscale = _mm256_set1_ps(inv_scale);
  __m256 vbias = _mm256_set1_ps(-1.0f);
  __m256 sum = _mm256_setzero_ps();
  int i = 0;
  for (; i <= dim - 8; i += 8) {
    __m256 va = _mm256_loadu_ps(&a[i]);
    __m128i vq8 = _mm_loadl_epi64((const __m128i *)&q[i]);
    __m256i vq32 = _mm256_cvtepu8_epi32(vq8);
    __m256 vqf = _mm256_cvtepi32_ps(vq32);
    __m256 vdeq = _mm256_fmadd_ps(vqf, vscale, vbias);
    __m256 diff = _mm256_sub_ps(va, vdeq);
    sum = _mm256_fmadd_ps(diff, diff, sum);
  }
  float res[8];
  _mm256_storeu_ps(res, sum);
  float dist_sq =
      res[0] + res[1] + res[2] + res[3] + res[4] + res[5] + res[6] + res[7];
  for (; i < dim; i++) {
    float deq = ((float)q[i] - 127.5f) * inv_scale;
    float diff = a[i] - deq;
    dist_sq += diff * diff;
  }
  return sqrtf(dist_sq);
}

__attribute__((target("avx512f"))) static float
compute_dot_product_avx512(const float *a, const float *b, int dim) {
  __m512 sum = _mm512_setzero_ps();
  int i = 0;
  for (; i <= dim - 16; i += 16) {
    __m512 va = _mm512_loadu_ps(&a[i]);
    __m512 vb = _mm512_loadu_ps(&b[i]);
    sum = _mm512_fmadd_ps(va, vb, sum);
  }
  float dot = _mm512_reduce_add_ps(sum);
  for (; i < dim; i++) {
    dot += a[i] * b[i];
  }
  return dot;
}

__attribute__((target("avx512f"))) static float
compute_euclidean_distance_avx512(const float *a, const float *b, int dim) {
  __m512 sum = _mm512_setzero_ps();
  int i = 0;
  for (; i <= dim - 16; i += 16) {
    __m512 va = _mm512_loadu_ps(&a[i]);
    __m512 vb = _mm512_loadu_ps(&b[i]);
    __m512 diff = _mm512_sub_ps(va, vb);
    sum = _mm512_fmadd_ps(diff, diff, sum);
  }
  float dist_sq = _mm512_reduce_add_ps(sum);
  for (; i < dim; i++) {
    float diff = a[i] - b[i];
    dist_sq += diff * diff;
  }
  return sqrtf(dist_sq);
}

__attribute__((target("avx512f"))) static float
compute_cosine_similarity_avx512(const float *a, const float *b, int dim) {
  __m512 dot_sum = _mm512_setzero_ps();
  __m512 norm_a_sum = _mm512_setzero_ps();
  __m512 norm_b_sum = _mm512_setzero_ps();
  int i = 0;
  for (; i <= dim - 16; i += 16) {
    __m512 va = _mm512_loadu_ps(&a[i]);
    __m512 vb = _mm512_loadu_ps(&b[i]);
    dot_sum = _mm512_fmadd_ps(va, vb, dot_sum);
    norm_a_sum = _mm512_fmadd_ps(va, va, norm_a_sum);
    norm_b_sum = _mm512_fmadd_ps(vb, vb, norm_b_sum);
  }
  float dot = _mm512_reduce_add_ps(dot_sum);
  float norm_a = _mm512_reduce_add_ps(norm_a_sum);
  float norm_b = _mm512_reduce_add_ps(norm_b_sum);
  for (; i < dim; i++) {
    dot += a[i] * b[i];
    norm_a += a[i] * a[i];
    norm_b += b[i] * b[i];
  }
  norm_a = sqrtf(norm_a);
  norm_b = sqrtf(norm_b);
  if (norm_a == 0.0f || norm_b == 0.0f)
    return 0.0f;
  return dot / (norm_a * norm_b);
}

__attribute__((target("avx512f"))) static float
compute_sq8_dot_product_avx512(const float *a, const uint8_t *q, int dim) {
  const float inv_scale = 1.0f / 127.5f;
  __m512 vscale = _mm512_set1_ps(inv_scale);
  __m512 vbias = _mm512_set1_ps(-1.0f);
  __m512 sum = _mm512_setzero_ps();
  int i = 0;
  for (; i <= dim - 16; i += 16) {
    __m512 va = _mm512_loadu_ps(&a[i]);
    __m128i vq8 = _mm_loadu_si128((const __m128i *)&q[i]);
    __m512i vq32 = _mm512_cvtepu8_epi32(vq8);
    __m512 vqf = _mm512_cvtepi32_ps(vq32);
    __m512 vdeq = _mm512_fmadd_ps(vqf, vscale, vbias);
    sum = _mm512_fmadd_ps(va, vdeq, sum);
  }
  float dot = _mm512_reduce_add_ps(sum);
  for (; i < dim; i++) {
    float deq = ((float)q[i] - 127.5f) * inv_scale;
    dot += a[i] * deq;
  }
  return dot;
}

__attribute__((target("avx512f"))) static float
compute_sq8_euclidean_distance_avx512(const float *a, const uint8_t *q,
                                      int dim) {
  const float inv_scale = 1.0f / 127.5f;
  __m512 vscale = _mm512_set1_ps(inv_scale);
  __m512 vbias = _mm512_set1_ps(-1.0f);
  __m512 sum = _mm512_setzero_ps();
  int i = 0;
  for (; i <= dim - 16; i += 16) {
    __m512 va = _mm512_loadu_ps(&a[i]);
    __m128i vq8 = _mm_loadu_si128((const __m128i *)&q[i]);
    __m512i vq32 = _mm512_cvtepu8_epi32(vq8);
    __m512 vqf = _mm512_cvtepi32_ps(vq32);
    __m512 vdeq = _mm512_fmadd_ps(vqf, vscale, vbias);
    __m512 diff = _mm512_sub_ps(va, vdeq);
    sum = _mm512_fmadd_ps(diff, diff, sum);
  }
  float dist_sq = _mm512_reduce_add_ps(sum);
  for (; i < dim; i++) {
    float deq = ((float)q[i] - 127.5f) * inv_scale;
    float diff = a[i] - deq;
    dist_sq += diff * diff;
  }
  return sqrtf(dist_sq);
}
#endif

/* ARM NEON implementations */
#if defined(VUB_ARCH_ARM)
static float compute_dot_product_neon(const float *a, const float *b, int dim) {
  float32x4_t sum = vdupq_n_f32(0.0f);
  int i = 0;
  for (; i <= dim - 4; i += 4) {
    float32x4_t va = vld1q_f32(&a[i]);
    float32x4_t vb = vld1q_f32(&b[i]);
    sum = vmlaq_f32(sum, va, vb);
  }
  float dot = vgetq_lane_f32(sum, 0) + vgetq_lane_f32(sum, 1) +
              vgetq_lane_f32(sum, 2) + vgetq_lane_f32(sum, 3);
  for (; i < dim; i++) {
    dot += a[i] * b[i];
  }
  return dot;
}

static float compute_euclidean_distance_neon(const float *a, const float *b,
                                             int dim) {
  float32x4_t sum = vdupq_n_f32(0.0f);
  int i = 0;
  for (; i <= dim - 4; i += 4) {
    float32x4_t va = vld1q_f32(&a[i]);
    float32x4_t vb = vld1q_f32(&b[i]);
    float32x4_t diff = vsubq_f32(va, vb);
    sum = vmlaq_f32(sum, diff, diff);
  }
  float dist_sq = vgetq_lane_f32(sum, 0) + vgetq_lane_f32(sum, 1) +
                  vgetq_lane_f32(sum, 2) + vgetq_lane_f32(sum, 3);
  for (; i < dim; i++) {
    float diff = a[i] - b[i];
    dist_sq += diff * diff;
  }
  return sqrtf(dist_sq);
}

static float compute_cosine_similarity_neon(const float *a, const float *b,
                                            int dim) {
  float32x4_t dot_sum = vdupq_n_f32(0.0f);
  float32x4_t norm_a_sum = vdupq_n_f32(0.0f);
  float32x4_t norm_b_sum = vdupq_n_f32(0.0f);
  int i = 0;
  for (; i <= dim - 4; i += 4) {
    float32x4_t va = vld1q_f32(&a[i]);
    float32x4_t vb = vld1q_f32(&b[i]);
    dot_sum = vmlaq_f32(dot_sum, va, vb);
    norm_a_sum = vmlaq_f32(norm_a_sum, va, va);
    norm_b_sum = vmlaq_f32(norm_b_sum, vb, vb);
  }
  float dot = vgetq_lane_f32(dot_sum, 0) + vgetq_lane_f32(dot_sum, 1) +
              vgetq_lane_f32(dot_sum, 2) + vgetq_lane_f32(dot_sum, 3);
  float norm_a = vgetq_lane_f32(norm_a_sum, 0) + vgetq_lane_f32(norm_a_sum, 1) +
                 vgetq_lane_f32(norm_a_sum, 2) + vgetq_lane_f32(norm_a_sum, 3);
  float norm_b = vgetq_lane_f32(norm_b_sum, 0) + vgetq_lane_f32(norm_b_sum, 1) +
                 vgetq_lane_f32(norm_b_sum, 2) + vgetq_lane_f32(norm_b_sum, 3);
  for (; i < dim; i++) {
    dot += a[i] * b[i];
    norm_a += a[i] * a[i];
    norm_b += b[i] * b[i];
  }
  norm_a = sqrtf(norm_a);
  norm_b = sqrtf(norm_b);
  if (norm_a == 0.0f || norm_b == 0.0f)
    return 0.0f;
  return dot / (norm_a * norm_b);
}
#endif

/* function pointers */
static float (*fn_compute_dot_product)(const float *, const float *,
                                       int) = compute_dot_product_ref;
static float (*fn_compute_euclidean_distance)(
    const float *, const float *, int) = compute_euclidean_distance_ref;
static float (*fn_compute_cosine_similarity)(
    const float *, const float *, int) = compute_cosine_similarity_ref;
static float (*fn_compute_sq8_dot_product)(const float *, const uint8_t *,
                                           int) = compute_sq8_dot_product_ref;
static float (*fn_compute_sq8_euclidean_distance)(
    const float *, const uint8_t *, int) = compute_sq8_euclidean_distance_ref;

void vub_math_init(void) {
  static int initialized = 0;
  if (initialized)
    return;

#if defined(VUB_ARCH_X86)
  if (__builtin_cpu_supports("avx512f")) {
    fn_compute_dot_product = compute_dot_product_avx512;
    fn_compute_euclidean_distance = compute_euclidean_distance_avx512;
    fn_compute_cosine_similarity = compute_cosine_similarity_avx512;
    fn_compute_sq8_dot_product = compute_sq8_dot_product_avx512;
    fn_compute_sq8_euclidean_distance = compute_sq8_euclidean_distance_avx512;
  } else if (__builtin_cpu_supports("avx2")) {
    fn_compute_dot_product = compute_dot_product_avx2;
    fn_compute_euclidean_distance = compute_euclidean_distance_avx2;
    fn_compute_cosine_similarity = compute_cosine_similarity_avx2;
    fn_compute_sq8_dot_product = compute_sq8_dot_product_avx2;
    fn_compute_sq8_euclidean_distance = compute_sq8_euclidean_distance_avx2;
  }
#elif defined(VUB_ARCH_ARM)
  /* NEON is mostly ubiquitous on arm64, so we enable it by default */
  fn_compute_dot_product = compute_dot_product_neon;
  fn_compute_euclidean_distance = compute_euclidean_distance_neon;
  fn_compute_cosine_similarity = compute_cosine_similarity_neon;
#endif

  initialized = 1;
}

float vub_compute_dot_product(const float *a, const float *b, int dim) {
  return fn_compute_dot_product(a, b, dim);
}

float vub_compute_euclidean_distance(const float *a, const float *b, int dim) {
  return fn_compute_euclidean_distance(a, b, dim);
}

float vub_compute_cosine_similarity(const float *a, const float *b, int dim) {
  return fn_compute_cosine_similarity(a, b, dim);
}

float vub_compute_sq8_dot_product(const float *a, const uint8_t *q, int dim) {
  return fn_compute_sq8_dot_product(a, q, dim);
}

float vub_compute_sq8_euclidean_distance(const float *a, const uint8_t *q,
                                         int dim) {
  return fn_compute_sq8_euclidean_distance(a, q, dim);
}
