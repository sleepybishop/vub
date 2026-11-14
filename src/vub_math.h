#ifndef VUB_MATH_H
#define VUB_MATH_H

#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* murmurhash3 32-bit finalizer */
static inline uint32_t murmur3_fmix32(uint32_t h) {
  h ^= h >> 16;
  h *= 0x85ebca6bU;
  h ^= h >> 13;
  h *= 0xc2b2ae35U;
  h ^= h >> 16;
  return h;
}

/* murmurhash3 32-bit hash function */
static inline uint32_t murmur3_32(const char *key, uint32_t len,
                                  uint32_t seed) {
  const uint8_t *data = (const uint8_t *)key;
  const uint32_t nblocks = len / 4;
  uint32_t h1 = seed;
  const uint32_t c1 = 0xcc9e2d51U;
  const uint32_t c2 = 0x1b873593U;

  for (uint32_t i = 0; i < nblocks; i++) {
    uint32_t k1;
    memcpy(&k1, data + (size_t)i * 4, sizeof(k1));
    k1 *= c1;
    k1 = (k1 << 15) | (k1 >> 17);
    k1 *= c2;
    h1 ^= k1;
    h1 = (h1 << 13) | (h1 >> 19);
    h1 = h1 * 5 + 0xe6546b64U;
  }

  const uint8_t *tail = data + (size_t)nblocks * 4;
  uint32_t k1 = 0;
  switch (len & 3) {
  case 3:
    k1 ^= (uint32_t)tail[2] << 16;
    /* fallthrough */
  case 2:
    k1 ^= (uint32_t)tail[1] << 8;
    /* fallthrough */
  case 1:
    k1 ^= (uint32_t)tail[0];
    k1 *= c1;
    k1 = (k1 << 15) | (k1 >> 17);
    k1 *= c2;
    h1 ^= k1;
  }

  h1 ^= len;
  return murmur3_fmix32(h1);
}

static inline uint32_t murmur3_32_int(uint32_t item, uint32_t seed) {
  uint32_t k1 = item * 0xcc9e2d51U;
  k1 = (k1 << 15) | (k1 >> 17);
  k1 *= 0x1b873593U;
  uint32_t h1 = seed ^ k1;
  h1 = (h1 << 13) | (h1 >> 19);
  h1 = h1 * 5 + 0xe6546b64U;
  h1 ^= 4U;
  return murmur3_fmix32(h1);
}

/* initialize the math library (auto-detects SIMD capabilities) */
void vub_math_init(void);

/* float mathematical operations */
float vub_compute_dot_product(const float *a, const float *b, int dim);
float vub_compute_euclidean_distance(const float *a, const float *b, int dim);
float vub_compute_cosine_similarity(const float *a, const float *b, int dim);
double vub_compute_vector_norm(const float *a, int dim);
float vub_compute_cosine_similarity_with_norms(const float *a, const float *b,
                                               int dim, double norm_a,
                                               double norm_b);

/* symmetric signed SQ8 quantization and distance operations */
void vub_quantize_sq8(const float *src, int8_t *dst, int dim, double *out_scale,
                      double *out_norm);
double vub_compute_sq8_norm(const int8_t *q, int dim, double scale);
float vub_compute_sq8_dot_product(const float *a, const int8_t *q, int dim,
                                  double scale);
float vub_compute_sq8_euclidean_distance(const float *a, const int8_t *q,
                                         int dim, double scale);
float vub_compute_sq8_cosine_similarity_with_norms(const float *a,
                                                   const int8_t *q, int dim,
                                                   double norm_a, double norm_q,
                                                   double scale);

#ifdef __cplusplus
}
#endif

#endif /* VUB_MATH_H */
