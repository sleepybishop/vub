#ifndef VUB_MATH_H
#define VUB_MATH_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* FNV-1a 32-bit hash function */
static inline uint32_t fnv1a_32(const char *key, uint32_t len, uint32_t seed) {
  uint32_t h = seed ^ 2166136261U;
  for (uint32_t i = 0; i < len; i++) {
    h ^= (uint8_t)key[i];
    h *= 16777619;
  }
  return h;
}

static inline uint32_t fnv1a_32_int(uint32_t item, uint32_t seed) {
  uint32_t h = seed ^ 2166136261U;
  h ^= (item & 0xFF);
  h *= 16777619;
  h ^= ((item >> 8) & 0xFF);
  h *= 16777619;
  h ^= ((item >> 16) & 0xFF);
  h *= 16777619;
  h ^= ((item >> 24) & 0xFF);
  h *= 16777619;
  return h;
}

/* initialize the math library (auto-detects SIMD capabilities) */
void vub_math_init(void);

/* mathematical operations */
float vub_compute_dot_product(const float *a, const float *b, int dim);
float vub_compute_euclidean_distance(const float *a, const float *b, int dim);
float vub_compute_cosine_similarity(const float *a, const float *b, int dim);
float vub_compute_sq8_dot_product(const float *a, const uint8_t *q, int dim);
float vub_compute_sq8_euclidean_distance(const float *a, const uint8_t *q,
                                         int dim);

#ifdef __cplusplus
}
#endif

#endif /* VUB_MATH_H */
