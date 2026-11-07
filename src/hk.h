#ifndef __HK_H_
#define __HK_H_

#include "vub_math.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {
  uint32_t fingerprint;
  uint32_t count;
} hk_bucket_t;

typedef struct {
  hk_bucket_t table[4][1024];
  uint32_t rng_state;
} hk_t;

/* helper hash function for heavykeeper */
static inline uint32_t hk_hash(uint32_t item, int seed) {
  return murmur3_32_int(item, (uint32_t)seed);
}

/* fast xorshift32 float in [0, 1) */
static inline float hk_next_float(hk_t *hk) {
  uint32_t x = hk->rng_state;
  if (x == 0) {
    x = 0x9e3779b9U;
  }
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  hk->rng_state = x;
  return (float)x / 4294967296.0f;
}

/* update heavykeeper with an item and return its estimated frequency */
static inline uint32_t hk_update(hk_t *hk, uint32_t item) {
  if (!hk) {
    return 0;
  }

  uint32_t max_count = 0;
  int i;
  for (i = 0; i < 4; i++) {
    uint32_t h = hk_hash(item, i);
    uint32_t idx = h % 1024;
    uint32_t fp = h; /* use full hash as fingerprint */
    hk_bucket_t *bucket = &hk->table[i][idx];

    if (bucket->count == 0) {
      bucket->fingerprint = fp;
      bucket->count = 1;
      if (max_count < 1) {
        max_count = 1;
      }
    } else if (bucket->fingerprint == fp) {
      bucket->count++;
      if (bucket->count > max_count) {
        max_count = bucket->count;
      }
    } else {
      /* collision: decay with probability 0.95^count */
      float r = hk_next_float(hk);
      float prob = powf(0.95f, (float)bucket->count);
      if (r < prob) {
        bucket->count--;
        if (bucket->count == 0) {
          bucket->fingerprint = fp;
          bucket->count = 1;
          if (max_count < 1) {
            max_count = 1;
          }
        }
      }
      if (bucket->fingerprint == fp && bucket->count > max_count) {
        max_count = bucket->count;
      }
    }
  }
  return max_count;
}

/* estimate item frequency using heavykeeper */
static inline uint32_t hk_estimate(hk_t *hk, uint32_t item) {
  if (!hk) {
    return 0;
  }

  uint32_t max_count = 0;
  int i;
  for (i = 0; i < 4; i++) {
    uint32_t h = hk_hash(item, i);
    uint32_t idx = h % 1024;
    uint32_t fp = h;
    hk_bucket_t *bucket = &hk->table[i][idx];
    if (bucket->fingerprint == fp && bucket->count > max_count) {
      max_count = bucket->count;
    }
  }
  return max_count;
}

#endif
