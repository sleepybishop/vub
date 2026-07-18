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
} hk_t;

/* Helper hash function for HeavyKeeper */
static inline uint32_t hk_hash(uint32_t item, int seed) {
  return fnv1a_32_int(item, (uint32_t)seed);
}

/* Update HeavyKeeper with an item and return its estimated frequency */
static inline uint32_t hk_update(hk_t *hk, uint32_t item) {
  if (!hk) {
    return 0;
  }

  uint32_t max_count = 0;
  int i;
  for (i = 0; i < 4; i++) {
    uint32_t h = hk_hash(item, i);
    uint32_t idx = h % 1024;
    uint32_t fp = h; /* Use full hash as fingerprint */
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
      /* Collision: decay with probability 0.95^count */
      double r = (double)rand() / (double)RAND_MAX;
      double prob = pow(0.95, (double)bucket->count);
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

/* Estimate item frequency using HeavyKeeper */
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
