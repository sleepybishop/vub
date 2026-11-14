#ifndef __SHK_H_
#define __SHK_H_

#include "vub_math.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define STRING_LEN 160

/* heap item definition */
typedef struct {
  uint32_t fingerprint;
  char item[STRING_LEN];
  uint32_t count;
} heap_item_t;

/* min-heap tracking top K */
typedef struct {
  uint32_t K;
  uint32_t size;
  heap_item_t *items;
} min_heap_t;

/* swap helper */
static inline void swap_items(heap_item_t *a, heap_item_t *b) {
  heap_item_t temp = *a;
  *a = *b;
  *b = temp;
}

static inline uint32_t heap_min(min_heap_t *heap) {
  if (heap->size == 0)
    return 0;
  return heap->items[0].count;
}

static inline int heap_full(min_heap_t *heap) { return heap->size == heap->K; }

static inline int heap_find(min_heap_t *heap, const char *item) {
  for (uint32_t i = 0; i < heap->size; i++) {
    if (strcmp(heap->items[i].item, item) == 0) {
      return (int)i;
    }
  }
  return -1;
}

static inline void heapify_up(min_heap_t *heap, uint32_t idx) {
  while (idx > 0) {
    uint32_t parent = (idx - 1) / 2;
    if (heap->items[idx].count < heap->items[parent].count ||
        (heap->items[idx].count == heap->items[parent].count &&
         strcmp(heap->items[idx].item, heap->items[parent].item) < 0)) {
      swap_items(&heap->items[idx], &heap->items[parent]);
      idx = parent;
    } else {
      break;
    }
  }
}

static inline void heapify_down(min_heap_t *heap, uint32_t idx) {
  while (2 * idx + 1 < heap->size) {
    uint32_t left = 2 * idx + 1;
    uint32_t right = left + 1;
    uint32_t smallest = idx;

    if (heap->items[left].count < heap->items[smallest].count ||
        (heap->items[left].count == heap->items[smallest].count &&
         strcmp(heap->items[left].item, heap->items[smallest].item) < 0)) {
      smallest = left;
    }
    if (right < heap->size &&
        (heap->items[right].count < heap->items[smallest].count ||
         (heap->items[right].count == heap->items[smallest].count &&
          strcmp(heap->items[right].item, heap->items[smallest].item) < 0))) {
      smallest = right;
    }

    if (smallest != idx) {
      swap_items(&heap->items[idx], &heap->items[smallest]);
      idx = smallest;
    } else {
      break;
    }
  }
}

static inline void heap_fix(min_heap_t *heap, uint32_t idx) {
  heapify_up(heap, idx);
  heapify_down(heap, idx);
}

static inline void heap_push(min_heap_t *heap, heap_item_t item) {
  heap->items[heap->size] = item;
  heap->size++;
  heapify_up(heap, heap->size - 1);
}

static inline int heap_update(min_heap_t *heap, const char *item,
                              uint32_t fingerprint, uint32_t count) {
  if (count < heap_min(heap) && heap_full(heap)) {
    return 0; /* not in top K */
  }

  int idx = heap_find(heap, item);
  if (idx >= 0) {
    heap->items[idx].count = count;
    heap_fix(heap, (uint32_t)idx);
    return 1;
  }

  if (!heap_full(heap)) {
    heap_item_t new_item;
    new_item.fingerprint = fingerprint;
    strncpy(new_item.item, item, sizeof(new_item.item) - 1);
    new_item.item[sizeof(new_item.item) - 1] = '\0';
    new_item.count = count;
    heap_push(heap, new_item);
    return 1;
  }

  /* replace root min */
  heap->items[0].fingerprint = fingerprint;
  strncpy(heap->items[0].item, item, sizeof(heap->items[0].item) - 1);
  heap->items[0].item[sizeof(heap->items[0].item) - 1] = '\0';
  heap->items[0].count = count;
  heapify_down(heap, 0);
  return 1;
}

static inline void heap_reinit(min_heap_t *heap) {
  if (heap->size > 1) {
    for (int i = (int)(heap->size / 2) - 1; i >= 0; i--) {
      heapify_down(heap, (uint32_t)i);
    }
  }
  while (heap->size > 0 && heap->items[0].count == 0) {
    swap_items(&heap->items[0], &heap->items[heap->size - 1]);
    heap->size--;
    if (heap->size > 1) {
      heapify_down(heap, 0);
    }
  }
}

/* single heavykeeper bucket with history */
typedef struct {
  uint32_t fingerprint;
  uint32_t *counts;
  uint32_t first;
  uint32_t counts_sum;
} bucket_t;

/* sliding sketch definition */
typedef struct {
  uint32_t K;
  uint32_t width;
  uint32_t depth;
  uint32_t window_size;
  uint32_t bucket_history_length;
  float decay;

  uint32_t next_bucket_to_expire_index;
  bucket_t *buckets;
  min_heap_t heap;
  uint32_t rng_state[4];
} shk_t;

/* splitmix64 generator */
static inline uint64_t splitmix64(uint64_t *state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

/* initialize seed */
static inline void shk_seed(shk_t *sketch, uint64_t seed) {
  uint64_t sm_state = seed;
  sketch->rng_state[0] = (uint32_t)splitmix64(&sm_state);
  sketch->rng_state[1] = (uint32_t)splitmix64(&sm_state);
  sketch->rng_state[2] = (uint32_t)splitmix64(&sm_state);
  sketch->rng_state[3] = (uint32_t)splitmix64(&sm_state);

  if (sketch->rng_state[0] == 0 && sketch->rng_state[1] == 0 &&
      sketch->rng_state[2] == 0 && sketch->rng_state[3] == 0) {
    sketch->rng_state[0] = 0xd3a3d3a4;
  }
}

/* rotl helper */
static inline uint32_t rotl(const uint32_t x, int k) {
  return (x << k) | (x >> (32 - k));
}

/* xoshiro128** next float in [0, 1) */
static inline float xoshiro128_next_float(uint32_t s[4]) {
  const uint32_t result = rotl(s[1] * 5, 7) * 9;
  const uint32_t t = s[1] << 9;

  s[2] ^= s[0];
  s[3] ^= s[1];
  s[1] ^= s[2];
  s[0] ^= s[3];

  s[2] ^= t;
  s[3] = rotl(s[3], 11);

  return (float)result / 4294967296.0f;
}

/* bucket helpers */
static inline void bucket_tick(bucket_t *b, uint32_t history_len) {
  if (b->counts_sum == 0)
    return;

  uint32_t last = b->first;
  if (last == 0) {
    last = history_len - 1;
  } else {
    last--;
  }
  b->counts_sum -= b->counts[last];
  b->counts[last] = 0;
  b->first = last;
}

static inline int find_nonzero_minimum_count(bucket_t *b,
                                             uint32_t history_len) {
  uint32_t counts_min_idx = 0;
  int first = 1;
  uint32_t counts_min = 0;

  uint32_t idx = b->first;
  for (uint32_t i = 0; i < history_len; i++) {
    if (idx == history_len) {
      idx = 0;
    }
    uint32_t c = b->counts[idx];
    if (c == 0) {
      idx++;
      continue;
    }
    if (first || c < counts_min) {
      counts_min = c;
      counts_min_idx = idx;
      first = 0;
    }
    idx++;
  }
  return (int)counts_min_idx;
}

/* create new sliding top-k sketch */
static inline shk_t *shk_new(uint32_t k, uint32_t window_size, uint32_t width,
                             uint32_t depth, float decay,
                             uint32_t bucket_history_length) {
  if (k == 0 || width == 0 || depth == 0 || bucket_history_length == 0 ||
      width > UINT32_MAX / depth) {
    return NULL;
  }
  shk_t *sketch = calloc(1, sizeof(shk_t));
  if (!sketch) {
    return NULL;
  }
  sketch->K = k;
  sketch->width = width;
  sketch->depth = depth;
  sketch->window_size = window_size;
  sketch->bucket_history_length = bucket_history_length;
  sketch->decay = decay;

  shk_seed(sketch, 42); /* default stable seed */

  sketch->next_bucket_to_expire_index = 0;

  uint32_t num_buckets = width * depth;
  sketch->buckets = calloc(num_buckets, sizeof(bucket_t));
  if (!sketch->buckets) {
    free(sketch);
    return NULL;
  }
  for (uint32_t i = 0; i < num_buckets; i++) {
    sketch->buckets[i].fingerprint = 0;
    sketch->buckets[i].counts = calloc(bucket_history_length, sizeof(uint32_t));
    if (!sketch->buckets[i].counts) {
      while (i > 0) {
        free(sketch->buckets[--i].counts);
      }
      free(sketch->buckets);
      free(sketch);
      return NULL;
    }
    sketch->buckets[i].first = 0;
    sketch->buckets[i].counts_sum = 0;
  }

  sketch->heap.K = k;
  sketch->heap.size = 0;
  sketch->heap.items = malloc(k * sizeof(heap_item_t));
  if (!sketch->heap.items) {
    for (uint32_t i = 0; i < num_buckets; i++) {
      free(sketch->buckets[i].counts);
    }
    free(sketch->buckets);
    free(sketch);
    return NULL;
  }

  return sketch;
}

static inline void recount_heap_items(shk_t *sketch) {
  for (uint32_t idx = 0; idx < sketch->heap.size; idx++) {
    heap_item_t *hb = &sketch->heap.items[idx];
    if (hb->count == 0)
      continue;

    uint32_t fingerprint = hb->fingerprint;
    const char *item = hb->item;
    uint32_t width = sketch->width;
    uint32_t max_sum = 0;

    for (uint32_t r = 0; r < sketch->depth; r++) {
      uint32_t k = (murmur3_32(item, strlen(item), r) % width) + r * width;
      bucket_t *b = &sketch->buckets[k];
      if (b->fingerprint != fingerprint)
        continue;
      if (b->counts_sum > max_sum) {
        max_sum = b->counts_sum;
      }
    }
    hb->count = max_sum;
  }
  heap_reinit(&sketch->heap);
}

static inline void shk_ticks(shk_t *sketch, uint32_t n) {
  if (n == 0)
    return;
  uint32_t tick = sketch->next_bucket_to_expire_index;
  uint32_t m = sketch->width * sketch->depth;
  uint32_t d = sketch->bucket_history_length;
  uint32_t N = sketch->window_size;

  uint32_t buckets_to_age = (n * d * m) / N;
  if (buckets_to_age < 1) {
    buckets_to_age = 1;
  }

  for (uint32_t i = 0; i < buckets_to_age; i++) {
    bucket_tick(&sketch->buckets[tick], d);
    tick++;
    if (tick == m) {
      tick = 0;
    }
  }
  sketch->next_bucket_to_expire_index = tick;
  recount_heap_items(sketch);
}

/* add an item to the sketch */
static inline int shk_add(shk_t *sketch, const char *item, uint32_t increment) {
  uint32_t max_sum = 0;
  uint32_t fingerprint = murmur3_32(item, strlen(item), 4848280);
  uint32_t width = sketch->width;
  uint32_t d = sketch->bucket_history_length;

  for (uint32_t r = 0; r < sketch->depth; r++) {
    uint32_t k = (murmur3_32(item, strlen(item), r) % width) + r * width;
    bucket_t *b = &sketch->buckets[k];
    uint32_t count = b->counts_sum;

    if (count == 0) {
      b->fingerprint = fingerprint;
      memset(b->counts, 0, d * sizeof(uint32_t));
      b->counts[b->first] = increment;
      count = increment;
      b->counts_sum = count;
      if (count > max_sum)
        max_sum = count;
    } else if (b->fingerprint == fingerprint) {
      b->counts[b->first] += increment;
      count += increment;
      b->counts_sum = count;
      if (count > max_sum)
        max_sum = count;
    } else {
      /* collision decay */
      for (uint32_t inc_rem = increment; inc_rem > 0; inc_rem--) {
        float decay = powf(sketch->decay, (float)count);

        float r_val = xoshiro128_next_float(sketch->rng_state);
        if (r_val < decay) {
          int min_idx = find_nonzero_minimum_count(b, d);
          b->counts[min_idx]--;
          count--;
          if (count == 0) {
            b->fingerprint = fingerprint;
            count = inc_rem;
            memset(b->counts, 0, d * sizeof(uint32_t));
            b->counts[b->first] = inc_rem;
            if (count > max_sum)
              max_sum = count;
            break;
          }
        }
      }
      b->counts_sum = count;
    }
  }

  return heap_update(&sketch->heap, item, fingerprint, max_sum);
}

/* clean up memory */
static inline void shk_free(shk_t *sketch) {
  if (!sketch)
    return;
  uint32_t num_buckets = sketch->width * sketch->depth;
  for (uint32_t i = 0; i < num_buckets; i++) {
    free(sketch->buckets[i].counts);
  }
  free(sketch->buckets);
  free(sketch->heap.items);
  free(sketch);
}

#endif
