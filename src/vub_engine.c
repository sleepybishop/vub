#include "vub_engine.h"
#include "vub_arena.h"
#include "vub_math.h"
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define VUB_HNSW_MAX_LEVEL 31
#define VUB_STACK_TOP_K 64

typedef struct vub_id_slot {
  uint32_t hash;
  int entry_idx; /* >= 0: active index, -1: empty, -2: tombstone */
} vub_id_slot_t;

typedef struct {
  int older;
  int newer;
} vub_recency_slot_t;

typedef struct {
  const vub_entry_t *entry;
  const char *tag;
  int entry_idx;
  int segment_idx;
} vub_tag_posting_t;

typedef struct {
  uint32_t feature_hash;
  int entry_idx;
  float timestamp;
} vub_seq_posting_t;

typedef struct vub_inv_snapshot {
  vub_seq_posting_t *postings;
  int posting_count;
} vub_inv_snapshot_t;

typedef struct {
  const vub_entry_t *entry;
  int entry_idx;
  int segment_idx;
  int level;
  size_t layer_offset;
} vub_graph_node_t;

typedef struct vub_hnsw_index {
  vub_graph_node_t *nodes;
  float *vectors;
  uint8_t *non_zero;
  int node_count;
  uint16_t *neighbor_counts;
  int *neighbors;
  float *build_neighbor_scores;
  int entry_point;
  int max_level;
  vub_tag_posting_t *tag_postings;
  int tag_posting_count;
} vub_hnsw_index_t;

struct vub_ctx {
  int dimension;
  int max_entries;
  int current_count;
  int published_count;
  vub_metric_t metric;
  vub_entry_t **entries;
  vub_arena_t *arena;
  vub_recency_slot_t *recency;
  int oldest_entry;
  int newest_entry;

  vub_id_slot_t *id_table;
  size_t id_table_capacity;
  size_t id_table_tombstones;

  int bulk_loading;
  struct vub_ctx *read_snapshot;
  int staging_indexes;
  vub_hnsw_index_t *hnsw_index;
  vub_inv_snapshot_t *inv_snapshot;

  int hnsw_m;
  int hnsw_ef_construction;
  int hnsw_ef_search;
  int hnsw_delta_limit;
  int hnsw_delta_nodes;
  int hnsw_stale_nodes;
  int *hnsw_delta_entries;
  int *hnsw_delta_pos;
  int hnsw_delta_entry_count;

  int max_hash_frequency;
};

static int vub_rebuild_hnsw(vub_ctx_t *ctx);
static int vub_rebuild_inv_snapshot(vub_ctx_t *ctx);
static void vub_hnsw_index_free(vub_hnsw_index_t *index);
static void vub_inv_snapshot_free(vub_inv_snapshot_t *snapshot);
static void vub_hnsw_thread_cleanup(void);

static vub_ctx_t *vub_read_context(vub_ctx_t *ctx) {
  return ctx && ctx->read_snapshot ? ctx->read_snapshot : ctx;
}

/* bulk snapshot owns only its lookup arrays */
static void vub_read_snapshot_free(vub_ctx_t *snapshot) {
  if (!snapshot)
    return;
  free(snapshot->entries);
  free(snapshot->recency);
  free(snapshot->id_table);
  free(snapshot->hnsw_delta_entries);
  free(snapshot);
}

static void vub_reset_hnsw_delta(vub_ctx_t *ctx) {
  if (ctx->staging_indexes)
    return;
  int i;
  for (i = 0; i < ctx->hnsw_delta_entry_count; i++) {
    int slot = ctx->hnsw_delta_entries[i];
    if (slot >= 0 && slot < ctx->max_entries) {
      ctx->hnsw_delta_pos[slot] = -1;
    }
  }
  ctx->hnsw_delta_nodes = 0;
  ctx->hnsw_stale_nodes = 0;
  ctx->hnsw_delta_entry_count = 0;
  for (i = 0; i < ctx->current_count; i++) {
    ctx->entries[i]->in_hnsw = 1;
  }
}

/* construct both indexes without changing any live pointers or entry flags */
static int vub_prepare_indexes(vub_ctx_t *ctx, vub_hnsw_index_t **hnsw,
                               vub_inv_snapshot_t **inv) {
  vub_ctx_t staged = *ctx;
  staged.hnsw_index = NULL;
  staged.inv_snapshot = NULL;
  staged.staging_indexes = 1;
  if (vub_rebuild_hnsw(&staged) != 0 ||
      vub_rebuild_inv_snapshot(&staged) != 0) {
    vub_hnsw_index_free(staged.hnsw_index);
    vub_inv_snapshot_free(staged.inv_snapshot);
    return -1;
  }
  *hnsw = staged.hnsw_index;
  *inv = staged.inv_snapshot;
  return 0;
}

static void vub_publish_indexes(vub_ctx_t *ctx, vub_hnsw_index_t *hnsw,
                                vub_inv_snapshot_t *inv) {
  vub_hnsw_index_free(ctx->hnsw_index);
  vub_inv_snapshot_free(ctx->inv_snapshot);
  ctx->hnsw_index = hnsw;
  ctx->inv_snapshot = inv;
  vub_reset_hnsw_delta(ctx);
}

/* stage sequence postings before mutating entry slots */
static int vub_prepare_inv_change(vub_ctx_t *ctx, int idx, vub_entry_t *entry,
                                  vub_inv_snapshot_t **out) {
  vub_ctx_t staged = *ctx;
  int count = ctx->current_count + (idx == ctx->current_count ? 1 : 0);
  staged.entries =
      malloc((size_t)(count ? count : 1) * sizeof(*staged.entries));
  if (!staged.entries)
    return -1;
  memcpy(staged.entries, ctx->entries,
         (size_t)ctx->current_count * sizeof(*staged.entries));
  staged.current_count = count;
  if (entry) {
    staged.entries[idx] = entry;
  } else {
    staged.entries[idx] = staged.entries[--staged.current_count];
  }
  staged.inv_snapshot = NULL;
  int rc = vub_rebuild_inv_snapshot(&staged);
  free(staged.entries);
  if (rc != 0)
    return -1;
  *out = staged.inv_snapshot;
  return 0;
}

static size_t vub_next_power_of_two(size_t value) {
  size_t result = 1;
  while (result < value && result <= SIZE_MAX / 2) {
    result <<= 1;
  }
  return result < value ? 0 : result;
}

static vub_id_slot_t *vub_id_table_create(int max_entries,
                                          size_t *capacity_out) {
  size_t min_cap =
      (size_t)max_entries <= SIZE_MAX / 2 ? (size_t)max_entries * 2 : 0;
  if (min_cap < 16) {
    min_cap = 16;
  }
  size_t cap = vub_next_power_of_two(min_cap);
  if (cap == 0 || cap > SIZE_MAX / sizeof(vub_id_slot_t)) {
    return NULL;
  }
  vub_id_slot_t *table = malloc(cap * sizeof(*table));
  if (!table) {
    return NULL;
  }
  size_t i;
  for (i = 0; i < cap; i++) {
    table[i].hash = 0;
    table[i].entry_idx = -1;
  }
  *capacity_out = cap;
  return table;
}

static void vub_id_table_clear(vub_id_slot_t *table, size_t capacity) {
  size_t i;
  for (i = 0; i < capacity; i++) {
    table[i].hash = 0;
    table[i].entry_idx = -1;
  }
}

static int vub_id_table_find(const vub_id_slot_t *table, size_t capacity,
                             vub_entry_t *const *entries, const char *id,
                             uint32_t hash) {
  if (!table || capacity == 0) {
    return -1;
  }
  size_t mask = capacity - 1;
  size_t slot = (size_t)hash & mask;
  size_t probes;
  for (probes = 0; probes < capacity; probes++) {
    int idx = table[slot].entry_idx;
    if (idx == -1) {
      return -1;
    }
    if (idx >= 0 && table[slot].hash == hash && entries[idx] &&
        strcmp(entries[idx]->id, id) == 0) {
      return idx;
    }
    slot = (slot + 1) & mask;
  }
  return -1;
}

static void vub_id_table_rehash(vub_ctx_t *ctx) {
  vub_id_table_clear(ctx->id_table, ctx->id_table_capacity);
  ctx->id_table_tombstones = 0;
  size_t mask = ctx->id_table_capacity - 1;
  int i;
  for (i = 0; i < ctx->current_count; i++) {
    vub_entry_t *entry = ctx->entries[i];
    if (!entry) {
      continue;
    }
    uint32_t h = murmur3_32(entry->id, (uint32_t)strlen(entry->id), 0);
    size_t slot = (size_t)h & mask;
    while (ctx->id_table[slot].entry_idx >= 0) {
      slot = (slot + 1) & mask;
    }
    ctx->id_table[slot].hash = h;
    ctx->id_table[slot].entry_idx = i;
  }
}

static int vub_id_table_insert_raw(vub_id_slot_t *table, size_t capacity,
                                   size_t *tombstones,
                                   vub_entry_t *const *entries, const char *id,
                                   int entry_idx) {
  uint32_t h = murmur3_32(id, (uint32_t)strlen(id), 0);
  size_t mask = capacity - 1;
  size_t slot = (size_t)h & mask;
  ssize_t first_tomb = -1;
  size_t probes;
  for (probes = 0; probes < capacity; probes++) {
    int idx = table[slot].entry_idx;
    if (idx == -1) {
      size_t target = first_tomb >= 0 ? (size_t)first_tomb : slot;
      if (first_tomb >= 0 && tombstones && *tombstones > 0) {
        (*tombstones)--;
      }
      table[target].hash = h;
      table[target].entry_idx = entry_idx;
      return 0;
    }
    if (idx == -2) {
      if (first_tomb < 0) {
        first_tomb = (ssize_t)slot;
      }
    } else if (table[slot].hash == h && entries[idx] &&
               strcmp(entries[idx]->id, id) == 0) {
      return -1;
    }
    slot = (slot + 1) & mask;
  }
  if (first_tomb >= 0) {
    if (tombstones && *tombstones > 0) {
      (*tombstones)--;
    }
    table[(size_t)first_tomb].hash = h;
    table[(size_t)first_tomb].entry_idx = entry_idx;
    return 0;
  }
  return -1;
}

static void vub_id_table_insert(vub_ctx_t *ctx, const char *id, int entry_idx) {
  if (ctx->id_table_tombstones * 4 >= ctx->id_table_capacity) {
    /* entry_idx is already installed in ctx->entries and indexed by rehash */
    vub_id_table_rehash(ctx);
    return;
  }
  (void)vub_id_table_insert_raw(ctx->id_table, ctx->id_table_capacity,
                                &ctx->id_table_tombstones, ctx->entries, id,
                                entry_idx);
}

static void vub_id_table_update_index(vub_ctx_t *ctx, const char *id,
                                      int new_idx) {
  uint32_t h = murmur3_32(id, (uint32_t)strlen(id), 0);
  size_t mask = ctx->id_table_capacity - 1;
  size_t slot = (size_t)h & mask;
  size_t probes;
  for (probes = 0; probes < ctx->id_table_capacity; probes++) {
    int idx = ctx->id_table[slot].entry_idx;
    if (idx == -1) {
      return;
    }
    if (idx >= 0 && ctx->id_table[slot].hash == h && ctx->entries[idx] &&
        strcmp(ctx->entries[idx]->id, id) == 0) {
      ctx->id_table[slot].entry_idx = new_idx;
      return;
    }
    slot = (slot + 1) & mask;
  }
}

static int vub_id_table_remove(vub_ctx_t *ctx, const char *id) {
  uint32_t h = murmur3_32(id, (uint32_t)strlen(id), 0);
  size_t mask = ctx->id_table_capacity - 1;
  size_t slot = (size_t)h & mask;
  size_t probes;
  for (probes = 0; probes < ctx->id_table_capacity; probes++) {
    int idx = ctx->id_table[slot].entry_idx;
    if (idx == -1) {
      return -1;
    }
    if (idx >= 0 && ctx->id_table[slot].hash == h && ctx->entries[idx] &&
        strcmp(ctx->entries[idx]->id, id) == 0) {
      ctx->id_table[slot].entry_idx = -2;
      ctx->id_table_tombstones++;
      return idx;
    }
    slot = (slot + 1) & mask;
  }
  return -1;
}

static inline float vub_score_segment(vub_metric_t metric, int dimension,
                                      const float *query_vector,
                                      double query_norm,
                                      const vub_segment_t *seg) {
  if (metric == VUB_METRIC_COSINE) {
    return vub_compute_cosine_similarity_with_norms(
        query_vector, seg->vector, dimension, query_norm, seg->vector_norm);
  }
  if (metric == VUB_METRIC_EUCLIDEAN) {
    return vub_compute_euclidean_distance(query_vector, seg->vector, dimension);
  }
  return vub_compute_dot_product(query_vector, seg->vector, dimension);
}

/* apply positive relevance weight so higher boost always improves rank */
static inline float vub_apply_boost(vub_metric_t metric, float raw_score,
                                    float boost) {
  if (boost == 1.0f || boost <= 0.0f) {
    return raw_score;
  }
  double result;
  if (metric == VUB_METRIC_EUCLIDEAN) {
    result = (double)raw_score / (double)boost;
  } else if (raw_score >= 0.0f) {
    result = (double)raw_score * (double)boost;
  } else {
    result = (double)raw_score / (double)boost;
  }
  if (result > (double)FLT_MAX) {
    return FLT_MAX;
  }
  if (result < -(double)FLT_MAX) {
    return -FLT_MAX;
  }
  return (float)result;
}

static void vub_unqueue_hnsw_delta(vub_ctx_t *ctx, int entry_idx) {
  if (entry_idx < 0 || entry_idx >= ctx->max_entries) {
    return;
  }
  int pos = ctx->hnsw_delta_pos[entry_idx];
  if (pos < 0) {
    return;
  }
  int last = --ctx->hnsw_delta_entry_count;
  if (pos != last) {
    int moved_slot = ctx->hnsw_delta_entries[last];
    ctx->hnsw_delta_entries[pos] = moved_slot;
    ctx->hnsw_delta_pos[moved_slot] = pos;
  }
  ctx->hnsw_delta_pos[entry_idx] = -1;
}

static void vub_delta_remove_slot(vub_ctx_t *ctx, int slot) {
  if (slot < 0 || slot >= ctx->max_entries) {
    return;
  }
  vub_entry_t *entry = ctx->entries[slot];
  if (entry && entry->segment_count > 0) {
    if (!entry->in_hnsw) {
      if (ctx->hnsw_delta_nodes >= entry->segment_count) {
        ctx->hnsw_delta_nodes -= entry->segment_count;
      } else {
        ctx->hnsw_delta_nodes = 0;
      }
    } else if (ctx->hnsw_index) {
      if (ctx->hnsw_stale_nodes <= INT_MAX - entry->segment_count) {
        ctx->hnsw_stale_nodes += entry->segment_count;
      } else {
        ctx->hnsw_stale_nodes = INT_MAX;
      }
    }
  }
  vub_unqueue_hnsw_delta(ctx, slot);
}

static void vub_delta_add_slot(vub_ctx_t *ctx, int slot) {
  if (slot < 0 || slot >= ctx->max_entries) {
    return;
  }
  vub_entry_t *entry = ctx->entries[slot];
  if (!entry || entry->in_hnsw || entry->segment_count <= 0) {
    return;
  }
  if (ctx->hnsw_delta_nodes <= INT_MAX - entry->segment_count) {
    ctx->hnsw_delta_nodes += entry->segment_count;
  } else {
    ctx->hnsw_delta_nodes = INT_MAX;
  }
  if (ctx->hnsw_index && ctx->hnsw_delta_pos[slot] < 0) {
    int pos = ctx->hnsw_delta_entry_count++;
    ctx->hnsw_delta_entries[pos] = slot;
    ctx->hnsw_delta_pos[slot] = pos;
  }
}

static void vub_maybe_compact_hnsw(vub_ctx_t *ctx) {
  if (ctx->hnsw_index && ctx->hnsw_delta_nodes == 0 &&
      ctx->hnsw_stale_nodes >= ctx->hnsw_index->node_count) {
    vub_hnsw_index_free(ctx->hnsw_index);
    ctx->hnsw_index = NULL;
    vub_reset_hnsw_delta(ctx);
    return;
  }
  int active_graph_nodes = ctx->hnsw_index ? ctx->hnsw_index->node_count : 0;
  int threshold = ctx->hnsw_delta_limit;
  if (active_graph_nodes / 4 > threshold) {
    threshold = active_graph_nodes / 4;
  }
  int cap = ctx->hnsw_delta_limit <= INT_MAX / 8 ? ctx->hnsw_delta_limit * 8
                                                 : INT_MAX;
  if (threshold > cap) {
    threshold = cap;
  }
  int churn = ctx->hnsw_delta_nodes <= INT_MAX - ctx->hnsw_stale_nodes
                  ? ctx->hnsw_delta_nodes + ctx->hnsw_stale_nodes
                  : INT_MAX;
  if (churn >= threshold) {
    /* opportunistic rebuild; on OOM the live delta queue remains valid */
    (void)vub_rebuild_hnsw(ctx);
  }
}

/* keep insertion order independent of packed entry slot moves */
static void vub_recency_append(vub_ctx_t *ctx, int slot) {
  ctx->recency[slot] =
      (vub_recency_slot_t){.older = ctx->newest_entry, .newer = -1};
  if (ctx->newest_entry >= 0) {
    ctx->recency[ctx->newest_entry].newer = slot;
  } else {
    ctx->oldest_entry = slot;
  }
  ctx->newest_entry = slot;
}

static void vub_recency_remove(vub_ctx_t *ctx, int slot, int last_slot) {
  vub_recency_slot_t removed = ctx->recency[slot];
  if (removed.older >= 0) {
    ctx->recency[removed.older].newer = removed.newer;
  } else {
    ctx->oldest_entry = removed.newer;
  }
  if (removed.newer >= 0) {
    ctx->recency[removed.newer].older = removed.older;
  } else {
    ctx->newest_entry = removed.older;
  }
  if (slot != last_slot) {
    ctx->recency[slot] = ctx->recency[last_slot];
    if (ctx->recency[slot].older >= 0) {
      ctx->recency[ctx->recency[slot].older].newer = slot;
    } else {
      ctx->oldest_entry = slot;
    }
    if (ctx->recency[slot].newer >= 0) {
      ctx->recency[ctx->recency[slot].newer].older = slot;
    } else {
      ctx->newest_entry = slot;
    }
  }
}

vub_ctx_t *vub_init(const vub_config_t *config) {
  if (!config || config->dimension <= 0 || config->max_entries <= 0 ||
      config->metric < VUB_METRIC_COSINE ||
      config->metric > VUB_METRIC_DOT_PRODUCT ||
      config->max_hash_frequency < 0 || config->hnsw_m < 0 ||
      config->hnsw_m == 1 || config->hnsw_m > 64 ||
      config->hnsw_ef_construction < 0 || config->hnsw_ef_construction > 4096 ||
      config->hnsw_ef_search < 0 || config->hnsw_ef_search > 4096 ||
      config->hnsw_delta_limit < 0 || config->hnsw_delta_limit > 1048576 ||
      (config->hnsw_m > 0 && config->hnsw_ef_construction > 0 &&
       config->hnsw_ef_construction < config->hnsw_m) ||
      (size_t)config->dimension > SIZE_MAX / sizeof(float) ||
      (size_t)config->max_entries > SIZE_MAX / sizeof(vub_recency_slot_t) ||
      (size_t)config->max_entries > SIZE_MAX / sizeof(vub_entry_t *)) {
    return NULL;
  }

  vub_math_init();
  vub_ctx_t *ctx = calloc(1, sizeof(vub_ctx_t));
  if (!ctx) {
    return NULL;
  }

  ctx->dimension = config->dimension;
  ctx->max_entries = config->max_entries;
  ctx->metric = config->metric;
  ctx->max_hash_frequency = config->max_hash_frequency;
  ctx->hnsw_m = config->hnsw_m > 0 ? config->hnsw_m : 16;
  ctx->hnsw_ef_construction =
      config->hnsw_ef_construction > 0 ? config->hnsw_ef_construction : 100;
  if (ctx->hnsw_ef_construction < ctx->hnsw_m) {
    ctx->hnsw_ef_construction = ctx->hnsw_m;
  }
  ctx->hnsw_ef_search =
      config->hnsw_ef_search > 0 ? config->hnsw_ef_search : 64;
  ctx->hnsw_delta_limit =
      config->hnsw_delta_limit > 0 ? config->hnsw_delta_limit : 4096;

  ctx->entries = calloc((size_t)config->max_entries, sizeof(vub_entry_t *));
  ctx->recency = malloc((size_t)config->max_entries * sizeof(*ctx->recency));
  ctx->oldest_entry = ctx->newest_entry = -1;
  ctx->id_table =
      vub_id_table_create(config->max_entries, &ctx->id_table_capacity);
  ctx->hnsw_delta_entries =
      malloc((size_t)config->max_entries * sizeof(*ctx->hnsw_delta_entries));
  ctx->hnsw_delta_pos =
      malloc((size_t)config->max_entries * sizeof(*ctx->hnsw_delta_pos));
  ctx->arena = vub_arena_create(4 * 1024 * 1024);

  if (!ctx->entries || !ctx->recency || !ctx->id_table ||
      !ctx->hnsw_delta_entries || !ctx->hnsw_delta_pos || !ctx->arena) {
    vub_arena_destroy(ctx->arena);
    free(ctx->hnsw_delta_pos);
    free(ctx->hnsw_delta_entries);
    free(ctx->id_table);
    free(ctx->entries);
    free(ctx->recency);
    free(ctx);
    return NULL;
  }
  int i;
  for (i = 0; i < config->max_entries; i++) {
    ctx->hnsw_delta_pos[i] = -1;
  }

  return ctx;
}

static int vub_find_writer_idx(const vub_ctx_t *ctx, const char *id) {
  uint32_t h = murmur3_32(id, (uint32_t)strlen(id), 0);
  return vub_id_table_find(ctx->id_table, ctx->id_table_capacity, ctx->entries,
                           id, h);
}

vub_entry_t *vub_find(vub_ctx_t *ctx, const char *id) {
  ctx = vub_read_context(ctx);
  if (!ctx || !id || id[0] == '\0') {
    return NULL;
  }
  int idx = vub_find_writer_idx(ctx, id);
  return idx >= 0 ? ctx->entries[idx] : NULL;
}

int vub_count(vub_ctx_t *ctx) {
  if (!ctx) {
    return 0;
  }
  return ctx->bulk_loading ? ctx->published_count : ctx->current_count;
}

vub_metric_t vub_metric(vub_ctx_t *ctx) {
  if (!ctx) {
    return VUB_METRIC_COSINE;
  }
  return vub_read_context(ctx)->metric;
}

int vub_pending_hnsw_nodes(vub_ctx_t *ctx) {
  if (!ctx) {
    return 0;
  }
  return vub_read_context(ctx)->hnsw_delta_nodes;
}

static int vub_delete_internal(vub_ctx_t *ctx, const char *id) {
  int idx = vub_find_writer_idx(ctx, id);
  if (idx < 0) {
    return -1;
  }
  vub_entry_t *removed = ctx->entries[idx];
  int had_events = removed && removed->event_count > 0;
  int last_idx = ctx->current_count - 1;
  had_events |= ctx->entries[last_idx]->event_count > 0;
  vub_inv_snapshot_t *new_inv = NULL;
  if (!ctx->bulk_loading && had_events &&
      vub_prepare_inv_change(ctx, idx, NULL, &new_inv) != 0) {
    return -2;
  }

  (void)vub_id_table_remove(ctx, id);
  vub_recency_remove(ctx, idx, last_idx);
  if (!ctx->bulk_loading) {
    vub_delta_remove_slot(ctx, idx);
    if (idx != last_idx) {
      vub_delta_remove_slot(ctx, last_idx);
    }
  }
  if (idx != last_idx) {
    vub_entry_t *moved = ctx->entries[last_idx];
    vub_id_table_update_index(ctx, moved->id, idx);
    ctx->entries[idx] = moved;
    if (moved && !ctx->bulk_loading) {
      if (ctx->hnsw_index && moved->segment_count > 0) {
        moved->in_hnsw = 0;
      }
      vub_delta_add_slot(ctx, idx);
    }
  }
  ctx->entries[last_idx] = NULL;
  ctx->current_count--;
  if (!ctx->bulk_loading) {
    ctx->published_count = ctx->current_count;
    if (new_inv) {
      vub_inv_snapshot_free(ctx->inv_snapshot);
      ctx->inv_snapshot = new_inv;
    }
    if (ctx->current_count == 0) {
      vub_hnsw_index_free(ctx->hnsw_index);
      ctx->hnsw_index = NULL;
      vub_reset_hnsw_delta(ctx);
    } else {
      vub_maybe_compact_hnsw(ctx);
    }
  }
  return 0;
}

static int vub_populate_segment(vub_ctx_t *ctx, vub_arena_t *arena,
                                const vub_segment_t *src, vub_segment_t *dst) {
  float *vector_copy =
      vub_arena_alloc(arena, (size_t)ctx->dimension * sizeof(float));
  int8_t *quantized_vector =
      vub_arena_alloc(arena, (size_t)ctx->dimension * sizeof(int8_t));
  if (!vector_copy || !quantized_vector) {
    return -1;
  }
  memcpy(vector_copy, src->vector, (size_t)ctx->dimension * sizeof(float));

  *dst = *src;
  dst->vector = vector_copy;
  dst->quantized_vector = quantized_vector;
  vub_quantize_sq8(vector_copy, quantized_vector, ctx->dimension,
                   &dst->quant_scale, &dst->quantized_norm);
  dst->vector_norm = vub_compute_vector_norm(vector_copy, ctx->dimension);
  if (dst->boost == 0.0f) {
    dst->boost = 1.0f;
  }
  memset(dst->tag, 0, sizeof(dst->tag));
  size_t tag_len = strnlen(src->tag, sizeof(dst->tag) - 1);
  if (tag_len > 0) {
    memcpy(dst->tag, src->tag, tag_len);
  }
  return 0;
}

int vub_insert_segments(vub_ctx_t *ctx, const char *id,
                        const vub_segment_t *segments, int segment_count,
                        const uint8_t *metadata, int metadata_size) {
  if (!ctx || !id || id[0] == '\0' || !segments || segment_count <= 0 ||
      metadata_size < 0 || (metadata_size > 0 && !metadata) ||
      (size_t)segment_count > SIZE_MAX / sizeof(vub_segment_t)) {
    return -3;
  }
  int input_idx;
  for (input_idx = 0; input_idx < segment_count; input_idx++) {
    if (!segments[input_idx].vector ||
        !isfinite(segments[input_idx].start_time) ||
        !isfinite(segments[input_idx].end_time) ||
        !isfinite(segments[input_idx].boost) ||
        segments[input_idx].boost < 0.0f) {
      return -3;
    }
    int input_dim;
    for (input_dim = 0; input_dim < ctx->dimension; input_dim++) {
      if (!isfinite(segments[input_idx].vector[input_dim])) {
        return -3;
      }
    }
  }

  int old_idx = vub_find_writer_idx(ctx, id);
  vub_entry_t *old_entry = old_idx >= 0 ? ctx->entries[old_idx] : NULL;
  int was_update = old_entry != NULL;

  if (!was_update && ctx->current_count >= ctx->max_entries) {
    return -1;
  }

  vub_arena_mark_t arena_mark = vub_arena_mark(ctx->arena);
  vub_entry_t *entry = vub_arena_alloc(ctx->arena, sizeof(vub_entry_t));
  char *id_copy = vub_arena_alloc(ctx->arena, strlen(id) + 1);
  vub_segment_t *segments_copy = vub_arena_alloc(
      ctx->arena, (size_t)segment_count * sizeof(vub_segment_t));
  if (!entry || !id_copy || !segments_copy) {
    vub_arena_rewind(ctx->arena, arena_mark);
    return -2;
  }

  strcpy(id_copy, id);

  int s;
  for (s = 0; s < segment_count; s++) {
    if (vub_populate_segment(ctx, ctx->arena, &segments[s],
                             &segments_copy[s]) != 0) {
      vub_arena_rewind(ctx->arena, arena_mark);
      return -2;
    }
  }

  entry->id = id_copy;
  entry->segments = segments_copy;
  entry->segment_count = segment_count;
  entry->events = NULL;
  entry->event_count = 0;
  entry->in_hnsw = 0;

  if (metadata && metadata_size > 0) {
    uint8_t *meta_copy = vub_arena_alloc(ctx->arena, (size_t)metadata_size);
    if (!meta_copy) {
      vub_arena_rewind(ctx->arena, arena_mark);
      return -2;
    }
    memcpy(meta_copy, metadata, (size_t)metadata_size);
    entry->metadata = meta_copy;
    entry->metadata_size = metadata_size;
  } else {
    entry->metadata = NULL;
    entry->metadata_size = 0;
  }

  vub_inv_snapshot_t *new_inv = NULL;
  if (!ctx->bulk_loading && was_update && old_entry->event_count > 0 &&
      vub_prepare_inv_change(ctx, old_idx, entry, &new_inv) != 0) {
    vub_arena_rewind(ctx->arena, arena_mark);
    return -2;
  }

  int target_idx;
  int ret;
  if (was_update) {
    target_idx = old_idx;
    if (!ctx->bulk_loading) {
      vub_delta_remove_slot(ctx, target_idx);
    }
    ctx->entries[target_idx] = entry;
    ret = 1;
  } else {
    target_idx = ctx->current_count++;
    ctx->entries[target_idx] = entry;
    vub_id_table_insert(ctx, entry->id, target_idx);
    vub_recency_append(ctx, target_idx);
    ret = 0;
  }

  if (!ctx->bulk_loading) {
    ctx->published_count = ctx->current_count;
    if (new_inv) {
      vub_inv_snapshot_free(ctx->inv_snapshot);
      ctx->inv_snapshot = new_inv;
    }
    vub_delta_add_slot(ctx, target_idx);
    vub_maybe_compact_hnsw(ctx);
  }
  return ret;
}

int vub_delete(vub_ctx_t *ctx, const char *id) {
  if (!ctx || !id || id[0] == '\0') {
    return -2;
  }
  return vub_delete_internal(ctx, id);
}

int vub_begin_bulk_load(vub_ctx_t *ctx) {
  if (!ctx || ctx->bulk_loading) {
    return -1;
  }
  vub_ctx_t *snapshot = malloc(sizeof(*snapshot));
  if (!snapshot)
    return -2;
  *snapshot = *ctx;
  snapshot->entries =
      malloc((size_t)(ctx->current_count ? ctx->current_count : 1) *
             sizeof(*snapshot->entries));
  snapshot->recency =
      malloc((size_t)(ctx->current_count ? ctx->current_count : 1) *
             sizeof(*snapshot->recency));
  snapshot->id_table =
      malloc(ctx->id_table_capacity * sizeof(*snapshot->id_table));
  snapshot->hnsw_delta_entries = malloc(
      (size_t)(ctx->hnsw_delta_entry_count ? ctx->hnsw_delta_entry_count : 1) *
      sizeof(*snapshot->hnsw_delta_entries));
  if (!snapshot->entries || !snapshot->recency || !snapshot->id_table ||
      !snapshot->hnsw_delta_entries) {
    vub_read_snapshot_free(snapshot);
    return -2;
  }
  memcpy(snapshot->entries, ctx->entries,
         (size_t)ctx->current_count * sizeof(*snapshot->entries));
  memcpy(snapshot->recency, ctx->recency,
         (size_t)ctx->current_count * sizeof(*snapshot->recency));
  memcpy(snapshot->id_table, ctx->id_table,
         ctx->id_table_capacity * sizeof(*snapshot->id_table));
  memcpy(snapshot->hnsw_delta_entries, ctx->hnsw_delta_entries,
         (size_t)ctx->hnsw_delta_entry_count *
             sizeof(*snapshot->hnsw_delta_entries));
  ctx->read_snapshot = snapshot;
  ctx->published_count = ctx->current_count;
  ctx->bulk_loading = 1;
  return 0;
}

int vub_end_bulk_load(vub_ctx_t *ctx) {
  if (!ctx || !ctx->bulk_loading) {
    return -1;
  }
  vub_hnsw_index_t *hnsw = NULL;
  vub_inv_snapshot_t *inv = NULL;
  if (vub_prepare_indexes(ctx, &hnsw, &inv) != 0) {
    return -2;
  }
  vub_read_snapshot_free(ctx->read_snapshot);
  ctx->read_snapshot = NULL;
  vub_publish_indexes(ctx, hnsw, inv);
  ctx->published_count = ctx->current_count;
  ctx->bulk_loading = 0;
  return 0;
}

int vub_compact_index(vub_ctx_t *ctx) {
  if (!ctx) {
    return -1;
  }
  if (ctx->bulk_loading) {
    return -3;
  }
  return vub_rebuild_hnsw(ctx) == 0 ? 0 : -2;
}

/* score buffer and bounded top-k heap helpers */
typedef struct {
  int entry_idx;
  int segment_idx;
  uint64_t order;
  float score;
} temp_score_t;

static int temp_score_tiebreak(const temp_score_t *ta, const temp_score_t *tb) {
  if (ta->order != tb->order) {
    return (ta->order > tb->order) - (ta->order < tb->order);
  }
  if (ta->entry_idx != tb->entry_idx) {
    return (ta->entry_idx > tb->entry_idx) - (ta->entry_idx < tb->entry_idx);
  }
  return (ta->segment_idx > tb->segment_idx) -
         (ta->segment_idx < tb->segment_idx);
}

static int compare_scores_desc(const void *a, const void *b) {
  const temp_score_t *ta = (const temp_score_t *)a;
  const temp_score_t *tb = (const temp_score_t *)b;
  if (ta->score != tb->score) {
    return (tb->score > ta->score) - (tb->score < ta->score);
  }
  return temp_score_tiebreak(ta, tb);
}

static int compare_scores_asc(const void *a, const void *b) {
  const temp_score_t *ta = (const temp_score_t *)a;
  const temp_score_t *tb = (const temp_score_t *)b;
  if (ta->score != tb->score) {
    return (ta->score > tb->score) - (ta->score < tb->score);
  }
  return temp_score_tiebreak(ta, tb);
}

static int temp_score_is_better(vub_metric_t metric, const temp_score_t *a,
                                const temp_score_t *b) {
  if (a->score != b->score) {
    return metric == VUB_METRIC_EUCLIDEAN ? a->score < b->score
                                          : a->score > b->score;
  }
  return temp_score_tiebreak(a, b) < 0;
}

/* maintain a heap whose root is the worst retained score */
static void temp_score_heap_down(temp_score_t *scores, int count, int root,
                                 vub_metric_t metric) {
  while (1) {
    int worst = root;
    int left = root * 2 + 1;
    int right = left + 1;
    if (left < count &&
        temp_score_is_better(metric, &scores[worst], &scores[left])) {
      worst = left;
    }
    if (right < count &&
        temp_score_is_better(metric, &scores[worst], &scores[right])) {
      worst = right;
    }
    if (worst == root) {
      return;
    }
    temp_score_t tmp = scores[root];
    scores[root] = scores[worst];
    scores[worst] = tmp;
    root = worst;
  }
}

static void vub_top_k_push(temp_score_t *heap, int *count, int top_k,
                           temp_score_t item, vub_metric_t metric) {
  if (*count < top_k) {
    heap[(*count)++] = item;
    if (*count == top_k) {
      int i;
      for (i = top_k / 2 - 1; i >= 0; i--) {
        temp_score_heap_down(heap, top_k, i, metric);
      }
    }
  } else if (temp_score_is_better(metric, &item, &heap[0])) {
    heap[0] = item;
    temp_score_heap_down(heap, top_k, 0, metric);
  }
}

static void vub_sort_top_scores(temp_score_t *scores, int count,
                                vub_metric_t metric) {
  if (count > 1) {
    qsort(scores, (size_t)count, sizeof(*scores),
          metric == VUB_METRIC_EUCLIDEAN ? compare_scores_asc
                                         : compare_scores_desc);
  }
}

static int vub_retain_top_scores(temp_score_t *scores, int score_count,
                                 int top_k, vub_metric_t metric) {
  int retained = score_count < top_k ? score_count : top_k;
  if (retained <= 0) {
    return 0;
  }

  int i;
  for (i = retained / 2 - 1; i >= 0; i--) {
    temp_score_heap_down(scores, retained, i, metric);
  }
  for (i = retained; i < score_count; i++) {
    if (temp_score_is_better(metric, &scores[i], &scores[0])) {
      scores[0] = scores[i];
      temp_score_heap_down(scores, retained, 0, metric);
    }
  }

  vub_sort_top_scores(scores, retained, metric);
  return retained;
}

static int vub_valid_query_args(vub_ctx_t *ctx, const float *query_vector,
                                int top_k, vub_query_result_t *results) {
  if (!ctx || !query_vector || top_k <= 0 || !results) {
    return 0;
  }
  int d;
  for (d = 0; d < ctx->dimension; d++) {
    if (!isfinite(query_vector[d])) {
      return 0;
    }
  }
  return 1;
}

void vub_query_result_free(vub_query_result_t *result) {
  if (!result) {
    return;
  }
  free(result->id);
  free(result->metadata);
  memset(result, 0, sizeof(*result));
}

void vub_query_results_free(vub_query_result_t *results, int count) {
  if (!results || count <= 0) {
    return;
  }
  int i;
  for (i = 0; i < count; i++) {
    vub_query_result_free(&results[i]);
  }
}

static int vub_result_set_identity(vub_query_result_t *result, const char *id,
                                   const uint8_t *metadata, int metadata_size) {
  result->id = strdup(id);
  if (!result->id) {
    return -1;
  }
  result->metadata = NULL;
  result->metadata_size = 0;
  if (metadata && metadata_size > 0) {
    result->metadata = malloc((size_t)metadata_size);
    if (!result->metadata) {
      free(result->id);
      result->id = NULL;
      return -1;
    }
    memcpy(result->metadata, metadata, (size_t)metadata_size);
    result->metadata_size = metadata_size;
  }
  return 0;
}

static int vub_materialize_results(const vub_ctx_t *ctx,
                                   const temp_score_t *scores, int count,
                                   vub_query_result_t *results) {
  int i;
  for (i = 0; i < count; i++) {
    int entry_idx = scores[i].entry_idx;
    int seg_idx = scores[i].segment_idx;
    vub_entry_t *entry = ctx->entries[entry_idx];
    vub_segment_t *seg = &entry->segments[seg_idx];

    memset(&results[i], 0, sizeof(results[i]));
    if (vub_result_set_identity(&results[i], entry->id, entry->metadata,
                                entry->metadata_size) != 0) {
      vub_query_results_free(results, i);
      return -2;
    }
    results[i].score = scores[i].score;
    results[i].start_time = seg->start_time;
    results[i].end_time = seg->end_time;
    results[i].start_offset = seg->start_offset;
    results[i].end_offset = seg->end_offset;
    results[i].start_line = seg->start_line;
    results[i].start_col = seg->start_col;
    results[i].end_line = seg->end_line;
    results[i].end_col = seg->end_col;
  }
  return count;
}

int vub_query_exact(vub_ctx_t *ctx, const float *query_vector,
                    const char *filter_tag, int top_k,
                    vub_query_result_t *results) {
  if (!vub_valid_query_args(ctx, query_vector, top_k, results)) {
    return -1;
  }
  return vub_query_recent(ctx, query_vector, filter_tag, top_k, 0.0f, results);
}

int vub_query(vub_ctx_t *ctx, const float *query_vector, const char *filter_tag,
              int top_k, vub_query_result_t *results) {
  return vub_query_exact(ctx, query_vector, filter_tag, top_k, results);
}

int vub_query_recent(vub_ctx_t *ctx, const float *query_vector,
                     const char *filter_tag, int top_k,
                     float early_term_threshold, vub_query_result_t *results) {
  ctx = vub_read_context(ctx);
  if (!vub_valid_query_args(ctx, query_vector, top_k, results) ||
      !isfinite(early_term_threshold)) {
    return -1;
  }
  if (filter_tag && filter_tag[0] == '\0') {
    filter_tag = NULL;
  }

  int entry_count = ctx->current_count;
  if (entry_count == 0) {
    return 0;
  }

  temp_score_t stack_heap[VUB_STACK_TOP_K];
  temp_score_t *heap = stack_heap;
  if (top_k > VUB_STACK_TOP_K) {
    if ((size_t)top_k > SIZE_MAX / sizeof(*heap)) {
      return -2;
    }
    heap = malloc((size_t)top_k * sizeof(*heap));
    if (!heap) {
      return -2;
    }
  }

  double query_norm =
      ctx->metric == VUB_METRIC_COSINE
          ? vub_compute_vector_norm(query_vector, ctx->dimension)
          : 0.0;
  int retained = 0;
  int early_terminated = 0;
  uint64_t visit_order = 0;
  int e, s;

  for (e = ctx->newest_entry; e >= 0 && !early_terminated;
       e = ctx->recency[e].older) {
    vub_entry_t *entry = ctx->entries[e];
    for (s = entry->segment_count - 1; s >= 0; s--) {
      vub_segment_t *seg = &entry->segments[s];
      if (filter_tag && strcmp(seg->tag, filter_tag) != 0) {
        continue;
      }

      float raw_score = vub_score_segment(ctx->metric, ctx->dimension,
                                          query_vector, query_norm, seg);
      float score = vub_apply_boost(ctx->metric, raw_score, seg->boost);
      temp_score_t item = {.entry_idx = e,
                           .segment_idx = s,
                           .order = visit_order++,
                           .score = score};
      vub_top_k_push(heap, &retained, top_k, item, ctx->metric);

      if (early_term_threshold > 0.0f) {
        int matched = ctx->metric == VUB_METRIC_EUCLIDEAN
                          ? (score <= early_term_threshold)
                          : (score >= early_term_threshold);
        if (matched) {
          early_terminated = 1;
          break;
        }
      }
    }
  }

  int out_count = 0;
  if (retained > 0) {
    vub_sort_top_scores(heap, retained, ctx->metric);
    out_count = vub_materialize_results(ctx, heap, retained, results);
  }
  if (heap != stack_heap) {
    free(heap);
  }
  return out_count;
}

/* Binary persistence with a versioned signature and fixed-width integers. */
static int vub_write_bytes(FILE *f, const void *data, size_t size) {
  return size == 0 || fwrite(data, 1, size, f) == size;
}

int vub_save(vub_ctx_t *ctx, const char *filepath) {
  ctx = vub_read_context(ctx);
  FILE *f = NULL;
  int i, s, e;

  if (!ctx || !filepath || filepath[0] == '\0') {
    return -1;
  }

  size_t path_len = strlen(filepath);
  if (path_len > SIZE_MAX - 32) {
    return -1;
  }
  char *temp_path = malloc(path_len + 32);
  if (!temp_path) {
    return -1;
  }
  snprintf(temp_path, path_len + 32, "%s.tmp.XXXXXX", filepath);
  int temp_fd = mkstemp(temp_path);
  if (temp_fd < 0) {
    free(temp_path);
    return -1;
  }
  f = fdopen(temp_fd, "wb");
  if (!f) {
    close(temp_fd);
    unlink(temp_path);
    free(temp_path);
    return -1;
  }

  int32_t dim32 = (int32_t)ctx->dimension;
  int32_t metric32 = (int32_t)ctx->metric;
  int32_t count32 = (int32_t)ctx->current_count;
  if (!vub_write_bytes(f, VUB_FILE_MAGIC, sizeof(VUB_FILE_MAGIC) - 1) ||
      !vub_write_bytes(f, &dim32, sizeof(dim32)) ||
      !vub_write_bytes(f, &metric32, sizeof(metric32)) ||
      !vub_write_bytes(f, &count32, sizeof(count32))) {
    goto save_failed;
  }

  for (i = ctx->oldest_entry; i >= 0; i = ctx->recency[i].newer) {
    vub_entry_t *entry = ctx->entries[i];
    size_t raw_id_len = strlen(entry->id);
    if (raw_id_len > (size_t)INT32_MAX) {
      goto save_failed;
    }
    int32_t id_len = (int32_t)raw_id_len;
    int32_t seg_count = (int32_t)entry->segment_count;
    int32_t ev_count = (int32_t)entry->event_count;
    int32_t meta_size = (int32_t)entry->metadata_size;
    if (!vub_write_bytes(f, &id_len, sizeof(id_len)) ||
        !vub_write_bytes(f, entry->id, (size_t)id_len) ||
        !vub_write_bytes(f, &seg_count, sizeof(seg_count)) ||
        !vub_write_bytes(f, &ev_count, sizeof(ev_count)) ||
        !vub_write_bytes(f, &meta_size, sizeof(meta_size))) {
      goto save_failed;
    }

    if (entry->metadata_size > 0 &&
        !vub_write_bytes(f, entry->metadata, (size_t)entry->metadata_size)) {
      goto save_failed;
    }

    for (s = 0; s < entry->segment_count; s++) {
      vub_segment_t *seg = &entry->segments[s];
      int32_t start_offset = (int32_t)seg->start_offset;
      int32_t end_offset = (int32_t)seg->end_offset;
      int32_t start_line = (int32_t)seg->start_line;
      int32_t start_col = (int32_t)seg->start_col;
      int32_t end_line = (int32_t)seg->end_line;
      int32_t end_col = (int32_t)seg->end_col;
      if (!vub_write_bytes(f, seg->vector,
                           (size_t)ctx->dimension * sizeof(float)) ||
          !vub_write_bytes(f, &seg->start_time, sizeof(seg->start_time)) ||
          !vub_write_bytes(f, &seg->end_time, sizeof(seg->end_time)) ||
          !vub_write_bytes(f, &start_offset, sizeof(start_offset)) ||
          !vub_write_bytes(f, &end_offset, sizeof(end_offset)) ||
          !vub_write_bytes(f, &start_line, sizeof(start_line)) ||
          !vub_write_bytes(f, &start_col, sizeof(start_col)) ||
          !vub_write_bytes(f, &end_line, sizeof(end_line)) ||
          !vub_write_bytes(f, &end_col, sizeof(end_col)) ||
          !vub_write_bytes(f, &seg->boost, sizeof(seg->boost)) ||
          !vub_write_bytes(f, seg->tag, sizeof(seg->tag))) {
        goto save_failed;
      }
    }

    for (e = 0; e < entry->event_count; e++) {
      vub_seq_event_t *ev = &entry->events[e];
      if (!vub_write_bytes(f, &ev->feature_hash, sizeof(ev->feature_hash)) ||
          !vub_write_bytes(f, &ev->timestamp, sizeof(ev->timestamp))) {
        goto save_failed;
      }
    }
  }

  if (fflush(f) != 0 || fsync(fileno(f)) != 0) {
    goto save_failed;
  }
  if (fclose(f) != 0) {
    f = NULL;
    goto save_failed;
  }
  f = NULL;
  if (rename(temp_path, filepath) != 0) {
    goto save_failed;
  }
  free(temp_path);
  return 0;

save_failed:
  if (f) {
    fclose(f);
  }
  unlink(temp_path);
  free(temp_path);
  return -2;
}

#define VUB_LOAD_BUF_SIZE 16384

typedef struct {
  int fd;
  uint8_t *buf;
  size_t cap;
  size_t pos;
  size_t len;
  size_t remaining;
  int io_error;
} vub_file_reader_t;

static int vub_read_bytes(vub_file_reader_t *reader, void *out, size_t size) {
  if (size > reader->remaining) {
    return 0;
  }
  uint8_t *dst = (uint8_t *)out;
  size_t left = size;
  while (left > 0) {
    size_t avail = reader->len - reader->pos;
    if (avail == 0) {
      ssize_t n;
      do {
        n = read(reader->fd, reader->buf, reader->cap);
      } while (n < 0 && errno == EINTR);
      if (n < 0) {
        reader->io_error = 1;
        return 0;
      }
      if (n == 0) {
        return 0;
      }
      reader->pos = 0;
      reader->len = (size_t)n;
      avail = reader->len;
    }
    size_t chunk = left < avail ? left : avail;
    if (dst) {
      memcpy(dst, reader->buf + reader->pos, chunk);
      dst += chunk;
    }
    reader->pos += chunk;
    reader->remaining -= chunk;
    left -= chunk;
  }
  return 1;
}

static int vub_reader_at_eof(vub_file_reader_t *reader) {
  if (reader->remaining != 0 || reader->pos != reader->len) {
    return 0;
  }
  uint8_t extra = 0;
  ssize_t n;
  do {
    n = read(reader->fd, &extra, 1);
  } while (n < 0 && errno == EINTR);
  if (n < 0) {
    reader->io_error = 1;
    return 0;
  }
  return n == 0;
}

int vub_load(vub_ctx_t *ctx, const char *filepath) {
  int i, s, e;

  if (!ctx || !filepath || filepath[0] == '\0' || ctx->bulk_loading) {
    return -1;
  }

  /* open non-blocking so FIFOs are rejected by fstat without hanging */
  int fd = open(filepath, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
  if (fd < 0) {
    return -1;
  }

  struct stat st;
  if (fstat(fd, &st) < 0 || !S_ISREG(st.st_mode) ||
      st.st_size < (off_t)(sizeof(VUB_FILE_MAGIC) - 1 + 3 * sizeof(int32_t)) ||
      (uint64_t)st.st_size > (uint64_t)SIZE_MAX) {
    close(fd);
    return -2;
  }
  int flags = fcntl(fd, F_GETFL);
  if (flags >= 0 && (flags & O_NONBLOCK)) {
    (void)fcntl(fd, F_SETFL, flags & ~O_NONBLOCK);
  }

  uint8_t *io_buf = malloc(VUB_LOAD_BUF_SIZE);
  if (!io_buf) {
    close(fd);
    return -5;
  }

  vub_file_reader_t reader;
  reader.fd = fd;
  reader.buf = io_buf;
  reader.cap = VUB_LOAD_BUF_SIZE;
  reader.pos = 0;
  reader.len = 0;
  reader.remaining = (size_t)st.st_size;
  reader.io_error = 0;

  char magic[sizeof(VUB_FILE_MAGIC) - 1];
  int32_t dim32 = 0, metric32 = 0, count32 = 0;
  if (!vub_read_bytes(&reader, magic, sizeof(magic)) ||
      memcmp(magic, VUB_FILE_MAGIC, sizeof(magic)) != 0 ||
      !vub_read_bytes(&reader, &dim32, sizeof(dim32)) ||
      !vub_read_bytes(&reader, &metric32, sizeof(metric32)) ||
      !vub_read_bytes(&reader, &count32, sizeof(count32)) ||
      dim32 != ctx->dimension || metric32 < VUB_METRIC_COSINE ||
      metric32 > VUB_METRIC_DOT_PRODUCT || count32 < 0 ||
      count32 > ctx->max_entries) {
    free(io_buf);
    close(fd);
    return reader.io_error ? -3 : -4;
  }
  int dim = (int)dim32;
  int metric = (int)metric32;
  int count = (int)count32;

  size_t fixed_seg_bytes =
      2 * sizeof(float) + 6 * sizeof(int32_t) + sizeof(float) + 32;
  size_t event_bytes = sizeof(uint32_t) + sizeof(float);
  size_t min_entry_bytes = 4 * sizeof(int32_t) + 1;
  if ((size_t)dim > (SIZE_MAX - fixed_seg_bytes) / sizeof(float) ||
      (size_t)count > reader.remaining / min_entry_bytes) {
    free(io_buf);
    close(fd);
    return -4;
  }
  size_t seg_bytes = (size_t)dim * sizeof(float) + fixed_seg_bytes;

  vub_arena_t *new_arena = vub_arena_create(4 * 1024 * 1024);
  vub_entry_t **new_entries =
      calloc((size_t)ctx->max_entries, sizeof(*new_entries));
  size_t new_id_cap = 0;
  vub_id_slot_t *new_id_table =
      vub_id_table_create(ctx->max_entries, &new_id_cap);
  if (!new_arena || !new_entries || !new_id_table) {
    vub_arena_destroy(new_arena);
    free(new_entries);
    free(new_id_table);
    free(io_buf);
    close(fd);
    return -5;
  }
  int loaded_count = 0;
  int load_err = -5;

  for (i = 0; i < count; i++) {
    int32_t id_len32 = 0;
    if (!vub_read_bytes(&reader, &id_len32, sizeof(id_len32)) ||
        id_len32 <= 0 || (size_t)id_len32 > reader.remaining) {
      load_err = reader.io_error ? -3 : -4;
      goto load_failed;
    }
    int id_len = (int)id_len32;

    char *id = vub_arena_alloc(new_arena, (size_t)id_len + 1);
    if (!id)
      goto load_failed;
    if (!vub_read_bytes(&reader, id, (size_t)id_len)) {
      load_err = reader.io_error ? -3 : -4;
      goto load_failed;
    }
    id[id_len] = '\0';
    if (id[0] == '\0' || (int)strlen(id) != id_len) {
      load_err = -4;
      goto load_failed;
    }

    int32_t seg_count32 = 0, ev_count32 = 0, meta_size32 = 0;
    if (!vub_read_bytes(&reader, &seg_count32, sizeof(seg_count32)) ||
        !vub_read_bytes(&reader, &ev_count32, sizeof(ev_count32)) ||
        !vub_read_bytes(&reader, &meta_size32, sizeof(meta_size32)) ||
        seg_count32 < 0 || ev_count32 < 0 || meta_size32 < 0 ||
        (size_t)meta_size32 > reader.remaining ||
        (size_t)seg_count32 >
            (reader.remaining - (size_t)meta_size32) / seg_bytes ||
        (size_t)ev_count32 > (reader.remaining - (size_t)meta_size32 -
                              (size_t)seg_count32 * seg_bytes) /
                                 event_bytes) {
      load_err = reader.io_error ? -3 : -4;
      goto load_failed;
    }
    int segment_count = (int)seg_count32;
    int event_count = (int)ev_count32;
    int metadata_size = (int)meta_size32;

    uint8_t *metadata = NULL;
    if (metadata_size > 0) {
      metadata = vub_arena_alloc(new_arena, (size_t)metadata_size);
      if (!metadata)
        goto load_failed;
      if (!vub_read_bytes(&reader, metadata, (size_t)metadata_size)) {
        load_err = reader.io_error ? -3 : -4;
        goto load_failed;
      }
    }

    vub_segment_t *segments = NULL;
    if (segment_count > 0) {
      if ((size_t)segment_count > SIZE_MAX / sizeof(vub_segment_t)) {
        load_err = -4;
        goto load_failed;
      }
      segments = vub_arena_alloc(new_arena,
                                 (size_t)segment_count * sizeof(vub_segment_t));
      if (!segments)
        goto load_failed;

      for (s = 0; s < segment_count; s++) {
        memset(&segments[s], 0, sizeof(segments[s]));
        segments[s].vector =
            vub_arena_alloc(new_arena, (size_t)dim * sizeof(float));
        int8_t *quantized_vector =
            vub_arena_alloc(new_arena, (size_t)dim * sizeof(int8_t));
        if (!segments[s].vector || !quantized_vector)
          goto load_failed;

        int32_t so = 0, eo = 0, sl = 0, sc = 0, el = 0, ec = 0;
        if (!vub_read_bytes(&reader, segments[s].vector,
                            (size_t)dim * sizeof(float)) ||
            !vub_read_bytes(&reader, &segments[s].start_time,
                            sizeof(segments[s].start_time)) ||
            !vub_read_bytes(&reader, &segments[s].end_time,
                            sizeof(segments[s].end_time)) ||
            !vub_read_bytes(&reader, &so, sizeof(so)) ||
            !vub_read_bytes(&reader, &eo, sizeof(eo)) ||
            !vub_read_bytes(&reader, &sl, sizeof(sl)) ||
            !vub_read_bytes(&reader, &sc, sizeof(sc)) ||
            !vub_read_bytes(&reader, &el, sizeof(el)) ||
            !vub_read_bytes(&reader, &ec, sizeof(ec)) ||
            !vub_read_bytes(&reader, &segments[s].boost,
                            sizeof(segments[s].boost)) ||
            !vub_read_bytes(&reader, segments[s].tag,
                            sizeof(segments[s].tag))) {
          load_err = reader.io_error ? -3 : -4;
          goto load_failed;
        }
        size_t tag_len = strnlen(segments[s].tag, sizeof(segments[s].tag) - 1);
        memset(segments[s].tag + tag_len, 0, sizeof(segments[s].tag) - tag_len);

        segments[s].start_offset = (int)so;
        segments[s].end_offset = (int)eo;
        segments[s].start_line = (int)sl;
        segments[s].start_col = (int)sc;
        segments[s].end_line = (int)el;
        segments[s].end_col = (int)ec;

        if (!isfinite(segments[s].start_time) ||
            !isfinite(segments[s].end_time) || !isfinite(segments[s].boost) ||
            segments[s].boost < 0.0f) {
          load_err = -4;
          goto load_failed;
        }
        if (segments[s].boost == 0.0f) {
          segments[s].boost = 1.0f;
        }

        int d;
        for (d = 0; d < dim; d++) {
          if (!isfinite(segments[s].vector[d])) {
            load_err = -4;
            goto load_failed;
          }
        }

        segments[s].quantized_vector = quantized_vector;
        vub_quantize_sq8(segments[s].vector, quantized_vector, dim,
                         &segments[s].quant_scale, &segments[s].quantized_norm);
        segments[s].vector_norm =
            vub_compute_vector_norm(segments[s].vector, dim);
      }
    }

    vub_seq_event_t *events = NULL;
    if (event_count > 0) {
      if ((size_t)event_count > SIZE_MAX / sizeof(vub_seq_event_t)) {
        load_err = -4;
        goto load_failed;
      }
      events = vub_arena_alloc(new_arena,
                               (size_t)event_count * sizeof(vub_seq_event_t));
      if (!events)
        goto load_failed;

      for (e = 0; e < event_count; e++) {
        if (!vub_read_bytes(&reader, &events[e].feature_hash,
                            sizeof(events[e].feature_hash)) ||
            !vub_read_bytes(&reader, &events[e].timestamp,
                            sizeof(events[e].timestamp)) ||
            !isfinite(events[e].timestamp)) {
          load_err = reader.io_error ? -3 : -4;
          goto load_failed;
        }
      }
    }

    vub_entry_t *entry = vub_arena_alloc(new_arena, sizeof(vub_entry_t));
    if (!entry) {
      goto load_failed;
    }
    entry->id = id;
    entry->segments = segments;
    entry->segment_count = segment_count;
    entry->events = events;
    entry->event_count = event_count;
    entry->metadata = metadata;
    entry->metadata_size = metadata_size;
    entry->in_hnsw = 0;

    new_entries[loaded_count] = entry;
    if (vub_id_table_insert_raw(new_id_table, new_id_cap, NULL, new_entries, id,
                                loaded_count) != 0) {
      load_err = -4;
      goto load_failed;
    }
    loaded_count++;
  }
  if (!vub_reader_at_eof(&reader)) {
    load_err = reader.io_error ? -3 : -4;
    goto load_failed;
  }
  close(fd);
  fd = -1;
  free(io_buf);
  io_buf = NULL;

  vub_ctx_t staged = *ctx;
  staged.entries = new_entries;
  staged.current_count = loaded_count;
  staged.metric = (vub_metric_t)metric;
  vub_hnsw_index_t *new_hnsw = NULL;
  vub_inv_snapshot_t *new_inv = NULL;
  if (vub_prepare_indexes(&staged, &new_hnsw, &new_inv) != 0) {
    goto load_failed;
  }

  vub_arena_destroy(ctx->arena);
  ctx->arena = new_arena;
  free(ctx->entries);
  ctx->entries = new_entries;
  free(ctx->id_table);
  ctx->id_table = new_id_table;
  ctx->id_table_capacity = new_id_cap;
  ctx->id_table_tombstones = 0;
  ctx->current_count = loaded_count;
  ctx->published_count = loaded_count;
  ctx->metric = (vub_metric_t)metric;

  ctx->oldest_entry = ctx->newest_entry = -1;
  for (i = 0; i < loaded_count; i++) {
    vub_recency_append(ctx, i);
  }

  vub_publish_indexes(ctx, new_hnsw, new_inv);
  return 0;

load_failed:
  vub_arena_destroy(new_arena);
  free(new_entries);
  free(new_id_table);
  free(io_buf);
  if (fd >= 0) {
    close(fd);
  }
  return load_err;
}

void vub_destroy(vub_ctx_t *ctx) {
  if (!ctx)
    return;

  vub_read_snapshot_free(ctx->read_snapshot);
  vub_hnsw_index_free(ctx->hnsw_index);
  vub_inv_snapshot_free(ctx->inv_snapshot);

  free(ctx->hnsw_delta_pos);
  free(ctx->hnsw_delta_entries);
  free(ctx->id_table);
  free(ctx->entries);
  free(ctx->recency);
  vub_arena_destroy(ctx->arena);
  free(ctx);
}

int vub_insert_sequence(vub_ctx_t *ctx, const char *id,
                        const vub_seq_event_t *events, int event_count) {
  if (!ctx || !id || id[0] == '\0' || !events || event_count <= 0 ||
      (size_t)event_count > SIZE_MAX / sizeof(vub_seq_event_t)) {
    return -3;
  }
  int input_event;
  for (input_event = 0; input_event < event_count; input_event++) {
    if (!isfinite(events[input_event].timestamp)) {
      return -3;
    }
  }

  int old_idx = vub_find_writer_idx(ctx, id);
  vub_entry_t *old_entry = old_idx >= 0 ? ctx->entries[old_idx] : NULL;
  int was_update = old_entry != NULL;

  if (!was_update && ctx->current_count >= ctx->max_entries) {
    return -1;
  }

  vub_arena_mark_t arena_mark = vub_arena_mark(ctx->arena);
  vub_entry_t *entry = vub_arena_alloc(ctx->arena, sizeof(vub_entry_t));
  char *id_copy = vub_arena_alloc(ctx->arena, strlen(id) + 1);
  vub_seq_event_t *events_copy = vub_arena_alloc(
      ctx->arena, (size_t)event_count * sizeof(vub_seq_event_t));
  if (!entry || !id_copy || !events_copy) {
    vub_arena_rewind(ctx->arena, arena_mark);
    return -2;
  }

  strcpy(id_copy, id);
  memcpy(events_copy, events, (size_t)event_count * sizeof(vub_seq_event_t));

  entry->id = id_copy;
  entry->segments = NULL;
  entry->segment_count = 0;
  entry->events = events_copy;
  entry->event_count = event_count;
  entry->metadata = NULL;
  entry->metadata_size = 0;
  entry->in_hnsw = 1;

  vub_inv_snapshot_t *new_inv = NULL;
  if (!ctx->bulk_loading &&
      vub_prepare_inv_change(ctx, was_update ? old_idx : ctx->current_count,
                             entry, &new_inv) != 0) {
    vub_arena_rewind(ctx->arena, arena_mark);
    return -2;
  }

  int target_idx;
  int ret;
  if (was_update) {
    target_idx = old_idx;
    if (!ctx->bulk_loading) {
      vub_delta_remove_slot(ctx, target_idx);
    }
    ctx->entries[target_idx] = entry;
    ret = 1;
  } else {
    target_idx = ctx->current_count++;
    ctx->entries[target_idx] = entry;
    vub_id_table_insert(ctx, entry->id, target_idx);
    vub_recency_append(ctx, target_idx);
    ret = 0;
  }

  if (!ctx->bulk_loading) {
    ctx->published_count = ctx->current_count;
    vub_inv_snapshot_free(ctx->inv_snapshot);
    ctx->inv_snapshot = new_inv;
    if (ctx->hnsw_stale_nodes > 0) {
      vub_maybe_compact_hnsw(ctx);
    }
  }
  return ret;
}

typedef struct {
  int entry_idx;
  int64_t time_bin;
  uint64_t count;
} local_bin_match_t;

static int compare_bin_matches_desc(const void *a, const void *b) {
  const local_bin_match_t *ma = (const local_bin_match_t *)a;
  const local_bin_match_t *mb = (const local_bin_match_t *)b;
  if (mb->count != ma->count) {
    return mb->count > ma->count ? 1 : -1;
  }
  if (ma->entry_idx != mb->entry_idx) {
    return (ma->entry_idx > mb->entry_idx) - (ma->entry_idx < mb->entry_idx);
  }
  return (ma->time_bin > mb->time_bin) - (ma->time_bin < mb->time_bin);
}

static uint32_t match_bin_hash(int entry_idx, int64_t time_bin) {
  uint64_t bits = (uint64_t)time_bin;
  uint32_t bin_hash = murmur3_32_int((uint32_t)bits, (uint32_t)(bits >> 32));
  return murmur3_32_int((uint32_t)entry_idx, bin_hash);
}

static void match_table_init_slots(local_bin_match_t *table, int capacity) {
  int i;
  for (i = 0; i < capacity; i++) {
    table[i].entry_idx = -1;
    table[i].time_bin = 0;
    table[i].count = 0;
  }
}

static int match_table_insert(local_bin_match_t **table_ptr, int *capacity_ptr,
                              int *count_ptr, int entry_idx, int64_t time_bin,
                              uint64_t votes) {
  int capacity = *capacity_ptr;
  if ((size_t)(*count_ptr + 1) * 10 >= (size_t)capacity * 7) {
    if (capacity > INT_MAX / 2) {
      return -1;
    }
    int new_capacity = capacity * 2;
    if ((size_t)new_capacity > SIZE_MAX / sizeof(local_bin_match_t)) {
      return -1;
    }
    local_bin_match_t *new_table =
        malloc((size_t)new_capacity * sizeof(*new_table));
    if (!new_table) {
      return -1;
    }
    match_table_init_slots(new_table, new_capacity);
    int i;
    for (i = 0; i < capacity; i++) {
      if ((*table_ptr)[i].entry_idx < 0) {
        continue;
      }
      size_t slot = (size_t)match_bin_hash((*table_ptr)[i].entry_idx,
                                           (*table_ptr)[i].time_bin) &
                    (size_t)(new_capacity - 1);
      while (new_table[slot].entry_idx >= 0) {
        slot = (slot + 1) & (size_t)(new_capacity - 1);
      }
      new_table[slot] = (*table_ptr)[i];
    }
    free(*table_ptr);
    *table_ptr = new_table;
    *capacity_ptr = new_capacity;
    capacity = new_capacity;
  }

  size_t slot =
      (size_t)match_bin_hash(entry_idx, time_bin) & (size_t)(capacity - 1);
  while ((*table_ptr)[slot].entry_idx >= 0) {
    if ((*table_ptr)[slot].entry_idx == entry_idx &&
        (*table_ptr)[slot].time_bin == time_bin) {
      /* bounded by query_event_count * posting_count */
      (*table_ptr)[slot].count += votes;
      return 0;
    }
    slot = (slot + 1) & (size_t)(capacity - 1);
  }
  (*table_ptr)[slot].entry_idx = entry_idx;
  (*table_ptr)[slot].time_bin = time_bin;
  (*table_ptr)[slot].count = votes;
  (*count_ptr)++;
  return 0;
}

static void vub_seq_posting_range(const vub_inv_snapshot_t *snapshot,
                                  uint32_t feature_hash, int *first,
                                  int *count) {
  int low = 0;
  int high = snapshot ? snapshot->posting_count : 0;
  while (low < high) {
    int mid = low + (high - low) / 2;
    if (snapshot->postings[mid].feature_hash < feature_hash) {
      low = mid + 1;
    } else {
      high = mid;
    }
  }
  *first = low;
  high = snapshot ? snapshot->posting_count : 0;
  while (low < high) {
    int mid = low + (high - low) / 2;
    if (snapshot->postings[mid].feature_hash <= feature_hash) {
      low = mid + 1;
    } else {
      high = mid;
    }
  }
  *count = low - *first;
}

int vub_match_sequence(vub_ctx_t *ctx, const vub_seq_event_t *query_events,
                       int query_event_count, float time_bin_width, int top_k,
                       vub_query_result_t *results) {
  ctx = vub_read_context(ctx);
  int count = 0;

  if (!ctx || !query_events || query_event_count <= 0 ||
      !isfinite(time_bin_width) || time_bin_width <= 0.0f || top_k <= 0 ||
      !results) {
    return -1;
  }
  int input_event;
  for (input_event = 0; input_event < query_event_count; input_event++) {
    if (!isfinite(query_events[input_event].timestamp)) {
      return -1;
    }
  }

  if (ctx->current_count == 0 || !ctx->inv_snapshot ||
      ctx->inv_snapshot->posting_count == 0) {
    return 0;
  }

  int matches_count = 0;
  int matches_capacity = 1024;
  local_bin_match_t *matches =
      malloc((size_t)matches_capacity * sizeof(local_bin_match_t));
  if (!matches) {
    return -2;
  }
  match_table_init_slots(matches, matches_capacity);

  int q;
  for (q = 0; q < query_event_count;) {
    const vub_seq_event_t *query_event = &query_events[q];
    int query_end = q + 1;
    while (query_end < query_event_count &&
           query_events[query_end].feature_hash == query_event->feature_hash &&
           query_events[query_end].timestamp == query_event->timestamp) {
      query_end++;
    }
    uint64_t query_repeats = (uint64_t)(query_end - q);
    q = query_end;
    int first = 0, range_count = 0;
    vub_seq_posting_range(ctx->inv_snapshot, query_event->feature_hash, &first,
                          &range_count);
    /* skip high-frequency noise hashes deterministically when configured */
    if (ctx->max_hash_frequency > 0 && range_count > ctx->max_hash_frequency) {
      continue;
    }
    int p;
    for (p = 0; p < range_count;) {
      const vub_seq_posting_t *posting =
          &ctx->inv_snapshot->postings[first + p];
      /* collapse identical sorted postings into one bin vote run */
      int posting_end = p + 1;
      while (posting_end < range_count &&
             ctx->inv_snapshot->postings[first + posting_end].entry_idx ==
                 posting->entry_idx &&
             ctx->inv_snapshot->postings[first + posting_end].timestamp ==
                 posting->timestamp) {
        posting_end++;
      }
      uint64_t votes = query_repeats * (uint64_t)(posting_end - p);
      p = posting_end;
      double bin_value =
          round(((double)posting->timestamp - (double)query_event->timestamp) /
                (double)time_bin_width);
      double offset = bin_value * (double)time_bin_width;
      /* INT64_MAX rounds to 2^63 in double, so upper bound is exclusive */
      if (!isfinite(bin_value) || bin_value < -0x1p63 || bin_value >= 0x1p63 ||
          offset < -(double)FLT_MAX || offset > (double)FLT_MAX) {
        free(matches);
        return -1;
      }
      if (match_table_insert(&matches, &matches_capacity, &matches_count,
                             posting->entry_idx, (int64_t)bin_value,
                             votes) != 0) {
        free(matches);
        return -2;
      }
    }
  }

  if (matches_count > 0) {
    int source;
    int target = 0;
    for (source = 0; source < matches_capacity; source++) {
      if (matches[source].entry_idx >= 0) {
        matches[target++] = matches[source];
      }
    }
    qsort(matches, (size_t)matches_count, sizeof(local_bin_match_t),
          compare_bin_matches_desc);

    count = (matches_count < top_k) ? matches_count : top_k;
    int m;
    for (m = 0; m < count; m++) {
      vub_entry_t *match_entry = ctx->entries[matches[m].entry_idx];
      memset(&results[m], 0, sizeof(results[m]));
      if (!match_entry ||
          vub_result_set_identity(&results[m], match_entry->id,
                                  match_entry->metadata,
                                  match_entry->metadata_size) != 0) {
        vub_query_results_free(results, m);
        free(matches);
        return -2;
      }
      results[m].score = (float)matches[m].count / (float)query_event_count;
      results[m].start_time =
          (float)((double)matches[m].time_bin * (double)time_bin_width);
      results[m].end_time = results[m].start_time;
    }
  }

  free(matches);
  return count;
}

int vub_append_segment(vub_ctx_t *ctx, const char *id,
                       const vub_segment_t *segment) {
  if (!ctx || !id || id[0] == '\0' || !segment || !segment->vector) {
    return -3;
  }
  int d;
  for (d = 0; d < ctx->dimension; d++) {
    if (!isfinite(segment->vector[d])) {
      return -3;
    }
  }
  if (!isfinite(segment->start_time) || !isfinite(segment->end_time) ||
      !isfinite(segment->boost) || segment->boost < 0.0f) {
    return -3;
  }

  int entry_idx = vub_find_writer_idx(ctx, id);
  if (entry_idx < 0) {
    return vub_insert_segments(ctx, id, segment, 1, NULL, 0);
  }
  vub_entry_t *entry = ctx->entries[entry_idx];

  if (entry->segment_count == INT_MAX ||
      (size_t)(entry->segment_count + 1) > SIZE_MAX / sizeof(vub_segment_t)) {
    return -3;
  }

  vub_arena_mark_t arena_mark = vub_arena_mark(ctx->arena);
  int new_count = entry->segment_count + 1;
  vub_segment_t *new_segs =
      vub_arena_alloc(ctx->arena, (size_t)new_count * sizeof(vub_segment_t));
  vub_entry_t *replacement = vub_arena_alloc(ctx->arena, sizeof(*replacement));
  if (!new_segs || !replacement) {
    vub_arena_rewind(ctx->arena, arena_mark);
    return -2;
  }

  int s;
  for (s = 0; s < entry->segment_count; s++) {
    new_segs[s] = entry->segments[s];
  }
  if (vub_populate_segment(ctx, ctx->arena, segment,
                           &new_segs[entry->segment_count]) != 0) {
    vub_arena_rewind(ctx->arena, arena_mark);
    return -2;
  }

  memset(replacement, 0, sizeof(*replacement));
  replacement->id = entry->id;
  replacement->segments = new_segs;
  replacement->segment_count = new_count;
  replacement->events = entry->events;
  replacement->event_count = entry->event_count;
  replacement->metadata = entry->metadata;
  replacement->metadata_size = entry->metadata_size;
  replacement->in_hnsw = 0;

  if (!ctx->bulk_loading) {
    vub_delta_remove_slot(ctx, entry_idx);
  }
  ctx->entries[entry_idx] = replacement;

  if (!ctx->bulk_loading) {
    ctx->published_count = ctx->current_count;
    vub_delta_add_slot(ctx, entry_idx);
    vub_maybe_compact_hnsw(ctx);
  }
  return 0;
}

/* contiguous multi-layer HNSW graph construction and search */
typedef struct {
  int node;
  float score;
} vub_graph_candidate_t;

typedef struct {
  vub_graph_candidate_t *candidates;
  vub_graph_candidate_t *frontier;
  temp_score_t *scores;
  float *query_vec;
  uint32_t *visited_stamps;
  int candidate_capacity;
  int frontier_capacity;
  int score_capacity;
  int query_dim_capacity;
  size_t visited_capacity;
  uint32_t generation;
} vub_hnsw_workspace_t;

typedef struct {
  int dimension;
  vub_metric_t metric;
  const float *vectors;
  const uint8_t *non_zero;
  vub_graph_node_t *nodes;
  int node_count;
  uint16_t *neighbor_counts;
  int *neighbors;
  float *neighbor_scores;
  int m;
  int m0;
} vub_hnsw_graph_t;

static inline int vub_graph_score_better(vub_metric_t metric, float left,
                                         float right) {
  return metric == VUB_METRIC_EUCLIDEAN ? left < right : left > right;
}

static inline const float *vub_hnsw_node_vec(const vub_hnsw_graph_t *graph,
                                             int node) {
  return &graph->vectors[(size_t)node * (size_t)graph->dimension];
}

static inline float vub_hnsw_query_score(const vub_hnsw_graph_t *graph,
                                         const float *query_vec,
                                         int query_nonzero, int node) {
  const float *node_vec = vub_hnsw_node_vec(graph, node);
  if (graph->metric == VUB_METRIC_COSINE) {
    if (!query_nonzero || !graph->non_zero[node]) {
      return 0.0f;
    }
    float s = vub_compute_dot_product(query_vec, node_vec, graph->dimension);
    if (s > 1.0f)
      s = 1.0f;
    if (s < -1.0f)
      s = -1.0f;
    return s;
  }
  if (graph->metric == VUB_METRIC_EUCLIDEAN) {
    return vub_compute_euclidean_distance(query_vec, node_vec,
                                          graph->dimension);
  }
  return vub_compute_dot_product(query_vec, node_vec, graph->dimension);
}

static inline float vub_hnsw_pair_score(const vub_hnsw_graph_t *graph,
                                        int left_node, int right_node) {
  int left_nz = graph->non_zero ? (int)graph->non_zero[left_node] : 1;
  return vub_hnsw_query_score(graph, vub_hnsw_node_vec(graph, left_node),
                              left_nz, right_node);
}

static inline int vub_hnsw_nodes_identical(const vub_hnsw_graph_t *graph,
                                           int left_node, int right_node) {
  return memcmp(vub_hnsw_node_vec(graph, left_node),
                vub_hnsw_node_vec(graph, right_node),
                (size_t)graph->dimension * sizeof(float)) == 0;
}

static void vub_normalize_into(const float *src, double norm, int dim,
                               float *dst, uint8_t *out_nonzero) {
  if (norm > 0.0) {
    double inv = 1.0 / norm;
    int d;
    for (d = 0; d < dim; d++) {
      dst[d] = (float)((double)src[d] * inv);
    }
    *out_nonzero = 1;
  } else {
    memset(dst, 0, (size_t)dim * sizeof(float));
    *out_nonzero = 0;
  }
}

static int vub_hnsw_level(int node, int m) {
  uint32_t random = murmur3_32_int((uint32_t)node, 0x9e3779b9U);
  int level = 0;
  while (level < VUB_HNSW_MAX_LEVEL && random % (uint32_t)m == 0) {
    level++;
    random = murmur3_32_int(random, (uint32_t)level);
  }
  return level;
}

static int vub_hnsw_workspace_init(vub_hnsw_workspace_t *workspace, int ef,
                                   int node_capacity, int score_capacity,
                                   int dim_capacity) {
  memset(workspace, 0, sizeof(*workspace));
  if (ef <= 0)
    ef = 1;
  if (node_capacity <= 0)
    node_capacity = 1;
  if (score_capacity <= 0)
    score_capacity = 1;
  if (dim_capacity <= 0)
    dim_capacity = 1;

  if ((size_t)ef + 1 > SIZE_MAX / sizeof(*workspace->candidates) ||
      (size_t)node_capacity > SIZE_MAX / sizeof(*workspace->frontier) ||
      (size_t)score_capacity > SIZE_MAX / sizeof(*workspace->scores) ||
      (size_t)dim_capacity > SIZE_MAX / sizeof(*workspace->query_vec) ||
      (size_t)node_capacity > SIZE_MAX / sizeof(*workspace->visited_stamps)) {
    return -1;
  }

  workspace->candidates =
      malloc(((size_t)ef + 1) * sizeof(*workspace->candidates));
  workspace->frontier =
      malloc((size_t)node_capacity * sizeof(*workspace->frontier));
  workspace->scores =
      malloc((size_t)score_capacity * sizeof(*workspace->scores));
  workspace->query_vec =
      malloc((size_t)dim_capacity * sizeof(*workspace->query_vec));
  workspace->visited_stamps =
      calloc((size_t)node_capacity, sizeof(*workspace->visited_stamps));
  if (!workspace->candidates || !workspace->frontier || !workspace->scores ||
      !workspace->query_vec || !workspace->visited_stamps) {
    free(workspace->candidates);
    free(workspace->frontier);
    free(workspace->scores);
    free(workspace->query_vec);
    free(workspace->visited_stamps);
    memset(workspace, 0, sizeof(*workspace));
    return -1;
  }

  workspace->candidate_capacity = ef;
  workspace->frontier_capacity = node_capacity;
  workspace->score_capacity = score_capacity;
  workspace->query_dim_capacity = dim_capacity;
  workspace->visited_capacity = (size_t)node_capacity;
  workspace->generation = 1;
  return 0;
}

static void vub_hnsw_workspace_destroy(vub_hnsw_workspace_t *workspace) {
  if (!workspace) {
    return;
  }
  free(workspace->candidates);
  free(workspace->frontier);
  free(workspace->scores);
  free(workspace->query_vec);
  free(workspace->visited_stamps);
  memset(workspace, 0, sizeof(*workspace));
}

static void vub_hnsw_workspace_reset(vub_hnsw_workspace_t *workspace) {
  workspace->generation++;
  if (workspace->generation == 0) {
    memset(workspace->visited_stamps, 0,
           workspace->visited_capacity * sizeof(*workspace->visited_stamps));
    workspace->generation = 1;
  }
}

static inline int vub_hnsw_mark_visited(vub_hnsw_workspace_t *workspace,
                                        int node) {
  if (workspace->visited_stamps[node] == workspace->generation) {
    return 0;
  }
  workspace->visited_stamps[node] = workspace->generation;
  return 1;
}

static inline uint16_t *vub_hnsw_count(const vub_hnsw_graph_t *graph, int node,
                                       int layer) {
  return &graph->neighbor_counts[graph->nodes[node].layer_offset +
                                 (size_t)layer];
}

static inline int *vub_hnsw_links(const vub_hnsw_graph_t *graph, int node,
                                  int layer) {
  return &graph->neighbors[(graph->nodes[node].layer_offset + (size_t)layer) *
                           (size_t)graph->m0];
}

static inline float *vub_hnsw_link_scores(const vub_hnsw_graph_t *graph,
                                          int node, int layer) {
  return graph->neighbor_scores
             ? &graph->neighbor_scores[(graph->nodes[node].layer_offset +
                                        (size_t)layer) *
                                       (size_t)graph->m0]
             : NULL;
}

static inline int vub_hnsw_heap_precedes(vub_metric_t metric,
                                         vub_graph_candidate_t left,
                                         vub_graph_candidate_t right,
                                         int best_first) {
  return best_first ? vub_graph_score_better(metric, left.score, right.score)
                    : vub_graph_score_better(metric, right.score, left.score);
}

static void vub_hnsw_heap_push(vub_graph_candidate_t *heap, int *count,
                               vub_graph_candidate_t item, vub_metric_t metric,
                               int best_first) {
  int child = (*count)++;
  while (child > 0) {
    int parent = (child - 1) / 2;
    if (!vub_hnsw_heap_precedes(metric, item, heap[parent], best_first)) {
      break;
    }
    heap[child] = heap[parent];
    child = parent;
  }
  heap[child] = item;
}

static vub_graph_candidate_t vub_hnsw_heap_pop(vub_graph_candidate_t *heap,
                                               int *count, vub_metric_t metric,
                                               int best_first) {
  vub_graph_candidate_t root = heap[0];
  vub_graph_candidate_t tail = heap[--(*count)];
  int parent = 0;
  while (parent < *count) {
    int child = parent * 2 + 1;
    if (child >= *count) {
      break;
    }
    if (child + 1 < *count && vub_hnsw_heap_precedes(metric, heap[child + 1],
                                                     heap[child], best_first)) {
      child++;
    }
    if (!vub_hnsw_heap_precedes(metric, heap[child], tail, best_first)) {
      break;
    }
    heap[parent] = heap[child];
    parent = child;
  }
  if (*count > 0) {
    heap[parent] = tail;
  }
  return root;
}

/* drain a worst-first candidate heap into best-first order in O(n log n) */
static void vub_hnsw_drain_heap_best_first(vub_graph_candidate_t *heap,
                                           int count, vub_metric_t metric) {
  int remaining = count;
  while (remaining > 1) {
    vub_graph_candidate_t worst =
        vub_hnsw_heap_pop(heap, &remaining, metric, 0);
    heap[remaining] = worst;
  }
}

static void vub_hnsw_sort_candidates_best_first(vub_graph_candidate_t *items,
                                                int count,
                                                vub_metric_t metric) {
  int i, j;
  for (i = 1; i < count; i++) {
    vub_graph_candidate_t key = items[i];
    j = i - 1;
    while (j >= 0 &&
           vub_graph_score_better(metric, key.score, items[j].score)) {
      items[j + 1] = items[j];
      j--;
    }
    items[j + 1] = key;
  }
}

static int vub_hnsw_search_layer(const vub_hnsw_graph_t *graph,
                                 const float *query_vec, int query_nonzero,
                                 int entry_point, int layer, int ef,
                                 vub_hnsw_workspace_t *workspace) {
  if (entry_point < 0 || entry_point >= graph->node_count || ef <= 0 ||
      ef > workspace->candidate_capacity) {
    return 0;
  }
  vub_hnsw_workspace_reset(workspace);
  vub_hnsw_mark_visited(workspace, entry_point);
  vub_graph_candidate_t initial = {
      .node = entry_point,
      .score =
          vub_hnsw_query_score(graph, query_vec, query_nonzero, entry_point)};
  int result_count = 0;
  int frontier_count = 0;
  vub_hnsw_heap_push(workspace->candidates, &result_count, initial,
                     graph->metric, 0);
  vub_hnsw_heap_push(workspace->frontier, &frontier_count, initial,
                     graph->metric, 1);

  while (frontier_count > 0) {
    vub_graph_candidate_t candidate = vub_hnsw_heap_pop(
        workspace->frontier, &frontier_count, graph->metric, 1);
    if (result_count >= ef &&
        vub_graph_score_better(graph->metric, workspace->candidates[0].score,
                               candidate.score)) {
      break;
    }
    int current = candidate.node;
    if (graph->nodes[current].level < layer) {
      continue;
    }
    uint16_t neighbor_count = *vub_hnsw_count(graph, current, layer);
    int *links = vub_hnsw_links(graph, current, layer);
    /* implicit layer-0 chain guarantees global graph connectivity */
    int chain_count = layer == 0 ? 2 : 0;
    int total_edges = chain_count + (int)neighbor_count;
    int n;
    for (n = 0; n < total_edges; n++) {
      int neighbor = n < chain_count ? current + (n == 0 ? -1 : 1)
                                     : links[n - chain_count];
      if (n + 1 < total_edges) {
        int next_nb = (n + 1) < chain_count ? current + ((n + 1) == 0 ? -1 : 1)
                                            : links[(n + 1) - chain_count];
        if (next_nb >= 0 && next_nb < graph->node_count) {
          __builtin_prefetch(vub_hnsw_node_vec(graph, next_nb), 0, 1);
        }
      }
      if (neighbor < 0 || neighbor >= graph->node_count ||
          !vub_hnsw_mark_visited(workspace, neighbor)) {
        continue;
      }
      float score =
          vub_hnsw_query_score(graph, query_vec, query_nonzero, neighbor);
      if (result_count < ef ||
          vub_graph_score_better(graph->metric, score,
                                 workspace->candidates[0].score)) {
        vub_graph_candidate_t next = {.node = neighbor, .score = score};
        if (frontier_count < workspace->frontier_capacity) {
          vub_hnsw_heap_push(workspace->frontier, &frontier_count, next,
                             graph->metric, 1);
        }
        vub_hnsw_heap_push(workspace->candidates, &result_count, next,
                           graph->metric, 0);
        if (result_count > ef) {
          (void)vub_hnsw_heap_pop(workspace->candidates, &result_count,
                                  graph->metric, 0);
        }
      }
    }
  }
  return result_count;
}

static int vub_hnsw_best_candidate(const vub_hnsw_graph_t *graph,
                                   const vub_hnsw_workspace_t *workspace,
                                   int count) {
  int best = 0;
  int i;
  for (i = 1; i < count; i++) {
    if (vub_graph_score_better(graph->metric, workspace->candidates[i].score,
                               workspace->candidates[best].score)) {
      best = i;
    }
  }
  return workspace->candidates[best].node;
}

/* HNSW heuristic neighbor selection with pruned-connection backfill */
static int vub_hnsw_select_heuristic(const vub_hnsw_graph_t *graph,
                                     int base_node,
                                     const vub_graph_candidate_t *pool,
                                     int pool_count, int limit,
                                     vub_graph_candidate_t *out_selected) {
  vub_graph_candidate_t rejected[129];
  const float *base_vec = graph->metric == VUB_METRIC_DOT_PRODUCT
                              ? vub_hnsw_node_vec(graph, base_node)
                              : NULL;
  int selected_count = 0;
  int rejected_count = 0;
  int i, j;

  for (i = 0; i < pool_count && selected_count < limit; i++) {
    int cand_node = pool[i].node;
    float cand_score = pool[i].score;
    const float *cand_vec =
        base_vec ? vub_hnsw_node_vec(graph, cand_node) : NULL;
    float base_dist = base_vec && selected_count > 0
                          ? vub_compute_euclidean_distance(base_vec, cand_vec,
                                                           graph->dimension)
                          : 0.0f;
    int diverse = 1;
    for (j = 0; j < selected_count; j++) {
      int sel_node = out_selected[j].node;
      if (base_vec) {
        /* use Euclidean RNG diversity for dot-product MIPS graphs */
        float pair_dist = vub_compute_euclidean_distance(
            cand_vec, vub_hnsw_node_vec(graph, sel_node), graph->dimension);
        if (pair_dist < base_dist) {
          diverse = 0;
          break;
        }
      } else {
        float pair_score = vub_hnsw_pair_score(graph, cand_node, sel_node);
        if (vub_graph_score_better(graph->metric, pair_score, cand_score)) {
          diverse = 0;
          break;
        }
      }
      if (fabsf(cand_score - out_selected[j].score) <= 1e-6f &&
          vub_hnsw_nodes_identical(graph, cand_node, sel_node)) {
        diverse = 0;
        break;
      }
    }
    if (diverse) {
      out_selected[selected_count++] = pool[i];
    } else if (rejected_count < limit) {
      rejected[rejected_count++] = pool[i];
    }
  }

  for (i = 0; i < rejected_count && selected_count < limit; i++) {
    out_selected[selected_count++] = rejected[i];
  }
  return selected_count;
}

static int vub_hnsw_add_link(vub_hnsw_graph_t *graph, int from, int to,
                             int layer, float precomputed_score, int has_score,
                             int force) {
  uint16_t *count = vub_hnsw_count(graph, from, layer);
  int *links = vub_hnsw_links(graph, from, layer);
  float *scores = vub_hnsw_link_scores(graph, from, layer);
  int link_limit = layer == 0 ? graph->m0 : graph->m;
  int i;
  for (i = 0; i < *count; i++) {
    if (links[i] == to) {
      return 1;
    }
  }
  float new_score =
      has_score ? precomputed_score : vub_hnsw_pair_score(graph, from, to);
  if (*count < link_limit) {
    links[*count] = to;
    if (scores) {
      scores[*count] = new_score;
    }
    (*count)++;
    return 1;
  }

  vub_graph_candidate_t pool[129];
  vub_graph_candidate_t selected[128];
  int pool_count = (int)(*count) + 1;
  for (i = 0; i < *count; i++) {
    pool[i].node = links[i];
    pool[i].score =
        scores ? scores[i] : vub_hnsw_pair_score(graph, from, links[i]);
  }
  pool[*count].node = to;
  pool[*count].score = new_score;

  vub_hnsw_sort_candidates_best_first(pool, pool_count, graph->metric);
  int new_cnt = vub_hnsw_select_heuristic(graph, from, pool, pool_count,
                                          link_limit, selected);

  int kept_to = 0;
  for (i = 0; i < new_cnt; i++) {
    links[i] = selected[i].node;
    if (scores) {
      scores[i] = selected[i].score;
    }
    if (selected[i].node == to) {
      kept_to = 1;
    }
  }
  if (!kept_to && force && new_cnt > 0) {
    links[new_cnt - 1] = to;
    if (scores) {
      scores[new_cnt - 1] = new_score;
    }
    kept_to = 1;
  }
  *count = (uint16_t)new_cnt;
  return kept_to;
}

static int vub_hnsw_add_node(vub_hnsw_graph_t *graph, const vub_entry_t *entry,
                             int entry_idx, int segment_idx,
                             int ef_construction, int *entry_point,
                             int *max_level, size_t *layer_slots,
                             vub_hnsw_workspace_t *workspace) {
  int node = graph->node_count;
  int level = vub_hnsw_level(node, graph->m);
  graph->nodes[node] = (vub_graph_node_t){.entry = entry,
                                          .entry_idx = entry_idx,
                                          .segment_idx = segment_idx,
                                          .level = level,
                                          .layer_offset = *layer_slots};
  *layer_slots += (size_t)level + 1;
  if (*entry_point < 0) {
    graph->node_count++;
    *entry_point = node;
    *max_level = level;
    return 0;
  }

  const float *query = vub_hnsw_node_vec(graph, node);
  int query_nz = graph->non_zero ? (int)graph->non_zero[node] : 1;
  int current = *entry_point;
  int layer;
  for (layer = *max_level; layer > level; layer--) {
    int found = vub_hnsw_search_layer(graph, query, query_nz, current, layer, 1,
                                      workspace);
    if (found > 0) {
      current = vub_hnsw_best_candidate(graph, workspace, found);
    }
  }

  int connect_level = level < *max_level ? level : *max_level;
  int out_limit = graph->m;
  for (layer = connect_level; layer >= 0; layer--) {
    int found = vub_hnsw_search_layer(graph, query, query_nz, current, layer,
                                      ef_construction, workspace);
    if (found <= 0) {
      continue;
    }
    vub_hnsw_drain_heap_best_first(workspace->candidates, found, graph->metric);
    vub_graph_candidate_t selected[64];
    int selected_count = vub_hnsw_select_heuristic(
        graph, node, workspace->candidates, found, out_limit, selected);
    int incoming_count = 0;
    int i;
    for (i = 0; i < selected_count; i++) {
      int neighbor = selected[i].node;
      float score = selected[i].score;
      (void)vub_hnsw_add_link(graph, node, neighbor, layer, score, 1, 0);
      incoming_count +=
          vub_hnsw_add_link(graph, neighbor, node, layer, score, 1, 0);
    }
    if (incoming_count == 0 && selected_count > 0) {
      (void)vub_hnsw_add_link(graph, selected[0].node, node, layer,
                              selected[0].score, 1, 1);
    }
    current = workspace->candidates[0].node;
  }
  if (level > *max_level) {
    *entry_point = node;
    *max_level = level;
  }
  graph->node_count++;
  return 0;
}

static void vub_hnsw_index_free(vub_hnsw_index_t *index) {
  if (!index) {
    return;
  }
  free(index->nodes);
  free(index->vectors);
  free(index->non_zero);
  free(index->neighbor_counts);
  free(index->neighbors);
  free(index->build_neighbor_scores);
  free(index->tag_postings);
  free(index);
}

static int vub_tag_posting_compare(const void *left, const void *right) {
  const vub_tag_posting_t *a = (const vub_tag_posting_t *)left;
  const vub_tag_posting_t *b = (const vub_tag_posting_t *)right;
  int order = strcmp(a->tag, b->tag);
  if (order != 0) {
    return order;
  }
  if (a->entry_idx != b->entry_idx) {
    return (a->entry_idx > b->entry_idx) - (a->entry_idx < b->entry_idx);
  }
  return (a->segment_idx > b->segment_idx) - (a->segment_idx < b->segment_idx);
}

static void vub_tag_posting_range(const vub_hnsw_index_t *index,
                                  const char *tag, int *first, int *count) {
  int low = 0;
  int high = index ? index->tag_posting_count : 0;
  while (low < high) {
    int middle = low + (high - low) / 2;
    if (strcmp(index->tag_postings[middle].tag, tag) < 0) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  *first = low;
  high = index ? index->tag_posting_count : 0;
  while (low < high) {
    int middle = low + (high - low) / 2;
    if (strcmp(index->tag_postings[middle].tag, tag) <= 0) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  *count = low - *first;
}

static void vub_inv_snapshot_free(vub_inv_snapshot_t *snapshot) {
  if (!snapshot) {
    return;
  }
  free(snapshot->postings);
  free(snapshot);
}

static int vub_seq_posting_compare(const void *left, const void *right) {
  const vub_seq_posting_t *a = (const vub_seq_posting_t *)left;
  const vub_seq_posting_t *b = (const vub_seq_posting_t *)right;
  if (a->feature_hash != b->feature_hash) {
    return a->feature_hash < b->feature_hash ? -1 : 1;
  }
  if (a->entry_idx != b->entry_idx) {
    return (a->entry_idx > b->entry_idx) - (a->entry_idx < b->entry_idx);
  }
  return (a->timestamp > b->timestamp) - (a->timestamp < b->timestamp);
}

static int vub_rebuild_inv_snapshot(vub_ctx_t *ctx) {
  vub_inv_snapshot_t *snapshot = calloc(1, sizeof(*snapshot));
  if (!snapshot) {
    return -1;
  }

  size_t total_events = 0;
  int e, event_idx;
  for (e = 0; e < ctx->current_count; e++) {
    vub_entry_t *entry = ctx->entries[e];
    if (entry && entry->event_count > 0) {
      if ((size_t)entry->event_count > SIZE_MAX - total_events ||
          total_events + (size_t)entry->event_count > (size_t)INT_MAX) {
        free(snapshot);
        return -1;
      }
      total_events += (size_t)entry->event_count;
    }
  }
  if (total_events > 0) {
    if (total_events > SIZE_MAX / sizeof(*snapshot->postings)) {
      free(snapshot);
      return -1;
    }
    snapshot->postings = malloc(total_events * sizeof(*snapshot->postings));
    if (!snapshot->postings) {
      free(snapshot);
      return -1;
    }

    int count = 0;
    for (e = 0; e < ctx->current_count; e++) {
      vub_entry_t *entry = ctx->entries[e];
      for (event_idx = 0; event_idx < entry->event_count; event_idx++) {
        vub_seq_event_t *event = &entry->events[event_idx];
        snapshot->postings[count++] =
            (vub_seq_posting_t){.feature_hash = event->feature_hash,
                                .entry_idx = e,
                                .timestamp = event->timestamp};
      }
    }
    snapshot->posting_count = count;
    if (count > 1) {
      qsort(snapshot->postings, (size_t)count, sizeof(*snapshot->postings),
            vub_seq_posting_compare);
    }
  }

  vub_inv_snapshot_free(ctx->inv_snapshot);
  ctx->inv_snapshot = snapshot;
  return 0;
}

static int vub_rebuild_hnsw(vub_ctx_t *ctx) {
  int hnsw_m0 = ctx->hnsw_m * 2;
  size_t total_nodes = 0;
  size_t total_layer_slots = 0;
  int e, s;
  for (e = 0; e < ctx->current_count; e++) {
    vub_entry_t *entry = ctx->entries[e];
    if (!entry || entry->segment_count < 0 ||
        total_nodes > (size_t)INT_MAX - (size_t)entry->segment_count) {
      return -1;
    }
    for (s = 0; s < entry->segment_count; s++) {
      int level = vub_hnsw_level((int)total_nodes, ctx->hnsw_m);
      if (total_layer_slots > SIZE_MAX - (size_t)level - 1) {
        return -1;
      }
      total_layer_slots += (size_t)level + 1;
      total_nodes++;
    }
  }

  if (total_nodes == 0) {
    vub_hnsw_index_free(ctx->hnsw_index);
    ctx->hnsw_index = NULL;
    vub_reset_hnsw_delta(ctx);
    return 0;
  }

  vub_hnsw_index_t *index = calloc(1, sizeof(*index));
  if (!index) {
    return -1;
  }
  index->entry_point = -1;
  index->max_level = -1;
  if (total_nodes > SIZE_MAX / sizeof(*index->nodes) ||
      total_nodes > SIZE_MAX / (size_t)ctx->dimension / sizeof(float) ||
      total_nodes > SIZE_MAX / sizeof(*index->tag_postings) ||
      total_layer_slots > SIZE_MAX / sizeof(*index->neighbor_counts) ||
      total_layer_slots >
          SIZE_MAX / (size_t)hnsw_m0 / sizeof(*index->neighbors) ||
      total_layer_slots >
          SIZE_MAX / (size_t)hnsw_m0 / sizeof(*index->build_neighbor_scores)) {
    vub_hnsw_index_free(index);
    return -1;
  }
  index->nodes = malloc(total_nodes * sizeof(*index->nodes));
  index->vectors =
      malloc(total_nodes * (size_t)ctx->dimension * sizeof(*index->vectors));
  if (ctx->metric == VUB_METRIC_COSINE) {
    index->non_zero = malloc(total_nodes * sizeof(*index->non_zero));
  }
  index->tag_postings = malloc(total_nodes * sizeof(*index->tag_postings));
  index->neighbor_counts =
      calloc(total_layer_slots, sizeof(*index->neighbor_counts));
  index->neighbors =
      malloc(total_layer_slots * (size_t)hnsw_m0 * sizeof(*index->neighbors));
  index->build_neighbor_scores = malloc(total_layer_slots * (size_t)hnsw_m0 *
                                        sizeof(*index->build_neighbor_scores));
  if (!index->nodes || !index->vectors ||
      (ctx->metric == VUB_METRIC_COSINE && !index->non_zero) ||
      !index->tag_postings || !index->neighbor_counts || !index->neighbors ||
      !index->build_neighbor_scores) {
    vub_hnsw_index_free(index);
    return -1;
  }

  /* pack contiguous vectors upfront so graph construction scans flat memory */
  size_t node_cursor = 0;
  for (e = 0; e < ctx->current_count; e++) {
    vub_entry_t *entry = ctx->entries[e];
    for (s = 0; s < entry->segment_count; s++) {
      const vub_segment_t *seg = &entry->segments[s];
      float *dst = &index->vectors[node_cursor * (size_t)ctx->dimension];
      if (ctx->metric == VUB_METRIC_COSINE) {
        vub_normalize_into(seg->vector, seg->vector_norm, ctx->dimension, dst,
                           &index->non_zero[node_cursor]);
      } else {
        memcpy(dst, seg->vector, (size_t)ctx->dimension * sizeof(float));
      }
      node_cursor++;
    }
  }

  vub_hnsw_workspace_t workspace;
  if (total_nodes > 1 &&
      vub_hnsw_workspace_init(&workspace, ctx->hnsw_ef_construction,
                              (int)total_nodes, 1, ctx->dimension) != 0) {
    vub_hnsw_index_free(index);
    return -1;
  }
  vub_hnsw_graph_t graph = {.dimension = ctx->dimension,
                            .metric = ctx->metric,
                            .vectors = index->vectors,
                            .non_zero = index->non_zero,
                            .nodes = index->nodes,
                            .node_count = 0,
                            .neighbor_counts = index->neighbor_counts,
                            .neighbors = index->neighbors,
                            .neighbor_scores = index->build_neighbor_scores,
                            .m = ctx->hnsw_m,
                            .m0 = hnsw_m0};
  size_t layer_slots = 0;
  int tag_posting_count = 0;
  for (e = 0; e < ctx->current_count; e++) {
    vub_entry_t *entry = ctx->entries[e];
    for (s = 0; s < entry->segment_count; s++) {
      if (vub_hnsw_add_node(&graph, entry, e, s, ctx->hnsw_ef_construction,
                            &index->entry_point, &index->max_level,
                            &layer_slots, &workspace) != 0) {
        if (total_nodes > 1) {
          vub_hnsw_workspace_destroy(&workspace);
        }
        vub_hnsw_index_free(index);
        return -1;
      }
      index->tag_postings[tag_posting_count++] =
          (vub_tag_posting_t){.entry = entry,
                              .tag = entry->segments[s].tag,
                              .entry_idx = e,
                              .segment_idx = s};
    }
  }
  if (total_nodes > 1) {
    vub_hnsw_workspace_destroy(&workspace);
  }
  index->node_count = graph.node_count;
  index->tag_posting_count = tag_posting_count;
  if (tag_posting_count > 1) {
    qsort(index->tag_postings, (size_t)tag_posting_count,
          sizeof(*index->tag_postings), vub_tag_posting_compare);
  }
  free(index->build_neighbor_scores);
  index->build_neighbor_scores = NULL;

  vub_hnsw_index_free(ctx->hnsw_index);
  ctx->hnsw_index = index;
  vub_reset_hnsw_delta(ctx);
  return 0;
}

static __thread vub_hnsw_workspace_t *t_hnsw_workspace = NULL;
static pthread_key_t vub_hnsw_workspace_key;
static pthread_once_t vub_hnsw_workspace_key_once = PTHREAD_ONCE_INIT;
static int vub_hnsw_workspace_key_status;

static void vub_hnsw_workspace_destructor(void *opaque) {
  vub_hnsw_workspace_t *ws = (vub_hnsw_workspace_t *)opaque;
  if (ws) {
    vub_hnsw_workspace_destroy(ws);
    free(ws);
  }
  t_hnsw_workspace = NULL;
}

static void vub_hnsw_workspace_make_key(void) {
  vub_hnsw_workspace_key_status = pthread_key_create(
      &vub_hnsw_workspace_key, vub_hnsw_workspace_destructor);
}

static int vub_hnsw_query_workspace_ensure(int ef, int node_count,
                                           int score_capacity, int dim) {
  if (pthread_once(&vub_hnsw_workspace_key_once, vub_hnsw_workspace_make_key) !=
          0 ||
      vub_hnsw_workspace_key_status != 0) {
    return -1;
  }
  int req_nodes = node_count > 0 ? node_count : 1;
  int req_ef = ef > 0 ? ef : 1;
  int req_scores = score_capacity > 0 ? score_capacity : 1;
  int req_dim = dim > 0 ? dim : 1;

  if (t_hnsw_workspace && t_hnsw_workspace->candidate_capacity >= req_ef &&
      t_hnsw_workspace->frontier_capacity >= req_nodes &&
      t_hnsw_workspace->score_capacity >= req_scores &&
      t_hnsw_workspace->query_dim_capacity >= req_dim) {
    return 0;
  }
  if (!t_hnsw_workspace) {
    t_hnsw_workspace = calloc(1, sizeof(*t_hnsw_workspace));
    if (!t_hnsw_workspace) {
      return -1;
    }
    if (pthread_setspecific(vub_hnsw_workspace_key, t_hnsw_workspace) != 0) {
      free(t_hnsw_workspace);
      t_hnsw_workspace = NULL;
      return -1;
    }
  }
  int alloc_ef = t_hnsw_workspace->candidate_capacity > req_ef
                     ? t_hnsw_workspace->candidate_capacity
                     : req_ef;
  int alloc_nodes = t_hnsw_workspace->frontier_capacity > req_nodes
                        ? t_hnsw_workspace->frontier_capacity
                        : req_nodes;
  if (alloc_nodes < 1024) {
    alloc_nodes = 1024;
  }
  int alloc_scores = t_hnsw_workspace->score_capacity > req_scores
                         ? t_hnsw_workspace->score_capacity
                         : req_scores;
  int alloc_dim = t_hnsw_workspace->query_dim_capacity > req_dim
                      ? t_hnsw_workspace->query_dim_capacity
                      : req_dim;

  vub_hnsw_workspace_t replacement;
  if (vub_hnsw_workspace_init(&replacement, alloc_ef, alloc_nodes, alloc_scores,
                              alloc_dim) != 0) {
    return -1;
  }
  vub_hnsw_workspace_destroy(t_hnsw_workspace);
  *t_hnsw_workspace = replacement;
  return 0;
}

static void vub_hnsw_thread_cleanup(void) {
  if (t_hnsw_workspace) {
    pthread_setspecific(vub_hnsw_workspace_key, NULL);
    vub_hnsw_workspace_destroy(t_hnsw_workspace);
    free(t_hnsw_workspace);
    t_hnsw_workspace = NULL;
  }
}

__attribute__((destructor)) static void vub_module_cleanup(void) {
  vub_hnsw_thread_cleanup();
}

int vub_query_hnsw_ef(vub_ctx_t *ctx, const float *query_vector,
                      const char *filter_tag, int top_k, int ef_search,
                      vub_query_result_t *results) {
  vub_ctx_t *rctx = vub_read_context(ctx);
  int count = 0;
  int i;

  if (!vub_valid_query_args(rctx, query_vector, top_k, results) ||
      ef_search <= 0 || ef_search > 4096) {
    return -1;
  }
  if (top_k > 4096) {
    return vub_query_exact(ctx, query_vector, filter_tag, top_k, results);
  }
  if (filter_tag && filter_tag[0] == '\0') {
    filter_tag = NULL;
  }

  int entry_count = rctx->current_count;
  if (entry_count == 0) {
    return 0;
  }

  vub_hnsw_index_t *hnsw_index = rctx->hnsw_index;
  int graph_nodes_count = hnsw_index ? hnsw_index->node_count : 0;
  vub_graph_node_t *graph_nodes = hnsw_index ? hnsw_index->nodes : NULL;
  int hnsw_entry_point = hnsw_index ? hnsw_index->entry_point : -1;
  int hnsw_max_level = hnsw_index ? hnsw_index->max_level : -1;

  if (!hnsw_index) {
    return vub_query_exact(ctx, query_vector, filter_tag, top_k, results);
  }

  if (ef_search < top_k) {
    ef_search = top_k;
  }
  int filtered_first = 0;
  int filtered_count = 0;
  int exact_filtered_base = 0;
  if (filter_tag) {
    vub_tag_posting_range(hnsw_index, filter_tag, &filtered_first,
                          &filtered_count);
    int exact_filter_limit = ef_search <= INT_MAX / 8 ? ef_search * 8 : INT_MAX;
    if (exact_filter_limit < top_k) {
      exact_filter_limit = top_k;
    }
    exact_filtered_base = filtered_count <= exact_filter_limit;
  }
  int graph_ef = exact_filtered_base ? 0 : ef_search;
  if (filter_tag && graph_ef > 0) {
    graph_ef = graph_ef <= 4096 / 4 ? graph_ef * 4 : 4096;
  }
  if (graph_ef > graph_nodes_count) {
    graph_ef = graph_nodes_count;
  }
  int workspace_ef = graph_ef > 0 ? graph_ef : 1;
  int base_score_capacity = exact_filtered_base ? filtered_count : graph_ef;
  int score_capacity =
      base_score_capacity > workspace_ef ? base_score_capacity : workspace_ef;
  if (rctx->hnsw_delta_nodes > INT_MAX - score_capacity ||
      vub_hnsw_query_workspace_ensure(workspace_ef, graph_nodes_count,
                                      score_capacity + rctx->hnsw_delta_nodes,
                                      rctx->dimension) != 0) {
    return -2;
  }

  vub_hnsw_graph_t graph = {.dimension = rctx->dimension,
                            .metric = rctx->metric,
                            .vectors = hnsw_index->vectors,
                            .non_zero = hnsw_index->non_zero,
                            .nodes = graph_nodes,
                            .node_count = graph_nodes_count,
                            .neighbor_counts = hnsw_index->neighbor_counts,
                            .neighbors = hnsw_index->neighbors,
                            .m = rctx->hnsw_m,
                            .m0 = rctx->hnsw_m * 2};

  double query_norm =
      rctx->metric == VUB_METRIC_COSINE
          ? vub_compute_vector_norm(query_vector, rctx->dimension)
          : 0.0;
  const float *graph_query_vec = query_vector;
  int query_nonzero = 1;
  if (rctx->metric == VUB_METRIC_COSINE) {
    uint8_t nz = 0;
    vub_normalize_into(query_vector, query_norm, rctx->dimension,
                       t_hnsw_workspace->query_vec, &nz);
    graph_query_vec = t_hnsw_workspace->query_vec;
    query_nonzero = (int)nz;
  }

  int candidate_count = 0;
  if (!exact_filtered_base && graph_nodes_count > 0 && graph_nodes &&
      hnsw_entry_point >= 0) {
    int current = hnsw_entry_point;
    int layer;
    for (layer = hnsw_max_level; layer > 0; layer--) {
      int found = vub_hnsw_search_layer(&graph, graph_query_vec, query_nonzero,
                                        current, layer, 1, t_hnsw_workspace);
      if (found > 0) {
        current = vub_hnsw_best_candidate(&graph, t_hnsw_workspace, found);
      }
    }
    candidate_count =
        vub_hnsw_search_layer(&graph, graph_query_vec, query_nonzero, current,
                              0, graph_ef, t_hnsw_workspace);
  }

  temp_score_t *scores = t_hnsw_workspace->scores;
  int idx = 0;
  for (i = 0; i < candidate_count; i++) {
    int node = t_hnsw_workspace->candidates[i].node;
    vub_graph_node_t *gnode = &graph_nodes[node];
    if (gnode->entry_idx < 0 || gnode->entry_idx >= entry_count ||
        rctx->entries[gnode->entry_idx] != gnode->entry) {
      continue;
    }
    const vub_segment_t *seg = &gnode->entry->segments[gnode->segment_idx];
    if (filter_tag && strcmp(seg->tag, filter_tag) != 0) {
      continue;
    }
    /* rescore final cosine candidates from exact segment norm */
    float raw_score = rctx->metric == VUB_METRIC_COSINE
                          ? vub_score_segment(rctx->metric, rctx->dimension,
                                              query_vector, query_norm, seg)
                          : t_hnsw_workspace->candidates[i].score;
    scores[idx] = (temp_score_t){
        .entry_idx = gnode->entry_idx,
        .segment_idx = gnode->segment_idx,
        .score = vub_apply_boost(rctx->metric, raw_score, seg->boost)};
    idx++;
  }

  if (exact_filtered_base) {
    for (i = 0; i < filtered_count; i++) {
      vub_tag_posting_t *posting =
          &hnsw_index->tag_postings[filtered_first + i];
      if (posting->entry_idx < 0 || posting->entry_idx >= entry_count ||
          rctx->entries[posting->entry_idx] != posting->entry) {
        continue;
      }
      const vub_segment_t *seg =
          &posting->entry->segments[posting->segment_idx];
      float raw_score = vub_score_segment(rctx->metric, rctx->dimension,
                                          query_vector, query_norm, seg);
      scores[idx] = (temp_score_t){
          .entry_idx = posting->entry_idx,
          .segment_idx = posting->segment_idx,
          .score = vub_apply_boost(rctx->metric, raw_score, seg->boost)};
      idx++;
    }
  }

  int d, s;
  for (d = 0; d < rctx->hnsw_delta_entry_count; d++) {
    int e = rctx->hnsw_delta_entries[d];
    if (e < 0 || e >= entry_count) {
      continue;
    }
    vub_entry_t *entry = rctx->entries[e];
    if (!entry || entry->in_hnsw) {
      continue;
    }
    for (s = 0; s < entry->segment_count; s++) {
      vub_segment_t *seg = &entry->segments[s];
      if (filter_tag && strcmp(seg->tag, filter_tag) != 0) {
        continue;
      }
      float raw_score = vub_score_segment(rctx->metric, rctx->dimension,
                                          query_vector, query_norm, seg);
      scores[idx] = (temp_score_t){
          .entry_idx = e,
          .segment_idx = s,
          .score = vub_apply_boost(rctx->metric, raw_score, seg->boost)};
      idx++;
    }
  }

  /* refill via exact scan if deleted/filtered nodes starved an incomplete beam
   */
  if (!exact_filtered_base && candidate_count < graph_nodes_count &&
      idx < top_k) {
    return vub_query_exact(ctx, query_vector, filter_tag, top_k, results);
  }
  if (idx == 0) {
    return 0;
  }

  count = vub_retain_top_scores(scores, idx, top_k, rctx->metric);
  return vub_materialize_results(rctx, scores, count, results);
}

int vub_query_hnsw(vub_ctx_t *ctx, const float *query_vector,
                   const char *filter_tag, int top_k,
                   vub_query_result_t *results) {
  if (!ctx) {
    return -1;
  }
  vub_ctx_t *rctx = vub_read_context(ctx);
  return vub_query_hnsw_ef(ctx, query_vector, filter_tag, top_k,
                           rctx->hnsw_ef_search, results);
}

int vub_query_sq8(vub_ctx_t *ctx, const float *query_vector,
                  const char *filter_tag, int top_k,
                  vub_query_result_t *results) {
  ctx = vub_read_context(ctx);
  if (!vub_valid_query_args(ctx, query_vector, top_k, results)) {
    return -1;
  }
  if (filter_tag && filter_tag[0] == '\0') {
    filter_tag = NULL;
  }

  int entry_count = ctx->current_count;
  if (entry_count == 0) {
    return 0;
  }

  temp_score_t stack_heap[VUB_STACK_TOP_K];
  temp_score_t *heap = stack_heap;
  if (top_k > VUB_STACK_TOP_K) {
    if ((size_t)top_k > SIZE_MAX / sizeof(*heap)) {
      return -2;
    }
    heap = malloc((size_t)top_k * sizeof(*heap));
    if (!heap) {
      return -2;
    }
  }

  double query_norm =
      ctx->metric == VUB_METRIC_COSINE
          ? vub_compute_vector_norm(query_vector, ctx->dimension)
          : 0.0;
  int retained = 0;
  int e, s;

  for (e = 0; e < entry_count; e++) {
    vub_entry_t *entry = ctx->entries[e];
    for (s = 0; s < entry->segment_count; s++) {
      vub_segment_t *seg = &entry->segments[s];
      if (filter_tag && strcmp(seg->tag, filter_tag) != 0) {
        continue;
      }

      float raw_score = 0.0f;
      if (seg->quantized_vector) {
        if (ctx->metric == VUB_METRIC_EUCLIDEAN) {
          raw_score = vub_compute_sq8_euclidean_distance(
              query_vector, seg->quantized_vector, ctx->dimension,
              seg->quant_scale);
        } else if (ctx->metric == VUB_METRIC_COSINE) {
          raw_score = vub_compute_sq8_cosine_similarity_with_norms(
              query_vector, seg->quantized_vector, ctx->dimension, query_norm,
              seg->quantized_norm, seg->quant_scale);
        } else {
          raw_score =
              vub_compute_sq8_dot_product(query_vector, seg->quantized_vector,
                                          ctx->dimension, seg->quant_scale);
        }
      } else {
        raw_score = vub_score_segment(ctx->metric, ctx->dimension, query_vector,
                                      query_norm, seg);
      }

      float score = vub_apply_boost(ctx->metric, raw_score, seg->boost);
      temp_score_t item = {.entry_idx = e, .segment_idx = s, .score = score};
      vub_top_k_push(heap, &retained, top_k, item, ctx->metric);
    }
  }

  int out_count = 0;
  if (retained > 0) {
    vub_sort_top_scores(heap, retained, ctx->metric);
    out_count = vub_materialize_results(ctx, heap, retained, results);
  }
  if (heap != stack_heap) {
    free(heap);
  }
  return out_count;
}

int vub_query_range(vub_ctx_t *ctx, const float *query_vector, float start_time,
                    float end_time, const char *filter_tag, int top_k,
                    vub_query_result_t *results) {
  ctx = vub_read_context(ctx);
  if (!vub_valid_query_args(ctx, query_vector, top_k, results) ||
      !isfinite(start_time) || !isfinite(end_time) || start_time < 0.0f ||
      end_time < start_time) {
    return -1;
  }
  if (filter_tag && filter_tag[0] == '\0') {
    filter_tag = NULL;
  }

  int entry_count = ctx->current_count;
  if (entry_count == 0) {
    return 0;
  }

  temp_score_t stack_heap[VUB_STACK_TOP_K];
  temp_score_t *heap = stack_heap;
  if (top_k > VUB_STACK_TOP_K) {
    if ((size_t)top_k > SIZE_MAX / sizeof(*heap)) {
      return -2;
    }
    heap = malloc((size_t)top_k * sizeof(*heap));
    if (!heap) {
      return -2;
    }
  }

  double query_norm =
      ctx->metric == VUB_METRIC_COSINE
          ? vub_compute_vector_norm(query_vector, ctx->dimension)
          : 0.0;
  int retained = 0;
  int e, s;

  for (e = 0; e < entry_count; e++) {
    vub_entry_t *entry = ctx->entries[e];
    for (s = 0; s < entry->segment_count; s++) {
      vub_segment_t *seg = &entry->segments[s];
      if (seg->start_time <= end_time && seg->end_time >= start_time) {
        if (filter_tag && strcmp(seg->tag, filter_tag) != 0) {
          continue;
        }
        float raw_score = vub_score_segment(ctx->metric, ctx->dimension,
                                            query_vector, query_norm, seg);
        float score = vub_apply_boost(ctx->metric, raw_score, seg->boost);
        temp_score_t item = {.entry_idx = e, .segment_idx = s, .score = score};
        vub_top_k_push(heap, &retained, top_k, item, ctx->metric);
      }
    }
  }

  int out_count = 0;
  if (retained > 0) {
    vub_sort_top_scores(heap, retained, ctx->metric);
    out_count = vub_materialize_results(ctx, heap, retained, results);
  }
  if (heap != stack_heap) {
    free(heap);
  }
  return out_count;
}
