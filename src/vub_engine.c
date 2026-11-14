#include "vub_engine.h"
#include "vub_math.h"
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define VUB_HNSW_MAX_LEVEL 31

typedef struct vub_id_slot {
  uint32_t hash;
  int entry_idx; /* >= 0: active index, -1: empty, -2: tombstone */
} vub_id_slot_t;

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
  int node_count;
  uint16_t *neighbor_counts;
  int *neighbors;
  float *build_neighbor_scores;
  int entry_point;
  int max_level;
  vub_tag_posting_t *tag_postings;
  int tag_posting_count;
} vub_hnsw_index_t;

static int vub_rebuild_hnsw(vub_ctx_t *ctx);
static int vub_rebuild_inv_snapshot(vub_ctx_t *ctx);
static void vub_hnsw_index_free(vub_hnsw_index_t *index);
static void vub_inv_snapshot_free(vub_inv_snapshot_t *snapshot);
static void vub_hnsw_thread_cleanup(void);
static void vub_scratchpad_thread_cleanup(void);

static vub_ctx_t *vub_read_context(vub_ctx_t *ctx) {
  return ctx && ctx->read_snapshot ? ctx->read_snapshot : ctx;
}

/* bulk snapshot owns only its lookup arrays; entries and indexes remain
 * alive in the owner until the transaction publishes or is destroyed */
static void vub_read_snapshot_free(vub_ctx_t *snapshot) {
  if (!snapshot)
    return;
  free(snapshot->entries);
  free(snapshot->id_table);
  free(snapshot->hnsw_delta_entries);
  free(snapshot);
}

static void vub_reset_hnsw_delta(vub_ctx_t *ctx) {
  if (ctx->staging_indexes)
    return;
  ctx->hnsw_delta_nodes = 0;
  ctx->hnsw_delta_entry_count = 0;
  memset(ctx->hnsw_delta_queued, 0, (size_t)ctx->max_entries);
  for (int i = 0; i < ctx->current_count; i++) {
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

/* stage sequence postings for an insertion/replacement, or deletion (NULL),
 * so allocation failure cannot leave postings referring to reassigned slots */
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
      return -1; /* duplicate */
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
    vub_id_table_rehash(ctx);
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

/* deterministic PRNG to generate identical projection vectors across restarts
 */
static float get_random_float_deterministic(unsigned int *state) {
  *state = *state * 1103515245 + 12345;
  unsigned int val = (*state / 65536) % 32768;
  return (float)val / 32768.0f * 2.0f - 1.0f; /* range [-1.0, 1.0] */
}

#define compute_dot_product vub_compute_dot_product
#define compute_euclidean_distance vub_compute_euclidean_distance
#define compute_cosine_similarity vub_compute_cosine_similarity

/* compute coarse LSH bit signature using random projections */
static uint32_t compute_coarse_signature(vub_ctx_t *ctx, const float *vector) {
  uint32_t signature = 0;
  int j;
  for (j = 0; j < 32; j++) {
    float dot =
        compute_dot_product(vector, ctx->projection_vectors[j], ctx->dimension);
    if (dot > 0.0f) {
      signature |= (1U << j);
    }
  }
  return signature;
}

static double compute_vector_norm(const float *vector, int dimension) {
  return vub_compute_vector_norm(vector, dimension);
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
    return compute_euclidean_distance(query_vector, seg->vector, dimension);
  }
  return compute_dot_product(query_vector, seg->vector, dimension);
}

static void vub_record_filter_tag(vub_ctx_t *ctx, const char *filter_tag) {
  if (ctx->read_owner)
    ctx = ctx->read_owner;
  if (filter_tag && filter_tag[0] != '\0') {
    if (__atomic_exchange_n(&ctx->shk_busy, 1U, __ATOMIC_ACQUIRE) == 0U) {
      shk_add(ctx->tag_popularity_sketch, filter_tag, 1);
      shk_ticks(ctx->tag_popularity_sketch, 1);
      __atomic_store_n(&ctx->shk_busy, 0U, __ATOMIC_RELEASE);
    }
  }
}

static void vub_unqueue_hnsw_delta(vub_ctx_t *ctx, int entry_idx) {
  if (!ctx->hnsw_delta_queued[entry_idx])
    return;
  for (int i = 0; i < ctx->hnsw_delta_entry_count; i++) {
    if (ctx->hnsw_delta_entries[i] == entry_idx) {
      ctx->hnsw_delta_entries[i] =
          ctx->hnsw_delta_entries[--ctx->hnsw_delta_entry_count];
      break;
    }
  }
  ctx->hnsw_delta_queued[entry_idx] = 0;
}

static void vub_queue_hnsw_delta(vub_ctx_t *ctx, int entry_idx,
                                 int segments_added) {
  if (segments_added > 0) {
    if (ctx->hnsw_delta_nodes <= INT_MAX - segments_added) {
      ctx->hnsw_delta_nodes += segments_added;
    } else {
      ctx->hnsw_delta_nodes = INT_MAX;
    }
  }
  if (ctx->hnsw_index && entry_idx >= 0 && entry_idx < ctx->max_entries &&
      !ctx->hnsw_delta_queued[entry_idx]) {
    ctx->hnsw_delta_queued[entry_idx] = 1;
    ctx->hnsw_delta_entries[ctx->hnsw_delta_entry_count++] = entry_idx;
  }
}

static int vub_maybe_compact_hnsw(vub_ctx_t *ctx) {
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
  if (ctx->hnsw_delta_nodes >= threshold) {
    return vub_rebuild_hnsw(ctx);
  }
  return 0;
}

/* initialize the database context */
vub_ctx_t *vub_init(const vub_config_t *config) {
  if (!config || config->dimension <= 0 || config->max_entries <= 0 ||
      config->metric < VUB_METRIC_COSINE ||
      config->metric > VUB_METRIC_DOT_PRODUCT || config->hnsw_m < 0 ||
      config->hnsw_m == 1 || config->hnsw_m > 64 ||
      config->hnsw_ef_construction < 0 || config->hnsw_ef_construction > 4096 ||
      config->hnsw_ef_search < 0 || config->hnsw_ef_search > 4096 ||
      config->hnsw_delta_limit < 0 || config->hnsw_delta_limit > 1048576 ||
      (config->hnsw_m > 0 && config->hnsw_ef_construction > 0 &&
       config->hnsw_ef_construction < config->hnsw_m) ||
      (size_t)config->dimension > SIZE_MAX / sizeof(float) ||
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
  ctx->current_count = 0;
  ctx->published_count = 0;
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
  ctx->id_table =
      vub_id_table_create(config->max_entries, &ctx->id_table_capacity);
  ctx->hnsw_delta_entries =
      malloc((size_t)config->max_entries * sizeof(*ctx->hnsw_delta_entries));
  ctx->hnsw_delta_queued =
      calloc((size_t)config->max_entries, sizeof(*ctx->hnsw_delta_queued));
  if (!ctx->entries || !ctx->id_table || !ctx->hnsw_delta_entries ||
      !ctx->hnsw_delta_queued) {
    free(ctx->hnsw_delta_queued);
    free(ctx->hnsw_delta_entries);
    free(ctx->id_table);
    free(ctx->entries);
    free(ctx);
    return NULL;
  }

  /* initialize memory arena with 4MB pages */
  ctx->arena = vub_arena_create(4 * 1024 * 1024);
  if (!ctx->arena) {
    free(ctx->hnsw_delta_queued);
    free(ctx->hnsw_delta_entries);
    free(ctx->id_table);
    free(ctx->entries);
    free(ctx);
    return NULL;
  }

  /* generate 32 deterministic projection vectors for coarse LSH signature */
  ctx->projection_vectors = malloc(32 * sizeof(float *));
  if (!ctx->projection_vectors) {
    vub_arena_destroy(ctx->arena);
    free(ctx->hnsw_delta_queued);
    free(ctx->hnsw_delta_entries);
    free(ctx->id_table);
    free(ctx->entries);
    free(ctx);
    return NULL;
  }

  unsigned int prng_state = 1337; /* fixed seed */
  int j, i;
  for (j = 0; j < 32; j++) {
    ctx->projection_vectors[j] =
        malloc((size_t)config->dimension * sizeof(float));
    if (!ctx->projection_vectors[j]) {
      while (j > 0) {
        free(ctx->projection_vectors[--j]);
      }
      free(ctx->projection_vectors);
      vub_arena_destroy(ctx->arena);
      free(ctx->hnsw_delta_queued);
      free(ctx->hnsw_delta_entries);
      free(ctx->id_table);
      free(ctx->entries);
      free(ctx);
      return NULL;
    }
    for (i = 0; i < config->dimension; i++) {
      ctx->projection_vectors[j][i] =
          get_random_float_deterministic(&prng_state);
    }
    /* normalize projection vector */
    float sum_sq = 0.0f;
    for (i = 0; i < config->dimension; i++) {
      sum_sq += ctx->projection_vectors[j][i] * ctx->projection_vectors[j][i];
    }
    if (sum_sq > 0.0f) {
      float norm = sqrtf(sum_sq);
      for (i = 0; i < config->dimension; i++) {
        ctx->projection_vectors[j][i] /= norm;
      }
    }
  }

  ctx->max_hash_frequency =
      config->max_hash_frequency > 0 ? config->max_hash_frequency : 20;
  memset(&ctx->hk_sketch, 0, sizeof(ctx->hk_sketch));

  ctx->tag_popularity_sketch = shk_new(10, 1000, 512, 4, 0.95f, 10);
  if (!ctx->tag_popularity_sketch) {
    for (j = 0; j < 32; j++) {
      free(ctx->projection_vectors[j]);
    }
    free(ctx->projection_vectors);
    vub_arena_destroy(ctx->arena);
    free(ctx->hnsw_delta_queued);
    free(ctx->hnsw_delta_entries);
    free(ctx->id_table);
    free(ctx->entries);
    free(ctx);
    return NULL;
  }

  return ctx;
}

static int vub_find_writer_idx(const vub_ctx_t *ctx, const char *id) {
  uint32_t h = murmur3_32(id, (uint32_t)strlen(id), 0);
  return vub_id_table_find(ctx->id_table, ctx->id_table_capacity, ctx->entries,
                           id, h);
}

/* find an entry by ID in O(1) */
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
  return ctx->metric;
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
  if (!ctx->bulk_loading) {
    vub_unqueue_hnsw_delta(ctx, idx);
    vub_unqueue_hnsw_delta(ctx, last_idx);
  }
  if (idx != last_idx) {
    vub_entry_t *moved = ctx->entries[last_idx];
    /* resolve the old table slot before replacing the old array positions */
    vub_id_table_update_index(ctx, moved->id, idx);
    ctx->entries[idx] = moved;
    if (moved && !ctx->bulk_loading && ctx->hnsw_index) {
      int added = moved->in_hnsw ? moved->segment_count : 0;
      moved->in_hnsw = 0;
      vub_queue_hnsw_delta(ctx, idx, added);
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
  }
  return 0;
}

/* insert or update document segments by ID */
int vub_insert_segments(vub_ctx_t *ctx, const char *id,
                        const vub_segment_t *segments, int segment_count,
                        const uint8_t *metadata, int metadata_size) {
  int ret = 0;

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
        !isfinite(segments[input_idx].boost)) {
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
  int target_idx = -1;

  if (!was_update && ctx->current_count >= ctx->max_entries) {
    return -1; /* full */
  }

  vub_entry_t *entry = vub_arena_alloc(ctx->arena, sizeof(vub_entry_t));
  char *id_copy = vub_arena_alloc(ctx->arena, strlen(id) + 1);
  vub_segment_t *segments_copy = vub_arena_alloc(
      ctx->arena, (size_t)segment_count * sizeof(vub_segment_t));

  if (!entry || !id_copy || !segments_copy) {
    return -2; /* OOM */
  }

  strcpy(id_copy, id);

  int s;
  for (s = 0; s < segment_count; s++) {
    float *vector_copy =
        vub_arena_alloc(ctx->arena, (size_t)ctx->dimension * sizeof(float));
    uint8_t *quantized_vector =
        vub_arena_alloc(ctx->arena, (size_t)ctx->dimension * sizeof(uint8_t));
    if (!vector_copy || !quantized_vector) {
      return -2;
    }
    memcpy(vector_copy, segments[s].vector,
           (size_t)ctx->dimension * sizeof(float));

    int d;
    for (d = 0; d < ctx->dimension; d++) {
      float val = vector_copy[d];
      if (val < -1.0f)
        val = -1.0f;
      if (val > 1.0f)
        val = 1.0f;
      quantized_vector[d] = (uint8_t)roundf(255.0f * (val + 1.0f) / 2.0f);
    }

    segments_copy[s] = segments[s];
    segments_copy[s].vector = vector_copy;
    segments_copy[s].quantized_vector = quantized_vector;
    segments_copy[s].quantized_norm =
        vub_compute_sq8_norm(quantized_vector, ctx->dimension);
    segments_copy[s].coarse_sig = compute_coarse_signature(ctx, vector_copy);
    segments_copy[s].vector_norm =
        compute_vector_norm(vector_copy, ctx->dimension);
    if (segments_copy[s].boost <= 0.0f) {
      segments_copy[s].boost = 1.0f;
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
    return -2;
  }

  if (was_update) {
    target_idx = old_idx;
    ctx->entries[target_idx] = entry;
    ret = 1;
  } else {
    target_idx = ctx->current_count++;
    ctx->entries[target_idx] = entry;
    vub_id_table_insert(ctx, entry->id, target_idx);
    ret = 0;
  }

  if (!ctx->bulk_loading) {
    ctx->published_count = ctx->current_count;
    if (new_inv) {
      vub_inv_snapshot_free(ctx->inv_snapshot);
      ctx->inv_snapshot = new_inv;
    }
    vub_queue_hnsw_delta(ctx, target_idx, segment_count);
    if (vub_maybe_compact_hnsw(ctx) != 0) {
      return -2;
    }
  }
  return ret;
}

/* delete a vector by ID */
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
  snapshot->id_table =
      malloc(ctx->id_table_capacity * sizeof(*snapshot->id_table));
  snapshot->hnsw_delta_entries = malloc(
      (size_t)(ctx->hnsw_delta_entry_count ? ctx->hnsw_delta_entry_count : 1) *
      sizeof(*snapshot->hnsw_delta_entries));
  if (!snapshot->entries || !snapshot->id_table ||
      !snapshot->hnsw_delta_entries) {
    vub_read_snapshot_free(snapshot);
    return -2;
  }
  memcpy(snapshot->entries, ctx->entries,
         (size_t)ctx->current_count * sizeof(*snapshot->entries));
  memcpy(snapshot->id_table, ctx->id_table,
         ctx->id_table_capacity * sizeof(*snapshot->id_table));
  memcpy(snapshot->hnsw_delta_entries, ctx->hnsw_delta_entries,
         (size_t)ctx->hnsw_delta_entry_count *
             sizeof(*snapshot->hnsw_delta_entries));
  snapshot->read_owner = ctx;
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

/* rebuild the HNSW base index from the current live entries */
int vub_compact_index(vub_ctx_t *ctx) {
  if (!ctx) {
    return -1;
  }
  if (ctx->bulk_loading) {
    return -3;
  }
  return vub_rebuild_hnsw(ctx) == 0 ? 0 : -2;
}

/* helper structures for sorting search results */
typedef struct {
  int entry_idx;
  int segment_idx;
  float score;
} temp_score_t;

typedef struct {
  int entry_idx;
  int segment_idx;
  int distance;
} coarse_candidate_t;

static int compare_scores_desc(const void *a, const void *b) {
  float sa = ((const temp_score_t *)a)->score;
  float sb = ((const temp_score_t *)b)->score;
  return (sb > sa) - (sb < sa);
}

static int compare_scores_asc(const void *a, const void *b) {
  float sa = ((const temp_score_t *)a)->score;
  float sb = ((const temp_score_t *)b)->score;
  return (sa > sb) - (sa < sb);
}

static int compare_candidates_asc(const void *a, const void *b) {
  int da = ((const coarse_candidate_t *)a)->distance;
  int db = ((const coarse_candidate_t *)b)->distance;
  return da - db;
}

static int temp_score_is_better(vub_metric_t metric, const temp_score_t *a,
                                const temp_score_t *b) {
  return metric == VUB_METRIC_EUCLIDEAN ? a->score < b->score
                                        : a->score > b->score;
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

  qsort(scores, (size_t)retained, sizeof(*scores),
        metric == VUB_METRIC_EUCLIDEAN ? compare_scores_asc
                                       : compare_scores_desc);
  return retained;
}

static void coarse_heap_down(coarse_candidate_t *candidates, int count,
                             int root) {
  while (1) {
    int worst = root;
    int left = root * 2 + 1;
    int right = left + 1;
    if (left < count &&
        candidates[left].distance > candidates[worst].distance) {
      worst = left;
    }
    if (right < count &&
        candidates[right].distance > candidates[worst].distance) {
      worst = right;
    }
    if (worst == root) {
      return;
    }
    coarse_candidate_t tmp = candidates[root];
    candidates[root] = candidates[worst];
    candidates[worst] = tmp;
    root = worst;
  }
}

static int vub_retain_nearest_candidates(coarse_candidate_t *candidates,
                                         int candidate_count, int limit) {
  int retained = candidate_count < limit ? candidate_count : limit;
  int i;
  for (i = retained / 2 - 1; i >= 0; i--) {
    coarse_heap_down(candidates, retained, i);
  }
  for (i = retained; i < candidate_count; i++) {
    if (candidates[i].distance < candidates[0].distance) {
      candidates[0] = candidates[i];
      coarse_heap_down(candidates, retained, 0);
    }
  }
  qsort(candidates, (size_t)retained, sizeof(*candidates),
        compare_candidates_asc);
  return retained;
}

/* thread-local contention-free search context buffers */
typedef struct {
  temp_score_t *scores;
  coarse_candidate_t *candidates;
  int capacity;
} vub_scratchpad_t;

static __thread vub_scratchpad_t *t_scratchpad = NULL;
static pthread_key_t vub_scratchpad_key;
static pthread_once_t vub_scratchpad_key_once = PTHREAD_ONCE_INIT;
static int vub_scratchpad_key_status;

static void vub_scratchpad_destroy(vub_scratchpad_t *scratchpad) {
  if (!scratchpad) {
    return;
  }
  free(scratchpad->scores);
  free(scratchpad->candidates);
  free(scratchpad);
}

static void vub_scratchpad_destructor(void *opaque) {
  vub_scratchpad_destroy((vub_scratchpad_t *)opaque);
}

static void vub_scratchpad_make_key(void) {
  vub_scratchpad_key_status =
      pthread_key_create(&vub_scratchpad_key, vub_scratchpad_destructor);
}

static void vub_scratchpad_thread_cleanup(void) {
  if (t_scratchpad) {
    pthread_setspecific(vub_scratchpad_key, NULL);
    vub_scratchpad_destroy(t_scratchpad);
    t_scratchpad = NULL;
  }
}

static int vub_scratchpad_ensure(int required) {
  if (required <= 0) {
    return 0;
  }
  if (pthread_once(&vub_scratchpad_key_once, vub_scratchpad_make_key) != 0 ||
      vub_scratchpad_key_status != 0) {
    return -1;
  }
  if (t_scratchpad && required <= t_scratchpad->capacity) {
    return 0;
  }
  if (!t_scratchpad) {
    t_scratchpad = calloc(1, sizeof(*t_scratchpad));
    if (!t_scratchpad) {
      return -1;
    }
    if (pthread_setspecific(vub_scratchpad_key, t_scratchpad) != 0) {
      free(t_scratchpad);
      t_scratchpad = NULL;
      return -1;
    }
  }
  int capacity = required > 1000 ? required : 1000;
  if (required > 1000 && required <= INT_MAX / 2) {
    capacity = required * 2;
  }
  temp_score_t *scores = malloc((size_t)capacity * sizeof(*scores));
  coarse_candidate_t *candidates =
      malloc((size_t)capacity * sizeof(*candidates));
  if (!scores || !candidates) {
    free(scores);
    free(candidates);
    return -1;
  }
  free(t_scratchpad->scores);
  free(t_scratchpad->candidates);
  t_scratchpad->scores = scores;
  t_scratchpad->candidates = candidates;
  t_scratchpad->capacity = capacity;
  return 0;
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

    if (vub_result_set_identity(&results[i], entry->id, entry->metadata,
                                entry->metadata_size) != 0) {
      return i;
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

/* query an explicit coarse-LSH candidate budget; databases smaller than the
 * budget are searched exhaustively */
int vub_query_approx(vub_ctx_t *ctx, const float *query_vector,
                     const char *filter_tag, int top_k, int candidate_limit,
                     vub_query_result_t *results) {
  ctx = vub_read_context(ctx);
  int count = 0;
  int i, s;

  if (!vub_valid_query_args(ctx, query_vector, top_k, results) ||
      candidate_limit <= 0) {
    return -1;
  }

  if (filter_tag && filter_tag[0] == '\0') {
    filter_tag = NULL;
  }
  vub_record_filter_tag(ctx, filter_tag);

  int entry_count = vub_count(ctx);
  if (entry_count == 0) {
    return 0;
  }

  int total_segments = 0;
  for (i = 0; i < entry_count; i++) {
    total_segments += ctx->entries[i]->segment_count;
  }

  if (total_segments == 0) {
    return 0;
  }

  if (vub_scratchpad_ensure(total_segments) != 0) {
    return -2;
  }

  double query_norm = ctx->metric == VUB_METRIC_COSINE
                          ? compute_vector_norm(query_vector, ctx->dimension)
                          : 0.0f;

  if (total_segments <= candidate_limit) {
    temp_score_t *scores = t_scratchpad->scores;
    int idx = 0;
    for (i = 0; i < entry_count; i++) {
      vub_entry_t *entry = ctx->entries[i];
      for (s = 0; s < entry->segment_count; s++) {
        vub_segment_t *seg = &entry->segments[s];
        if (filter_tag && strcmp(seg->tag, filter_tag) != 0) {
          continue;
        }
        scores[idx].entry_idx = i;
        scores[idx].segment_idx = s;
        float similarity = vub_score_segment(ctx->metric, ctx->dimension,
                                             query_vector, query_norm, seg);
        scores[idx].score = similarity * seg->boost;
        idx++;
      }
    }

    if (idx == 0) {
      return 0;
    }

    count = vub_retain_top_scores(scores, idx, top_k, ctx->metric);
    count = vub_materialize_results(ctx, scores, count, results);
  } else {
    uint32_t query_sig = compute_coarse_signature(ctx, query_vector);
    coarse_candidate_t *candidates = t_scratchpad->candidates;

    int idx = 0;
    for (i = 0; i < entry_count; i++) {
      vub_entry_t *entry = ctx->entries[i];
      for (s = 0; s < entry->segment_count; s++) {
        vub_segment_t *seg = &entry->segments[s];
        if (filter_tag && strcmp(seg->tag, filter_tag) != 0) {
          continue;
        }
        candidates[idx].entry_idx = i;
        candidates[idx].segment_idx = s;
        candidates[idx].distance =
            __builtin_popcount(seg->coarse_sig ^ query_sig);
        idx++;
      }
    }

    if (idx == 0) {
      return 0;
    }

    int m = candidate_limit;
    if (m < top_k) {
      m = top_k;
    }
    if (m > idx) {
      m = idx;
    }
    m = vub_retain_nearest_candidates(candidates, idx, m);

    temp_score_t *scores = t_scratchpad->scores;
    for (i = 0; i < m; i++) {
      int entry_idx = candidates[i].entry_idx;
      int seg_idx = candidates[i].segment_idx;
      vub_segment_t *seg = &ctx->entries[entry_idx]->segments[seg_idx];
      scores[i].entry_idx = entry_idx;
      scores[i].segment_idx = seg_idx;
      float similarity = vub_score_segment(ctx->metric, ctx->dimension,
                                           query_vector, query_norm, seg);
      scores[i].score = similarity * seg->boost;
    }

    count = vub_retain_top_scores(scores, m, top_k, ctx->metric);
    count = vub_materialize_results(ctx, scores, count, results);
  }

  return count;
}

/* exhaustive nearest-neighbor query */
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

/* query database prioritizing recent entries backwards with early-termination
 * threshold */
int vub_query_recent(vub_ctx_t *ctx, const float *query_vector,
                     const char *filter_tag, int top_k,
                     float early_term_threshold, vub_query_result_t *results) {
  ctx = vub_read_context(ctx);
  int count = 0;

  if (!vub_valid_query_args(ctx, query_vector, top_k, results) ||
      !isfinite(early_term_threshold)) {
    return -1;
  }

  if (filter_tag && filter_tag[0] == '\0') {
    filter_tag = NULL;
  }
  vub_record_filter_tag(ctx, filter_tag);

  int entry_count = vub_count(ctx);
  if (entry_count == 0) {
    return 0;
  }

  int total_segments = 0;
  int e;
  for (e = 0; e < entry_count; e++) {
    total_segments += ctx->entries[e]->segment_count;
  }

  if (total_segments == 0) {
    return 0;
  }

  if (vub_scratchpad_ensure(total_segments) != 0) {
    return -2;
  }
  temp_score_t *scores = t_scratchpad->scores;
  double query_norm = ctx->metric == VUB_METRIC_COSINE
                          ? compute_vector_norm(query_vector, ctx->dimension)
                          : 0.0f;

  int idx = 0;
  int early_terminated = 0;

  for (e = entry_count - 1; e >= 0; e--) {
    vub_entry_t *entry = ctx->entries[e];

    int s;
    for (s = entry->segment_count - 1; s >= 0; s--) {
      vub_segment_t *seg = &entry->segments[s];

      if (filter_tag && strcmp(seg->tag, filter_tag) != 0) {
        continue;
      }

      float similarity = vub_score_segment(ctx->metric, ctx->dimension,
                                           query_vector, query_norm, seg);

      scores[idx].entry_idx = e;
      scores[idx].segment_idx = s;
      scores[idx].score = similarity * seg->boost;
      idx++;

      if (early_term_threshold > 0.0f) {
        int matched = ctx->metric == VUB_METRIC_EUCLIDEAN
                          ? (similarity <= early_term_threshold)
                          : (similarity >= early_term_threshold);
        if (matched) {
          early_terminated = 1;
          break;
        }
      }
    }
    if (early_terminated) {
      break;
    }
  }

  if (idx == 0) {
    return 0;
  }

  count = vub_retain_top_scores(scores, idx, top_k, ctx->metric);
  count = vub_materialize_results(ctx, scores, count, results);
  return count;
}

/* save the database to a binary file */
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

  if (!vub_write_bytes(f, &ctx->dimension, sizeof(ctx->dimension)) ||
      !vub_write_bytes(f, &ctx->metric, sizeof(ctx->metric)) ||
      !vub_write_bytes(f, &ctx->current_count, sizeof(ctx->current_count))) {
    goto save_failed;
  }

  for (i = 0; i < ctx->current_count; i++) {
    vub_entry_t *entry = ctx->entries[i];
    int id_len = (int)strlen(entry->id);
    if (!vub_write_bytes(f, &id_len, sizeof(id_len)) ||
        !vub_write_bytes(f, entry->id, (size_t)id_len) ||
        !vub_write_bytes(f, &entry->segment_count,
                         sizeof(entry->segment_count)) ||
        !vub_write_bytes(f, &entry->event_count, sizeof(entry->event_count)) ||
        !vub_write_bytes(f, &entry->metadata_size,
                         sizeof(entry->metadata_size))) {
      goto save_failed;
    }

    if (entry->metadata_size > 0 &&
        !vub_write_bytes(f, entry->metadata, (size_t)entry->metadata_size)) {
      goto save_failed;
    }

    for (s = 0; s < entry->segment_count; s++) {
      vub_segment_t *seg = &entry->segments[s];
      if (!vub_write_bytes(f, seg->vector,
                           (size_t)ctx->dimension * sizeof(float)) ||
          !vub_write_bytes(f, &seg->coarse_sig, sizeof(seg->coarse_sig)) ||
          !vub_write_bytes(f, &seg->start_time, sizeof(seg->start_time)) ||
          !vub_write_bytes(f, &seg->end_time, sizeof(seg->end_time)) ||
          !vub_write_bytes(f, &seg->start_offset, sizeof(seg->start_offset)) ||
          !vub_write_bytes(f, &seg->end_offset, sizeof(seg->end_offset)) ||
          !vub_write_bytes(f, &seg->start_line, sizeof(seg->start_line)) ||
          !vub_write_bytes(f, &seg->start_col, sizeof(seg->start_col)) ||
          !vub_write_bytes(f, &seg->end_line, sizeof(seg->end_line)) ||
          !vub_write_bytes(f, &seg->end_col, sizeof(seg->end_col)) ||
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

typedef struct {
  const uint8_t *ptr;
  const uint8_t *end;
} vub_file_reader_t;

static int vub_read_bytes(vub_file_reader_t *reader, void *out, size_t size) {
  size_t remaining = (size_t)(reader->end - reader->ptr);
  if (size > remaining) {
    return 0;
  }
  if (out) {
    memcpy(out, reader->ptr, size);
  }
  reader->ptr += size;
  return 1;
}

static int vub_skip_array(vub_file_reader_t *reader, size_t count,
                          size_t item_size) {
  if (count > SIZE_MAX / item_size) {
    return 0;
  }
  return vub_read_bytes(reader, NULL, count * item_size);
}

static int vub_validate_file(const void *data, size_t size, int dimension,
                             int max_entries, int *metric_out, int *count_out) {
  vub_file_reader_t reader = {(const uint8_t *)data,
                              (const uint8_t *)data + size};
  int dim, metric, count;
  if (!vub_read_bytes(&reader, &dim, sizeof(dim)) ||
      !vub_read_bytes(&reader, &metric, sizeof(metric)) ||
      !vub_read_bytes(&reader, &count, sizeof(count)) || dim != dimension ||
      metric < VUB_METRIC_COSINE || metric > VUB_METRIC_DOT_PRODUCT ||
      count < 0 || count > max_entries) {
    return 0;
  }

  int i;
  for (i = 0; i < count; i++) {
    int id_len, segment_count, event_count, metadata_size;
    if (!vub_read_bytes(&reader, &id_len, sizeof(id_len)) || id_len <= 0 ||
        !vub_skip_array(&reader, (size_t)id_len, sizeof(char)) ||
        !vub_read_bytes(&reader, &segment_count, sizeof(segment_count)) ||
        !vub_read_bytes(&reader, &event_count, sizeof(event_count)) ||
        !vub_read_bytes(&reader, &metadata_size, sizeof(metadata_size)) ||
        segment_count < 0 || event_count < 0 || metadata_size < 0 ||
        !vub_skip_array(&reader, (size_t)metadata_size, sizeof(uint8_t))) {
      return 0;
    }

    int s;
    for (s = 0; s < segment_count; s++) {
      if (!vub_skip_array(&reader, (size_t)dim, sizeof(float)) ||
          !vub_skip_array(&reader, 1, sizeof(uint32_t)) ||
          !vub_skip_array(&reader, 3, sizeof(float)) ||
          !vub_skip_array(&reader, 6, sizeof(int)) ||
          !vub_skip_array(&reader, 32, sizeof(char))) {
        return 0;
      }
    }
    if (!vub_skip_array(&reader, (size_t)event_count,
                        sizeof(uint32_t) + sizeof(float))) {
      return 0;
    }
  }

  if (reader.ptr != reader.end) {
    return 0;
  }
  *metric_out = metric;
  *count_out = count;
  return 1;
}

/* load and validate a database through a read-only memory map */
int vub_load(vub_ctx_t *ctx, const char *filepath) {
  int i, s, e;

  if (!ctx || !filepath || filepath[0] == '\0') {
    return -1;
  }
  if (ctx->bulk_loading)
    return -1;

  int fd = open(filepath, O_RDONLY);
  if (fd < 0) {
    return -1;
  }

  struct stat st;
  if (fstat(fd, &st) < 0 || st.st_size < (off_t)(3 * sizeof(int))) {
    close(fd);
    return -2;
  }

  void *map_base =
      mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (map_base == MAP_FAILED) {
    return -3;
  }

  int metric, count;
  if (!vub_validate_file(map_base, (size_t)st.st_size, ctx->dimension,
                         ctx->max_entries, &metric, &count)) {
    munmap(map_base, (size_t)st.st_size);
    return -4;
  }

  vub_file_reader_t reader = {(const uint8_t *)map_base,
                              (const uint8_t *)map_base + st.st_size};
  int dim;
  vub_read_bytes(&reader, &dim, sizeof(dim));
  vub_read_bytes(&reader, &metric, sizeof(metric));
  vub_read_bytes(&reader, &count, sizeof(count));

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
    munmap(map_base, (size_t)st.st_size);
    return -5;
  }
  int loaded_count = 0;
  int load_err = -5;

  for (i = 0; i < count; i++) {
    int id_len = 0;
    vub_read_bytes(&reader, &id_len, sizeof(id_len));

    char *id = vub_arena_alloc(new_arena, (size_t)id_len + 1);
    if (!id)
      goto load_failed;
    vub_read_bytes(&reader, id, (size_t)id_len);
    id[id_len] = '\0';
    if (id[0] == '\0' || (int)strlen(id) != id_len) {
      load_err = -4;
      goto load_failed;
    }

    int segment_count = 0, event_count = 0;
    vub_read_bytes(&reader, &segment_count, sizeof(segment_count));
    vub_read_bytes(&reader, &event_count, sizeof(event_count));

    int metadata_size = 0;
    vub_read_bytes(&reader, &metadata_size, sizeof(metadata_size));
    uint8_t *metadata = NULL;
    if (metadata_size > 0) {
      metadata = vub_arena_alloc(new_arena, (size_t)metadata_size);
      if (!metadata)
        goto load_failed;
      vub_read_bytes(&reader, metadata, (size_t)metadata_size);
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
        segments[s].vector =
            vub_arena_alloc(new_arena, (size_t)dim * sizeof(float));
        if (!segments[s].vector)
          goto load_failed;
        vub_read_bytes(&reader, segments[s].vector,
                       (size_t)dim * sizeof(float));
        vub_read_bytes(&reader, &segments[s].coarse_sig,
                       sizeof(segments[s].coarse_sig));
        vub_read_bytes(&reader, &segments[s].start_time,
                       sizeof(segments[s].start_time));
        vub_read_bytes(&reader, &segments[s].end_time,
                       sizeof(segments[s].end_time));
        vub_read_bytes(&reader, &segments[s].start_offset,
                       sizeof(segments[s].start_offset));
        vub_read_bytes(&reader, &segments[s].end_offset,
                       sizeof(segments[s].end_offset));
        vub_read_bytes(&reader, &segments[s].start_line,
                       sizeof(segments[s].start_line));
        vub_read_bytes(&reader, &segments[s].start_col,
                       sizeof(segments[s].start_col));
        vub_read_bytes(&reader, &segments[s].end_line,
                       sizeof(segments[s].end_line));
        vub_read_bytes(&reader, &segments[s].end_col,
                       sizeof(segments[s].end_col));
        vub_read_bytes(&reader, &segments[s].boost, sizeof(segments[s].boost));
        vub_read_bytes(&reader, segments[s].tag, sizeof(segments[s].tag));
        segments[s].tag[sizeof(segments[s].tag) - 1] = '\0';

        if (!isfinite(segments[s].start_time) ||
            !isfinite(segments[s].end_time) || !isfinite(segments[s].boost)) {
          load_err = -4;
          goto load_failed;
        }
        if (segments[s].boost <= 0.0f) {
          segments[s].boost = 1.0f;
        }

        uint8_t *quantized_vector =
            vub_arena_alloc(new_arena, (size_t)dim * sizeof(uint8_t));
        if (!quantized_vector) {
          goto load_failed;
        }
        int d;
        for (d = 0; d < dim; d++) {
          float val = segments[s].vector[d];
          if (!isfinite(val)) {
            load_err = -4;
            goto load_failed;
          }
          if (val < -1.0f)
            val = -1.0f;
          if (val > 1.0f)
            val = 1.0f;
          quantized_vector[d] = (uint8_t)roundf(255.0f * (val + 1.0f) / 2.0f);
        }
        segments[s].quantized_vector = quantized_vector;
        segments[s].quantized_norm =
            vub_compute_sq8_norm(quantized_vector, dim);
        segments[s].coarse_sig =
            compute_coarse_signature(ctx, segments[s].vector);
        segments[s].vector_norm = compute_vector_norm(segments[s].vector, dim);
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
        vub_read_bytes(&reader, &events[e].feature_hash,
                       sizeof(events[e].feature_hash));
        vub_read_bytes(&reader, &events[e].timestamp,
                       sizeof(events[e].timestamp));
        if (!isfinite(events[e].timestamp)) {
          load_err = -4;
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
  memset(&ctx->hk_sketch, 0, sizeof(ctx->hk_sketch));

  munmap(map_base, (size_t)st.st_size);

  vub_publish_indexes(ctx, new_hnsw, new_inv);
  return 0;

load_failed:
  vub_arena_destroy(new_arena);
  free(new_entries);
  free(new_id_table);
  munmap(map_base, (size_t)st.st_size);
  return load_err;
}

/* destroy the database and release memory */
void vub_destroy(vub_ctx_t *ctx) {
  if (!ctx)
    return;

  vub_read_snapshot_free(ctx->read_snapshot);
  vub_hnsw_index_free(ctx->hnsw_index);
  vub_inv_snapshot_free(ctx->inv_snapshot);

  int j;
  for (j = 0; j < 32; j++) {
    free(ctx->projection_vectors[j]);
  }
  free(ctx->projection_vectors);

  free(ctx->hnsw_delta_queued);
  free(ctx->hnsw_delta_entries);
  free(ctx->id_table);
  free(ctx->entries);
  vub_arena_destroy(ctx->arena);

  vub_scratchpad_thread_cleanup();
  vub_hnsw_thread_cleanup();

  shk_free(ctx->tag_popularity_sketch);
  free(ctx);
}

/* insert a sparse time-series sequence document */
int vub_insert_sequence(vub_ctx_t *ctx, const char *id,
                        const vub_seq_event_t *events, int event_count) {
  int ret = 0;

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
  int target_idx = -1;

  if (!was_update && ctx->current_count >= ctx->max_entries) {
    return -1; /* full */
  }

  vub_entry_t *entry = vub_arena_alloc(ctx->arena, sizeof(vub_entry_t));
  char *id_copy = vub_arena_alloc(ctx->arena, strlen(id) + 1);
  vub_seq_event_t *events_copy = vub_arena_alloc(
      ctx->arena, (size_t)event_count * sizeof(vub_seq_event_t));

  if (!entry || !id_copy || !events_copy) {
    return -2; /* OOM */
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
  entry->in_hnsw = 1; /* 0 segments, nothing to scan in HNSW delta */

  vub_inv_snapshot_t *new_inv = NULL;
  if (!ctx->bulk_loading &&
      vub_prepare_inv_change(ctx, was_update ? old_idx : ctx->current_count,
                             entry, &new_inv) != 0) {
    return -2;
  }

  if (was_update) {
    target_idx = old_idx;
    ctx->entries[target_idx] = entry;
    ret = 1;
  } else {
    target_idx = ctx->current_count++;
    ctx->entries[target_idx] = entry;
    vub_id_table_insert(ctx, entry->id, target_idx);
    ret = 0;
  }

  int e;
  for (e = 0; e < event_count; e++) {
    (void)hk_update(&ctx->hk_sketch, events_copy[e].feature_hash);
  }

  if (!ctx->bulk_loading) {
    ctx->published_count = ctx->current_count;
    vub_inv_snapshot_free(ctx->inv_snapshot);
    ctx->inv_snapshot = new_inv;
  }
  return ret;
}

/* temporary match bin structure for sorting sequence query results */
typedef struct {
  int entry_idx; /* -1 when slot is empty */
  int time_bin;
  int count;
} local_bin_match_t;

static int compare_bin_matches_desc(const void *a, const void *b) {
  const local_bin_match_t *ma = (const local_bin_match_t *)a;
  const local_bin_match_t *mb = (const local_bin_match_t *)b;
  if (mb->count != ma->count) {
    return mb->count - ma->count;
  }
  return ma->entry_idx - mb->entry_idx;
}

static uint32_t match_bin_hash(int entry_idx, int time_bin) {
  return murmur3_32_int((uint32_t)entry_idx, (uint32_t)time_bin);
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
                              int *count_ptr, int entry_idx, int time_bin) {
  int capacity = *capacity_ptr;
  if ((size_t)(*count_ptr + 1) * 10 >= (size_t)capacity * 7) {
    if (capacity > INT_MAX / 2) {
      return -1;
    }
    int new_capacity = capacity * 2;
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
      (*table_ptr)[slot].count++;
      return 0;
    }
    slot = (slot + 1) & (size_t)(capacity - 1);
  }
  (*table_ptr)[slot].entry_idx = entry_idx;
  (*table_ptr)[slot].time_bin = time_bin;
  (*table_ptr)[slot].count = 1;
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

/* query database using a sparse time-series sequence */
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

  if (vub_count(ctx) == 0 || !ctx->inv_snapshot ||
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
  for (q = 0; q < query_event_count; q++) {
    int first = 0, range_count = 0;
    vub_seq_posting_range(ctx->inv_snapshot, query_events[q].feature_hash,
                          &first, &range_count);
    int p;
    for (p = 0; p < range_count; p++) {
      const vub_seq_posting_t *posting =
          &ctx->inv_snapshot->postings[first + p];
      double bin_value =
          round((double)(posting->timestamp - query_events[q].timestamp) /
                (double)time_bin_width);
      if (bin_value >= INT_MIN && bin_value <= INT_MAX &&
          match_table_insert(&matches, &matches_capacity, &matches_count,
                             posting->entry_idx, (int)bin_value) != 0) {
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
      if (!match_entry ||
          vub_result_set_identity(&results[m], match_entry->id,
                                  match_entry->metadata,
                                  match_entry->metadata_size) != 0) {
        count = m;
        break;
      }
      results[m].score = (float)matches[m].count / (float)query_event_count;
      results[m].start_time = (float)matches[m].time_bin * time_bin_width;
      results[m].end_time = results[m].start_time;
      results[m].start_offset = 0;
      results[m].end_offset = 0;
      results[m].start_line = 0;
      results[m].start_col = 0;
      results[m].end_line = 0;
      results[m].end_col = 0;
    }
  }

  free(matches);
  return count;
}

/* append a single segment to an existing document entry */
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
      !isfinite(segment->boost)) {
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

  int new_count = entry->segment_count + 1;
  vub_segment_t *new_segs =
      vub_arena_alloc(ctx->arena, (size_t)new_count * sizeof(vub_segment_t));
  if (!new_segs) {
    return -2;
  }

  int s;
  for (s = 0; s < entry->segment_count; s++) {
    new_segs[s] = entry->segments[s];
  }

  float *vector_copy =
      vub_arena_alloc(ctx->arena, (size_t)ctx->dimension * sizeof(float));
  uint8_t *quant_copy =
      vub_arena_alloc(ctx->arena, (size_t)ctx->dimension * sizeof(uint8_t));
  if (!vector_copy || !quant_copy) {
    return -2;
  }
  memcpy(vector_copy, segment->vector, (size_t)ctx->dimension * sizeof(float));

  for (d = 0; d < ctx->dimension; d++) {
    float val = vector_copy[d];
    if (val < -1.0f) {
      val = -1.0f;
    }
    if (val > 1.0f) {
      val = 1.0f;
    }
    quant_copy[d] = (uint8_t)roundf(255.0f * (val + 1.0f) / 2.0f);
  }

  new_segs[entry->segment_count] = *segment;
  new_segs[entry->segment_count].vector = vector_copy;
  new_segs[entry->segment_count].quantized_vector = quant_copy;
  new_segs[entry->segment_count].quantized_norm =
      vub_compute_sq8_norm(quant_copy, ctx->dimension);
  new_segs[entry->segment_count].coarse_sig =
      compute_coarse_signature(ctx, vector_copy);
  new_segs[entry->segment_count].vector_norm =
      compute_vector_norm(vector_copy, ctx->dimension);
  if (new_segs[entry->segment_count].boost <= 0.0f) {
    new_segs[entry->segment_count].boost = 1.0f;
  }

  vub_entry_t *replacement = vub_arena_alloc(ctx->arena, sizeof(*replacement));
  if (!replacement) {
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

  ctx->entries[entry_idx] = replacement;

  if (!ctx->bulk_loading) {
    ctx->published_count = ctx->current_count;
    vub_queue_hnsw_delta(ctx, entry_idx, new_count);
    if (vub_maybe_compact_hnsw(ctx) != 0) {
      return -2;
    }
  }
  return 0;
}

typedef struct {
  int node;
  float score;
} vub_graph_candidate_t;

typedef struct {
  vub_graph_candidate_t *candidates;
  vub_graph_candidate_t *frontier;
  temp_score_t *scores;
  int candidate_capacity;
  int frontier_capacity;
  int score_capacity;
  int configured_m;
  uint32_t *visited_keys;
  uint32_t *visited_stamps;
  size_t visited_capacity;
  uint32_t generation;
} vub_hnsw_workspace_t;

typedef struct {
  vub_ctx_t *owner;
  vub_metric_t metric;
  vub_graph_node_t *nodes;
  int node_count;
  uint16_t *neighbor_counts;
  int *neighbors;
  float *neighbor_scores;
  int m;
  int m0;
} vub_hnsw_graph_t;

static int vub_graph_score_better(vub_metric_t metric, float left,
                                  float right) {
  return metric == VUB_METRIC_EUCLIDEAN ? left < right : left > right;
}

static float vub_hnsw_vectors_score(vub_hnsw_graph_t *graph, const float *left,
                                    double left_norm, const float *right,
                                    double right_norm) {
  if (graph->metric == VUB_METRIC_COSINE) {
    return vub_compute_cosine_similarity_with_norms(
        left, right, graph->owner->dimension, left_norm, right_norm);
  }
  if (graph->metric == VUB_METRIC_EUCLIDEAN) {
    return compute_euclidean_distance(left, right, graph->owner->dimension);
  }
  return compute_dot_product(left, right, graph->owner->dimension);
}

static const float *vub_hnsw_node_vector(vub_hnsw_graph_t *graph, int node) {
  vub_graph_node_t *metadata = &graph->nodes[node];
  return metadata->entry->segments[metadata->segment_idx].vector;
}

static double vub_hnsw_node_norm(vub_hnsw_graph_t *graph, int node) {
  vub_graph_node_t *metadata = &graph->nodes[node];
  return metadata->entry->segments[metadata->segment_idx].vector_norm;
}

static float vub_hnsw_node_score(vub_hnsw_graph_t *graph,
                                 const float *query_vector, double query_norm,
                                 int node) {
  return vub_hnsw_vectors_score(graph, query_vector, query_norm,
                                vub_hnsw_node_vector(graph, node),
                                vub_hnsw_node_norm(graph, node));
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
                                   int m, int score_capacity) {
  memset(workspace, 0, sizeof(*workspace));
  if (ef <= 0 || m <= 0 || score_capacity < ef ||
      (size_t)ef + 1 > SIZE_MAX / sizeof(*workspace->candidates) ||
      (size_t)score_capacity > SIZE_MAX / sizeof(*workspace->scores)) {
    return -1;
  }
  size_t effective_ef = ef < 128 ? 128 : (size_t)ef;
  if (effective_ef > SIZE_MAX / (size_t)(m + 1)) {
    return -1;
  }
  size_t frontier_capacity = effective_ef * (size_t)(m + 1);
  if (frontier_capacity < 4096) {
    frontier_capacity = 4096;
  }
  if (frontier_capacity > (size_t)INT_MAX ||
      frontier_capacity > SIZE_MAX / sizeof(*workspace->frontier)) {
    return -1;
  }
  size_t visited_target = frontier_capacity * 4;
  if (visited_target < 16384) {
    visited_target = 16384;
  }
  size_t visited_capacity = vub_next_power_of_two(visited_target);
  if (visited_capacity == 0 ||
      visited_capacity > SIZE_MAX / sizeof(*workspace->visited_keys)) {
    return -1;
  }
  workspace->candidates =
      malloc(((size_t)ef + 1) * sizeof(*workspace->candidates));
  workspace->frontier =
      malloc(frontier_capacity * sizeof(*workspace->frontier));
  workspace->scores =
      malloc((size_t)score_capacity * sizeof(*workspace->scores));
  workspace->visited_keys =
      malloc(visited_capacity * sizeof(*workspace->visited_keys));
  workspace->visited_stamps =
      calloc(visited_capacity, sizeof(*workspace->visited_stamps));
  if (!workspace->candidates || !workspace->frontier || !workspace->scores ||
      !workspace->visited_keys || !workspace->visited_stamps) {
    free(workspace->candidates);
    free(workspace->frontier);
    free(workspace->scores);
    free(workspace->visited_keys);
    free(workspace->visited_stamps);
    memset(workspace, 0, sizeof(*workspace));
    return -1;
  }
  workspace->candidate_capacity = ef;
  workspace->frontier_capacity = (int)frontier_capacity;
  workspace->score_capacity = score_capacity;
  workspace->configured_m = m;
  workspace->visited_capacity = visited_capacity;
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
  free(workspace->visited_keys);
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

static int vub_hnsw_mark_visited(vub_hnsw_workspace_t *workspace, int node) {
  size_t mask = workspace->visited_capacity - 1;
  size_t slot = (size_t)murmur3_32_int((uint32_t)node, 0) & mask;
  size_t probes;
  for (probes = 0; probes < workspace->visited_capacity; probes++) {
    if (workspace->visited_stamps[slot] != workspace->generation) {
      workspace->visited_stamps[slot] = workspace->generation;
      workspace->visited_keys[slot] = (uint32_t)node;
      return 1;
    }
    if (workspace->visited_keys[slot] == (uint32_t)node) {
      return 0;
    }
    slot = (slot + 1) & mask;
  }
  return 0;
}

static uint16_t *vub_hnsw_count(vub_hnsw_graph_t *graph, int node, int layer) {
  return &graph->neighbor_counts[graph->nodes[node].layer_offset +
                                 (size_t)layer];
}

static int *vub_hnsw_links(vub_hnsw_graph_t *graph, int node, int layer) {
  return &graph->neighbors[(graph->nodes[node].layer_offset + (size_t)layer) *
                           (size_t)graph->m0];
}

static float *vub_hnsw_link_scores(vub_hnsw_graph_t *graph, int node,
                                   int layer) {
  return graph->neighbor_scores
             ? &graph->neighbor_scores[(graph->nodes[node].layer_offset +
                                        (size_t)layer) *
                                       (size_t)graph->m0]
             : NULL;
}

static int vub_hnsw_heap_precedes(vub_metric_t metric,
                                  vub_graph_candidate_t left,
                                  vub_graph_candidate_t right, int best_first) {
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

/* sort candidates in-place so candidates[0] is the best (closest) match */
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

static int vub_hnsw_search_layer(vub_hnsw_graph_t *graph,
                                 const float *query_vector, double query_norm,
                                 int entry_point, int layer, int ef,
                                 vub_hnsw_workspace_t *workspace) {
  if (entry_point < 0 || entry_point >= graph->node_count || ef <= 0 ||
      ef > workspace->candidate_capacity) {
    return 0;
  }
  vub_hnsw_workspace_reset(workspace);
  vub_hnsw_mark_visited(workspace, entry_point);
  vub_graph_candidate_t initial = (vub_graph_candidate_t){
      .node = entry_point,
      .score =
          vub_hnsw_node_score(graph, query_vector, query_norm, entry_point)};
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
    /* implicit bidirectional layer-zero edges form a permanent spanning chain
     * so proximity pruning cannot make an older node unreachable */
    int chain_count = layer == 0 ? 2 : 0;
    int n;
    for (n = 0; n < chain_count + neighbor_count; n++) {
      int neighbor = n < chain_count ? current + (n == 0 ? -1 : 1)
                                     : links[n - chain_count];
      if (neighbor < 0 || neighbor >= graph->node_count ||
          !vub_hnsw_mark_visited(workspace, neighbor)) {
        continue;
      }
      float score =
          vub_hnsw_node_score(graph, query_vector, query_norm, neighbor);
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

static int vub_hnsw_best_candidate(vub_hnsw_graph_t *graph,
                                   vub_hnsw_workspace_t *workspace, int count) {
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

/* add an edge from -> to at layer, using HNSW diversity pruning on overflow */
static int vub_hnsw_add_link(vub_hnsw_graph_t *graph, int from, int to,
                             int layer, int force) {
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
  const float *from_vector = vub_hnsw_node_vector(graph, from);
  double from_norm = vub_hnsw_node_norm(graph, from);
  float new_score = vub_hnsw_vectors_score(graph, from_vector, from_norm,
                                           vub_hnsw_node_vector(graph, to),
                                           vub_hnsw_node_norm(graph, to));
  if (*count < link_limit) {
    links[*count] = to;
    if (scores) {
      scores[*count] = new_score;
    }
    (*count)++;
    return 1;
  }

  /* find the worst existing neighbor */
  int worst_idx = 0;
  float worst_score =
      scores ? scores[0]
             : vub_hnsw_vectors_score(graph, from_vector, from_norm,
                                      vub_hnsw_node_vector(graph, links[0]),
                                      vub_hnsw_node_norm(graph, links[0]));
  for (i = 1; i < *count; i++) {
    float candidate_score =
        scores ? scores[i]
               : vub_hnsw_vectors_score(graph, from_vector, from_norm,
                                        vub_hnsw_node_vector(graph, links[i]),
                                        vub_hnsw_node_norm(graph, links[i]));
    if (vub_graph_score_better(graph->metric, worst_score, candidate_score)) {
      worst_idx = i;
      worst_score = candidate_score;
    }
  }

  if (!vub_graph_score_better(graph->metric, new_score, worst_score)) {
    if (!force) {
      return 0;
    }
    links[worst_idx] = to;
    if (scores) {
      scores[worst_idx] = new_score;
    }
    return 1;
  }

  /* check diversity of the new candidate against closer existing neighbors */
  if (!force) {
    const float *to_vector = vub_hnsw_node_vector(graph, to);
    double to_norm = vub_hnsw_node_norm(graph, to);
    for (i = 0; i < *count; i++) {
      float existing_score =
          scores ? scores[i]
                 : vub_hnsw_vectors_score(graph, from_vector, from_norm,
                                          vub_hnsw_node_vector(graph, links[i]),
                                          vub_hnsw_node_norm(graph, links[i]));
      if (vub_graph_score_better(graph->metric, existing_score, new_score)) {
        float pair_score = vub_hnsw_vectors_score(
            graph, to_vector, to_norm, vub_hnsw_node_vector(graph, links[i]),
            vub_hnsw_node_norm(graph, links[i]));
        if (vub_graph_score_better(graph->metric, pair_score, new_score)) {
          return 0;
        }
      }
    }
  }

  links[worst_idx] = to;
  if (scores) {
    scores[worst_idx] = new_score;
  }
  return 1;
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

  const float *query = vub_hnsw_node_vector(graph, node);
  double query_norm = vub_hnsw_node_norm(graph, node);
  int current = *entry_point;
  int layer;
  for (layer = *max_level; layer > level; layer--) {
    int found = vub_hnsw_search_layer(graph, query, query_norm, current, layer,
                                      1, workspace);
    if (found > 0) {
      current = vub_hnsw_best_candidate(graph, workspace, found);
    }
  }

  int connect_level = level < *max_level ? level : *max_level;
  int out_limit = graph->m; /* select M outgoing diverse links per layer */
  for (layer = connect_level; layer >= 0; layer--) {
    int found = vub_hnsw_search_layer(graph, query, query_norm, current, layer,
                                      ef_construction, workspace);
    if (found <= 0) {
      continue;
    }
    vub_hnsw_sort_candidates_best_first(workspace->candidates, found,
                                        graph->metric);
    int selected[64];
    int rejected[64];
    int selected_count = 0;
    int rejected_count = 0;
    int incoming_count = 0;
    int i, j;

    for (i = 0; i < found && selected_count < out_limit; i++) {
      int neighbor = workspace->candidates[i].node;
      const float *neighbor_vec = vub_hnsw_node_vector(graph, neighbor);
      double neighbor_norm = vub_hnsw_node_norm(graph, neighbor);
      int diverse = 1;
      for (j = 0; j < selected_count; j++) {
        int selected_node = workspace->candidates[selected[j]].node;
        float pair_score =
            vub_hnsw_vectors_score(graph, neighbor_vec, neighbor_norm,
                                   vub_hnsw_node_vector(graph, selected_node),
                                   vub_hnsw_node_norm(graph, selected_node));
        if (vub_graph_score_better(graph->metric, pair_score,
                                   workspace->candidates[i].score)) {
          diverse = 0;
          break;
        }
      }
      if (diverse) {
        selected[selected_count++] = i;
        (void)vub_hnsw_add_link(graph, node, neighbor, layer, 0);
        incoming_count += vub_hnsw_add_link(graph, neighbor, node, layer, 0);
      } else if (rejected_count < out_limit) {
        rejected[rejected_count++] = i;
      }
    }

    for (i = 0; i < rejected_count && selected_count < out_limit; i++) {
      int cand_idx = rejected[i];
      selected[selected_count++] = cand_idx;
      int neighbor = workspace->candidates[cand_idx].node;
      (void)vub_hnsw_add_link(graph, node, neighbor, layer, 0);
      incoming_count += vub_hnsw_add_link(graph, neighbor, node, layer, 0);
    }

    if (incoming_count == 0 && selected_count > 0) {
      int neighbor = workspace->candidates[selected[0]].node;
      (void)vub_hnsw_add_link(graph, neighbor, node, layer, 1);
    }
    current = workspace->candidates[0].node;
  }
  if (level > *max_level) {
    *entry_point = node;
    *max_level = level;
  }
  /* publish the new node to traversal only after choosing its neighbors
   * so the spanning chain cannot select the node itself */
  graph->node_count++;
  return 0;
}

static void vub_hnsw_index_free(vub_hnsw_index_t *index) {
  if (!index) {
    return;
  }
  free(index->nodes);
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

    hk_t frequency_sketch;
    memset(&frequency_sketch, 0, sizeof(frequency_sketch));
    int count = 0;
    for (e = 0; e < ctx->current_count; e++) {
      vub_entry_t *entry = ctx->entries[e];
      for (event_idx = 0; event_idx < entry->event_count; event_idx++) {
        vub_seq_event_t *event = &entry->events[event_idx];
        if (hk_update(&frequency_sketch, event->feature_hash) <=
            (uint32_t)ctx->max_hash_frequency) {
          snapshot->postings[count++] =
              (vub_seq_posting_t){.feature_hash = event->feature_hash,
                                  .entry_idx = e,
                                  .timestamp = event->timestamp};
        }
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
  index->tag_postings = malloc(total_nodes * sizeof(*index->tag_postings));
  index->neighbor_counts =
      calloc(total_layer_slots, sizeof(*index->neighbor_counts));
  index->neighbors =
      malloc(total_layer_slots * (size_t)hnsw_m0 * sizeof(*index->neighbors));
  index->build_neighbor_scores = malloc(total_layer_slots * (size_t)hnsw_m0 *
                                        sizeof(*index->build_neighbor_scores));
  if (!index->nodes || !index->tag_postings || !index->neighbor_counts ||
      !index->neighbors || !index->build_neighbor_scores) {
    vub_hnsw_index_free(index);
    return -1;
  }

  vub_hnsw_workspace_t workspace;
  if (total_nodes > 1 &&
      vub_hnsw_workspace_init(&workspace, ctx->hnsw_ef_construction, hnsw_m0,
                              ctx->hnsw_ef_construction) != 0) {
    vub_hnsw_index_free(index);
    return -1;
  }
  vub_hnsw_graph_t graph = {.owner = ctx,
                            .metric = ctx->metric,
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
}

static void vub_hnsw_workspace_make_key(void) {
  vub_hnsw_workspace_key_status = pthread_key_create(
      &vub_hnsw_workspace_key, vub_hnsw_workspace_destructor);
}

static int vub_hnsw_query_workspace_ensure(int ef, int m, int score_capacity) {
  if (pthread_once(&vub_hnsw_workspace_key_once, vub_hnsw_workspace_make_key) !=
          0 ||
      vub_hnsw_workspace_key_status != 0) {
    return -1;
  }
  size_t effective_ef = ef < 128 ? 128 : (size_t)ef;
  size_t frontier_target = effective_ef * (size_t)(m + 1);
  if (frontier_target < 4096) {
    frontier_target = 4096;
  }
  size_t visited_target = frontier_target * 4;
  if (visited_target < 16384) {
    visited_target = 16384;
  }
  size_t required_visited = vub_next_power_of_two(visited_target);
  if (t_hnsw_workspace && t_hnsw_workspace->candidate_capacity >= ef &&
      t_hnsw_workspace->score_capacity >= score_capacity &&
      t_hnsw_workspace->visited_capacity >= required_visited &&
      t_hnsw_workspace->configured_m >= m) {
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
  vub_hnsw_workspace_t replacement;
  if (vub_hnsw_workspace_init(&replacement, ef, m, score_capacity) != 0) {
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

/* multi-layer HNSW query */
int vub_query_hnsw_ef(vub_ctx_t *ctx, const float *query_vector,
                      const char *filter_tag, int top_k, int ef_search,
                      vub_query_result_t *results) {
  ctx = vub_read_context(ctx);
  int count = 0;
  int i;

  if (!vub_valid_query_args(ctx, query_vector, top_k, results) ||
      ef_search <= 0 || ef_search > 4096) {
    return -1;
  }
  if (top_k > 4096) {
    return vub_query_exact(ctx, query_vector, filter_tag, top_k, results);
  }

  if (filter_tag && filter_tag[0] == '\0') {
    filter_tag = NULL;
  }

  int entry_count = vub_count(ctx);
  if (entry_count == 0) {
    vub_record_filter_tag(ctx, filter_tag);
    return 0;
  }

  vub_hnsw_index_t *hnsw_index = ctx->hnsw_index;
  int graph_nodes_count = hnsw_index ? hnsw_index->node_count : 0;
  vub_graph_node_t *graph_nodes = hnsw_index ? hnsw_index->nodes : NULL;
  int hnsw_entry_point = hnsw_index ? hnsw_index->entry_point : -1;
  int hnsw_max_level = hnsw_index ? hnsw_index->max_level : -1;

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
  if (filter_tag && graph_ef > 0 && graph_ef <= 4096 / 4) {
    graph_ef *= 4;
  }
  if (graph_ef > graph_nodes_count) {
    graph_ef = graph_nodes_count;
  }
  int workspace_ef = graph_ef > 0 ? graph_ef : 1;
  int base_score_capacity = exact_filtered_base ? filtered_count : graph_ef;
  int score_capacity =
      base_score_capacity > workspace_ef ? base_score_capacity : workspace_ef;
  if (ctx->hnsw_delta_nodes > INT_MAX - score_capacity ||
      vub_hnsw_query_workspace_ensure(workspace_ef, ctx->hnsw_m * 2,
                                      score_capacity + ctx->hnsw_delta_nodes) !=
          0) {
    vub_record_filter_tag(ctx, filter_tag);
    return -2;
  }
  vub_hnsw_graph_t graph = {
      .owner = ctx,
      .metric = ctx->metric,
      .nodes = graph_nodes,
      .node_count = graph_nodes_count,
      .neighbor_counts = hnsw_index ? hnsw_index->neighbor_counts : NULL,
      .neighbors = hnsw_index ? hnsw_index->neighbors : NULL,
      .m = ctx->hnsw_m,
      .m0 = ctx->hnsw_m * 2};
  double query_norm = ctx->metric == VUB_METRIC_COSINE
                          ? compute_vector_norm(query_vector, ctx->dimension)
                          : 0.0f;
  int candidate_count = 0;
  if (!exact_filtered_base && graph_nodes_count > 0 && graph_nodes &&
      hnsw_entry_point >= 0) {
    int current = hnsw_entry_point;
    int layer;
    for (layer = hnsw_max_level; layer > 0; layer--) {
      int found = vub_hnsw_search_layer(&graph, query_vector, query_norm,
                                        current, layer, 1, t_hnsw_workspace);
      if (found > 0) {
        current = vub_hnsw_best_candidate(&graph, t_hnsw_workspace, found);
      }
    }
    candidate_count =
        vub_hnsw_search_layer(&graph, query_vector, query_norm, current, 0,
                              graph_ef, t_hnsw_workspace);
  }
  temp_score_t *scores = t_hnsw_workspace->scores;
  int idx = 0;
  for (i = 0; i < candidate_count; i++) {
    int node = t_hnsw_workspace->candidates[i].node;
    vub_graph_node_t *gnode = &graph_nodes[node];
    if (gnode->entry_idx < 0 || gnode->entry_idx >= entry_count ||
        ctx->entries[gnode->entry_idx] != gnode->entry) {
      continue;
    }
    const vub_segment_t *seg = &gnode->entry->segments[gnode->segment_idx];
    if (filter_tag && strcmp(seg->tag, filter_tag) != 0) {
      continue;
    }
    float sim = t_hnsw_workspace->candidates[i].score;
    scores[idx].entry_idx = gnode->entry_idx;
    scores[idx].segment_idx = gnode->segment_idx;
    scores[idx].score = sim * seg->boost;
    idx++;
  }

  if (exact_filtered_base && hnsw_index) {
    for (i = 0; i < filtered_count; i++) {
      vub_tag_posting_t *posting =
          &hnsw_index->tag_postings[filtered_first + i];
      if (posting->entry_idx < 0 || posting->entry_idx >= entry_count ||
          ctx->entries[posting->entry_idx] != posting->entry) {
        continue;
      }
      const vub_segment_t *seg =
          &posting->entry->segments[posting->segment_idx];
      scores[idx].entry_idx = posting->entry_idx;
      scores[idx].segment_idx = posting->segment_idx;
      scores[idx].score =
          vub_hnsw_vectors_score(&graph, query_vector, query_norm, seg->vector,
                                 seg->vector_norm) *
          seg->boost;
      idx++;
    }
  }

  int e, s;
  if (!hnsw_index) {
    for (e = 0; e < entry_count; e++) {
      vub_entry_t *entry = ctx->entries[e];
      for (s = 0; s < entry->segment_count; s++) {
        vub_segment_t *seg = &entry->segments[s];
        if (filter_tag && strcmp(seg->tag, filter_tag) != 0) {
          continue;
        }
        scores[idx].entry_idx = e;
        scores[idx].segment_idx = s;
        scores[idx].score =
            vub_hnsw_vectors_score(&graph, query_vector, query_norm,
                                   seg->vector, seg->vector_norm) *
            seg->boost;
        idx++;
      }
    }
  } else {
    int d;
    for (d = 0; d < ctx->hnsw_delta_entry_count; d++) {
      e = ctx->hnsw_delta_entries[d];
      if (e < 0 || e >= entry_count) {
        continue;
      }
      vub_entry_t *entry = ctx->entries[e];
      if (!entry || entry->in_hnsw) {
        continue;
      }
      for (s = 0; s < entry->segment_count; s++) {
        vub_segment_t *seg = &entry->segments[s];
        if (filter_tag && strcmp(seg->tag, filter_tag) != 0) {
          continue;
        }
        scores[idx].entry_idx = e;
        scores[idx].segment_idx = s;
        scores[idx].score =
            vub_hnsw_vectors_score(&graph, query_vector, query_norm,
                                   seg->vector, seg->vector_norm) *
            seg->boost;
        idx++;
      }
    }
  }

  /* if deleted/replaced nodes or tag filters leave fewer than top_k eligible
   * candidates from an incomplete graph traversal, refill via exact scan */
  if (hnsw_index && !exact_filtered_base &&
      candidate_count < graph_nodes_count && idx < top_k) {
    return vub_query_exact(ctx, query_vector, filter_tag, top_k, results);
  }
  vub_record_filter_tag(ctx, filter_tag);
  if (idx == 0) {
    return 0;
  }

  count = vub_retain_top_scores(scores, idx, top_k, ctx->metric);
  count = vub_materialize_results(ctx, scores, count, results);
  return count;
}

int vub_query_hnsw(vub_ctx_t *ctx, const float *query_vector,
                   const char *filter_tag, int top_k,
                   vub_query_result_t *results) {
  if (!ctx) {
    return -1;
  }
  return vub_query_hnsw_ef(ctx, query_vector, filter_tag, top_k,
                           ctx->hnsw_ef_search, results);
}

/* query database using SQ8 scalar quantization with SIMD asymmetric distance
 * computation */
int vub_query_sq8(vub_ctx_t *ctx, const float *query_vector,
                  const char *filter_tag, int top_k,
                  vub_query_result_t *results) {
  ctx = vub_read_context(ctx);
  int count = 0;

  if (!vub_valid_query_args(ctx, query_vector, top_k, results)) {
    return -1;
  }

  if (filter_tag && filter_tag[0] == '\0') {
    filter_tag = NULL;
  }
  vub_record_filter_tag(ctx, filter_tag);

  int entry_count = vub_count(ctx);
  if (entry_count == 0) {
    return 0;
  }

  int total_segments = 0;
  int e;
  for (e = 0; e < entry_count; e++) {
    total_segments += ctx->entries[e]->segment_count;
  }

  if (total_segments == 0) {
    return 0;
  }

  if (vub_scratchpad_ensure(total_segments) != 0) {
    return -2;
  }
  temp_score_t *scores = t_scratchpad->scores;
  double query_norm = ctx->metric == VUB_METRIC_COSINE
                          ? compute_vector_norm(query_vector, ctx->dimension)
                          : 0.0f;

  int idx = 0;
  for (e = 0; e < entry_count; e++) {
    vub_entry_t *entry = ctx->entries[e];

    int s;
    for (s = 0; s < entry->segment_count; s++) {
      vub_segment_t *seg = &entry->segments[s];

      if (filter_tag && strcmp(seg->tag, filter_tag) != 0) {
        continue;
      }

      float score = 0.0f;
      if (seg->quantized_vector) {
        if (ctx->metric == VUB_METRIC_EUCLIDEAN) {
          score = vub_compute_sq8_euclidean_distance(
              query_vector, seg->quantized_vector, ctx->dimension);
        } else if (ctx->metric == VUB_METRIC_COSINE) {
          if (seg->vector_norm > 0.0) {
            score = vub_compute_sq8_cosine_similarity_with_norms(
                query_vector, seg->quantized_vector, ctx->dimension, query_norm,
                seg->quantized_norm);
          }
        } else {
          score = vub_compute_sq8_dot_product(
              query_vector, seg->quantized_vector, ctx->dimension);
        }
      } else {
        score = vub_score_segment(ctx->metric, ctx->dimension, query_vector,
                                  query_norm, seg);
      }

      scores[idx].entry_idx = e;
      scores[idx].segment_idx = s;
      scores[idx].score = score * seg->boost;
      idx++;
    }
  }

  if (idx == 0) {
    return 0;
  }

  count = vub_retain_top_scores(scores, idx, top_k, ctx->metric);
  count = vub_materialize_results(ctx, scores, count, results);
  return count;
}

/* query segments that overlap with a specific time range */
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
  vub_record_filter_tag(ctx, filter_tag);

  int entry_count = vub_count(ctx);
  int total_segments = 0;
  int e, s;
  for (e = 0; e < entry_count; e++) {
    total_segments += ctx->entries[e]->segment_count;
  }
  if (total_segments == 0) {
    return 0;
  }
  if (vub_scratchpad_ensure(total_segments) != 0) {
    return -2;
  }

  temp_score_t *scores = t_scratchpad->scores;
  double query_norm = ctx->metric == VUB_METRIC_COSINE
                          ? compute_vector_norm(query_vector, ctx->dimension)
                          : 0.0f;
  int idx = 0;
  for (e = 0; e < entry_count; e++) {
    vub_entry_t *entry = ctx->entries[e];
    for (s = 0; s < entry->segment_count; s++) {
      vub_segment_t *seg = &entry->segments[s];
      if (seg->start_time <= end_time && seg->end_time >= start_time) {
        if (filter_tag && strcmp(seg->tag, filter_tag) != 0) {
          continue;
        }
        scores[idx].entry_idx = e;
        scores[idx].segment_idx = s;
        scores[idx].score = vub_score_segment(ctx->metric, ctx->dimension,
                                              query_vector, query_norm, seg) *
                            seg->boost;
        idx++;
      }
    }
  }

  if (idx == 0) {
    return 0;
  }

  int count = vub_retain_top_scores(scores, idx, top_k, ctx->metric);
  count = vub_materialize_results(ctx, scores, count, results);
  return count;
}

/* update heavykeeper with an item and return its estimated frequency */
uint32_t vub_hk_update(vub_ctx_t *ctx, uint32_t item) {
  if (!ctx) {
    return 0;
  }
  return hk_update(&ctx->hk_sketch, item);
}

/* estimate item frequency using heavykeeper */
uint32_t vub_hk_estimate(vub_ctx_t *ctx, uint32_t item) {
  if (!ctx) {
    return 0;
  }
  return hk_estimate(&ctx->hk_sketch, item);
}

static int compare_heap_items_desc(const void *a, const void *b) {
  const heap_item_t *ia = (const heap_item_t *)a;
  const heap_item_t *ib = (const heap_item_t *)b;
  if (ib->count != ia->count) {
    return (ib->count > ia->count) - (ib->count < ia->count);
  }
  return strcmp(ia->item, ib->item);
}

/* retrieve the sliding top-K most popular queried tags sorted descending */
int vub_get_popular_tags(vub_ctx_t *ctx, char (*out_tags)[160],
                         uint32_t *out_counts, int max_k) {
  if (!ctx || !out_tags || !out_counts || max_k <= 0) {
    return 0;
  }

  while (__atomic_exchange_n(&ctx->shk_busy, 1U, __ATOMIC_ACQUIRE) != 0U) {
  }

  shk_t *sketch = ctx->tag_popularity_sketch;
  uint32_t size = sketch->heap.size;
  heap_item_t sorted[16];
  if (size > 16) {
    size = 16;
  }
  if (size > 0) {
    memcpy(sorted, sketch->heap.items, size * sizeof(heap_item_t));
    qsort(sorted, size, sizeof(heap_item_t), compare_heap_items_desc);
  }
  uint32_t limit = size < (uint32_t)max_k ? size : (uint32_t)max_k;
  uint32_t i;
  for (i = 0; i < limit; i++) {
    strcpy(out_tags[i], sorted[i].item);
    out_counts[i] = sorted[i].count;
  }

  __atomic_store_n(&ctx->shk_busy, 0U, __ATOMIC_RELEASE);

  return (int)limit;
}
