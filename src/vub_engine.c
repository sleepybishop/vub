#define URCU_IMPLEMENTATION
#include "vub_engine.h"
#include "vub_math.h"
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static void vub_tree_arena_destroy(vub_tree_arena_t *arena) {
  vub_tree_arena_page_t *curr = arena->head;
  while (curr) {
    vub_tree_arena_page_t *next = curr->next;
    free(curr->data);
    free(curr);
    curr = next;
  }
  arena->head = NULL;
  arena->tail = NULL;
}

static void vub_arena_destroy_callback(void *ptr) {
  vub_arena_destroy((vub_arena_t *)ptr);
}

static void free_indices_callback(void *ptr) {
  vub_indices_t *ind = (vub_indices_t *)ptr;
  interval_tree_destroy(&ind->segment_itree);
  sum_tree_destroy(&ind->scoring_sum_tree);
  min_tree_destroy(&ind->scoring_min_tree);
  lcp_tree_destroy(&ind->tag_lcp_tree);
  sub_tree_destroy(&ind->relevance_sub_tree);
  hash_tree_destroy(&ind->tag_hash_tree);
  vub_tree_arena_destroy(&ind->itree_arena);
  vub_tree_arena_destroy(&ind->sum_arena);
  vub_tree_arena_destroy(&ind->min_arena);
  vub_tree_arena_destroy(&ind->lcp_arena);
  vub_tree_arena_destroy(&ind->sub_arena);
  vub_tree_arena_destroy(&ind->hash_arena);
  free(ind);
}

/* Comparison function for the Red-Black tree based on entry ID */
static int vub_entry_cmp(struct vub_entry *a, struct vub_entry *b) {
  return strcmp(a->id, b->id);
}

/* Generate code for the Red-Black tree */
RB_GENERATE(vub_tree, vub_entry, link, vub_entry_cmp)

/* Comparison function for the inverted index tree based on feature hash */
static int vub_inv_node_cmp(struct vub_inverted_node *a,
                            struct vub_inverted_node *b) {
  if (a->feature_hash < b->feature_hash) {
    return -1;
  }
  if (a->feature_hash > b->feature_hash) {
    return 1;
  }
  return 0;
}

/* Generate code for the Inverted Tree */
RB_GENERATE(vub_inv_tree, vub_inverted_node, link, vub_inv_node_cmp)

#define VUB_ENTRY_BLOCK_SIZE 1024

typedef struct vub_entry_block {
  size_t references;
  vub_entry_t *entries[VUB_ENTRY_BLOCK_SIZE];
} vub_entry_block_t;

typedef struct {
  const char *tag;
  int entry_idx;
  int segment_idx;
} vub_tag_posting_t;

typedef struct vub_hnsw_index {
  size_t references;
  vub_graph_node_t *nodes;
  int node_count;
  int node_capacity;
  uint16_t *neighbor_counts;
  int *neighbors;
  float *build_neighbor_scores;
  size_t layer_slots;
  int entry_point;
  int max_level;
  int indexed_entries;
  vub_tag_posting_t *tag_postings;
  int tag_posting_count;
} vub_hnsw_index_t;

typedef struct vub_inv_snapshot {
  size_t references;
  struct vub_inv_tree tree;
} vub_inv_snapshot_t;

typedef struct vub_read_view {
  int current_count;
  vub_metric_t metric;
  vub_entry_block_t **entry_blocks;
  int entry_block_count;
  vub_inv_snapshot_t *inv_snapshot;
  struct vub_inv_tree inv_tree_head;
  vub_hnsw_index_t *hnsw_index;
  vub_graph_node_t *graph_nodes;
  int graph_nodes_count;
  int graph_nodes_capacity;
  uint16_t *graph_neighbor_counts;
  int *graph_neighbors;
  size_t graph_layer_slots;
  int hnsw_entry_point;
  int hnsw_max_level;
  int hnsw_m;
  int hnsw_ef_construction;
  int hnsw_ef_search;
  int hnsw_indexed_entries;
  int hnsw_delta_nodes;
  vub_indices_t *indices;
} vub_read_view_t;

static int vub_publish_read_view(vub_ctx_t *ctx, int append_only,
                                 int force_compact);
static int vub_publish_read_view_data(vub_ctx_t *ctx, vub_entry_t **entries,
                                      int entry_count, vub_metric_t metric,
                                      int append_only, int force_compact);
static void vub_read_view_free(void *ptr);
static void vub_hnsw_thread_cleanup(void);
static vub_entry_t *vub_view_entry_at(const vub_read_view_t *view, int index);

static vub_entry_t *vub_entry_at(const vub_ctx_t *ctx, int index) {
  if (!ctx || index < 0 || index >= ctx->current_count) {
    return NULL;
  }
  if (ctx->entry_blocks) {
    int block = index / VUB_ENTRY_BLOCK_SIZE;
    int offset = index % VUB_ENTRY_BLOCK_SIZE;
    if (block >= ctx->entry_block_count || !ctx->entry_blocks[block]) {
      return NULL;
    }
    return ctx->entry_blocks[block]->entries[offset];
  }
  return ctx->entries[index];
}

/* Bind query code to the one immutable state captured by urcu_read_lock().
 * Only read-only scalar/pointer fields are initialized; synchronization
 * objects deliberately remain in the owning context. */
static vub_ctx_t *vub_bind_read_view(vub_ctx_t *owner, vub_ctx_t *bound) {
  vub_read_view_t *view = (vub_read_view_t *)urcu_current_state(&owner->rcu);
  if (!view) {
    return owner;
  }
  memset(bound, 0, sizeof(*bound));
  bound->dimension = owner->dimension;
  bound->max_entries = owner->max_entries;
  bound->metric = view->metric;
  bound->projection_vectors = owner->projection_vectors;
  bound->current_count = view->current_count;
  bound->entry_blocks = view->entry_blocks;
  bound->entry_block_count = view->entry_block_count;
  bound->hnsw_index = view->hnsw_index;
  bound->inv_tree_head = view->inv_tree_head;
  bound->graph_nodes = view->graph_nodes;
  bound->graph_nodes_count = view->graph_nodes_count;
  bound->graph_nodes_capacity = view->graph_nodes_capacity;
  bound->graph_neighbor_counts = view->graph_neighbor_counts;
  bound->graph_neighbors = view->graph_neighbors;
  bound->graph_layer_slots = view->graph_layer_slots;
  bound->hnsw_entry_point = view->hnsw_entry_point;
  bound->hnsw_max_level = view->hnsw_max_level;
  bound->hnsw_m = view->hnsw_m;
  bound->hnsw_ef_construction = view->hnsw_ef_construction;
  bound->hnsw_ef_search = view->hnsw_ef_search;
  bound->hnsw_delta_limit = owner->hnsw_delta_limit;
  bound->hnsw_indexed_entries = view->hnsw_indexed_entries;
  bound->hnsw_delta_nodes = view->hnsw_delta_nodes;
  bound->indices = view->indices;
  return bound;
}

/* Deterministic PRNG to generate identical projection vectors across restarts
 */
static float get_random_float_deterministic(unsigned int *state) {
  *state = *state * 1103515245 + 12345;
  unsigned int val = (*state / 65536) % 32768;
  return (float)val / 32768.0f * 2.0f - 1.0f; /* Range [-1.0, 1.0] */
}

#define compute_dot_product vub_compute_dot_product
#define compute_euclidean_distance vub_compute_euclidean_distance
#define compute_cosine_similarity vub_compute_cosine_similarity

/* Compute coarse Locality Sensitive Hashing (LSH) bit signature using random
 * projections */
static uint32_t compute_coarse_signature(vub_ctx_t *ctx, const float *vector) {
  uint32_t signature = 0;
  int j, i;
  for (j = 0; j < 32; j++) {
    float dot = 0.0f;
    for (i = 0; i < ctx->dimension; i++) {
      dot += vector[i] * ctx->projection_vectors[j][i];
    }
    if (dot > 0.0f) {
      signature |= (1U << j);
    }
  }
  return signature;
}

/* Compute the dimension-sliced signature once when a segment is created.
 * Projection vectors are immutable for the lifetime of a context, so doing
 * this work again on every query only burns CPU. */
static uint32_t compute_sliced_lsh_signature(vub_ctx_t *ctx,
                                             const float *vector) {
  uint32_t signature = 0;
  int slice, bit;
  int slice_dim = ctx->dimension / 4;
  if (slice_dim <= 0) {
    slice_dim = 1;
  }

  for (slice = 0; slice < 4; slice++) {
    int start_dim = slice * slice_dim;
    for (bit = 0; bit < 8; bit++) {
      int proj_idx = slice * 8 + bit;
      float dot = 0.0f;
      int i;
      for (i = 0; i < slice_dim; i++) {
        int dim_idx = start_dim + i;
        if (dim_idx < ctx->dimension) {
          dot += vector[dim_idx] * ctx->projection_vectors[proj_idx][dim_idx];
        }
      }
      if (dot > 0.0f) {
        signature |= (1U << (slice * 8 + bit));
      }
    }
  }
  return signature;
}

static float compute_vector_norm(const float *vector, int dimension) {
  float squared_norm = compute_dot_product(vector, vector, dimension);
  return squared_norm > 0.0f ? sqrtf(squared_norm) : 0.0f;
}

/* Initialize the database context */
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
  ctx->hnsw_entry_point = -1;
  ctx->hnsw_max_level = -1;
  ctx->mapped_data = NULL;
  ctx->mapped_size = 0;

  if (config->storage_file) {
    ctx->storage_file = strdup(config->storage_file);
  } else {
    ctx->storage_file = NULL;
  }

  ctx->entries = calloc(config->max_entries, sizeof(vub_entry_t *));
  if (!ctx->entries) {
    free(ctx->storage_file);
    free(ctx);
    return NULL;
  }

  /* Initialize memory arena with 4MB pages */
  ctx->arena = vub_arena_create(4 * 1024 * 1024);
  if (!ctx->arena) {
    free(ctx->entries);
    free(ctx->storage_file);
    free(ctx);
    return NULL;
  }

  /* Generate 32 deterministic projection vectors for coarse LSH signature */
  ctx->projection_vectors = malloc(32 * sizeof(float *));
  if (!ctx->projection_vectors) {
    vub_arena_destroy(ctx->arena);
    free(ctx->entries);
    free(ctx->storage_file);
    free(ctx);
    return NULL;
  }

  unsigned int prng_state = 1337; /* Fixed seed */
  int j, i;
  for (j = 0; j < 32; j++) {
    ctx->projection_vectors[j] = malloc(config->dimension * sizeof(float));
    if (!ctx->projection_vectors[j]) {
      while (j > 0) {
        free(ctx->projection_vectors[--j]);
      }
      free(ctx->projection_vectors);
      vub_arena_destroy(ctx->arena);
      free(ctx->entries);
      free(ctx->storage_file);
      free(ctx);
      return NULL;
    }
    for (i = 0; i < config->dimension; i++) {
      ctx->projection_vectors[j][i] =
          get_random_float_deterministic(&prng_state);
    }
    /* Normalize projection vector */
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

  RB_INIT(&ctx->tree_head);
  RB_INIT(&ctx->inv_tree_head);

  ctx->max_hash_frequency =
      config->max_hash_frequency > 0 ? config->max_hash_frequency : 20;
  memset(&ctx->hk_sketch, 0, sizeof(ctx->hk_sketch));

  ctx->indices = malloc(sizeof(vub_indices_t));
  if (!ctx->indices) {
    for (j = 0; j < 32; j++) {
      free(ctx->projection_vectors[j]);
    }
    free(ctx->projection_vectors);
    vub_arena_destroy(ctx->arena);
    free(ctx->entries);
    free(ctx->storage_file);
    free(ctx);
    return NULL;
  }

  memset(&ctx->indices->itree_arena, 0, sizeof(vub_tree_arena_t));
  memset(&ctx->indices->sum_arena, 0, sizeof(vub_tree_arena_t));
  memset(&ctx->indices->min_arena, 0, sizeof(vub_tree_arena_t));
  memset(&ctx->indices->lcp_arena, 0, sizeof(vub_tree_arena_t));
  memset(&ctx->indices->sub_arena, 0, sizeof(vub_tree_arena_t));
  memset(&ctx->indices->hash_arena, 0, sizeof(vub_tree_arena_t));

  interval_tree_init(&ctx->indices->segment_itree);
  sum_tree_init(&ctx->indices->scoring_sum_tree);
  min_tree_init(&ctx->indices->scoring_min_tree);
  lcp_tree_init(&ctx->indices->tag_lcp_tree);
  sub_tree_init(&ctx->indices->relevance_sub_tree);
  hash_tree_init(&ctx->indices->tag_hash_tree);

  ctx->tag_popularity_sketch = shk_new(10, 1000, 512, 4, 0.95f, 10);
  if (!ctx->tag_popularity_sketch ||
      pthread_mutex_init(&ctx->shk_mutex, NULL) != 0) {
    if (ctx->tag_popularity_sketch) {
      shk_free(ctx->tag_popularity_sketch);
    }
    free_indices_callback(ctx->indices);
    for (j = 0; j < 32; j++) {
      free(ctx->projection_vectors[j]);
    }
    free(ctx->projection_vectors);
    vub_arena_destroy(ctx->arena);
    free(ctx->entries);
    free(ctx->storage_file);
    free(ctx);
    return NULL;
  }

  urcu_init(&ctx->rcu, 128);
  if (pthread_mutex_init(&ctx->writer_mutex, NULL) != 0) {
    interval_tree_destroy(&ctx->indices->segment_itree);
    sum_tree_destroy(&ctx->indices->scoring_sum_tree);
    min_tree_destroy(&ctx->indices->scoring_min_tree);
    lcp_tree_destroy(&ctx->indices->tag_lcp_tree);
    sub_tree_destroy(&ctx->indices->relevance_sub_tree);
    hash_tree_destroy(&ctx->indices->tag_hash_tree);
    free(ctx->indices);
    shk_free(ctx->tag_popularity_sketch);
    pthread_mutex_destroy(&ctx->shk_mutex);
    urcu_destroy(&ctx->rcu);
    for (j = 0; j < 32; j++) {
      free(ctx->projection_vectors[j]);
    }
    free(ctx->projection_vectors);
    vub_arena_destroy(ctx->arena);
    free(ctx->entries);
    free(ctx->storage_file);
    free(ctx);
    return NULL;
  }

  if (vub_publish_read_view(ctx, 0, 0) != 0) {
    vub_destroy(ctx);
    return NULL;
  }

  return ctx;
}

/* Find an entry by ID (calling function must hold lock if concurrent) */
vub_entry_t *vub_find(vub_ctx_t *ctx, const char *id) {
  if (!ctx || !id) {
    return NULL;
  }
  vub_read_view_t *view =
      ctx->entry_blocks ? NULL
                        : (vub_read_view_t *)urcu_current_state(&ctx->rcu);
  int entry_count = view ? view->current_count : ctx->current_count;
  int i;
  for (i = 0; i < entry_count; i++) {
    vub_entry_t *entry =
        view ? vub_view_entry_at(view, i)
             : (ctx->entry_blocks ? vub_entry_at(ctx, i) : ctx->entries[i]);
    if (entry && strcmp(entry->id, id) == 0) {
      return entry;
    }
  }
  return NULL;
}

int vub_count(vub_ctx_t *ctx) {
  if (!ctx) {
    return 0;
  }
  urcu_read_lock(&ctx->rcu);
  vub_read_view_t *view = (vub_read_view_t *)urcu_current_state(&ctx->rcu);
  int count = view ? view->current_count : 0;
  urcu_read_unlock(&ctx->rcu);
  return count;
}

vub_metric_t vub_metric(vub_ctx_t *ctx) {
  if (!ctx) {
    return VUB_METRIC_COSINE;
  }
  urcu_read_lock(&ctx->rcu);
  vub_read_view_t *view = (vub_read_view_t *)urcu_current_state(&ctx->rcu);
  vub_metric_t metric = view ? view->metric : VUB_METRIC_COSINE;
  urcu_read_unlock(&ctx->rcu);
  return metric;
}

/* Remove postings of a document from the inverted index */
static void vub_clear_postings_for_id(vub_ctx_t *ctx, const char *id) {
  struct vub_inverted_node *node;
  struct vub_inverted_node *to_remove[1024];
  int remove_count = 0;

  RB_FOREACH(node, vub_inv_tree, &ctx->inv_tree_head) {
    vub_posting_t *curr = node->postings;
    vub_posting_t *prev = NULL;
    while (curr) {
      vub_posting_t *next = curr->next;
      if (strcmp(curr->doc_id, id) == 0) {
        if (prev) {
          prev->next = next;
        } else {
          node->postings = next;
        }
        node->posting_count--;
        curr = next;
      } else {
        prev = curr;
        curr = next;
      }
    }
    if (node->posting_count == 0 && remove_count < 1024) {
      to_remove[remove_count++] = node;
    }
  }

  int i;
  for (i = 0; i < remove_count; i++) {
    RB_REMOVE(vub_inv_tree, &ctx->inv_tree_head, to_remove[i]);
  }
}

static vub_entry_t *vub_find_writer(vub_ctx_t *ctx, const char *id) {
  vub_entry_t query;
  memset(&query, 0, sizeof(query));
  query.id = (char *)id;
  return RB_FIND(vub_tree, &ctx->tree_head, &query);
}

/* Internal helper to delete an entry (assumes wrlock is already held) */
static int vub_delete_internal(vub_ctx_t *ctx, const char *id) {
  vub_entry_t *entry = vub_find_writer(ctx, id);
  if (entry) {
    RB_REMOVE(vub_tree, &ctx->tree_head, entry);
    vub_clear_postings_for_id(ctx, id);

    int i;
    for (i = 0; i < ctx->current_count; i++) {
      if (ctx->entries[i] == entry) {
        ctx->entries[i] = ctx->entries[ctx->current_count - 1];
        ctx->entries[ctx->current_count - 1] = NULL;
        break;
      }
    }
    ctx->current_count--;
    return 0;
  }
  return -1;
}

static void vub_restore_entry_internal(vub_ctx_t *ctx, vub_entry_t *entry) {
  if (!entry || ctx->current_count >= ctx->max_entries) {
    return;
  }
  RB_INSERT(vub_tree, &ctx->tree_head, entry);
  ctx->entries[ctx->current_count++] = entry;
}

/* Insert or update document segments by ID */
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

  pthread_mutex_lock(&ctx->writer_mutex);

  vub_entry_t *old_entry = vub_find_writer(ctx, id);
  int was_update = old_entry != NULL;

  if (!was_update && ctx->current_count >= ctx->max_entries) {
    ret = -1; /* Full */
  } else {
    /* Allocate memory directly from the arena */
    vub_entry_t *entry = vub_arena_alloc(ctx->arena, sizeof(vub_entry_t));
    char *id_copy = vub_arena_alloc(ctx->arena, strlen(id) + 1);
    vub_segment_t *segments_copy =
        vub_arena_alloc(ctx->arena, segment_count * sizeof(vub_segment_t));

    if (!entry || !id_copy || !segments_copy) {
      ret = -2; /* OOM */
    } else {
      strcpy(id_copy, id);

      /* Copy each segment and compute LSH signatures */
      int s;
      for (s = 0; s < segment_count; s++) {
        float *vector_copy =
            vub_arena_alloc(ctx->arena, ctx->dimension * sizeof(float));
        uint8_t *quantized_vector =
            vub_arena_alloc(ctx->arena, ctx->dimension * sizeof(uint8_t));
        if (!vector_copy || !quantized_vector) {
          ret = -2;
          break;
        }
        memcpy(vector_copy, segments[s].vector, ctx->dimension * sizeof(float));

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
        segments_copy[s].coarse_sig =
            compute_coarse_signature(ctx, vector_copy);
        segments_copy[s].sliced_sig =
            compute_sliced_lsh_signature(ctx, vector_copy);
        segments_copy[s].vector_norm =
            compute_vector_norm(vector_copy, ctx->dimension);
        if (segments_copy[s].boost <= 0.0f) {
          segments_copy[s].boost = 1.0f;
        }
      }

      if (ret == 0) {
        entry->id = id_copy;
        entry->segments = segments_copy;
        entry->segment_count = segment_count;
        entry->events = NULL;
        entry->event_count = 0;

        if (metadata && metadata_size > 0) {
          uint8_t *meta_copy = vub_arena_alloc(ctx->arena, metadata_size);
          if (meta_copy) {
            memcpy(meta_copy, metadata, metadata_size);
            entry->metadata = meta_copy;
            entry->metadata_size = metadata_size;
          } else {
            ret = -2;
          }
        } else {
          entry->metadata = NULL;
          entry->metadata_size = 0;
        }

        /* Keep the previous value live until its replacement is complete. */
        if (ret == 0 && was_update) {
          vub_delete_internal(ctx, id);
        }

        if (ret != 0) {
          pthread_mutex_unlock(&ctx->writer_mutex);
          urcu_gc(&ctx->rcu);
          return ret;
        }

        /* Insert into tree and flat array. */
        RB_INSERT(vub_tree, &ctx->tree_head, entry);
        ctx->entries[ctx->current_count] = entry;
        int new_entry_idx = ctx->current_count;
        ctx->current_count++;

        (void)new_entry_idx;
        ret = was_update ? 1 : 0;
      }
    }
  }

  if (ret >= 0 && !ctx->bulk_loading &&
      vub_publish_read_view(ctx, !was_update, was_update) != 0) {
    vub_delete_internal(ctx, id);
    vub_restore_entry_internal(ctx, old_entry);
    ret = -2;
  }
  pthread_mutex_unlock(&ctx->writer_mutex);
  urcu_gc(&ctx->rcu);
  return ret;
}

/* Delete a vector by ID */
int vub_delete(vub_ctx_t *ctx, const char *id) {
  if (!ctx || !id || id[0] == '\0') {
    return -2;
  }
  pthread_mutex_lock(&ctx->writer_mutex);
  vub_entry_t *old_entry = vub_find_writer(ctx, id);
  int ret = vub_delete_internal(ctx, id);
  if (ret == 0 && !ctx->bulk_loading && vub_publish_read_view(ctx, 0, 1) != 0) {
    vub_restore_entry_internal(ctx, old_entry);
    ret = -2;
  }
  pthread_mutex_unlock(&ctx->writer_mutex);
  urcu_gc(&ctx->rcu);
  return ret;
}

int vub_begin_bulk_load(vub_ctx_t *ctx) {
  if (!ctx) {
    return -1;
  }
  pthread_mutex_lock(&ctx->writer_mutex);
  if (ctx->bulk_loading) {
    pthread_mutex_unlock(&ctx->writer_mutex);
    return -1;
  }
  ctx->bulk_loading = 1;
  pthread_mutex_unlock(&ctx->writer_mutex);
  return 0;
}

int vub_end_bulk_load(vub_ctx_t *ctx) {
  if (!ctx) {
    return -1;
  }
  pthread_mutex_lock(&ctx->writer_mutex);
  if (!ctx->bulk_loading) {
    pthread_mutex_unlock(&ctx->writer_mutex);
    return -1;
  }
  int result = vub_publish_read_view(ctx, 0, 1) == 0 ? 0 : -2;
  if (result == 0) {
    ctx->bulk_loading = 0;
  }
  pthread_mutex_unlock(&ctx->writer_mutex);
  urcu_gc(&ctx->rcu);
  return result;
}

/* Rebuild the immutable HNSW base from the current live entries. This is the
 * explicit bulk-load/maintenance boundary; readers continue using the prior
 * generation until the new base is atomically published. */
int vub_compact_index(vub_ctx_t *ctx) {
  if (!ctx) {
    return -1;
  }
  pthread_mutex_lock(&ctx->writer_mutex);
  if (ctx->bulk_loading) {
    pthread_mutex_unlock(&ctx->writer_mutex);
    return -3;
  }
  int result = vub_publish_read_view(ctx, 0, 1) == 0 ? 0 : -2;
  pthread_mutex_unlock(&ctx->writer_mutex);
  urcu_gc(&ctx->rcu);
  return result;
}

/* Helper structures for sorting search results */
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
  float sa = ((temp_score_t *)a)->score;
  float sb = ((temp_score_t *)b)->score;
  return (sb > sa) - (sb < sa);
}

static int compare_scores_asc(const void *a, const void *b) {
  float sa = ((temp_score_t *)a)->score;
  float sb = ((temp_score_t *)b)->score;
  return (sa > sb) - (sa < sb);
}

static int compare_candidates_asc(const void *a, const void *b) {
  int da = ((coarse_candidate_t *)a)->distance;
  int db = ((coarse_candidate_t *)b)->distance;
  return da - db;
}

static int temp_score_is_better(vub_metric_t metric, const temp_score_t *a,
                                const temp_score_t *b) {
  return metric == VUB_METRIC_EUCLIDEAN ? a->score < b->score
                                        : a->score > b->score;
}

/* Maintain a heap whose root is the worst retained score. */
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

/* Thread-Local Contention-Free Search context buffers */
typedef struct {
  temp_score_t *scores;
  coarse_candidate_t *candidates;
  int capacity;
} vub_scratchpad_t;

static __thread vub_scratchpad_t t_scratchpad = {NULL, NULL, 0};
static pthread_key_t vub_scratchpad_key;
static pthread_once_t vub_scratchpad_key_once = PTHREAD_ONCE_INIT;
static int vub_scratchpad_key_status;
static int vub_scratchpad_key_ready;

static void vub_scratchpad_destroy(vub_scratchpad_t *scratchpad) {
  free(scratchpad->scores);
  free(scratchpad->candidates);
  memset(scratchpad, 0, sizeof(*scratchpad));
}

static void vub_scratchpad_destructor(void *opaque) {
  vub_scratchpad_destroy((vub_scratchpad_t *)opaque);
}

static void vub_scratchpad_make_key(void) {
  vub_scratchpad_key_status =
      pthread_key_create(&vub_scratchpad_key, vub_scratchpad_destructor);
  vub_scratchpad_key_ready = vub_scratchpad_key_status == 0;
}

static int vub_scratchpad_ensure(int required) {
  if (required <= 0) {
    return 0;
  }
  if (pthread_once(&vub_scratchpad_key_once, vub_scratchpad_make_key) != 0 ||
      vub_scratchpad_key_status != 0) {
    return -1;
  }
  if (t_scratchpad.capacity >= required) {
    return 0;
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
  free(t_scratchpad.scores);
  free(t_scratchpad.candidates);
  t_scratchpad.scores = scores;
  t_scratchpad.candidates = candidates;
  t_scratchpad.capacity = capacity;
  if (pthread_setspecific(vub_scratchpad_key, &t_scratchpad) != 0) {
    vub_scratchpad_destroy(&t_scratchpad);
    return -1;
  }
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

/* Query an explicit coarse-LSH candidate budget. Databases smaller than the
 * budget are searched exhaustively. */
int vub_query_approx(vub_ctx_t *ctx, const float *query_vector,
                     const char *filter_tag, int top_k, int candidate_limit,
                     vub_query_result_t *results) {
  int count = 0;
  int i, s;

  if (!vub_valid_query_args(ctx, query_vector, top_k, results) ||
      candidate_limit <= 0) {
    return -1;
  }

  if (filter_tag && filter_tag[0] != '\0') {
    pthread_mutex_lock(&ctx->shk_mutex);
    shk_add(ctx->tag_popularity_sketch, filter_tag, 1);
    shk_ticks(ctx->tag_popularity_sketch, 1);
    pthread_mutex_unlock(&ctx->shk_mutex);
  }

  urcu_read_lock(&ctx->rcu);
  vub_ctx_t read_ctx;
  ctx = vub_bind_read_view(ctx, &read_ctx);

  if (ctx->current_count == 0) {
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  /* Count total segments in database */
  int total_segments = 0;
  for (i = 0; i < ctx->current_count; i++) {
    total_segments += vub_entry_at(ctx, i)->segment_count;
  }

  if (total_segments == 0) {
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  if (vub_scratchpad_ensure(total_segments) != 0) {
    urcu_read_unlock(&ctx->rcu);
    return -2;
  }

  /* Compute query coarse LSH signature */
  uint32_t query_sig = compute_coarse_signature(ctx, query_vector);

  /* Coarse-to-fine or exact flat scan */
  if (total_segments <= candidate_limit) {
    temp_score_t *scores = t_scratchpad.scores;

    /* Scan all segments of all entries exactly */
    int idx = 0;
    for (i = 0; i < ctx->current_count; i++) {
      vub_entry_t *entry = vub_entry_at(ctx, i);
      for (s = 0; s < entry->segment_count; s++) {
        vub_segment_t *seg = &entry->segments[s];
        if (filter_tag && filter_tag[0] != '\0') {
          if (strcmp(seg->tag, filter_tag) != 0) {
            continue;
          }
        }
        scores[idx].entry_idx = i;
        scores[idx].segment_idx = s;
        float *vector = seg->vector;

        float similarity = 0.0f;
        if (ctx->metric == VUB_METRIC_COSINE) {
          similarity =
              compute_cosine_similarity(query_vector, vector, ctx->dimension);
        } else if (ctx->metric == VUB_METRIC_EUCLIDEAN) {
          similarity =
              compute_euclidean_distance(query_vector, vector, ctx->dimension);
        } else {
          similarity =
              compute_dot_product(query_vector, vector, ctx->dimension);
        }
        scores[idx].score = similarity * seg->boost;
        idx++;
      }
    }

    int matching_segments = idx;
    if (matching_segments == 0) {
      urcu_read_unlock(&ctx->rcu);
      return 0;
    }

    count =
        vub_retain_top_scores(scores, matching_segments, top_k, ctx->metric);
    for (i = 0; i < count; i++) {
      int entry_idx = scores[i].entry_idx;
      int seg_idx = scores[i].segment_idx;
      vub_segment_t *seg = &vub_entry_at(ctx, entry_idx)->segments[seg_idx];

      vub_entry_t *entry = vub_entry_at(ctx, entry_idx);
      if (vub_result_set_identity(&results[i], entry->id, entry->metadata,
                                  entry->metadata_size) != 0) {
        count = i;
        break;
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
  } else {
    /* COARSE-TO-FINE PIPELINE */
    coarse_candidate_t *candidates = t_scratchpad.candidates;

    /* 1st Pass: Compute Hamming distance of coarse LSH signatures */
    int idx = 0;
    for (i = 0; i < ctx->current_count; i++) {
      vub_entry_t *entry = vub_entry_at(ctx, i);
      for (s = 0; s < entry->segment_count; s++) {
        vub_segment_t *seg = &entry->segments[s];
        if (filter_tag && filter_tag[0] != '\0') {
          if (strcmp(seg->tag, filter_tag) != 0) {
            continue;
          }
        }
        candidates[idx].entry_idx = i;
        candidates[idx].segment_idx = s;
        candidates[idx].distance =
            __builtin_popcount(seg->coarse_sig ^ query_sig);
        idx++;
      }
    }

    int matching_segments = idx;
    if (matching_segments == 0) {
      urcu_read_unlock(&ctx->rcu);
      return 0;
    }

    /* Select the requested number of segments to evaluate exactly. */
    int m = candidate_limit;
    if (m < top_k) {
      m = top_k;
    }
    if (m > matching_segments) {
      m = matching_segments;
    }
    m = vub_retain_nearest_candidates(candidates, matching_segments, m);

    temp_score_t *scores = t_scratchpad.scores;

    /* 2nd Pass: Evaluate exact metric distances on top M segment candidates */
    for (i = 0; i < m; i++) {
      int entry_idx = candidates[i].entry_idx;
      int seg_idx = candidates[i].segment_idx;
      vub_segment_t *seg = &vub_entry_at(ctx, entry_idx)->segments[seg_idx];
      scores[i].entry_idx = entry_idx;
      scores[i].segment_idx = seg_idx;
      float *vector = seg->vector;

      float similarity = 0.0f;
      if (ctx->metric == VUB_METRIC_COSINE) {
        similarity =
            compute_cosine_similarity(query_vector, vector, ctx->dimension);
      } else if (ctx->metric == VUB_METRIC_EUCLIDEAN) {
        similarity =
            compute_euclidean_distance(query_vector, vector, ctx->dimension);
      } else {
        similarity = compute_dot_product(query_vector, vector, ctx->dimension);
      }
      scores[i].score = similarity * seg->boost;
    }

    count = vub_retain_top_scores(scores, m, top_k, ctx->metric);
    for (i = 0; i < count; i++) {
      int entry_idx = scores[i].entry_idx;
      int seg_idx = scores[i].segment_idx;
      vub_segment_t *seg = &vub_entry_at(ctx, entry_idx)->segments[seg_idx];

      vub_entry_t *entry = vub_entry_at(ctx, entry_idx);
      if (vub_result_set_identity(&results[i], entry->id, entry->metadata,
                                  entry->metadata_size) != 0) {
        count = i;
        break;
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
  }

  urcu_read_unlock(&ctx->rcu);
  return count;
}

/* Exhaustive nearest-neighbor query. The recent implementation with early
 * termination disabled visits every matching segment and uses the same exact
 * scoring and top-k selection. */
int vub_query_exact(vub_ctx_t *ctx, const float *query_vector,
                    const char *filter_tag, int top_k,
                    vub_query_result_t *results) {
  if (!vub_valid_query_args(ctx, query_vector, top_k, results)) {
    return -1;
  }
  if (filter_tag && filter_tag[0] != '\0') {
    pthread_mutex_lock(&ctx->shk_mutex);
    shk_add(ctx->tag_popularity_sketch, filter_tag, 1);
    shk_ticks(ctx->tag_popularity_sketch, 1);
    pthread_mutex_unlock(&ctx->shk_mutex);
  }
  return vub_query_recent(ctx, query_vector, filter_tag, top_k, 0.0f, results);
}

int vub_query(vub_ctx_t *ctx, const float *query_vector, const char *filter_tag,
              int top_k, vub_query_result_t *results) {
  return vub_query_exact(ctx, query_vector, filter_tag, top_k, results);
}

/* Query database prioritizing recent entries backwards with early-termination
 * threshold */
int vub_query_recent(vub_ctx_t *ctx, const float *query_vector,
                     const char *filter_tag, int top_k,
                     float early_term_threshold, vub_query_result_t *results) {
  int count = 0;
  int i;

  if (!vub_valid_query_args(ctx, query_vector, top_k, results) ||
      !isfinite(early_term_threshold)) {
    return -1;
  }

  urcu_read_lock(&ctx->rcu);
  vub_ctx_t read_ctx;
  ctx = vub_bind_read_view(ctx, &read_ctx);

  if (ctx->current_count == 0) {
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  int total_segments = 0;
  int e;
  for (e = 0; e < ctx->current_count; e++) {
    total_segments += vub_entry_at(ctx, e)->segment_count;
  }

  if (total_segments == 0) {
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  if (vub_scratchpad_ensure(total_segments) != 0) {
    urcu_read_unlock(&ctx->rcu);
    return -2;
  }
  temp_score_t *scores = t_scratchpad.scores;

  int idx = 0;
  int early_terminated = 0;

  for (e = ctx->current_count - 1; e >= 0; e--) {
    vub_entry_t *entry = vub_entry_at(ctx, e);

    int s;
    for (s = entry->segment_count - 1; s >= 0; s--) {
      vub_segment_t *seg = &entry->segments[s];

      if (filter_tag && strcmp(seg->tag, filter_tag) != 0) {
        continue;
      }

      float similarity = 0.0f;
      if (ctx->metric == VUB_METRIC_COSINE) {
        similarity = compute_cosine_similarity(query_vector, seg->vector,
                                               ctx->dimension);
      } else if (ctx->metric == VUB_METRIC_EUCLIDEAN) {
        similarity = compute_euclidean_distance(query_vector, seg->vector,
                                                ctx->dimension);
      } else {
        similarity =
            compute_dot_product(query_vector, seg->vector, ctx->dimension);
      }

      scores[idx].entry_idx = e;
      scores[idx].segment_idx = s;
      scores[idx].score = similarity * seg->boost;
      idx++;

      if (early_term_threshold > 0.0f && similarity >= early_term_threshold) {
        early_terminated = 1;
        break;
      }
    }
    if (early_terminated) {
      break;
    }
  }

  int matching_segments = idx;
  if (matching_segments == 0) {
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  count = vub_retain_top_scores(scores, matching_segments, top_k, ctx->metric);
  for (i = 0; i < count; i++) {
    int entry_idx = scores[i].entry_idx;
    int seg_idx = scores[i].segment_idx;
    vub_segment_t *seg = &vub_entry_at(ctx, entry_idx)->segments[seg_idx];

    vub_entry_t *entry = vub_entry_at(ctx, entry_idx);
    if (vub_result_set_identity(&results[i], entry->id, entry->metadata,
                                entry->metadata_size) != 0) {
      count = i;
      break;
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

  urcu_read_unlock(&ctx->rcu);
  return count;
}

/* Save the database to a binary file */
static int vub_write_bytes(FILE *f, const void *data, size_t size) {
  return size == 0 || fwrite(data, 1, size, f) == size;
}

int vub_save(vub_ctx_t *ctx, const char *filepath) {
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
  snprintf(temp_path, path_len + 32, "%s.tmp.%ld", filepath, (long)getpid());

  pthread_mutex_lock(&ctx->writer_mutex);

  f = fopen(temp_path, "wb");
  if (!f) {
    pthread_mutex_unlock(&ctx->writer_mutex);
    free(temp_path);
    return -1;
  }

  /* Write headers */
  if (!vub_write_bytes(f, &ctx->dimension, sizeof(ctx->dimension)) ||
      !vub_write_bytes(f, &ctx->metric, sizeof(ctx->metric)) ||
      !vub_write_bytes(f, &ctx->current_count, sizeof(ctx->current_count))) {
    goto save_failed;
  }

  /* Write entries, segments, and sparse fingerprints */
  for (i = 0; i < ctx->current_count; i++) {
    vub_entry_t *entry = vub_entry_at(ctx, i);
    int id_len = strlen(entry->id);
    if (!vub_write_bytes(f, &id_len, sizeof(id_len)) ||
        !vub_write_bytes(f, entry->id, (size_t)id_len) ||
        !vub_write_bytes(f, &entry->segment_count,
                         sizeof(entry->segment_count)) ||
        !vub_write_bytes(f, &entry->event_count, sizeof(entry->event_count)) ||
        !vub_write_bytes(f, &entry->metadata_size,
                         sizeof(entry->metadata_size))) {
      goto save_failed;
    }

    /* Serialize user metadata */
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

  if (fflush(f) != 0 || fsync(fileno(f)) != 0 || fclose(f) != 0) {
    f = NULL;
    goto save_failed;
  }
  f = NULL;
  if (rename(temp_path, filepath) != 0) {
    goto save_failed;
  }
  pthread_mutex_unlock(&ctx->writer_mutex);
  free(temp_path);
  return 0;

save_failed:
  if (f) {
    fclose(f);
  }
  unlink(temp_path);
  pthread_mutex_unlock(&ctx->writer_mutex);
  free(temp_path);
  return -2;
}

/* Internal postings list insert (assumes wrlock is already held) */
static int vub_insert_posting_internal(vub_ctx_t *ctx, const char *doc_id,
                                       uint32_t feature_hash, float timestamp) {
  uint32_t freq = hk_update(&ctx->hk_sketch, feature_hash);
  if (freq > (uint32_t)ctx->max_hash_frequency) {
    return 0;
  }

  vub_inverted_node_t query;
  query.feature_hash = feature_hash;
  vub_inverted_node_t *node =
      RB_FIND(vub_inv_tree, &ctx->inv_tree_head, &query);
  if (!node) {
    node = vub_arena_alloc(ctx->arena, sizeof(vub_inverted_node_t));
    if (!node) {
      return -1;
    }
    node->feature_hash = feature_hash;
    node->posting_count = 0;
    node->postings = NULL;
    RB_INSERT(vub_inv_tree, &ctx->inv_tree_head, node);
  }
  vub_posting_t *posting = vub_arena_alloc(ctx->arena, sizeof(vub_posting_t));
  if (!posting) {
    return -1;
  }
  posting->doc_id = (char *)doc_id;
  posting->timestamp = timestamp;
  posting->next = node->postings;
  node->postings = posting;
  node->posting_count++;
  return 0;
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

/* Load and validate a database through a read-only memory map. Serialized
 * values are copied into aligned arena storage before the map is released. */
int vub_load(vub_ctx_t *ctx, const char *filepath) {
  int i, s, e;

  if (!ctx || !filepath || filepath[0] == '\0') {
    return -1;
  }

  pthread_mutex_lock(&ctx->writer_mutex);

  int fd = open(filepath, O_RDONLY);
  if (fd < 0) {
    pthread_mutex_unlock(&ctx->writer_mutex);
    return -1;
  }

  struct stat st;
  if (fstat(fd, &st) < 0 || st.st_size < (off_t)(3 * sizeof(int))) {
    close(fd);
    pthread_mutex_unlock(&ctx->writer_mutex);
    return -2;
  }

  void *map_base = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd); /* Safe to close file descriptor after mapping */
  if (map_base == MAP_FAILED) {
    pthread_mutex_unlock(&ctx->writer_mutex);
    return -3;
  }

  int metric, count;
  if (!vub_validate_file(map_base, (size_t)st.st_size, ctx->dimension,
                         ctx->max_entries, &metric, &count)) {
    munmap(map_base, st.st_size);
    pthread_mutex_unlock(&ctx->writer_mutex);
    return -4;
  }

  /* Parse only after the complete file has passed bounds validation. */
  vub_file_reader_t reader = {(const uint8_t *)map_base,
                              (const uint8_t *)map_base + st.st_size};
  int dim;
  vub_read_bytes(&reader, &dim, sizeof(dim));
  vub_read_bytes(&reader, &metric, sizeof(metric));
  vub_read_bytes(&reader, &count, sizeof(count));

  /* Parse into an isolated arena so the currently published view remains
   * immutable and valid until the replacement is complete. */
  vub_arena_t *new_arena = vub_arena_create(4 * 1024 * 1024);
  vub_entry_t **new_entries =
      calloc((size_t)ctx->max_entries, sizeof(*new_entries));
  if (!new_arena || !new_entries) {
    vub_arena_destroy(new_arena);
    free(new_entries);
    munmap(map_base, st.st_size);
    pthread_mutex_unlock(&ctx->writer_mutex);
    return -5;
  }
  int loaded_count = 0;

  /* Copy validated entries into aligned arena storage. */
  for (i = 0; i < count; i++) {
    int id_len = 0;
    vub_read_bytes(&reader, &id_len, sizeof(id_len));

    /* Copy ID string to the arena to ensure safe null-termination */
    char *id = vub_arena_alloc(new_arena, id_len + 1);
    if (!id)
      goto load_failed;
    vub_read_bytes(&reader, id, (size_t)id_len);
    id[id_len] = '\0';

    int segment_count = 0, event_count = 0;
    vub_read_bytes(&reader, &segment_count, sizeof(segment_count));
    vub_read_bytes(&reader, &event_count, sizeof(event_count));

    /* Deserialize user metadata */
    int metadata_size = 0;
    vub_read_bytes(&reader, &metadata_size, sizeof(metadata_size));
    uint8_t *metadata = NULL;
    if (metadata_size > 0) {
      metadata = vub_arena_alloc(new_arena, metadata_size);
      if (!metadata)
        goto load_failed;
      vub_read_bytes(&reader, metadata, (size_t)metadata_size);
    }

    vub_segment_t *segments = NULL;
    if (segment_count > 0) {
      segments =
          vub_arena_alloc(new_arena, segment_count * sizeof(vub_segment_t));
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

        /* Allocate and populate quantized vector */
        uint8_t *quantized_vector =
            vub_arena_alloc(new_arena, dim * sizeof(uint8_t));
        if (quantized_vector) {
          int d;
          for (d = 0; d < dim; d++) {
            float val = segments[s].vector[d];
            if (val < -1.0f)
              val = -1.0f;
            if (val > 1.0f)
              val = 1.0f;
            quantized_vector[d] = (uint8_t)roundf(255.0f * (val + 1.0f) / 2.0f);
          }
          segments[s].quantized_vector = quantized_vector;
          segments[s].sliced_sig =
              compute_sliced_lsh_signature(ctx, segments[s].vector);
          segments[s].vector_norm =
              compute_vector_norm(segments[s].vector, dim);
        } else {
          goto load_failed;
        }
      }
    }

    vub_seq_event_t *events = NULL;
    if (event_count > 0) {
      events =
          vub_arena_alloc(new_arena, event_count * sizeof(vub_seq_event_t));
      if (!events)
        goto load_failed;

      for (e = 0; e < event_count; e++) {
        vub_read_bytes(&reader, &events[e].feature_hash,
                       sizeof(events[e].feature_hash));
        vub_read_bytes(&reader, &events[e].timestamp,
                       sizeof(events[e].timestamp));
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

    new_entries[loaded_count++] = entry;
  }

  if (vub_publish_read_view_data(ctx, new_entries, loaded_count,
                                 (vub_metric_t)metric, 0, 1) != 0) {
    goto load_failed;
  }

  vub_arena_t *old_arena = ctx->arena;
  ctx->arena = new_arena;
  new_arena = NULL;
  memset(ctx->entries, 0, (size_t)ctx->max_entries * sizeof(*ctx->entries));
  memcpy(ctx->entries, new_entries,
         (size_t)loaded_count * sizeof(*ctx->entries));
  free(new_entries);
  new_entries = NULL;
  ctx->current_count = loaded_count;
  ctx->metric = (vub_metric_t)metric;
  RB_INIT(&ctx->tree_head);
  RB_INIT(&ctx->inv_tree_head);
  memset(&ctx->hk_sketch, 0, sizeof(ctx->hk_sketch));
  for (i = 0; i < loaded_count; i++) {
    RB_INSERT(vub_tree, &ctx->tree_head, ctx->entries[i]);
  }
  urcu_retire(&ctx->rcu, old_arena, vub_arena_destroy_callback);

  munmap(map_base, st.st_size);

  pthread_mutex_unlock(&ctx->writer_mutex);
  urcu_gc(&ctx->rcu);
  return 0;

load_failed:
  vub_arena_destroy(new_arena);
  free(new_entries);
  munmap(map_base, st.st_size);
  pthread_mutex_unlock(&ctx->writer_mutex);
  urcu_gc(&ctx->rcu);
  return -5;
}

/* Destroy the database and release memory */
void vub_destroy(vub_ctx_t *ctx) {
  if (!ctx)
    return;

  pthread_mutex_lock(&ctx->writer_mutex);

  vub_read_view_t *active_view =
      (vub_read_view_t *)urcu_publish_state(&ctx->rcu, NULL);
  ctx->read_view = NULL;
  urcu_synchronize(&ctx->rcu);
  vub_read_view_free(active_view);

  int j;
  for (j = 0; j < 32; j++) {
    free(ctx->projection_vectors[j]);
  }
  free(ctx->projection_vectors);

  free(ctx->entries);
  vub_arena_destroy(ctx->arena);

  if (ctx->mapped_data) {
    munmap(ctx->mapped_data, ctx->mapped_size);
  }

  pthread_mutex_unlock(&ctx->writer_mutex);
  pthread_mutex_destroy(&ctx->writer_mutex);
  urcu_unregister_thread(&ctx->rcu);
  urcu_destroy(&ctx->rcu);

  vub_scratchpad_destroy(&t_scratchpad);
  if (vub_scratchpad_key_ready) {
    pthread_setspecific(vub_scratchpad_key, NULL);
  }
  vub_hnsw_thread_cleanup();
  if (ctx->graph_nodes) {
    free(ctx->graph_nodes);
  }
  free(ctx->graph_neighbor_counts);
  free(ctx->graph_neighbors);

  if (ctx->indices) {
    free_indices_callback(ctx->indices);
  }
  shk_free(ctx->tag_popularity_sketch);
  pthread_mutex_destroy(&ctx->shk_mutex);
  free(ctx);
}

/* Insert a sparse time-series sequence document */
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

  pthread_mutex_lock(&ctx->writer_mutex);

  vub_entry_t *old_entry = vub_find_writer(ctx, id);
  int was_update = old_entry != NULL;

  if (!was_update && ctx->current_count >= ctx->max_entries) {
    ret = -1; /* Full */
  } else {
    vub_entry_t *entry = vub_arena_alloc(ctx->arena, sizeof(vub_entry_t));
    char *id_copy = vub_arena_alloc(ctx->arena, strlen(id) + 1);
    vub_seq_event_t *events_copy =
        vub_arena_alloc(ctx->arena, event_count * sizeof(vub_seq_event_t));

    if (!entry || !id_copy || !events_copy) {
      ret = -2; /* OOM */
    } else {
      strcpy(id_copy, id);
      memcpy(events_copy, events, event_count * sizeof(vub_seq_event_t));

      entry->id = id_copy;
      entry->segments = NULL;
      entry->segment_count = 0;
      entry->events = events_copy;
      entry->event_count = event_count;
      entry->metadata = NULL;
      entry->metadata_size = 0;

      /* Do not remove the old entry until the replacement allocation is done.
       */
      if (was_update) {
        vub_delete_internal(ctx, id);
      }

      /* Insert entry into Red-Black tree and flat array */
      RB_INSERT(vub_tree, &ctx->tree_head, entry);
      ctx->entries[ctx->current_count] = entry;
      ctx->current_count++;

      /* Populate Inverted index list for each sequence event */
      int e;
      for (e = 0; e < event_count; e++) {
        if (vub_insert_posting_internal(ctx, entry->id,
                                        events_copy[e].feature_hash,
                                        events_copy[e].timestamp) != 0) {
          ret = -2;
          break;
        }
      }
      if (ret != 0) {
        vub_delete_internal(ctx, entry->id);
      } else {
        ret = was_update ? 1 : 0;
      }
    }
  }

  if (ret >= 0 && !ctx->bulk_loading &&
      vub_publish_read_view(ctx, !was_update, was_update) != 0) {
    vub_delete_internal(ctx, id);
    vub_restore_entry_internal(ctx, old_entry);
    ret = -2;
  }
  pthread_mutex_unlock(&ctx->writer_mutex);
  urcu_gc(&ctx->rcu);
  return ret;
}

/* Temporary match bin structure for sorting query results */
typedef struct {
  char *doc_id;
  int time_bin;
  int count;
} local_bin_match_t;

/* Sort matching bins by count descending */
static int compare_bin_matches_desc(const void *a, const void *b) {
  int ca = ((local_bin_match_t *)a)->count;
  int cb = ((local_bin_match_t *)b)->count;
  return cb - ca;
}

static uint64_t match_bin_hash(const char *doc_id, int time_bin) {
  uint64_t hash = 1469598103934665603ULL;
  const unsigned char *p = (const unsigned char *)doc_id;
  while (*p) {
    hash ^= *p++;
    hash *= 1099511628211ULL;
  }
  hash ^= (uint32_t)time_bin;
  hash *= 1099511628211ULL;
  return hash;
}

static int match_table_insert(local_bin_match_t **table_ptr, int *capacity_ptr,
                              int *count_ptr, char *doc_id, int time_bin) {
  int capacity = *capacity_ptr;
  if ((size_t)(*count_ptr + 1) * 10 >= (size_t)capacity * 7) {
    if (capacity > INT_MAX / 2) {
      return -1;
    }
    int new_capacity = capacity * 2;
    local_bin_match_t *new_table =
        calloc((size_t)new_capacity, sizeof(*new_table));
    if (!new_table) {
      return -1;
    }
    int i;
    for (i = 0; i < capacity; i++) {
      if (!(*table_ptr)[i].doc_id) {
        continue;
      }
      size_t slot = (size_t)(match_bin_hash((*table_ptr)[i].doc_id,
                                            (*table_ptr)[i].time_bin) &
                             (uint64_t)(new_capacity - 1));
      while (new_table[slot].doc_id) {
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
      (size_t)(match_bin_hash(doc_id, time_bin) & (uint64_t)(capacity - 1));
  while ((*table_ptr)[slot].doc_id) {
    if ((*table_ptr)[slot].time_bin == time_bin &&
        strcmp((*table_ptr)[slot].doc_id, doc_id) == 0) {
      (*table_ptr)[slot].count++;
      return 0;
    }
    slot = (slot + 1) & (size_t)(capacity - 1);
  }
  (*table_ptr)[slot].doc_id = doc_id;
  (*table_ptr)[slot].time_bin = time_bin;
  (*table_ptr)[slot].count = 1;
  (*count_ptr)++;
  return 0;
}

/* Query database using a sparse time-series sequence */
int vub_match_sequence(vub_ctx_t *ctx, const vub_seq_event_t *query_events,
                       int query_event_count, float time_bin_width, int top_k,
                       vub_query_result_t *results) {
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

  urcu_read_lock(&ctx->rcu);
  vub_ctx_t read_ctx;
  ctx = vub_bind_read_view(ctx, &read_ctx);

  if (ctx->current_count == 0 || query_event_count == 0) {
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  /* Initialize local matching alignment bin buffer */
  int matches_count = 0;
  int matches_capacity = 1024;
  local_bin_match_t *matches =
      calloc((size_t)matches_capacity, sizeof(local_bin_match_t));
  if (!matches) {
    urcu_read_unlock(&ctx->rcu);
    return -2; /* OOM */
  }

  /* Cross-correlate query events against the inverted index */
  int q;
  for (q = 0; q < query_event_count; q++) {
    vub_inverted_node_t query_node;
    query_node.feature_hash = query_events[q].feature_hash;
    vub_inverted_node_t *node =
        RB_FIND(vub_inv_tree, &ctx->inv_tree_head, &query_node);
    if (node) {
      vub_posting_t *posting = node->postings;
      while (posting) {
        /* Compute relative time offset difference */
        double bin_value =
            round((double)(posting->timestamp - query_events[q].timestamp) /
                  (double)time_bin_width);
        if (bin_value >= INT_MIN && bin_value <= INT_MAX &&
            match_table_insert(&matches, &matches_capacity, &matches_count,
                               posting->doc_id, (int)bin_value) != 0) {
          free(matches);
          urcu_read_unlock(&ctx->rcu);
          return -2;
        }
        posting = posting->next;
      }
    }
  }

  /* Sort documents by matching LSH alignment count in descending order */
  if (matches_count > 0) {
    int source;
    int target = 0;
    for (source = 0; source < matches_capacity; source++) {
      if (matches[source].doc_id) {
        matches[target++] = matches[source];
      }
    }
    qsort(matches, matches_count, sizeof(local_bin_match_t),
          compare_bin_matches_desc);

    count = (matches_count < top_k) ? matches_count : top_k;
    int m;
    for (m = 0; m < count; m++) {
      vub_entry_t *match_entry = vub_find(ctx, matches[m].doc_id);
      if (vub_result_set_identity(&results[m], matches[m].doc_id,
                                  match_entry ? match_entry->metadata : NULL,
                                  match_entry ? match_entry->metadata_size
                                              : 0) != 0) {
        count = m;
        break;
      }
      /* Match confidence ratio */
      results[m].score = (float)matches[m].count / (float)query_event_count;

      /* Record alignment location (start timestamp in seconds) */
      results[m].start_time = (float)matches[m].time_bin * time_bin_width;
      results[m].end_time =
          results[m].start_time; /* Query length can be added by client */

      results[m].start_offset = 0;
      results[m].end_offset = 0;
      results[m].start_line = 0;
      results[m].start_col = 0;
      results[m].end_line = 0;
      results[m].end_col = 0;
    }
  }

  free(matches);
  urcu_read_unlock(&ctx->rcu);
  return count;
}

/* Append a single segment to an existing document entry */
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
  pthread_mutex_lock(&ctx->writer_mutex);

  /* Find existing entry */
  vub_entry_t query;
  query.id = (char *)id;
  vub_entry_t *entry = RB_FIND(vub_tree, &ctx->tree_head, &query);

  if (!entry) {
    /* Document doesn't exist, create a new one with 1 segment */
    pthread_mutex_unlock(&ctx->writer_mutex);
    return vub_insert_segments(ctx, id, segment, 1, NULL, 0);
  }

  if (entry->segment_count == INT_MAX ||
      (size_t)(entry->segment_count + 1) > SIZE_MAX / sizeof(vub_segment_t)) {
    pthread_mutex_unlock(&ctx->writer_mutex);
    return -3;
  }

  /* Allocate new segments array from the arena with size segment_count + 1 */
  int new_count = entry->segment_count + 1;
  vub_segment_t *new_segs =
      vub_arena_alloc(ctx->arena, new_count * sizeof(vub_segment_t));
  if (!new_segs) {
    pthread_mutex_unlock(&ctx->writer_mutex);
    return -2; /* OOM */
  }

  /* Copy old segments */
  int s;
  for (s = 0; s < entry->segment_count; s++) {
    new_segs[s] = entry->segments[s];
  }

  /* Copy the new segment vector to the arena */
  float *vector_copy =
      vub_arena_alloc(ctx->arena, ctx->dimension * sizeof(float));
  uint8_t *quant_copy =
      vub_arena_alloc(ctx->arena, ctx->dimension * sizeof(uint8_t));
  if (!vector_copy || !quant_copy) {
    pthread_mutex_unlock(&ctx->writer_mutex);
    return -2; /* OOM */
  }
  memcpy(vector_copy, segment->vector, ctx->dimension * sizeof(float));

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

  /* Set up the new segment */
  new_segs[entry->segment_count] = *segment;
  new_segs[entry->segment_count].vector = vector_copy;
  new_segs[entry->segment_count].quantized_vector = quant_copy;
  new_segs[entry->segment_count].coarse_sig =
      compute_coarse_signature(ctx, vector_copy);
  new_segs[entry->segment_count].sliced_sig =
      compute_sliced_lsh_signature(ctx, vector_copy);
  new_segs[entry->segment_count].vector_norm =
      compute_vector_norm(vector_copy, ctx->dimension);
  if (new_segs[entry->segment_count].boost <= 0.0f) {
    new_segs[entry->segment_count].boost = 1.0f;
  }

  vub_entry_t *replacement = vub_arena_alloc(ctx->arena, sizeof(*replacement));
  if (!replacement) {
    pthread_mutex_unlock(&ctx->writer_mutex);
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

  int entry_idx = -1;
  int i;
  for (i = 0; i < ctx->current_count; i++) {
    if (ctx->entries[i] == entry) {
      entry_idx = i;
      break;
    }
  }
  if (entry_idx < 0) {
    pthread_mutex_unlock(&ctx->writer_mutex);
    return -3;
  }

  /* Replace the writer's entry pointer; published readers retain the previous
   * immutable entry until their epoch ends. */
  RB_REMOVE(vub_tree, &ctx->tree_head, entry);
  RB_INSERT(vub_tree, &ctx->tree_head, replacement);
  ctx->entries[entry_idx] = replacement;

  if (!ctx->bulk_loading && vub_publish_read_view(ctx, 0, 1) != 0) {
    RB_REMOVE(vub_tree, &ctx->tree_head, replacement);
    RB_INSERT(vub_tree, &ctx->tree_head, entry);
    ctx->entries[entry_idx] = entry;
    pthread_mutex_unlock(&ctx->writer_mutex);
    return -2;
  }

  pthread_mutex_unlock(&ctx->writer_mutex);
  urcu_gc(&ctx->rcu);
  return 0;
}

/* Query database using dimension-sliced LSH (coarse search with slice matching)
 */
int vub_query_sliced_lsh(vub_ctx_t *ctx, const float *query_vector,
                         const char *filter_tag, int top_k,
                         int min_matching_slices, vub_query_result_t *results) {
  int count = 0;
  int i;

  if (!vub_valid_query_args(ctx, query_vector, top_k, results) ||
      min_matching_slices <= 0 || min_matching_slices > 4) {
    return -1;
  }

  urcu_read_lock(&ctx->rcu);
  vub_ctx_t read_ctx;
  ctx = vub_bind_read_view(ctx, &read_ctx);

  if (ctx->current_count == 0) {
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  int total_segments = 0;
  int e;
  for (e = 0; e < ctx->current_count; e++) {
    total_segments += vub_entry_at(ctx, e)->segment_count;
  }

  if (total_segments == 0) {
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  temp_score_t *scores = malloc(total_segments * sizeof(temp_score_t));
  if (!scores) {
    urcu_read_unlock(&ctx->rcu);
    return -2;
  }

  uint32_t query_sig = compute_sliced_lsh_signature(ctx, query_vector);
  int idx = 0;

  for (e = 0; e < ctx->current_count; e++) {
    vub_entry_t *entry = vub_entry_at(ctx, e);

    int s;
    for (s = 0; s < entry->segment_count; s++) {
      vub_segment_t *seg = &entry->segments[s];

      if (filter_tag && strcmp(seg->tag, filter_tag) != 0) {
        continue;
      }

      uint32_t seg_sig = seg->sliced_sig;

      /* Count matching slices */
      int matching_slices = 0;
      int slice;
      for (slice = 0; slice < 4; slice++) {
        uint32_t query_bits = (query_sig >> (slice * 8)) & 0xFF;
        uint32_t seg_bits = (seg_sig >> (slice * 8)) & 0xFF;
        int diff = __builtin_popcount(query_bits ^ seg_bits);
        if (diff <= 1) {
          matching_slices++;
        }
      }

      if (matching_slices >= min_matching_slices) {
        float similarity = 0.0f;
        if (ctx->metric == VUB_METRIC_COSINE) {
          similarity = compute_cosine_similarity(query_vector, seg->vector,
                                                 ctx->dimension);
        } else if (ctx->metric == VUB_METRIC_EUCLIDEAN) {
          similarity = compute_euclidean_distance(query_vector, seg->vector,
                                                  ctx->dimension);
        } else {
          similarity =
              compute_dot_product(query_vector, seg->vector, ctx->dimension);
        }

        scores[idx].entry_idx = e;
        scores[idx].segment_idx = s;
        scores[idx].score = similarity * seg->boost;
        idx++;
      }
    }
  }

  int matching_segments = idx;
  if (matching_segments == 0) {
    free(scores);
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  count = vub_retain_top_scores(scores, matching_segments, top_k, ctx->metric);
  for (i = 0; i < count; i++) {
    int entry_idx = scores[i].entry_idx;
    int seg_idx = scores[i].segment_idx;
    vub_segment_t *seg = &vub_entry_at(ctx, entry_idx)->segments[seg_idx];

    vub_entry_t *entry = vub_entry_at(ctx, entry_idx);
    if (vub_result_set_identity(&results[i], entry->id, entry->metadata,
                                entry->metadata_size) != 0) {
      count = i;
      break;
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

  free(scores);
  urcu_read_unlock(&ctx->rcu);
  return count;
}

/* Helper to downsample a vector using average pooling */
static void average_pool_vector(const float *src, float *dest, int src_dim,
                                int pool_factor) {
  int dest_dim = src_dim / pool_factor;
  int d;
  for (d = 0; d < dest_dim; d++) {
    float sum = 0.0f;
    int i;
    for (i = 0; i < pool_factor; i++) {
      sum += src[d * pool_factor + i];
    }
    dest[d] = sum / (float)pool_factor;
  }
}

/* Query database using average-pooled downsampled pre-filtering (coarse search
 * with dimension reduction) */
int vub_query_pooled_coarse(vub_ctx_t *ctx, const float *query_vector,
                            const char *filter_tag, int top_k, int pool_factor,
                            vub_query_result_t *results) {
  int count = 0;
  int i;

  if (!vub_valid_query_args(ctx, query_vector, top_k, results)) {
    return -1;
  }

  if (pool_factor <= 1) {
    return vub_query(ctx, query_vector, filter_tag, top_k, results);
  }

  int pooled_dim = ctx->dimension / pool_factor;
  if (pooled_dim <= 0) {
    return vub_query(ctx, query_vector, filter_tag, top_k, results);
  }

  urcu_read_lock(&ctx->rcu);
  vub_ctx_t read_ctx;
  ctx = vub_bind_read_view(ctx, &read_ctx);

  if (ctx->current_count == 0) {
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  int total_segments = 0;
  int e;
  for (e = 0; e < ctx->current_count; e++) {
    total_segments += vub_entry_at(ctx, e)->segment_count;
  }

  if (total_segments == 0) {
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  float *pooled_query = malloc(pooled_dim * sizeof(float));
  float *pooled_seg = malloc(pooled_dim * sizeof(float));
  temp_score_t *scores = malloc(total_segments * sizeof(temp_score_t));

  if (!pooled_query || !pooled_seg || !scores) {
    free(pooled_query);
    free(pooled_seg);
    free(scores);
    urcu_read_unlock(&ctx->rcu);
    return -2;
  }

  average_pool_vector(query_vector, pooled_query, ctx->dimension, pool_factor);

  /* Normalize pooled query if metric is cosine */
  if (ctx->metric == VUB_METRIC_COSINE) {
    float sum_sq = 0.0f;
    for (i = 0; i < pooled_dim; i++) {
      sum_sq += pooled_query[i] * pooled_query[i];
    }
    if (sum_sq > 0.0f) {
      float norm = sqrtf(sum_sq);
      for (i = 0; i < pooled_dim; i++) {
        pooled_query[i] /= norm;
      }
    }
  }

  /* Coarse Pass: compute similarity on pooled vectors */
  int idx = 0;
  for (e = 0; e < ctx->current_count; e++) {
    vub_entry_t *entry = vub_entry_at(ctx, e);

    int s;
    for (s = 0; s < entry->segment_count; s++) {
      vub_segment_t *seg = &entry->segments[s];

      if (filter_tag && strcmp(seg->tag, filter_tag) != 0) {
        continue;
      }

      average_pool_vector(seg->vector, pooled_seg, ctx->dimension, pool_factor);

      if (ctx->metric == VUB_METRIC_COSINE) {
        float sum_sq = 0.0f;
        for (i = 0; i < pooled_dim; i++) {
          sum_sq += pooled_seg[i] * pooled_seg[i];
        }
        if (sum_sq > 0.0f) {
          float norm = sqrtf(sum_sq);
          for (i = 0; i < pooled_dim; i++) {
            pooled_seg[i] /= norm;
          }
        }
      }

      float pooled_sim = 0.0f;
      if (ctx->metric == VUB_METRIC_COSINE) {
        pooled_sim =
            compute_cosine_similarity(pooled_query, pooled_seg, pooled_dim);
      } else if (ctx->metric == VUB_METRIC_EUCLIDEAN) {
        pooled_sim =
            compute_euclidean_distance(pooled_query, pooled_seg, pooled_dim);
      } else {
        pooled_sim = compute_dot_product(pooled_query, pooled_seg, pooled_dim);
      }

      scores[idx].entry_idx = e;
      scores[idx].segment_idx = s;
      scores[idx].score = pooled_sim;
      idx++;
    }
  }

  int matching_segments = idx;
  if (matching_segments == 0) {
    free(pooled_query);
    free(pooled_seg);
    free(scores);
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  /* Fine Pass: select top candidate segments and calculate exact full
   * dimensional similarity */
  int candidate_limit = top_k <= INT_MAX / 4 ? top_k * 4 : matching_segments;
  int m = vub_retain_top_scores(scores, matching_segments, candidate_limit,
                                ctx->metric);
  temp_score_t *fine_scores = malloc(m * sizeof(temp_score_t));
  if (!fine_scores) {
    free(pooled_query);
    free(pooled_seg);
    free(scores);
    urcu_read_unlock(&ctx->rcu);
    return -2;
  }

  for (i = 0; i < m; i++) {
    int entry_idx = scores[i].entry_idx;
    int seg_idx = scores[i].segment_idx;
    vub_segment_t *seg = &vub_entry_at(ctx, entry_idx)->segments[seg_idx];

    float exact_sim = 0.0f;
    if (ctx->metric == VUB_METRIC_COSINE) {
      exact_sim =
          compute_cosine_similarity(query_vector, seg->vector, ctx->dimension);
    } else if (ctx->metric == VUB_METRIC_EUCLIDEAN) {
      exact_sim =
          compute_euclidean_distance(query_vector, seg->vector, ctx->dimension);
    } else {
      exact_sim =
          compute_dot_product(query_vector, seg->vector, ctx->dimension);
    }

    fine_scores[i].entry_idx = entry_idx;
    fine_scores[i].segment_idx = seg_idx;
    fine_scores[i].score = exact_sim * seg->boost;
  }

  /* Sort final fine pass results */
  count = vub_retain_top_scores(fine_scores, m, top_k, ctx->metric);
  for (i = 0; i < count; i++) {
    int entry_idx = fine_scores[i].entry_idx;
    int seg_idx = fine_scores[i].segment_idx;
    vub_segment_t *seg = &vub_entry_at(ctx, entry_idx)->segments[seg_idx];

    vub_entry_t *entry = vub_entry_at(ctx, entry_idx);
    if (vub_result_set_identity(&results[i], entry->id, entry->metadata,
                                entry->metadata_size) != 0) {
      count = i;
      break;
    }
    results[i].score = fine_scores[i].score;
    results[i].start_time = seg->start_time;
    results[i].end_time = seg->end_time;
    results[i].start_offset = seg->start_offset;
    results[i].end_offset = seg->end_offset;
    results[i].start_line = seg->start_line;
    results[i].start_col = seg->start_col;
    results[i].end_line = seg->end_line;
    results[i].end_col = seg->end_col;
  }

  free(pooled_query);
  free(pooled_seg);
  free(scores);
  free(fine_scores);
  urcu_read_unlock(&ctx->rcu);
  return count;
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
  uint32_t *visited_keys;
  uint32_t *visited_stamps;
  size_t visited_capacity;
  uint32_t generation;
} vub_hnsw_workspace_t;

typedef struct {
  vub_ctx_t *owner;
  vub_metric_t metric;
  vub_entry_block_t **entry_blocks;
  int entry_block_count;
  vub_graph_node_t *nodes;
  int node_count;
  uint16_t *neighbor_counts;
  int *neighbors;
  float *neighbor_scores;
  int m;
  int m0;
} vub_hnsw_graph_t;

#define VUB_HNSW_MAX_LEVEL 31

static int vub_graph_score_better(vub_metric_t metric, float left,
                                  float right) {
  return metric == VUB_METRIC_EUCLIDEAN ? left < right : left > right;
}

static float vub_hnsw_vectors_score(vub_hnsw_graph_t *graph, const float *left,
                                    float left_norm, const float *right,
                                    float right_norm) {
  if (graph->metric == VUB_METRIC_COSINE) {
    if (left_norm == 0.0f || right_norm == 0.0f) {
      return 0.0f;
    }
    return compute_dot_product(left, right, graph->owner->dimension) /
           (left_norm * right_norm);
  }
  if (graph->metric == VUB_METRIC_EUCLIDEAN) {
    return compute_euclidean_distance(left, right, graph->owner->dimension);
  }
  return compute_dot_product(left, right, graph->owner->dimension);
}

static const float *vub_hnsw_node_vector(vub_hnsw_graph_t *graph, int node) {
  vub_graph_node_t *metadata = &graph->nodes[node];
  int block = metadata->entry_idx / VUB_ENTRY_BLOCK_SIZE;
  int offset = metadata->entry_idx % VUB_ENTRY_BLOCK_SIZE;
  return graph->entry_blocks[block]
      ->entries[offset]
      ->segments[metadata->segment_idx]
      .vector;
}

static float vub_hnsw_node_norm(vub_hnsw_graph_t *graph, int node) {
  vub_graph_node_t *metadata = &graph->nodes[node];
  int block = metadata->entry_idx / VUB_ENTRY_BLOCK_SIZE;
  int offset = metadata->entry_idx % VUB_ENTRY_BLOCK_SIZE;
  return graph->entry_blocks[block]
      ->entries[offset]
      ->segments[metadata->segment_idx]
      .vector_norm;
}

static float vub_hnsw_node_score(vub_hnsw_graph_t *graph,
                                 const float *query_vector, float query_norm,
                                 int node) {
  return vub_hnsw_vectors_score(graph, query_vector, query_norm,
                                vub_hnsw_node_vector(graph, node),
                                vub_hnsw_node_norm(graph, node));
}

static uint32_t vub_hnsw_mix32(uint32_t value) {
  value ^= value >> 16;
  value *= 0x7feb352dU;
  value ^= value >> 15;
  value *= 0x846ca68bU;
  return value ^ (value >> 16);
}

static int vub_hnsw_level(int node, int m) {
  uint32_t random = vub_hnsw_mix32((uint32_t)node + 0x9e3779b9U);
  int level = 0;
  while (level < VUB_HNSW_MAX_LEVEL && random % (uint32_t)m == 0) {
    level++;
    random = vub_hnsw_mix32(random + (uint32_t)level);
  }
  return level;
}

static size_t vub_hnsw_next_power_of_two(size_t value) {
  size_t result = 1;
  while (result < value && result <= SIZE_MAX / 2) {
    result <<= 1;
  }
  return result < value ? 0 : result;
}

static int vub_hnsw_workspace_init(vub_hnsw_workspace_t *workspace, int ef,
                                   int m, int score_capacity) {
  memset(workspace, 0, sizeof(*workspace));
  if (ef <= 0 || m <= 0 || score_capacity < ef ||
      (size_t)ef + 1 > SIZE_MAX / sizeof(*workspace->candidates) ||
      (size_t)score_capacity > SIZE_MAX / sizeof(*workspace->scores) ||
      (size_t)ef > SIZE_MAX / (size_t)(m + 1)) {
    return -1;
  }
  size_t frontier_capacity = (size_t)ef * (size_t)(m + 1);
  if (frontier_capacity > (size_t)INT_MAX ||
      frontier_capacity > SIZE_MAX / sizeof(*workspace->frontier)) {
    return -1;
  }
  size_t visited_target = frontier_capacity * 2;
  size_t visited_capacity = vub_hnsw_next_power_of_two(visited_target);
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
  workspace->visited_capacity = visited_capacity;
  workspace->generation = 1;
  return 0;
}

static void vub_hnsw_workspace_destroy(vub_hnsw_workspace_t *workspace) {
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
  size_t slot = (size_t)vub_hnsw_mix32((uint32_t)node) & mask;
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

static int vub_hnsw_search_layer(vub_hnsw_graph_t *graph,
                                 const float *query_vector, float query_norm,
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
    int n;
    for (n = 0; n < neighbor_count; n++) {
      int neighbor = links[n];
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
  float from_norm = vub_hnsw_node_norm(graph, from);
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
  int worst = 0;
  float worst_score =
      scores ? scores[0]
             : vub_hnsw_vectors_score(graph, from_vector, from_norm,
                                      vub_hnsw_node_vector(graph, links[0]),
                                      vub_hnsw_node_norm(graph, links[0]));
  for (i = 1; i < *count; i++) {
    float score =
        scores ? scores[i]
               : vub_hnsw_vectors_score(graph, from_vector, from_norm,
                                        vub_hnsw_node_vector(graph, links[i]),
                                        vub_hnsw_node_norm(graph, links[i]));
    if (vub_graph_score_better(graph->metric, worst_score, score)) {
      worst = i;
      worst_score = score;
    }
  }
  if (force || vub_graph_score_better(graph->metric, new_score, worst_score)) {
    links[worst] = to;
    if (scores) {
      scores[worst] = new_score;
    }
    return 1;
  }
  return 0;
}

static int vub_hnsw_add_node(vub_hnsw_graph_t *graph, int entry_idx,
                             int segment_idx, int ef_construction,
                             int *entry_point, int *max_level,
                             size_t *layer_slots,
                             vub_hnsw_workspace_t *workspace) {
  int node = graph->node_count;
  int level = vub_hnsw_level(node, graph->m);
  graph->nodes[node] = (vub_graph_node_t){.entry_idx = entry_idx,
                                          .segment_idx = segment_idx,
                                          .level = level,
                                          .layer_offset = *layer_slots};
  *layer_slots += (size_t)level + 1;
  graph->node_count++;
  if (*entry_point < 0) {
    *entry_point = node;
    *max_level = level;
    return 0;
  }

  const float *query = vub_hnsw_node_vector(graph, node);
  float query_norm = vub_hnsw_node_norm(graph, node);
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
  for (layer = connect_level; layer >= 0; layer--) {
    int found = vub_hnsw_search_layer(graph, query, query_norm, current, layer,
                                      ef_construction, workspace);
    if (found <= 0) {
      continue;
    }
    int selected[128];
    unsigned char considered[4096] = {0};
    int selected_count = 0;
    int considered_count = 0;
    int incoming_count = 0;
    int link_limit = layer == 0 ? graph->m0 : graph->m;
    while (selected_count < link_limit && considered_count < found) {
      int best = -1;
      int i;
      for (i = 0; i < found; i++) {
        if (!considered[i] &&
            (best < 0 || vub_graph_score_better(
                             graph->metric, workspace->candidates[i].score,
                             workspace->candidates[best].score))) {
          best = i;
        }
      }
      if (best < 0) {
        break;
      }
      considered[best] = 1;
      considered_count++;
      int neighbor = workspace->candidates[best].node;
      int diverse = 1;
      int j;
      for (j = 0; j < selected_count; j++) {
        int selected_node = workspace->candidates[selected[j]].node;
        float pair_score =
            vub_hnsw_vectors_score(graph, vub_hnsw_node_vector(graph, neighbor),
                                   vub_hnsw_node_norm(graph, neighbor),
                                   vub_hnsw_node_vector(graph, selected_node),
                                   vub_hnsw_node_norm(graph, selected_node));
        if (vub_graph_score_better(graph->metric, pair_score,
                                   workspace->candidates[best].score)) {
          diverse = 0;
          break;
        }
      }
      if (!diverse) {
        continue;
      }
      selected[selected_count++] = best;
      (void)vub_hnsw_add_link(graph, node, neighbor, layer, 0);
      incoming_count += vub_hnsw_add_link(graph, neighbor, node, layer, 0);
    }
    while (selected_count < link_limit && selected_count < found) {
      int best = -1;
      int i, j;
      for (i = 0; i < found; i++) {
        int selected_already = 0;
        for (j = 0; j < selected_count; j++) {
          if (selected[j] == i) {
            selected_already = 1;
            break;
          }
        }
        if (!selected_already &&
            (best < 0 || vub_graph_score_better(
                             graph->metric, workspace->candidates[i].score,
                             workspace->candidates[best].score))) {
          best = i;
        }
      }
      if (best < 0) {
        break;
      }
      selected[selected_count++] = best;
      int neighbor = workspace->candidates[best].node;
      (void)vub_hnsw_add_link(graph, node, neighbor, layer, 0);
      incoming_count += vub_hnsw_add_link(graph, neighbor, node, layer, 0);
    }
    if (incoming_count == 0 && selected_count > 0) {
      int neighbor = workspace->candidates[selected[0]].node;
      (void)vub_hnsw_add_link(graph, neighbor, node, layer, 1);
    }
    current = vub_hnsw_best_candidate(graph, workspace, found);
  }
  if (level > *max_level) {
    *entry_point = node;
    *max_level = level;
  }
  return 0;
}

static char hash_tag_string(const char *str) {
  uint32_t hash = 5381;
  int c;
  while ((c = (unsigned char)*str++)) {
    hash = ((hash << 5) + hash) + c;
  }
  return (char)(hash & 0xFF);
}

static void vub_entry_block_retain(vub_entry_block_t *block) {
  if (block) {
    block->references++;
  }
}

static void vub_entry_block_release(vub_entry_block_t *block) {
  if (block && --block->references == 0) {
    free(block);
  }
}

static void vub_hnsw_index_retain(vub_hnsw_index_t *index) {
  if (index) {
    index->references++;
  }
}

static void vub_hnsw_index_release(vub_hnsw_index_t *index) {
  if (!index || --index->references != 0) {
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

static vub_entry_t *vub_view_entry_at(const vub_read_view_t *view, int index) {
  if (!view || index < 0 || index >= view->current_count) {
    return NULL;
  }
  int block = index / VUB_ENTRY_BLOCK_SIZE;
  int offset = index % VUB_ENTRY_BLOCK_SIZE;
  return block < view->entry_block_count && view->entry_blocks[block]
             ? view->entry_blocks[block]->entries[offset]
             : NULL;
}

static void vub_inv_snapshot_retain(vub_inv_snapshot_t *snapshot) {
  if (snapshot) {
    snapshot->references++;
  }
}

static void vub_inv_snapshot_release(vub_inv_snapshot_t *snapshot) {
  if (!snapshot || --snapshot->references != 0) {
    return;
  }
  vub_inverted_node_t *node;
  while ((node = RB_MIN(vub_inv_tree, &snapshot->tree)) != NULL) {
    RB_REMOVE(vub_inv_tree, &snapshot->tree, node);
    vub_posting_t *posting = node->postings;
    while (posting) {
      vub_posting_t *next = posting->next;
      free(posting);
      posting = next;
    }
    free(node);
  }
  free(snapshot);
}

static void vub_read_view_free(void *ptr) {
  vub_read_view_t *view = (vub_read_view_t *)ptr;
  if (!view) {
    return;
  }
  vub_inv_snapshot_release(view->inv_snapshot);
  int block;
  for (block = 0; block < view->entry_block_count; block++) {
    vub_entry_block_release(view->entry_blocks[block]);
  }
  free(view->entry_blocks);
  vub_hnsw_index_release(view->hnsw_index);
  if (view->indices) {
    free_indices_callback(view->indices);
  }
  free(view);
}

static int vub_read_view_add_posting(vub_read_view_t *view, const char *doc_id,
                                     uint32_t feature_hash, float timestamp) {
  vub_inverted_node_t query = {.feature_hash = feature_hash};
  vub_inverted_node_t *node =
      RB_FIND(vub_inv_tree, &view->inv_tree_head, &query);
  if (!node) {
    node = calloc(1, sizeof(*node));
    if (!node) {
      return -1;
    }
    node->feature_hash = feature_hash;
    RB_INSERT(vub_inv_tree, &view->inv_tree_head, node);
  }
  vub_posting_t *posting = malloc(sizeof(*posting));
  if (!posting) {
    return -1;
  }
  posting->doc_id = (char *)doc_id;
  posting->timestamp = timestamp;
  posting->next = node->postings;
  node->postings = posting;
  node->posting_count++;
  return 0;
}

static int vub_read_view_build_entries(vub_read_view_t *view,
                                       vub_read_view_t *active,
                                       vub_entry_t **entries, int entry_count,
                                       int append_only) {
  int block_count =
      (entry_count + VUB_ENTRY_BLOCK_SIZE - 1) / VUB_ENTRY_BLOCK_SIZE;
  view->entry_block_count = block_count;
  if (block_count == 0) {
    return 0;
  }
  view->entry_blocks = calloc((size_t)block_count, sizeof(*view->entry_blocks));
  if (!view->entry_blocks) {
    return -1;
  }

  int changed_block = append_only && entry_count > 0
                          ? (entry_count - 1) / VUB_ENTRY_BLOCK_SIZE
                          : -1;
  int block;
  for (block = 0; block < block_count; block++) {
    if (append_only && active && block != changed_block &&
        block < active->entry_block_count) {
      view->entry_blocks[block] = active->entry_blocks[block];
      vub_entry_block_retain(view->entry_blocks[block]);
      continue;
    }
    vub_entry_block_t *copy = calloc(1, sizeof(*copy));
    if (!copy) {
      return -1;
    }
    copy->references = 1;
    int first = block * VUB_ENTRY_BLOCK_SIZE;
    int count = entry_count - first;
    if (count > VUB_ENTRY_BLOCK_SIZE) {
      count = VUB_ENTRY_BLOCK_SIZE;
    }
    memcpy(copy->entries, entries + first,
           (size_t)count * sizeof(*copy->entries));
    view->entry_blocks[block] = copy;
  }
  return 0;
}

static void vub_read_view_bind_hnsw(vub_read_view_t *view,
                                    vub_hnsw_index_t *index) {
  view->hnsw_index = index;
  if (!index) {
    view->graph_nodes = NULL;
    view->graph_nodes_count = 0;
    view->graph_nodes_capacity = 0;
    view->graph_neighbor_counts = NULL;
    view->graph_neighbors = NULL;
    view->graph_layer_slots = 0;
    view->hnsw_entry_point = -1;
    view->hnsw_max_level = -1;
    return;
  }
  view->graph_nodes = index->nodes;
  view->graph_nodes_count = index->node_count;
  view->graph_nodes_capacity = index->node_capacity;
  view->graph_neighbor_counts = index->neighbor_counts;
  view->graph_neighbors = index->neighbors;
  view->graph_layer_slots = index->layer_slots;
  view->hnsw_entry_point = index->entry_point;
  view->hnsw_max_level = index->max_level;
}

static vub_hnsw_index_t *vub_hnsw_index_build(vub_ctx_t *ctx,
                                              vub_read_view_t *view,
                                              vub_metric_t metric) {
  int hnsw_m0 = ctx->hnsw_m * 2;
  size_t total_nodes = 0;
  size_t total_layer_slots = 0;
  int e, s;
  for (e = 0; e < view->current_count; e++) {
    vub_entry_t *entry = vub_view_entry_at(view, e);
    if (!entry || entry->segment_count < 0 ||
        total_nodes > (size_t)INT_MAX - (size_t)entry->segment_count) {
      return NULL;
    }
    for (s = 0; s < entry->segment_count; s++) {
      int level = vub_hnsw_level((int)total_nodes, ctx->hnsw_m);
      if (total_layer_slots > SIZE_MAX - (size_t)level - 1) {
        return NULL;
      }
      total_layer_slots += (size_t)level + 1;
      total_nodes++;
    }
  }

  vub_hnsw_index_t *index = calloc(1, sizeof(*index));
  if (!index) {
    return NULL;
  }
  index->references = 1;
  index->entry_point = -1;
  index->max_level = -1;
  index->indexed_entries = view->current_count;
  index->node_capacity = (int)total_nodes;
  if (total_nodes > 0) {
    if (total_nodes > SIZE_MAX / sizeof(*index->nodes) ||
        total_nodes > SIZE_MAX / sizeof(*index->tag_postings) ||
        total_layer_slots > SIZE_MAX / sizeof(*index->neighbor_counts) ||
        total_layer_slots >
            SIZE_MAX / (size_t)hnsw_m0 / sizeof(*index->neighbors) ||
        total_layer_slots > SIZE_MAX / (size_t)hnsw_m0 /
                                sizeof(*index->build_neighbor_scores)) {
      vub_hnsw_index_release(index);
      return NULL;
    }
    index->nodes = malloc(total_nodes * sizeof(*index->nodes));
    index->tag_postings = malloc(total_nodes * sizeof(*index->tag_postings));
    index->neighbor_counts =
        calloc(total_layer_slots, sizeof(*index->neighbor_counts));
    index->neighbors =
        malloc(total_layer_slots * (size_t)hnsw_m0 * sizeof(*index->neighbors));
    index->build_neighbor_scores =
        malloc(total_layer_slots * (size_t)hnsw_m0 *
               sizeof(*index->build_neighbor_scores));
    if (!index->nodes || !index->tag_postings || !index->neighbor_counts ||
        !index->neighbors || !index->build_neighbor_scores) {
      vub_hnsw_index_release(index);
      return NULL;
    }
    size_t link;
    for (link = 0; link < total_layer_slots * (size_t)hnsw_m0; link++) {
      index->neighbors[link] = -1;
    }
  }

  vub_hnsw_workspace_t workspace;
  if (total_nodes > 1 &&
      vub_hnsw_workspace_init(&workspace, ctx->hnsw_ef_construction, hnsw_m0,
                              ctx->hnsw_ef_construction) != 0) {
    vub_hnsw_index_release(index);
    return NULL;
  }
  vub_hnsw_graph_t graph = {.owner = ctx,
                            .metric = metric,
                            .entry_blocks = view->entry_blocks,
                            .entry_block_count = view->entry_block_count,
                            .nodes = index->nodes,
                            .node_count = 0,
                            .neighbor_counts = index->neighbor_counts,
                            .neighbors = index->neighbors,
                            .neighbor_scores = index->build_neighbor_scores,
                            .m = ctx->hnsw_m,
                            .m0 = hnsw_m0};
  size_t layer_slots = 0;
  int tag_posting_count = 0;
  for (e = 0; e < view->current_count; e++) {
    vub_entry_t *entry = vub_view_entry_at(view, e);
    for (s = 0; s < entry->segment_count; s++) {
      if (vub_hnsw_add_node(&graph, e, s, ctx->hnsw_ef_construction,
                            &index->entry_point, &index->max_level,
                            &layer_slots, &workspace) != 0) {
        if (total_nodes > 1) {
          vub_hnsw_workspace_destroy(&workspace);
        }
        vub_hnsw_index_release(index);
        return NULL;
      }
      index->tag_postings[tag_posting_count++] = (vub_tag_posting_t){
          .tag = entry->segments[s].tag, .entry_idx = e, .segment_idx = s};
    }
  }
  if (total_nodes > 1) {
    vub_hnsw_workspace_destroy(&workspace);
  }
  index->node_count = graph.node_count;
  index->layer_slots = layer_slots;
  index->tag_posting_count = tag_posting_count;
  if (tag_posting_count > 1) {
    qsort(index->tag_postings, (size_t)tag_posting_count,
          sizeof(*index->tag_postings), vub_tag_posting_compare);
  }
  free(index->build_neighbor_scores);
  index->build_neighbor_scores = NULL;
  return index;
}

static vub_read_view_t *
vub_read_view_build(vub_ctx_t *ctx, vub_entry_t **entries, int entry_count,
                    vub_metric_t metric, int append_only, int force_compact) {
  vub_read_view_t *view = calloc(1, sizeof(*view));
  if (!view) {
    return NULL;
  }
  view->current_count = entry_count;
  view->metric = metric;
  vub_read_view_t *active = ctx->read_view;
  int valid_append = append_only && active &&
                     entry_count == active->current_count + 1 &&
                     active->metric == metric;
  if (vub_read_view_build_entries(view, active, entries, entry_count,
                                  valid_append) != 0) {
    vub_read_view_free(view);
    return NULL;
  }

  view->hnsw_m = ctx->hnsw_m;
  view->hnsw_ef_construction = ctx->hnsw_ef_construction;
  view->hnsw_ef_search = ctx->hnsw_ef_search;
  int added_nodes =
      valid_append ? vub_view_entry_at(view, entry_count - 1)->segment_count
                   : 0;
  int compatible_index =
      valid_append && active->hnsw_m == ctx->hnsw_m &&
      active->hnsw_ef_construction == ctx->hnsw_ef_construction;
  int delta_nodes =
      compatible_index ? active->hnsw_delta_nodes + added_nodes : added_nodes;
  int compaction_threshold = ctx->hnsw_delta_limit;
  if (compatible_index &&
      active->graph_nodes_count / 4 > compaction_threshold) {
    compaction_threshold = active->graph_nodes_count / 4;
  }
  int compaction_cap = ctx->hnsw_delta_limit <= INT_MAX / 8
                           ? ctx->hnsw_delta_limit * 8
                           : INT_MAX;
  if (compaction_threshold > compaction_cap) {
    compaction_threshold = compaction_cap;
  }
  int should_compact =
      force_compact || !valid_append || delta_nodes >= compaction_threshold;
  if (!should_compact && compatible_index) {
    vub_hnsw_index_retain(active->hnsw_index);
    vub_read_view_bind_hnsw(view, active->hnsw_index);
    view->hnsw_indexed_entries = active->hnsw_indexed_entries;
    view->hnsw_delta_nodes = delta_nodes;
  } else if (entry_count > 0 && should_compact) {
    vub_hnsw_index_t *index = vub_hnsw_index_build(ctx, view, metric);
    if (!index) {
      vub_read_view_free(view);
      return NULL;
    }
    vub_read_view_bind_hnsw(view, index);
    view->hnsw_indexed_entries = entry_count;
    view->hnsw_delta_nodes = 0;
  } else {
    vub_read_view_bind_hnsw(view, NULL);
    view->hnsw_indexed_entries = 0;
    view->hnsw_delta_nodes = delta_nodes;
  }

  vub_entry_t *added_entry =
      valid_append ? vub_view_entry_at(view, entry_count - 1) : NULL;
  if (valid_append && added_entry && added_entry->event_count == 0 &&
      active->inv_snapshot) {
    view->inv_snapshot = active->inv_snapshot;
    vub_inv_snapshot_retain(view->inv_snapshot);
    view->inv_tree_head = view->inv_snapshot->tree;
  } else {
    view->inv_snapshot = calloc(1, sizeof(*view->inv_snapshot));
    if (!view->inv_snapshot) {
      vub_read_view_free(view);
      return NULL;
    }
    view->inv_snapshot->references = 1;
    RB_INIT(&view->inv_tree_head);
    hk_t frequency_sketch;
    memset(&frequency_sketch, 0, sizeof(frequency_sketch));
    int e, event_idx;
    for (e = 0; e < entry_count; e++) {
      vub_entry_t *entry = vub_view_entry_at(view, e);
      for (event_idx = 0; event_idx < entry->event_count; event_idx++) {
        vub_seq_event_t *event = &entry->events[event_idx];
        if (hk_update(&frequency_sketch, event->feature_hash) <=
            (uint32_t)ctx->max_hash_frequency) {
          if (vub_read_view_add_posting(view, entry->id, event->feature_hash,
                                        event->timestamp) != 0) {
            view->inv_snapshot->tree = view->inv_tree_head;
            vub_read_view_free(view);
            return NULL;
          }
          view->inv_snapshot->tree = view->inv_tree_head;
        }
      }
    }
    view->inv_snapshot->tree = view->inv_tree_head;
  }
  return view;
}

static int vub_publish_read_view_data(vub_ctx_t *ctx, vub_entry_t **entries,
                                      int entry_count, vub_metric_t metric,
                                      int append_only, int force_compact) {
  vub_read_view_t *view = vub_read_view_build(ctx, entries, entry_count, metric,
                                              append_only, force_compact);
  if (!view) {
    return -1;
  }
  vub_read_view_t *old = (vub_read_view_t *)urcu_publish_state(&ctx->rcu, view);
  ctx->read_view = view;
  if (old) {
    urcu_retire(&ctx->rcu, old, vub_read_view_free);
  }
  return 0;
}

static int vub_publish_read_view(vub_ctx_t *ctx, int append_only,
                                 int force_compact) {
  return vub_publish_read_view_data(ctx, ctx->entries, ctx->current_count,
                                    ctx->metric, append_only, force_compact);
}

static __thread vub_hnsw_workspace_t t_hnsw_workspace;
static __thread int t_hnsw_workspace_m;
static pthread_key_t vub_hnsw_workspace_key;
static pthread_once_t vub_hnsw_workspace_key_once = PTHREAD_ONCE_INIT;
static int vub_hnsw_workspace_key_status;
static int vub_hnsw_workspace_key_ready;

static void vub_hnsw_workspace_destructor(void *opaque) {
  vub_hnsw_workspace_destroy((vub_hnsw_workspace_t *)opaque);
}

static void vub_hnsw_workspace_make_key(void) {
  vub_hnsw_workspace_key_status = pthread_key_create(
      &vub_hnsw_workspace_key, vub_hnsw_workspace_destructor);
  vub_hnsw_workspace_key_ready = vub_hnsw_workspace_key_status == 0;
}

static int vub_hnsw_query_workspace_ensure(int ef, int m, int score_capacity) {
  if (pthread_once(&vub_hnsw_workspace_key_once, vub_hnsw_workspace_make_key) !=
          0 ||
      vub_hnsw_workspace_key_status != 0) {
    return -1;
  }
  size_t required_visited =
      vub_hnsw_next_power_of_two((size_t)ef * (size_t)(m + 1) * 2);
  if (t_hnsw_workspace.candidate_capacity >= ef &&
      t_hnsw_workspace.score_capacity >= score_capacity &&
      t_hnsw_workspace.visited_capacity >= required_visited &&
      t_hnsw_workspace_m == m) {
    return 0;
  }
  vub_hnsw_workspace_t replacement;
  if (vub_hnsw_workspace_init(&replacement, ef, m, score_capacity) != 0) {
    return -1;
  }
  vub_hnsw_workspace_destroy(&t_hnsw_workspace);
  t_hnsw_workspace = replacement;
  t_hnsw_workspace_m = m;
  if (pthread_setspecific(vub_hnsw_workspace_key, &t_hnsw_workspace) != 0) {
    vub_hnsw_workspace_destroy(&t_hnsw_workspace);
    t_hnsw_workspace_m = 0;
    return -1;
  }
  return 0;
}

static void vub_hnsw_thread_cleanup(void) {
  vub_hnsw_workspace_destroy(&t_hnsw_workspace);
  t_hnsw_workspace_m = 0;
  if (vub_hnsw_workspace_key_ready) {
    pthread_setspecific(vub_hnsw_workspace_key, NULL);
  }
}

/* Multi-layer HNSW query. The entry point is greedily descended through upper
 * layers before the configurable layer-zero beam search. */
int vub_query_hnsw_ef(vub_ctx_t *ctx, const float *query_vector,
                      const char *filter_tag, int top_k, int ef_search,
                      vub_query_result_t *results) {
  int count = 0;
  int i;

  if (!vub_valid_query_args(ctx, query_vector, top_k, results) ||
      ef_search <= 0 || ef_search > 4096) {
    return -1;
  }
  if (top_k > 4096) {
    return vub_query_exact(ctx, query_vector, filter_tag, top_k, results);
  }

  urcu_read_lock(&ctx->rcu);
  vub_ctx_t read_ctx;
  ctx = vub_bind_read_view(ctx, &read_ctx);

  if (ef_search < top_k) {
    ef_search = top_k;
  }
  int filtered_first = 0;
  int filtered_count = 0;
  int exact_filtered_base = 0;
  if (filter_tag) {
    vub_tag_posting_range(ctx->hnsw_index, filter_tag, &filtered_first,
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
  if (graph_ef > ctx->graph_nodes_count) {
    graph_ef = ctx->graph_nodes_count;
  }
  int workspace_ef = graph_ef > 0 ? graph_ef : 1;
  int base_score_capacity = exact_filtered_base ? filtered_count : graph_ef;
  int score_capacity =
      base_score_capacity > workspace_ef ? base_score_capacity : workspace_ef;
  if (ctx->hnsw_delta_nodes > INT_MAX - score_capacity ||
      vub_hnsw_query_workspace_ensure(workspace_ef, ctx->hnsw_m * 2,
                                      score_capacity + ctx->hnsw_delta_nodes) !=
          0) {
    urcu_read_unlock(&ctx->rcu);
    return -2;
  }
  vub_hnsw_graph_t graph = {.owner = ctx,
                            .metric = ctx->metric,
                            .entry_blocks = ctx->entry_blocks,
                            .entry_block_count = ctx->entry_block_count,
                            .nodes = ctx->graph_nodes,
                            .node_count = ctx->graph_nodes_count,
                            .neighbor_counts = ctx->graph_neighbor_counts,
                            .neighbors = ctx->graph_neighbors,
                            .m = ctx->hnsw_m,
                            .m0 = ctx->hnsw_m * 2};
  float query_norm = ctx->metric == VUB_METRIC_COSINE
                         ? compute_vector_norm(query_vector, ctx->dimension)
                         : 0.0f;
  int candidate_count = 0;
  if (!exact_filtered_base && ctx->graph_nodes_count > 0 && ctx->graph_nodes &&
      ctx->hnsw_entry_point >= 0) {
    int current = ctx->hnsw_entry_point;
    int layer;
    for (layer = ctx->hnsw_max_level; layer > 0; layer--) {
      int found = vub_hnsw_search_layer(&graph, query_vector, query_norm,
                                        current, layer, 1, &t_hnsw_workspace);
      if (found > 0) {
        current = vub_hnsw_best_candidate(&graph, &t_hnsw_workspace, found);
      }
    }
    candidate_count =
        vub_hnsw_search_layer(&graph, query_vector, query_norm, current, 0,
                              graph_ef, &t_hnsw_workspace);
  }
  temp_score_t *scores = t_hnsw_workspace.scores;
  int idx = 0;
  for (i = 0; i < candidate_count; i++) {
    int node = t_hnsw_workspace.candidates[i].node;
    vub_segment_t *seg = &vub_entry_at(ctx, ctx->graph_nodes[node].entry_idx)
                              ->segments[ctx->graph_nodes[node].segment_idx];
    if (filter_tag && strcmp(seg->tag, filter_tag) != 0) {
      continue;
    }
    float sim = t_hnsw_workspace.candidates[i].score;
    scores[idx].entry_idx = ctx->graph_nodes[node].entry_idx;
    scores[idx].segment_idx = ctx->graph_nodes[node].segment_idx;
    scores[idx].score = sim * seg->boost;
    idx++;
  }

  if (exact_filtered_base) {
    for (i = 0; i < filtered_count; i++) {
      vub_tag_posting_t *posting =
          &ctx->hnsw_index->tag_postings[filtered_first + i];
      vub_segment_t *seg = &vub_entry_at(ctx, posting->entry_idx)
                                ->segments[posting->segment_idx];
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
  for (e = ctx->hnsw_indexed_entries; e < ctx->current_count; e++) {
    vub_entry_t *entry = vub_entry_at(ctx, e);
    for (s = 0; s < entry->segment_count; s++) {
      vub_segment_t *seg = &entry->segments[s];
      if (filter_tag && strcmp(seg->tag, filter_tag) != 0) {
        continue;
      }
      scores[idx].entry_idx = e;
      scores[idx].segment_idx = s;
      scores[idx].score =
          vub_hnsw_vectors_score(&graph, query_vector, query_norm, seg->vector,
                                 seg->vector_norm) *
          seg->boost;
      idx++;
    }
  }

  int matching_segments = idx;
  if (matching_segments == 0) {
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  count = vub_retain_top_scores(scores, matching_segments, top_k, ctx->metric);
  for (i = 0; i < count; i++) {
    int entry_idx = scores[i].entry_idx;
    int seg_idx = scores[i].segment_idx;
    vub_segment_t *seg = &vub_entry_at(ctx, entry_idx)->segments[seg_idx];

    vub_entry_t *entry = vub_entry_at(ctx, entry_idx);
    if (vub_result_set_identity(&results[i], entry->id, entry->metadata,
                                entry->metadata_size) != 0) {
      count = i;
      break;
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

  urcu_read_unlock(&ctx->rcu);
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

/* Query database using SQ8 Scalar Quantization with Asymmetric Distance
 * Computation (ADC) */
int vub_query_sq8(vub_ctx_t *ctx, const float *query_vector,
                  const char *filter_tag, int top_k,
                  vub_query_result_t *results) {
  int count = 0;
  int i, d;

  if (!vub_valid_query_args(ctx, query_vector, top_k, results)) {
    return -1;
  }

  urcu_read_lock(&ctx->rcu);
  vub_ctx_t read_ctx;
  ctx = vub_bind_read_view(ctx, &read_ctx);

  if (ctx->current_count == 0) {
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  int total_segments = 0;
  int e;
  for (e = 0; e < ctx->current_count; e++) {
    total_segments += vub_entry_at(ctx, e)->segment_count;
  }

  if (total_segments == 0) {
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  temp_score_t *scores = malloc(total_segments * sizeof(temp_score_t));
  if (!scores) {
    urcu_read_unlock(&ctx->rcu);
    return -2;
  }

  float query_sum = 0.0f;
  if (ctx->metric != VUB_METRIC_EUCLIDEAN) {
    for (d = 0; d < ctx->dimension; d++) {
      query_sum += query_vector[d];
    }
  }

  int idx = 0;
  for (e = 0; e < ctx->current_count; e++) {
    vub_entry_t *entry = vub_entry_at(ctx, e);

    int s;
    for (s = 0; s < entry->segment_count; s++) {
      vub_segment_t *seg = &entry->segments[s];

      if (filter_tag && strcmp(seg->tag, filter_tag) != 0) {
        continue;
      }

      float score = 0.0f;
      if (seg->quantized_vector) {
        /* Direct dequantization keeps both inputs sequential in memory. A
         * per-query dimension-by-256 LUT was larger than L1 and cost more to
         * construct and probe than these arithmetic operations. */
        float sum = 0.0f;
        if (ctx->metric == VUB_METRIC_EUCLIDEAN) {
          for (d = 0; d < ctx->dimension; d++) {
            float value =
                -1.0f + (2.0f / 255.0f) * (float)seg->quantized_vector[d];
            float diff = query_vector[d] - value;
            sum += diff * diff;
          }
          score = sqrtf(sum);
        } else {
          for (d = 0; d < ctx->dimension; d++) {
            sum += query_vector[d] * (float)seg->quantized_vector[d];
          }
          score = -query_sum + (2.0f / 255.0f) * sum;
        }
      } else {
        /* Fallback to full floating-point metric if vector is not quantized */
        if (ctx->metric == VUB_METRIC_COSINE) {
          score = compute_cosine_similarity(query_vector, seg->vector,
                                            ctx->dimension);
        } else if (ctx->metric == VUB_METRIC_EUCLIDEAN) {
          score = compute_euclidean_distance(query_vector, seg->vector,
                                             ctx->dimension);
        } else {
          score =
              compute_dot_product(query_vector, seg->vector, ctx->dimension);
        }
      }

      scores[idx].entry_idx = e;
      scores[idx].segment_idx = s;
      scores[idx].score = score * seg->boost;
      idx++;
    }
  }

  int matching_segments = idx;
  if (matching_segments == 0) {
    free(scores);
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  count = vub_retain_top_scores(scores, matching_segments, top_k, ctx->metric);
  for (i = 0; i < count; i++) {
    int entry_idx = scores[i].entry_idx;
    int seg_idx = scores[i].segment_idx;
    vub_segment_t *seg = &vub_entry_at(ctx, entry_idx)->segments[seg_idx];

    vub_entry_t *entry = vub_entry_at(ctx, entry_idx);
    if (vub_result_set_identity(&results[i], entry->id, entry->metadata,
                                entry->metadata_size) != 0) {
      count = i;
      break;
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

  free(scores);
  urcu_read_unlock(&ctx->rcu);
  return count;
}

/* Struct to hold temporary ranking information */
typedef struct {
  int entry_idx;
  int segment_idx;
  float dense_score;
  float sparse_score;
  int dense_rank;
  int sparse_rank;
  float rrf_score;
} rrf_candidate_t;

/* Comparison helper for dense score (descending) */
static int compare_rrf_dense(const void *a, const void *b) {
  rrf_candidate_t *ca = (rrf_candidate_t *)a;
  rrf_candidate_t *cb = (rrf_candidate_t *)b;
  if (ca->dense_score > cb->dense_score)
    return -1;
  if (ca->dense_score < cb->dense_score)
    return 1;
  return 0;
}

/* Comparison helper for sparse score (descending) */
static int compare_rrf_sparse(const void *a, const void *b) {
  rrf_candidate_t *ca = (rrf_candidate_t *)a;
  rrf_candidate_t *cb = (rrf_candidate_t *)b;
  if (ca->sparse_score > cb->sparse_score)
    return -1;
  if (ca->sparse_score < cb->sparse_score)
    return 1;
  return 0;
}

/* Comparison helper for final RRF score (descending) */
static int compare_rrf_final(const void *a, const void *b) {
  rrf_candidate_t *ca = (rrf_candidate_t *)a;
  rrf_candidate_t *cb = (rrf_candidate_t *)b;
  if (ca->rrf_score > cb->rrf_score)
    return -1;
  if (ca->rrf_score < cb->rrf_score)
    return 1;
  return 0;
}

/* Query database using hybrid dense-sparse Reciprocal Rank Fusion (RRF) search
 */
int vub_query_hybrid_rrf(vub_ctx_t *ctx, const float *query_vector,
                         const char *filter_tag, int top_k,
                         vub_query_result_t *results) {
  int count = 0;
  int i, d;

  if (!vub_valid_query_args(ctx, query_vector, top_k, results)) {
    return -1;
  }

  urcu_read_lock(&ctx->rcu);
  vub_ctx_t read_ctx;
  ctx = vub_bind_read_view(ctx, &read_ctx);

  if (ctx->current_count == 0) {
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  int total_segments = 0;
  int e;
  for (e = 0; e < ctx->current_count; e++) {
    total_segments += vub_entry_at(ctx, e)->segment_count;
  }

  if (total_segments == 0) {
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  rrf_candidate_t *candidates =
      malloc(total_segments * sizeof(rrf_candidate_t));
  if (!candidates) {
    urcu_read_unlock(&ctx->rcu);
    return -2;
  }

  /* Compute dense and sparse scores for all segments */
  int idx = 0;
  for (e = 0; e < ctx->current_count; e++) {
    vub_entry_t *entry = vub_entry_at(ctx, e);

    int s;
    for (s = 0; s < entry->segment_count; s++) {
      vub_segment_t *seg = &entry->segments[s];

      if (filter_tag && strcmp(seg->tag, filter_tag) != 0) {
        continue;
      }

      float dense_score;
      if (ctx->metric == VUB_METRIC_COSINE) {
        dense_score = compute_cosine_similarity(query_vector, seg->vector,
                                                ctx->dimension);
      } else if (ctx->metric == VUB_METRIC_EUCLIDEAN) {
        /* Euclidean distance: lower distance is better, so negate for ranking
         */
        dense_score = -compute_euclidean_distance(query_vector, seg->vector,
                                                  ctx->dimension);
      } else {
        dense_score =
            compute_dot_product(query_vector, seg->vector, ctx->dimension);
      }

      float sparse_score = 0.0f;
      for (d = 0; d < ctx->dimension; d++) {
        if (query_vector[d] > 0.0f) {
          sparse_score += query_vector[d] * seg->vector[d];
        }
      }

      candidates[idx].entry_idx = e;
      candidates[idx].segment_idx = s;
      candidates[idx].dense_score = dense_score * seg->boost;
      candidates[idx].sparse_score = sparse_score * seg->boost;
      candidates[idx].dense_rank = 1e9;
      candidates[idx].sparse_rank = 1e9;
      candidates[idx].rrf_score = 0.0f;
      idx++;
    }
  }

  int matching_segments = idx;
  if (matching_segments == 0) {
    free(candidates);
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  /* Dense pass rank assignation */
  qsort(candidates, matching_segments, sizeof(rrf_candidate_t),
        compare_rrf_dense);
  for (i = 0; i < matching_segments; i++) {
    candidates[i].dense_rank = i + 1;
  }

  /* Sparse pass rank assignation */
  qsort(candidates, matching_segments, sizeof(rrf_candidate_t),
        compare_rrf_sparse);
  for (i = 0; i < matching_segments; i++) {
    candidates[i].sparse_rank = i + 1;
  }

  /* Reciprocal Rank Fusion calculation */
  for (i = 0; i < matching_segments; i++) {
    candidates[i].rrf_score =
        (1.0f / (60.0f + (float)candidates[i].dense_rank)) +
        (1.0f / (60.0f + (float)candidates[i].sparse_rank));
  }

  /* Sort candidates by RRF score in descending order */
  qsort(candidates, matching_segments, sizeof(rrf_candidate_t),
        compare_rrf_final);

  count = (matching_segments < top_k) ? matching_segments : top_k;
  for (i = 0; i < count; i++) {
    int entry_idx = candidates[i].entry_idx;
    int seg_idx = candidates[i].segment_idx;
    vub_segment_t *seg = &vub_entry_at(ctx, entry_idx)->segments[seg_idx];

    vub_entry_t *entry = vub_entry_at(ctx, entry_idx);
    if (vub_result_set_identity(&results[i], entry->id, entry->metadata,
                                entry->metadata_size) != 0) {
      count = i;
      break;
    }
    results[i].score = candidates[i].rrf_score;
    results[i].start_time = seg->start_time;
    results[i].end_time = seg->end_time;
    results[i].start_offset = seg->start_offset;
    results[i].end_offset = seg->end_offset;
    results[i].start_line = seg->start_line;
    results[i].start_col = seg->start_col;
    results[i].end_line = seg->end_line;
    results[i].end_col = seg->end_col;
  }

  free(candidates);
  urcu_read_unlock(&ctx->rcu);
  return count;
}

typedef struct {
  vub_ctx_t *ctx;
  temp_score_t *scores;
  int count;
  int capacity;
  const char *filter_tag;
  const float *query_vector;
} range_query_ctx_t;

static int range_query_add_segment(range_query_ctx_t *rq, int entry_idx,
                                   int segment_idx) {
  vub_segment_t *seg = &vub_entry_at(rq->ctx, entry_idx)->segments[segment_idx];

  /* Filter by tag if requested */
  if (rq->filter_tag && rq->filter_tag[0] != '\0') {
    if (strcmp(seg->tag, rq->filter_tag) != 0) {
      return 0; /* Continue searching */
    }
  }

  /* Ensure capacity in scores array */
  if (rq->count >= rq->capacity) {
    rq->capacity *= 2;
    temp_score_t *new_scores =
        realloc(rq->scores, rq->capacity * sizeof(temp_score_t));
    if (!new_scores) {
      return -1; /* Stop search on OOM */
    }
    rq->scores = new_scores;
  }

  rq->scores[rq->count].entry_idx = entry_idx;
  rq->scores[rq->count].segment_idx = segment_idx;

  /* Compute exact similarity metric */
  float similarity = 0.0f;
  if (rq->ctx->metric == VUB_METRIC_COSINE) {
    similarity = compute_cosine_similarity(rq->query_vector, seg->vector,
                                           rq->ctx->dimension);
  } else if (rq->ctx->metric == VUB_METRIC_EUCLIDEAN) {
    similarity = compute_euclidean_distance(rq->query_vector, seg->vector,
                                            rq->ctx->dimension);
  } else {
    similarity =
        compute_dot_product(rq->query_vector, seg->vector, rq->ctx->dimension);
  }
  rq->scores[rq->count].score = similarity * seg->boost;
  rq->count++;

  return 0;
}

/* Query segments that overlap with a specific time range in the captured
 * immutable view. */
int vub_query_range(vub_ctx_t *ctx, const float *query_vector, float start_time,
                    float end_time, const char *filter_tag, int top_k,
                    vub_query_result_t *results) {
  if (!vub_valid_query_args(ctx, query_vector, top_k, results) ||
      !isfinite(start_time) || !isfinite(end_time) || start_time < 0.0f ||
      end_time < start_time) {
    return -1;
  }

  urcu_read_lock(&ctx->rcu);
  vub_ctx_t read_ctx;
  ctx = vub_bind_read_view(ctx, &read_ctx);

  range_query_ctx_t rq = {.ctx = ctx,
                          .scores = malloc(128 * sizeof(temp_score_t)),
                          .count = 0,
                          .capacity = 128,
                          .filter_tag = filter_tag,
                          .query_vector = query_vector};

  if (!rq.scores) {
    urcu_read_unlock(&ctx->rcu);
    return -2; /* OOM */
  }

  int e, s;
  for (e = 0; e < ctx->current_count; e++) {
    vub_entry_t *entry = vub_entry_at(ctx, e);
    for (s = 0; s < entry->segment_count; s++) {
      vub_segment_t *segment = &entry->segments[s];
      if (segment->start_time <= end_time && segment->end_time >= start_time &&
          range_query_add_segment(&rq, e, s) != 0) {
        free(rq.scores);
        urcu_read_unlock(&ctx->rcu);
        return -2;
      }
    }
  }

  if (rq.count == 0) {
    free(rq.scores);
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  /* Populate query output structures */
  int count = vub_retain_top_scores(rq.scores, rq.count, top_k, ctx->metric);
  int i;
  for (i = 0; i < count; i++) {
    int entry_idx = rq.scores[i].entry_idx;
    int seg_idx = rq.scores[i].segment_idx;
    vub_entry_t *entry = vub_entry_at(ctx, entry_idx);
    vub_segment_t *seg = &entry->segments[seg_idx];

    if (vub_result_set_identity(&results[i], entry->id, entry->metadata,
                                entry->metadata_size) != 0) {
      count = i;
      break;
    }
    results[i].score = rq.scores[i].score;
    results[i].start_time = seg->start_time;
    results[i].end_time = seg->end_time;
    results[i].start_offset = seg->start_offset;
    results[i].end_offset = seg->end_offset;
    results[i].start_line = seg->start_line;
    results[i].start_col = seg->start_col;
    results[i].end_line = seg->end_line;
    results[i].end_col = seg->end_col;
  }

  free(rq.scores);
  urcu_read_unlock(&ctx->rcu);
  return count;
}

/* Query sum and minimum boost across live segments in insertion order. */
int vub_analyze_scoring_range(vub_ctx_t *ctx, int low_idx, int high_idx,
                              vub_scoring_stats_t *stats) {
  if (!ctx || !stats || low_idx > high_idx || low_idx < 0) {
    return -1;
  }

  urcu_read_lock(&ctx->rcu);
  vub_ctx_t read_ctx;
  ctx = vub_bind_read_view(ctx, &read_ctx);

  int total_segments = 0;
  int e;
  for (e = 0; e < ctx->current_count; e++) {
    vub_entry_t *entry = vub_entry_at(ctx, e);
    if (entry->segment_count > INT_MAX - total_segments) {
      urcu_read_unlock(&ctx->rcu);
      return -1;
    }
    total_segments += entry->segment_count;
  }
  if (total_segments == 0) {
    stats->sum = 0.0;
    stats->average = 0.0;
    stats->min = 0.0;
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  int actual_low = low_idx < total_segments ? low_idx : total_segments - 1;
  int actual_high = high_idx < total_segments ? high_idx : total_segments - 1;
  int actual_count = actual_high - actual_low + 1;

  double sum = 0.0;
  double min_val = 0.0;
  int ordinal = 0;
  for (e = 0; e < ctx->current_count && ordinal <= actual_high; e++) {
    vub_entry_t *entry = vub_entry_at(ctx, e);
    int s;
    for (s = 0; s < entry->segment_count && ordinal <= actual_high;
         s++, ordinal++) {
      if (ordinal >= actual_low) {
        double boost = (double)entry->segments[s].boost;
        sum += boost;
        if (ordinal == actual_low || boost < min_val) {
          min_val = boost;
        }
      }
    }
  }

  stats->sum = sum;
  stats->min = min_val;
  stats->average = (actual_count > 0) ? (sum / (double)actual_count) : 0.0;

  urcu_read_unlock(&ctx->rcu);
  return 0;
}

/* Extract the longest common prefix of all non-empty tags currently in the
 * database */
size_t vub_get_tags_common_prefix(vub_ctx_t *ctx, char *out_prefix,
                                  size_t max_len) {
  if (!ctx || !out_prefix || max_len == 0) {
    return 0;
  }

  urcu_read_lock(&ctx->rcu);
  vub_ctx_t read_ctx;
  ctx = vub_bind_read_view(ctx, &read_ctx);

  const char *first_tag = NULL;
  size_t lcp_len = 0;
  int e, s;
  for (e = 0; e < ctx->current_count; e++) {
    vub_entry_t *entry = vub_entry_at(ctx, e);
    for (s = 0; s < entry->segment_count; s++) {
      const char *tag = entry->segments[s].tag;
      if (tag[0] == '\0') {
        continue;
      }
      if (!first_tag) {
        first_tag = tag;
        lcp_len = strlen(tag);
      } else {
        size_t i = 0;
        while (i < lcp_len && tag[i] != '\0' && first_tag[i] == tag[i]) {
          i++;
        }
        lcp_len = i;
      }
    }
  }

  if (!first_tag || lcp_len == 0) {
    out_prefix[0] = '\0';
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }
  size_t copy_len = lcp_len < max_len - 1 ? lcp_len : max_len - 1;
  memcpy(out_prefix, first_tag, copy_len);
  out_prefix[copy_len] = '\0';

  urcu_read_unlock(&ctx->rcu);
  return copy_len;
}

/* Query the contiguous subarray range that maximizes overall relevance/boost
 * score */
double vub_query_max_subarray(vub_ctx_t *ctx, int low_idx, int high_idx) {
  if (!ctx || low_idx > high_idx || low_idx < 0) {
    return -INFINITY;
  }

  urcu_read_lock(&ctx->rcu);
  vub_ctx_t read_ctx;
  ctx = vub_bind_read_view(ctx, &read_ctx);

  int total_segments = 0;
  int e;
  for (e = 0; e < ctx->current_count; e++) {
    vub_entry_t *entry = vub_entry_at(ctx, e);
    if (entry->segment_count > INT_MAX - total_segments) {
      urcu_read_unlock(&ctx->rcu);
      return -INFINITY;
    }
    total_segments += entry->segment_count;
  }
  if (total_segments == 0) {
    urcu_read_unlock(&ctx->rcu);
    return -INFINITY;
  }
  int actual_low = low_idx < total_segments ? low_idx : total_segments - 1;
  int actual_high = high_idx < total_segments ? high_idx : total_segments - 1;
  double val = -INFINITY;
  double current = -INFINITY;
  int ordinal = 0;
  for (e = 0; e < ctx->current_count && ordinal <= actual_high; e++) {
    vub_entry_t *entry = vub_entry_at(ctx, e);
    int s;
    for (s = 0; s < entry->segment_count && ordinal <= actual_high;
         s++, ordinal++) {
      if (ordinal >= actual_low) {
        double boost = (double)entry->segments[s].boost;
        current = current > 0.0 ? current + boost : boost;
        if (current > val) {
          val = current;
        }
      }
    }
  }

  urcu_read_unlock(&ctx->rcu);
  return val;
}

/* Query the 64-bit rolling hash of all segment tags currently stored in the
 * database sequence */
uint64_t vub_get_tags_sequence_hash(vub_ctx_t *ctx) {
  if (!ctx) {
    return 0;
  }

  urcu_read_lock(&ctx->rcu);
  vub_ctx_t read_ctx;
  ctx = vub_bind_read_view(ctx, &read_ctx);
  uint64_t h = 0;
  int e;
  for (e = 0; e < ctx->current_count; e++) {
    vub_entry_t *entry = vub_entry_at(ctx, e);
    int s;
    for (s = 0; s < entry->segment_count; s++) {
      char tag_hash = hash_tag_string(entry->segments[s].tag);
      h = (h * 313ULL + (uint64_t)tag_hash) % 1000000007ULL;
    }
  }
  urcu_read_unlock(&ctx->rcu);
  return h;
}

/* Update HeavyKeeper with an item and return its estimated frequency */
uint32_t vub_hk_update(vub_ctx_t *ctx, uint32_t item) {
  if (!ctx) {
    return 0;
  }
  return hk_update(&ctx->hk_sketch, item);
}

/* Estimate item frequency using HeavyKeeper */
uint32_t vub_hk_estimate(vub_ctx_t *ctx, uint32_t item) {
  if (!ctx) {
    return 0;
  }
  return hk_estimate(&ctx->hk_sketch, item);
}

/* Retrieve the sliding Top-K most popular queried tags from the heap */
int vub_get_popular_tags(vub_ctx_t *ctx, char (*out_tags)[160],
                         uint32_t *out_counts, int max_k) {
  if (!ctx || !out_tags || !out_counts || max_k <= 0) {
    return 0;
  }

  urcu_read_lock(&ctx->rcu);
  pthread_mutex_lock(&ctx->shk_mutex);

  shk_t *sketch = ctx->tag_popularity_sketch;
  uint32_t limit = (sketch->heap.size < (uint32_t)max_k) ? sketch->heap.size
                                                         : (uint32_t)max_k;
  uint32_t i;
  for (i = 0; i < limit; i++) {
    strcpy(out_tags[i], sketch->heap.items[i].item);
    out_counts[i] = sketch->heap.items[i].count;
  }

  pthread_mutex_unlock(&ctx->shk_mutex);
  urcu_read_unlock(&ctx->rcu);

  return (int)limit;
}
