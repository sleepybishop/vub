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

static void *vub_tree_arena_alloc(vub_tree_arena_t *arena, size_t size) {
  if (!arena || size == 0 || size > SIZE_MAX - 7) {
    return NULL;
  }
  size = (size + 7) & ~((size_t)7);

  if (!arena->head) {
    arena->head = malloc(sizeof(vub_tree_arena_page_t));
    if (!arena->head) {
      return NULL;
    }
    arena->head->size = 1024 * 1024;
    arena->head->data = malloc(arena->head->size);
    if (!arena->head->data) {
      free(arena->head);
      arena->head = NULL;
      return NULL;
    }
    arena->head->used = 0;
    arena->head->next = NULL;
    arena->tail = arena->head;
  }
  if (arena->tail->used + size > arena->tail->size) {
    vub_tree_arena_page_t *page = malloc(sizeof(vub_tree_arena_page_t));
    if (!page) {
      return NULL;
    }
    page->size = (size > 1024 * 1024) ? size : 1024 * 1024;
    page->data = malloc(page->size);
    if (!page->data) {
      free(page);
      return NULL;
    }
    page->used = 0;
    page->next = NULL;
    arena->tail->next = page;
    arena->tail = page;
  }
  void *ptr = (char *)arena->tail->data + arena->tail->used;
  arena->tail->used += size;
  return ptr;
}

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

static void free_itree_rebuild_callback(void *ptr) {
  vub_indices_t *ind = (vub_indices_t *)ptr;
  interval_tree_destroy(&ind->segment_itree);
  lcp_tree_destroy(&ind->tag_lcp_tree);
  vub_tree_arena_destroy(&ind->itree_arena);
  vub_tree_arena_destroy(&ind->lcp_arena);
  free(ind);
}

static void free_graph_rebuild_callback(void *ptr) {
  vub_indices_t *ind = (vub_indices_t *)ptr;
  sum_tree_destroy(&ind->scoring_sum_tree);
  min_tree_destroy(&ind->scoring_min_tree);
  sub_tree_destroy(&ind->relevance_sub_tree);
  hash_tree_destroy(&ind->tag_hash_tree);
  vub_tree_arena_destroy(&ind->sum_arena);
  vub_tree_arena_destroy(&ind->min_arena);
  vub_tree_arena_destroy(&ind->sub_arena);
  vub_tree_arena_destroy(&ind->hash_arena);
  free(ind);
}

/* Forward declarations for graph index helpers */
static float compute_node_sim(vub_ctx_t *ctx, vub_metric_t metric,
                              vub_entry_t **entries,
                              vub_graph_node_t *nodes, int node_a, int node_b);
static int vub_graph_add_node(vub_ctx_t *ctx, int entry_idx, int segment_idx);
static void vub_graph_rebuild(vub_ctx_t *ctx);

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

typedef struct vub_read_view {
  int current_count;
  vub_metric_t metric;
  vub_entry_t **entries;
  struct vub_inv_tree inv_tree_head;
  vub_graph_node_t *graph_nodes;
  int graph_nodes_count;
  int graph_nodes_capacity;
  vub_indices_t *indices;
} vub_read_view_t;

static int vub_publish_read_view(vub_ctx_t *ctx);
static int vub_publish_read_view_data(vub_ctx_t *ctx, vub_entry_t **entries,
                                      int entry_count, vub_metric_t metric);
static void vub_read_view_free(void *ptr);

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
  bound->entries = view->entries;
  bound->inv_tree_head = view->inv_tree_head;
  bound->graph_nodes = view->graph_nodes;
  bound->graph_nodes_count = view->graph_nodes_count;
  bound->graph_nodes_capacity = view->graph_nodes_capacity;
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

/* Initialize the database context */
vub_ctx_t *vub_init(const vub_config_t *config) {
  if (!config || config->dimension <= 0 || config->max_entries <= 0 ||
      config->metric < VUB_METRIC_COSINE ||
      config->metric > VUB_METRIC_DOT_PRODUCT ||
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

  if (vub_publish_read_view(ctx) != 0) {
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
      (vub_read_view_t *)urcu_current_state(&ctx->rcu);
  vub_entry_t **entries = view ? view->entries : ctx->entries;
  int entry_count = view ? view->current_count : ctx->current_count;
  int i;
  for (i = 0; i < entry_count; i++) {
    if (strcmp(entries[i]->id, id) == 0) {
      return entries[i];
    }
  }
  return NULL;
}

int vub_count(vub_ctx_t *ctx) {
  if (!ctx) {
    return 0;
  }
  urcu_read_lock(&ctx->rcu);
  vub_read_view_t *view =
      (vub_read_view_t *)urcu_current_state(&ctx->rcu);
  int count = view ? view->current_count : 0;
  urcu_read_unlock(&ctx->rcu);
  return count;
}

vub_metric_t vub_metric(vub_ctx_t *ctx) {
  if (!ctx) {
    return VUB_METRIC_COSINE;
  }
  urcu_read_lock(&ctx->rcu);
  vub_read_view_t *view =
      (vub_read_view_t *)urcu_current_state(&ctx->rcu);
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

static void vub_itree_rebuild(vub_ctx_t *ctx) {
  vub_indices_t *new_indices = malloc(sizeof(vub_indices_t));
  if (!new_indices) {
    return;
  }

  memset(&new_indices->itree_arena, 0, sizeof(vub_tree_arena_t));
  memset(&new_indices->lcp_arena, 0, sizeof(vub_tree_arena_t));

  /* Initialize the new interval and LCP trees */
  interval_tree_init(&new_indices->segment_itree);
  lcp_tree_init(&new_indices->tag_lcp_tree);

  /* Copy the other four trees from the active indices container */
  vub_indices_t *active = ctx->indices;
  if (active) {
    new_indices->scoring_sum_tree = active->scoring_sum_tree;
    new_indices->scoring_min_tree = active->scoring_min_tree;
    new_indices->relevance_sub_tree = active->relevance_sub_tree;
    new_indices->tag_hash_tree = active->tag_hash_tree;
    new_indices->sum_arena = active->sum_arena;
    new_indices->min_arena = active->min_arena;
    new_indices->sub_arena = active->sub_arena;
    new_indices->hash_arena = active->hash_arena;
  } else {
    memset(&new_indices->sum_arena, 0, sizeof(vub_tree_arena_t));
    memset(&new_indices->min_arena, 0, sizeof(vub_tree_arena_t));
    memset(&new_indices->sub_arena, 0, sizeof(vub_tree_arena_t));
    memset(&new_indices->hash_arena, 0, sizeof(vub_tree_arena_t));
    sum_tree_init(&new_indices->scoring_sum_tree);
    min_tree_init(&new_indices->scoring_min_tree);
    sub_tree_init(&new_indices->relevance_sub_tree);
    hash_tree_init(&new_indices->tag_hash_tree);
  }

  int e, s;
  for (e = 0; e < ctx->current_count; e++) {
    for (s = 0; s < ctx->entries[e]->segment_count; s++) {
      vub_segment_t *seg = &ctx->entries[e]->segments[s];
      itree_node *inode =
          vub_tree_arena_alloc(&new_indices->itree_arena, sizeof(itree_node));
      if (!inode) {
        free_itree_rebuild_callback(new_indices);
        return;
      }
      interval_tree_add(&new_indices->segment_itree, inode,
                        (size_t)seg->start_time, (size_t)seg->end_time,
                        ((size_t)e << 32) | (size_t)s);
      if (seg->tag[0] != '\0') {
        lcp_node *lnode =
            vub_tree_arena_alloc(&new_indices->lcp_arena, sizeof(lcp_node));
        if (!lnode) {
          free_itree_rebuild_callback(new_indices);
          return;
        }
        lcp_tree_add(&new_indices->tag_lcp_tree, lnode, seg->tag);
      }
    }
  }

  /* Swap indices pointer atomically */
  vub_indices_t *old_indices = ctx->indices;
  __atomic_store_n(&ctx->indices, new_indices, __ATOMIC_RELEASE);

  /* Retire old indices container */
  if (old_indices) {
    urcu_retire(&ctx->rcu, old_indices, free_itree_rebuild_callback);
  }
}

/* Internal helper to delete an entry (assumes wrlock is already held) */
static int vub_delete_internal(vub_ctx_t *ctx, const char *id) {
  vub_entry_t *entry = vub_find(ctx, id);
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
    vub_graph_rebuild(ctx);
    vub_itree_rebuild(ctx);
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
  vub_graph_rebuild(ctx);
  vub_itree_rebuild(ctx);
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

  vub_entry_t *old_entry = vub_find(ctx, id);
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

        /* Add new segments to graph, interval tree, and LCP tag tree */
        int s;
        for (s = 0; s < segment_count; s++) {
          if (vub_graph_add_node(ctx, new_entry_idx, s) != 0) {
            ret = -2;
            break;
          }
          itree_node *inode = vub_tree_arena_alloc(&ctx->indices->itree_arena,
                                                   sizeof(itree_node));
          if (!inode) {
            ret = -2;
            break;
          }
          interval_tree_add(&ctx->indices->segment_itree, inode,
                            (size_t)segments_copy[s].start_time,
                            (size_t)segments_copy[s].end_time,
                            ((size_t)new_entry_idx << 32) | (size_t)s);
          if (segments_copy[s].tag[0] != '\0') {
            lcp_node *lnode = vub_tree_arena_alloc(&ctx->indices->lcp_arena,
                                                   sizeof(lcp_node));
            if (!lnode) {
              ret = -2;
              break;
            }
            lcp_tree_add(&ctx->indices->tag_lcp_tree, lnode,
                         segments_copy[s].tag);
          }
        }
        if (ret != 0) {
          vub_delete_internal(ctx, entry->id);
        } else {
          ret = was_update ? 1 : 0;
        }
      }
    }
  }

  if (ret >= 0 && vub_publish_read_view(ctx) != 0) {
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
  vub_entry_t *old_entry = vub_find(ctx, id);
  int ret = vub_delete_internal(ctx, id);
  if (ret == 0 && vub_publish_read_view(ctx) != 0) {
    vub_restore_entry_internal(ctx, old_entry);
    ret = -2;
  }
  pthread_mutex_unlock(&ctx->writer_mutex);
  urcu_gc(&ctx->rcu);
  return ret;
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

/* Query nearest neighbors (searching all segments of all documents) */
int vub_query(vub_ctx_t *ctx, const float *query_vector, const char *filter_tag,
              int top_k, vub_query_result_t *results) {
  int count = 0;
  int i, s;

  if (!vub_valid_query_args(ctx, query_vector, top_k, results)) {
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
    total_segments += ctx->entries[i]->segment_count;
  }

  if (total_segments == 0) {
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  /* Resize the thread-local contention-free scratchpad if needed */
  if (t_scratchpad.capacity < total_segments) {
    int new_capacity = total_segments > 1000 ? total_segments : 1000;
    if (total_segments > 1000 && total_segments <= INT_MAX / 2) {
      new_capacity = total_segments * 2;
    }
    temp_score_t *new_scores =
        malloc((size_t)new_capacity * sizeof(*new_scores));
    coarse_candidate_t *new_candidates =
        malloc((size_t)new_capacity * sizeof(*new_candidates));
    if (!new_scores || !new_candidates) {
      free(new_scores);
      free(new_candidates);
      urcu_read_unlock(&ctx->rcu);
      return -2; /* OOM */
    }
    free(t_scratchpad.scores);
    free(t_scratchpad.candidates);
    t_scratchpad.scores = new_scores;
    t_scratchpad.candidates = new_candidates;
    t_scratchpad.capacity = new_capacity;
  }

  /* Compute query coarse LSH signature */
  uint32_t query_sig = compute_coarse_signature(ctx, query_vector);

  /* Coarse-to-fine or exact flat scan */
  if (total_segments < 100) {
    temp_score_t *scores = t_scratchpad.scores;

    /* Scan all segments of all entries exactly */
    int idx = 0;
    for (i = 0; i < ctx->current_count; i++) {
      for (s = 0; s < ctx->entries[i]->segment_count; s++) {
        vub_segment_t *seg = &ctx->entries[i]->segments[s];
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
      vub_segment_t *seg = &ctx->entries[entry_idx]->segments[seg_idx];

      vub_entry_t *entry = ctx->entries[entry_idx];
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
      for (s = 0; s < ctx->entries[i]->segment_count; s++) {
        vub_segment_t *seg = &ctx->entries[i]->segments[s];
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

    /* Select top M segments to evaluate exactly (e.g. M = max(top_k * 8, 100))
     */
    int m = top_k <= INT_MAX / 8 ? top_k * 8 : matching_segments;
    if (m < 100) {
      m = 100;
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
      vub_segment_t *seg = &ctx->entries[entry_idx]->segments[seg_idx];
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
      vub_segment_t *seg = &ctx->entries[entry_idx]->segments[seg_idx];

      vub_entry_t *entry = ctx->entries[entry_idx];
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
    total_segments += ctx->entries[e]->segment_count;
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

  int idx = 0;
  int early_terminated = 0;

  for (e = ctx->current_count - 1; e >= 0; e--) {
    vub_entry_t *entry = ctx->entries[e];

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
    free(scores);
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  count = vub_retain_top_scores(scores, matching_segments, top_k, ctx->metric);
  for (i = 0; i < count; i++) {
    int entry_idx = scores[i].entry_idx;
    int seg_idx = scores[i].segment_idx;
    vub_segment_t *seg = &ctx->entries[entry_idx]->segments[seg_idx];

    vub_entry_t *entry = ctx->entries[entry_idx];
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
    vub_entry_t *entry = ctx->entries[i];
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
                                 (vub_metric_t)metric) != 0) {
    goto load_failed;
  }

  vub_arena_t *old_arena = ctx->arena;
  ctx->arena = new_arena;
  new_arena = NULL;
  memset(ctx->entries, 0,
         (size_t)ctx->max_entries * sizeof(*ctx->entries));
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
  vub_graph_rebuild(ctx);
  vub_itree_rebuild(ctx);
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

  /* Clean up thread-local scratchpad */
  if (t_scratchpad.scores) {
    free(t_scratchpad.scores);
    t_scratchpad.scores = NULL;
  }
  if (t_scratchpad.candidates) {
    free(t_scratchpad.candidates);
    t_scratchpad.candidates = NULL;
  }
  t_scratchpad.capacity = 0;
  if (ctx->graph_nodes) {
    free(ctx->graph_nodes);
  }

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

  vub_entry_t *old_entry = vub_find(ctx, id);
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

  if (ret >= 0 && vub_publish_read_view(ctx) != 0) {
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

  itree_node *inode = NULL;
  lcp_node *lnode = NULL;
  if (entry_idx != -1) {
    inode =
        vub_tree_arena_alloc(&ctx->indices->itree_arena, sizeof(itree_node));
    if (segment->tag[0] != '\0') {
      lnode = vub_tree_arena_alloc(&ctx->indices->lcp_arena, sizeof(lcp_node));
    }
    if (!inode || (segment->tag[0] != '\0' && !lnode)) {
      pthread_mutex_unlock(&ctx->writer_mutex);
      return -2;
    }
  }

  /* Replace the writer's entry pointer; published readers retain the previous
   * immutable entry until their epoch ends. */
  RB_REMOVE(vub_tree, &ctx->tree_head, entry);
  RB_INSERT(vub_tree, &ctx->tree_head, replacement);
  ctx->entries[entry_idx] = replacement;

  if (entry_idx != -1) {
    if (vub_graph_add_node(ctx, entry_idx,
                           replacement->segment_count - 1) != 0) {
      RB_REMOVE(vub_tree, &ctx->tree_head, replacement);
      RB_INSERT(vub_tree, &ctx->tree_head, entry);
      ctx->entries[entry_idx] = entry;
      pthread_mutex_unlock(&ctx->writer_mutex);
      return -2;
    }
    interval_tree_add(&ctx->indices->segment_itree, inode,
                      (size_t)segment->start_time, (size_t)segment->end_time,
                      ((size_t)entry_idx << 32) |
                          (size_t)(replacement->segment_count - 1));
    if (segment->tag[0] != '\0') {
      lcp_tree_add(&ctx->indices->tag_lcp_tree, lnode, segment->tag);
    }
  }

  if (vub_publish_read_view(ctx) != 0) {
    RB_REMOVE(vub_tree, &ctx->tree_head, replacement);
    RB_INSERT(vub_tree, &ctx->tree_head, entry);
    ctx->entries[entry_idx] = entry;
    vub_graph_rebuild(ctx);
    vub_itree_rebuild(ctx);
    pthread_mutex_unlock(&ctx->writer_mutex);
    return -2;
  }

  pthread_mutex_unlock(&ctx->writer_mutex);
  urcu_gc(&ctx->rcu);
  return 0;
}

/* Helper to compute sliced LSH signature */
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
    total_segments += ctx->entries[e]->segment_count;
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
    vub_entry_t *entry = ctx->entries[e];

    int s;
    for (s = 0; s < entry->segment_count; s++) {
      vub_segment_t *seg = &entry->segments[s];

      if (filter_tag && strcmp(seg->tag, filter_tag) != 0) {
        continue;
      }

      uint32_t seg_sig = compute_sliced_lsh_signature(ctx, seg->vector);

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
    vub_segment_t *seg = &ctx->entries[entry_idx]->segments[seg_idx];

    vub_entry_t *entry = ctx->entries[entry_idx];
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
    total_segments += ctx->entries[e]->segment_count;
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
    vub_entry_t *entry = ctx->entries[e];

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
    vub_segment_t *seg = &ctx->entries[entry_idx]->segments[seg_idx];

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
    vub_segment_t *seg = &ctx->entries[entry_idx]->segments[seg_idx];

    vub_entry_t *entry = ctx->entries[entry_idx];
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

/* Helper to compute similarity between two graph nodes */
static float compute_node_sim(vub_ctx_t *ctx, vub_metric_t metric,
                              vub_entry_t **entries,
                              vub_graph_node_t *nodes, int node_a, int node_b) {
  int entry_a = nodes[node_a].entry_idx;
  int seg_a = nodes[node_a].segment_idx;
  int entry_b = nodes[node_b].entry_idx;
  int seg_b = nodes[node_b].segment_idx;

  float *vec_a = entries[entry_a]->segments[seg_a].vector;
  float *vec_b = entries[entry_b]->segments[seg_b].vector;

  if (metric == VUB_METRIC_COSINE) {
    return compute_cosine_similarity(vec_a, vec_b, ctx->dimension);
  } else if (metric == VUB_METRIC_EUCLIDEAN) {
    return compute_euclidean_distance(vec_a, vec_b, ctx->dimension);
  } else {
    return compute_dot_product(vec_a, vec_b, ctx->dimension);
  }
}

static char hash_tag_string(const char *str) {
  uint32_t hash = 5381;
  int c;
  while ((c = (unsigned char)*str++)) {
    hash = ((hash << 5) + hash) + c;
  }
  return (char)(hash & 0xFF);
}

static int vub_graph_add_node_internal(vub_ctx_t *ctx,
                                       vub_metric_t metric,
                                       vub_entry_t **entries,
                                       urcu_t *retire_rcu,
                                       vub_graph_node_t **p_nodes, int *p_count,
                                       int *p_capacity, vub_indices_t *indices,
                                       int entry_idx, int segment_idx) {
  if (*p_count >= *p_capacity) {
    int new_cap = *p_capacity == 0 ? 1000 : *p_capacity * 2;
    vub_graph_node_t *new_arr = malloc(new_cap * sizeof(vub_graph_node_t));
    if (!new_arr) {
      return -1;
    }
    if (*p_nodes) {
      memcpy(new_arr, *p_nodes, *p_count * sizeof(vub_graph_node_t));
    }
    vub_graph_node_t *old_nodes = *p_nodes;
    __atomic_store_n(p_nodes, new_arr, __ATOMIC_RELEASE);
    *p_capacity = new_cap;
    if (old_nodes) {
      if (retire_rcu) {
        urcu_retire(retire_rcu, old_nodes, NULL);
      } else {
        free(old_nodes);
      }
    }
  }

  int node_idx = *p_count;
  vub_graph_node_t *nodes = *p_nodes;
  nodes[node_idx].entry_idx = entry_idx;
  nodes[node_idx].segment_idx = segment_idx;
  nodes[node_idx].neighbor_count = 0;

  if (indices) {
    double boost_val =
        (double)entries[entry_idx]->segments[segment_idx].boost;
    sum_node *sn =
        vub_tree_arena_alloc(&indices->sum_arena, sizeof(sum_node));
    min_node *mn =
        vub_tree_arena_alloc(&indices->min_arena, sizeof(min_node));
    sub_node *bn =
        vub_tree_arena_alloc(&indices->sub_arena, sizeof(sub_node));
    char tag_hash =
        hash_tag_string(entries[entry_idx]->segments[segment_idx].tag);
    hash_tree_node *hn =
        vub_tree_arena_alloc(&indices->hash_arena, sizeof(hash_tree_node));
    if (!sn || !mn || !bn || !hn) {
      return -1;
    }
    sum_tree_add(&indices->scoring_sum_tree, sn, node_idx, boost_val);
    min_tree_add(&indices->scoring_min_tree, mn, node_idx, boost_val);
    sub_tree_add(&indices->relevance_sub_tree, bn, node_idx, boost_val);
    hash_tree_insert(&indices->tag_hash_tree, hn, node_idx, tag_hash);
  }

  if (node_idx > 0) {
    int candidates[16];
    int candidates_count = 0;
    candidates[candidates_count++] = 0;

    int current = 0;
    float best_sim =
        compute_node_sim(ctx, metric, entries, nodes, node_idx, current);

    while (1) {
      int best_neighbor = -1;
      float best_neighbor_sim = best_sim;
      int i;
      for (i = 0; i < nodes[current].neighbor_count; i++) {
        int neighbor = nodes[current].neighbors[i];
        float sim =
            compute_node_sim(ctx, metric, entries, nodes, node_idx, neighbor);

        if (candidates_count < 16) {
          int dup = 0;
          int k;
          for (k = 0; k < candidates_count; k++) {
            if (candidates[k] == neighbor) {
              dup = 1;
              break;
            }
          }
          if (!dup) {
            candidates[candidates_count++] = neighbor;
          }
        }

        if (metric == VUB_METRIC_EUCLIDEAN) {
          if (sim < best_neighbor_sim) {
            best_neighbor_sim = sim;
            best_neighbor = neighbor;
          }
        } else {
          if (sim > best_neighbor_sim) {
            best_neighbor_sim = sim;
            best_neighbor = neighbor;
          }
        }
      }

      if (best_neighbor != -1) {
        current = best_neighbor;
        best_sim = best_neighbor_sim;
      } else {
        break;
      }
    }

    int selected[8];
    int selected_count = 0;
    int c;
    for (c = 0; c < candidates_count; c++) {
      int cand = candidates[c];
      float cand_sim =
          compute_node_sim(ctx, metric, entries, nodes, node_idx, cand);
      int keep = 1;

      int s;
      for (s = 0; s < selected_count; s++) {
        int sel = selected[s];
        float dist_between =
            compute_node_sim(ctx, metric, entries, nodes, cand, sel);

        if (metric == VUB_METRIC_EUCLIDEAN) {
          if (dist_between < cand_sim) {
            keep = 0;
            break;
          }
        } else {
          if (dist_between > cand_sim) {
            keep = 0;
            break;
          }
        }
      }

      if (keep) {
        selected[selected_count++] = cand;
        if (selected_count >= 8) {
          break;
        }
      }
    }

    int h;
    for (h = 0; h < selected_count; h++) {
      int n = selected[h];

      if (nodes[n].neighbor_count < 8) {
        nodes[n].neighbors[nodes[n].neighbor_count++] = node_idx;
      } else {
        int worst_idx = 0;
        float worst_sim =
            compute_node_sim(ctx, metric, entries, nodes, n,
                             nodes[n].neighbors[0]);
        int k;
        for (k = 1; k < 8; k++) {
          float sim = compute_node_sim(ctx, metric, entries, nodes, n,
                                       nodes[n].neighbors[k]);
          if (metric == VUB_METRIC_EUCLIDEAN) {
            if (sim > worst_sim) {
              worst_sim = sim;
              worst_idx = k;
            }
          } else {
            if (sim < worst_sim) {
              worst_sim = sim;
              worst_idx = k;
            }
          }
        }
        float new_sim =
            compute_node_sim(ctx, metric, entries, nodes, n, node_idx);
        if (metric == VUB_METRIC_EUCLIDEAN) {
          if (new_sim < worst_sim) {
            nodes[n].neighbors[worst_idx] = node_idx;
          }
        } else {
          if (new_sim > worst_sim) {
            nodes[n].neighbors[worst_idx] = node_idx;
          }
        }
      }

      nodes[node_idx].neighbors[nodes[node_idx].neighbor_count++] = n;
    }
  }
  (*p_count)++;
  return 0;
}

static void vub_read_view_free(void *ptr) {
  vub_read_view_t *view = (vub_read_view_t *)ptr;
  if (!view) {
    return;
  }
  vub_inverted_node_t *node;
  while ((node = RB_MIN(vub_inv_tree, &view->inv_tree_head)) != NULL) {
    RB_REMOVE(vub_inv_tree, &view->inv_tree_head, node);
    vub_posting_t *posting = node->postings;
    while (posting) {
      vub_posting_t *next = posting->next;
      free(posting);
      posting = next;
    }
    free(node);
  }
  free(view->entries);
  free(view->graph_nodes);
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

static vub_read_view_t *vub_read_view_build(vub_ctx_t *ctx,
                                            vub_entry_t **entries,
                                            int entry_count,
                                            vub_metric_t metric) {
  vub_read_view_t *view = calloc(1, sizeof(*view));
  if (!view) {
    return NULL;
  }
  RB_INIT(&view->inv_tree_head);
  view->current_count = entry_count;
  view->metric = metric;
  if (entry_count > 0) {
    view->entries = malloc((size_t)entry_count * sizeof(*view->entries));
    if (!view->entries) {
      vub_read_view_free(view);
      return NULL;
    }
    memcpy(view->entries, entries,
           (size_t)entry_count * sizeof(*view->entries));
  }

  int first_graph_entry = 0;
  vub_read_view_t *active = ctx->read_view;
  int can_extend_graph =
      active && active->metric == metric && entry_count == active->current_count + 1;
  int prefix_idx;
  for (prefix_idx = 0; can_extend_graph && prefix_idx < active->current_count;
       prefix_idx++) {
    if (entries[prefix_idx] != active->entries[prefix_idx]) {
      can_extend_graph = 0;
    }
  }

  view->graph_nodes_capacity =
      can_extend_graph && active->graph_nodes_capacity > 1000
          ? active->graph_nodes_capacity
          : 1000;
  view->graph_nodes =
      malloc((size_t)view->graph_nodes_capacity * sizeof(*view->graph_nodes));
  if (!view->graph_nodes) {
    vub_read_view_free(view);
    return NULL;
  }
  if (can_extend_graph && active->graph_nodes_count > 0) {
    memcpy(view->graph_nodes, active->graph_nodes,
           (size_t)active->graph_nodes_count * sizeof(*view->graph_nodes));
    view->graph_nodes_count = active->graph_nodes_count;
    first_graph_entry = active->current_count;
  }

  hk_t frequency_sketch;
  memset(&frequency_sketch, 0, sizeof(frequency_sketch));
  int e, s, event_idx;
  for (e = 0; e < entry_count; e++) {
    vub_entry_t *entry = view->entries[e];
    for (s = e < first_graph_entry ? entry->segment_count : 0;
         s < entry->segment_count; s++) {
      if (vub_graph_add_node_internal(
              ctx, metric, view->entries, NULL, &view->graph_nodes,
              &view->graph_nodes_count, &view->graph_nodes_capacity,
              NULL, e, s) != 0) {
        vub_read_view_free(view);
        return NULL;
      }
    }
    for (event_idx = 0; event_idx < entry->event_count; event_idx++) {
      vub_seq_event_t *event = &entry->events[event_idx];
      if (hk_update(&frequency_sketch, event->feature_hash) <=
              (uint32_t)ctx->max_hash_frequency &&
          vub_read_view_add_posting(view, entry->id, event->feature_hash,
                                    event->timestamp) != 0) {
        vub_read_view_free(view);
        return NULL;
      }
    }
  }
  return view;
}

static int vub_publish_read_view_data(vub_ctx_t *ctx, vub_entry_t **entries,
                                      int entry_count, vub_metric_t metric) {
  vub_read_view_t *view =
      vub_read_view_build(ctx, entries, entry_count, metric);
  if (!view) {
    return -1;
  }
  vub_read_view_t *old =
      (vub_read_view_t *)urcu_publish_state(&ctx->rcu, view);
  ctx->read_view = view;
  if (old) {
    urcu_retire(&ctx->rcu, old, vub_read_view_free);
  }
  return 0;
}

static int vub_publish_read_view(vub_ctx_t *ctx) {
  return vub_publish_read_view_data(ctx, ctx->entries, ctx->current_count,
                                    ctx->metric);
}

static int vub_graph_add_node(vub_ctx_t *ctx, int entry_idx, int segment_idx) {
  return vub_graph_add_node_internal(
      ctx, ctx->metric, ctx->entries, &ctx->rcu, &ctx->graph_nodes,
      &ctx->graph_nodes_count, &ctx->graph_nodes_capacity, ctx->indices,
      entry_idx, segment_idx);
}

/* Rebuild the entire graph index dynamically on state changes */
static void vub_graph_rebuild(vub_ctx_t *ctx) {
  int new_capacity = 1000;
  vub_graph_node_t *new_nodes = malloc(new_capacity * sizeof(vub_graph_node_t));
  int new_count = 0;

  vub_indices_t *new_indices = malloc(sizeof(vub_indices_t));
  if (!new_nodes || !new_indices) {
    free(new_nodes);
    free(new_indices);
    return;
  }

  /* Initialize the four graph-dependent trees in the new container */
  memset(&new_indices->sum_arena, 0, sizeof(vub_tree_arena_t));
  memset(&new_indices->min_arena, 0, sizeof(vub_tree_arena_t));
  memset(&new_indices->sub_arena, 0, sizeof(vub_tree_arena_t));
  memset(&new_indices->hash_arena, 0, sizeof(vub_tree_arena_t));
  sum_tree_init(&new_indices->scoring_sum_tree);
  min_tree_init(&new_indices->scoring_min_tree);
  sub_tree_init(&new_indices->relevance_sub_tree);
  hash_tree_init(&new_indices->tag_hash_tree);

  /* Copy the other two trees from the active container */
  vub_indices_t *active = ctx->indices;
  if (active) {
    new_indices->segment_itree = active->segment_itree;
    new_indices->tag_lcp_tree = active->tag_lcp_tree;
    new_indices->itree_arena = active->itree_arena;
    new_indices->lcp_arena = active->lcp_arena;
  } else {
    memset(&new_indices->itree_arena, 0, sizeof(vub_tree_arena_t));
    memset(&new_indices->lcp_arena, 0, sizeof(vub_tree_arena_t));
    interval_tree_init(&new_indices->segment_itree);
    lcp_tree_init(&new_indices->tag_lcp_tree);
  }

  int e, s;
  for (e = 0; e < ctx->current_count; e++) {
    vub_entry_t *entry = ctx->entries[e];
    for (s = 0; s < entry->segment_count; s++) {
      if (vub_graph_add_node_internal(
              ctx, ctx->metric, ctx->entries, NULL, &new_nodes, &new_count,
              &new_capacity, new_indices, e, s) != 0) {
        free(new_nodes);
        free_graph_rebuild_callback(new_indices);
        return;
      }
    }
  }

  /* Swap graph_nodes and indices pointers atomically */
  vub_graph_node_t *old_nodes = ctx->graph_nodes;
  vub_indices_t *old_indices = ctx->indices;

  __atomic_store_n(&ctx->graph_nodes, new_nodes, __ATOMIC_RELEASE);
  ctx->graph_nodes_count = new_count;
  ctx->graph_nodes_capacity = new_capacity;

  __atomic_store_n(&ctx->indices, new_indices, __ATOMIC_RELEASE);

  /* Retire old structures */
  if (old_nodes) {
    urcu_retire(&ctx->rcu, old_nodes, NULL);
  }
  if (old_indices) {
    urcu_retire(&ctx->rcu, old_indices, free_graph_rebuild_callback);
  }
}

/* Query database using navigable graph index greedy search traversal */
int vub_query_hnsw(vub_ctx_t *ctx, const float *query_vector,
                   const char *filter_tag, int top_k,
                   vub_query_result_t *results) {
  int count = 0;
  int i;

  if (!vub_valid_query_args(ctx, query_vector, top_k, results)) {
    return -1;
  }

  urcu_read_lock(&ctx->rcu);
  vub_ctx_t read_ctx;
  ctx = vub_bind_read_view(ctx, &read_ctx);

  /* Atomically load graph_nodes pointer to prevent use-after-free during
   * rebuilds */
  vub_graph_node_t *graph_nodes =
      __atomic_load_n(&ctx->graph_nodes, __ATOMIC_ACQUIRE);

  if (ctx->graph_nodes_count == 0 || !graph_nodes) {
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  /* Greedy walk starting from node 0 */
  int current = 0;
  float current_sim = 0.0f;
  vub_segment_t *curr_seg = &ctx->entries[graph_nodes[current].entry_idx]
                                 ->segments[graph_nodes[current].segment_idx];

  if (ctx->metric == VUB_METRIC_COSINE) {
    current_sim = compute_cosine_similarity(query_vector, curr_seg->vector,
                                            ctx->dimension);
  } else if (ctx->metric == VUB_METRIC_EUCLIDEAN) {
    current_sim = compute_euclidean_distance(query_vector, curr_seg->vector,
                                             ctx->dimension);
  } else {
    current_sim =
        compute_dot_product(query_vector, curr_seg->vector, ctx->dimension);
  }

  int steps = 0;
  while (steps < 100) {
    int best_neighbor = -1;
    float best_sim = current_sim;

    int n;
    for (n = 0; n < graph_nodes[current].neighbor_count; n++) {
      int neighbor = graph_nodes[current].neighbors[n];
      vub_segment_t *neighbor_seg =
          &ctx->entries[graph_nodes[neighbor].entry_idx]
               ->segments[graph_nodes[neighbor].segment_idx];

      float sim = 0.0f;
      if (ctx->metric == VUB_METRIC_COSINE) {
        sim = compute_cosine_similarity(query_vector, neighbor_seg->vector,
                                        ctx->dimension);
      } else if (ctx->metric == VUB_METRIC_EUCLIDEAN) {
        sim = compute_euclidean_distance(query_vector, neighbor_seg->vector,
                                         ctx->dimension);
      } else {
        sim = compute_dot_product(query_vector, neighbor_seg->vector,
                                  ctx->dimension);
      }

      if (ctx->metric == VUB_METRIC_EUCLIDEAN) {
        if (sim < best_sim) {
          best_sim = sim;
          best_neighbor = neighbor;
        }
      } else {
        if (sim > best_sim) {
          best_sim = sim;
          best_neighbor = neighbor;
        }
      }
    }

    if (best_neighbor != -1) {
      /* Traversal optimization: stop search early if similarity improvement is
       * minimal, or if near-perfect match is located */
      float diff = (ctx->metric == VUB_METRIC_EUCLIDEAN)
                       ? (current_sim - best_sim)
                       : (best_sim - current_sim);
      current = best_neighbor;
      current_sim = best_sim;
      steps++;

      if (diff < 1e-5f) {
        break;
      }
      if (ctx->metric == VUB_METRIC_EUCLIDEAN) {
        if (current_sim <= 0.05f) {
          break;
        }
      } else {
        if (current_sim >= 0.95f) {
          break;
        }
      }
    } else {
      break;
    }
  }

  /* Gather results around the reached local minimum */
  int result_candidates_count = 1 + graph_nodes[current].neighbor_count;
  int *candidates = malloc(result_candidates_count * sizeof(int));
  if (!candidates) {
    urcu_read_unlock(&ctx->rcu);
    return -2;
  }
  candidates[0] = current;
  for (i = 0; i < graph_nodes[current].neighbor_count; i++) {
    candidates[i + 1] = graph_nodes[current].neighbors[i];
  }

  temp_score_t *scores = malloc(result_candidates_count * sizeof(temp_score_t));
  if (!scores) {
    free(candidates);
    urcu_read_unlock(&ctx->rcu);
    return -2;
  }
  int idx = 0;
  for (i = 0; i < result_candidates_count; i++) {
    int node = candidates[i];
    vub_segment_t *seg = &ctx->entries[graph_nodes[node].entry_idx]
                              ->segments[graph_nodes[node].segment_idx];
    if (filter_tag && strcmp(seg->tag, filter_tag) != 0) {
      continue;
    }
    float sim = 0.0f;
    if (ctx->metric == VUB_METRIC_COSINE) {
      sim =
          compute_cosine_similarity(query_vector, seg->vector, ctx->dimension);
    } else if (ctx->metric == VUB_METRIC_EUCLIDEAN) {
      sim =
          compute_euclidean_distance(query_vector, seg->vector, ctx->dimension);
    } else {
      sim = compute_dot_product(query_vector, seg->vector, ctx->dimension);
    }
    scores[idx].entry_idx = graph_nodes[node].entry_idx;
    scores[idx].segment_idx = graph_nodes[node].segment_idx;
    scores[idx].score = sim * seg->boost;
    idx++;
  }

  int matching_segments = idx;
  if (matching_segments == 0) {
    free(candidates);
    free(scores);
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  count = vub_retain_top_scores(scores, matching_segments, top_k, ctx->metric);
  for (i = 0; i < count; i++) {
    int entry_idx = scores[i].entry_idx;
    int seg_idx = scores[i].segment_idx;
    vub_segment_t *seg = &ctx->entries[entry_idx]->segments[seg_idx];

    vub_entry_t *entry = ctx->entries[entry_idx];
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

  free(candidates);
  free(scores);
  urcu_read_unlock(&ctx->rcu);
  return count;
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
    total_segments += ctx->entries[e]->segment_count;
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

  /* Pre-compute dequantization look-up table (LUT) for Asymmetric Distance
   * Computation (ADC) */
  float *lut = malloc(ctx->dimension * 256 * sizeof(float));
  if (!lut) {
    free(scores);
    urcu_read_unlock(&ctx->rcu);
    return -2;
  }

  for (d = 0; d < ctx->dimension; d++) {
    int b;
    for (b = 0; b < 256; b++) {
      float dequantized_val = -1.0f + 2.0f * ((float)b / 255.0f);
      if (ctx->metric == VUB_METRIC_EUCLIDEAN) {
        float diff = query_vector[d] - dequantized_val;
        lut[d * 256 + b] = diff * diff;
      } else {
        lut[d * 256 + b] = query_vector[d] * dequantized_val;
      }
    }
  }

  int idx = 0;
  for (e = 0; e < ctx->current_count; e++) {
    vub_entry_t *entry = ctx->entries[e];

    int s;
    for (s = 0; s < entry->segment_count; s++) {
      vub_segment_t *seg = &entry->segments[s];

      if (filter_tag && strcmp(seg->tag, filter_tag) != 0) {
        continue;
      }

      float score = 0.0f;
      if (seg->quantized_vector) {
        /* ADC fast similarity computation using the pre-computed look-up table
         */
        float sum = 0.0f;
        for (d = 0; d < ctx->dimension; d++) {
          uint8_t b = seg->quantized_vector[d];
          sum += lut[d * 256 + b];
        }
        if (ctx->metric == VUB_METRIC_EUCLIDEAN) {
          score = sqrtf(sum);
        } else {
          score = sum;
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
    free(lut);
    free(scores);
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  count = vub_retain_top_scores(scores, matching_segments, top_k, ctx->metric);
  for (i = 0; i < count; i++) {
    int entry_idx = scores[i].entry_idx;
    int seg_idx = scores[i].segment_idx;
    vub_segment_t *seg = &ctx->entries[entry_idx]->segments[seg_idx];

    vub_entry_t *entry = ctx->entries[entry_idx];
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

  free(lut);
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
    total_segments += ctx->entries[e]->segment_count;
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
    vub_entry_t *entry = ctx->entries[e];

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
    vub_segment_t *seg = &ctx->entries[entry_idx]->segments[seg_idx];

    vub_entry_t *entry = ctx->entries[entry_idx];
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
  vub_segment_t *seg = &rq->ctx->entries[entry_idx]->segments[segment_idx];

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
    vub_entry_t *entry = ctx->entries[e];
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
    vub_entry_t *entry = ctx->entries[entry_idx];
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

/* Query sum and minimum boost across graph segments in a specific range. */
int vub_analyze_scoring_range(vub_ctx_t *ctx, int low_idx, int high_idx,
                              vub_scoring_stats_t *stats) {
  if (!ctx || !stats || low_idx > high_idx || low_idx < 0) {
    return -1;
  }

  urcu_read_lock(&ctx->rcu);
  vub_ctx_t read_ctx;
  ctx = vub_bind_read_view(ctx, &read_ctx);

  /* If no nodes in graph, return empty stats */
  if (ctx->graph_nodes_count == 0) {
    stats->sum = 0.0;
    stats->average = 0.0;
    stats->min = 0.0;
    urcu_read_unlock(&ctx->rcu);
    return 0;
  }

  /* Compute average based on number of active slots */
  int actual_low =
      (low_idx < ctx->graph_nodes_count) ? low_idx : ctx->graph_nodes_count - 1;
  int actual_high = (high_idx < ctx->graph_nodes_count)
                        ? high_idx
                        : ctx->graph_nodes_count - 1;
  if (actual_low < 0) {
    actual_low = 0;
  }
  if (actual_high < 0) {
    actual_high = 0;
  }
  int actual_count = actual_high - actual_low + 1;

  double sum = 0.0;
  double min_val = 0.0;
  int i;
  for (i = actual_low; i <= actual_high; i++) {
    vub_graph_node_t *node = &ctx->graph_nodes[i];
    double boost = (double)ctx->entries[node->entry_idx]
                       ->segments[node->segment_idx]
                       .boost;
    sum += boost;
    if (i == actual_low || boost < min_val) {
      min_val = boost;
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
    for (s = 0; s < ctx->entries[e]->segment_count; s++) {
      const char *tag = ctx->entries[e]->segments[s].tag;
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

  /* If no nodes in graph, return -INFINITY */
  if (ctx->graph_nodes_count == 0) {
    urcu_read_unlock(&ctx->rcu);
    return -INFINITY;
  }

  int actual_low = low_idx < ctx->graph_nodes_count
                       ? low_idx
                       : ctx->graph_nodes_count - 1;
  int actual_high = high_idx < ctx->graph_nodes_count
                        ? high_idx
                        : ctx->graph_nodes_count - 1;
  double val = -INFINITY;
  double current = -INFINITY;
  int i;
  for (i = actual_low; i <= actual_high; i++) {
    vub_graph_node_t *node = &ctx->graph_nodes[i];
    double boost = (double)ctx->entries[node->entry_idx]
                       ->segments[node->segment_idx]
                       .boost;
    current = current > 0.0 ? current + boost : boost;
    if (current > val) {
      val = current;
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
  int i;
  for (i = 0; i < ctx->graph_nodes_count; i++) {
    vub_graph_node_t *node = &ctx->graph_nodes[i];
    char tag_hash = hash_tag_string(
        ctx->entries[node->entry_idx]->segments[node->segment_idx].tag);
    h = (h * 313ULL + (uint64_t)tag_hash) % 1000000007ULL;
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
