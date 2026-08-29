#ifndef VUB_ENGINE_H
#define VUB_ENGINE_H

#include "../deps/augments/src/hash_tree.h"
#include "../deps/augments/src/interval_tree.h"
#include "../deps/augments/src/lcp_tree.h"
#include "../deps/augments/src/max_subarray.h"
#include "../deps/augments/src/range_min.h"
#include "../deps/augments/src/range_sum.h"
#include "../deps/augments/src/tree.h"
#include "hk.h"
#include "shk.h"
#include "urcu.h"
#include "vub_arena.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Supported similarity metrics */
typedef enum {
  VUB_METRIC_COSINE = 0,
  VUB_METRIC_EUCLIDEAN,
  VUB_METRIC_DOT_PRODUCT
} vub_metric_t;

/* Database Configuration */
typedef struct {
  int dimension;
  int max_entries;
  vub_metric_t metric;
  char *storage_file;
  int max_hash_frequency;   /* Threshold for HeavyKeeper noise pruning */
  int hnsw_m;               /* Connections per HNSW layer; 0 selects 16. */
  int hnsw_ef_construction; /* Build beam width; 0 selects 100. */
  int hnsw_ef_search;       /* Query beam width; 0 selects 64. */
  int hnsw_delta_limit;     /* Exact delta before compaction; 0 selects 4096. */
} vub_config_t;

/* Database segment within a document */
typedef struct {
  float *vector;
  uint8_t *quantized_vector; /* SQ8 quantized representation */
  uint32_t coarse_sig;       /* Coarse LSH bit-signature */
  uint32_t sliced_sig;       /* Dimension-sliced LSH signature */
  float vector_norm;         /* Cached L2 norm for cosine search. */

  /* Location Metadata */
  float start_time; /* Timestamp in seconds */
  float end_time;
  int start_offset; /* Text char/byte offsets */
  int end_offset;
  int start_line; /* Structured code line/cols */
  int start_col;
  int end_line;
  int end_col;
  float boost;  /* Segment relevance weight boost */
  char tag[32]; /* Field tag identifier (e.g. "title", "body") */
} vub_segment_t;

/* Sparse Sequence Event */
typedef struct {
  uint32_t feature_hash;
  float timestamp;
} vub_seq_event_t;

/* Postings list entry for the sparse sequence inverted index */
typedef struct vub_posting {
  char *doc_id;
  float timestamp;
  struct vub_posting *next;
} vub_posting_t;

/* Inverted index tree node */
typedef struct vub_inverted_node {
  uint32_t feature_hash;
  int posting_count;
  vub_posting_t *postings;
  RB_ENTRY(vub_inverted_node) link;
} vub_inverted_node_t;

/* Define the RB Tree for the inverted index */
RB_HEAD(vub_inv_tree, vub_inverted_node);

/* Database entry representing a document */
typedef struct vub_entry {
  char *id;

  /* Dense segmented representations */
  int segment_count;
  vub_segment_t *segments;

  /* Sparse time-series sequence representation */
  int event_count;
  vub_seq_event_t *events;

  /* User-Defined Metadata payload */
  uint8_t
      *metadata; /* Owned by the result; release with vub_query_result_free. */
  int metadata_size;

  RB_ENTRY(vub_entry) link; /* Tree link for fast lookup by ID */
} vub_entry_t;

/* Define the RB Tree for lookup by ID */
RB_HEAD(vub_tree, vub_entry);

/* HNSW node metadata. Layer adjacency is stored contiguously by the owning
 * immutable read view, starting at layer_offset. */
typedef struct {
  int entry_idx;
  int segment_idx;
  int level;
  size_t layer_offset;
} vub_graph_node_t;

typedef struct vub_tree_arena_page {
  void *data;
  size_t size;
  size_t used;
  struct vub_tree_arena_page *next;
} vub_tree_arena_page_t;

typedef struct {
  vub_tree_arena_page_t *head;
  vub_tree_arena_page_t *tail;
} vub_tree_arena_t;

/* Augmented indices grouping container */
typedef struct {
  itree segment_itree; /* Interval tree for segment timeline range indexing */
  sum_tree scoring_sum_tree; /* Range sum tree for segment boost analysis */
  min_tree scoring_min_tree; /* Range minimum tree for segment boost analysis */
  lcp_tree tag_lcp_tree; /* LCP tree for tracking document tags/namespaces */
  sub_tree relevance_sub_tree; /* Max subarray tree for contiguous peak
                                  relevance extraction */
  hash_tree_tree
      tag_hash_tree; /* Hash tree for tracking sequential tag changes */

  vub_tree_arena_t itree_arena;
  vub_tree_arena_t sum_arena;
  vub_tree_arena_t min_arena;
  vub_tree_arena_t lcp_arena;
  vub_tree_arena_t sub_arena;
  vub_tree_arena_t hash_arena;
} vub_indices_t;

struct vub_read_view;
struct vub_entry_block;
struct vub_hnsw_index;

/* Database Context */
typedef struct {
  int dimension;
  int max_entries;
  int current_count;
  vub_metric_t metric;
  char *storage_file;
  vub_entry_t **entries;
  vub_arena_t *arena;
  void *mapped_data;  /* Memory-mapped file base address (zero-copy) */
  size_t mapped_size; /* Memory-mapped file size */

  urcu_t rcu;
  pthread_mutex_t writer_mutex;
  int bulk_loading; /* Writer batches remain private until end_bulk_load. */
  struct vub_read_view *read_view; /* Atomically published immutable state. */
  struct vub_entry_block **entry_blocks; /* Bound immutable entry directory. */
  int entry_block_count;
  struct vub_hnsw_index *hnsw_index; /* Bound immutable base generation. */

  float **projection_vectors;

  struct vub_tree tree_head; /* Index for document ID lookup */

  struct vub_inv_tree
      inv_tree_head; /* Inverted index for sparse sequence lookup */

  /* Hierarchical Navigable Small World graph index */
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
  int hnsw_delta_limit;
  int hnsw_indexed_entries;
  int hnsw_delta_nodes;

  vub_indices_t *indices; /* Container for augmented index trees */

  hk_t hk_sketch;         /* HeavyKeeper table for frequency estimation */
  int max_hash_frequency; /* Threshold for HeavyKeeper noise pruning */

  shk_t *tag_popularity_sketch; /* Sliding HeavyKeeper for tag popularity */
  pthread_mutex_t shk_mutex; /* Mutex for sliding HeavyKeeper sketch updates */
} vub_ctx_t;

/* Query Result with detailed matching location */
typedef struct {
  char *id;
  float score;

  /* Surfaced Location details */
  float start_time;
  float end_time;
  int start_offset;
  int end_offset;
  int start_line;
  int start_col;
  int end_line;
  int end_col;
  uint8_t *metadata;
  int metadata_size;
} vub_query_result_t;

void vub_query_result_free(vub_query_result_t *result);
void vub_query_results_free(vub_query_result_t *results, int count);

/* Core functions */
vub_ctx_t *vub_init(const vub_config_t *config);
int vub_count(vub_ctx_t *ctx);
vub_metric_t vub_metric(vub_ctx_t *ctx);
int vub_insert_segments(vub_ctx_t *ctx, const char *id,
                        const vub_segment_t *segments, int segment_count,
                        const uint8_t *metadata, int metadata_size);
int vub_append_segment(vub_ctx_t *ctx, const char *id,
                       const vub_segment_t *segment);
int vub_delete(vub_ctx_t *ctx, const char *id);
int vub_begin_bulk_load(vub_ctx_t *ctx);
int vub_end_bulk_load(vub_ctx_t *ctx);
int vub_compact_index(vub_ctx_t *ctx);
vub_entry_t *vub_find(vub_ctx_t *ctx, const char *id);
int vub_query(vub_ctx_t *ctx, const float *query_vector, const char *filter_tag,
              int top_k, vub_query_result_t *results);
int vub_query_exact(vub_ctx_t *ctx, const float *query_vector,
                    const char *filter_tag, int top_k,
                    vub_query_result_t *results);
int vub_query_approx(vub_ctx_t *ctx, const float *query_vector,
                     const char *filter_tag, int top_k, int candidate_limit,
                     vub_query_result_t *results);
int vub_query_recent(vub_ctx_t *ctx, const float *query_vector,
                     const char *filter_tag, int top_k,
                     float early_term_threshold, vub_query_result_t *results);
int vub_query_sliced_lsh(vub_ctx_t *ctx, const float *query_vector,
                         const char *filter_tag, int top_k,
                         int min_matching_slices, vub_query_result_t *results);
int vub_query_pooled_coarse(vub_ctx_t *ctx, const float *query_vector,
                            const char *filter_tag, int top_k, int pool_factor,
                            vub_query_result_t *results);
int vub_query_hnsw(vub_ctx_t *ctx, const float *query_vector,
                   const char *filter_tag, int top_k,
                   vub_query_result_t *results);
int vub_query_hnsw_ef(vub_ctx_t *ctx, const float *query_vector,
                      const char *filter_tag, int top_k, int ef_search,
                      vub_query_result_t *results);
int vub_query_sq8(vub_ctx_t *ctx, const float *query_vector,
                  const char *filter_tag, int top_k,
                  vub_query_result_t *results);
int vub_query_hybrid_rrf(vub_ctx_t *ctx, const float *query_vector,
                         const char *filter_tag, int top_k,
                         vub_query_result_t *results);
int vub_query_range(vub_ctx_t *ctx, const float *query_vector, float start_time,
                    float end_time, const char *filter_tag, int top_k,
                    vub_query_result_t *results);

typedef struct {
  double sum;
  double average;
  double min;
} vub_scoring_stats_t;

int vub_analyze_scoring_range(vub_ctx_t *ctx, int low_idx, int high_idx,
                              vub_scoring_stats_t *stats);

size_t vub_get_tags_common_prefix(vub_ctx_t *ctx, char *out_prefix,
                                  size_t max_len);

double vub_query_max_subarray(vub_ctx_t *ctx, int low_idx, int high_idx);

uint64_t vub_get_tags_sequence_hash(vub_ctx_t *ctx);

uint32_t vub_hk_update(vub_ctx_t *ctx, uint32_t item);
uint32_t vub_hk_estimate(vub_ctx_t *ctx, uint32_t item);

int vub_get_popular_tags(vub_ctx_t *ctx, char (*out_tags)[160],
                         uint32_t *out_counts, int max_k);

int vub_save(vub_ctx_t *ctx, const char *filepath);
int vub_load(vub_ctx_t *ctx, const char *filepath);
void vub_destroy(vub_ctx_t *ctx);

/* Sparse Time-Series Sequence functions */
int vub_insert_sequence(vub_ctx_t *ctx, const char *id,
                        const vub_seq_event_t *events, int event_count);
int vub_match_sequence(vub_ctx_t *ctx, const vub_seq_event_t *query_events,
                       int query_event_count, float time_bin_width, int top_k,
                       vub_query_result_t *results);

#endif /* VUB_ENGINE_H */
