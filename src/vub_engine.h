#ifndef VUB_ENGINE_H
#define VUB_ENGINE_H

#include "hk.h"
#include "shk.h"
#include "vub_arena.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* supported similarity metrics */
typedef enum {
  VUB_METRIC_COSINE = 0,
  VUB_METRIC_EUCLIDEAN,
  VUB_METRIC_DOT_PRODUCT
} vub_metric_t;

/* database configuration */
typedef struct {
  int dimension;
  int max_entries;
  vub_metric_t metric;
  int max_hash_frequency;   /* threshold for heavykeeper noise pruning */
  int hnsw_m;               /* connections per HNSW layer; 0 selects 16 */
  int hnsw_ef_construction; /* build beam width; 0 selects 100 */
  int hnsw_ef_search;       /* query beam width; 0 selects 64 */
  int hnsw_delta_limit;     /* exact delta before compaction; 0 selects 4096 */
} vub_config_t;

/* database segment within a document */
typedef struct {
  float *vector;
  uint8_t *quantized_vector; /* SQ8 quantized representation */
  uint32_t coarse_sig;       /* coarse LSH bit-signature */
  double vector_norm;        /* cached L2 norm for cosine search */
  double quantized_norm;     /* cached L2 norm of dequantized SQ8 values */

  /* location metadata */
  float start_time; /* timestamp in seconds */
  float end_time;
  int start_offset; /* text char/byte offsets */
  int end_offset;
  int start_line; /* structured code line/cols */
  int start_col;
  int end_line;
  int end_col;
  float boost;  /* segment relevance weight boost */
  char tag[32]; /* field tag identifier (e.g. "title", "body") */
} vub_segment_t;

/* sparse sequence event */
typedef struct {
  uint32_t feature_hash;
  float timestamp;
} vub_seq_event_t;

/* database entry representing a document */
typedef struct vub_entry {
  char *id;

  /* dense segmented representations */
  int segment_count;
  vub_segment_t *segments;

  /* sparse time-series sequence representation */
  int event_count;
  vub_seq_event_t *events;

  /* user-defined metadata payload */
  uint8_t *metadata;
  int metadata_size;

  /* 1 when indexed at its current entry_idx in hnsw_index */
  int in_hnsw;
} vub_entry_t;

struct vub_hnsw_index;
struct vub_inv_snapshot;
struct vub_id_slot;

/* database context (concurrent reads; writes require exclusion from readers) */
typedef struct vub_ctx {
  int dimension;
  int max_entries;
  int current_count;
  int published_count;
  vub_metric_t metric;
  vub_entry_t **entries;
  vub_arena_t *arena;

  /* open-addressed hash table mapping id -> entry_idx */
  struct vub_id_slot *id_table;
  size_t id_table_capacity;
  size_t id_table_tombstones;

  int bulk_loading;
  struct vub_ctx *read_snapshot; /* published view during a bulk transaction */
  struct vub_ctx *read_owner;    /* owner of shared read-side statistics */
  int staging_indexes; /* internal: build without changing live flags */
  struct vub_hnsw_index *hnsw_index;
  struct vub_inv_snapshot *inv_snapshot;

  float **projection_vectors;

  /* HNSW configuration and delta tracking */
  int hnsw_m;
  int hnsw_ef_construction;
  int hnsw_ef_search;
  int hnsw_delta_limit;
  int hnsw_delta_nodes;
  int *hnsw_delta_entries;
  uint8_t *hnsw_delta_queued;
  int hnsw_delta_entry_count;

  hk_t hk_sketch;         /* heavykeeper table for frequency estimation */
  int max_hash_frequency; /* threshold for heavykeeper noise pruning */

  shk_t *tag_popularity_sketch; /* sliding heavykeeper for tag popularity */
  uint32_t shk_busy;            /* atomic trylock for lock-free reader tags */
} vub_ctx_t;

/* query result with detailed matching location */
typedef struct {
  char *id;
  float score;

  /* surfaced location details */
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

/* core functions */
vub_ctx_t *vub_init(const vub_config_t *config);
int vub_count(vub_ctx_t *ctx);
vub_metric_t vub_metric(vub_ctx_t *ctx);
int vub_insert_segments(vub_ctx_t *ctx, const char *id,
                        const vub_segment_t *segments, int segment_count,
                        const uint8_t *metadata, int metadata_size);
int vub_append_segment(vub_ctx_t *ctx, const char *id,
                       const vub_segment_t *segment);
int vub_delete(vub_ctx_t *ctx, const char *id);
/* reads and saves retain the pre-batch view until end succeeds; failed end
 * leaves the batch open for retry and vub_load rejects an open batch */
int vub_begin_bulk_load(vub_ctx_t *ctx);
int vub_end_bulk_load(vub_ctx_t *ctx);
int vub_compact_index(vub_ctx_t *ctx);
/* borrowed, read-only entry; invalidated by load/destroy */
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
int vub_query_hnsw(vub_ctx_t *ctx, const float *query_vector,
                   const char *filter_tag, int top_k,
                   vub_query_result_t *results);
int vub_query_hnsw_ef(vub_ctx_t *ctx, const float *query_vector,
                      const char *filter_tag, int top_k, int ef_search,
                      vub_query_result_t *results);
int vub_query_sq8(vub_ctx_t *ctx, const float *query_vector,
                  const char *filter_tag, int top_k,
                  vub_query_result_t *results);
int vub_query_range(vub_ctx_t *ctx, const float *query_vector, float start_time,
                    float end_time, const char *filter_tag, int top_k,
                    vub_query_result_t *results);

uint32_t vub_hk_update(vub_ctx_t *ctx, uint32_t item);
uint32_t vub_hk_estimate(vub_ctx_t *ctx, uint32_t item);

int vub_get_popular_tags(vub_ctx_t *ctx, char (*out_tags)[160],
                         uint32_t *out_counts, int max_k);

int vub_save(vub_ctx_t *ctx, const char *filepath);
int vub_load(vub_ctx_t *ctx, const char *filepath);
void vub_destroy(vub_ctx_t *ctx);

/* sparse time-series sequence functions */
int vub_insert_sequence(vub_ctx_t *ctx, const char *id,
                        const vub_seq_event_t *events, int event_count);
int vub_match_sequence(vub_ctx_t *ctx, const vub_seq_event_t *query_events,
                       int query_event_count, float time_bin_width, int top_k,
                       vub_query_result_t *results);

#endif /* VUB_ENGINE_H */
