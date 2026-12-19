#ifndef VUB_ENGINE_H
#define VUB_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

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
  int max_hash_frequency;   /* max sequence hash postings; 0 disables limit */
  int hnsw_m;               /* connections per HNSW layer; 0 selects 16 */
  int hnsw_ef_construction; /* build beam width; 0 selects 100 */
  int hnsw_ef_search;       /* query beam width; 0 selects 64 */
  int hnsw_delta_limit;     /* exact delta before compaction; 0 selects 4096 */
} vub_config_t;

/* database segment within a document */
typedef struct {
  float *vector;
  int8_t *quantized_vector; /* symmetric SQ8 quantized representation */
  double quant_scale;       /* per-segment absmax/127 SQ8 scale */
  double vector_norm;       /* cached L2 norm for cosine search */
  double quantized_norm;    /* cached L2 norm of dequantized SQ8 values */

  /* location metadata */
  float start_time;
  float end_time;
  int start_offset;
  int end_offset;
  int start_line;
  int start_col;
  int end_line;
  int end_col;
  float boost;  /* positive relevance weight; 0.0 defaults to 1.0 */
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

  /* 1 when indexed at its current slot in hnsw_index */
  int in_hnsw;
} vub_entry_t;

/* opaque database context (concurrent reads; writes require exclusion) */
typedef struct vub_ctx vub_ctx_t;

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

/* core lifecycle and inspection functions */
vub_ctx_t *vub_init(const vub_config_t *config);
void vub_destroy(vub_ctx_t *ctx);
int vub_count(vub_ctx_t *ctx);
vub_metric_t vub_metric(vub_ctx_t *ctx);
int vub_pending_hnsw_nodes(vub_ctx_t *ctx);
/* borrowed, read-only entry; invalidated by load/destroy */
vub_entry_t *vub_find(vub_ctx_t *ctx, const char *id);

/* mutation and index management functions */
int vub_insert_segments(vub_ctx_t *ctx, const char *id,
                        const vub_segment_t *segments, int segment_count,
                        const uint8_t *metadata, int metadata_size);
int vub_append_segment(vub_ctx_t *ctx, const char *id,
                       const vub_segment_t *segment);
int vub_delete(vub_ctx_t *ctx, const char *id);
/* reads and saves retain the pre-batch view until end succeeds */
int vub_begin_bulk_load(vub_ctx_t *ctx);
int vub_end_bulk_load(vub_ctx_t *ctx);
int vub_compact_index(vub_ctx_t *ctx);

/* vector search functions */
int vub_query(vub_ctx_t *ctx, const float *query_vector, const char *filter_tag,
              int top_k, vub_query_result_t *results);
int vub_query_exact(vub_ctx_t *ctx, const float *query_vector,
                    const char *filter_tag, int top_k,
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

/* On-disk format signature. Older versions require rebuilding from source. */
#define VUB_FILE_MAGIC_PREFIX "VUB"
#define VUB_FILE_MAGIC VUB_FILE_MAGIC_PREFIX "3"

/* persistence functions */
int vub_save(vub_ctx_t *ctx, const char *filepath);
int vub_load(vub_ctx_t *ctx, const char *filepath);

/* sparse time-series sequence functions */
int vub_insert_sequence(vub_ctx_t *ctx, const char *id,
                        const vub_seq_event_t *events, int event_count);
/* returns -1 on invalid args or alignments outside int64_t/float range */
int vub_match_sequence(vub_ctx_t *ctx, const vub_seq_event_t *query_events,
                       int query_event_count, float time_bin_width, int top_k,
                       vub_query_result_t *results);

#ifdef __cplusplus
}
#endif

#endif /* VUB_ENGINE_H */
