#include "vub_engine.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ENTRY_COUNT 256
#define DIMENSION 32
#define QUERY_COUNT 64

static float random_float(unsigned int *state) {
  *state = *state * 1664525U + 1013904223U;
  return (float)(*state >> 8) / 16777216.0f * 2.0f - 1.0f;
}

static void make_unit_vector(float *vector, unsigned int *state) {
  float norm_squared = 0.0f;
  int d;
  for (d = 0; d < DIMENSION; d++) {
    vector[d] = random_float(state);
    norm_squared += vector[d] * vector[d];
  }
  float inverse_norm = 1.0f / sqrtf(norm_squared);
  for (d = 0; d < DIMENSION; d++) {
    vector[d] *= inverse_norm;
  }
}

static int result_number(const char *id) {
  int value = -1;
  return id && sscanf(id, "doc_%d", &value) == 1 ? value : -1;
}

static int metric_hnsw_ok(vub_metric_t metric, const float *query,
                          const char *expected) {
  vub_config_t config = {.dimension = 2,
                         .max_entries = 3,
                         .metric = metric,
                         .hnsw_m = 2,
                         .hnsw_ef_construction = 8,
                         .hnsw_ef_search = 8,
                         .hnsw_delta_limit = 2};
  vub_ctx_t *ctx = vub_init(&config);
  if (!ctx) {
    return 0;
  }
  float vectors[3][2] = {{1.0f, 0.0f}, {0.0f, 1.0f}, {-1.0f, 0.0f}};
  const char *ids[3] = {"positive", "vertical", "negative"};
  int okay = 1;
  int i;
  for (i = 0; i < 3; i++) {
    vub_segment_t segment = {.vector = vectors[i], .boost = 1.0f};
    okay &= vub_insert_segments(ctx, ids[i], &segment, 1, NULL, 0) == 0;
  }
  okay &= vub_compact_index(ctx) == 0;
  vub_query_result_t result = {0};
  int count = vub_query_hnsw(ctx, query, NULL, 1, &result);
  okay &= count == 1 && result.id && strcmp(result.id, expected) == 0;
  vub_query_results_free(&result, count);
  vub_destroy(ctx);
  return okay;
}

static int bulk_load_status(void) {
  vub_config_t config = {.dimension = 2,
                         .max_entries = 2,
                         .metric = VUB_METRIC_COSINE,
                         .hnsw_m = 2,
                         .hnsw_ef_construction = 8,
                         .hnsw_ef_search = 8,
                         .hnsw_delta_limit = 2};
  vub_ctx_t *ctx = vub_init(&config);
  if (!ctx) {
    return 0;
  }
  float vector[2] = {1.0f, 0.0f};
  vub_segment_t segment = {.vector = vector, .boost = 1.0f};
  int status = 0;
  if (vub_begin_bulk_load(ctx) == 0 &&
      vub_insert_segments(ctx, "bulk", &segment, 1, NULL, 0) == 0 &&
      vub_count(ctx) == 0) {
    status |= 1;
  }
  if (vub_end_bulk_load(ctx) == 0 && vub_count(ctx) == 1) {
    vub_query_result_t result = {0};
    int count = vub_query_hnsw(ctx, vector, NULL, 1, &result);
    if (count == 1 && result.id && strcmp(result.id, "bulk") == 0) {
      status |= 2;
    }
    vub_query_results_free(&result, count);
  }
  vub_destroy(ctx);
  return status;
}

static int delta_accounting_ok(void) {
  vub_config_t config = {.dimension = 2,
                         .max_entries = 8,
                         .metric = VUB_METRIC_COSINE,
                         .hnsw_delta_limit = 100};
  vub_ctx_t *ctx = vub_init(&config);
  if (!ctx) {
    return 0;
  }
  float v0[2] = {1.0f, 0.0f};
  float v1[2] = {0.0f, 1.0f};
  vub_segment_t two[2] = {{.vector = v0, .boost = 1.0f},
                          {.vector = v1, .boost = 1.0f}};
  vub_segment_t one = {.vector = v0, .boost = 1.0f};
  int okay = vub_insert_segments(ctx, "multi", two, 2, NULL, 0) == 0 &&
             vub_pending_hnsw_nodes(ctx) == 2;
  okay &= vub_append_segment(ctx, "multi", &one) == 0 &&
          vub_pending_hnsw_nodes(ctx) == 3;
  okay &= vub_insert_segments(ctx, "multi", &one, 1, NULL, 0) == 1 &&
          vub_pending_hnsw_nodes(ctx) == 1;
  okay &= vub_compact_index(ctx) == 0 && vub_pending_hnsw_nodes(ctx) == 0;
  okay &= vub_append_segment(ctx, "multi", &one) == 0 &&
          vub_pending_hnsw_nodes(ctx) == 2;
  okay &= vub_delete(ctx, "multi") == 0 && vub_pending_hnsw_nodes(ctx) == 0;
  vub_destroy(ctx);
  return okay;
}

int main(void) {
  int failures = 0;
  printf("1..16\n");

  vub_config_t invalid = {.dimension = DIMENSION,
                          .max_entries = ENTRY_COUNT,
                          .metric = VUB_METRIC_COSINE,
                          .hnsw_m = 65};
  vub_ctx_t *invalid_ctx = vub_init(&invalid);
  printf("%s 1 - rejects an HNSW degree above the supported bound\n",
         invalid_ctx ? "not ok" : "ok");
  failures += invalid_ctx != NULL;
  vub_destroy(invalid_ctx);

  invalid.hnsw_m = 16;
  invalid.hnsw_delta_limit = 1048577;
  invalid_ctx = vub_init(&invalid);
  printf("%s 2 - rejects an oversized HNSW delta\n",
         invalid_ctx ? "not ok" : "ok");
  failures += invalid_ctx != NULL;
  vub_destroy(invalid_ctx);

  vub_config_t config = {.dimension = DIMENSION,
                         .max_entries = ENTRY_COUNT + 2,
                         .metric = VUB_METRIC_COSINE,
                         .hnsw_m = 16,
                         .hnsw_ef_construction = 100,
                         .hnsw_ef_search = 64,
                         .hnsw_delta_limit = 64};
  vub_ctx_t *ctx = vub_init(&config);
  printf("%s 3 - initializes configurable HNSW parameters\n",
         ctx ? "ok" : "not ok");
  if (!ctx) {
    return 1;
  }
  int init_state_ok = vub_metric(ctx) == VUB_METRIC_COSINE &&
                      vub_count(ctx) == 0 && vub_pending_hnsw_nodes(ctx) == 0;
  printf("%s 4 - reports initial metric and zero pending HNSW nodes\n",
         init_state_ok ? "ok" : "not ok");
  failures += !init_state_ok;

  float *vectors = malloc((size_t)ENTRY_COUNT * DIMENSION * sizeof(*vectors));
  unsigned int seed = 0xA11CEU;
  int inserted = 1;
  int i;
  for (i = 0; vectors && i < ENTRY_COUNT; i++) {
    float *vector = vectors + (size_t)i * DIMENSION;
    make_unit_vector(vector, &seed);
    vub_segment_t segment = {.vector = vector,
                             .start_time = (float)i,
                             .end_time = (float)i + 1.0f,
                             .boost = 1.0f};
    char id[32];
    snprintf(id, sizeof(id), "doc_%d", i);
    if (vub_insert_segments(ctx, id, &segment, 1, NULL, 0) != 0) {
      inserted = 0;
      break;
    }
  }
  printf("%s 5 - builds the deterministic search fixture\n",
         vectors && inserted ? "ok" : "not ok");
  failures += !(vectors && inserted);

  int exact_hits = 0;
  int alias_hits = 0;
  int hnsw_hits = 0;
  for (i = 0; vectors && i < QUERY_COUNT; i++) {
    int expected = (i * 37) % ENTRY_COUNT;
    float *query = vectors + (size_t)expected * DIMENSION;
    vub_query_result_t result = {0};
    int count = vub_query_exact(ctx, query, NULL, 1, &result);
    exact_hits += count == 1 && result_number(result.id) == expected;
    vub_query_results_free(&result, count);

    memset(&result, 0, sizeof(result));
    count = vub_query(ctx, query, NULL, 1, &result);
    alias_hits += count == 1 && result_number(result.id) == expected;
    vub_query_results_free(&result, count);

    memset(&result, 0, sizeof(result));
    count = vub_query_hnsw(ctx, query, NULL, 1, &result);
    hnsw_hits += count == 1 && result_number(result.id) == expected;
    vub_query_results_free(&result, count);
  }
  printf("%s 6 - exact API returns exhaustive top-1 results\n",
         exact_hits == QUERY_COUNT ? "ok" : "not ok");
  failures += exact_hits != QUERY_COUNT;
  printf("%s 7 - legacy query API aliases the exact contract\n",
         alias_hits == QUERY_COUNT ? "ok" : "not ok");
  failures += alias_hits != QUERY_COUNT;
  int acct_ok = delta_accounting_ok();
  printf("%s 8 - pending HNSW node count stays exact across mutations\n",
         acct_ok ? "ok" : "not ok");
  failures += !acct_ok;
  printf("%s 9 - HNSW meets the recall regression floor (%d/%d)\n",
         hnsw_hits >= QUERY_COUNT * 9 / 10 ? "ok" : "not ok", hnsw_hits,
         QUERY_COUNT);
  failures += hnsw_hits < QUERY_COUNT * 9 / 10;

  float delta_vector[DIMENSION];
  make_unit_vector(delta_vector, &seed);
  vub_segment_t delta_segment = {.vector = delta_vector,
                                 .start_time = 0.0f,
                                 .end_time = 1.0f,
                                 .boost = 1.0f};
  strcpy(delta_segment.tag, "delta");
  int delta_inserted =
      vub_insert_segments(ctx, "doc_256", &delta_segment, 1, NULL, 0);
  vub_query_result_t delta_result = {0};
  int delta_count = vub_query_hnsw(ctx, delta_vector, NULL, 1, &delta_result);
  int ok10 = delta_inserted == 0 && delta_count == 1 &&
             result_number(delta_result.id) == 256;
  printf("%s 10 - HNSW merges the exact active delta\n",
         ok10 ? "ok" : "not ok");
  failures += !ok10;
  vub_query_results_free(&delta_result, delta_count);

  int compacted = vub_compact_index(ctx);
  memset(&delta_result, 0, sizeof(delta_result));
  delta_count = vub_query_hnsw(ctx, delta_vector, "delta", 1, &delta_result);
  int ok11 = compacted == 0 && delta_count == 1 &&
             result_number(delta_result.id) == 256;
  printf("%s 11 - compaction publishes adaptive filtered base postings\n",
         ok11 ? "ok" : "not ok");
  failures += !ok11;
  vub_query_results_free(&delta_result, delta_count);

  float replacement[DIMENSION];
  memcpy(replacement, vectors, sizeof(replacement));
  vub_segment_t replacement_segment = {.vector = replacement,
                                       .start_time = 0.0f,
                                       .end_time = 1.0f,
                                       .boost = 1.0f};
  int replaced =
      vub_insert_segments(ctx, "doc_0", &replacement_segment, 1, NULL, 0);
  vub_query_result_t after_publish = {0};
  int after_count = vub_query_hnsw(ctx, replacement, NULL, 1, &after_publish);
  int ok12 =
      replaced == 1 && after_count == 1 && result_number(after_publish.id) == 0;
  printf("%s 12 - HNSW remains valid after immutable-view replacement\n",
         ok12 ? "ok" : "not ok");
  failures += !ok12;
  vub_query_results_free(&after_publish, after_count);

  const float positive_query[2] = {1.0f, 0.0f};
  const float negative_query[2] = {-1.0f, 0.0f};
  int ok13 = metric_hnsw_ok(VUB_METRIC_DOT_PRODUCT, positive_query, "positive");
  printf("%s 13 - dot-product HNSW heap ordering is correct\n",
         ok13 ? "ok" : "not ok");
  failures += !ok13;
  int ok14 = metric_hnsw_ok(VUB_METRIC_EUCLIDEAN, negative_query, "negative");
  printf("%s 14 - Euclidean HNSW heap ordering is correct\n",
         ok14 ? "ok" : "not ok");
  failures += !ok14;
  int bulk_status = bulk_load_status();
  printf("%s 15 - bulk inserts remain private before publication\n",
         (bulk_status & 1) != 0 ? "ok" : "not ok");
  failures += (bulk_status & 1) == 0;
  printf("%s 16 - ending a bulk load publishes one searchable base\n",
         (bulk_status & 2) != 0 ? "ok" : "not ok");
  failures += (bulk_status & 2) == 0;

  free(vectors);
  vub_destroy(ctx);
  return failures != 0;
}
