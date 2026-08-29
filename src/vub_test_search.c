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

int main(void) {
  printf("1..9\n");

  vub_config_t invalid = {.dimension = DIMENSION,
                          .max_entries = ENTRY_COUNT,
                          .metric = VUB_METRIC_COSINE,
                          .hnsw_m = 65};
  vub_ctx_t *invalid_ctx = vub_init(&invalid);
  printf("%s 1 - rejects an HNSW degree above the supported bound\n",
         invalid_ctx ? "not ok" : "ok");
  vub_destroy(invalid_ctx);

  vub_config_t config = {.dimension = DIMENSION,
                         .max_entries = ENTRY_COUNT + 1,
                         .metric = VUB_METRIC_COSINE,
                         .hnsw_m = 16,
                         .hnsw_ef_construction = 100,
                         .hnsw_ef_search = 64};
  vub_ctx_t *ctx = vub_init(&config);
  printf("%s 2 - initializes configurable HNSW parameters\n",
         ctx ? "ok" : "not ok");
  if (!ctx) {
    return 1;
  }
  printf("%s 3 - retains configured HNSW parameters\n",
         ctx->hnsw_m == 16 && ctx->hnsw_ef_construction == 100 &&
                 ctx->hnsw_ef_search == 64
             ? "ok"
             : "not ok");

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
  printf("%s 4 - builds the deterministic search fixture\n",
         vectors && inserted ? "ok" : "not ok");

  int exact_hits = 0;
  int alias_hits = 0;
  int hnsw_hits = 0;
  int approx_successes = 0;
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
    count = vub_query_approx(ctx, query, NULL, 1, 32, &result);
    approx_successes += count == 1;
    vub_query_results_free(&result, count);

    memset(&result, 0, sizeof(result));
    count = vub_query_hnsw(ctx, query, NULL, 1, &result);
    hnsw_hits += count == 1 && result_number(result.id) == expected;
    vub_query_results_free(&result, count);
  }
  printf("%s 5 - exact API returns exhaustive top-1 results\n",
         exact_hits == QUERY_COUNT ? "ok" : "not ok");
  printf("%s 6 - legacy query API aliases the exact contract\n",
         alias_hits == QUERY_COUNT ? "ok" : "not ok");
  printf("%s 7 - approximate API accepts an explicit candidate budget\n",
         approx_successes == QUERY_COUNT ? "ok" : "not ok");
  printf("%s 8 - HNSW meets the recall regression floor (%d/%d)\n",
         hnsw_hits >= QUERY_COUNT * 9 / 10 ? "ok" : "not ok", hnsw_hits,
         QUERY_COUNT);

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
  printf("%s 9 - HNSW remains valid after immutable-view replacement\n",
         replaced == 1 && after_count == 1 &&
                 result_number(after_publish.id) == 0
             ? "ok"
             : "not ok");
  vub_query_results_free(&after_publish, after_count);

  free(vectors);
  vub_destroy(ctx);
  return 0;
}
