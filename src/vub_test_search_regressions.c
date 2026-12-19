#include "vub_engine.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int test_number;
static int failures;

static void check(int okay, const char *description) {
  printf("%s %d - %s\n", okay ? "ok" : "not ok", ++test_number, description);
  failures += !okay;
}

static int insert(vub_ctx_t *ctx, const char *id, float *vector,
                  const char *tag, int offset) {
  vub_segment_t segment = {
      .vector = vector, .boost = 1.0f, .start_offset = offset};
  if (tag) {
    snprintf(segment.tag, sizeof(segment.tag), "%s", tag);
  }
  return vub_insert_segments(ctx, id, &segment, 1, NULL, 0) >= 0;
}

/* a rare vector must remain reachable after its proximity links have been
 * crowded out by many duplicate vectors; ask for top-1 first so an exhaustive
 * fallback for a deficient result count cannot hide disconnected graph nodes */
static int orphan_case(vub_metric_t metric) {
  vub_config_t config = {.dimension = 2, .max_entries = 100, .metric = metric};
  vub_ctx_t *ctx = vub_init(&config);
  if (!ctx) {
    return 0;
  }
  int okay = vub_begin_bulk_load(ctx) == 0;
  int i;
  for (i = 0; i < 100; i++) {
    char id[32];
    float vector[2] = {i == 0 ? 0.1f : 1.0f, 0.0f};
    if (metric == VUB_METRIC_COSINE) {
      vector[0] = i == 0 ? 1.0f : 0.0f;
      vector[1] = i == 0 ? 0.0f : 1.0f;
    }
    snprintf(id, sizeof(id), "doc_%d", i);
    okay &= insert(ctx, id, vector, NULL, 0);
  }
  okay &= vub_end_bulk_load(ctx) == 0;
  float query[2] = {metric == VUB_METRIC_COSINE      ? 1.0f
                    : metric == VUB_METRIC_EUCLIDEAN ? 0.1f
                                                     : -1.0f,
                    0.0f};
  float expected = metric == VUB_METRIC_COSINE      ? 1.0f
                   : metric == VUB_METRIC_EUCLIDEAN ? 0.0f
                                                    : -0.1f;
  vub_query_result_t results[100];
  int count = vub_query_hnsw_ef(ctx, query, NULL, 1, 100, results);
  int status = okay && count == 1 && strcmp(results[0].id, "doc_0") == 0 &&
                       fabsf(results[0].score - expected) < 0.00001f
                   ? 1
                   : 0;
  vub_query_results_free(results, count);

  count = vub_query_hnsw_ef(ctx, query, NULL, 100, 100, results);
  unsigned char seen[100] = {0};
  int complete = okay && count == 100;
  for (i = 0; i < count; i++) {
    int id = -1;
    if (sscanf(results[i].id, "doc_%d", &id) != 1 || id < 0 || id >= 100 ||
        seen[id]) {
      complete = 0;
    } else {
      seen[id] = 1;
    }
  }
  status |= complete ? 2 : 0;
  vub_query_results_free(results, count);
  vub_destroy(ctx);
  return status;
}

static int deleted_candidates_case(void) {
  vub_config_t config = {
      .dimension = 2, .max_entries = 100, .metric = VUB_METRIC_EUCLIDEAN};
  vub_ctx_t *ctx = vub_init(&config);
  if (!ctx) {
    return 0;
  }
  int okay = vub_begin_bulk_load(ctx) == 0;
  int i;
  for (i = 0; i < 100; i++) {
    char id[32];
    float vector[2] = {(float)i, 0.0f};
    snprintf(id, sizeof(id), "doc_%d", i);
    okay &= insert(ctx, id, vector, NULL, 0);
  }
  okay &= vub_end_bulk_load(ctx) == 0;
  for (i = 99; i >= 20; i--) {
    char id[32];
    snprintf(id, sizeof(id), "doc_%d", i);
    okay &= vub_delete(ctx, id) == 0;
  }
  float query[2] = {100.0f, 0.0f};
  vub_query_result_t results[25];
  int count = vub_query_hnsw(ctx, query, NULL, 1, results);
  int status = okay && count == 1 && strcmp(results[0].id, "doc_19") == 0 &&
                       results[0].score == 81.0f
                   ? 1
                   : 0;
  vub_query_results_free(results, count);
  count = vub_query_hnsw(ctx, query, NULL, 25, results);
  int complete = okay && count == 20;
  for (i = 0; i < count; i++) {
    char expected[32];
    snprintf(expected, sizeof(expected), "doc_%d", 19 - i);
    complete &= strcmp(results[i].id, expected) == 0;
  }
  status |= complete ? 2 : 0;
  vub_query_results_free(results, count);
  vub_destroy(ctx);
  return status;
}

static int filtered_candidates_case(void) {
  vub_config_t config = {
      .dimension = 2, .max_entries = 1000, .metric = VUB_METRIC_EUCLIDEAN};
  vub_ctx_t *ctx = vub_init(&config);
  if (!ctx) {
    return 0;
  }
  int okay = vub_begin_bulk_load(ctx) == 0;
  int i;
  for (i = 0; i < 1000; i++) {
    char id[32];
    float vector[2] = {(float)i, 0.0f};
    snprintf(id, sizeof(id), "doc_%d", i);
    okay &= insert(ctx, id, vector, i < 600 ? "wanted" : "other", 0);
  }
  okay &= vub_end_bulk_load(ctx) == 0;
  float query[2] = {1000.0f, 0.0f};
  vub_query_result_t results[5];
  int count = vub_query_hnsw(ctx, query, "wanted", 5, results);
  int complete = okay && count == 5;
  for (i = 0; i < count; i++) {
    char expected[32];
    snprintf(expected, sizeof(expected), "doc_%d", 599 - i);
    complete &= strcmp(results[i].id, expected) == 0;
  }
  vub_query_results_free(results, count);
  vub_destroy(ctx);
  return complete;
}

/* exercise heuristic reverse-link shrinking across an asymmetric hub */
static int reverse_link_diversity_case(void) {
  vub_config_t config = {.dimension = 2,
                         .max_entries = 48,
                         .metric = VUB_METRIC_EUCLIDEAN,
                         .hnsw_m = 3,
                         .hnsw_ef_construction = 24,
                         .hnsw_ef_search = 12};
  vub_ctx_t *ctx = vub_init(&config);
  if (!ctx) {
    return 0;
  }
  int okay = vub_begin_bulk_load(ctx) == 0;
  float hub[2] = {0.0f, 0.0f};
  float bridge[2] = {-10.0f, 0.0f};
  float remote[2] = {-20.0f, 0.0f};
  okay &= insert(ctx, "hub", hub, NULL, 0);
  okay &= insert(ctx, "bridge", bridge, NULL, 0);
  okay &= insert(ctx, "remote", remote, NULL, 0);
  int i;
  for (i = 0; i < 32; i++) {
    char id[32];
    float crowd[2] = {0.05f + 0.001f * (float)i, 0.0f};
    snprintf(id, sizeof(id), "crowd_%d", i);
    okay &= insert(ctx, id, crowd, NULL, 0);
  }
  okay &= vub_end_bulk_load(ctx) == 0;
  vub_query_result_t res = {0};
  int count = vub_query_hnsw_ef(ctx, remote, NULL, 1, 10, &res);
  okay &= count == 1 && res.id && strcmp(res.id, "remote") == 0 &&
          fabsf(res.score) < 1e-5f;
  vub_query_results_free(&res, count);
  vub_destroy(ctx);
  return okay;
}

static int same_live_segments(vub_ctx_t *ctx, const float *query) {
  vub_query_result_t exact[64], graph[64];
  int exact_count = vub_query_exact(ctx, query, NULL, 64, exact);
  int graph_count = vub_query_hnsw_ef(ctx, query, NULL, 64, 64, graph);
  int okay = exact_count == 32 && graph_count == exact_count;
  unsigned char seen[64] = {0};
  int i, j;
  for (i = 0; i < graph_count; i++) {
    for (j = 0; j < exact_count; j++) {
      if (strcmp(graph[i].id, exact[j].id) == 0 &&
          graph[i].start_offset == exact[j].start_offset) {
        break;
      }
    }
    if (j == exact_count || seen[j]) {
      okay = 0;
    } else {
      seen[j] = 1;
      okay &= fabsf(graph[i].score - exact[j].score) < 0.00001f;
    }
  }
  vub_query_results_free(exact, exact_count);
  vub_query_results_free(graph, graph_count);
  return okay;
}

static int mutation_case(vub_metric_t metric) {
  vub_config_t config = {.dimension = 2, .max_entries = 64, .metric = metric};
  vub_ctx_t *ctx = vub_init(&config);
  if (!ctx) {
    return 0;
  }
  int okay = vub_begin_bulk_load(ctx) == 0;
  int i;
  for (i = 0; i < 32; i++) {
    char id[32];
    float vector[2] = {(float)i / 32.0f, 1.0f - (float)i / 32.0f};
    snprintf(id, sizeof(id), "doc_%d", i);
    okay &= insert(ctx, id, vector, NULL, 0);
  }
  okay &= vub_end_bulk_load(ctx) == 0;
  okay &= vub_delete(ctx, "doc_3") == 0;
  float replacement[2] = {-0.25f, 0.75f};
  okay &= insert(ctx, "doc_7", replacement, NULL, 0);
  float appended[2] = {0.9f, -0.1f};
  vub_segment_t segment = {
      .vector = appended, .boost = 1.0f, .start_offset = 1};
  okay &= vub_append_segment(ctx, "doc_9", &segment) == 0;
  float added[2] = {0.3f, 0.4f};
  okay &= insert(ctx, "doc_new", added, NULL, 0);
  okay &= vub_delete(ctx, "doc_20") == 0;
  float query[2] = {0.2f, 0.8f};
  int status = okay && same_live_segments(ctx, query) ? 1 : 0;
  okay &= vub_compact_index(ctx) == 0;
  status |= okay && same_live_segments(ctx, query) ? 2 : 0;
  vub_destroy(ctx);
  return status;
}

static int dot_product_mips_case(void) {
  vub_config_t config = {.dimension = 2,
                         .max_entries = 48,
                         .metric = VUB_METRIC_DOT_PRODUCT,
                         .hnsw_m = 4,
                         .hnsw_ef_construction = 24,
                         .hnsw_ef_search = 12};
  vub_ctx_t *ctx = vub_init(&config);
  if (!ctx) {
    return 0;
  }
  int okay = vub_begin_bulk_load(ctx) == 0;
  float hub[2] = {100.0f, 0.0f};
  float target[2] = {10.0f, 100.0f};
  okay &= insert(ctx, "hub", hub, NULL, 0);
  okay &= insert(ctx, "target", target, NULL, 0);
  int i;
  for (i = 0; i < 32; i++) {
    char id[32];
    float v[2] = {5.0f + 0.1f * (float)i, 0.0f};
    snprintf(id, sizeof(id), "axis_%d", i);
    okay &= insert(ctx, id, v, NULL, 0);
  }
  okay &= vub_end_bulk_load(ctx) == 0;
  float query[2] = {0.0f, 1.0f};
  vub_query_result_t res = {0};
  int count = vub_query_hnsw_ef(ctx, query, NULL, 1, 8, &res);
  okay &= count == 1 && res.id && strcmp(res.id, "target") == 0 &&
          fabsf(res.score - 100.0f) < 1e-4f;
  vub_query_results_free(&res, count);
  vub_destroy(ctx);
  return okay;
}

static int dot_product_diversity_case(void) {
  vub_config_t config = {.dimension = 2,
                         .max_entries = 64,
                         .metric = VUB_METRIC_DOT_PRODUCT,
                         .hnsw_m = 4,
                         .hnsw_ef_construction = 24,
                         .hnsw_ef_search = 8};
  vub_ctx_t *ctx = vub_init(&config);
  if (!ctx) {
    return 0;
  }
  int okay = vub_begin_bulk_load(ctx) == 0;
  float target[2] = {5.0f, 100.0f};
  okay &= insert(ctx, "target", target, NULL, 0);
  int i;
  for (i = 0; i < 16; i++) {
    char id[32];
    float hub[2] = {100.0f + 0.01f * (float)i, 0.01f * (float)i};
    snprintf(id, sizeof(id), "hub_%d", i);
    okay &= insert(ctx, id, hub, NULL, 0);
  }
  for (i = 0; i < 16; i++) {
    char id[32];
    float anchor[2] = {1.0f + 0.05f * (float)i, 0.0f};
    snprintf(id, sizeof(id), "anchor_%d", i);
    okay &= insert(ctx, id, anchor, NULL, 0);
  }
  okay &= vub_end_bulk_load(ctx) == 0;
  float query[2] = {0.0f, 1.0f};
  vub_query_result_t res = {0};
  int count = vub_query_hnsw_ef(ctx, query, NULL, 1, 4, &res);
  okay &= count == 1 && res.id && strcmp(res.id, "target") == 0 &&
          fabsf(res.score - 100.0f) < 1e-4f;
  vub_query_results_free(&res, count);
  vub_destroy(ctx);
  return okay;
}

static int high_ef_filtered_case(void) {
  vub_config_t config = {.dimension = 2,
                         .max_entries = 1200,
                         .metric = VUB_METRIC_EUCLIDEAN,
                         .hnsw_m = 8,
                         .hnsw_ef_construction = 32,
                         .hnsw_ef_search = 64};
  vub_ctx_t *ctx = vub_init(&config);
  if (!ctx) {
    return 0;
  }
  int okay = vub_begin_bulk_load(ctx) == 0;
  int i;
  for (i = 0; i < 1200; i++) {
    char id[32];
    float vector[2] = {(float)i, 0.0f};
    snprintf(id, sizeof(id), "doc_%d", i);
    okay &= insert(ctx, id, vector, i < 10 ? "rare" : "common", 0);
  }
  okay &= vub_end_bulk_load(ctx) == 0;
  float query[2] = {0.0f, 0.0f};
  vub_query_result_t results[5] = {{0}};
  int count = vub_query_hnsw_ef(ctx, query, "common", 5, 1025, results);
  okay &= count == 5 && strcmp(results[0].id, "doc_10") == 0;
  vub_query_results_free(results, count);
  vub_destroy(ctx);
  return okay;
}

int main(void) {
  printf("1..19\n");
  const char *names[] = {"cosine", "Euclidean", "dot-product"};
  int metric;
  char description[160];
  for (metric = VUB_METRIC_COSINE; metric <= VUB_METRIC_DOT_PRODUCT; metric++) {
    int status = orphan_case((vub_metric_t)metric);
    snprintf(description, sizeof(description),
             "%s full-beam search finds the isolated unique best vector",
             names[metric]);
    check(status & 1, description);
    snprintf(description, sizeof(description),
             "%s full-beam search reaches every duplicate-cluster member",
             names[metric]);
    check(status & 2, description);
  }
  int status = deleted_candidates_case();
  check(status & 1,
        "deleted nearest candidates cannot hide the closest live vector");
  check(status & 2,
        "a deficient graph search returns all remaining live results");
  check(filtered_candidates_case(),
        "a large filtered population replenishes ineligible candidates");
  check(reverse_link_diversity_case(),
        "heuristic reverse-link pruning preserves cross-cluster bridges");
  for (metric = VUB_METRIC_COSINE; metric <= VUB_METRIC_DOT_PRODUCT; metric++) {
    status = mutation_case((vub_metric_t)metric);
    snprintf(description, sizeof(description),
             "%s base and delta return each live segment once after mutations",
             names[metric]);
    check(status & 1, description);
    snprintf(description, sizeof(description),
             "%s compaction preserves all live segments and scores",
             names[metric]);
    check(status & 2, description);
  }
  check(dot_product_mips_case(),
        "dot-product HNSW selection preserves high-norm orthogonal targets");
  check(dot_product_diversity_case(),
        "dot-product HNSW selection preserves diversity past clustered hubs");
  check(high_ef_filtered_case(),
        "filtered HNSW search handles ef_search above 1024 without regression");
  return failures != 0;
}
