#include "vub_engine.h"
#include "vub_math.h"
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int test_number;
static int failures;

static void check(int okay, const char *message) {
  printf("%s %d - %s\n", okay ? "ok" : "not ok", ++test_number, message);
  failures += !okay;
}

static int near(float actual, double expected) {
  return isfinite(actual) && fabs((double)actual - expected) < 0.00002;
}

static double reference_cosine(const float *a, const float *b, int dim) {
  double dot = 0.0, aa = 0.0, bb = 0.0;
  int i;
  for (i = 0; i < dim; i++) {
    dot += (double)a[i] * b[i];
    aa += (double)a[i] * a[i];
    bb += (double)b[i] * b[i];
  }
  return aa == 0.0 || bb == 0.0 ? 0.0 : dot / (sqrt(aa) * sqrt(bb));
}

static double reference_dot(const float *a, const float *b, int dim) {
  double dot = 0.0;
  int i;
  for (i = 0; i < dim; i++) {
    dot += (double)a[i] * b[i];
  }
  return dot;
}

static double reference_euclidean(const float *a, const float *b, int dim) {
  double sum = 0.0;
  int i;
  for (i = 0; i < dim; i++) {
    double diff = (double)a[i] - (double)b[i];
    sum += diff * diff;
  }
  return sqrt(sum);
}

/* use relative tolerance so zero cannot pass for tiny distances */
static int relative_distance(float actual, double expected) {
  return isfinite(actual) &&
         (actual == (float)expected ||
          fabs((double)actual - expected) <= fabs(expected) * 0.000002);
}

static int euclidean_underflow_dimensions(int quantized) {
  const float scales[] = {1e-20f, 1e-23f, 1e-30f, nextafterf(0.0f, 1.0f)};
  float a[129], b[129];
  int8_t q[129];
  int sample, dim, i;
  for (sample = 0; sample < (int)(sizeof(scales) / sizeof(scales[0]));
       sample++) {
    for (dim = 1; dim <= 129; dim++) {
      for (i = 0; i < dim; i++) {
        a[i] = scales[sample] * (float)(i % 3 + 1);
        b[i] = -scales[sample];
        q[i] = -1;
      }
      float distance = quantized ? vub_compute_sq8_euclidean_distance(
                                       a, q, dim, (double)scales[sample])
                                 : vub_compute_euclidean_distance(a, b, dim);
      if (!relative_distance(distance, reference_euclidean(a, b, dim)))
        return 0;

      /* tiny difference alongside identical unit components */
      for (i = 0; i < dim; i++) {
        a[i] = b[i] = 1.0f;
        q[i] = 1;
      }
      a[dim - 1] = scales[sample];
      b[dim - 1] = 0.0f;
      q[dim - 1] = 0;
      distance = quantized ? vub_compute_sq8_euclidean_distance(a, q, dim, 1.0)
                           : vub_compute_euclidean_distance(a, b, dim);
      if (!relative_distance(distance, (double)scales[sample]))
        return 0;

      if (quantized) {
        memset(a, 0, sizeof(a));
        a[dim - 1] = scales[sample];
        distance = vub_compute_sq8_euclidean_distance(a, q, dim, 0.0);
        if (!relative_distance(distance, (double)scales[sample]))
          return 0;
      } else if (vub_compute_euclidean_distance(a, a, dim) != 0.0f) {
        return 0;
      }
    }
  }
  return 1;
}

static int euclidean_underflow_ranking(void) {
  const int dimensions[] = {1, 17, 33, 129};
  const float scales[] = {1e-23f, 1e-30f, nextafterf(0.0f, 1.0f)};
  float query[129] = {0}, near_vector[129], far_vector[129];
  int n, sample, i;
  for (n = 0; n < (int)(sizeof(dimensions) / sizeof(dimensions[0])); n++) {
    for (sample = 0; sample < (int)(sizeof(scales) / sizeof(scales[0]));
         sample++) {
      int dim = dimensions[n];
      for (i = 0; i < dim; i++) {
        near_vector[i] = scales[sample];
        far_vector[i] = 2.0f * scales[sample];
      }
      vub_config_t config = {
          .dimension = dim, .max_entries = 2, .metric = VUB_METRIC_EUCLIDEAN};
      vub_ctx_t *ctx = vub_init(&config);
      if (!ctx)
        return 0;
      vub_segment_t segment = {.vector = near_vector, .boost = 1.0f};
      int okay = vub_insert_segments(ctx, "near", &segment, 1, NULL, 0) == 0;
      segment.vector = far_vector;
      okay &= vub_insert_segments(ctx, "far", &segment, 1, NULL, 0) == 0;
      okay &= vub_compact_index(ctx) == 0;
      int mode;
      for (mode = 0; mode < 3; mode++) {
        vub_query_result_t result = {0};
        int count = mode == 0   ? vub_query_exact(ctx, query, NULL, 1, &result)
                    : mode == 1 ? vub_query_sq8(ctx, query, NULL, 1, &result)
                                : vub_query_hnsw(ctx, query, NULL, 1, &result);
        okay &= count == 1 && result.id && strcmp(result.id, "near") == 0 &&
                relative_distance(result.score,
                                  reference_euclidean(query, near_vector, dim));
        vub_query_results_free(&result, count);
      }
      vub_destroy(ctx);
      if (!okay)
        return 0;
    }
  }
  return 1;
}

static pthread_mutex_t init_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t init_condition = PTHREAD_COND_INITIALIZER;
static int init_start;

static void *initialize_contexts(void *argument) {
  int *okay = argument;
  pthread_mutex_lock(&init_mutex);
  while (!init_start)
    pthread_cond_wait(&init_condition, &init_mutex);
  pthread_mutex_unlock(&init_mutex);
  *okay = 1;
  int i;
  for (i = 0; i < 8; i++) {
    vub_config_t config = {
        .dimension = 17, .max_entries = 1, .metric = VUB_METRIC_COSINE};
    vub_ctx_t *ctx = vub_init(&config);
    float a[17] = {1.0f, 2.0f};
    float b[17] = {3.0f, 4.0f};
    *okay &= ctx != NULL && near(vub_compute_dot_product(a, b, 17), 11.0) &&
             near(vub_compute_cosine_similarity(a, a, 17), 1.0);
    vub_destroy(ctx);
  }
  return NULL;
}

/* run first so initialization races are observable under TSan */
static int concurrent_initialization(void) {
  pthread_t threads[16];
  int status[16] = {0};
  int created = 0;
  while (created < 16 &&
         pthread_create(&threads[created], NULL, initialize_contexts,
                        &status[created]) == 0)
    created++;
  pthread_mutex_lock(&init_mutex);
  init_start = 1;
  pthread_cond_broadcast(&init_condition);
  pthread_mutex_unlock(&init_mutex);
  int okay = created == 16;
  int i;
  for (i = 0; i < created; i++) {
    okay &= pthread_join(threads[i], NULL) == 0;
    okay &= status[i];
  }
  return okay;
}

static int math_dimensions(float scale) {
  const int dimensions[] = {2,  3,  7,  8,  9,   15,  16,
                            17, 31, 32, 33, 127, 128, 129};
  float a[129], b[129], zero[129] = {0};
  int d, n;
  for (d = 0; d < 129; d++) {
    a[d] = scale * (d % 2 == 0 ? 1.0f : -1.0f);
    b[d] = scale * (d % 3 == 0 ? -1.0f : 1.0f);
  }
  for (n = 0; n < (int)(sizeof(dimensions) / sizeof(dimensions[0])); n++) {
    int dim = dimensions[n];
    double norm_a = vub_compute_vector_norm(a, dim);
    double norm_b = vub_compute_vector_norm(b, dim);
    double expected = reference_cosine(a, b, dim);
    if (!isfinite(norm_a) || norm_a <= 0.0 ||
        !near(vub_compute_cosine_similarity(a, a, dim), 1.0) ||
        !near(vub_compute_cosine_similarity(a, b, dim), expected) ||
        !near(
            vub_compute_cosine_similarity_with_norms(a, b, dim, norm_a, norm_b),
            expected) ||
        !near(vub_compute_cosine_similarity(a, zero, dim), 0.0))
      return 0;
  }
  return 1;
}

static int best_result(vub_query_result_t *result, int count) {
  int okay = count == 1 && result->id && strcmp(result->id, "self") == 0 &&
             near(result->score, 1.0);
  vub_query_results_free(result, count);
  memset(result, 0, sizeof(*result));
  return okay;
}

static int query_extremes(float scale, int dimension) {
  vub_config_t config = {.dimension = dimension,
                         .max_entries = 3,
                         .metric = VUB_METRIC_COSINE,
                         .hnsw_m = 2,
                         .hnsw_ef_construction = 8,
                         .hnsw_ef_search = 8};
  vub_ctx_t *ctx = vub_init(&config);
  if (!ctx)
    return 0;
  float a[33], b[33], c[33];
  int d;
  for (d = 0; d < dimension; d++) {
    a[d] = scale;
    b[d] = -scale;
    c[d] = d % 2 ? -scale : scale;
  }
  if (dimension % 2)
    c[dimension - 1] = 0.0f;
  float *vectors[] = {a, b, c};
  const char *ids[] = {"self", "negative", "orthogonal"};
  int okay = 1;
  for (d = 0; d < 3; d++) {
    vub_segment_t segment = {.vector = vectors[d], .boost = 1.0f};
    okay &= vub_insert_segments(ctx, ids[d], &segment, 1, NULL, 0) == 0;
  }
  vub_query_result_t result = {0};
  okay &= best_result(&result, vub_query_exact(ctx, a, NULL, 1, &result));
  okay &= best_result(&result, vub_query(ctx, a, NULL, 1, &result));
  okay &=
      best_result(&result, vub_query_recent(ctx, a, NULL, 1, 0.0f, &result));
  okay &= best_result(&result, vub_query_range(ctx, a, 0, 1, NULL, 1, &result));
  okay &= best_result(&result, vub_query_hnsw(ctx, a, NULL, 1, &result));
  okay &= best_result(&result, vub_query_sq8(ctx, a, NULL, 1, &result));
  okay &= vub_compact_index(ctx) == 0;
  okay &= best_result(&result, vub_query_hnsw(ctx, a, NULL, 1, &result));
  vub_destroy(ctx);
  return okay;
}

static vub_ctx_t *sq8_fixture(void) {
  vub_config_t config = {
      .dimension = 2, .max_entries = 5, .metric = VUB_METRIC_COSINE};
  vub_ctx_t *ctx = vub_init(&config);
  if (!ctx)
    return NULL;
  float vectors[5][2] = {{1.0f, 0.0f},
                         {0.003f, 0.004f},
                         {0.0f, 0.001f},
                         {0.0f, 0.0f},
                         {-1e20f, 0.0f}};
  const char *ids[] = {"self", "angled", "orthogonal", "zero", "negative"};
  int i;
  for (i = 0; i < 5; i++) {
    vub_segment_t segment = {.vector = vectors[i], .boost = 1.0f};
    if (vub_insert_segments(ctx, ids[i], &segment, 1, NULL, 0) != 0) {
      vub_destroy(ctx);
      return NULL;
    }
  }
  return ctx;
}

static int sq8_ranking(vub_ctx_t *ctx, float scale) {
  float query[2] = {scale, 0.0f};
  vub_query_result_t results[5] = {{0}};
  int count = vub_query_sq8(ctx, query, NULL, 5, results);
  int okay = count == 5;
  if (count == 5) {
    double expected_angled = 95.0 / sqrt(95.0 * 95.0 + 127.0 * 127.0);
    int zero_pair = (strcmp(results[2].id, "orthogonal") == 0 &&
                     strcmp(results[3].id, "zero") == 0) ||
                    (strcmp(results[2].id, "zero") == 0 &&
                     strcmp(results[3].id, "orthogonal") == 0);
    okay &= strcmp(results[0].id, "self") == 0 && near(results[0].score, 1.0) &&
            strcmp(results[1].id, "angled") == 0 &&
            near(results[1].score, expected_angled) && zero_pair &&
            results[2].score == 0.0f && results[3].score == 0.0f &&
            strcmp(results[4].id, "negative") == 0 &&
            near(results[4].score, -1.0);
  }
  vub_query_results_free(results, count);
  return okay;
}

static int sq8_append_and_persist(int persist) {
  vub_ctx_t *ctx = sq8_fixture();
  if (!ctx)
    return 0;
  float vector[2] = {0.01f, 0.0f};
  vub_segment_t segment = {.vector = vector, .boost = 1.0f, .tag = "appended"};
  int okay = vub_append_segment(ctx, "orthogonal", &segment) == 0;
  if (persist) {
    char path[] = "/tmp/vub-math-XXXXXX";
    int fd = mkstemp(path);
    okay &= fd >= 0;
    if (fd >= 0) {
      close(fd);
      okay &= vub_save(ctx, path) == 0;
      vub_config_t config = {
          .dimension = 2, .max_entries = 5, .metric = VUB_METRIC_COSINE};
      vub_ctx_t *loaded = vub_init(&config);
      okay &= loaded != NULL && vub_load(loaded, path) == 0;
      vub_destroy(ctx);
      ctx = loaded;
      unlink(path);
    }
  }
  float query[2] = {1.0f, 0.0f};
  vub_query_result_t result = {0};
  int count = vub_query_sq8(ctx, query, "appended", 1, &result);
  okay &= count == 1 && result.id && strcmp(result.id, "orthogonal") == 0 &&
          near(result.score, 1.0);
  vub_query_results_free(&result, count);
  vub_destroy(ctx);
  return okay;
}

static int sq8_dimensions(void) {
  float a[129], src[129], deq[129];
  int8_t q[129];
  int i, dim;
  for (i = 0; i < 129; i++) {
    a[i] = (float)(i % 11 - 5) * 0.35f;
    src[i] = (float)((i * 7) % 13 - 6) * 2.5f;
  }
  for (dim = 1; dim <= 129; dim++) {
    double scale = 0.0;
    double norm_q = 0.0;
    vub_quantize_sq8(src, q, dim, &scale, &norm_q);
    for (i = 0; i < dim; i++) {
      deq[i] = (float)((double)q[i] * scale);
    }
    double norm_a = vub_compute_vector_norm(a, dim);
    double recomputed_norm_q = vub_compute_sq8_norm(q, dim, scale);
    float cos_score = vub_compute_sq8_cosine_similarity_with_norms(
        a, q, dim, norm_a, norm_q, scale);
    float dot_score = vub_compute_sq8_dot_product(a, q, dim, scale);
    float euc_score = vub_compute_sq8_euclidean_distance(a, q, dim, scale);
    if (fabs(norm_q - recomputed_norm_q) > 1e-6 ||
        !near(cos_score, reference_cosine(a, deq, dim)) ||
        fabs((double)dot_score - reference_dot(a, deq, dim)) > 1e-3 ||
        fabs((double)euc_score - reference_euclidean(a, deq, dim)) > 1e-3) {
      return 0;
    }
  }
  return 1;
}

static int float_overflow_fallbacks(void) {
  float e1[33] = {0}, e2[33] = {0};
  e1[0] = 2e20f;
  e2[0] = -2e20f;
  float dist = vub_compute_euclidean_distance(e1, e2, 33);
  if (!isfinite(dist) || fabsf(dist - 4e20f) > 1e14f) {
    return 0;
  }

  float d1[34] = {0}, d2[34] = {0};
  int i;
  for (i = 0; i < 34; i++) {
    d1[i] = 1e20f;
    d2[i] = (i & 1) ? -1e20f : 1e20f;
  }
  float cancelled = vub_compute_dot_product(d1, d2, 34);
  if (!isfinite(cancelled) || cancelled != 0.0f) {
    return 0;
  }
  return 1;
}

static int direct_math_edge_guards(void) {
  float bad_nan[8] = {1.0f, NAN, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float bad_inf[8] = {1.0f, INFINITY, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  int8_t q[8];
  memset(q, 7, sizeof(q));
  double scale = 1.0, norm = 1.0;
  vub_quantize_sq8(bad_nan, q, 8, &scale, &norm);
  int okay = scale == 0.0 && norm == 0.0;
  int i;
  for (i = 0; i < 8; i++) {
    okay &= q[i] == 0;
  }
  memset(q, 7, sizeof(q));
  scale = 1.0;
  norm = 1.0;
  vub_quantize_sq8(bad_inf, q, 8, &scale, &norm);
  okay &= scale == 0.0 && norm == 0.0;
  for (i = 0; i < 8; i++) {
    okay &= q[i] == 0;
  }
  float a[33] = {0}, b[33] = {0};
  int8_t ortho[33] = {0};
  a[0] = 1.0f;
  b[0] = 1.0f;
  ortho[1] = 127;
  okay &=
      vub_compute_cosine_similarity_with_norms(a, b, 33, -1.0, 1.0) == 0.0f &&
      vub_compute_cosine_similarity_with_norms(a, b, 33, NAN, 1.0) == 0.0f &&
      vub_compute_sq8_cosine_similarity_with_norms(a, ortho, 33, NAN, 1.0,
                                                   1.0) == 0.0f &&
      vub_compute_sq8_dot_product(a, ortho, 33, 1.0) == 0.0f &&
      vub_compute_sq8_dot_product(a, ortho, 33, NAN) == 0.0f &&
      vub_compute_euclidean_distance(a, b, 33) == 0.0f;
  a[0] = -0.0f;
  b[0] = 0.0f;
  okay &= vub_compute_euclidean_distance(a, b, 33) == 0.0f;
  return okay;
}

static int sq8_dot_cancellation_fallback(void) {
  float a[33] = {0};
  int8_t q[33] = {0};
  /* float32 accumulation cancels 1e10 + 1 - 1e10 to 0 while double keeps 1 */
  a[0] = 1e10f;
  a[1] = 1.0f;
  a[32] = -1e10f;
  q[0] = 1;
  q[1] = 1;
  q[32] = 1;
  float cancelled = vub_compute_sq8_dot_product(a, q, 33, 1.0);
  int okay = isfinite(cancelled) && fabsf(cancelled - 1.0f) < 1e-5f;

  float sub[33] = {0};
  int8_t qsub[33] = {0};
  sub[0] = nextafterf(0.0f, 1.0f);
  qsub[0] = 1;
  double scale = 1e38;
  float expected = (float)((double)sub[0] * scale);
  float got = vub_compute_sq8_dot_product(sub, qsub, 33, scale);
  okay &= isfinite(got) && fabsf(got - expected) <= fabsf(expected) * 1e-5f;
  return okay;
}

int main(void) {
  printf("1..22\n");
  check(concurrent_initialization(),
        "independent contexts initialize concurrently");
  check(math_dimensions(0.25f),
        "ordinary cosine handles SIMD widths and tails");
  check(math_dimensions(1e20f),
        "large finite vectors retain finite cosine scores");
  check(math_dimensions(1e-30f), "tiny vectors retain their cosine direction");
  check(math_dimensions(FLT_MAX), "norms above FLT_MAX remain representable");
  check(math_dimensions(nextafterf(0.0f, 1.0f)),
        "subnormal vectors retain their cosine direction");
  float mixed_a[2] = {FLT_MAX, 1e-30f};
  float mixed_b[2] = {1e-30f, FLT_MAX};
  check(near(vub_compute_cosine_similarity(mixed_a, mixed_b, 2),
             reference_cosine(mixed_a, mixed_b, 2)),
        "mixed vector magnitudes avoid overflowing cosine normalization");
  check(float_overflow_fallbacks(),
        "dot and Euclidean kernels fall back to double on float overflow");
  check(euclidean_underflow_dimensions(0),
        "Euclidean distances survive underflow across SIMD widths and tails");
  check(euclidean_underflow_dimensions(1),
        "SQ8 distances survive underflow across SIMD widths and tails");
  check(euclidean_underflow_ranking(),
        "exact, SQ8, and HNSW rank tiny Euclidean distances");
  check(query_extremes(1e20f, 2), "all cosine query paths rank large vectors");
  check(query_extremes(1e-30f, 2), "all cosine query paths rank tiny vectors");
  check(query_extremes(FLT_MAX, 33),
        "cached query and graph norms exceed FLT_MAX safely");
  check(query_extremes(nextafterf(0.0f, 1.0f), 33),
        "query and graph scores preserve subnormal directions");
  vub_ctx_t *ctx = sq8_fixture();
  check(ctx && sq8_ranking(ctx, 1.0f),
        "symmetric SQ8 preserves orthogonality and arbitrary vector scales");
  check(sq8_append_and_persist(0), "SQ8 caches scale and norm on append");
  check(sq8_append_and_persist(1),
        "SQ8 regenerates scale and norm after save and load");
  check(sq8_dimensions(),
        "SQ8 SIMD kernels agree with reference math across dimensions");
  check(ctx && sq8_ranking(ctx, FLT_MAX) &&
            sq8_ranking(ctx, nextafterf(0.0f, 1.0f)),
        "SQ8 cosine handles extreme query magnitudes");
  check(direct_math_edge_guards(),
        "direct math kernels guard non-finite inputs, orthogonal SQ8, and "
        "identical L2");
  check(sq8_dot_cancellation_fallback(),
        "SQ8 dot product falls back to double on cancellation and subnormals");
  vub_destroy(ctx);
  return failures ? 1 : 0;
}
