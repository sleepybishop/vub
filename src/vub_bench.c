#include "vub_engine.h"
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

/* Get current time in seconds */
static double get_time_sec() {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return tv.tv_sec + tv.tv_usec * 1e-6;
}

/* Helper struct for benchmark query thread arguments */
typedef struct {
  vub_ctx_t *ctx;
  int queries_per_thread;
  int dimension;
  unsigned int seed;
  double *latencies; /* Output array of latency values in microseconds */
  int status;
} bench_thread_arg_t;

static float next_random_float(unsigned int *state) {
  *state = *state * 1664525U + 1013904223U;
  return (float)(*state >> 8) / 16777216.0f;
}

static int parse_positive_int(const char *text, int *out) {
  char *end = NULL;
  errno = 0;
  long value = strtol(text, &end, 10);
  if (!text[0] || !end || *end != '\0' || errno == ERANGE || value <= 0 ||
      value > INT_MAX) {
    return 0;
  }
  *out = (int)value;
  return 1;
}

/* Worker thread function to execute random queries */
static void *query_worker(void *arg) {
  bench_thread_arg_t *b_arg = (bench_thread_arg_t *)arg;
  vub_ctx_t *ctx = b_arg->ctx;
  int count = b_arg->queries_per_thread;
  int dim = b_arg->dimension;
  unsigned int seed = b_arg->seed;

  float *query_vec = malloc(dim * sizeof(float));
  vub_query_result_t *results = calloc(5, sizeof(vub_query_result_t));

  if (!query_vec || !results) {
    if (query_vec)
      free(query_vec);
    if (results)
      free(results);
    b_arg->status = -1;
    return NULL;
  }

  int i;
  for (i = 0; i < count; i++) {
    /* Generate random query vector */
    int d;
    for (d = 0; d < dim; d++) {
      query_vec[d] = next_random_float(&seed);
    }
    /* Normalize query vector */
    float sum_sq = 0.0f;
    for (d = 0; d < dim; d++) {
      sum_sq += query_vec[d] * query_vec[d];
    }
    if (sum_sq > 0.0f) {
      float norm = sqrtf(sum_sq);
      for (d = 0; d < dim; d++) {
        query_vec[d] /= norm;
      }
    }

    double start = get_time_sec();
    int matched = vub_query(ctx, query_vec, NULL, 5, results);
    double end = get_time_sec();

    if (matched < 0) {
      b_arg->status = -1;
      break;
    }

    /* Record latency in microseconds */
    b_arg->latencies[i] = (end - start) * 1e6;

    /* Free matched ids */
    int r;
    for (r = 0; r < matched; r++) {
      vub_query_result_free(&results[r]);
    }
  }

  free(query_vec);
  free(results);
  return NULL;
}

/* Comparison function for sorting double arrays (latencies) */
static int compare_doubles(const void *a, const void *b) {
  double da = *(const double *)a;
  double db = *(const double *)b;
  return (da > db) - (da < db);
}

int main(int argc, char **argv) {
  int entries_count = 10000; /* Default number of vectors to index */
  int queries_count = 10000; /* Default number of queries to run */
  int thread_count = 4;      /* Default number of concurrent search threads */
  int dimension = 128;

  /* Parse basic CLI arguments */
  int i;
  for (i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--entries") == 0 && i + 1 < argc) {
      if (!parse_positive_int(argv[++i], &entries_count)) {
        fprintf(stderr, "error: invalid --entries value\n");
        return 2;
      }
    } else if (strcmp(argv[i], "--queries") == 0 && i + 1 < argc) {
      if (!parse_positive_int(argv[++i], &queries_count)) {
        fprintf(stderr, "error: invalid --queries value\n");
        return 2;
      }
    } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
      if (!parse_positive_int(argv[++i], &thread_count)) {
        fprintf(stderr, "error: invalid --threads value\n");
        return 2;
      }
    } else {
      fprintf(stderr, "usage: %s [--entries N] [--queries N] [--threads N]\n",
              argv[0]);
      return 2;
    }
  }
  if (thread_count > queries_count) {
    thread_count = queries_count;
  }

  printf("==================================================\n");
  printf(" VUB BENCHMARK HARNESS\n");
  printf("==================================================\n");
  printf("Dimension:    %d\n", dimension);
  printf("Vectors:      %d\n", entries_count);
  printf("Queries:      %d\n", queries_count);
  printf("Threads:      %d\n", thread_count);
  printf("--------------------------------------------------\n");

  /* Initialize database context */
  vub_config_t config = {.dimension = dimension,
                         .max_entries = entries_count + 100,
                         .metric = VUB_METRIC_COSINE,
                         .storage_file = "vub_bench_data.bin"};

  vub_ctx_t *ctx = vub_init(&config);
  if (!ctx) {
    fprintf(stderr, "error: failed to initialize vub\n");
    return 1;
  }

  /* 1. Benchmark Ingestion */
  printf("Starting Ingestion Bench...\n");
  float *vector = malloc(dimension * sizeof(float));
  if (!vector) {
    vub_destroy(ctx);
    return 1;
  }

  unsigned int ingest_seed = 0xC0FFEEU;
  double t_start = get_time_sec();
  for (i = 0; i < entries_count; i++) {
    int d;
    for (d = 0; d < dimension; d++) {
      vector[d] = next_random_float(&ingest_seed);
    }
    /* Normalize vector */
    float sum_sq = 0.0f;
    for (d = 0; d < dimension; d++) {
      sum_sq += vector[d] * vector[d];
    }
    if (sum_sq > 0.0f) {
      float norm = sqrtf(sum_sq);
      for (d = 0; d < dimension; d++) {
        vector[d] /= norm;
      }
    }

    char doc_id[64];
    snprintf(doc_id, sizeof(doc_id), "doc_b_%d", i);

    vub_segment_t seg = {.vector = vector,
                         .start_time = 0.0f,
                         .end_time = 0.0f,
                         .start_offset = 0,
                         .end_offset = 100,
                         .start_line = 1,
                         .start_col = 1,
                         .end_line = 1,
                         .end_col = 100};
    if (vub_insert_segments(ctx, doc_id, &seg, 1, NULL, 0) < 0) {
      fprintf(stderr, "error: benchmark ingestion failed at entry %d\n", i);
      free(vector);
      vub_destroy(ctx);
      return 1;
    }
  }
  double t_end = get_time_sec();
  double ingest_time = t_end - t_start;
  printf("Ingested %d vectors in %.4f seconds (%.2f inserts/sec)\n",
         entries_count, ingest_time, (double)entries_count / ingest_time);

  /* 2. Benchmark Saving */
  printf("Saving database file...\n");
  t_start = get_time_sec();
  if (vub_save(ctx, "vub_bench_data.bin") != 0) {
    fprintf(stderr, "error: benchmark save failed\n");
    free(vector);
    vub_destroy(ctx);
    return 1;
  }
  t_end = get_time_sec();
  printf("Saved database state in %.2f ms\n", (t_end - t_start) * 1000.0);

  /* 3. Benchmark validated loading */
  printf("Reloading and validating database...\n");
  t_start = get_time_sec();
  if (vub_load(ctx, "vub_bench_data.bin") != 0) {
    fprintf(stderr, "error: benchmark reload failed\n");
    free(vector);
    vub_destroy(ctx);
    unlink("vub_bench_data.bin");
    return 1;
  }
  t_end = get_time_sec();
  printf("Validated reload completed in %.2f ms\n", (t_end - t_start) * 1000.0);
  printf("Current entries loaded: %d\n", ctx->current_count);

  /* 4. Benchmark Queries (Multi-Threaded) */
  printf("Starting Query Bench...\n");
  pthread_t *threads = malloc(thread_count * sizeof(pthread_t));
  bench_thread_arg_t *args = malloc(thread_count * sizeof(bench_thread_arg_t));
  double *all_latencies = malloc(queries_count * sizeof(double));
  if (!threads || !args || !all_latencies) {
    fprintf(stderr, "error: benchmark allocation failed\n");
    free(vector);
    free(threads);
    free(args);
    free(all_latencies);
    vub_destroy(ctx);
    unlink("vub_bench_data.bin");
    return 1;
  }

  t_start = get_time_sec();
  int t;
  int query_offset = 0;
  int threads_created = 0;
  for (t = 0; t < thread_count; t++) {
    int queries_for_thread = queries_count / thread_count;
    if (t < queries_count % thread_count) {
      queries_for_thread++;
    }
    args[t].ctx = ctx;
    args[t].queries_per_thread = queries_for_thread;
    args[t].dimension = dimension;
    args[t].seed = 0x9E3779B9U ^ (unsigned int)t;
    args[t].latencies = &all_latencies[query_offset];
    args[t].status = 0;
    query_offset += queries_for_thread;
    if (pthread_create(&threads[t], NULL, query_worker, &args[t]) != 0) {
      fprintf(stderr, "error: benchmark thread creation failed\n");
      break;
    }
    threads_created++;
  }

  for (t = 0; t < threads_created; t++) {
    pthread_join(threads[t], NULL);
  }
  int worker_failed = 0;
  for (t = 0; t < threads_created; t++) {
    if (args[t].status != 0) {
      worker_failed = 1;
    }
  }
  if (threads_created != thread_count || worker_failed) {
    if (worker_failed) {
      fprintf(stderr, "error: benchmark query worker failed\n");
    }
    free(vector);
    free(threads);
    free(args);
    free(all_latencies);
    vub_destroy(ctx);
    unlink("vub_bench_data.bin");
    return 1;
  }
  t_end = get_time_sec();
  double query_time = t_end - t_start;

  /* Sort all latencies to calculate percentiles */
  qsort(all_latencies, queries_count, sizeof(double), compare_doubles);

  double sum_latencies = 0.0;
  for (i = 0; i < queries_count; i++) {
    sum_latencies += all_latencies[i];
  }
  double avg_latency = sum_latencies / queries_count;
  double p50 = all_latencies[queries_count / 2];
  double p95 = all_latencies[(int)(queries_count * 0.95)];
  double p99 = all_latencies[(int)(queries_count * 0.99)];

  printf("Executed %d queries across %d threads in %.4f seconds (%.2f QPS)\n",
         queries_count, thread_count, query_time,
         (double)queries_count / query_time);
  printf("--------------------------------------------------\n");
  printf("LATENCY PROFILE:\n");
  printf("  Average:   %.2f us\n", avg_latency);
  printf("  p50 (Med): %.2f us\n", p50);
  printf("  p95:       %.2f us\n", p95);
  printf("  p99:       %.2f us\n", p99);
  printf("RESULT entries=%d queries=%d threads=%d ingest_per_sec=%.2f "
         "qps=%.2f avg_us=%.2f p50_us=%.2f p95_us=%.2f p99_us=%.2f\n",
         entries_count, queries_count, thread_count,
         (double)entries_count / ingest_time,
         (double)queries_count / query_time, avg_latency, p50, p95, p99);
  printf("==================================================\n");

  /* Cleanup */
  free(vector);
  free(threads);
  free(args);
  free(all_latencies);
  vub_destroy(ctx);
  unlink("vub_bench_data.bin");

  return 0;
}
