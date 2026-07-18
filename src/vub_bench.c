#include "vub_engine.h"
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
  double *latencies; /* Output array of latency values in microseconds */
} bench_thread_arg_t;

/* Worker thread function to execute random queries */
static void *query_worker(void *arg) {
  bench_thread_arg_t *b_arg = (bench_thread_arg_t *)arg;
  vub_ctx_t *ctx = b_arg->ctx;
  int count = b_arg->queries_per_thread;
  int dim = b_arg->dimension;

  float *query_vec = malloc(dim * sizeof(float));
  vub_query_result_t *results = calloc(5, sizeof(vub_query_result_t));

  if (!query_vec || !results) {
    if (query_vec)
      free(query_vec);
    if (results)
      free(results);
    return NULL;
  }

  int i;
  for (i = 0; i < count; i++) {
    /* Generate random query vector */
    int d;
    for (d = 0; d < dim; d++) {
      query_vec[d] = (float)rand() / (float)RAND_MAX;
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

    /* Record latency in microseconds */
    b_arg->latencies[i] = (end - start) * 1e6;

    /* Free matched ids */
    int r;
    for (r = 0; r < matched; r++) {
      free(results[r].id);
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
      entries_count = atoi(argv[++i]);
    } else if (strcmp(argv[i], "--queries") == 0 && i + 1 < argc) {
      queries_count = atoi(argv[++i]);
    } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
      thread_count = atoi(argv[++i]);
    }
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

  double t_start = get_time_sec();
  for (i = 0; i < entries_count; i++) {
    int d;
    for (d = 0; d < dimension; d++) {
      vector[d] = (float)rand() / (float)RAND_MAX;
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
    vub_insert_segments(ctx, doc_id, &seg, 1, NULL, 0);
  }
  double t_end = get_time_sec();
  double ingest_time = t_end - t_start;
  printf("Ingested %d vectors in %.4f seconds (%.2f inserts/sec)\n",
         entries_count, ingest_time, (double)entries_count / ingest_time);

  /* 2. Benchmark Saving */
  printf("Saving database file...\n");
  t_start = get_time_sec();
  vub_save(ctx, "vub_bench_data.bin");
  t_end = get_time_sec();
  printf("Saved database state in %.2f ms\n", (t_end - t_start) * 1000.0);

  /* 3. Benchmark Mmap Zero-Copy Loading */
  printf("Reloading database via memory mapping (zero-copy)...\n");
  t_start = get_time_sec();
  vub_load(ctx, "vub_bench_data.bin");
  t_end = get_time_sec();
  printf("Memory-mapped zero-copy reloaded in %.2f ms\n",
         (t_end - t_start) * 1000.0);
  printf("Current entries loaded: %d\n", ctx->current_count);

  /* 4. Benchmark Queries (Multi-Threaded) */
  printf("Starting Query Bench...\n");
  int queries_per_thread = queries_count / thread_count;
  pthread_t *threads = malloc(thread_count * sizeof(pthread_t));
  bench_thread_arg_t *args = malloc(thread_count * sizeof(bench_thread_arg_t));
  double *all_latencies = malloc(queries_count * sizeof(double));

  t_start = get_time_sec();
  int t;
  for (t = 0; t < thread_count; t++) {
    args[t].ctx = ctx;
    args[t].queries_per_thread = queries_per_thread;
    args[t].dimension = dimension;
    args[t].latencies = &all_latencies[t * queries_per_thread];
    pthread_create(&threads[t], NULL, query_worker, &args[t]);
  }

  for (t = 0; t < thread_count; t++) {
    pthread_join(threads[t], NULL);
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
