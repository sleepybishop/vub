#include "vub_engine.h"
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

typedef enum {
  BENCH_EXACT,
  BENCH_APPROX,
  BENCH_RECENT,
  BENCH_HNSW,
  BENCH_SQ8,
  BENCH_RANGE,
  BENCH_MIXED_APPROX
} bench_kind_t;

typedef struct {
  double wall_seconds;
  double cpu_seconds;
  double average_us;
  double p50_us;
  double p95_us;
  double p99_us;
  double throughput;
  double recall_at_1;
  long rss_kb;
  int failures;
} bench_stats_t;

typedef struct {
  vub_ctx_t *ctx;
  bench_kind_t kind;
  const float *queries;
  int *expected_ids;
  double *latencies;
  int query_offset;
  int query_count;
  int dimension;
  int top_k;
  int total_segments;
  double range_fraction;
  pthread_rwlock_t *rwlock;
  int recall_hits;
  int failures;
} query_thread_arg_t;

typedef struct {
  vub_ctx_t *ctx;
  int writes;
  int entries;
  int dimension;
  double *latencies;
  pthread_rwlock_t *rwlock;
  int failures;
} writer_thread_arg_t;

static double monotonic_seconds(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static double process_cpu_seconds(void) {
  struct timespec ts;
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static long current_rss_kb(void) {
  FILE *f = fopen("/proc/self/statm", "r");
  if (!f) {
    return -1;
  }
  long pages = 0;
  long resident = 0;
  int parsed = fscanf(f, "%ld %ld", &pages, &resident);
  fclose(f);
  if (parsed != 2) {
    return -1;
  }
  long page_size = sysconf(_SC_PAGESIZE);
  return page_size > 0 ? resident * (page_size / 1024) : -1;
}

static float next_random_float(unsigned int *state) {
  *state = *state * 1664525U + 1013904223U;
  return (float)(*state >> 8) / 16777216.0f;
}

static void make_unit_vector(float *vector, int dimension, unsigned int *seed) {
  float norm_sq = 0.0f;
  int d;
  for (d = 0; d < dimension; d++) {
    vector[d] = next_random_float(seed) * 2.0f - 1.0f;
    norm_sq += vector[d] * vector[d];
  }
  if (norm_sq > 0.0f) {
    float inverse_norm = 1.0f / sqrtf(norm_sq);
    for (d = 0; d < dimension; d++) {
      vector[d] *= inverse_norm;
    }
  }
}

static int parse_positive_int(const char *text, int *out) {
  char *end = NULL;
  errno = 0;
  long value = strtol(text, &end, 10);
  if (!text || !text[0] || !end || *end != '\0' || errno == ERANGE ||
      value <= 0 || value > INT_MAX) {
    return 0;
  }
  *out = (int)value;
  return 1;
}

static int compare_double(const void *left, const void *right) {
  double a = *(const double *)left;
  double b = *(const double *)right;
  return (a > b) - (a < b);
}

static int result_doc_number(const char *id) {
  int number = -1;
  return id && sscanf(id, "doc_%d", &number) == 1 ? number : -1;
}

static int execute_query(query_thread_arg_t *arg, int global_index,
                         vub_query_result_t *results) {
  const float *query =
      arg->queries + (size_t)global_index * (size_t)arg->dimension;
  switch (arg->kind) {
  case BENCH_EXACT:
    return vub_query_exact(arg->ctx, query, NULL, arg->top_k, results);
  case BENCH_APPROX:
    return vub_query_approx(arg->ctx, query, NULL, arg->top_k, 100, results);
  case BENCH_RECENT:
    return vub_query_recent(arg->ctx, query, NULL, arg->top_k, 2.0f, results);
  case BENCH_HNSW:
    return vub_query_hnsw_ef(arg->ctx, query, NULL, arg->top_k,
                             arg->range_fraction > 0.0
                                 ? (int)arg->range_fraction
                                 : arg->ctx->hnsw_ef_search,
                             results);
  case BENCH_SQ8:
    return vub_query_sq8(arg->ctx, query, NULL, arg->top_k, results);
  case BENCH_RANGE: {
    int width = (int)((double)arg->total_segments * arg->range_fraction);
    if (width < 1) {
      width = 1;
    }
    if (width > arg->total_segments) {
      width = arg->total_segments;
    }
    int available = arg->total_segments - width + 1;
    int start = available > 1 ? (global_index * 2654435761U) % available : 0;
    return vub_query_range(arg->ctx, query, (float)start,
                           (float)(start + width), NULL, arg->top_k, results);
  }
  case BENCH_MIXED_APPROX:
    return vub_query_approx(arg->ctx, query, NULL, arg->top_k, 100, results);
  }
  return -1;
}

static void *query_thread_main(void *opaque) {
  query_thread_arg_t *arg = (query_thread_arg_t *)opaque;
  vub_query_result_t *results = calloc((size_t)arg->top_k, sizeof(*results));
  if (!results) {
    arg->failures++;
    return NULL;
  }
  int i;
  for (i = 0; i < arg->query_count; i++) {
    int global_index = arg->query_offset + i;
    double start = monotonic_seconds();
    if (arg->rwlock) {
      pthread_rwlock_rdlock(arg->rwlock);
    }
    int count = execute_query(arg, global_index, results);
    if (arg->rwlock) {
      pthread_rwlock_unlock(arg->rwlock);
    }
    double end = monotonic_seconds();
    arg->latencies[global_index] = (end - start) * 1e6;
    if (count < 0) {
      arg->failures++;
      break;
    }
    if (count > 0) {
      int result_id = result_doc_number(results[0].id);
      if (arg->kind != BENCH_RANGE && arg->kind != BENCH_MIXED_APPROX &&
          result_id == arg->expected_ids[global_index]) {
        arg->recall_hits++;
      }
    }
    vub_query_results_free(results, count);
  }
  free(results);
  return NULL;
}

static bench_stats_t summarize(double *latencies, int count, double wall_start,
                               double cpu_start, int failures, int recall_hits,
                               int measure_recall) {
  bench_stats_t stats = {0};
  stats.wall_seconds = monotonic_seconds() - wall_start;
  stats.cpu_seconds = process_cpu_seconds() - cpu_start;
  stats.failures = failures;
  stats.rss_kb = current_rss_kb();
  if (count <= 0) {
    return stats;
  }
  qsort(latencies, (size_t)count, sizeof(*latencies), compare_double);
  double total = 0.0;
  int i;
  for (i = 0; i < count; i++) {
    total += latencies[i];
  }
  stats.average_us = total / (double)count;
  stats.p50_us = latencies[count / 2];
  stats.p95_us = latencies[(int)((double)(count - 1) * 0.95)];
  stats.p99_us = latencies[(int)((double)(count - 1) * 0.99)];
  stats.throughput = (double)count / stats.wall_seconds;
  stats.recall_at_1 =
      measure_recall ? (double)recall_hits / (double)count : -1.0;
  return stats;
}

static bench_stats_t
run_query_benchmark(vub_ctx_t *ctx, bench_kind_t kind, const float *queries,
                    int *expected_ids, int query_count, int dimension,
                    int top_k, int thread_count, int total_segments,
                    double range_fraction, pthread_rwlock_t *rwlock) {
  bench_stats_t stats = {.failures = 1};
  pthread_t *threads = calloc((size_t)thread_count, sizeof(*threads));
  query_thread_arg_t *args = calloc((size_t)thread_count, sizeof(*args));
  double *latencies = calloc((size_t)query_count, sizeof(*latencies));
  if (!threads || !args || !latencies) {
    free(threads);
    free(args);
    free(latencies);
    return stats;
  }

  double wall_start = monotonic_seconds();
  double cpu_start = process_cpu_seconds();
  int offset = 0;
  int created = 0;
  int t;
  for (t = 0; t < thread_count; t++) {
    int count = query_count / thread_count;
    if (t < query_count % thread_count) {
      count++;
    }
    args[t] = (query_thread_arg_t){.ctx = ctx,
                                   .kind = kind,
                                   .queries = queries,
                                   .expected_ids = expected_ids,
                                   .latencies = latencies,
                                   .query_offset = offset,
                                   .query_count = count,
                                   .dimension = dimension,
                                   .top_k = top_k,
                                   .total_segments = total_segments,
                                   .range_fraction = range_fraction,
                                   .rwlock = rwlock};
    offset += count;
    if (pthread_create(&threads[t], NULL, query_thread_main, &args[t]) != 0) {
      break;
    }
    created++;
  }
  int failures = created == thread_count ? 0 : 1;
  int recall_hits = 0;
  for (t = 0; t < created; t++) {
    pthread_join(threads[t], NULL);
    failures += args[t].failures;
    recall_hits += args[t].recall_hits;
  }
  stats =
      summarize(latencies, query_count, wall_start, cpu_start, failures,
                recall_hits, kind != BENCH_RANGE && kind != BENCH_MIXED_APPROX);
  free(threads);
  free(args);
  free(latencies);
  return stats;
}

static void print_result(const char *scenario, const bench_stats_t *stats,
                         int operations, int threads, double parameter) {
  printf("RESULT scenario=%s operations=%d threads=%d parameter=%.6f "
         "throughput=%.2f avg_us=%.2f p50_us=%.2f p95_us=%.2f p99_us=%.2f "
         "cpu_s=%.6f wall_s=%.6f rss_kb=%ld recall_at_1=%.6f failures=%d\n",
         scenario, operations, threads, parameter, stats->throughput,
         stats->average_us, stats->p50_us, stats->p95_us, stats->p99_us,
         stats->cpu_seconds, stats->wall_seconds, stats->rss_kb,
         stats->recall_at_1, stats->failures);
}

static void *writer_thread_main(void *opaque) {
  writer_thread_arg_t *arg = (writer_thread_arg_t *)opaque;
  float *vector = malloc((size_t)arg->dimension * sizeof(*vector));
  if (!vector) {
    arg->failures++;
    return NULL;
  }
  unsigned int seed = 0x51A7E123U;
  int i;
  for (i = 0; i < arg->writes; i++) {
    make_unit_vector(vector, arg->dimension, &seed);
    vub_segment_t segment = {.vector = vector,
                             .start_time = (float)(i % arg->entries),
                             .end_time = (float)(i % arg->entries) + 1.0f,
                             .boost = 1.0f};
    char id[64];
    snprintf(id, sizeof(id), "doc_%d", i % arg->entries);
    double start = monotonic_seconds();
    if (arg->rwlock) {
      pthread_rwlock_wrlock(arg->rwlock);
    }
    int result = vub_insert_segments(arg->ctx, id, &segment, 1, NULL, 0);
    if (arg->rwlock) {
      pthread_rwlock_unlock(arg->rwlock);
    }
    arg->latencies[i] = (monotonic_seconds() - start) * 1e6;
    if (result != 1) {
      arg->failures++;
      break;
    }
  }
  free(vector);
  return NULL;
}

static bench_stats_t run_replacement_benchmark(vub_ctx_t *ctx, int writes,
                                               int entries, int dimension) {
  double *latencies = calloc((size_t)writes, sizeof(*latencies));
  bench_stats_t stats = {.failures = 1};
  if (!latencies) {
    return stats;
  }
  writer_thread_arg_t arg = {.ctx = ctx,
                             .writes = writes,
                             .entries = entries,
                             .dimension = dimension,
                             .latencies = latencies};
  double wall_start = monotonic_seconds();
  double cpu_start = process_cpu_seconds();
  writer_thread_main(&arg);
  stats =
      summarize(latencies, writes, wall_start, cpu_start, arg.failures, 0, 0);
  free(latencies);
  return stats;
}

static bench_stats_t run_mixed_benchmark(vub_ctx_t *ctx, const float *queries,
                                         int *expected_ids, int query_count,
                                         int dimension, int top_k,
                                         int thread_count, int total_segments,
                                         int writes, int entries,
                                         bench_stats_t *writer_stats) {
  double *write_latencies = calloc((size_t)writes, sizeof(*write_latencies));
  if (!write_latencies) {
    *writer_stats = (bench_stats_t){.failures = 1};
    return (bench_stats_t){.failures = 1};
  }
  pthread_rwlock_t rwlock = PTHREAD_RWLOCK_INITIALIZER;
  writer_thread_arg_t writer = {.ctx = ctx,
                                .writes = writes,
                                .entries = entries,
                                .dimension = dimension,
                                .latencies = write_latencies,
                                .rwlock = &rwlock};
  pthread_t writer_thread;
  double writer_wall_start = monotonic_seconds();
  double writer_cpu_start = process_cpu_seconds();
  if (pthread_create(&writer_thread, NULL, writer_thread_main, &writer) != 0) {
    pthread_rwlock_destroy(&rwlock);
    free(write_latencies);
    *writer_stats = (bench_stats_t){.failures = 1};
    return (bench_stats_t){.failures = 1};
  }
  bench_stats_t reads = run_query_benchmark(
      ctx, BENCH_MIXED_APPROX, queries, expected_ids, query_count, dimension,
      top_k, thread_count, total_segments, 0.0, &rwlock);
  pthread_join(writer_thread, NULL);
  pthread_rwlock_destroy(&rwlock);
  *writer_stats = summarize(write_latencies, writes, writer_wall_start,
                            writer_cpu_start, writer.failures, 0, 0);
  free(write_latencies);
  return reads;
}

static int populate(vub_ctx_t *ctx, int entries, int segments_per_entry,
                    int dimension) {
  float *vectors =
      malloc((size_t)segments_per_entry * (size_t)dimension * sizeof(*vectors));
  vub_segment_t *segments =
      calloc((size_t)segments_per_entry, sizeof(*segments));
  if (!vectors || !segments) {
    free(vectors);
    free(segments);
    return -1;
  }
  unsigned int seed = 0xC0FFEEU;
  int entry_idx, segment_idx;
  for (entry_idx = 0; entry_idx < entries; entry_idx++) {
    for (segment_idx = 0; segment_idx < segments_per_entry; segment_idx++) {
      float *vector = vectors + (size_t)segment_idx * (size_t)dimension;
      make_unit_vector(vector, dimension, &seed);
      int ordinal = entry_idx * segments_per_entry + segment_idx;
      segments[segment_idx] = (vub_segment_t){.vector = vector,
                                              .start_time = (float)ordinal,
                                              .end_time = (float)ordinal + 1.0f,
                                              .boost = 1.0f};
    }
    char id[64];
    snprintf(id, sizeof(id), "doc_%d", entry_idx);
    if (vub_insert_segments(ctx, id, segments, segments_per_entry, NULL, 0) !=
        0) {
      free(vectors);
      free(segments);
      return -1;
    }
  }
  free(vectors);
  free(segments);
  return 0;
}

static void compute_ground_truth(vub_ctx_t *ctx, const float *queries,
                                 int query_count, int dimension,
                                 int *expected_ids) {
  int q;
  for (q = 0; q < query_count; q++) {
    const float *query = queries + (size_t)q * (size_t)dimension;
    float best_score = -INFINITY;
    int best_entry = -1;
    int e, s, d;
    for (e = 0; e < ctx->current_count; e++) {
      for (s = 0; s < ctx->entries[e]->segment_count; s++) {
        vub_segment_t *segment = &ctx->entries[e]->segments[s];
        float score = 0.0f;
        for (d = 0; d < dimension; d++) {
          score += query[d] * segment->vector[d];
        }
        score *= segment->boost;
        if (score > best_score) {
          best_score = score;
          best_entry = e;
        }
      }
    }
    expected_ids[q] = best_entry;
  }
}

static void usage(const char *program) {
  fprintf(stderr,
          "usage: %s [--entries N] [--operations N] [--writes N] "
          "[--threads N] [--segments N] [--top-k N] [--dimension N] "
          "[--hnsw-m N] [--hnsw-ef-construction N] "
          "[--hnsw-ef-search N] [--hnsw-delta-limit N] [--scale-search]\n",
          program);
}

static char *create_benchmark_file(void) {
  const char *directory = getenv("TMPDIR");
  if (!directory || !directory[0]) {
    directory = "/tmp";
  }
  const char suffix[] = "/vub-matrix-XXXXXX";
  size_t length = strlen(directory);
  if (length > SIZE_MAX - sizeof(suffix)) {
    return NULL;
  }
  char *path = malloc(length + sizeof(suffix));
  if (!path) {
    return NULL;
  }
  memcpy(path, directory, length);
  memcpy(path + length, suffix, sizeof(suffix));
  int fd = mkstemp(path);
  if (fd < 0) {
    free(path);
    return NULL;
  }
  if (close(fd) != 0) {
    unlink(path);
    free(path);
    return NULL;
  }
  return path;
}

int main(int argc, char **argv) {
  setvbuf(stdout, NULL, _IOLBF, 0);
  int entries = 2000;
  int operations = 1000;
  int writes = 50;
  int threads = 4;
  int segments_per_entry = 2;
  int top_k = 5;
  int dimension = 128;
  int hnsw_m = 16;
  int hnsw_ef_construction = 100;
  int hnsw_ef_search = 64;
  int hnsw_delta_limit = 4096;
  int scale_search = 0;
  int i;
  for (i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--scale-search") == 0) {
      scale_search = 1;
      continue;
    }
    int *target = NULL;
    if (strcmp(argv[i], "--entries") == 0) {
      target = &entries;
    } else if (strcmp(argv[i], "--operations") == 0) {
      target = &operations;
    } else if (strcmp(argv[i], "--writes") == 0) {
      target = &writes;
    } else if (strcmp(argv[i], "--threads") == 0) {
      target = &threads;
    } else if (strcmp(argv[i], "--segments") == 0) {
      target = &segments_per_entry;
    } else if (strcmp(argv[i], "--top-k") == 0) {
      target = &top_k;
    } else if (strcmp(argv[i], "--dimension") == 0) {
      target = &dimension;
    } else if (strcmp(argv[i], "--hnsw-m") == 0) {
      target = &hnsw_m;
    } else if (strcmp(argv[i], "--hnsw-ef-construction") == 0) {
      target = &hnsw_ef_construction;
    } else if (strcmp(argv[i], "--hnsw-ef-search") == 0) {
      target = &hnsw_ef_search;
    } else if (strcmp(argv[i], "--hnsw-delta-limit") == 0) {
      target = &hnsw_delta_limit;
    } else {
      usage(argv[0]);
      return 2;
    }
    if (++i >= argc || !parse_positive_int(argv[i], target)) {
      usage(argv[0]);
      return 2;
    }
  }
  if (threads > operations) {
    threads = operations;
  }
  if (writes > INT_MAX - 16 || entries > INT_MAX - writes - 16 ||
      entries > INT_MAX / segments_per_entry ||
      (size_t)operations > SIZE_MAX / (size_t)dimension / sizeof(float)) {
    fprintf(stderr, "error: benchmark dimensions overflow\n");
    return 2;
  }

  vub_config_t config = {.dimension = dimension,
                         .max_entries = entries + writes + 16,
                         .metric = VUB_METRIC_COSINE,
                         .hnsw_m = hnsw_m,
                         .hnsw_ef_construction = hnsw_ef_construction,
                         .hnsw_ef_search = hnsw_ef_search,
                         .hnsw_delta_limit = hnsw_delta_limit};
  vub_ctx_t *ctx = vub_init(&config);
  if (!ctx) {
    fprintf(stderr, "error: vub_init failed\n");
    return 1;
  }

  double ingest_start = monotonic_seconds();
  double ingest_cpu = process_cpu_seconds();
  int populate_result = vub_begin_bulk_load(ctx);
  if (populate_result == 0) {
    populate_result = populate(ctx, entries, segments_per_entry, dimension);
  }
  double ingest_wall = monotonic_seconds() - ingest_start;
  printf("RESULT scenario=ingest operations=%d threads=1 parameter=%d "
         "throughput=%.2f avg_us=%.2f p50_us=0 p95_us=0 p99_us=0 "
         "cpu_s=%.6f wall_s=%.6f rss_kb=%ld recall_at_1=-1 failures=%d\n",
         entries, segments_per_entry, (double)entries / ingest_wall,
         ingest_wall * 1e6 / (double)entries,
         process_cpu_seconds() - ingest_cpu, ingest_wall, current_rss_kb(),
         populate_result != 0);
  if (populate_result != 0) {
    vub_destroy(ctx);
    return 1;
  }

  double compact_start = monotonic_seconds();
  double compact_cpu = process_cpu_seconds();
  int compact_result = vub_end_bulk_load(ctx);
  double compact_wall = monotonic_seconds() - compact_start;
  printf("RESULT scenario=index_compact operations=%d threads=1 parameter=%d "
         "throughput=%.2f avg_us=%.2f p50_us=0 p95_us=0 p99_us=0 "
         "cpu_s=%.6f wall_s=%.6f rss_kb=%ld recall_at_1=-1 failures=%d\n",
         entries * segments_per_entry, hnsw_ef_construction,
         compact_wall > 0.0
             ? (double)(entries * segments_per_entry) / compact_wall
             : 0.0,
         compact_wall * 1e6 / (double)(entries * segments_per_entry),
         process_cpu_seconds() - compact_cpu, compact_wall, current_rss_kb(),
         compact_result != 0);
  if (compact_result != 0) {
    vub_destroy(ctx);
    return 1;
  }

  float *queries =
      malloc((size_t)operations * (size_t)dimension * sizeof(*queries));
  int *expected_ids = malloc((size_t)operations * sizeof(*expected_ids));
  if (!queries || !expected_ids) {
    free(queries);
    free(expected_ids);
    vub_destroy(ctx);
    return 1;
  }
  unsigned int query_seed = 0x1234ABCDU;
  for (i = 0; i < operations; i++) {
    make_unit_vector(queries + (size_t)i * (size_t)dimension, dimension,
                     &query_seed);
  }
  compute_ground_truth(ctx, queries, operations, dimension, expected_ids);

  struct {
    bench_kind_t kind;
    const char *name;
  } query_cases[] = {{BENCH_EXACT, "exact"},
                     {BENCH_APPROX, "coarse_lsh"},
                     {BENCH_RECENT, "recent_exhaustive"},
                     {BENCH_SQ8, "sq8"}};
  int case_count = (int)(sizeof(query_cases) / sizeof(query_cases[0]));
  int total_segments = entries * segments_per_entry;
  int failed = 0;
  for (i = 0; i < case_count; i++) {
    if (scale_search && query_cases[i].kind != BENCH_EXACT) {
      continue;
    }
    bench_stats_t stats = run_query_benchmark(
        ctx, query_cases[i].kind, queries, expected_ids, operations, dimension,
        top_k, threads, total_segments, 0.0, NULL);
    print_result(query_cases[i].name, &stats, operations, threads, top_k);
    failed |= stats.failures != 0;
  }

  const int hnsw_search_widths[] = {32, 64, 128, 256};
  for (i = 0; i < 4; i++) {
    bench_stats_t stats = run_query_benchmark(
        ctx, BENCH_HNSW, queries, expected_ids, operations, dimension, top_k,
        threads, total_segments, (double)hnsw_search_widths[i], NULL);
    char scenario[64];
    snprintf(scenario, sizeof(scenario), "hnsw_ef_%d", hnsw_search_widths[i]);
    print_result(scenario, &stats, operations, threads, hnsw_search_widths[i]);
    failed |= stats.failures != 0;
  }

  if (!scale_search) {
    const double range_fractions[] = {0.001, 0.01, 0.1, 1.0};
    for (i = 0; i < 4; i++) {
      bench_stats_t stats = run_query_benchmark(
          ctx, BENCH_RANGE, queries, expected_ids, operations, dimension, top_k,
          threads, total_segments, range_fractions[i], NULL);
      char scenario[64];
      snprintf(scenario, sizeof(scenario), "range_%.3f", range_fractions[i]);
      print_result(scenario, &stats, operations, threads, range_fractions[i]);
      failed |= stats.failures != 0;
    }

    bench_stats_t mixed_writes;
    bench_stats_t mixed_reads = run_mixed_benchmark(
        ctx, queries, expected_ids, operations, dimension, top_k, threads,
        total_segments, writes, entries, &mixed_writes);
    print_result("mixed_read", &mixed_reads, operations, threads, writes);
    print_result("mixed_replace", &mixed_writes, writes, 1, threads);
    failed |= mixed_reads.failures != 0 || mixed_writes.failures != 0;

    bench_stats_t replacement =
        run_replacement_benchmark(ctx, writes, entries, dimension);
    print_result("replace", &replacement, writes, 1, 0.0);
    failed |= replacement.failures != 0;

    char *save_path = create_benchmark_file();
    double save_start = monotonic_seconds();
    double save_cpu = process_cpu_seconds();
    int save_result = save_path ? vub_save(ctx, save_path) : -1;
    failed |= save_result != 0;
    double save_wall = monotonic_seconds() - save_start;
    printf("RESULT scenario=save operations=1 threads=1 parameter=0 "
           "throughput=%.2f avg_us=%.2f p50_us=%.2f p95_us=%.2f p99_us=%.2f "
           "cpu_s=%.6f wall_s=%.6f rss_kb=%ld recall_at_1=-1 failures=%d\n",
           1.0 / save_wall, save_wall * 1e6, save_wall * 1e6, save_wall * 1e6,
           save_wall * 1e6, process_cpu_seconds() - save_cpu, save_wall,
           current_rss_kb(), save_result != 0);

    double load_start = monotonic_seconds();
    double load_cpu = process_cpu_seconds();
    int load_result = save_result == 0 ? vub_load(ctx, save_path) : -1;
    failed |= load_result != 0;
    double load_wall = monotonic_seconds() - load_start;
    printf("RESULT scenario=load operations=1 threads=1 parameter=0 "
           "throughput=%.2f avg_us=%.2f p50_us=%.2f p95_us=%.2f p99_us=%.2f "
           "cpu_s=%.6f wall_s=%.6f rss_kb=%ld recall_at_1=-1 failures=%d\n",
           1.0 / load_wall, load_wall * 1e6, load_wall * 1e6, load_wall * 1e6,
           load_wall * 1e6, process_cpu_seconds() - load_cpu, load_wall,
           current_rss_kb(), load_result != 0);
    if (save_path) {
      failed |= unlink(save_path) != 0;
      free(save_path);
    }
  }

  free(queries);
  free(expected_ids);
  vub_destroy(ctx);
  return failed ? 1 : 0;
}
