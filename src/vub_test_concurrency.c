#include "vub_engine.h"
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define READER_COUNT 4
#define READER_ITERATIONS 2000
#define WRITER_ITERATIONS 500

typedef struct {
  vub_ctx_t *ctx;
  const float *vector;
  int failures;
} thread_arg_t;

typedef struct {
  vub_ctx_t *ctx;
  vub_segment_t *segments;
  int segment_count;
  int started;
  int done;
  int result;
} bulk_writer_arg_t;

static void *reader_main(void *opaque) {
  thread_arg_t *arg = (thread_arg_t *)opaque;
  int i;
  for (i = 0; i < READER_ITERATIONS; i++) {
    vub_query_result_t result = {0};
    int count = (i & 1)
                    ? vub_query_hnsw(arg->ctx, arg->vector, NULL, 1, &result)
                    : vub_query(arg->ctx, arg->vector, NULL, 1, &result);
    if (count != 1 || !result.id || strcmp(result.id, "shared") != 0) {
      __atomic_add_fetch(&arg->failures, 1, __ATOMIC_RELAXED);
    }
    if (count > 0) {
      vub_query_result_free(&result);
    }
  }
  return NULL;
}

static void *writer_main(void *opaque) {
  thread_arg_t *arg = (thread_arg_t *)opaque;
  int i;
  for (i = 0; i < WRITER_ITERATIONS; i++) {
    uint8_t metadata[sizeof(i)];
    memcpy(metadata, &i, sizeof(i));
    vub_segment_t segment = {.vector = (float *)arg->vector, .boost = 1.0f};
    if (vub_insert_segments(arg->ctx, "shared", &segment, 1, metadata,
                            (int)sizeof(metadata)) != 1) {
      __atomic_add_fetch(&arg->failures, 1, __ATOMIC_RELAXED);
    }
  }
  return NULL;
}

static void *bulk_writer_main(void *opaque) {
  bulk_writer_arg_t *arg = (bulk_writer_arg_t *)opaque;
  __atomic_store_n(&arg->started, 1, __ATOMIC_RELEASE);
  arg->result = vub_insert_segments(arg->ctx, "bulk", arg->segments,
                                    arg->segment_count, NULL, 0);
  __atomic_store_n(&arg->done, 1, __ATOMIC_RELEASE);
  return NULL;
}

static void check(int condition, int number, const char *description) {
  printf("%s %d - %s\n", condition ? "ok" : "not ok", number, description);
}

int main(void) {
  printf("1..7\n");
  vub_config_t config = {
      .dimension = 16, .max_entries = 128, .metric = VUB_METRIC_COSINE};
  vub_ctx_t *ctx = vub_init(&config);
  check(ctx != NULL, 1, "initializes the shared context");
  if (!ctx)
    return 1;

  float vector[16] = {0};
  vector[0] = 1.0f;
  vub_segment_t segment = {.vector = vector, .boost = 1.0f};
  int seeded = vub_insert_segments(ctx, "shared", &segment, 1, NULL, 0) == 0;
  check(seeded, 2, "seeds the concurrently accessed entry");

  thread_arg_t arg = {.ctx = ctx, .vector = vector, .failures = 0};
  pthread_t readers[READER_COUNT];
  pthread_t writer;
  int created = 1;
  int i;
  for (i = 0; i < READER_COUNT; i++) {
    if (pthread_create(&readers[i], NULL, reader_main, &arg) != 0) {
      created = 0;
      break;
    }
  }
  int readers_created = i;
  if (created && pthread_create(&writer, NULL, writer_main, &arg) != 0) {
    created = 0;
  }
  check(created, 3, "starts concurrent readers and writer");

  for (i = 0; i < readers_created; i++) {
    pthread_join(readers[i], NULL);
  }
  if (created) {
    pthread_join(writer, NULL);
  }
  check(
      created && __atomic_load_n(&arg.failures, __ATOMIC_RELAXED) == 0, 4,
      "completes concurrent exact/HNSW queries and replacements consistently");

  vub_query_result_t final_result = {0};
  int final_count = vub_query(ctx, vector, NULL, 1, &final_result);
  check(final_count == 1 && ctx->current_count == 1, 5,
        "retains one valid final entry");
  vub_query_results_free(&final_result, final_count);

  vub_ctx_t *second = vub_init(&config);
  int contexts_ok = second && vub_insert_segments(second, "second", &segment, 1,
                                                  NULL, 0) == 0;
  vub_query_result_t first_result = {0};
  vub_query_result_t second_result = {0};
  contexts_ok = contexts_ok &&
                vub_query(ctx, vector, NULL, 1, &first_result) == 1 &&
                vub_query(second, vector, NULL, 1, &second_result) == 1;
  check(contexts_ok, 6, "switches safely between RCU contexts on one thread");
  vub_query_result_free(&first_result);
  vub_query_result_free(&second_result);

  const int bulk_segment_count = 8192;
  vub_segment_t *bulk_segments =
      calloc((size_t)bulk_segment_count, sizeof(*bulk_segments));
  int progress_ok = bulk_segments != NULL;
  for (i = 0; progress_ok && i < bulk_segment_count; i++) {
    bulk_segments[i].vector = vector;
    bulk_segments[i].boost = 1.0f;
  }
  bulk_writer_arg_t bulk = {.ctx = ctx,
                            .segments = bulk_segments,
                            .segment_count = bulk_segment_count};
  pthread_t bulk_writer;
  int bulk_created =
      progress_ok &&
      pthread_create(&bulk_writer, NULL, bulk_writer_main, &bulk) == 0;
  while (bulk_created && !__atomic_load_n(&bulk.started, __ATOMIC_ACQUIRE)) {
    sched_yield();
  }

  int observed_writer_lock = 0;
  while (bulk_created && !__atomic_load_n(&bulk.done, __ATOMIC_ACQUIRE)) {
    int lock_result = pthread_mutex_trylock(&ctx->writer_mutex);
    if (lock_result == EBUSY) {
      observed_writer_lock = 1;
      break;
    }
    if (lock_result == 0) {
      pthread_mutex_unlock(&ctx->writer_mutex);
    }
    sched_yield();
  }

  vub_query_result_t progress_result = {0};
  int progress_count = observed_writer_lock
                           ? vub_query(ctx, vector, NULL, 1, &progress_result)
                           : -1;
  progress_ok = bulk_created && observed_writer_lock && progress_count == 1 &&
                !__atomic_load_n(&bulk.done, __ATOMIC_ACQUIRE);
  vub_query_results_free(&progress_result,
                         progress_count > 0 ? progress_count : 0);
  if (bulk_created) {
    pthread_join(bulk_writer, NULL);
    progress_ok = progress_ok && bulk.result == 0;
  }
  free(bulk_segments);
  check(progress_ok, 7,
        "reader completes while a writer holds the mutation lock");

  vub_destroy(second);
  vub_destroy(ctx);
  return !seeded || !created || arg.failures != 0 || final_count != 1 ||
         !contexts_ok || !progress_ok;
}
