#include "vub_engine.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define READER_COUNT 4
#define READER_ITERATIONS 2000
#define WRITER_ITERATIONS 500

typedef struct {
  vub_ctx_t *ctx;
  const float *vector;
  pthread_rwlock_t *rwlock; /* NULL for lock-free read-only test */
  int failures;
} thread_arg_t;

static void *reader_main(void *opaque) {
  thread_arg_t *arg = (thread_arg_t *)opaque;
  int i;
  for (i = 0; i < READER_ITERATIONS; i++) {
    const char *tag = (i & 2) ? "tag_a" : NULL;
    if (arg->rwlock) {
      pthread_rwlock_rdlock(arg->rwlock);
    }
    vub_query_result_t result = {0};
    int count = (i & 1) ? vub_query_hnsw(arg->ctx, arg->vector, tag, 1, &result)
                        : vub_query(arg->ctx, arg->vector, tag, 1, &result);
    if (arg->rwlock) {
      pthread_rwlock_unlock(arg->rwlock);
    }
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
    vub_segment_t segment = {
        .vector = (float *)arg->vector, .boost = 1.0f, .tag = "tag_a"};
    pthread_rwlock_wrlock(arg->rwlock);
    int rc = vub_insert_segments(arg->ctx, "shared", &segment, 1, metadata,
                                 (int)sizeof(metadata));
    pthread_rwlock_unlock(arg->rwlock);
    if (rc != 1) {
      __atomic_add_fetch(&arg->failures, 1, __ATOMIC_RELAXED);
    }
  }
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
  vub_segment_t segment = {.vector = vector, .boost = 1.0f, .tag = "tag_a"};
  int seeded = vub_insert_segments(ctx, "shared", &segment, 1, NULL, 0) == 0 &&
               vub_compact_index(ctx) == 0;
  check(seeded, 2, "seeds and compacts the shared entry");

  /* 1. pure lock-free concurrent readers including tag-filtered queries */
  thread_arg_t lockfree_arg = {
      .ctx = ctx, .vector = vector, .rwlock = NULL, .failures = 0};
  pthread_t readers[READER_COUNT];
  int created = 1;
  int i;
  for (i = 0; i < READER_COUNT; i++) {
    if (pthread_create(&readers[i], NULL, reader_main, &lockfree_arg) != 0) {
      created = 0;
      break;
    }
  }
  for (i = 0; i < READER_COUNT && created; i++) {
    pthread_join(readers[i], NULL);
  }
  check(created &&
            __atomic_load_n(&lockfree_arg.failures, __ATOMIC_RELAXED) == 0,
        3, "completes lock-free concurrent filtered and unfiltered queries");

  /* 2. caller-synchronized concurrent readers and writer */
  pthread_rwlock_t rwlock = PTHREAD_RWLOCK_INITIALIZER;
  thread_arg_t synced_arg = {
      .ctx = ctx, .vector = vector, .rwlock = &rwlock, .failures = 0};
  pthread_t writer;
  created = 1;
  for (i = 0; i < READER_COUNT; i++) {
    if (pthread_create(&readers[i], NULL, reader_main, &synced_arg) != 0) {
      created = 0;
      break;
    }
  }
  int readers_created = i;
  if (created && pthread_create(&writer, NULL, writer_main, &synced_arg) != 0) {
    created = 0;
  }
  check(created, 4, "starts caller-synced concurrent readers and writer");

  for (i = 0; i < readers_created; i++) {
    pthread_join(readers[i], NULL);
  }
  if (created) {
    pthread_join(writer, NULL);
  }
  pthread_rwlock_destroy(&rwlock);
  check(created && __atomic_load_n(&synced_arg.failures, __ATOMIC_RELAXED) == 0,
        5, "completes caller-synced queries and replacements consistently");

  vub_query_result_t final_result = {0};
  int final_count = vub_query(ctx, vector, NULL, 1, &final_result);
  int final_entries = vub_count(ctx);
  check(final_count == 1 && final_entries == 1, 6,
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
  check(contexts_ok, 7, "switches safely between contexts on one thread");
  vub_query_result_free(&first_result);
  vub_query_result_free(&second_result);

  vub_destroy(second);
  vub_destroy(ctx);
  return !seeded || !created || lockfree_arg.failures != 0 ||
         synced_arg.failures != 0 || final_count != 1 || final_entries != 1 ||
         !contexts_ok;
}
