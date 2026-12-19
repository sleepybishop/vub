#include "vub_arena.h"
#include "vub_engine.h"
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int tests, failures;
static void check(int okay, const char *message) {
  printf("%s %d - %s\n", okay ? "ok" : "not ok", ++tests, message);
  failures += !okay;
}

/* fail every allocation boundary in turn without changing production APIs */
static int fail_allocation, allocation_count;
void *__real_malloc(size_t);
void *__real_calloc(size_t, size_t);
void *__wrap_malloc(size_t n) {
  if (fail_allocation && ++allocation_count == fail_allocation)
    return NULL;
  return __real_malloc(n);
}
void *__wrap_calloc(size_t n, size_t s) {
  if (fail_allocation && ++allocation_count == fail_allocation)
    return NULL;
  return __real_calloc(n, s);
}
static void fail_at(int n) {
  allocation_count = 0;
  fail_allocation = n;
}
static void stop_failure(void) { fail_allocation = 0; }

static int io_failure, observed_fd = -1, observed_closes;
static int synchronize_saves, opened_saves;
static pthread_mutex_t save_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t save_cond = PTHREAD_COND_INITIALIZER;
FILE *__real_fdopen(int, const char *);
int __real_fclose(FILE *);
int __real_fflush(FILE *);
int __real_fsync(int);
FILE *__wrap_fdopen(int fd, const char *mode) {
  if (io_failure)
    observed_fd = fd;
  if (io_failure == 3) {
    errno = ENOMEM;
    return NULL;
  }
  FILE *f = __real_fdopen(fd, mode);
  if (synchronize_saves && f) {
    pthread_mutex_lock(&save_mutex);
    opened_saves++;
    pthread_cond_broadcast(&save_cond);
    while (opened_saves < 2)
      pthread_cond_wait(&save_cond, &save_mutex);
    pthread_mutex_unlock(&save_mutex);
  }
  return f;
}
int __wrap_fclose(FILE *f) {
  if (io_failure)
    observed_closes++;
  int rc = __real_fclose(f);
  if (io_failure == 4) {
    errno = EIO;
    return EOF;
  }
  return rc;
}
int __wrap_fflush(FILE *f) {
  if (io_failure == 2) {
    errno = ENOSPC;
    return EOF;
  }
  return __real_fflush(f);
}
int __wrap_fsync(int fd) {
  if (io_failure == 1) {
    errno = EIO;
    return -1;
  }
  return __real_fsync(fd);
}

static vub_ctx_t *context(int capacity) {
  vub_config_t cfg = {
      .dimension = 2, .max_entries = capacity, .metric = VUB_METRIC_EUCLIDEAN};
  return vub_init(&cfg);
}
static int insert(vub_ctx_t *c, const char *id, float x) {
  float v[2] = {x, 0};
  vub_segment_t s = {.vector = v, .boost = 1, .tag = "body"};
  return vub_insert_segments(c, id, &s, 1, NULL, 0);
}
static int match(vub_ctx_t *c, uint32_t hash, const char *id) {
  vub_seq_event_t e = {.feature_hash = hash, .timestamp = 1};
  vub_query_result_t r = {0};
  int n = vub_match_sequence(c, &e, 1, 1, 1, &r);
  int okay = id ? n == 1 && r.id && strcmp(r.id, id) == 0 : n == 0;
  vub_query_results_free(&r, n);
  return okay;
}
static int query(vub_ctx_t *c, int mode, const char *id, float x) {
  float v[2] = {x, 0};
  vub_query_result_t r = {0};
  int n;
  switch (mode) {
  case 0:
    n = vub_query(c, v, NULL, 1, &r);
    break;
  case 1:
    n = vub_query_hnsw(c, v, NULL, 1, &r);
    break;
  case 2:
    n = vub_query_recent(c, v, NULL, 1, 0, &r);
    break;
  case 3:
    n = vub_query_sq8(c, v, NULL, 1, &r);
    break;
  default:
    n = vub_query_range(c, v, 0, 2, NULL, 1, &r);
    break;
  }
  int okay = id ? n == 1 && r.id && strcmp(r.id, id) == 0 : n == 0;
  vub_query_results_free(&r, n);
  return okay;
}

static int delta_reuse(void) {
  vub_ctx_t *c = context(2);
  if (!c)
    return 0;
  int okay = insert(c, "a", 0) == 0 && insert(c, "b", 1) == 0 &&
             vub_compact_index(c) == 0;
  for (int i = 0; i < 64 && okay; i++) {
    /* alternate deleting the last slot and moving another queued entry */
    const char *id = (i & 1) ? "a" : "b";
    okay = vub_delete(c, id) == 0 && insert(c, id, (float)(i & 1)) == 0;
    float v[2] = {0, 0};
    vub_query_result_t r[3] = {{0}};
    int n = vub_query_hnsw(c, v, NULL, 3, r);
    okay &= n == 2 && strcmp(r[0].id, r[1].id) != 0 &&
            vub_pending_hnsw_nodes(c) <= 2;
    vub_query_results_free(r, n);
  }
  vub_destroy(c);
  return okay;
}

static int colliding_ids(void) {
  const char *a = "doc-106042", *b = "doc-227633";
  vub_ctx_t *c = context(3);
  if (!c)
    return 0;
  int okay = insert(c, a, 0) == 0 && insert(c, "remove", 1) == 0 &&
             insert(c, b, 2) == 0 && vub_delete(c, "remove") == 0;
  okay &= vub_find(c, a) && vub_find(c, b) && insert(c, a, 3) == 1 &&
          vub_count(c) == 2 && vub_delete(c, b) == 0 && vub_find(c, a);
  vub_destroy(c);
  return okay;
}

static int recent_order_is(vub_ctx_t *c, const char *const *ids, int expected) {
  float q[2] = {0, 0};
  vub_query_result_t results[8] = {{0}};
  int n = vub_query_recent(c, q, NULL, 8, 0.0f, results);
  int okay = n == expected;
  for (int i = 0; i < n && okay; i++) {
    okay &= results[i].id && strcmp(results[i].id, ids[i]) == 0;
  }
  vub_query_results_free(results, n);
  return okay;
}

static int recent_is(vub_ctx_t *c, const char *id) {
  float q[2] = {0, 0};
  vub_query_result_t result = {0};
  int n = vub_query_recent(c, q, NULL, 1, 0.1f, &result);
  int okay = id ? n == 1 && strcmp(result.id, id) == 0 : n == 0;
  vub_query_results_free(&result, n);
  return okay;
}

static int recent_slot_reuse(void) {
  vub_ctx_t *c = context(8);
  if (!c)
    return 0;
  int born[8] = {0};
  unsigned int state = 17;
  int okay = 1;
  for (int turn = 1; turn <= 512 && okay; turn++) {
    state = state * 1664525U + 1013904223U;
    int key = (int)((state >> 16) % 8);
    char id[32];
    snprintf(id, sizeof(id), "entry-%d", key);
    if (born[key] && (state & 1)) {
      okay = vub_delete(c, id) == 0;
      born[key] = 0;
    } else {
      okay = insert(c, id, 0) == (born[key] ? 1 : 0);
      if (!born[key])
        born[key] = turn;
    }
    int order[8];
    int count = 0;
    for (int i = 0; i < 8; i++) {
      if (born[i]) {
        int pos = count++;
        while (pos > 0 && born[i] > born[order[pos - 1]]) {
          order[pos] = order[pos - 1];
          pos--;
        }
        order[pos] = i;
      }
    }
    char names[8][32];
    const char *expected[8];
    for (int i = 0; i < count; i++) {
      snprintf(names[i], sizeof(names[i]), "entry-%d", order[i]);
      expected[i] = names[i];
    }
    okay &= recent_is(c, count > 0 ? expected[0] : NULL) &&
            recent_order_is(c, expected, count);
  }
  vub_destroy(c);
  return okay;
}

static int recent_snapshots(const char *path) {
  vub_ctx_t *c = context(8), *loaded = context(8);
  if (!c || !loaded) {
    vub_destroy(c);
    vub_destroy(loaded);
    return 0;
  }
  const char *two_newest[] = {"newest", "middle"};
  const char *staged_pair[] = {"staged", "middle"};
  int okay = insert(c, "oldest", 0) == 0 && insert(c, "middle", 0) == 0 &&
             insert(c, "newest", 0) == 0 && recent_is(c, "newest") &&
             vub_delete(c, "oldest") == 0 && recent_is(c, "newest") &&
             recent_order_is(c, two_newest, 2) && vub_compact_index(c) == 0 &&
             recent_is(c, "newest") && recent_order_is(c, two_newest, 2);
  okay &= vub_save(c, path) == 0 && vub_load(loaded, path) == 0 &&
          recent_is(loaded, "newest") && recent_order_is(loaded, two_newest, 2);
  okay &= vub_begin_bulk_load(c) == 0 && vub_delete(c, "newest") == 0 &&
          insert(c, "staged", 0) == 0 && recent_is(c, "newest") &&
          recent_order_is(c, two_newest, 2);
  okay &= vub_save(c, path) == 0 && vub_load(loaded, path) == 0 &&
          recent_is(loaded, "newest") && recent_order_is(loaded, two_newest, 2);
  fail_at(1);
  int rc = vub_end_bulk_load(c);
  stop_failure();
  okay &= rc == -2 && recent_is(c, "newest") && vub_end_bulk_load(c) == 0 &&
          recent_is(c, "staged") && recent_order_is(c, staged_pair, 2);
  /* verify heap eviction keeps the newer tie when a stronger older doc hits */
  float strong_vec[2] = {1, 0};
  vub_segment_t strong_seg = {.vector = strong_vec, .start_offset = 9};
  okay &= vub_delete(c, "staged") == 0 && vub_delete(c, "middle") == 0 &&
          vub_insert_segments(c, "best-old", &strong_seg, 1, NULL, 0) == 0 &&
          insert(c, "tie-old", 0) == 0 && insert(c, "tie-new", 0) == 0;
  vub_query_result_t top2[2] = {{0}};
  int top2_count = vub_query_recent(c, strong_vec, NULL, 2, 0.0f, top2);
  okay &= top2_count == 2 && strcmp(top2[0].id, "best-old") == 0 &&
          strcmp(top2[1].id, "tie-new") == 0;
  vub_query_results_free(top2, top2_count);
  okay &= vub_delete(c, "best-old") == 0 && vub_delete(c, "tie-old") == 0 &&
          vub_delete(c, "tie-new") == 0;
  float vector[2] = {0, 0};
  vub_segment_t segment = {.vector = vector, .start_offset = 7};
  okay &= insert(c, "middle", 0) == 0 && insert(c, "staged", 0) == 0 &&
          insert(c, "middle", 0) == 1 &&
          vub_append_segment(c, "middle", &segment) == 0 &&
          recent_is(c, "staged") && vub_delete(c, "staged") == 0;
  vub_query_result_t segs[2] = {{0}};
  int seg_count = vub_query_recent(c, vector, NULL, 2, 0.0f, segs);
  okay &=
      seg_count == 2 && segs[0].start_offset == 7 && segs[1].start_offset == 0;
  vub_query_results_free(segs, seg_count);
  okay &= recent_is(c, "middle") && vub_delete(c, "middle") == 0 &&
          recent_is(c, NULL);
  vub_seq_event_t event = {.feature_hash = 7, .timestamp = 1};
  okay &= vub_insert_sequence(c, "sequence", &event, 1) == 0 &&
          insert(c, "reused", 0) == 0 && recent_is(c, "reused") &&
          vub_delete(c, "sequence") == 0 && recent_is(c, "reused");
  vub_destroy(loaded);
  vub_destroy(c);
  return okay;
}

static int bulk_visibility(const char *path) {
  vub_ctx_t *c = context(8), *loaded = context(8);
  if (!c || !loaded) {
    vub_destroy(c);
    vub_destroy(loaded);
    return 0;
  }
  vub_seq_event_t e = {.feature_hash = 7, .timestamp = 1};
  int okay = insert(c, "old", 0) == 0 &&
             vub_insert_sequence(c, "old-sequence", &e, 1) == 0 &&
             vub_compact_index(c) == 0 && insert(c, "delta-old", 0.5f) == 0;
  for (int n = 1; n <= 5; n++) {
    fail_at(n);
    int rc = vub_begin_bulk_load(c);
    stop_failure();
    okay &= rc == -2 && vub_end_bulk_load(c) == -1 &&
            query(c, 1, "delta-old", 0.5f);
  }
  okay &= vub_begin_bulk_load(c) == 0;
  okay &= vub_delete(c, "old") == 0 && vub_delete(c, "old-sequence") == 0 &&
          insert(c, "new", 1) == 0;
  e.feature_hash = 9;
  okay &= vub_insert_sequence(c, "new-sequence", &e, 1) == 0;
  for (int m = 0; m < 5; m++)
    okay &= query(c, m, "old", 0);
  okay &= vub_count(c) == 3 && vub_find(c, "old") && !vub_find(c, "new") &&
          match(c, 7, "old-sequence") && match(c, 9, NULL);
  okay &= vub_save(c, path) == 0 && vub_load(loaded, path) == 0 &&
          vub_find(loaded, path ? "old" : "") && !vub_find(loaded, "new");
  /* fail both stages, including after building HNSW with an entry whose flags
   * are shared with the published delta; retry must preserve that delta too */
  int published = 0, rejected = 0;
  for (int n = 1; n < 100 && okay; n++) {
    fail_at(n);
    int rc = vub_end_bulk_load(c);
    stop_failure();
    if (rc == 0) {
      published = 1;
      break;
    }
    rejected++;
    okay &= rc == -2 && query(c, 1, "old", 0) &&
            query(c, 1, "delta-old", 0.5f) && match(c, 7, "old-sequence");
  }
  okay &=
      published && rejected >= 8 && !vub_find(c, "old") && vub_find(c, "new");
  for (int m = 0; m < 5; m++)
    okay &= query(c, m, "new", 1);
  okay &= match(c, 7, NULL) && match(c, 9, "new-sequence");
  /* deleting the only published entry was the original NULL dereference */
  okay &= vub_delete(c, "delta-old") == 0 &&
          vub_delete(c, "new-sequence") == 0 && vub_begin_bulk_load(c) == 0 &&
          vub_delete(c, "new") == 0 && query(c, 0, "new", 1) &&
          vub_end_bulk_load(c) == 0 && query(c, 0, NULL, 0);
  /* replacement and append also remain private */
  okay &= insert(c, "replace", 0) == 0 && vub_begin_bulk_load(c) == 0 &&
          insert(c, "replace", 1) == 1;
  float v[2] = {2, 0};
  vub_segment_t s = {.vector = v, .boost = 1};
  okay &= vub_append_segment(c, "replace", &s) == 0 &&
          vub_find(c, "replace")->segment_count == 1 &&
          vub_find(c, "replace")->segments[0].vector[0] == 0 &&
          vub_end_bulk_load(c) == 0 &&
          vub_find(c, "replace")->segment_count == 2;
  vub_destroy(loaded);
  vub_destroy(c);
  return okay;
}

static int load_failures(const char *path) {
  vub_ctx_t *fixture = context(8), *c = context(8);
  if (!fixture || !c) {
    vub_destroy(fixture);
    vub_destroy(c);
    return 0;
  }
  vub_seq_event_t e = {.feature_hash = 7, .timestamp = 1};
  int okay = insert(c, "original", 0) == 0 &&
             vub_insert_sequence(c, "original-seq", &e, 1) == 0 &&
             vub_compact_index(c) == 0 && insert(fixture, "loaded", 1) == 0 &&
             insert(fixture, "loaded-second", 2) == 0;
  e.feature_hash = 9;
  okay &= vub_insert_sequence(fixture, "loaded-seq", &e, 1) == 0 &&
          vub_save(fixture, path) == 0;
  int success = 0, rejected = 0;
  for (int n = 1; n < 100 && okay; n++) {
    fail_at(n);
    int rc = vub_load(c, path);
    stop_failure();
    if (rc == 0) {
      success = 1;
      break;
    }
    rejected++;
    okay &= vub_count(c) == 2 && vub_find(c, "original") &&
            !vub_find(c, "loaded") && query(c, 0, "original", 0) &&
            query(c, 1, "original", 0) && match(c, 7, "original-seq");
  }
  okay &= success && rejected >= 8 && query(c, 1, "loaded", 1) &&
          match(c, 9, "loaded-seq");
  vub_destroy(fixture);
  vub_destroy(c);
  return okay;
}

static int sequence_failures(void) {
  int okay = 1;
  for (int operation = 0; operation < 3; operation++) {
    vub_ctx_t *c = context(4);
    if (!c)
      return 0;
    vub_seq_event_t a = {.feature_hash = 1, .timestamp = 1};
    vub_seq_event_t b = {.feature_hash = 2, .timestamp = 1};
    okay &= vub_insert_sequence(c, "a", &a, 1) == 0 &&
            vub_insert_sequence(c, "b", &b, 1) == 0;
    int success = 0, rejected = 0;
    for (int n = 1; n < 20 && okay; n++) {
      fail_at(n);
      int rc = operation == 0   ? vub_delete(c, "a")
               : operation == 1 ? vub_insert_sequence(c, "a", &b, 1)
                                : insert(c, "a", 0);
      stop_failure();
      if (rc >= 0) {
        success = 1;
        break;
      }
      rejected++;
      okay &= vub_count(c) == 2 && match(c, 1, "a") && match(c, 2, "b");
    }
    okay &= success && rejected >= 3 && match(c, 1, NULL);
    if (operation == 0)
      okay &= match(c, 2, "b") && vub_count(c) == 1;
    vub_destroy(c);
  }
  return okay;
}

static int save_failures(const char *path) {
  vub_ctx_t *c = context(2), *loaded = context(2);
  if (!c || !loaded) {
    vub_destroy(c);
    vub_destroy(loaded);
    return 0;
  }
  int okay = insert(c, "kept", 0) == 0 && vub_save(c, path) == 0 &&
             insert(c, "new", 1) == 0;
  for (int i = 1; i <= 4; i++) {
    io_failure = i;
    observed_fd = -1;
    observed_closes = 0;
    int rc = vub_save(c, path);
    io_failure = 0;
    okay &= rc < 0 && observed_fd >= 0 && fcntl(observed_fd, F_GETFD) == -1 &&
            errno == EBADF && observed_closes == (i == 3 ? 0 : 1);
    okay &= vub_load(loaded, path) == 0 && vub_count(loaded) == 1 &&
            vub_find(loaded, "kept") && !vub_find(loaded, "new");
  }
  vub_destroy(c);
  vub_destroy(loaded);
  return okay;
}

typedef struct {
  vub_ctx_t *ctx;
  const char *path;
  int rc;
} save_arg_t;
static void *save_thread(void *p) {
  save_arg_t *arg = p;
  arg->rc = vub_save(arg->ctx, arg->path);
  return NULL;
}
static int concurrent_saves(const char *path) {
  vub_ctx_t *a = context(2), *b = context(2), *loaded = context(2);
  if (!a || !b || !loaded) {
    vub_destroy(a);
    vub_destroy(b);
    vub_destroy(loaded);
    return 0;
  }
  int okay = insert(a, "a", 0) == 0;
  save_arg_t args[2] = {{a, path, -1}, {b, path, -1}};
  pthread_t threads[2];
  synchronize_saves = 1;
  opened_saves = 0;
  int first = pthread_create(&threads[0], NULL, save_thread, &args[0]);
  int second = first == 0
                   ? pthread_create(&threads[1], NULL, save_thread, &args[1])
                   : -1;
  if (second != 0) {
    pthread_mutex_lock(&save_mutex);
    opened_saves = 2;
    pthread_cond_broadcast(&save_cond);
    pthread_mutex_unlock(&save_mutex);
  }
  if (first == 0)
    pthread_join(threads[0], NULL);
  if (second == 0)
    pthread_join(threads[1], NULL);
  synchronize_saves = 0;
  okay &= first == 0 && second == 0 && args[0].rc == 0 && args[1].rc == 0 &&
          vub_load(loaded, path) == 0 &&
          (vub_count(loaded) == 0 || vub_find(loaded, "a"));
  vub_destroy(a);
  vub_destroy(b);
  vub_destroy(loaded);
  return okay;
}

static int arena_sizes_and_rewind(void) {
  vub_arena_t *a = vub_arena_create(128);
  if (!a)
    return 0;
  void *first = vub_arena_alloc(a, 3);
  void *huge = vub_arena_alloc(a, SIZE_MAX - 15);
  void *second = vub_arena_alloc(a, 5);
  int okay = first && !huge && second && first != second &&
             ((uintptr_t)first & (VUB_ARENA_ALIGN - 1U)) == 0 &&
             ((uintptr_t)second & (VUB_ARENA_ALIGN - 1U)) == 0;
  vub_arena_mark_t mark = vub_arena_mark(a);
  void *spilled = vub_arena_alloc(a, 256);
  okay &= spilled != NULL && a->current_page != mark.page;
  vub_arena_rewind(a, mark);
  okay &= a->current_page == mark.page &&
          a->current_page->offset == mark.offset &&
          a->current_page->next == NULL;
  vub_arena_destroy(a);
  return okay;
}

static int result_materialization_oom(void) {
  vub_ctx_t *c = context(4);
  if (!c)
    return 0;
  float v0[2] = {0.0f, 0.0f};
  float v1[2] = {1.0f, 0.0f};
  uint8_t meta[4] = {1, 2, 3, 4};
  vub_segment_t s0 = {.vector = v0, .boost = 1.0f};
  vub_segment_t s1 = {.vector = v1, .boost = 1.0f};
  int okay = vub_insert_segments(c, "d0", &s0, 1, meta, 4) == 0 &&
             vub_insert_segments(c, "d1", &s1, 1, meta, 4) == 0;

  int saw_oom = 0, saw_ok = 0;
  for (int n = 1; n < 20 && okay; n++) {
    vub_query_result_t results[2] = {{0}};
    fail_at(n);
    int rc = vub_query(c, v0, NULL, 2, results);
    stop_failure();
    if (rc == 2) {
      saw_ok = 1;
      vub_query_results_free(results, rc);
      break;
    }
    saw_oom++;
    okay &= rc == -2 && results[0].id == NULL && results[0].metadata == NULL;
  }
  okay &= saw_ok && saw_oom >= 2;

  vub_seq_event_t ev = {.feature_hash = 42, .timestamp = 1.0f};
  okay &= vub_insert_sequence(c, "s0", &ev, 1) == 0 &&
          vub_insert_sequence(c, "s1", &ev, 1) == 0;
  saw_oom = 0;
  saw_ok = 0;
  for (int n = 1; n < 20 && okay; n++) {
    vub_query_result_t results[2] = {{0}};
    fail_at(n);
    int rc = vub_match_sequence(c, &ev, 1, 1.0f, 2, results);
    stop_failure();
    if (rc == 2) {
      saw_ok = 1;
      vub_query_results_free(results, rc);
      break;
    }
    saw_oom++;
    okay &= rc == -2 && results[0].id == NULL;
  }
  okay &= saw_ok && saw_oom >= 1;
  vub_destroy(c);
  return okay;
}

static int tag_padding_and_nonregular_load(const char *dir, const char *path) {
  vub_ctx_t *c = context(4), *loaded = context(4);
  if (!c || !loaded) {
    vub_destroy(c);
    vub_destroy(loaded);
    return 0;
  }
  float v[2] = {1.0f, 0.0f};
  vub_segment_t seg = {.vector = v, .boost = 1.0f};
  memset(seg.tag, 0x5A, sizeof(seg.tag));
  memcpy(seg.tag, "tag", 4);
  int okay = vub_insert_segments(c, "padded", &seg, 1, NULL, 0) == 0;
  vub_entry_t *stored = vub_find(c, "padded");
  okay &= stored && strcmp(stored->segments[0].tag, "tag") == 0;
  for (size_t i = 4; okay && i < sizeof(stored->segments[0].tag); i++) {
    okay &= stored->segments[0].tag[i] == '\0';
  }
  okay &= vub_save(c, path) == 0;
  FILE *f = fopen(path, "rb");
  if (!f) {
    okay = 0;
  } else {
    int ch;
    while ((ch = fgetc(f)) != EOF) {
      if (ch == 0x5A) {
        okay = 0;
        break;
      }
    }
    fclose(f);
  }
  okay &= vub_load(loaded, path) == 0 && vub_find(loaded, "padded") != NULL;
  okay &= vub_load(loaded, dir) == -2 && vub_count(loaded) == 1 &&
          vub_find(loaded, "padded") != NULL;
  vub_destroy(loaded);
  vub_destroy(c);
  return okay;
}

static int stale_delete_and_delta_churn(void) {
  vub_config_t cfg = {.dimension = 2,
                      .max_entries = 64,
                      .metric = VUB_METRIC_EUCLIDEAN,
                      .hnsw_m = 4,
                      .hnsw_ef_construction = 16,
                      .hnsw_ef_search = 16,
                      .hnsw_delta_limit = 8};
  vub_ctx_t *c = vub_init(&cfg);
  if (!c) {
    return 0;
  }
  int okay = 1;
  for (int i = 0; i < 16 && okay; i++) {
    char id[32];
    snprintf(id, sizeof(id), "d_%d", i);
    okay &= insert(c, id, (float)i) == 0;
  }
  okay &= vub_compact_index(c) == 0 && vub_pending_hnsw_nodes(c) == 0;
  /* tail deletes leave hnsw_delta_nodes at 0 while accumulating stale nodes */
  for (int i = 15; i >= 6 && okay; i--) {
    char id[32];
    snprintf(id, sizeof(id), "d_%d", i);
    okay &= vub_delete(c, id) == 0;
  }
  okay &= vub_count(c) == 6 && query(c, 1, "d_5", 5.0f);
  /* delete remaining entries and confirm empty graph returns cleanly */
  for (int i = 5; i >= 0 && okay; i--) {
    char id[32];
    snprintf(id, sizeof(id), "d_%d", i);
    okay &= vub_delete(c, id) == 0;
  }
  okay &= vub_count(c) == 0 && vub_pending_hnsw_nodes(c) == 0 &&
          query(c, 1, NULL, 0.0f);

  /* deleting all vectors while a sequence survives releases the stale graph */
  vub_seq_event_t ev = {.feature_hash = 41, .timestamp = 1.0f};
  okay &= vub_insert_sequence(c, "seq_keep", &ev, 1) == 0 &&
          insert(c, "v_0", 1.0f) == 0 && insert(c, "v_1", 2.0f) == 0 &&
          vub_compact_index(c) == 0 && vub_delete(c, "v_0") == 0 &&
          vub_delete(c, "v_1") == 0 && vub_count(c) == 1 &&
          vub_pending_hnsw_nodes(c) == 0 && query(c, 1, NULL, 0.0f) &&
          match(c, 41, "seq_keep");
  /* overwriting the last vector with a sequence also releases the stale graph
   */
  vub_seq_event_t ev2 = {.feature_hash = 42, .timestamp = 2.0f};
  okay &= insert(c, "v_2", 3.0f) == 0 && vub_compact_index(c) == 0 &&
          vub_insert_sequence(c, "v_2", &ev2, 1) == 1 && vub_count(c) == 2 &&
          vub_pending_hnsw_nodes(c) == 0 && query(c, 1, NULL, 0.0f) &&
          match(c, 41, "seq_keep") && match(c, 42, "v_2");
  vub_destroy(c);
  return okay;
}

typedef struct {
  const char *path;
  const uint8_t *snapshot;
  size_t snapshot_size;
  int stop;
} trunc_worker_t;

static void *trunc_worker_fn(void *arg) {
  trunc_worker_t *w = (trunc_worker_t *)arg;
  while (!__atomic_load_n(&w->stop, __ATOMIC_ACQUIRE)) {
    int fd = open(w->path, O_WRONLY);
    if (fd >= 0) {
      (void)ftruncate(fd, 0);
      (void)ftruncate(fd, 16);
      size_t off = 0;
      while (off < w->snapshot_size) {
        ssize_t n = write(fd, w->snapshot + off, w->snapshot_size - off);
        if (n <= 0) {
          break;
        }
        off += (size_t)n;
      }
      close(fd);
    }
  }
  return NULL;
}

static int fifo_and_truncation_load(const char *dir, const char *path) {
  vub_config_t cfg = {
      .dimension = 64, .max_entries = 256, .metric = VUB_METRIC_EUCLIDEAN};
  vub_ctx_t *src = vub_init(&cfg), *dst = vub_init(&cfg);
  if (!src || !dst) {
    vub_destroy(src);
    vub_destroy(dst);
    return 0;
  }
  float vec[64] = {0};
  int okay = 1;
  for (int i = 0; i < 128 && okay; i++) {
    char id[32];
    snprintf(id, sizeof(id), "bulk_%d", i);
    vec[0] = (float)i;
    vub_segment_t seg = {.vector = vec, .boost = 1.0f};
    okay &= vub_insert_segments(src, id, &seg, 1, NULL, 0) == 0;
  }
  vec[0] = 42.0f;
  vub_segment_t live_seg = {.vector = vec, .boost = 1.0f};
  okay &= vub_insert_segments(dst, "live", &live_seg, 1, NULL, 0) == 0;
  okay &= vub_save(src, path) == 0;

  /* reject a writerless FIFO immediately without blocking */
  char fifo_path[256];
  snprintf(fifo_path, sizeof(fifo_path), "%s/load.fifo", dir);
  unlink(fifo_path);
  okay &= mkfifo(fifo_path, 0600) == 0;
  if (okay) {
    okay &= vub_load(dst, fifo_path) == -2 && vub_count(dst) == 1 &&
            vub_find(dst, "live") != NULL;
    unlink(fifo_path);
  }

  /* concurrent in-place truncation must fail cleanly instead of SIGBUS */
  struct stat st;
  uint8_t *snapshot = NULL;
  if (okay && stat(path, &st) == 0 && st.st_size > 0) {
    snapshot = malloc((size_t)st.st_size);
    FILE *f = fopen(path, "rb");
    if (!snapshot || !f ||
        fread(snapshot, 1, (size_t)st.st_size, f) != (size_t)st.st_size) {
      okay = 0;
    }
    if (f) {
      fclose(f);
    }
  } else {
    okay = 0;
  }
  if (okay) {
    trunc_worker_t worker = {.path = path,
                             .snapshot = snapshot,
                             .snapshot_size = (size_t)st.st_size,
                             .stop = 0};
    pthread_t thread;
    if (pthread_create(&thread, NULL, trunc_worker_fn, &worker) != 0) {
      okay = 0;
    } else {
      for (int iter = 0; iter < 40 && okay; iter++) {
        int rc = vub_load(dst, path);
        if (rc == 0) {
          okay &= vub_count(dst) == 128 && vub_find(dst, "bulk_0") != NULL;
        } else {
          okay &= (rc == -2 || rc == -4) &&
                  (vub_count(dst) == 1 || vub_count(dst) == 128);
        }
      }
      __atomic_store_n(&worker.stop, 1, __ATOMIC_RELEASE);
      pthread_join(thread, NULL);
    }
  }
  free(snapshot);
  vub_destroy(dst);
  vub_destroy(src);
  return okay;
}

int main(void) {
  char directory[] = "/tmp/vub-regressions-XXXXXX";
  if (!mkdtemp(directory))
    return 1;
  char path[256];
  snprintf(path, sizeof(path), "%s/state.bin", directory);
  printf("1..14\n");
  check(delta_reuse(),
        "delta queue stays unique and bounded through slot reuse");
  check(colliding_ids(), "ID collisions remain findable after moving entries");
  check(recent_slot_reuse(), "recent queries preserve insertion order through "
                             "deletion and slot reuse");
  check(recent_snapshots(path),
        "recency survives compaction, bulk snapshots, retries, and save/load");
  check(bulk_visibility(path),
        "bulk reads retain a stable published view until successful commit");
  check(load_failures(path),
        "every load allocation failure preserves searchable live data");
  check(sequence_failures(),
        "failed sequence mutation preserves postings and document identities");
  check(save_failures(path), "flush sync close and fdopen failures close "
                             "descriptors and preserve destination");
  check(concurrent_saves(path),
        "same-process concurrent saves publish complete independent files");
  check(
      arena_sizes_and_rewind(),
      "arena enforces 16-byte alignment, rejects overflow, and rewinds pages");
  check(result_materialization_oom(),
        "result materialization OOM frees partial results and returns -2");
  check(tag_padding_and_nonregular_load(directory, path),
        "tag padding is zeroed on store/save and load rejects directories");
  check(stale_delete_and_delta_churn(),
        "tail deletions compact stale graphs and release empty HNSW indexes");
  check(fifo_and_truncation_load(directory, path),
        "load rejects FIFOs without blocking and survives in-place truncation");
  unlink(path);
  rmdir(directory);
  return failures != 0;
}
