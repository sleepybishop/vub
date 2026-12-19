#include "vub_engine.h"
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int test_number = 0;
static int failures = 0;

static void check(int condition, const char *description) {
  test_number++;
  printf("%s %d - %s\n", condition ? "ok" : "not ok", test_number, description);
  if (!condition)
    failures++;
}

static void *short_lived_reader(void *arg) {
  vub_ctx_t *ctx = (vub_ctx_t *)arg;
  float q[] = {1.0f, 0.0f, 0.0f};
  vub_query_result_t res = {0};
  int c = vub_query_hnsw(ctx, q, NULL, 1, &res);
  if (c > 0) {
    vub_query_results_free(&res, c);
  }
  return NULL;
}

int main(void) {
  printf("1..31\n");

  check(vub_init(NULL) == NULL, "rejects a NULL configuration");

  vub_config_t invalid = {
      .dimension = 0, .max_entries = 8, .metric = VUB_METRIC_COSINE};
  check(vub_init(&invalid) == NULL, "rejects a zero vector dimension");

  invalid.dimension = 3;
  invalid.max_hash_frequency = -1;
  check(vub_init(&invalid) == NULL, "rejects a negative max_hash_frequency");

  vub_config_t config = {
      .dimension = 3, .max_entries = 8, .metric = VUB_METRIC_COSINE};
  vub_ctx_t *ctx = vub_init(&config);
  check(ctx != NULL, "initializes with valid limits");
  if (!ctx)
    return 1;

  float vector[] = {1.0f, 0.0f, 0.0f};
  vub_segment_t segment = {.vector = vector, .boost = 1.0f};
  vub_segment_t bad_segment = {0};
  float nonfinite_vector[] = {NAN, 0.0f, 0.0f};
  vub_segment_t nonfinite_segment = {.vector = nonfinite_vector, .boost = 1.0f};
  vub_query_result_t result = {0};
  vub_seq_event_t event = {.feature_hash = 42, .timestamp = 1.0f};

  check(vub_insert_segments(ctx, "", &segment, 1, NULL, 0) < 0,
        "rejects an empty document ID");
  check(vub_insert_segments(ctx, "bad", &bad_segment, 1, NULL, 0) < 0,
        "rejects a segment without a vector");
  check(vub_insert_segments(ctx, "bad-number", &nonfinite_segment, 1, NULL, 0) <
            0,
        "rejects a non-finite segment vector");
  check(vub_append_segment(ctx, "missing", &nonfinite_segment) < 0,
        "rejects a non-finite appended vector");
  check(vub_query(ctx, nonfinite_vector, NULL, 1, &result) < 0,
        "rejects a non-finite query vector");
  check(vub_query(ctx, vector, NULL, 0, &result) < 0,
        "rejects a non-positive query limit");
  check(vub_query_recent(NULL, vector, NULL, 1, 0.0f, &result) < 0,
        "rejects a NULL context in recent queries");
  check(vub_query_sq8(NULL, vector, NULL, 1, &result) < 0,
        "rejects a NULL context in SQ8 queries");
  check(vub_query_range(ctx, vector, -1.0f, 2.0f, NULL, 1, &result) < 0,
        "rejects a negative query range");
  check(vub_insert_sequence(ctx, "seq", &event, 0) < 0,
        "rejects an empty sequence");
  uint8_t metadata[] = {1, 2, 3, 4};
  check(vub_insert_segments(ctx, "odd", &segment, 1, metadata,
                            (int)sizeof(metadata)) == 0,
        "inserts a valid segment");
  vub_query_result_t owned_result = {0};
  check(vub_query(ctx, vector, NULL, 1, &owned_result) == 1,
        "returns an owned query result");
  check(vub_delete(ctx, "odd") == 0, "deletes the result's source entry");
  check(owned_result.metadata_size == (int)sizeof(metadata) &&
            memcmp(owned_result.metadata, metadata, sizeof(metadata)) == 0,
        "keeps result metadata valid after source deletion");
  vub_query_result_free(&owned_result);
  check(vub_insert_segments(ctx, "odd", &segment, 1, NULL, 0) == 0,
        "reinserts the persistence fixture");
  check(vub_insert_segments(ctx, "odd", &segment, 1, NULL, 0) == 1,
        "reports replacement as an update");
  check(vub_count(ctx) == 1, "keeps the entry count stable on update");
  char long_tag[512];
  memset(long_tag, 'x', sizeof(long_tag) - 1);
  long_tag[sizeof(long_tag) - 1] = '\0';
  check(vub_query(ctx, vector, long_tag, 1, &result) == 0,
        "handles an overlong filter tag cleanly");

  /* verify >64 sequential reader threads clean up thread-local workspaces */
  int tls_ok = 1;
  int t;
  for (t = 0; t < 80; t++) {
    pthread_t th;
    if (pthread_create(&th, NULL, short_lived_reader, ctx) != 0) {
      tls_ok = 0;
      break;
    }
    pthread_join(th, NULL);
  }
  check(tls_ok,
        "cleans up thread-local workspaces across >64 exited reader threads");

  /* verify euclidean vub_query_recent early termination */
  vub_config_t euc_cfg = {
      .dimension = 3, .max_entries = 8, .metric = VUB_METRIC_EUCLIDEAN};
  vub_ctx_t *euc_ctx = vub_init(&euc_cfg);
  int euc_ok = 0;
  if (euc_ctx) {
    float v_far[] = {10.0f, 0.0f, 0.0f};
    float v_near[] = {1.1f, 0.0f, 0.0f};
    vub_segment_t s_far = {.vector = v_far, .boost = 1.0f};
    vub_segment_t s_near = {.vector = v_near, .boost = 1.0f};
    vub_insert_segments(euc_ctx, "far", &s_far, 1, NULL, 0);
    vub_insert_segments(euc_ctx, "near", &s_near, 1, NULL, 0);
    vub_query_result_t euc_res = {0};
    int c = vub_query_recent(euc_ctx, vector, NULL, 1, 0.5f, &euc_res);
    if (c == 1 && euc_res.id && strcmp(euc_res.id, "near") == 0) {
      euc_ok = 1;
    }
    if (c > 0) {
      vub_query_results_free(&euc_res, c);
    }
    vub_destroy(euc_ctx);
  }
  check(
      euc_ok,
      "terminates early in Euclidean recent query when distance <= threshold");

  /* verify boosted score triggers early termination in vub_query_recent */
  {
    vub_ctx_t *bctx = vub_init(&config);
    int b_ok = 0;
    if (bctx) {
      float v_exact[] = {1.0f, 0.0f, 0.0f};
      float v_angled[] = {0.6f, 0.8f, 0.0f};
      vub_segment_t s_old = {.vector = v_exact, .boost = 1.5f};
      vub_segment_t s_recent = {.vector = v_angled, .boost = 2.0f};
      vub_insert_segments(bctx, "older", &s_old, 1, NULL, 0);
      vub_insert_segments(bctx, "recent", &s_recent, 1, NULL, 0);
      vub_query_result_t bres = {0};
      int c = vub_query_recent(bctx, vector, NULL, 1, 1.1f, &bres);
      if (c == 1 && bres.id && strcmp(bres.id, "recent") == 0 &&
          fabsf(bres.score - 1.2f) < 1e-5f) {
        b_ok = 1;
      }
      vub_query_results_free(&bres, c);
      vub_destroy(bctx);
    }
    check(b_ok, "evaluates early termination threshold against boosted score");
  }

  char valid_path[128];
  char corrupt_path[128];
  snprintf(valid_path, sizeof(valid_path), "/tmp/vub-robust-%ld.bin",
           (long)getpid());
  snprintf(corrupt_path, sizeof(corrupt_path), "/tmp/vub-corrupt-%ld.bin",
           (long)getpid());

  check(vub_save(ctx, valid_path) == 0,
        "saves through an atomic temporary file");
  check(vub_load(ctx, valid_path) == 0 && vub_count(ctx) == 1,
        "loads a valid database with an unaligned ID length");

  int fd = open(corrupt_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
  /* This is a complete empty database in the previous file format. */
  int32_t legacy_header[] = {3, VUB_METRIC_COSINE, 0};
  int wrote_legacy = fd >= 0 && write(fd, "VUB2", 4) == 4 &&
                     write(fd, legacy_header, sizeof(legacy_header)) ==
                         (ssize_t)sizeof(legacy_header);
  if (fd >= 0)
    close(fd);
  check(wrote_legacy && vub_load(ctx, corrupt_path) == -4,
        "rejects a complete database in the previous VUB2 format");

  fd = open(corrupt_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
  int32_t trunc_header[] = {3, VUB_METRIC_COSINE, 1};
  int wrote_corrupt = fd >= 0 &&
                      write(fd, VUB_FILE_MAGIC, sizeof(VUB_FILE_MAGIC) - 1) ==
                          (ssize_t)(sizeof(VUB_FILE_MAGIC) - 1) &&
                      write(fd, trunc_header, sizeof(trunc_header)) ==
                          (ssize_t)sizeof(trunc_header);
  if (fd >= 0)
    close(fd);
  check(wrote_corrupt && vub_load(ctx, corrupt_path) != 0,
        "rejects a truncated database file");
  check(vub_count(ctx) == 1 && vub_find(ctx, "odd") != NULL,
        "preserves live data when a load is rejected");
  check(vub_delete(ctx, NULL) < 0, "rejects a NULL delete ID");

  unlink(valid_path);
  unlink(corrupt_path);
  vub_destroy(ctx);
  return failures != 0;
}
