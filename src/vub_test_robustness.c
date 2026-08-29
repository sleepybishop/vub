#include "vub_engine.h"
#include <fcntl.h>
#include <math.h>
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

int main(void) {
  printf("1..26\n");

  check(vub_init(NULL) == NULL, "rejects a NULL configuration");

  vub_config_t invalid = {
      .dimension = 0, .max_entries = 8, .metric = VUB_METRIC_COSINE};
  check(vub_init(&invalid) == NULL, "rejects a zero vector dimension");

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
  check(vub_query_pooled_coarse(NULL, vector, NULL, 1, 4, &result) < 0,
        "rejects a NULL context in pooled queries");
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
  check(ctx->current_count == 1, "keeps the entry count stable on update");
  char long_tag[512];
  memset(long_tag, 'x', sizeof(long_tag) - 1);
  long_tag[sizeof(long_tag) - 1] = '\0';
  check(vub_query(ctx, vector, long_tag, 1, &result) == 0,
        "handles an overlong popularity tag without overflowing");

  char valid_path[128];
  char corrupt_path[128];
  snprintf(valid_path, sizeof(valid_path), "/tmp/vub-robust-%ld.bin",
           (long)getpid());
  snprintf(corrupt_path, sizeof(corrupt_path), "/tmp/vub-corrupt-%ld.bin",
           (long)getpid());

  check(vub_save(ctx, valid_path) == 0,
        "saves through an atomic temporary file");
  check(vub_load(ctx, valid_path) == 0 && ctx->current_count == 1,
        "loads a valid database with an unaligned ID length");

  int fd = open(corrupt_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
  int header[] = {3, VUB_METRIC_COSINE, 1};
  int wrote_corrupt =
      fd >= 0 && write(fd, header, sizeof(header)) == (ssize_t)sizeof(header);
  if (fd >= 0)
    close(fd);
  check(wrote_corrupt && vub_load(ctx, corrupt_path) != 0,
        "rejects a truncated database file");
  check(ctx->current_count == 1 && vub_find(ctx, "odd") != NULL,
        "preserves live data when a load is rejected");
  check(vub_delete(ctx, NULL) < 0, "rejects a NULL delete ID");

  unlink(valid_path);
  unlink(corrupt_path);
  vub_destroy(ctx);
  return failures != 0;
}
