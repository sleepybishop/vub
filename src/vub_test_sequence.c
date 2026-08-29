#include "vub_engine.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main() {
  printf("1..5\n");

  vub_config_t config = {.dimension = 128,
                         .max_entries = 1000,
                         .metric = VUB_METRIC_COSINE,
                         .storage_file = NULL};

  vub_ctx_t *ctx = vub_init(&config);
  if (!ctx) {
    printf("not ok 1 - vub_init failed\n");
    return 1;
  }
  printf("ok 1 - vub_init success\n");

  /* Insert sparse time-series fingerprint */
  vub_seq_event_t events[3] = {{.feature_hash = 1111, .timestamp = 1.0f},
                               {.feature_hash = 2222, .timestamp = 3.5f},
                               {.feature_hash = 3333, .timestamp = 5.2f}};

  int ins_ret = vub_insert_sequence(ctx, "song_a", events, 3);
  if (ins_ret == 0) {
    printf("ok 2 - vub_insert_sequence success\n");
  } else {
    printf("not ok 2 - vub_insert_sequence failed: %d\n", ins_ret);
  }

  /* Query with time-aligned offset */
  /* Query events are shifted by -2.0 seconds relative to the database track */
  vub_seq_event_t query_events[3] = {{.feature_hash = 1111, .timestamp = -1.0f},
                                     {.feature_hash = 2222, .timestamp = 1.5f},
                                     {.feature_hash = 3333, .timestamp = 3.2f}};

  vub_query_result_t results[5];
  memset(results, 0, sizeof(results));

  int q_ret = vub_match_sequence(ctx, query_events, 3, 0.1f, 5, results);
  if (q_ret > 0) {
    /* Check ID */
    if (strcmp(results[0].id, "song_a") == 0) {
      printf("ok 3 - matched song_a ID\n");
    } else {
      printf("not ok 3 - matched wrong ID: %s\n", results[0].id);
    }

    /* Check Score (ratio of matches, should be 1.0) */
    if (fabsf(results[0].score - 1.0f) < 1e-5f) {
      printf("ok 4 - match score is 1.0 (100%% confidence)\n");
    } else {
      printf("not ok 4 - score is %f\n", results[0].score);
    }

    /* Check Start Time (should be 2.0s: delta = 1.0 - (-1.0) = 2.0s) */
    if (fabsf(results[0].start_time - 2.0f) < 1e-5f) {
      printf("ok 5 - surfaces exact time alignment offset (2.0s)\n");
    } else {
      printf("not ok 5 - start_time is %f\n", results[0].start_time);
    }

    vub_query_result_free(&results[0]);
  } else {
    printf("not ok 3 - query returned no matches: %d\n", q_ret);
    printf("not ok 4 - skipped\n");
    printf("not ok 5 - skipped\n");
  }

  vub_destroy(ctx);
  return 0;
}
