#include "vub_engine.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int match_offset(float timestamp, float query_timestamp, float width,
                        int expected_count, float expected_offset) {
  vub_config_t config = {.dimension = 1, .max_entries = 1};
  vub_ctx_t *ctx = vub_init(&config);
  if (!ctx)
    return 0;
  vub_seq_event_t event = {42, timestamp};
  vub_seq_event_t query = {42, query_timestamp};
  int okay = vub_insert_sequence(ctx, "offset", &event, 1) == 0;
  vub_query_result_t result = {0};
  int count = vub_match_sequence(ctx, &query, 1, width, 1, &result);
  okay &= count == expected_count;
  if (count > 0) {
    okay &= result.score == 1.0f && isfinite(result.start_time) &&
            result.start_time == expected_offset;
    vub_query_result_free(&result);
  }
  /* unsupported offsets must not affect unrelated feature hashes */
  query.feature_hash = 43;
  okay &= vub_match_sequence(ctx, &query, 1, width, 1, &result) == 0;
  vub_destroy(ctx);
  return okay;
}

static int repeated_votes(int repeats) {
  vub_config_t config = {.dimension = 1, .max_entries = 2};
  vub_ctx_t *ctx = vub_init(&config);
  vub_seq_event_t *events = calloc((size_t)repeats, sizeof(*events));
  if (!ctx || !events) {
    free(events);
    vub_destroy(ctx);
    return 0;
  }
  int i;
  /* split duplicate runs that still vote for the same bin */
  for (i = 0; i < repeats; i++) {
    events[i].feature_hash = 42;
    events[i].timestamp = i < repeats / 2 ? 0.0f : 0.125f;
  }
  int okay = vub_insert_sequence(ctx, "weak", events, 1) == 0 &&
             vub_insert_sequence(ctx, "strong", events, repeats) == 0;
  vub_query_result_t results[2] = {{0}};
  int count = vub_match_sequence(ctx, events, repeats, 1.0f, 2, results);
  okay &= count == 2 && strcmp(results[0].id, "strong") == 0 &&
          results[0].score == (float)repeats &&
          strcmp(results[1].id, "weak") == 0 && results[1].score == 1.0f;
  vub_query_results_free(results, count);
  free(events);
  vub_destroy(ctx);
  return okay;
}

static int mixed_duplicate_runs(void) {
  vub_config_t config = {.dimension = 1, .max_entries = 1};
  vub_seq_event_t events[] = {{7, 10}, {8, 12}, {7, 11}, {7, 10}};
  vub_seq_event_t query[] = {{7, 0}, {7, 0}, {7, 1}, {8, 2}, {7, 0}};
  int limit, okay = 1;
  for (limit = 0; limit <= 2; limit += 2) {
    config.max_hash_frequency = limit;
    vub_ctx_t *ctx = vub_init(&config);
    if (!ctx)
      return 0;
    okay &= vub_insert_sequence(ctx, "mixed", events, 4) == 0;
    vub_query_result_t results[3] = {{0}};
    int count = vub_match_sequence(ctx, query, 5, 1.0f, 3, results);
    if (limit == 0) {
      okay &= count == 3 && results[0].start_time == 10.0f &&
              results[0].score == 1.6f && results[1].start_time == 11.0f &&
              results[1].score == 0.6f && results[2].start_time == 9.0f &&
              results[2].score == 0.4f;
    } else {
      okay &= count == 1 && results[0].start_time == 10.0f &&
              results[0].score == 0.2f;
    }
    vub_query_results_free(results, count);
    vub_destroy(ctx);
  }
  /* verify deterministic ascending time_bin tiebreak on equal counts */
  config.max_hash_frequency = 0;
  vub_ctx_t *tie_ctx = vub_init(&config);
  if (!tie_ctx)
    return 0;
  vub_seq_event_t tie_events[] = {{9, 20.0f}, {9, -5.0f}, {9, 3.0f}};
  vub_seq_event_t tie_query = {9, 0.0f};
  vub_query_result_t tie_results[3] = {{0}};
  int tie_count = 0;
  okay &= vub_insert_sequence(tie_ctx, "ties", tie_events, 3) == 0 &&
          (tie_count = vub_match_sequence(tie_ctx, &tie_query, 1, 1.0f, 3,
                                          tie_results)) == 3 &&
          tie_results[0].start_time == -5.0f &&
          tie_results[1].start_time == 3.0f &&
          tie_results[2].start_time == 20.0f;
  vub_query_results_free(tie_results, tie_count);
  vub_destroy(tie_ctx);
  return okay;
}

static void check(int okay, int number, const char *description,
                  int *failures) {
  printf("%s %d - %s\n", okay ? "ok" : "not ok", number, description);
  *failures += !okay;
}

int main(void) {
  int failures = 0;
  printf("1..11\n");

  vub_config_t config = {
      .dimension = 128, .max_entries = 1000, .metric = VUB_METRIC_COSINE};

  vub_ctx_t *ctx = vub_init(&config);
  if (!ctx) {
    printf("not ok 1 - vub_init failed\n");
    return 1;
  }
  printf("ok 1 - vub_init success\n");

  /* insert sparse time-series fingerprint */
  vub_seq_event_t events[3] = {{.feature_hash = 1111, .timestamp = 1.0f},
                               {.feature_hash = 2222, .timestamp = 3.5f},
                               {.feature_hash = 3333, .timestamp = 5.2f}};

  int ins_ret = vub_insert_sequence(ctx, "song_a", events, 3);
  if (ins_ret == 0) {
    printf("ok 2 - vub_insert_sequence success\n");
  } else {
    printf("not ok 2 - vub_insert_sequence failed: %d\n", ins_ret);
    failures++;
  }

  /* query events shifted by -2.0s relative to the database track */
  vub_seq_event_t query_events[3] = {{.feature_hash = 1111, .timestamp = -1.0f},
                                     {.feature_hash = 2222, .timestamp = 1.5f},
                                     {.feature_hash = 3333, .timestamp = 3.2f}};

  vub_query_result_t results[5];
  memset(results, 0, sizeof(results));

  int q_ret = vub_match_sequence(ctx, query_events, 3, 0.1f, 5, results);
  if (q_ret > 0) {
    if (strcmp(results[0].id, "song_a") == 0) {
      printf("ok 3 - matched song_a ID\n");
    } else {
      printf("not ok 3 - matched wrong ID: %s\n", results[0].id);
      failures++;
    }

    if (fabsf(results[0].score - 1.0f) < 1e-5f) {
      printf("ok 4 - match score is 1.0 (100%% confidence)\n");
    } else {
      printf("not ok 4 - score is %f\n", results[0].score);
      failures++;
    }

    if (fabsf(results[0].start_time - 2.0f) < 1e-5f) {
      printf("ok 5 - surfaces exact time alignment offset (2.0s)\n");
    } else {
      printf("not ok 5 - start_time is %f\n", results[0].start_time);
      failures++;
    }

    vub_query_results_free(results, q_ret);
  } else {
    printf("not ok 3 - query returned no matches: %d\n", q_ret);
    printf("not ok 4 - skipped\n");
    printf("not ok 5 - skipped\n");
    failures += 3;
  }

  vub_destroy(ctx);
  check(match_offset(3600.0f, 0.0f, 1e-6f, 1, 3600.0f) &&
            match_offset(0.0f, 3600.0f, 1e-6f, 1, -3600.0f) &&
            match_offset(1700000000.0f, 0.0f, 0.1f, 1, 1700000000.0f),
        6, "matches positive and negative alignments beyond 32-bit bins",
        &failures);
  check(match_offset(-0x1p63f, 0.0f, 1.0f, 1, -0x1p63f) &&
            match_offset(nextafterf(0x1p63f, 0.0f), 0.0f, 1.0f, 1,
                         nextafterf(0x1p63f, 0.0f)) &&
            match_offset(0x1p63f, 0.0f, 1.0f, -1, 0.0f) &&
            match_offset(nextafterf(-0x1p63f, -INFINITY), 0.0f, 1.0f, -1, 0.0f),
        7, "checks signed 64-bit bin boundaries without dropping matches",
        &failures);
  check(match_offset(FLT_MAX, -FLT_MAX, FLT_MAX, -1, 0.0f) &&
            match_offset(FLT_MAX, 0.0f, FLT_MAX, 1, FLT_MAX) &&
            match_offset(1.0f, 0.0f, FLT_MIN, -1, 0.0f),
        8, "reports unsupported offsets explicitly and retains finite outputs",
        &failures);
  check(repeated_votes(50000), 9,
        "ranks repeated-event votes correctly beyond signed 32-bit counts",
        &failures);
  check(repeated_votes(65536), 10,
        "retains vote counts beyond unsigned 32-bit range", &failures);
  check(mixed_duplicate_runs(), 11,
        "weighted duplicate runs preserve bins and frequency filtering",
        &failures);
  return failures != 0;
}
