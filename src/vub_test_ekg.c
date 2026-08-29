#include "vub_engine.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * EKG Time-Series Correlation Test
 *
 * This test simulates an EKG (Electrocardiogram) signal by extracting the
 * RR-intervals (time between consecutive heartbeats) and using them as
 * discrete feature hashes.
 *
 * We insert a full 24-hour holter monitor style baseline (simulated here as
 * a short sequence for brevity), and then take a short 5-heartbeat query clip
 * from the middle, shift its timestamps to start at 0.0, and query the database
 * to find the exact original offset of that clip within the patient's timeline.
 */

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

  /* Simulated RR intervals (in seconds) for a patient */
  float patient_rr[] = {0.80f, 0.79f, 0.81f, 0.82f, 0.80f,
                        0.79f, 0.83f, 0.81f, 0.80f, 0.80f};
  int num_beats = sizeof(patient_rr) / sizeof(float);

  vub_seq_event_t *patient_events = malloc(num_beats * sizeof(vub_seq_event_t));
  float current_time = 0.0f;

  for (int i = 0; i < num_beats; i++) {
    current_time += patient_rr[i];
    /* Hash is the quantized RR interval in milliseconds */
    uint32_t feature_hash = (uint32_t)(patient_rr[i] * 1000.0f);

    patient_events[i].feature_hash = feature_hash;
    patient_events[i].timestamp = current_time;
  }

  int ins_ret =
      vub_insert_sequence(ctx, "patient_A_ekg", patient_events, num_beats);
  if (ins_ret == 0) {
    printf("ok 2 - EKG baseline ingested successfully\n");
  } else {
    printf("not ok 2 - EKG baseline ingestion failed: %d\n", ins_ret);
  }

  /*
   * Now, let's take a "query clip" starting at beat index 4 (which occurs at
   * ~4.02s in the timeline). We extract 4 beats, and shift their timestamps so
   * the clip starts at time 0.0.
   */
  int clip_start_idx = 4;
  int clip_len = 4;
  float shift_offset = patient_events[clip_start_idx].timestamp; /* ~4.02s */

  vub_seq_event_t *query_clip = malloc(clip_len * sizeof(vub_seq_event_t));
  for (int i = 0; i < clip_len; i++) {
    query_clip[i].feature_hash =
        patient_events[clip_start_idx + i].feature_hash;
    query_clip[i].timestamp =
        patient_events[clip_start_idx + i].timestamp - shift_offset;
  }

  /* Query the database to find where this clip originated */
  vub_query_result_t results[5];
  memset(results, 0, sizeof(results));

  int q_ret = vub_match_sequence(ctx, query_clip, clip_len, 0.01f, 5, results);
  if (q_ret > 0) {
    /* Check ID */
    if (strcmp(results[0].id, "patient_A_ekg") == 0) {
      printf("ok 3 - identified correct patient EKG record\n");
    } else {
      printf("not ok 3 - matched wrong ID: %s\n", results[0].id);
    }

    /* Check Score (ratio of matches, should be 1.0) */
    if (fabsf(results[0].score - 1.0f) < 1e-5f) {
      printf("ok 4 - match score is 1.0 (100%% confidence on RR sequence)\n");
    } else {
      printf("not ok 4 - score is %f\n", results[0].score);
    }

    /* Check Start Time (should match the exact time offset of index 4) */
    /* Due to rounding to the bin width, we check with 0.01 tolerance */
    if (fabsf(results[0].start_time - shift_offset) < 0.011f) {
      printf("ok 5 - surfaces exact temporal alignment (offset = %.3fs)\n",
             results[0].start_time);
    } else {
      printf("not ok 5 - start_time is %.3f, expected %.3f\n",
             results[0].start_time, shift_offset);
    }

    vub_query_result_free(&results[0]);
  } else {
    printf("not ok 3 - query returned no matches: %d\n", q_ret);
    printf("not ok 4 - skipped\n");
    printf("not ok 5 - skipped\n");
  }

  free(patient_events);
  free(query_clip);
  vub_destroy(ctx);
  return 0;
}
