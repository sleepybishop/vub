#include "vub_engine.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* EKG time-series correlation test using quantized RR intervals */

int main(void) {
  int failures = 0;
  printf("1..6\n");

  vub_config_t config = {
      .dimension = 128, .max_entries = 1000, .metric = VUB_METRIC_COSINE};

  vub_ctx_t *ctx = vub_init(&config);
  if (!ctx) {
    printf("not ok 1 - vub_init failed\n");
    return 1;
  }
  printf("ok 1 - vub_init success\n");

  /* simulated RR intervals in seconds for a patient */
  float patient_rr[] = {0.80f, 0.79f, 0.81f, 0.82f, 0.80f,
                        0.79f, 0.83f, 0.81f, 0.80f, 0.80f};
  int num_beats = (int)(sizeof(patient_rr) / sizeof(float));

  vub_seq_event_t *patient_events =
      malloc((size_t)num_beats * sizeof(vub_seq_event_t));
  float current_time = 0.0f;
  int i;
  for (i = 0; i < num_beats; i++) {
    current_time += patient_rr[i];
    patient_events[i].feature_hash = (uint32_t)(patient_rr[i] * 1000.0f);
    patient_events[i].timestamp = current_time;
  }

  int ins_ret =
      vub_insert_sequence(ctx, "patient_A_ekg", patient_events, num_beats);
  if (ins_ret == 0) {
    printf("ok 2 - EKG baseline ingested successfully\n");
  } else {
    printf("not ok 2 - EKG baseline ingestion failed: %d\n", ins_ret);
    failures++;
  }

  int clip_start_idx = 4;
  int clip_len = 4;
  float shift_offset = patient_events[clip_start_idx].timestamp;

  vub_seq_event_t *query_clip =
      malloc((size_t)clip_len * sizeof(vub_seq_event_t));
  for (i = 0; i < clip_len; i++) {
    query_clip[i].feature_hash =
        patient_events[clip_start_idx + i].feature_hash;
    query_clip[i].timestamp =
        patient_events[clip_start_idx + i].timestamp - shift_offset;
  }

  vub_query_result_t results[5];
  memset(results, 0, sizeof(results));

  int q_ret = vub_match_sequence(ctx, query_clip, clip_len, 0.01f, 5, results);
  if (q_ret > 0) {
    if (strcmp(results[0].id, "patient_A_ekg") == 0) {
      printf("ok 3 - identified correct patient EKG record\n");
    } else {
      printf("not ok 3 - matched wrong ID: %s\n", results[0].id);
      failures++;
    }

    if (fabsf(results[0].score - 1.0f) < 1e-5f) {
      printf("ok 4 - match score is 1.0 (100%% confidence on RR sequence)\n");
    } else {
      printf("not ok 4 - score is %f\n", results[0].score);
      failures++;
    }

    if (fabsf(results[0].start_time - shift_offset) < 0.011f) {
      printf("ok 5 - surfaces exact temporal alignment (offset = %.3fs)\n",
             results[0].start_time);
    } else {
      printf("not ok 5 - start_time is %.3f, expected %.3f\n",
             results[0].start_time, shift_offset);
      failures++;
    }

    vub_query_results_free(results, q_ret);
  } else {
    printf("not ok 3 - query returned no matches: %d\n", q_ret);
    printf("not ok 4 - skipped\n");
    printf("not ok 5 - skipped\n");
    failures += 3;
  }

  /* verify long 120-beat recording retains repeated RR hashes by default */
  {
    int long_beats = 120;
    vub_seq_event_t *long_events =
        malloc((size_t)long_beats * sizeof(vub_seq_event_t));
    float t = 0.0f;
    for (i = 0; i < long_beats; i++) {
      float rr = 0.80f + 0.01f * (float)((i * 7 + (i == 102 ? 3 : 0)) % 4);
      t += rr;
      long_events[i].feature_hash = (uint32_t)(rr * 1000.0f + 0.5f);
      long_events[i].timestamp = t;
    }
    int ok_long = vub_insert_sequence(ctx, "patient_B_long", long_events,
                                      long_beats) == 0;
    vub_seq_event_t long_clip[6];
    float long_offset = long_events[100].timestamp;
    for (i = 0; i < 6; i++) {
      long_clip[i].feature_hash = long_events[100 + i].feature_hash;
      long_clip[i].timestamp = long_events[100 + i].timestamp - long_offset;
    }
    memset(results, 0, sizeof(results));
    int lc = vub_match_sequence(ctx, long_clip, 6, 0.005f, 5, results);
    ok_long = ok_long && lc > 0 &&
              strcmp(results[0].id, "patient_B_long") == 0 &&
              fabsf(results[0].score - 1.0f) < 1e-5f &&
              fabsf(results[0].start_time - long_offset) < 0.01f;
    vub_query_results_free(results, lc);
    free(long_events);
    printf("%s 6 - default unlimited frequency retains repeated RR intervals "
           "past 100 beats\n",
           ok_long ? "ok" : "not ok");
    failures += !ok_long;
  }

  free(patient_events);
  free(query_clip);
  vub_destroy(ctx);
  return failures != 0;
}
