#include "vex.h"
#include "vub_engine.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
  int failures = 0;
  printf("1..19\n");

  vub_config_t config = {
      .dimension = 128, .max_entries = 1000, .metric = VUB_METRIC_COSINE};

  vub_ctx_t *ctx = vub_init(&config);
  if (!ctx) {
    printf("not ok 1 - vub_init failed\n");
    return 1;
  }
  printf("ok 1 - vub_init success\n");

  float *v1 = calloc(128, sizeof(float));
  float *v2 = calloc(128, sizeof(float));
  float *v3 = calloc(128, sizeof(float));
  v1[0] = 1.0f;
  v2[1] = 1.0f;
  v3[2] = 1.0f;

  vub_segment_t segs[2] = {{.vector = v1,
                            .tag = "body",
                            .boost = 1.0f,
                            .start_offset = 10,
                            .end_offset = 20,
                            .start_line = 1,
                            .start_col = 1,
                            .end_line = 1,
                            .end_col = 10},
                           {.vector = v2,
                            .tag = "title",
                            .boost = 2.0f,
                            .start_offset = 30,
                            .end_offset = 40,
                            .start_line = 2,
                            .start_col = 1,
                            .end_line = 2,
                            .end_col = 10}};

  /* binary metadata payload */
  uint8_t meta_bytes[] = {0x82, 0xa6, 'a', 'u', 't',  'h',  'o', 'r', 0xa8,
                          'D',  'e',  'e', 'p', 'M',  'i',  'n', 'd', 0xa4,
                          'y',  'e',  'a', 'r', 0xcd, 0x07, 0xea};
  int meta_size = sizeof(meta_bytes);

  int ins_ret =
      vub_insert_segments(ctx, "doc_ported", segs, 2, meta_bytes, meta_size);
  if (ins_ret == 0) {
    printf("ok 2 - vub_insert_segments success\n");
  } else {
    printf("not ok 2 - vub_insert_segments failed: %d\n", ins_ret);
    failures++;
  }

  /* query with filter_tag = "title" using vector v1 */
  vub_query_result_t results[5];
  memset(results, 0, sizeof(results));

  int q1_ret = vub_query(ctx, v1, "title", 2, results);
  if (q1_ret > 0) {
    if (results[0].start_line == 2) {
      printf("ok 3 - query tag filter correctly returned title segment (line "
             "2)\n");
    } else {
      printf("not ok 3 - query returned wrong segment (line %d)\n",
             results[0].start_line);
      failures++;
    }
    vub_query_results_free(results, q1_ret);
  } else {
    printf("not ok 3 - query 1 returned no matches: %d\n", q1_ret);
    failures++;
  }

  /* query using vector v2 without tag filter */
  memset(results, 0, sizeof(results));
  int q2_ret = vub_query(ctx, v2, NULL, 1, results);
  if (q2_ret > 0) {
    if (fabsf(results[0].score - 2.0f) < 1e-5f) {
      printf(
          "ok 4 - query boost correctly multiplied similarity (score = 2.0)\n");
    } else {
      printf("not ok 4 - query boost score is %f (expected 2.0)\n",
             results[0].score);
      failures++;
    }
    vub_query_results_free(results, q2_ret);
  } else {
    printf("not ok 4 - query 2 returned no matches: %d\n", q2_ret);
    failures++;
  }

  /* append new segment to existing doc_ported */
  vub_segment_t extra_seg = {.vector = v3,
                             .tag = "extra",
                             .boost = 1.0f,
                             .start_offset = 50,
                             .end_offset = 60,
                             .start_line = 3,
                             .start_col = 1,
                             .end_line = 3,
                             .end_col = 10};
  int app_ret = vub_append_segment(ctx, "doc_ported", &extra_seg);
  if (app_ret == 0) {
    printf("ok 5 - vub_append_segment success\n");
  } else {
    printf("not ok 5 - vub_append_segment failed: %d\n", app_ret);
    failures++;
  }

  /* query appended segment with filter_tag = "extra" */
  memset(results, 0, sizeof(results));
  int q3_ret = vub_query(ctx, v3, "extra", 1, results);
  if (q3_ret > 0) {
    if (results[0].start_line == 3 &&
        strcmp(results[0].id, "doc_ported") == 0) {
      printf("ok 6 - query returned appended segment successfully\n");
    } else {
      printf(
          "not ok 6 - query returned wrong appended segment: line %d id %s\n",
          results[0].start_line, results[0].id);
      failures++;
    }
    vub_query_results_free(results, q3_ret);
  } else {
    printf("not ok 6 - query 3 returned no matches: %d\n", q3_ret);
    failures++;
  }

  /* verify user defined metadata has been stored and returned */
  memset(results, 0, sizeof(results));
  int q4_ret = vub_query(ctx, v2, NULL, 1, results);
  if (q4_ret > 0) {
    if (results[0].metadata && results[0].metadata_size == meta_size &&
        memcmp(results[0].metadata, meta_bytes, meta_size) == 0) {
      printf(
          "ok 7 - query successfully returned correct user defined metadata\n");
    } else {
      printf("not ok 7 - query metadata mismatch or missing\n");
      failures++;
    }
    vub_query_results_free(results, q4_ret);
  } else {
    printf("not ok 7 - query 4 returned no matches: %d\n", q4_ret);
    failures++;
  }

  /* verify recent-first query with early termination threshold */
  memset(results, 0, sizeof(results));
  int q5_ret = vub_query_recent(ctx, v3, "extra", 1, 0.9f, results);
  if (q5_ret > 0) {
    if (strcmp(results[0].id, "doc_ported") == 0 &&
        results[0].start_line == 3) {
      printf("ok 8 - query_recent returned matching segment successfully with "
             "early termination\n");
    } else {
      printf("not ok 8 - query_recent returned wrong segment: id %s line %d\n",
             results[0].id, results[0].start_line);
      failures++;
    }
    vub_query_results_free(results, q5_ret);
  } else {
    printf("not ok 8 - query_recent returned no matches: %d\n", q5_ret);
    failures++;
  }

  /* verify HNSW query strategy */
  memset(results, 0, sizeof(results));
  int q8_ret = vub_query_hnsw(ctx, v1, "body", 1, results);
  if (q8_ret > 0) {
    if (strcmp(results[0].id, "doc_ported") == 0 &&
        results[0].start_line == 1) {
      printf("ok 9 - query_hnsw returned matching segment successfully\n");
    } else {
      printf("not ok 9 - query_hnsw returned wrong segment: id %s line %d\n",
             results[0].id, results[0].start_line);
      failures++;
    }
    vub_query_results_free(results, q8_ret);
  } else {
    printf("not ok 9 - query_hnsw returned no matches: %d\n", q8_ret);
    failures++;
  }

  /* verify SQ8 scalar quantization query strategy */
  memset(results, 0, sizeof(results));
  int q9_ret = vub_query_sq8(ctx, v2, "title", 1, results);
  if (q9_ret > 0) {
    if (strcmp(results[0].id, "doc_ported") == 0 &&
        results[0].start_line == 2) {
      printf("ok 10 - query_sq8 returned matching segment successfully\n");
    } else {
      printf("not ok 10 - query_sq8 returned wrong segment: id %s line %d\n",
             results[0].id, results[0].start_line);
      failures++;
    }
    vub_query_results_free(results, q9_ret);
  } else {
    printf("not ok 10 - query_sq8 returned no matches: %d\n", q9_ret);
    failures++;
  }

  /* verify vex_parse_code_ast on vub_engine.c */
  vex_segment_t *ast_segs = calloc(100, sizeof(vex_segment_t));
  int ast_count = vex_parse_code_ast("vub_engine.c", 128, ast_segs, 100);
  if (ast_count > 0) {
    printf("ok 11 - vex_parse_code_ast successfully parsed C code: %d "
           "segments\n",
           ast_count);
    int i;
    for (i = 0; i < ast_count; i++) {
      free(ast_segs[i].vector);
    }
  } else {
    printf("not ok 11 - vex_parse_code_ast failed to parse: %d\n", ast_count);
    failures++;
  }
  free(ast_segs);

  /* verify vex_parse_code_llvm on vub_engine.c */
  vex_segment_t *llvm_segs = calloc(100, sizeof(vex_segment_t));
  int llvm_count = vex_parse_code_llvm("vub_engine.c", 128, llvm_segs, 100);
  if (llvm_count > 0) {
    printf("ok 12 - vex_parse_code_llvm successfully parsed C code to LLVM "
           "IR: %d segments\n",
           llvm_count);
    int i;
    for (i = 0; i < llvm_count; i++) {
      free(llvm_segs[i].vector);
    }
  } else {
    printf("not ok 12 - vex_parse_code_llvm failed to parse: %d\n", llvm_count);
    failures++;
  }
  free(llvm_segs);

  /* verify multi-line text location extraction */
  {
    FILE *tf = fopen("temp_loc_test.txt", "w");
    int loc_ok = 0;
    if (tf) {
      fprintf(tf, "Deep learning and neural networks are subfields of "
                  "artificial intelligence.\n"
                  "They are used for natural language processing and computer "
                  "vision.\n");
      fclose(tf);
      vex_segment_t lsegs[8];
      memset(lsegs, 0, sizeof(lsegs));
      int lcount = vex_parse_text("temp_loc_test.txt", 128, lsegs, 8);
      if (lcount >= 2 && lsegs[0].start_line == 1 && lsegs[1].start_line == 2) {
        loc_ok = 1;
      }
      int i;
      for (i = 0; i < lcount; i++) {
        free(lsegs[i].vector);
      }
      remove("temp_loc_test.txt");
    }
    printf("%s 13 - vex_parse_text extracts line and byte offsets across "
           "sentences\n",
           loc_ok ? "ok" : "not ok");
    failures += !loc_ok;
  }

  /* verify C code function block line range extraction */
  {
    FILE *cf = fopen("temp_code_test.c", "w");
    int code_ok = 0;
    if (cf) {
      fprintf(cf, "int add_numbers(int a, int b) {\n"
                  "    int result = a + b;\n"
                  "    return result;\n"
                  "}\n\n"
                  "void greet_user(void) {\n"
                  "    printf(\"hello developer\\n\");\n"
                  "}\n");
      fclose(cf);
      vex_segment_t csegs[8];
      memset(csegs, 0, sizeof(csegs));
      int ccount = vex_parse_code("temp_code_test.c", 128, csegs, 8);
      if (ccount == 2 && csegs[0].start_line == 1 && csegs[0].end_line == 4 &&
          csegs[1].start_line == 6 && csegs[1].end_line == 8) {
        code_ok = 1;
      }
      int i;
      for (i = 0; i < ccount; i++) {
        free(csegs[i].vector);
      }
      remove("temp_code_test.c");
    }
    printf("%s 14 - vex_parse_code extracts function block line spans\n",
           code_ok ? "ok" : "not ok");
    failures += !code_ok;
  }

  /* verify overlap-constrained range queries */
  {
    vub_query_result_t r_results[5];
    memset(r_results, 0, sizeof(r_results));
    int count = vub_query_range(ctx, v1, 0.0f, 10.0f, NULL, 5, r_results);
    if (count > 0 && r_results[0].id &&
        strcmp(r_results[0].id, "doc_ported") == 0) {
      printf("ok 15 - vub_query_range returns the matching overlapping "
             "segment\n");
    } else {
      printf("not ok 15 - vub_query_range failed: count=%d\n", count);
      failures++;
    }
    vub_query_results_free(r_results, count);
  }

  /* verify deterministic max_hash_frequency posting-range pruning */
  {
    vub_config_t freq_cfg = {.dimension = 128,
                             .max_entries = 10,
                             .metric = VUB_METRIC_COSINE,
                             .max_hash_frequency = 3};
    vub_ctx_t *freq_ctx = vub_init(&freq_cfg);
    if (freq_ctx) {
      vub_seq_event_t ev1 = {.feature_hash = 100, .timestamp = 0.0f};
      vub_seq_event_t ev2 = {.feature_hash = 200, .timestamp = 0.0f};

      vub_insert_sequence(freq_ctx, "song1", &ev1, 1);
      vub_insert_sequence(freq_ctx, "song2", &ev1, 1);
      vub_insert_sequence(freq_ctx, "song3", &ev1, 1);
      vub_insert_sequence(freq_ctx, "song4", &ev1, 1);
      vub_insert_sequence(freq_ctx, "song5", &ev2, 1);

      vub_query_result_t s_results[5];
      memset(s_results, 0, sizeof(s_results));
      int match_count1 =
          vub_match_sequence(freq_ctx, &ev1, 1, 1.0f, 5, s_results);
      vub_query_results_free(s_results, match_count1);

      memset(s_results, 0, sizeof(s_results));
      int match_count2 =
          vub_match_sequence(freq_ctx, &ev2, 1, 1.0f, 5, s_results);
      if (match_count1 == 0 && match_count2 == 1) {
        printf("ok 16 - max_hash_frequency deterministically skips over-limit "
               "hashes\n");
      } else {
        printf("not ok 16 - max_hash_frequency mismatch: %d vs %d\n",
               match_count1, match_count2);
        failures++;
      }
      vub_query_results_free(s_results, match_count2);
      vub_destroy(freq_ctx);
    } else {
      printf("not ok 16 - vub_init failed for max_hash_frequency context\n");
      failures++;
    }
  }

  /* verify boost semantics for euclidean distance and negative cosine */
  {
    vub_config_t euc_cfg = {
        .dimension = 2, .max_entries = 4, .metric = VUB_METRIC_EUCLIDEAN};
    vub_ctx_t *euc_ctx = vub_init(&euc_cfg);
    int boost_ok = 0;
    if (euc_ctx) {
      float q[2] = {0.0f, 0.0f};
      float d_unboosted[2] = {1.5f, 0.0f};
      float d_boosted[2] = {2.0f, 0.0f};
      vub_segment_t s_neg_boost = {.vector = d_unboosted, .boost = -1.0f};
      vub_segment_t s_plain = {.vector = d_unboosted, .boost = 1.0f};
      vub_segment_t s_boost = {.vector = d_boosted, .boost = 2.0f};
      int rejected =
          vub_insert_segments(euc_ctx, "bad", &s_neg_boost, 1, NULL, 0) == -3;
      vub_insert_segments(euc_ctx, "plain", &s_plain, 1, NULL, 0);
      vub_insert_segments(euc_ctx, "boosted", &s_boost, 1, NULL, 0);
      vub_query_result_t r[2] = {{0}};
      int c = vub_query(euc_ctx, q, NULL, 2, r);
      if (rejected && c == 2 && strcmp(r[0].id, "boosted") == 0 &&
          fabsf(r[0].score - 1.0f) < 1e-5f &&
          fabsf(r[1].score - 1.5f) < 1e-5f) {
        boost_ok = 1;
      }
      vub_query_results_free(r, c);
      vub_destroy(euc_ctx);
    }
    printf("%s 17 - boost > 1 reduces Euclidean distance and rejects negative "
           "boost\n",
           boost_ok ? "ok" : "not ok");
    failures += !boost_ok;
  }

  /* verify boost > 1 improves negative similarity rather than penalizing it */
  {
    vub_config_t cos_cfg = {
        .dimension = 2, .max_entries = 4, .metric = VUB_METRIC_COSINE};
    vub_ctx_t *cos_ctx = vub_init(&cos_cfg);
    int neg_ok = 0;
    if (cos_ctx) {
      float q[2] = {1.0f, 0.0f};
      float opp[2] = {-1.0f, 0.0f};
      vub_segment_t s_plain = {.vector = opp, .boost = 1.0f};
      vub_segment_t s_boost = {.vector = opp, .boost = 2.0f};
      vub_insert_segments(cos_ctx, "plain", &s_plain, 1, NULL, 0);
      vub_insert_segments(cos_ctx, "boosted", &s_boost, 1, NULL, 0);
      vub_query_result_t r[2] = {{0}};
      int c = vub_query(cos_ctx, q, NULL, 2, r);
      if (c == 2 && strcmp(r[0].id, "boosted") == 0 &&
          fabsf(r[0].score - (-0.5f)) < 1e-5f &&
          fabsf(r[1].score - (-1.0f)) < 1e-5f) {
        neg_ok = 1;
      }
      vub_query_results_free(r, c);
      vub_destroy(cos_ctx);
    }
    printf("%s 18 - boost > 1 improves negative cosine scores\n",
           neg_ok ? "ok" : "not ok");
    failures += !neg_ok;
  }

  /* verify vex_parse_code_object on vub_engine.o */
  {
    vex_segment_t *obj_segs = calloc(100, sizeof(vex_segment_t));
    int obj_count = vex_parse_code_object("vub_engine.o", 128, obj_segs, 100);
    if (obj_count > 0) {
      printf("ok 19 - vex_parse_code_object successfully parsed object file: "
             "%d segments\n",
             obj_count);
      int i;
      for (i = 0; i < obj_count; i++) {
        free(obj_segs[i].vector);
      }
    } else {
      printf("not ok 19 - vex_parse_code_object failed to parse: %d\n",
             obj_count);
      failures++;
    }
    free(obj_segs);
  }

  free(v1);
  free(v2);
  free(v3);
  vub_destroy(ctx);
  return failures != 0;
}
