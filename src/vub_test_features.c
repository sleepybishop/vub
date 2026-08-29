#include "vex.h"
#include "vub_engine.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main() {
  printf("1..25\n");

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

  /* MsgPack map: {"author": "DeepMind", "year": 2026} */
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
  }

  /* Test 1: Query with filter_tag = "title" using vector v1 */
  /* Segment 1 matches v1 exactly (similarity 1.0) but has tag "body". */
  /* With filter_tag = "title", Segment 1 must be skipped, returning Segment 2.
   */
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
    }
    int i;
    for (i = 0; i < q1_ret; i++) {
      vub_query_result_free(&results[i]);
    }
  } else {
    printf("not ok 3 - query 1 returned no matches: %d\n", q1_ret);
  }

  /* Test 2: Query using vector v2 without tag filter */
  /* Segment 2 similarity with v2 is 1.0. With boost = 2.0, the score should
   * be 2.0! */
  memset(results, 0, sizeof(results));
  int q2_ret = vub_query(ctx, v2, NULL, 1, results);
  if (q2_ret > 0) {
    if (fabsf(results[0].score - 2.0f) < 1e-5f) {
      printf(
          "ok 4 - query boost correctly multiplied similarity (score = 2.0)\n");
    } else {
      printf("not ok 4 - query boost score is %f (expected 2.0)\n",
             results[0].score);
    }
    int i;
    for (i = 0; i < q2_ret; i++) {
      vub_query_result_free(&results[i]);
    }
  } else {
    printf("not ok 4 - query 2 returned no matches: %d\n", q2_ret);
  }

  /* Test 5: Append new segment to existing doc_ported */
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
  }

  /* Test 6: Query appended segment with filter_tag = "extra" */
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
    }
    int i;
    for (i = 0; i < q3_ret; i++) {
      vub_query_result_free(&results[i]);
    }
  } else {
    printf("not ok 6 - query 3 returned no matches: %d\n", q3_ret);
  }

  /* Test 7: Verify user defined metadata has been stored and returned */
  memset(results, 0, sizeof(results));
  int q4_ret = vub_query(ctx, v2, NULL, 1, results);
  if (q4_ret > 0) {
    if (results[0].metadata && results[0].metadata_size == meta_size &&
        memcmp(results[0].metadata, meta_bytes, meta_size) == 0) {
      printf(
          "ok 7 - query successfully returned correct user defined metadata\n");
    } else {
      printf("not ok 7 - query metadata mismatch or missing\n");
    }
    int i;
    for (i = 0; i < q4_ret; i++) {
      vub_query_result_free(&results[i]);
    }
  } else {
    printf("not ok 7 - query 4 returned no matches: %d\n", q4_ret);
  }

  /* Test 8: Verify recent-first query with early termination threshold */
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
    }
    int i;
    for (i = 0; i < q5_ret; i++) {
      vub_query_result_free(&results[i]);
    }
  } else {
    printf("not ok 8 - query_recent returned no matches: %d\n", q5_ret);
  }

  /* Test 9: Verify dimension-sliced LSH query strategy */
  memset(results, 0, sizeof(results));
  int q6_ret = vub_query_sliced_lsh(ctx, v1, "body", 1, 2, results);
  if (q6_ret > 0) {
    if (strcmp(results[0].id, "doc_ported") == 0 &&
        results[0].start_line == 1) {
      printf(
          "ok 9 - query_sliced_lsh returned matching segment successfully\n");
    } else {
      printf(
          "not ok 9 - query_sliced_lsh returned wrong segment: id %s line %d\n",
          results[0].id, results[0].start_line);
    }
    int i;
    for (i = 0; i < q6_ret; i++) {
      vub_query_result_free(&results[i]);
    }
  } else {
    printf("not ok 9 - query_sliced_lsh returned no matches: %d\n", q6_ret);
  }

  /* Test 10: Verify average-pooled downsampled query strategy */
  memset(results, 0, sizeof(results));
  int q7_ret = vub_query_pooled_coarse(ctx, v2, "title", 1, 4, results);
  if (q7_ret > 0) {
    if (strcmp(results[0].id, "doc_ported") == 0 &&
        results[0].start_line == 2) {
      printf("ok 10 - query_pooled_coarse returned matching segment "
             "successfully\n");
    } else {
      printf("not ok 10 - query_pooled_coarse returned wrong segment: id %s "
             "line %d\n",
             results[0].id, results[0].start_line);
    }
    int i;
    for (i = 0; i < q7_ret; i++) {
      vub_query_result_free(&results[i]);
    }
  } else {
    printf("not ok 10 - query_pooled_coarse returned no matches: %d\n", q7_ret);
  }

  /* Test 11: Verify navigable graph index greedy query strategy */
  memset(results, 0, sizeof(results));
  int q8_ret = vub_query_hnsw(ctx, v1, "body", 1, results);
  if (q8_ret > 0) {
    if (strcmp(results[0].id, "doc_ported") == 0 &&
        results[0].start_line == 1) {
      printf("ok 11 - query_hnsw returned matching segment successfully\n");
    } else {
      printf("not ok 11 - query_hnsw returned wrong segment: id %s line %d\n",
             results[0].id, results[0].start_line);
    }
    int i;
    for (i = 0; i < q8_ret; i++) {
      vub_query_result_free(&results[i]);
    }
  } else {
    printf("not ok 11 - query_hnsw returned no matches: %d\n", q8_ret);
  }

  /* Test 12: Verify SQ8 Scalar Quantization query strategy */
  memset(results, 0, sizeof(results));
  int q9_ret = vub_query_sq8(ctx, v2, "title", 1, results);
  if (q9_ret > 0) {
    if (strcmp(results[0].id, "doc_ported") == 0 &&
        results[0].start_line == 2) {
      printf("ok 12 - query_sq8 returned matching segment successfully\n");
    } else {
      printf("not ok 12 - query_sq8 returned wrong segment: id %s line %d\n",
             results[0].id, results[0].start_line);
    }
    int i;
    for (i = 0; i < q9_ret; i++) {
      vub_query_result_free(&results[i]);
    }
  } else {
    printf("not ok 12 - query_sq8 returned no matches: %d\n", q9_ret);
  }

  /* Test 13: Verify vex_parse_code_ast on vub_engine.c */
  vex_segment_t *ast_segs = calloc(100, sizeof(vex_segment_t));
  int ast_count = vex_parse_code_ast("vub_engine.c", 128, ast_segs, 100);
  if (ast_count > 0) {
    printf("ok 13 - vex_parse_code_ast successfully parsed C code: %d "
           "segments\n",
           ast_count);
    int i;
    for (i = 0; i < ast_count; i++) {
      free(ast_segs[i].vector);
    }
  } else {
    printf("not ok 13 - vex_parse_code_ast failed to parse: %d\n", ast_count);
  }
  free(ast_segs);

  /* Test 14: Verify vex_parse_code_llvm on vub_engine.c */
  vex_segment_t *llvm_segs = calloc(100, sizeof(vex_segment_t));
  int llvm_count = vex_parse_code_llvm("vub_engine.c", 128, llvm_segs, 100);
  if (llvm_count > 0) {
    printf("ok 14 - vex_parse_code_llvm successfully parsed C code to LLVM "
           "IR: %d segments\n",
           llvm_count);
    int i;
    for (i = 0; i < llvm_count; i++) {
      free(llvm_segs[i].vector);
    }
  } else {
    printf("not ok 14 - vex_parse_code_llvm failed to parse: %d\n", llvm_count);
  }
  free(llvm_segs);

  /* Test 15: Verify vex_parse_text_bpe on a simple text file */
  {
    FILE *tf = fopen("temp_test_bpe.txt", "w");
    if (tf) {
      fprintf(tf, "vub query pooled coarse search\n");
      fclose(tf);

      vex_segment_t *bpe_segs = calloc(10, sizeof(vex_segment_t));
      int bpe_count =
          vex_parse_text_bpe("temp_test_bpe.txt", 128, bpe_segs, 10);
      if (bpe_count > 0) {
        printf("ok 15 - vex_parse_text_bpe successfully parsed text with "
               "BPE: %d segments\n",
               bpe_count);
        int i;
        for (i = 0; i < bpe_count; i++) {
          free(bpe_segs[i].vector);
        }
      } else {
        printf("not ok 15 - vex_parse_text_bpe failed to parse: %d\n",
               bpe_count);
      }
      free(bpe_segs);
      remove("temp_test_bpe.txt");
    } else {
      printf("not ok 15 - failed to create temp test file\n");
    }
  }

  /* Test 16: Verify vub_query_hybrid_rrf (RRF) search */
  {
    vub_query_result_t hybrid_res[5];
    memset(hybrid_res, 0, sizeof(hybrid_res));
    int q10_ret = vub_query_hybrid_rrf(ctx, v2, "title", 1, hybrid_res);
    if (q10_ret > 0) {
      if (strcmp(hybrid_res[0].id, "doc_ported") == 0 &&
          hybrid_res[0].start_line == 2) {
        printf("ok 16 - vub_query_hybrid_rrf returned matching segment "
               "successfully\n");
      } else {
        printf("not ok 16 - vub_query_hybrid_rrf returned wrong segment: id %s "
               "line %d\n",
               hybrid_res[0].id, hybrid_res[0].start_line);
      }
      int i;
      for (i = 0; i < q10_ret; i++) {
        vub_query_result_free(&hybrid_res[i]);
      }
    } else {
      printf("not ok 16 - vub_query_hybrid_rrf returned no matches: %d\n",
             q10_ret);
    }
  }

  /* Test 17: Verify cmsgpack arena allocator */
  {
#include "cmsgpack.h"
    cmsgpack_arena_t *arena = cmsgpack_arena_create(4096);
    if (arena) {
      cmsgpack_use_arena(arena);
      cmsgpack *root = cmsgpack_create_map();
      cmsgpack_add_string_to_map(root, "name", "deepv");
      cmsgpack_add_number_to_map(root, "version", 2.0);

      cmsgpack *name_item = cmsgpack_get_map_item(root, "name");
      cmsgpack *ver_item = cmsgpack_get_map_item(root, "version");

      double ver_val = 0.0;
      if (ver_item) {
        ver_val = (ver_item->type == CMSGPACK_INT) ? (double)ver_item->valueint
                                                   : ver_item->valuedouble;
      }

      if (name_item && strcmp(name_item->valuestring, "deepv") == 0 &&
          ver_item && ver_val == 2.0) {
        printf("ok 17 - cmsgpack arena allocator allocates and retrieves "
               "successfully\n");
      } else {
        printf("not ok 17 - cmsgpack arena allocator retrieved wrong values\n");
      }

      cmsgpack_use_arena(NULL);
      cmsgpack_arena_destroy(arena);
    } else {
      printf("not ok 17 - cmsgpack_arena_create failed\n");
    }
  }

  /* Test 18: Verify overlap-constrained range queries */
  {
    float q_vec[128];
    int i;
    for (i = 0; i < 128; i++) {
      q_vec[i] = v1[i];
    }
    vub_query_result_t results[5];
    memset(results, 0, sizeof(results));
    int count = vub_query_range(ctx, q_vec, 0.0f, 10.0f, NULL, 5, results);
    if (count > 0 && results[0].id &&
        strcmp(results[0].id, "doc_ported") == 0) {
      printf("ok 18 - vub_query_range returns the matching overlapping "
             "segment\n");
    } else {
      printf("not ok 18 - vub_query_range failed: count=%d\n", count);
    }
    for (i = 0; i < count; i++) {
      vub_query_result_free(&results[i]);
    }
  }

  /* Test 19: Verify vub_analyze_scoring_range using range sum/min trees */
  {
    vub_scoring_stats_t stats;
    memset(&stats, 0, sizeof(stats));
    int ret = vub_analyze_scoring_range(ctx, 0, 2, &stats);
    if (ret == 0 && stats.sum == 4.0 && stats.min == 1.0 &&
        fabs(stats.average - 1.333333) < 1e-4) {
      printf("ok 19 - vub_analyze_scoring_range returns correct sum/min/avg "
             "stats\n");
    } else {
      printf("not ok 19 - vub_analyze_scoring_range failed: ret=%d, sum=%f, "
             "min=%f, avg=%f\n",
             ret, stats.sum, stats.min, stats.average);
    }
  }

  /* Test 20: Verify vub_get_tags_common_prefix using LCP tree */
  {
    vub_config_t lcp_cfg = {.dimension = 128,
                            .max_entries = 10,
                            .metric = VUB_METRIC_COSINE,
                            .storage_file = NULL};
    vub_ctx_t *lcp_ctx = vub_init(&lcp_cfg);
    if (lcp_ctx) {
      float *tmp_v = calloc(128, sizeof(float));
      tmp_v[0] = 1.0f;

      vub_segment_t lcp_segs[2] = {
          {.vector = tmp_v, .tag = "prompts/rag/user", .boost = 1.0f},
          {.vector = tmp_v, .tag = "prompts/rag/system", .boost = 1.0f}};

      vub_insert_segments(lcp_ctx, "d1", &lcp_segs[0], 1, NULL, 0);
      vub_insert_segments(lcp_ctx, "d2", &lcp_segs[1], 1, NULL, 0);

      char prefix[128];
      size_t len = vub_get_tags_common_prefix(lcp_ctx, prefix, sizeof(prefix));

      if (len == 12 && strcmp(prefix, "prompts/rag/") == 0) {
        printf("ok 20 - vub_get_tags_common_prefix returns correct LCP prefix: "
               "%s\n",
               prefix);
      } else {
        printf("not ok 20 - vub_get_tags_common_prefix failed: len=%zu, "
               "prefix='%s'\n",
               len, prefix);
      }

      free(tmp_v);
      vub_destroy(lcp_ctx);
    } else {
      printf("not ok 20 - vub_init failed for LCP context\n");
    }
  }

  /* Test 21: Verify vub_query_max_subarray using MAXSUB tree */
  {
    double val_full = vub_query_max_subarray(ctx, 0, 2);
    double val_mid = vub_query_max_subarray(ctx, 1, 1);
    if (val_full == 4.0 && val_mid == 2.0) {
      printf(
          "ok 21 - vub_query_max_subarray returns correct max subarray sum\n");
    } else {
      printf("not ok 21 - vub_query_max_subarray failed: full=%f, mid=%f\n",
             val_full, val_mid);
    }
  }

  /* Test 22: Verify vub_get_tags_sequence_hash using hash tree */
  {
    vub_config_t hash_cfg = {.dimension = 128,
                             .max_entries = 10,
                             .metric = VUB_METRIC_COSINE,
                             .storage_file = NULL};
    vub_ctx_t *ctx1 = vub_init(&hash_cfg);
    vub_ctx_t *ctx2 = vub_init(&hash_cfg);
    if (ctx1 && ctx2) {
      float *tmp_v = calloc(128, sizeof(float));
      tmp_v[0] = 1.0f;

      vub_segment_t seg1[2] = {
          {.vector = tmp_v, .tag = "prompts/rag/user", .boost = 1.0f},
          {.vector = tmp_v, .tag = "prompts/rag/system", .boost = 1.0f}};

      vub_insert_segments(ctx1, "d1", &seg1[0], 1, NULL, 0);
      vub_insert_segments(ctx1, "d2", &seg1[1], 1, NULL, 0);

      vub_insert_segments(ctx2, "d1", &seg1[0], 1, NULL, 0);
      vub_insert_segments(ctx2, "d2", &seg1[1], 1, NULL, 0);

      uint64_t hash1 = vub_get_tags_sequence_hash(ctx1);
      uint64_t hash2 = vub_get_tags_sequence_hash(ctx2);

      /* Modify ctx2 tag sequence */
      vub_segment_t seg2 = {
          .vector = tmp_v, .tag = "prompts/different", .boost = 1.0f};
      vub_insert_segments(ctx2, "d3", &seg2, 1, NULL, 0);

      uint64_t hash2_mod = vub_get_tags_sequence_hash(ctx2);

      if (hash1 == hash2 && hash1 != 0 && hash2_mod != hash2) {
        printf("ok 22 - vub_get_tags_sequence_hash returns correct identical "
               "and different sequence hashes\n");
      } else {
        printf("not ok 22 - vub_get_tags_sequence_hash failed: hash1=%llu, "
               "hash2=%llu, hash2_mod=%llu\n",
               (unsigned long long)hash1, (unsigned long long)hash2,
               (unsigned long long)hash2_mod);
      }

      free(tmp_v);
      vub_destroy(ctx1);
      vub_destroy(ctx2);
    } else {
      printf("not ok 22 - vub_init failed for hash context\n");
    }
  }

  /* Test 23: Verify HeavyKeeper noise pruning */
  {
    vub_config_t hk_cfg = {.dimension = 128,
                           .max_entries = 10,
                           .metric = VUB_METRIC_COSINE,
                           .storage_file = NULL,
                           .max_hash_frequency = 3};
    vub_ctx_t *hk_ctx = vub_init(&hk_cfg);
    if (hk_ctx) {
      vub_seq_event_t ev1 = {.feature_hash = 100, .timestamp = 0.0f};
      vub_seq_event_t ev2 = {.feature_hash = 200, .timestamp = 0.0f};

      /* Insert ev1 multiple times (4 times, which exceeds
       * max_hash_frequency=3) */
      vub_insert_sequence(hk_ctx, "song1", &ev1, 1);
      vub_insert_sequence(hk_ctx, "song2", &ev1, 1);
      vub_insert_sequence(hk_ctx, "song3", &ev1, 1);
      vub_insert_sequence(hk_ctx, "song4", &ev1, 1);

      /* Insert ev2 only once (should NOT be pruned) */
      vub_insert_sequence(hk_ctx, "song5", &ev2, 1);

      /* Query for song4 (using feature_hash 100) -> should have no matching
       * postings since it was pruned! */
      vub_query_result_t results[5];
      memset(results, 0, sizeof(results));
      int match_count1 = vub_match_sequence(hk_ctx, &ev1, 1, 1.0f, 5, results);

      /* Query for song5 (using feature_hash 200) -> should match! */
      memset(results, 0, sizeof(results));
      int match_count2 = vub_match_sequence(hk_ctx, &ev2, 1, 1.0f, 5, results);

      if (match_count1 == 3 && match_count2 > 0) {
        printf("ok 23 - HeavyKeeper correctly prunes high-frequency noise "
               "hashes\n");
      } else {
        printf("not ok 23 - HeavyKeeper failed: match_count1=%d (expected 3), "
               "match_count2=%d (expected >0)\n",
               match_count1, match_count2);
      }

      int k;
      for (k = 0; k < match_count2; k++) {
        vub_query_result_free(&results[k]);
      }

      vub_destroy(hk_ctx);
    } else {
      printf("not ok 23 - vub_init failed for HeavyKeeper context\n");
    }
  }

  /* Test 24: Verify Sliding HeavyKeeper tag popularity tracking */
  {
    float q_vec[128];
    int i;
    for (i = 0; i < 128; i++) {
      q_vec[i] = v1[i];
    }
    vub_query_result_t results[5];

    /* Query tag "title" 3 times */
    memset(results, 0, sizeof(results));
    vub_query(ctx, q_vec, "title", 5, results);
    memset(results, 0, sizeof(results));
    vub_query(ctx, q_vec, "title", 5, results);
    memset(results, 0, sizeof(results));
    vub_query(ctx, q_vec, "title", 5, results);

    /* Query tag "body" 1 time */
    memset(results, 0, sizeof(results));
    vub_query(ctx, q_vec, "body", 5, results);

    char tags[10][160];
    uint32_t counts[10];
    memset(tags, 0, sizeof(tags));
    memset(counts, 0, sizeof(counts));

    int pop_count = vub_get_popular_tags(ctx, tags, counts, 5);

    /* Verify counts and order */
    int found_title = -1;
    int found_body = -1;
    int k;
    for (k = 0; k < pop_count; k++) {
      if (strcmp(tags[k], "title") == 0) {
        found_title = k;
      } else if (strcmp(tags[k], "body") == 0) {
        found_body = k;
      }
    }

    if (found_title >= 0 && found_body >= 0 &&
        counts[found_title] > counts[found_body]) {
      printf("ok 24 - Sliding HeavyKeeper correctly tracks tag query "
             "popularity\n");
    } else {
      printf("not ok 24 - Sliding HeavyKeeper failed: pop_count=%d, "
             "found_title=%d, found_body=%d\n",
             pop_count, found_title, found_body);
    }
  }

  /* Test 25: Verify vex_parse_code_object on vub_engine.o */
  {
    vex_segment_t *obj_segs = calloc(100, sizeof(vex_segment_t));
    int obj_count = vex_parse_code_object("vub_engine.o", 128, obj_segs, 100);
    if (obj_count > 0) {
      printf("ok 25 - vex_parse_code_object successfully parsed object file: "
             "%d segments\n",
             obj_count);
      int i;
      for (i = 0; i < obj_count; i++) {
        free(obj_segs[i].vector);
      }
    } else {
      printf("not ok 25 - vex_parse_code_object failed to parse: %d\n",
             obj_count);
    }
    free(obj_segs);
  }

  /* Removed Test 26 (vex_parse_video) */

  free(v1);
  free(v2);
  free(v3);
  vub_destroy(ctx);
  return 0;
}
