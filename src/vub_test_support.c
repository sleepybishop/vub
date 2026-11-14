#include "vex.h"
#include "vub_engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int test_number;
static int failures;

static void check(int okay, const char *description) {
  printf("%s %d - %s\n", okay ? "ok" : "not ok", ++test_number, description);
  failures += !okay;
}

static int write_text(const char *path, const char *text) {
  FILE *f = fopen(path, "w");
  if (!f) {
    return 0;
  }
  int okay = fputs(text, f) >= 0;
  return fclose(f) == 0 && okay;
}

static int write_deep_expression(const char *path) {
  FILE *f = fopen(path, "w");
  if (!f) {
    return 0;
  }
  int okay = fputs("int a(void) {return 1", f) >= 0;
  for (int i = 1; i < 1100; i++) {
    okay &= fputs("+1", f) >= 0;
  }
  okay &= fputs(";}\nint b(void) {return 1;}\n", f) >= 0;
  return fclose(f) == 0 && okay;
}

static void free_segments(vex_segment_t *segments, int count) {
  for (int i = 0; i < count; i++) {
    free(segments[i].vector);
  }
  memset(segments, 0, 8 * sizeof(*segments));
}

static int query_tag(vub_ctx_t *ctx, const char *tag) {
  float vector[2] = {1.0f, 0.0f};
  vub_query_result_t result = {0};
  int count = vub_query(ctx, vector, tag, 1, &result);
  vub_query_results_free(&result, count);
  return count >= 0;
}

static int popularity(vub_ctx_t *ctx, const char *tag) {
  char tags[10][160];
  uint32_t counts[10];
  int count = vub_get_popular_tags(ctx, tags, counts, 10);
  for (int i = 0; i < count; i++) {
    if (strcmp(tags[i], tag) == 0) {
      return (int)counts[i];
    }
  }
  return 0;
}

int main(void) {
  printf("1..20\n");
  char directory[] = "/tmp/vub-support-XXXXXX";
  if (!mkdtemp(directory)) {
    fprintf(stderr, "cannot create support test directory\n");
    return 1;
  }
  char text_path[256], code_path[256], cpp_path[256], llvm_path[260];
  snprintf(text_path, sizeof(text_path), "%s/text.txt", directory);
  snprintf(code_path, sizeof(code_path), "%s/input.c", directory);
  snprintf(cpp_path, sizeof(cpp_path), "%s/input.cpp", directory);
  snprintf(llvm_path, sizeof(llvm_path), "%s.ll", code_path);
  vex_segment_t segments[8] = {{0}};
  float expected[128];
  int okay = write_text(text_path, "hello");
  int count = vex_parse_text(text_path, 128, segments, 8);
  check(okay && count == 1 && segments[0].start_offset == 0 &&
            segments[0].end_offset == 5,
        "single word at EOF produces its complete segment");
  free_segments(segments, count);

  okay = write_text(text_path, "hello world ");
  count = vex_parse_text(text_path, 128, segments, 8);
  okay &= count == 1;
  memset(expected, 0, sizeof(expected));
  if (count == 1) {
    memcpy(expected, segments[0].vector, sizeof(expected));
  }
  free_segments(segments, count);
  okay &= write_text(text_path, "hello world");
  count = vex_parse_text(text_path, 128, segments, 8);
  check(okay && count == 1 &&
            memcmp(expected, segments[0].vector, sizeof(expected)) == 0,
        "final unterminated word contributes to the text vector");
  free_segments(segments, count);

  const char *source = "int f(void) {\n"
                       " char a = '}'; char b = '{'; char q = '\\'';\n"
                       " const char *s = \"{ignored}\";\n"
                       " return a + b + q;\n"
                       "}\nint g(void) {return 2;}\n";
  okay = write_text(code_path, source);
  count = vex_parse_code(code_path, 128, segments, 8);
  int first_end = (int)(strstr(source, "}\nint g") - source) + 1;
  check(okay && count == 2 && segments[0].end_offset == first_end &&
            segments[0].end_line == 5 && segments[1].start_line == 6,
        "character and escaped quote literals preserve C block boundaries");
  free_segments(segments, count);

  const struct {
    const char *literal;
    const char *description;
  } separated_numbers[] = {{"1'000", "decimal"},
                           {"0xA'BC", "hexadecimal"},
                           {"0b10'01", "binary"},
                           {"1.2'5", "fractional"},
                           {"1e+1'0", "decimal exponent"},
                           {"0x1.a'fp+10", "hexadecimal floating-point"},
                           {"0x1.afp+1'0", "hexadecimal exponent"},
                           {".1'25e+10", "leading-dot floating-point"}};
  for (size_t i = 0; i < sizeof(separated_numbers) / sizeof(*separated_numbers);
       i++) {
    char cpp_source[512], description[160];
    snprintf(cpp_source, sizeof(cpp_source),
             "constexpr auto outside = %s;\n"
             "double f(void) {\n"
             " wchar_t close = L'}'; char16_t open = u'{';\n"
             " char32_t quote = U'\\''; char escaped = '\\\\';\n"
             " return %s;\n"
             "}\nint g(void) {return 2;}\n",
             separated_numbers[i].literal, separated_numbers[i].literal);
    snprintf(
        description, sizeof(description),
        "C++ %s separators and character literals preserve block boundaries",
        separated_numbers[i].description);
    okay = write_text(cpp_path, cpp_source);
    count = vex_parse_code(cpp_path, 128, segments, 8);
    const char *first = strstr(cpp_source, "double f(void)");
    const char *second = strstr(cpp_source, "int g(void)");
    check(okay && count == 2 &&
              segments[0].start_offset == strchr(first, '{') - cpp_source &&
              segments[0].end_offset ==
                  strstr(cpp_source, "}\nint g") - cpp_source + 1 &&
              segments[0].start_line == 2 && segments[0].end_line == 6 &&
              segments[0].end_col == 1 &&
              segments[1].start_offset == strchr(second, '{') - cpp_source &&
              segments[1].end_offset == (int)strlen(cpp_source) - 1 &&
              segments[1].start_line == 7 && segments[1].end_line == 7,
          description);
    free_segments(segments, count);
  }

  okay = write_text(code_path, "int a(void) {return 1;}\n"
                               "int b(void) {return a();}\n");
  count = vex_parse_code_ast(code_path, 128, segments, 8);
  check(okay && count == 2,
        "AST function references do not split function definitions");
  free_segments(segments, count);

  okay = write_text(code_path, "int declaration(void);\n"
                               "int a(void) {return 1;}\n"
                               "int b(void) {return 1;}\n");
  count = vex_parse_code_ast(code_path, 128, segments, 8);
  check(okay && count == 2 &&
            memcmp(segments[0].vector, segments[1].vector, sizeof(expected)) ==
                0,
        "AST skips prototypes and isolates each definition's histogram");
  if (count == 2) {
    memcpy(expected, segments[1].vector, sizeof(expected));
  }
  free_segments(segments, count);

  count = vex_parse_code_ast(code_path, 128, segments, 1);
  check(count == 1, "AST output respects the segment capacity");
  free_segments(segments, count);

  okay = write_deep_expression(code_path);
  count = vex_parse_code_ast(code_path, 128, segments, 8);
  check(okay && count == 2 &&
            memcmp(segments[0].vector, expected, sizeof(expected)) != 0 &&
            memcmp(segments[1].vector, expected, sizeof(expected)) == 0,
        "deep AST expression preserves two independent function histograms");
  okay &= count == 2;
  if (count == 2) {
    memcpy(expected, segments[0].vector, sizeof(expected));
  }
  free_segments(segments, count);
  count = vex_parse_code_ast(code_path, 128, segments, 1);
  check(
      okay && count == 1 &&
          memcmp(segments[0].vector, expected, sizeof(expected)) == 0,
      "deep AST output respects capacity without changing the first histogram");
  free_segments(segments, count);

  okay = write_text(code_path, "int a(void) {return 1;}\n"
                               "int b(void) {return 1;}\n");
  okay &= write_text(llvm_path, "user-owned LLVM data\n");
  count = vex_parse_code_llvm(code_path, 128, segments, 8);
  char preserved[64] = {0};
  FILE *f = fopen(llvm_path, "r");
  if (f) {
    okay &= fgets(preserved, sizeof(preserved), f) != NULL;
    fclose(f);
  }
  check(okay && f && count == 2 &&
            strcmp(preserved, "user-owned LLVM data\n") == 0,
        "LLVM parsing preserves an existing input-adjacent IR file");
  free_segments(segments, count);

  okay = write_text(code_path, "int valid(void) {return 1;}\n"
                               "int invalid(void) {return undefined_name;}\n");
  int ast_error = vex_parse_code_ast(code_path, 128, segments, 8);
  free_segments(segments, ast_error);
  int llvm_error = vex_parse_code_llvm(code_path, 128, segments, 8);
  check(okay && ast_error < 0 && llvm_error < 0,
        "AST and LLVM compiler failures return errors instead of partial data");
  free_segments(segments, llvm_error);

  vub_config_t config = {
      .dimension = 2, .max_entries = 4, .metric = VUB_METRIC_COSINE};
  vub_ctx_t *ctx = vub_init(&config);
  float vector[2] = {1.0f, 0.0f};
  vub_segment_t segment = {.vector = vector, .boost = 1.0f};
  okay = ctx && vub_insert_segments(ctx, "doc", &segment, 1, NULL, 0) == 0;
  if (okay) {
    /* these four tags each occupy one row of new-tag's default SHK buckets;
     * age them near expiration, then replace them through ordinary queries */
    const char *old_tags[] = {"old-0-72", "old-1-551", "old-2-839",
                              "old-3-1153"};
    for (int i = 0; i < 4; i++) {
      okay &= query_tag(ctx, old_tags[i]);
    }
    for (int i = 0; i < 914; i++) {
      okay &= query_tag(ctx, "filler-0");
    }
    okay &= query_tag(ctx, "new-tag") && popularity(ctx, "new-tag") == 1;
    for (int i = 0; i < 102; i++) {
      okay &= query_tag(ctx, "filler-0");
    }
  }
  check(okay && popularity(ctx, "new-tag") == 1,
        "colliding replacement tags retain fresh counts across an old expiry");
  if (ctx) {
    for (int i = 0; i < 1024; i++) {
      okay &= query_tag(ctx, "filler-0");
    }
  }
  check(okay && popularity(ctx, "new-tag") == 0,
        "replacement popularity still expires after the complete window");
  vub_destroy(ctx);
  unlink(text_path);
  unlink(code_path);
  unlink(cpp_path);
  unlink(llvm_path);
  rmdir(directory);
  return failures ? 1 : 0;
}
