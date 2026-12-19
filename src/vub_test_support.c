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

static int raw_string_boundaries(const char *path) {
  const char *prefixes[] = {"R", "u8R", "uR", "UR", "LR"};
  const char *delimiters[] = {"", "tag", "abcdefghijklmnop", "a\"b"};
  for (size_t p = 0; p < sizeof(prefixes) / sizeof(*prefixes); p++) {
    for (size_t d = 0; d < sizeof(delimiters) / sizeof(*delimiters); d++) {
      char source[1024];
      snprintf(
          source, sizeof(source),
          "const auto *outside = %s\"%s(\" } {)%s\";\n"
          "auto first() {\n"
          " const auto *value = %s\"%s(embedded quote: \" and braces: } {\n"
          "// comment marker and backslash: \\\"\n"
          "near terminator: )wrong\" and repeated parens: ))\n"
          ")%s\";\n"
          " return value;\n"
          "}\nint second() {return 2;}\n",
          prefixes[p], delimiters[d], delimiters[d], prefixes[p], delimiters[d],
          delimiters[d]);
      vex_segment_t segments[8] = {{0}};
      float expected[128];
      int okay = write_text(path, source);
      int count = vex_parse_code(path, 128, segments, 8);
      const char *first = strstr(source, "auto first()");
      const char *second = strstr(source, "int second()");
      okay &= count == 2 &&
              segments[0].start_offset == strchr(first, '{') - source &&
              segments[0].end_offset ==
                  strstr(source, "}\nint second") - source + 1 &&
              segments[0].start_line == 2 && segments[0].end_line == 8 &&
              segments[1].start_offset == strchr(second, '{') - source &&
              segments[1].end_offset == (int)strlen(source) - 1 &&
              segments[1].start_line == 9 && segments[1].end_line == 9;
      if (count == 2) {
        memcpy(expected, segments[0].vector, sizeof(expected));
      }
      free_segments(segments, count);
      if (!okay) {
        return 0;
      }

      snprintf(source, sizeof(source),
               "auto first() { const auto *value = %s\"%s(plain)%s\";"
               " return value; }\nint second() {return 2;}\n",
               prefixes[p], delimiters[d], delimiters[d]);
      okay = write_text(path, source);
      count = vex_parse_code(path, 128, segments, 8);
      okay &= count == 2 &&
              memcmp(expected, segments[0].vector, sizeof(expected)) == 0;
      free_segments(segments, count);
      if (!okay) {
        return 0;
      }
    }
  }
  /* non-raw strings after raw prefixes in headers/C++ must keep quotes intact
   */
  const char *non_raw =
      "#define R \"prefix\"\n"
      "const char *a(void) {return R\"body\";}\n"
      "const char *b(void) {return u8R\"a\\\"b{\";}\n"
      "const char *c(void) {return LR\"abcdefghijklmnopq(}\";}\n"
      "int d(void) {return 2;}\n";
  vex_segment_t fallback[8] = {{0}};
  int okay = write_text(path, non_raw);
  int count = vex_parse_code(path, 128, fallback, 8);
  okay &= count == 4 && fallback[0].start_line == 2 &&
          fallback[0].end_line == 2 && fallback[1].start_line == 3 &&
          fallback[1].end_line == 3 && fallback[2].start_line == 4 &&
          fallback[2].end_line == 4 && fallback[3].start_line == 5 &&
          fallback[3].end_line == 5;
  free_segments(fallback, count);
  return okay;
}

int main(void) {
  printf("1..29\n");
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

  check(raw_string_boundaries(cpp_path),
        "C++ raw string prefixes and delimiters preserve blocks and token "
        "histograms");

  const char *macro_strings = "#define R \"prefix\"\n"
                              "const char *a(void) {return R\"body\";}\n"
                              "const char *b(void) {return R\"(body)\";}\n"
                              "int c(void) {return 2;}\n";
  okay = write_text(code_path, macro_strings);
  count = vex_parse_code(code_path, 128, segments, 8);
  check(okay && count == 3 && segments[0].start_line == 2 &&
            segments[0].end_line == 2 && segments[1].start_line == 3 &&
            segments[1].end_line == 3 && segments[2].start_line == 4 &&
            segments[2].end_line == 4 &&
            memcmp(segments[0].vector, segments[1].vector, sizeof(expected)) ==
                0,
        "C macro names before ordinary strings do not start C++ raw literals");
  free_segments(segments, count);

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

  /* verify unmatched closing brace clamping and comment column tracking */
  const char *comment_src = "}\n/*c*/int f(void) {return 1;}\n";
  okay = write_text(code_path, comment_src);
  count = vex_parse_code(code_path, 128, segments, 8);
  check(okay && count == 1 && segments[0].start_line == 2 &&
            segments[0].start_col == 18 && segments[0].end_line == 2 &&
            segments[0].end_col == 28,
        "code parser clamps stray braces and tracks inline comment columns");
  free_segments(segments, count);

  /* verify LLVM IR function boundaries and non-SSA opcode extraction */
  okay =
      write_text(code_path, "const char *eq_str = \"k=v\";\n"
                            "void store_only(int *p) { *p = 7; }\n"
                            "int load_add(const int *p) { return *p + 1; }\n");
  count = vex_parse_code_llvm(code_path, 128, segments, 8);
  int store_nonzero = 0;
  if (count == 2) {
    for (int i = 0; i < 128; i++) {
      if (segments[0].vector[i] > 0.0f) {
        store_nonzero = 1;
        break;
      }
    }
  }
  check(okay && count == 2 && store_nonzero &&
            memcmp(segments[0].vector, segments[1].vector, sizeof(expected)) !=
                0,
        "LLVM parser isolates store-only functions from trailing IR metadata");
  free_segments(segments, count);

  /* verify vex_parse_code_object fails cleanly on corrupt/non-object input */
  okay = write_text(text_path, "not an ELF or Mach-O object file\n");
  int obj_err = vex_parse_code_object(text_path, 128, segments, 8);
  check(okay && obj_err < 0,
        "object parser returns an error on non-object input");

  /* verify VEX argument validation across all entry points */
  check(vex_parse_text(NULL, 128, segments, 8) == -1 &&
            vex_parse_text(text_path, 0, segments, 8) == -1 &&
            vex_parse_code(text_path, 128, NULL, 8) == -1 &&
            vex_parse_code_ast(text_path, 128, segments, 0) == -1 &&
            vex_parse_code_llvm(NULL, 128, segments, 8) == -1 &&
            vex_parse_code_object(text_path, -4, segments, 8) == -1,
        "all VEX parsers reject NULL pointers and non-positive bounds");

  /* verify AST parser filters included headers and preserves main-file lines */
  const char *ast_included = "#include <stdlib.h>\n"
                             "int first_fn(int x) {\n"
                             "  return x + 1;\n"
                             "}\n"
                             "int second_fn(int y) {\n"
                             "  return y * 2;\n"
                             "}\n";
  okay = write_text(code_path, ast_included);
  count = vex_parse_code_ast(code_path, 128, segments, 8);
  check(okay && count == 2 && segments[0].start_line == 2 &&
            segments[0].end_line == 4 &&
            segments[0].start_offset < segments[0].end_offset &&
            segments[1].start_line == 5 && segments[1].end_line == 7 &&
            segments[1].start_offset < segments[1].end_offset,
        "AST parser filters included headers and extracts main-file spans");
  free_segments(segments, count);

  /* verify AST parser captures C++ constructors, methods, and destructors */
  const char *ast_cpp = "struct Box {\n"
                        "  int v;\n"
                        "  Box(int x) : v(x) {}\n"
                        "  int get() const { return v; }\n"
                        "  ~Box() { v = 0; }\n"
                        "};\n";
  okay = write_text(cpp_path, ast_cpp);
  count = vex_parse_code_ast(cpp_path, 128, segments, 8);
  check(okay && count == 3 && segments[0].start_line == 3 &&
            segments[1].start_line == 4 && segments[2].start_line == 5,
        "AST parser emits C++ constructors, methods, and destructors");
  free_segments(segments, count);

  /* verify AST parser emits each C++ template definition once */
  const char *ast_templates =
      "#define DEFINE_PAIR int pair_a() { return 1; } int pair_b() { return "
      "2; }\n"
      "template <typename T>\n"
      "T add(T a, T b) { return a + b; }\n"
      "template <>\n"
      "char add<char>(char a, char b) { return a; }\n"
      "template <typename T>\n"
      "struct Box {\n"
      "  T v;\n"
      "  Box(T x) : v(x) {}\n"
      "  T get() const { return v; }\n"
      "  T out() const;\n"
      "};\n"
      "template <typename T>\n"
      "T Box<T>::out() const { return v; }\n"
      "template struct Box<int>;\n"
      "template <>\n"
      "struct Box<char> {\n"
      "  int char_get() const { return 3; }\n"
      "  DEFINE_PAIR\n"
      "};\n"
      "int use() {\n"
      "  Box<int> bi(1);\n"
      "  Box<double> bd(2.0);\n"
      "  Box<char> bc;\n"
      "  return add(1, 2) + (int)add(1.0, 2.0) + add('a', 'b') +\n"
      "         bi.get() + bi.out() + (int)bd.get() + (int)bd.out() +\n"
      "         bc.char_get() + bc.pair_a() + bc.pair_b();\n"
      "}\n";
  okay = write_text(cpp_path, ast_templates);
  vex_segment_t tpl_segments[24];
  count = vex_parse_code_ast(cpp_path, 128, tpl_segments, 24);
  check(
      okay && count == 9 && tpl_segments[0].start_line == 3 &&
          tpl_segments[1].start_line == 4 && tpl_segments[2].start_line == 9 &&
          tpl_segments[3].start_line == 10 &&
          tpl_segments[4].start_line == 13 &&
          tpl_segments[5].start_line == 18 &&
          tpl_segments[6].start_line == 19 &&
          tpl_segments[7].start_line == 19 && tpl_segments[8].start_line == 21,
      "AST parser counts each C++ template source definition once");
  free_segments(tpl_segments, count);

  /* verify AST parser preserves full main-file source ranges */
  char prefix_inc[256], end_inc[256];
  snprintf(prefix_inc, sizeof(prefix_inc), "%s/prefix.inc", directory);
  snprintf(end_inc, sizeof(end_inc), "%s/end.inc", directory);
  const char *ast_split = "int split_end(void) {\n"
                          "  int x = 1;\n"
                          "  int y = 2;\n"
                          "#include \"end.inc\"\n"
                          "#include \"prefix.inc\"\n"
                          "split_begin(void) {\n"
                          "  return 2;\n"
                          "}\n"
                          "#define WRAP(x) x\n"
                          "WRAP(int wrapped_fn(void) {\n"
                          "  return 3;\n"
                          "})\n";
  okay = write_text(prefix_inc, "static inline int\n") &&
         write_text(end_inc, "  return x + y;\n}\n") &&
         write_text(code_path, ast_split);
  count = vex_parse_code_ast(code_path, 128, segments, 8);
  check(okay && count == 3 && segments[0].start_line == 1 &&
            segments[0].end_line == 3 &&
            segments[0].start_offset < segments[0].end_offset &&
            segments[1].start_line == 6 && segments[1].end_line == 8 &&
            segments[1].start_offset < segments[1].end_offset &&
            segments[2].start_line == 10 && segments[2].end_line == 12 &&
            segments[2].start_offset < segments[2].end_offset,
        "AST parser resolves full main-file source ranges across includes and "
        "macro arguments");
  free_segments(segments, count);
  unlink(prefix_inc);
  unlink(end_inc);

  /* verify macro overloads, nested macros, and multi-line macro invocations */
  const char *ast_macros =
      "#define GEN_ONE(T) int ov(T x) { return (int)x; }\n"
      "#define GEN_TWO GEN_ONE(int) GEN_ONE(double)\n"
      "GEN_TWO\n"
      "#define WRAP2(x) x\n"
      "#define DEFINE_IT WRAP2(int nested_fn(void) { return 1; })\n"
      "DEFINE_IT\n"
      "#define DEF_FN(name, val) int name(void) { return val; }\n"
      "DEF_FN(\n"
      "  macro_fn,\n"
      "  42\n"
      ")\n";
  okay = write_text(cpp_path, ast_macros);
  count = vex_parse_code_ast(cpp_path, 128, segments, 8);
  check(okay && count == 4 && segments[0].start_line == 3 &&
            segments[0].end_line == 3 && segments[1].start_line == 3 &&
            segments[1].end_line == 3 && segments[2].start_line == 6 &&
            segments[2].end_line == 6 && segments[3].start_line == 8 &&
            segments[3].end_line == 11 &&
            segments[3].start_offset < segments[3].end_offset,
        "AST parser preserves macro overloads, nested macro lines, and full "
        "macro invocations");
  free_segments(segments, count);

  unlink(text_path);
  unlink(code_path);
  unlink(cpp_path);
  unlink(llvm_path);
  rmdir(directory);
  return failures ? 1 : 0;
}
