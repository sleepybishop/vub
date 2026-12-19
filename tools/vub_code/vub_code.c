#include "vex.h"
#include "vub_engine.h"
#include "vub_math.h"
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <fnmatch.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define VUB_CODE_MAGIC 0x444F4356U /* "VCOD" */
#define VUB_CODE_VERSION 8U
#define VUB_CODE_MAX_DEPS 65536U
#define VUB_CODE_DEFAULT_DIM 512
#define VUB_CODE_DEFAULT_MIN_NODES 18
#define VUB_CODE_DEFAULT_CACHE ".vub-code.idx"
#define VUB_CODE_MAX_LCS_SIDE 1024
#define VUB_CODE_MAX_LCS_CELLS (VUB_CODE_MAX_LCS_SIDE * VUB_CODE_MAX_LCS_SIDE)

typedef enum { MODE_AUTO = 0, MODE_AST, MODE_LEXER } parse_mode_t;

typedef struct {
  char *path;
  uint64_t dev;
  uint64_t ino;
  int64_t mtime_ns;
  int64_t size;
} dep_rec_t;

typedef struct {
  char *path;
  int64_t mtime_ns;
  int64_t size;
  uint64_t compile_hash;
  int parser_used; /* 1: clang ast, 2: lexer, 3: tree-sitter ast */
  dep_rec_t *deps;
  int dep_count;
  /* lazily populated for source comparisons, never serialized */
  int first_unit, unit_count;
  int tokens_loaded;
  uint32_t *tokens;
} file_rec_t;

typedef struct {
  char *file;
  char *source_file; /* optional DWARF source file for binary units */
  char name[128];
  char kind[32];
  int start_line;
  int end_line;
  int start_col;
  int end_col;
  int start_offset;
  int end_offset;
  int node_count;
  int active_lines;
  int unique_features;
  int is_test;
  uint64_t sym_hash;
  int seq_count;
  uint32_t *seq_hashes;
  int *seq_lines;
  int file_index;
  const uint32_t *tokens; /* borrowed slice of file_rec_t.tokens */
  int token_count;
  float *raw_vec;
  float *norm_vec;
} unit_rec_t;

typedef struct {
  char *file;
  char *dir;
  char **flags;
  int flag_count;
} cc_entry_t;

typedef struct {
  cc_entry_t *entries;
  int count;
  int cap;
} compile_db_t;

typedef struct {
  char **patterns;
  int count;
  int cap;
} ignore_list_t;

typedef struct {
  int dimension;
  parse_mode_t mode;
  int min_nodes;
  file_rec_t *files;
  int file_count;
  int file_cap;
  unit_rec_t *units;
  int unit_count;
  int unit_cap;
  float *idf;
  vub_ctx_t *vec_ctx;
  vub_ctx_t *seq_ctx;
} corpus_t;

typedef struct {
  parse_mode_t mode;
  int dimension;
  int min_nodes;
  int min_lines;
  int top_n;
  float min_score;
  float fail_on_score;
  int json_out;
  int sarif_out;
  int no_cache;
  int no_verify;
  int no_tests;
  int cache_required;
  int skip_cache_write;
  int explain_fallback;
  int module_depth;
  int include_internal;
  const char *cache_path;
  const char *cc_path;
  const char *kind_filter;
  const char *snippet;
  const char *rules_path;
  const char **excludes;
  int exclude_count;
} cli_opts_t;

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static void json_print_escaped(const char *s) {
  putchar('"');
  if (s) {
    const unsigned char *p = (const unsigned char *)s;
    while (*p) {
      unsigned char c = *p++;
      if (c == '"' || c == '\\') {
        putchar('\\');
        putchar((int)c);
      } else if (c == '\n') {
        fputs("\\n", stdout);
      } else if (c == '\r') {
        fputs("\\r", stdout);
      } else if (c == '\t') {
        fputs("\\t", stdout);
      } else if (c < 0x20) {
        printf("\\u%04x", (unsigned int)c);
      } else {
        putchar((int)c);
      }
    }
  }
  putchar('"');
}

/* SARIF 2.1.0 output helpers */
static void sarif_begin(void) {
  printf("{\"$schema\":\"https://json.schemastore.org/sarif-2.1.0.json\","
         "\"version\":\"2.1.0\",\"runs\":[{\"tool\":{\"driver\":{\"name\":"
         "\"vub_code\",\"version\":\"1.0.0\"}},\"results\":[");
}

static void sarif_print_uri(const char *path) {
  static const char hex[] = "0123456789ABCDEF";
  putchar('"');
  if (path) {
    if (path[0] == '/') {
      fputs("file://", stdout);
    }
    const unsigned char *p = (const unsigned char *)path;
    while (*p) {
      unsigned char c = *p++;
      if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
          (c >= '0' && c <= '9') || c == '-' || c == '.' || c == '_' ||
          c == '~' || c == '/') {
        putchar((int)c);
      } else {
        putchar('%');
        putchar(hex[(c >> 4) & 0xF]);
        putchar(hex[c & 0xF]);
      }
    }
  }
  putchar('"');
}

static void sarif_emit_result(int *emitted, const char *rule_id,
                              const char *level, const char *message,
                              const char *file, int start_line, int end_line,
                              const char *rel_file, int rel_start, int rel_end,
                              const char *rel_msg) {
  if (*emitted > 0) {
    putchar(',');
  }
  (*emitted)++;
  if (start_line < 1) {
    start_line = 1;
  }
  if (end_line < start_line) {
    end_line = start_line;
  }
  printf("{\"ruleId\":");
  json_print_escaped(rule_id);
  printf(",\"level\":");
  json_print_escaped(level);
  printf(",\"message\":{\"text\":");
  json_print_escaped(message);
  printf("},\"locations\":[{\"physicalLocation\":{\"artifactLocation\":"
         "{\"uri\":");
  sarif_print_uri(file);
  printf("},\"region\":{\"startLine\":%d,\"endLine\":%d}}}]", start_line,
         end_line);
  if (rel_file && rel_file[0]) {
    if (rel_start < 1) {
      rel_start = 1;
    }
    if (rel_end < rel_start) {
      rel_end = rel_start;
    }
    printf(",\"relatedLocations\":[{\"id\":1,\"physicalLocation\":"
           "{\"artifactLocation\":{\"uri\":");
    sarif_print_uri(rel_file);
    printf("},\"region\":{\"startLine\":%d,\"endLine\":%d}},\"message\":"
           "{\"text\":",
           rel_start, rel_end);
    json_print_escaped(rel_msg ? rel_msg : "related code");
    printf("}}]");
  }
  putchar('}');
}

static void sarif_end(void) { printf("]}]}\n"); }

static char *xstrdup(const char *s) {
  if (!s) {
    return NULL;
  }
  size_t n = strlen(s) + 1;
  char *copy = malloc(n);
  if (copy) {
    memcpy(copy, s, n);
  }
  return copy;
}

static int has_ext(const char *path, const char *ext) {
  const char *dot = strrchr(path, '.');
  return dot && strcmp(dot, ext) == 0;
}

static int is_c_cpp_file(const char *path) {
  return has_ext(path, ".c") || has_ext(path, ".cc") || has_ext(path, ".cpp") ||
         has_ext(path, ".cxx") || has_ext(path, ".h") || has_ext(path, ".hh") ||
         has_ext(path, ".hpp") || has_ext(path, ".hxx");
}

static int is_supported_code_file(const char *path) {
  return is_c_cpp_file(path) || has_ext(path, ".go") || has_ext(path, ".rs") ||
         has_ext(path, ".js") || has_ext(path, ".jsx") ||
         has_ext(path, ".ts") || has_ext(path, ".tsx") ||
         has_ext(path, ".java") || has_ext(path, ".cs") ||
         has_ext(path, ".zig") || has_ext(path, ".py") ||
         has_ext(path, ".swift") || has_ext(path, ".kt");
}

static char *read_entire_file(const char *path, size_t *out_len) {
  FILE *f = fopen(path, "rb");
  if (!f) {
    return NULL;
  }
  if (fseek(f, 0, SEEK_END) != 0) {
    fclose(f);
    return NULL;
  }
  long sz = ftell(f);
  if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) {
    fclose(f);
    return NULL;
  }
  size_t len = (size_t)sz;
  char *buf = malloc(len + 1);
  if (!buf) {
    fclose(f);
    return NULL;
  }
  if (len > 0 && fread(buf, 1, len, f) != len) {
    free(buf);
    fclose(f);
    return NULL;
  }
  buf[len] = '\0';
  fclose(f);
  if (out_len) {
    *out_len = len;
  }
  return buf;
}

static void ignore_list_free(ignore_list_t *ig) {
  int i;
  for (i = 0; i < ig->count; i++) {
    free(ig->patterns[i]);
  }
  free(ig->patterns);
  memset(ig, 0, sizeof(*ig));
}

static void ignore_list_load(ignore_list_t *ig, const char *root_dir) {
  char path[PATH_MAX];
  snprintf(path, sizeof(path), "%s/.gitignore", root_dir);
  FILE *f = fopen(path, "r");
  if (!f) {
    return;
  }
  char line[512];
  while (fgets(line, sizeof(line), f)) {
    size_t n = strlen(line);
    while (n > 0 &&
           (line[n - 1] == '\n' || line[n - 1] == '\r' || line[n - 1] == ' ')) {
      line[--n] = '\0';
    }
    if (n == 0 || line[0] == '#' || line[0] == '!') {
      continue;
    }
    if (line[n - 1] == '/') {
      line[--n] = '\0';
    }
    if (n == 0) {
      continue;
    }
    if (ig->count == ig->cap) {
      int ncap = ig->cap ? ig->cap * 2 : 32;
      char **np = realloc(ig->patterns, (size_t)ncap * sizeof(*np));
      if (!np) {
        break;
      }
      ig->patterns = np;
      ig->cap = ncap;
    }
    char *pat = xstrdup(line);
    if (pat) {
      ig->patterns[ig->count++] = pat;
    }
  }
  fclose(f);
}

static int ignore_list_matches(const ignore_list_t *ig, const char *rel_path,
                               const char *base_name) {
  if (strcmp(base_name, ".git") == 0 ||
      strcmp(base_name, "node_modules") == 0 ||
      strcmp(base_name, "target") == 0 || strcmp(base_name, "build") == 0 ||
      strcmp(base_name, "dist") == 0 || strcmp(base_name, "__pycache__") == 0 ||
      strcmp(base_name, "vecprjs") == 0) {
    return 1;
  }
  int i;
  for (i = 0; i < ig->count; i++) {
    const char *pat = ig->patterns[i];
    if (pat[0] == '/') {
      if (fnmatch(pat + 1, rel_path, 0) == 0) {
        return 1;
      }
    } else if (strchr(pat, '/')) {
      if (fnmatch(pat, rel_path, 0) == 0) {
        return 1;
      }
    } else {
      if (fnmatch(pat, base_name, 0) == 0) {
        return 1;
      }
    }
  }
  return 0;
}

/* minimal compile_commands.json reader */
static void compile_db_free(compile_db_t *db) {
  int i, j;
  for (i = 0; i < db->count; i++) {
    free(db->entries[i].file);
    free(db->entries[i].dir);
    for (j = 0; j < db->entries[i].flag_count; j++) {
      free(db->entries[i].flags[j]);
    }
    free(db->entries[i].flags);
  }
  free(db->entries);
  memset(db, 0, sizeof(*db));
}

static const char *skip_ws(const char *p) {
  while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') {
    p++;
  }
  return p;
}

static const char *parse_json_str(const char *p, char **out) {
  if (*p != '"') {
    return NULL;
  }
  p++;
  size_t cap = 64;
  size_t len = 0;
  char *buf = malloc(cap);
  if (!buf) {
    return NULL;
  }
  while (*p && *p != '"') {
    char c = *p++;
    if (c == '\\' && *p) {
      char e = *p++;
      if (e == 'n') {
        c = '\n';
      } else if (e == 't') {
        c = '\t';
      } else if (e == 'r') {
        c = '\r';
      } else {
        c = e;
      }
    }
    if (len + 2 >= cap) {
      cap *= 2;
      char *nb = realloc(buf, cap);
      if (!nb) {
        free(buf);
        return NULL;
      }
      buf = nb;
    }
    buf[len++] = c;
  }
  if (*p != '"') {
    free(buf);
    return NULL;
  }
  buf[len] = '\0';
  if (out) {
    *out = buf;
  } else {
    free(buf);
  }
  return p + 1;
}

static const char *skip_json_val(const char *p) {
  p = skip_ws(p);
  if (*p == '"') {
    return parse_json_str(p, NULL);
  }
  if (*p == '{' || *p == '[') {
    char open = *p++;
    char close = open == '{' ? '}' : ']';
    int depth = 1;
    while (*p && depth > 0) {
      if (*p == '"') {
        p = parse_json_str(p, NULL);
        if (!p) {
          return NULL;
        }
        continue;
      }
      if (*p == open) {
        depth++;
      } else if (*p == close) {
        depth--;
      }
      p++;
    }
    return depth == 0 ? p : NULL;
  }
  while (*p && *p != ',' && *p != '}' && *p != ']' &&
         !isspace((unsigned char)*p)) {
    p++;
  }
  return p;
}

static void cc_push_flag(char ***flags, int *count, int *cap,
                         const char *flag) {
  if (*count == *cap) {
    int ncap = *cap ? *cap * 2 : 16;
    char **nf = realloc(*flags, (size_t)ncap * sizeof(*nf));
    if (!nf) {
      return;
    }
    *flags = nf;
    *cap = ncap;
  }
  char *copy = xstrdup(flag);
  if (copy) {
    (*flags)[(*count)++] = copy;
  }
}

static void cc_join_dir(const char *dir, const char *val, char *out,
                        size_t out_size) {
  if (val[0] != '/' && dir && dir[0]) {
    snprintf(out, out_size, "%s/%s", dir, val);
  } else {
    snprintf(out, out_size, "%s", val);
  }
}

static const char *cc_resolve_forced(const char *val, const char *dir,
                                     char *const *iquote, int iquote_count,
                                     char *const *idirs, int idir_count,
                                     char *const *isys, int isys_count,
                                     char *cand, size_t cand_size) {
  if (val[0] == '/') {
    return val;
  }
  struct stat jst;
  if (dir && dir[0]) {
    int jn = snprintf(cand, cand_size, "%s/%s", dir, val);
    if (jn > 0 && (size_t)jn < cand_size && stat(cand, &jst) == 0 &&
        S_ISREG(jst.st_mode)) {
      return cand;
    }
  }
  int d;
  for (d = 0; d < iquote_count; d++) {
    if (!iquote[d]) {
      continue;
    }
    int jn = snprintf(cand, cand_size, "%s/%s", iquote[d], val);
    if (jn > 0 && (size_t)jn < cand_size && stat(cand, &jst) == 0 &&
        S_ISREG(jst.st_mode)) {
      return cand;
    }
  }
  for (d = 0; d < idir_count; d++) {
    if (!idirs[d]) {
      continue;
    }
    int jn = snprintf(cand, cand_size, "%s/%s", idirs[d], val);
    if (jn > 0 && (size_t)jn < cand_size && stat(cand, &jst) == 0 &&
        S_ISREG(jst.st_mode)) {
      return cand;
    }
  }
  for (d = 0; d < isys_count; d++) {
    if (!isys[d]) {
      continue;
    }
    int jn = snprintf(cand, cand_size, "%s/%s", isys[d], val);
    if (jn > 0 && (size_t)jn < cand_size && stat(cand, &jst) == 0 &&
        S_ISREG(jst.st_mode)) {
      return cand;
    }
  }
  /* leave -idirafter lookup to clang so standard system dirs are searched first
   */
  return val;
}

static int cc_match_joined_flag(const char *arg, const char *flag,
                                const char **val_out) {
  size_t flen = strlen(flag);
  if (strncmp(arg, flag, flen) != 0) {
    return 0;
  }
  const char *rest = arg + flen;
  if (*rest == '=') {
    if (rest[1] == '\0') {
      return 0;
    }
    *val_out = rest + 1;
    return 1;
  }
  if (*rest == '\0' || *rest == '-') {
    return 0;
  }
  *val_out = rest;
  return 1;
}

static void cc_extract_flags_from_args(char *const *args, int argc,
                                       const char *dir, char ***flags,
                                       int *flag_count, int *flag_cap) {
  /* pass 1: collect resolved search dirs in compiler order */
  char *iquote[64];
  int iquote_count = 0;
  char *idirs[128];
  int idir_count = 0;
  char *isys[64];
  int isys_count = 0;
  int i;
  for (i = 1; i < argc; i++) {
    const char *a = args[i];
    const char *v = NULL;
    if (strcmp(a, "-iquote") == 0 && i + 1 < argc && iquote_count < 64) {
      char joined[PATH_MAX];
      cc_join_dir(dir, args[++i], joined, sizeof(joined));
      iquote[iquote_count++] = xstrdup(joined);
    } else if (cc_match_joined_flag(a, "-iquote", &v) && iquote_count < 64) {
      char joined[PATH_MAX];
      cc_join_dir(dir, v, joined, sizeof(joined));
      iquote[iquote_count++] = xstrdup(joined);
    } else if (strcmp(a, "-I") == 0 && i + 1 < argc && idir_count < 128) {
      char joined[PATH_MAX];
      cc_join_dir(dir, args[++i], joined, sizeof(joined));
      idirs[idir_count++] = xstrdup(joined);
    } else if (strncmp(a, "-I", 2) == 0 && a[2] != '\0' && idir_count < 128) {
      char joined[PATH_MAX];
      cc_join_dir(dir, a + 2, joined, sizeof(joined));
      idirs[idir_count++] = xstrdup(joined);
    } else if (strcmp(a, "-isystem") == 0 && i + 1 < argc && isys_count < 64) {
      char joined[PATH_MAX];
      cc_join_dir(dir, args[++i], joined, sizeof(joined));
      isys[isys_count++] = xstrdup(joined);
    } else if (cc_match_joined_flag(a, "-isystem", &v) && isys_count < 64) {
      char joined[PATH_MAX];
      cc_join_dir(dir, v, joined, sizeof(joined));
      isys[isys_count++] = xstrdup(joined);
    }
  }

  /* pass 2: emit preprocessor/dialect flags with resolved paths */
  for (i = 1; i < argc; i++) {
    const char *a = args[i];
    const char *v = NULL;
    if (strcmp(a, "-I") == 0 || strcmp(a, "-isystem") == 0 ||
        strcmp(a, "-iquote") == 0 || strcmp(a, "-idirafter") == 0 ||
        strcmp(a, "-isystem-after") == 0 || strcmp(a, "-isysroot") == 0 ||
        strcmp(a, "--sysroot") == 0 || strcmp(a, "-F") == 0 ||
        strcmp(a, "-iframework") == 0 || strcmp(a, "-D") == 0 ||
        strcmp(a, "-U") == 0 || strcmp(a, "-include") == 0 ||
        strcmp(a, "-imacros") == 0 || strcmp(a, "-x") == 0 ||
        strcmp(a, "-target") == 0 || strcmp(a, "-iprefix") == 0 ||
        strcmp(a, "-iwithprefix") == 0 ||
        strcmp(a, "-iwithprefixbefore") == 0) {
      if (i + 1 < argc) {
        const char *val = args[++i];
        const char *emit_flag =
            (strcmp(a, "-isystem-after") == 0) ? "-idirafter" : a;
        cc_push_flag(flags, flag_count, flag_cap, emit_flag);
        if (strcmp(a, "-I") == 0 || strcmp(a, "-isystem") == 0 ||
            strcmp(a, "-iquote") == 0 || strcmp(a, "-idirafter") == 0 ||
            strcmp(a, "-isystem-after") == 0 || strcmp(a, "-isysroot") == 0 ||
            strcmp(a, "--sysroot") == 0 || strcmp(a, "-F") == 0 ||
            strcmp(a, "-iframework") == 0) {
          char joined[PATH_MAX];
          cc_join_dir(dir, val, joined, sizeof(joined));
          cc_push_flag(flags, flag_count, flag_cap, joined);
        } else if (strcmp(a, "-include") == 0 || strcmp(a, "-imacros") == 0) {
          char cand[PATH_MAX];
          const char *res = cc_resolve_forced(val, dir, iquote, iquote_count,
                                              idirs, idir_count, isys,
                                              isys_count, cand, sizeof(cand));
          cc_push_flag(flags, flag_count, flag_cap, res);
        } else {
          cc_push_flag(flags, flag_count, flag_cap, val);
        }
      }
    } else if (strncmp(a, "-include=", 9) == 0 && a[9] != '\0') {
      char cand[PATH_MAX];
      const char *res =
          cc_resolve_forced(a + 9, dir, iquote, iquote_count, idirs, idir_count,
                            isys, isys_count, cand, sizeof(cand));
      cc_push_flag(flags, flag_count, flag_cap, "-include");
      cc_push_flag(flags, flag_count, flag_cap, res);
    } else if (strncmp(a, "-imacros=", 9) == 0 && a[9] != '\0') {
      char cand[PATH_MAX];
      const char *res =
          cc_resolve_forced(a + 9, dir, iquote, iquote_count, idirs, idir_count,
                            isys, isys_count, cand, sizeof(cand));
      cc_push_flag(flags, flag_count, flag_cap, "-imacros");
      cc_push_flag(flags, flag_count, flag_cap, res);
    } else if (strncmp(a, "-I", 2) == 0 && a[2] != '\0') {
      char joined[PATH_MAX];
      cc_join_dir(dir, a + 2, joined, sizeof(joined));
      char flag_buf[PATH_MAX + 4];
      snprintf(flag_buf, sizeof(flag_buf), "-I%s", joined);
      cc_push_flag(flags, flag_count, flag_cap, flag_buf);
    } else if (cc_match_joined_flag(a, "-isystem", &v)) {
      char joined[PATH_MAX];
      cc_join_dir(dir, v, joined, sizeof(joined));
      cc_push_flag(flags, flag_count, flag_cap, "-isystem");
      cc_push_flag(flags, flag_count, flag_cap, joined);
    } else if (cc_match_joined_flag(a, "-iquote", &v)) {
      char joined[PATH_MAX];
      cc_join_dir(dir, v, joined, sizeof(joined));
      cc_push_flag(flags, flag_count, flag_cap, "-iquote");
      cc_push_flag(flags, flag_count, flag_cap, joined);
    } else if (cc_match_joined_flag(a, "-idirafter", &v)) {
      char joined[PATH_MAX];
      cc_join_dir(dir, v, joined, sizeof(joined));
      cc_push_flag(flags, flag_count, flag_cap, "-idirafter");
      cc_push_flag(flags, flag_count, flag_cap, joined);
    } else if (cc_match_joined_flag(a, "-isystem-after", &v)) {
      char joined[PATH_MAX];
      cc_join_dir(dir, v, joined, sizeof(joined));
      cc_push_flag(flags, flag_count, flag_cap, "-idirafter");
      cc_push_flag(flags, flag_count, flag_cap, joined);
    } else if (strncmp(a, "--sysroot=", 10) == 0 && a[10] != '\0') {
      char joined[PATH_MAX];
      cc_join_dir(dir, a + 10, joined, sizeof(joined));
      char flag_buf[PATH_MAX + 12];
      snprintf(flag_buf, sizeof(flag_buf), "--sysroot=%s", joined);
      cc_push_flag(flags, flag_count, flag_cap, flag_buf);
    } else if (strncmp(a, "-F", 2) == 0 && a[2] != '\0') {
      char joined[PATH_MAX];
      cc_join_dir(dir, a + 2, joined, sizeof(joined));
      cc_push_flag(flags, flag_count, flag_cap, "-F");
      cc_push_flag(flags, flag_count, flag_cap, joined);
    } else if (strncmp(a, "-D", 2) == 0 || strncmp(a, "-U", 2) == 0 ||
               strncmp(a, "-std=", 5) == 0 || strncmp(a, "--target=", 9) == 0 ||
               (strncmp(a, "-x", 2) == 0 && a[2] != '\0') ||
               strcmp(a, "-nostdinc") == 0 || strcmp(a, "-nostdinc++") == 0 ||
               strcmp(a, "-nostdlibinc") == 0 || strcmp(a, "-undef") == 0 ||
               strcmp(a, "-ansi") == 0 || strcmp(a, "-trigraphs") == 0 ||
               strcmp(a, "-pthread") == 0 || strcmp(a, "-m32") == 0 ||
               strcmp(a, "-m64") == 0 || strcmp(a, "-funsigned-char") == 0 ||
               strcmp(a, "-fsigned-char") == 0 ||
               strcmp(a, "-fshort-wchar") == 0 ||
               strcmp(a, "-fms-extensions") == 0 ||
               strcmp(a, "-fms-compatibility") == 0 ||
               strcmp(a, "-fno-exceptions") == 0 ||
               strcmp(a, "-fno-rtti") == 0 || strcmp(a, "-ObjC") == 0 ||
               strcmp(a, "-ObjC++") == 0) {
      cc_push_flag(flags, flag_count, flag_cap, a);
    }
  }
  for (i = 0; i < iquote_count; i++) {
    free(iquote[i]);
  }
  for (i = 0; i < idir_count; i++) {
    free(idirs[i]);
  }
  for (i = 0; i < isys_count; i++) {
    free(isys[i]);
  }
}

static void cc_split_command(const char *cmd, char ***out_args, int *out_argc) {
  int cap = 32;
  char **args = malloc((size_t)cap * sizeof(*args));
  int argc = 0;
  if (!args) {
    *out_args = NULL;
    *out_argc = 0;
    return;
  }
  const char *p = cmd;
  while (*p) {
    while (*p && isspace((unsigned char)*p)) {
      p++;
    }
    if (!*p) {
      break;
    }
    size_t tcap = 64, tlen = 0;
    char *tok = malloc(tcap);
    if (!tok) {
      break;
    }
    char quote = 0;
    while (*p) {
      if (!quote && isspace((unsigned char)*p)) {
        break;
      }
      if (!quote && (*p == '"' || *p == '\'')) {
        quote = *p++;
        continue;
      }
      if (quote && *p == quote) {
        quote = 0;
        p++;
        continue;
      }
      if (*p == '\\' && quote != '\'' && p[1]) {
        p++;
      }
      if (tlen + 2 >= tcap) {
        tcap *= 2;
        char *nt = realloc(tok, tcap);
        if (!nt) {
          free(tok);
          tok = NULL;
          break;
        }
        tok = nt;
      }
      tok[tlen++] = *p++;
    }
    if (!tok) {
      break;
    }
    tok[tlen] = '\0';
    if (argc == cap) {
      cap *= 2;
      char **na = realloc(args, (size_t)cap * sizeof(*na));
      if (!na) {
        free(tok);
        break;
      }
      args = na;
    }
    args[argc++] = tok;
  }
  *out_args = args;
  *out_argc = argc;
}

static void compile_db_load(compile_db_t *db, const char *path) {
  char *text = read_entire_file(path, NULL);
  if (!text) {
    return;
  }
  const char *p = skip_ws(text);
  if (*p != '[') {
    free(text);
    return;
  }
  p++;
  while (*p) {
    p = skip_ws(p);
    if (*p == ']') {
      break;
    }
    if (*p == ',') {
      p++;
      continue;
    }
    if (*p != '{') {
      break;
    }
    p++;
    char *dir = NULL;
    char *file = NULL;
    char *command = NULL;
    char **args = NULL;
    int argc = 0, arg_cap = 0;
    while (*p && *p != '}') {
      p = skip_ws(p);
      if (*p == ',') {
        p++;
        continue;
      }
      if (*p == '}') {
        break;
      }
      char *key = NULL;
      p = parse_json_str(p, &key);
      if (!p || !key) {
        free(key);
        p = NULL;
        break;
      }
      p = skip_ws(p);
      if (*p != ':') {
        free(key);
        p = NULL;
        break;
      }
      p = skip_ws(p + 1);
      if (strcmp(key, "directory") == 0) {
        free(dir);
        dir = NULL;
        p = parse_json_str(p, &dir);
      } else if (strcmp(key, "file") == 0) {
        free(file);
        file = NULL;
        p = parse_json_str(p, &file);
      } else if (strcmp(key, "command") == 0) {
        free(command);
        command = NULL;
        p = parse_json_str(p, &command);
      } else if (strcmp(key, "arguments") == 0 && *p == '[') {
        p++;
        while (*p && *p != ']') {
          p = skip_ws(p);
          if (*p == ',') {
            p++;
            continue;
          }
          if (*p == ']') {
            break;
          }
          char *arg = NULL;
          p = parse_json_str(p, &arg);
          if (!p) {
            free(arg);
            break;
          }
          if (arg) {
            if (argc == arg_cap) {
              int ncap = arg_cap ? arg_cap * 2 : 16;
              char **na = realloc(args, (size_t)ncap * sizeof(*na));
              if (!na) {
                free(arg);
                break;
              }
              args = na;
              arg_cap = ncap;
            }
            args[argc++] = arg;
          }
        }
        if (p && *p == ']') {
          p++;
        }
      } else {
        p = skip_json_val(p);
      }
      free(key);
      if (!p) {
        break;
      }
    }
    if (p && *p == '}') {
      p++;
    }
    if (file) {
      char **flags = NULL;
      int flag_count = 0, flag_cap = 0;
      if (argc > 0) {
        cc_extract_flags_from_args(args, argc, dir, &flags, &flag_count,
                                   &flag_cap);
      } else if (command) {
        char **split = NULL;
        int sc = 0;
        cc_split_command(command, &split, &sc);
        cc_extract_flags_from_args(split, sc, dir, &flags, &flag_count,
                                   &flag_cap);
        int k;
        for (k = 0; k < sc; k++) {
          free(split[k]);
        }
        free(split);
      }
      char full_path[PATH_MAX];
      const char *stored = file;
      if (file[0] != '/' && dir && dir[0]) {
        snprintf(full_path, sizeof(full_path), "%s/%s", dir, file);
        stored = full_path;
      }
      char resolved[PATH_MAX];
      if (realpath(stored, resolved)) {
        stored = resolved;
      }
      if (db->count == db->cap) {
        int ncap = db->cap ? db->cap * 2 : 64;
        cc_entry_t *ne = realloc(db->entries, (size_t)ncap * sizeof(*ne));
        if (ne) {
          db->entries = ne;
          db->cap = ncap;
        }
      }
      if (db->count < db->cap) {
        db->entries[db->count++] =
            (cc_entry_t){.file = xstrdup(stored),
                         .dir = dir ? xstrdup(dir) : NULL,
                         .flags = flags,
                         .flag_count = flag_count};
      } else {
        int k;
        for (k = 0; k < flag_count; k++) {
          free(flags[k]);
        }
        free(flags);
      }
    }
    free(dir);
    free(file);
    free(command);
    int k;
    for (k = 0; k < argc; k++) {
      free(args[k]);
    }
    free(args);
    if (!p) {
      break;
    }
  }
  free(text);
}

static const cc_entry_t *compile_db_find(const compile_db_t *db,
                                         const char *path) {
  if (!db || db->count == 0) {
    return NULL;
  }
  char resolved[PATH_MAX];
  const char *target = realpath(path, resolved) ? resolved : path;
  int i;
  for (i = 0; i < db->count; i++) {
    if (db->entries[i].file && strcmp(db->entries[i].file, target) == 0) {
      return &db->entries[i];
    }
  }
  return NULL;
}

/* corpus management and incremental cache */
static void unit_rec_free(unit_rec_t *u) {
  free(u->file);
  free(u->source_file);
  free(u->seq_hashes);
  free(u->seq_lines);
  free(u->raw_vec);
  free(u->norm_vec);
  memset(u, 0, sizeof(*u));
}

static void dep_list_free(dep_rec_t *deps, int dep_count) {
  int i;
  for (i = 0; i < dep_count; i++) {
    free(deps[i].path);
  }
  free(deps);
}

static void corpus_free(corpus_t *c) {
  int i;
  for (i = 0; i < c->file_count; i++) {
    free(c->files[i].path);
    free(c->files[i].tokens);
    dep_list_free(c->files[i].deps, c->files[i].dep_count);
  }
  free(c->files);
  for (i = 0; i < c->unit_count; i++) {
    unit_rec_free(&c->units[i]);
  }
  free(c->units);
  free(c->idf);
  vub_destroy(c->vec_ctx);
  vub_destroy(c->seq_ctx);
  memset(c, 0, sizeof(*c));
}

static int corpus_add_file(corpus_t *c, const char *path, int64_t mtime_ns,
                           int64_t size, uint64_t compile_hash, int parser_used,
                           dep_rec_t *deps, int dep_count) {
  if (c->file_count == c->file_cap) {
    int ncap = c->file_cap ? c->file_cap * 2 : 64;
    file_rec_t *nf = realloc(c->files, (size_t)ncap * sizeof(*nf));
    if (!nf) {
      dep_list_free(deps, dep_count);
      return -1;
    }
    c->files = nf;
    c->file_cap = ncap;
  }
  char *copy = xstrdup(path);
  if (!copy) {
    dep_list_free(deps, dep_count);
    return -1;
  }
  int idx = c->file_count++;
  c->files[idx] = (file_rec_t){.path = copy,
                               .mtime_ns = mtime_ns,
                               .size = size,
                               .compile_hash = compile_hash,
                               .parser_used = parser_used,
                               .deps = deps,
                               .dep_count = dep_count};
  return idx;
}

static int corpus_add_unit(corpus_t *c, const unit_rec_t *src) {
  if (c->unit_count == c->unit_cap) {
    int ncap = c->unit_cap ? c->unit_cap * 2 : 256;
    unit_rec_t *nu = realloc(c->units, (size_t)ncap * sizeof(*nu));
    if (!nu) {
      return -1;
    }
    c->units = nu;
    c->unit_cap = ncap;
  }
  c->units[c->unit_count] = *src;
  c->units[c->unit_count].file_index = -1;
  c->unit_count++;
  return 0;
}

static int write_all(FILE *f, const void *buf, size_t n) {
  return n == 0 || fwrite(buf, 1, n, f) == n;
}

static int read_all(FILE *f, void *buf, size_t n) {
  return n == 0 || fread(buf, 1, n, f) == n;
}

static int corpus_save_cache(const corpus_t *c, const char *cache_path) {
  size_t plen = strlen(cache_path);
  char *tmp = malloc(plen + 32);
  if (!tmp) {
    return -1;
  }
  snprintf(tmp, plen + 32, "%s.tmp.XXXXXX", cache_path);
  int fd = mkstemp(tmp);
  if (fd < 0) {
    free(tmp);
    return -1;
  }
  FILE *f = fdopen(fd, "wb");
  if (!f) {
    close(fd);
    unlink(tmp);
    free(tmp);
    return -1;
  }
  uint32_t hdr[6] = {VUB_CODE_MAGIC,         VUB_CODE_VERSION,
                     (uint32_t)c->dimension, (uint32_t)c->mode,
                     (uint32_t)c->min_nodes, (uint32_t)c->file_count};
  uint32_t ucount = (uint32_t)c->unit_count;
  if (!write_all(f, hdr, sizeof(hdr)) ||
      !write_all(f, &ucount, sizeof(ucount))) {
    goto fail;
  }
  int i;
  for (i = 0; i < c->file_count; i++) {
    uint32_t flen = (uint32_t)strlen(c->files[i].path);
    int32_t parser = (int32_t)c->files[i].parser_used;
    uint32_t dcount = (c->files[i].dep_count >= 0 &&
                       (uint32_t)c->files[i].dep_count <= VUB_CODE_MAX_DEPS)
                          ? (uint32_t)c->files[i].dep_count
                          : 0U;
    if (!write_all(f, &flen, sizeof(flen)) ||
        !write_all(f, c->files[i].path, flen) ||
        !write_all(f, &c->files[i].mtime_ns, sizeof(int64_t)) ||
        !write_all(f, &c->files[i].size, sizeof(int64_t)) ||
        !write_all(f, &c->files[i].compile_hash, sizeof(uint64_t)) ||
        !write_all(f, &parser, sizeof(parser)) ||
        !write_all(f, &dcount, sizeof(dcount))) {
      goto fail;
    }
    uint32_t d;
    for (d = 0; d < dcount; d++) {
      const dep_rec_t *dep = &c->files[i].deps[d];
      uint32_t dlen = (uint32_t)strlen(dep->path);
      if (!write_all(f, &dlen, sizeof(dlen)) ||
          !write_all(f, dep->path, dlen) ||
          !write_all(f, &dep->dev, sizeof(uint64_t)) ||
          !write_all(f, &dep->ino, sizeof(uint64_t)) ||
          !write_all(f, &dep->mtime_ns, sizeof(int64_t)) ||
          !write_all(f, &dep->size, sizeof(int64_t))) {
        goto fail;
      }
    }
  }
  for (i = 0; i < c->unit_count; i++) {
    const unit_rec_t *u = &c->units[i];
    uint32_t flen = (uint32_t)strlen(u->file);
    int32_t meta[11] = {u->start_line, u->end_line,     u->start_col,
                        u->end_col,    u->start_offset, u->end_offset,
                        u->node_count, u->active_lines, u->unique_features,
                        u->seq_count,  u->is_test};
    if (!write_all(f, &flen, sizeof(flen)) || !write_all(f, u->file, flen) ||
        !write_all(f, u->name, sizeof(u->name)) ||
        !write_all(f, u->kind, sizeof(u->kind)) ||
        !write_all(f, meta, sizeof(meta)) ||
        !write_all(f, u->raw_vec, (size_t)c->dimension * sizeof(float)) ||
        (u->seq_count > 0 &&
         (!write_all(f, u->seq_hashes,
                     (size_t)u->seq_count * sizeof(uint32_t)) ||
          !write_all(f, u->seq_lines, (size_t)u->seq_count * sizeof(int))))) {
      goto fail;
    }
  }
  if (fflush(f) != 0 || fclose(f) != 0) {
    f = NULL;
    goto fail;
  }
  if (rename(tmp, cache_path) != 0) {
    unlink(tmp);
    free(tmp);
    return -1;
  }
  free(tmp);
  return 0;
fail:
  if (f) {
    fclose(f);
  }
  unlink(tmp);
  free(tmp);
  return -1;
}

static int corpus_load_cache(corpus_t *c, const char *cache_path, int dim,
                             parse_mode_t mode, int min_nodes) {
  FILE *f = fopen(cache_path, "rb");
  if (!f) {
    return -1;
  }
  uint32_t hdr[6];
  uint32_t ucount = 0;
  if (!read_all(f, hdr, sizeof(hdr)) || hdr[0] != VUB_CODE_MAGIC ||
      hdr[1] != VUB_CODE_VERSION || (int)hdr[2] != dim ||
      (parse_mode_t)hdr[3] != mode || (int)hdr[4] != min_nodes ||
      !read_all(f, &ucount, sizeof(ucount))) {
    fclose(f);
    return -1;
  }
  c->dimension = dim;
  c->mode = mode;
  c->min_nodes = min_nodes;
  uint32_t i;
  for (i = 0; i < hdr[5]; i++) {
    uint32_t flen = 0;
    int64_t mt = 0, sz = 0;
    uint64_t chash = 0;
    int32_t parser = 0;
    uint32_t dcount = 0;
    if (!read_all(f, &flen, sizeof(flen)) || flen == 0 || flen > PATH_MAX) {
      goto fail;
    }
    char *path = malloc((size_t)flen + 1);
    if (!path) {
      goto fail;
    }
    if (!read_all(f, path, flen) || !read_all(f, &mt, sizeof(mt)) ||
        !read_all(f, &sz, sizeof(sz)) || !read_all(f, &chash, sizeof(chash)) ||
        !read_all(f, &parser, sizeof(parser)) ||
        !read_all(f, &dcount, sizeof(dcount)) || dcount > VUB_CODE_MAX_DEPS) {
      free(path);
      goto fail;
    }
    path[flen] = '\0';
    dep_rec_t *deps = NULL;
    if (dcount > 0) {
      deps = calloc(dcount, sizeof(*deps));
      if (!deps) {
        free(path);
        goto fail;
      }
      uint32_t d;
      for (d = 0; d < dcount; d++) {
        uint32_t dlen = 0;
        if (!read_all(f, &dlen, sizeof(dlen)) || dlen == 0 || dlen > PATH_MAX) {
          dep_list_free(deps, (int)d);
          free(path);
          goto fail;
        }
        deps[d].path = malloc((size_t)dlen + 1);
        if (!deps[d].path || !read_all(f, deps[d].path, dlen) ||
            !read_all(f, &deps[d].dev, sizeof(uint64_t)) ||
            !read_all(f, &deps[d].ino, sizeof(uint64_t)) ||
            !read_all(f, &deps[d].mtime_ns, sizeof(int64_t)) ||
            !read_all(f, &deps[d].size, sizeof(int64_t))) {
          dep_list_free(deps, (int)(d + 1));
          free(path);
          goto fail;
        }
        deps[d].path[dlen] = '\0';
      }
    }
    int rc =
        corpus_add_file(c, path, mt, sz, chash, (int)parser, deps, (int)dcount);
    free(path);
    if (rc < 0) {
      goto fail;
    }
  }
  for (i = 0; i < ucount; i++) {
    uint32_t flen = 0;
    if (!read_all(f, &flen, sizeof(flen)) || flen == 0 || flen > PATH_MAX) {
      goto fail;
    }
    unit_rec_t u;
    memset(&u, 0, sizeof(u));
    u.file = malloc((size_t)flen + 1);
    u.raw_vec = malloc((size_t)dim * sizeof(float));
    int32_t meta[11];
    if (!u.file || !u.raw_vec || !read_all(f, u.file, flen) ||
        !read_all(f, u.name, sizeof(u.name)) ||
        !read_all(f, u.kind, sizeof(u.kind)) ||
        !read_all(f, meta, sizeof(meta)) ||
        !read_all(f, u.raw_vec, (size_t)dim * sizeof(float))) {
      unit_rec_free(&u);
      goto fail;
    }
    u.file[flen] = '\0';
    u.name[sizeof(u.name) - 1] = '\0';
    u.kind[sizeof(u.kind) - 1] = '\0';
    u.start_line = meta[0];
    u.end_line = meta[1];
    u.start_col = meta[2];
    u.end_col = meta[3];
    u.start_offset = meta[4];
    u.end_offset = meta[5];
    u.node_count = meta[6];
    u.active_lines = meta[7];
    u.unique_features = meta[8];
    u.seq_count = meta[9];
    u.is_test = meta[10];
    if (u.seq_count < 0) {
      unit_rec_free(&u);
      goto fail;
    }
    if (u.seq_count > 0) {
      u.seq_hashes = malloc((size_t)u.seq_count * sizeof(uint32_t));
      u.seq_lines = malloc((size_t)u.seq_count * sizeof(int));
      if (!u.seq_hashes || !u.seq_lines ||
          !read_all(f, u.seq_hashes, (size_t)u.seq_count * sizeof(uint32_t)) ||
          !read_all(f, u.seq_lines, (size_t)u.seq_count * sizeof(int))) {
        unit_rec_free(&u);
        goto fail;
      }
    }
    if (corpus_add_unit(c, &u) != 0) {
      unit_rec_free(&u);
      goto fail;
    }
  }
  fclose(f);
  return 0;
fail:
  fclose(f);
  corpus_free(c);
  return -1;
}

static int file_find_cached(const corpus_t *cache, const char *path) {
  int i;
  for (i = 0; i < cache->file_count; i++) {
    if (strcmp(cache->files[i].path, path) == 0) {
      return i;
    }
  }
  return -1;
}

typedef struct {
  char **paths;
  int count;
  int cap;
} path_list_t;

static void path_list_push(path_list_t *pl, const char *path) {
  if (pl->count == pl->cap) {
    int ncap = pl->cap ? pl->cap * 2 : 64;
    char **np = realloc(pl->paths, (size_t)ncap * sizeof(*np));
    if (!np) {
      return;
    }
    pl->paths = np;
    pl->cap = ncap;
  }
  char *copy = xstrdup(path);
  if (copy) {
    pl->paths[pl->count++] = copy;
  }
}

static void path_list_free(path_list_t *pl) {
  int i;
  for (i = 0; i < pl->count; i++) {
    free(pl->paths[i]);
  }
  free(pl->paths);
  memset(pl, 0, sizeof(*pl));
}

static int compare_str_ptr(const void *a, const void *b) {
  const char *sa = *(const char *const *)a;
  const char *sb = *(const char *const *)b;
  return strcmp(sa, sb);
}

static void walk_dir(const char *root, const char *dir_path,
                     const ignore_list_t *ig, path_list_t *out) {
  DIR *d = opendir(dir_path);
  if (!d) {
    return;
  }
  struct dirent *ent;
  while ((ent = readdir(d)) != NULL) {
    if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) {
      continue;
    }
    char full[PATH_MAX];
    if (strcmp(dir_path, ".") == 0) {
      snprintf(full, sizeof(full), "%s", ent->d_name);
    } else {
      snprintf(full, sizeof(full), "%s/%s", dir_path, ent->d_name);
    }
    const char *rel = full;
    if (strncmp(rel, "./", 2) == 0) {
      rel += 2;
    }
    if (ignore_list_matches(ig, rel, ent->d_name)) {
      continue;
    }
    struct stat st;
    if (lstat(full, &st) != 0) {
      continue;
    }
    if (S_ISDIR(st.st_mode)) {
      walk_dir(root, full, ig, out);
    } else if (S_ISREG(st.st_mode) && is_supported_code_file(full)) {
      path_list_push(out, rel);
    }
  }
  closedir(d);
}

/* parse clang -MD -MF dependency file into canonical header metadata records */
static void parse_clang_depfile(const char *dep_path, const char *base_dir,
                                dep_rec_t **out_deps, int *out_count) {
  *out_deps = NULL;
  *out_count = 0;
  size_t len = 0;
  char *text = read_entire_file(dep_path, &len);
  if (!text || len == 0) {
    free(text);
    return;
  }
  const char *p = strchr(text, ':');
  if (!p) {
    free(text);
    return;
  }
  p++;
  dep_rec_t *deps = NULL;
  int count = 0, cap = 0;
  char tok[PATH_MAX];
  while (*p) {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') {
      p++;
    }
    if (*p == '\\' && (p[1] == '\n' || (p[1] == '\r' && p[2] == '\n'))) {
      p += (p[1] == '\r') ? 3 : 2;
      continue;
    }
    if (!*p) {
      break;
    }
    size_t tlen = 0;
    while (*p && *p != '\n' && *p != '\r') {
      if (*p == ' ' || *p == '\t') {
        break;
      }
      if (*p == '\\' && (p[1] == '\n' || (p[1] == '\r' && p[2] == '\n'))) {
        p += (p[1] == '\r') ? 3 : 2;
        break;
      }
      char ch = *p++;
      if (ch == '\\' && (*p == ' ' || *p == '#' || *p == '\\' || *p == ':')) {
        ch = *p++;
      } else if (ch == '$' && *p == '$') {
        p++;
      }
      if (tlen + 1 < sizeof(tok)) {
        tok[tlen++] = ch;
      }
    }
    tok[tlen] = '\0';
    if (tlen == 0) {
      continue;
    }
    /* preserve the opened header path without collapsing symlinks */
    char opened[PATH_MAX];
    const char *stored = tok;
    if (tok[0] != '/') {
      if (base_dir && base_dir[0]) {
        int wn = snprintf(opened, sizeof(opened), "%s/%s", base_dir, tok);
        if (wn > 0 && (size_t)wn < sizeof(opened)) {
          stored = opened;
        }
      } else {
        char cwd[PATH_MAX];
        if (getcwd(cwd, sizeof(cwd))) {
          int wn = snprintf(opened, sizeof(opened), "%s/%s", cwd, tok);
          if (wn > 0 && (size_t)wn < sizeof(opened)) {
            stored = opened;
          }
        }
      }
    }
    struct stat st;
    if (stat(stored, &st) != 0 || !S_ISREG(st.st_mode)) {
      continue;
    }
    int dup = 0;
    int k;
    for (k = 0; k < count; k++) {
      if (strcmp(deps[k].path, stored) == 0) {
        dup = 1;
        break;
      }
    }
    if (dup) {
      continue;
    }
    if ((uint32_t)count >= VUB_CODE_MAX_DEPS) {
      dep_list_free(deps, count);
      free(text);
      return;
    }
    if (count == cap) {
      int ncap = cap ? cap * 2 : 16;
      dep_rec_t *nd = realloc(deps, (size_t)ncap * sizeof(*nd));
      if (!nd) {
        dep_list_free(deps, count);
        free(text);
        return;
      }
      deps = nd;
      cap = ncap;
    }
    char *copy = xstrdup(stored);
    if (!copy) {
      dep_list_free(deps, count);
      free(text);
      return;
    }
    deps[count].path = copy;
    deps[count].dev = (uint64_t)st.st_dev;
    deps[count].ino = (uint64_t)st.st_ino;
    deps[count].mtime_ns =
        (int64_t)st.st_mtim.tv_sec * 1000000000LL + (int64_t)st.st_mtim.tv_nsec;
    deps[count].size = (int64_t)st.st_size;
    count++;
  }
  free(text);
  *out_deps = deps;
  *out_count = count;
}

static int file_deps_valid(const file_rec_t *fr) {
  if (fr->parser_used == 1 && fr->dep_count <= 0) {
    return 0;
  }
  int i;
  for (i = 0; i < fr->dep_count; i++) {
    struct stat st;
    if (stat(fr->deps[i].path, &st) != 0 || !S_ISREG(st.st_mode)) {
      return 0;
    }
    int64_t mt =
        (int64_t)st.st_mtim.tv_sec * 1000000000LL + (int64_t)st.st_mtim.tv_nsec;
    if ((uint64_t)st.st_dev != fr->deps[i].dev ||
        (uint64_t)st.st_ino != fr->deps[i].ino || mt != fr->deps[i].mtime_ns ||
        (int64_t)st.st_size != fr->deps[i].size) {
      return 0;
    }
  }
  return 1;
}

static const char *const fallback_include_dirs[] = {".", "src", "include",
                                                    "deps/vex"};

static int source_parent(const char *path, char *out, size_t cap) {
  const char *slash = strrchr(path, '/');
  if (!slash) {
    return 0;
  }
  size_t len = slash == path ? 1 : (size_t)(slash - path);
  if (len >= cap) {
    return 0;
  }
  memmove(out, path, len);
  out[len] = '\0';
  return 1;
}

static int fallback_clang_flags(const char *path, const char **flags,
                                char dirs[][PATH_MAX + 3]) {
  int count = 0;
  char parent[PATH_MAX];
  if (source_parent(path, parent, sizeof(parent))) {
    snprintf(dirs[count], sizeof(dirs[count]), "-I%s", parent);
    flags[count] = dirs[count];
    count++;
  }
  flags[count++] = "-D_GNU_SOURCE";
  size_t i;
  for (i = 0;
       i < sizeof(fallback_include_dirs) / sizeof(*fallback_include_dirs);
       i++) {
    snprintf(dirs[count], sizeof(dirs[count]), "-I%s",
             fallback_include_dirs[i]);
    flags[count] = dirs[count];
    count++;
  }
  return count;
}

static void diagnose_clang_fallback(const char *path,
                                    const compile_db_t *cc_db) {
  const cc_entry_t *cc = compile_db_find(cc_db, path);
  char abs_src[PATH_MAX];
  const char *clang_path = path;
  int use_wd = 0;
  int max_argv = (cc && cc->flag_count > 0 ? cc->flag_count : 16) + 16;
  const char **argv = malloc((size_t)max_argv * sizeof(*argv));
  if (!argv) {
    return;
  }
  int ac = 0;
  argv[ac++] = "clang";
  argv[ac++] = "-fsyntax-only";
  argv[ac++] = "-fno-color-diagnostics";
  char dirs[6][PATH_MAX + 3];
  if (cc && cc->flag_count > 0) {
    use_wd = (cc->dir && cc->dir[0] == '/');
    if (use_wd) {
      if (realpath(path, abs_src)) {
        clang_path = abs_src;
      } else if (path[0] != '/') {
        char cwd[PATH_MAX];
        if (getcwd(cwd, sizeof(cwd))) {
          int wn = snprintf(abs_src, sizeof(abs_src), "%s/%s", cwd, path);
          if (wn > 0 && (size_t)wn < sizeof(abs_src)) {
            clang_path = abs_src;
          } else {
            use_wd = 0;
          }
        } else {
          use_wd = 0;
        }
      }
    }
    if (use_wd) {
      argv[ac++] = "-working-directory";
      argv[ac++] = cc->dir;
    }
    int fi;
    for (fi = 0; fi < cc->flag_count; fi++) {
      argv[ac++] = cc->flags[fi];
    }
  } else {
    ac += fallback_clang_flags(path, argv + ac, dirs);
  }
  argv[ac++] = clang_path;
  argv[ac] = NULL;

  int pfd[2];
  if (pipe2(pfd, O_CLOEXEC) < 0) {
    free(argv);
    return;
  }
  pid_t pid = fork();
  if (pid < 0) {
    close(pfd[0]);
    close(pfd[1]);
    free(argv);
    return;
  }
  if (pid == 0) {
    close(pfd[0]);
    int devnull = open("/dev/null", O_WRONLY);
    if (devnull >= 0) {
      dup2(devnull, STDOUT_FILENO);
      close(devnull);
    }
    dup2(pfd[1], STDERR_FILENO);
    close(pfd[1]);
    execvp("clang", (char *const *)argv);
    _exit(127);
  }
  close(pfd[1]);
  free(argv);

  char buf[8192];
  size_t total = 0;
  char drain[1024];
  ssize_t nr;
  while ((nr = read(pfd[0], total + 1 < sizeof(buf) ? buf + total : drain,
                    total + 1 < sizeof(buf) ? sizeof(buf) - 1 - total
                                            : sizeof(drain))) > 0) {
    if (total + 1 < sizeof(buf)) {
      total += (size_t)nr;
    }
  }
  buf[total] = '\0';
  close(pfd[0]);
  int status = 0;
  waitpid(pid, &status, 0);

  /* pick first error line, or first non-empty diagnostic line */
  const char *best = NULL;
  size_t best_len = 0;
  const char *first = NULL;
  size_t first_len = 0;
  const char *p = buf;
  while (*p) {
    const char *nl = strchr(p, '\n');
    size_t len = nl ? (size_t)(nl - p) : strlen(p);
    while (len > 0 && (p[len - 1] == '\r' || p[len - 1] == ' ')) {
      len--;
    }
    if (len > 0) {
      if (!first) {
        first = p;
        first_len = len;
      }
      if (!best) {
        char tmp_line[512];
        size_t copy_len =
            len < sizeof(tmp_line) - 1 ? len : sizeof(tmp_line) - 1;
        memcpy(tmp_line, p, copy_len);
        tmp_line[copy_len] = '\0';
        if (strstr(tmp_line, "fatal error:") || strstr(tmp_line, "error:")) {
          best = p;
          best_len = len;
          break;
        }
      }
    }
    if (!nl) {
      break;
    }
    p = nl + 1;
  }
  if (!best && first) {
    best = first;
    best_len = first_len;
  }
  if (best && best_len > 0) {
    if (best_len > 240) {
      best_len = 240;
    }
    fprintf(stderr, "fallback: %s: %.*s\n", path, (int)best_len, best);
  } else if (WIFEXITED(status) && WEXITSTATUS(status) == 127) {
    fprintf(stderr, "fallback: %s: clang not found in PATH\n", path);
  } else {
    fprintf(stderr, "fallback: %s: clang AST extraction failed\n", path);
  }
}

static int parse_file_into_corpus(corpus_t *c, const char *path,
                                  const compile_db_t *cc_db, int *out_parser,
                                  dep_rec_t **out_deps, int *out_dep_count) {
  if (out_deps) {
    *out_deps = NULL;
  }
  if (out_dep_count) {
    *out_dep_count = 0;
  }
  int max_units = 2048;
  vex_code_unit_t *tmp = calloc((size_t)max_units, sizeof(*tmp));
  if (!tmp) {
    return -2;
  }
  int n, used;
retry:
  n = -1;
  used = 2;
  if ((c->mode == MODE_AUTO || c->mode == MODE_AST) && is_c_cpp_file(path)) {
    const cc_entry_t *cc = compile_db_find(cc_db, path);
    const char *tmpdir = getenv("TMPDIR");
    if (!tmpdir || tmpdir[0] != '/') {
      tmpdir = "/tmp";
    }
    char dep_tmp[PATH_MAX];
    int has_dep = 0;
    int dn =
        snprintf(dep_tmp, sizeof(dep_tmp), "%s/vubcode_dep_XXXXXX", tmpdir);
    if (dn > 0 && (size_t)dn < sizeof(dep_tmp)) {
      int dfd = mkstemp(dep_tmp);
      if (dfd >= 0) {
        close(dfd);
        has_dep = 1;
      }
    }
    const char *dep_base_dir = NULL;
    if (cc && cc->flag_count > 0) {
      char abs_src[PATH_MAX];
      const char *clang_path = path;
      int use_wd = (cc->dir && cc->dir[0] == '/');
      if (use_wd) {
        if (realpath(path, abs_src)) {
          clang_path = abs_src;
        } else if (path[0] != '/') {
          char cwd[PATH_MAX];
          if (getcwd(cwd, sizeof(cwd))) {
            int wn = snprintf(abs_src, sizeof(abs_src), "%s/%s", cwd, path);
            if (wn > 0 && (size_t)wn < sizeof(abs_src)) {
              clang_path = abs_src;
            } else {
              use_wd = 0;
            }
          } else {
            use_wd = 0;
          }
        }
      }
      int extra = (has_dep ? 5 : 0) + (use_wd ? 2 : 0);
      const char **all_flags =
          malloc((size_t)(cc->flag_count + extra) * sizeof(*all_flags));
      if (all_flags) {
        int fc = 0, fi;
        if (use_wd) {
          all_flags[fc++] = "-working-directory";
          all_flags[fc++] = cc->dir;
          dep_base_dir = cc->dir;
        }
        for (fi = 0; fi < cc->flag_count; fi++) {
          all_flags[fc++] = cc->flags[fi];
        }
        if (has_dep) {
          all_flags[fc++] = "-MD";
          all_flags[fc++] = "-MF";
          all_flags[fc++] = dep_tmp;
          all_flags[fc++] = "-MT";
          all_flags[fc++] = "dep";
        }
        n = vex_extract_ast_units(clang_path, all_flags, fc, c->dimension,
                                  c->min_nodes, tmp, max_units);
        free(all_flags);
      } else {
        n = vex_extract_ast_units(path, (const char *const *)cc->flags,
                                  cc->flag_count, c->dimension, c->min_nodes,
                                  tmp, max_units);
      }
    } else {
      const char *fallback_flags[16];
      char dirs[6][PATH_MAX + 3];
      int fc = fallback_clang_flags(path, fallback_flags, dirs);
      if (has_dep) {
        fallback_flags[fc++] = "-MD";
        fallback_flags[fc++] = "-MF";
        fallback_flags[fc++] = dep_tmp;
        fallback_flags[fc++] = "-MT";
        fallback_flags[fc++] = "dep";
      }
      n = vex_extract_ast_units(path, fallback_flags, fc, c->dimension,
                                c->min_nodes, tmp, max_units);
    }
    if (n >= 0) {
      used = 1;
      if (has_dep && out_deps && out_dep_count) {
        parse_clang_depfile(dep_tmp, dep_base_dir, out_deps, out_dep_count);
      }
    }
    if (has_dep) {
      unlink(dep_tmp);
    }
  }
  if (n == -1 && c->mode != MODE_LEXER) {
    n = vex_extract_treesitter_units(path, c->dimension, c->min_nodes, tmp,
                                     max_units);
    if (n >= 0) {
      used = 3;
    }
  }
  if (n == -1 && c->mode != MODE_AST) {
    n = vex_extract_lexer_units(path, c->dimension, c->min_nodes, tmp,
                                max_units);
    used = 2;
  }
  if (n < 0) {
    free(tmp);
    return n;
  }
  if (n == max_units) {
    vex_code_units_free(tmp, n);
    free(tmp);
    if (out_deps && out_dep_count) {
      dep_list_free(*out_deps, *out_dep_count);
      *out_deps = NULL;
      *out_dep_count = 0;
    }
    if (max_units > INT_MAX / 2) {
      return -2;
    }
    max_units *= 2;
    tmp = calloc((size_t)max_units, sizeof(*tmp));
    if (!tmp) {
      return -2;
    }
    goto retry;
  }
  int i;
  for (i = 0; i < n; i++) {
    unit_rec_t u;
    memset(&u, 0, sizeof(u));
    u.file = xstrdup(path);
    snprintf(u.name, sizeof(u.name), "%s", tmp[i].name);
    snprintf(u.kind, sizeof(u.kind), "%s", tmp[i].kind);
    u.start_line = tmp[i].start_line;
    u.end_line = tmp[i].end_line;
    u.start_col = tmp[i].start_col;
    u.end_col = tmp[i].end_col;
    u.start_offset = tmp[i].start_offset;
    u.end_offset = tmp[i].end_offset;
    u.node_count = tmp[i].node_count;
    u.active_lines = tmp[i].active_lines;
    u.unique_features = tmp[i].unique_features;
    u.is_test = tmp[i].is_test;
    u.seq_count = tmp[i].seq_count;
    u.seq_hashes = tmp[i].seq_hashes;
    u.seq_lines = tmp[i].seq_lines;
    u.raw_vec = tmp[i].vector;
    tmp[i].vector = NULL;
    tmp[i].seq_hashes = NULL;
    tmp[i].seq_lines = NULL;
    if (!u.file || corpus_add_unit(c, &u) != 0) {
      unit_rec_free(&u);
      vex_code_units_free(tmp + i + 1, n - i - 1);
      free(tmp);
      return -2;
    }
  }
  free(tmp);
  if (out_parser) {
    *out_parser = used;
  }
  return n;
}

static int path_is_test_file(const char *path);
static int unit_allowed(const unit_rec_t *u, const cli_opts_t *opts);

static int corpus_finalize_indexes(corpus_t *c, const cli_opts_t *opts) {
  free(c->idf);
  c->idf = malloc((size_t)c->dimension * sizeof(float));
  if (!c->idf) {
    return -1;
  }
  int i, d;
  int *df = calloc((size_t)c->dimension, sizeof(*df));
  if (!df) {
    return -1;
  }
  int eligible = 0;
  for (i = 0; i < c->unit_count; i++) {
    if (!unit_allowed(&c->units[i], opts)) {
      continue;
    }
    eligible++;
    for (d = 0; d < c->dimension; d++) {
      if (c->units[i].raw_vec[d] != 0.0f) {
        df[d]++;
      }
    }
  }
  for (d = 0; d < c->dimension; d++) {
    c->idf[d] = (float)log(1.0 + (double)(eligible > 0 ? eligible : 1) /
                                     (double)(df[d] + 1));
  }
  free(df);

  for (i = 0; i < c->unit_count; i++) {
    free(c->units[i].norm_vec);
    c->units[i].norm_vec = malloc((size_t)c->dimension * sizeof(float));
    if (!c->units[i].norm_vec) {
      return -1;
    }
    double sum_sq = 0.0;
    for (d = 0; d < c->dimension; d++) {
      float tf = c->units[i].raw_vec[d];
      float v = 0.0f;
      if (tf != 0.0f) {
        float mag = log1pf(fabsf(tf)) * c->idf[d];
        v = tf < 0.0f ? -mag : mag;
      }
      c->units[i].norm_vec[d] = v;
      sum_sq += (double)v * (double)v;
    }
    if (sum_sq > 0.0) {
      double inv = 1.0 / sqrt(sum_sq);
      for (d = 0; d < c->dimension; d++) {
        c->units[i].norm_vec[d] =
            (float)((double)c->units[i].norm_vec[d] * inv);
      }
    }
  }

  vub_destroy(c->vec_ctx);
  vub_destroy(c->seq_ctx);
  int cap = eligible > 0 ? eligible : 1;
  vub_config_t vcfg = {.dimension = c->dimension,
                       .max_entries = cap,
                       .metric = VUB_METRIC_COSINE,
                       .max_hash_frequency = 64};
  c->vec_ctx = vub_init(&vcfg);
  c->seq_ctx = vub_init(&vcfg);
  if (!c->vec_ctx || !c->seq_ctx) {
    return -1;
  }
  if (eligible == 0) {
    return 0;
  }
  if (vub_begin_bulk_load(c->vec_ctx) != 0 ||
      vub_begin_bulk_load(c->seq_ctx) != 0) {
    return -1;
  }
  for (i = 0; i < c->unit_count; i++) {
    if (!unit_allowed(&c->units[i], opts)) {
      continue;
    }
    char id[32];
    snprintf(id, sizeof(id), "u%d", i);
    vub_segment_t seg;
    memset(&seg, 0, sizeof(seg));
    seg.vector = c->units[i].norm_vec;
    seg.start_line = c->units[i].start_line;
    seg.end_line = c->units[i].end_line;
    seg.start_offset = c->units[i].start_offset;
    seg.end_offset = c->units[i].end_offset;
    seg.boost = 1.0f;
    snprintf(seg.tag, sizeof(seg.tag), "%s", c->units[i].kind);
    uint8_t meta[sizeof(int32_t)];
    int32_t idx32 = (int32_t)i;
    memcpy(meta, &idx32, sizeof(idx32));
    if (vub_insert_segments(c->vec_ctx, id, &seg, 1, meta, (int)sizeof(meta)) <
        0) {
      return -1;
    }
    if (c->units[i].seq_count > 0) {
      vub_seq_event_t *evs =
          malloc((size_t)c->units[i].seq_count * sizeof(*evs));
      if (!evs) {
        return -1;
      }
      int s;
      for (s = 0; s < c->units[i].seq_count; s++) {
        evs[s].feature_hash = c->units[i].seq_hashes[s];
        evs[s].timestamp = (float)s;
      }
      int rc = vub_insert_sequence(c->seq_ctx, id, evs, c->units[i].seq_count);
      free(evs);
      if (rc < 0) {
        return -1;
      }
    }
  }
  if (vub_end_bulk_load(c->vec_ctx) != 0 ||
      vub_end_bulk_load(c->seq_ctx) != 0) {
    return -1;
  }
  return 0;
}

static uint64_t fnv1a_bytes(uint64_t h, const void *data, size_t len) {
  const uint8_t *p = (const uint8_t *)data;
  size_t i;
  for (i = 0; i < len; i++) {
    h ^= (uint64_t)p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

static uint64_t fnv1a_str(uint64_t h, const char *s) {
  h = fnv1a_bytes(h, s, strlen(s));
  uint8_t sep = 0;
  return fnv1a_bytes(h, &sep, 1);
}

static void hash_file_meta(const char *path, const struct stat *st,
                           uint64_t *hash) {
  int64_t hmt =
      (int64_t)st->st_mtim.tv_sec * 1000000000LL + (int64_t)st->st_mtim.tv_nsec;
  int64_t hsz = (int64_t)st->st_size;
  *hash = fnv1a_str(*hash, path);
  *hash = fnv1a_bytes(*hash, &hmt, sizeof(hmt));
  *hash = fnv1a_bytes(*hash, &hsz, sizeof(hsz));
}

enum { INC_QUOTE, INC_USER, INC_SYSTEM, INC_AFTER, INC_GROUPS };

typedef struct {
  const char *paths[INC_GROUPS][128];
  int counts[INC_GROUPS];
} include_dirs_t;

static void include_dir_add(include_dirs_t *dirs, int group, const char *path,
                            int *untrackable) {
  if (dirs->counts[group] < 128) {
    dirs->paths[group][dirs->counts[group]++] = path;
  } else {
    *untrackable = 1;
  }
}

static int find_include(const include_dirs_t *dirs, const char *name,
                        const char *cc_dir, int quoted, char *out,
                        struct stat *st) {
  int group;
  for (group = quoted ? INC_QUOTE : INC_USER; group < INC_GROUPS; group++) {
    int i;
    for (i = 0; i < dirs->counts[group]; i++) {
      const char *dir = dirs->paths[group][i];
      int n;
      if (dir[0] != '/' && cc_dir && cc_dir[0]) {
        n = snprintf(out, PATH_MAX, "%s/%s/%s", cc_dir, dir, name);
      } else {
        n = snprintf(out, PATH_MAX, "%s/%s", dir, name);
      }
      if (n > 0 && n < PATH_MAX && stat(out, st) == 0 && S_ISREG(st->st_mode)) {
        return 1;
      }
    }
  }
  return 0;
}

/* hash local #include headers recursively to invalidate stale AST caches */
static void hash_local_includes(const char *filepath,
                                const include_dirs_t *dirs, const char *cc_dir,
                                uint64_t *hash, int depth, int *untrackable) {
  if (depth > 8) {
    if (untrackable) {
      *untrackable = 1;
    }
    return;
  }
  FILE *f = fopen(filepath, "rb");
  if (!f) {
    if (untrackable) {
      *untrackable = 1;
    }
    return;
  }
  char base_dir[PATH_MAX];
  snprintf(base_dir, sizeof(base_dir), "%s", filepath);
  char *slash = strrchr(base_dir, '/');
  if (slash) {
    *slash = '\0';
  } else {
    snprintf(base_dir, sizeof(base_dir), ".");
  }
  char line[1024];
  while (fgets(line, sizeof(line), f)) {
    const char *p = line;
    while (*p == ' ' || *p == '\t') {
      p++;
    }
    if (*p != '#') {
      continue;
    }
    p++;
    while (*p == ' ' || *p == '\t') {
      p++;
    }
    if (strncmp(p, "include_next", 12) == 0 &&
        (p[12] == ' ' || p[12] == '\t' || p[12] == '"' || p[12] == '<')) {
      if (untrackable) {
        *untrackable = 1;
      }
      continue;
    }
    if (strncmp(p, "include", 7) != 0 ||
        (p[7] != ' ' && p[7] != '\t' && p[7] != '"' && p[7] != '<')) {
      continue;
    }
    p += 7;
    while (*p == ' ' || *p == '\t') {
      p++;
    }
    if (*p != '"' && *p != '<') {
      /* macro-computed #include cannot be statically validated */
      if (untrackable) {
        *untrackable = 1;
      }
      continue;
    }
    char close_ch = (*p == '"') ? '"' : '>';
    p++;
    const char *end = strchr(p, close_ch);
    if (!end || end == p || (size_t)(end - p) >= PATH_MAX / 2) {
      continue;
    }
    char inc[PATH_MAX / 2];
    memcpy(inc, p, (size_t)(end - p));
    inc[end - p] = '\0';

    char cand[PATH_MAX];
    struct stat st;
    int found = 0;
    if (inc[0] == '/') {
      if (stat(inc, &st) == 0 && S_ISREG(st.st_mode)) {
        snprintf(cand, sizeof(cand), "%s", inc);
        found = 1;
      }
    } else if (close_ch == '"') {
      int cn = snprintf(cand, sizeof(cand), "%s/%s", base_dir, inc);
      if (cn > 0 && (size_t)cn < sizeof(cand) && stat(cand, &st) == 0 &&
          S_ISREG(st.st_mode)) {
        found = 1;
      }
    }
    if (!found && inc[0] != '/') {
      found = find_include(dirs, inc, cc_dir, close_ch == '"', cand, &st);
    }
    if (found) {
      hash_file_meta(cand, &st, hash);
      hash_local_includes(cand, dirs, cc_dir, hash, depth + 1, untrackable);
    }
  }
  fclose(f);
}

static uint64_t compute_compile_hash(const char *fp, parse_mode_t mode,
                                     const compile_db_t *cc_db,
                                     int *out_untrackable) {
  uint64_t h = 14695981039346656037ULL;
  int untrackable = 0;
  if (out_untrackable) {
    *out_untrackable = 0;
  }
  if (mode == MODE_LEXER) {
    return h;
  }
  h = fnv1a_str(h, vex_treesitter_available(fp) ? "ts1" : "ts0");
  if (!is_c_cpp_file(fp)) {
    return h;
  }
  include_dirs_t dirs = {0};
  const char *forced[64];
  int forced_count = 0;
  const cc_entry_t *cc = compile_db_find(cc_db, fp);
  const char *cc_dir =
      (cc && cc->flag_count > 0 && cc->dir && cc->dir[0] == '/') ? cc->dir
                                                                 : NULL;
  char parent[PATH_MAX];
  if (cc && cc->flag_count > 0) {
    h = fnv1a_str(h, "ccdb");
    if (cc_dir) {
      h = fnv1a_str(h, cc_dir);
    }
    static const struct {
      const char *flag;
      int group;
    } search_flags[] = {
        {"-isystem-after", INC_AFTER},
        {"-idirafter", INC_AFTER},
        {"-isystem", INC_SYSTEM},
        {"-iquote", INC_QUOTE},
        {"-I", INC_USER},
    };
    int i;
    for (i = 0; i < cc->flag_count; i++) {
      const char *flag = cc->flags[i];
      h = fnv1a_str(h, flag);
      size_t j;
      for (j = 0; j < sizeof(search_flags) / sizeof(*search_flags); j++) {
        size_t len = strlen(search_flags[j].flag);
        if (strncmp(flag, search_flags[j].flag, len) != 0) {
          continue;
        }
        const char *dir = flag + len;
        if (!*dir && i + 1 < cc->flag_count) {
          dir = cc->flags[++i];
          h = fnv1a_str(h, dir);
        }
        if (*dir) {
          include_dir_add(&dirs, search_flags[j].group, dir, &untrackable);
        }
        break;
      }
      if ((strcmp(flag, "-include") == 0 || strcmp(flag, "-imacros") == 0) &&
          i + 1 < cc->flag_count) {
        if (forced_count < 64) {
          forced[forced_count++] = cc->flags[i + 1];
        } else {
          untrackable = 1;
        }
      }
    }
  } else {
    h = fnv1a_str(h, "fallback");
    if (source_parent(fp, parent, sizeof(parent))) {
      include_dir_add(&dirs, INC_USER, parent, &untrackable);
    }
    size_t i;
    for (i = 0;
         i < sizeof(fallback_include_dirs) / sizeof(*fallback_include_dirs);
         i++) {
      include_dir_add(&dirs, INC_USER, fallback_include_dirs[i], &untrackable);
    }
  }

  /* Clang searches CPATH after -I and language-specific environment paths
   * after explicit system paths. Empty path components mean the working dir. */
  static const char *const include_env[] = {
      "CPATH",
      "C_INCLUDE_PATH",
      "CPLUS_INCLUDE_PATH",
      "OBJC_INCLUDE_PATH",
      "OBJCPLUS_INCLUDE_PATH",
  };
  char *env_dirs[sizeof(include_env) / sizeof(*include_env)] = {0};
  int lang = has_ext(fp, ".c") || has_ext(fp, ".h") ? 1 : 2;
  int i;
  for (i = 0; cc && i < cc->flag_count; i++) {
    const char *flag = cc->flags[i];
    if (strcmp(flag, "-ObjC++") == 0) {
      lang = 4;
    } else if (strcmp(flag, "-ObjC") == 0) {
      lang = 3;
    } else if (strncmp(flag, "-x", 2) == 0) {
      const char *name = flag + 2;
      if (!*name && i + 1 < cc->flag_count) {
        name = cc->flags[++i];
      }
      if (strncmp(name, "objective-c++", 13) == 0) {
        lang = 4;
      } else if (strncmp(name, "objective-c", 11) == 0) {
        lang = 3;
      } else if (strncmp(name, "c++", 3) == 0) {
        lang = 2;
      } else if (strncmp(name, "c", 1) == 0) {
        lang = 1;
      }
    }
  }
  size_t ei;
  for (ei = 0; ei < sizeof(include_env) / sizeof(*include_env); ei++) {
    const char *value = getenv(include_env[ei]);
    h = fnv1a_str(h, include_env[ei]);
    if (!value) {
      continue;
    }
    h = fnv1a_str(h, value);
    env_dirs[ei] = xstrdup(value);
    if (!env_dirs[ei]) {
      untrackable = 1;
      continue;
    }
    if (ei == 0 || (int)ei == lang) {
      char *next = env_dirs[ei];
      char *dir;
      while ((dir = strsep(&next, ":")) != NULL) {
        include_dir_add(&dirs, ei == 0 ? INC_USER : INC_SYSTEM,
                        *dir ? dir : ".", &untrackable);
      }
    }
  }
  int fi;
  for (fi = 0; fi < forced_count; fi++) {
    const char *inc = forced[fi];
    char cand[PATH_MAX];
    struct stat st;
    int found = 0;
    if (inc[0] == '/') {
      if (stat(inc, &st) == 0 && S_ISREG(st.st_mode)) {
        snprintf(cand, sizeof(cand), "%s", inc);
        found = 1;
      }
    } else if (cc_dir) {
      int cn = snprintf(cand, sizeof(cand), "%s/%s", cc_dir, inc);
      if (cn > 0 && (size_t)cn < sizeof(cand) && stat(cand, &st) == 0 &&
          S_ISREG(st.st_mode)) {
        found = 1;
      }
    } else if (stat(inc, &st) == 0 && S_ISREG(st.st_mode)) {
      snprintf(cand, sizeof(cand), "%s", inc);
      found = 1;
    }
    if (!found && inc[0] != '/') {
      found = find_include(&dirs, inc, cc_dir, 1, cand, &st);
    }
    if (found) {
      hash_file_meta(cand, &st, &h);
      hash_local_includes(cand, &dirs, cc_dir, &h, 1, &untrackable);
    }
  }
  hash_local_includes(fp, &dirs, cc_dir, &h, 0, &untrackable);
  for (ei = 0; ei < sizeof(include_env) / sizeof(*include_env); ei++) {
    free(env_dirs[ei]);
  }
  if (out_untrackable) {
    *out_untrackable = untrackable;
  }
  return h;
}

static int collect_audit_rules(const char *rules_path, path_list_t *rules) {
  struct stat st;
  if (!rules_path || !rules_path[0] || stat(rules_path, &st) != 0) {
    return -1;
  }
  if (S_ISDIR(st.st_mode)) {
    DIR *d = opendir(rules_path);
    if (!d) {
      return -1;
    }
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
      if (ent->d_name[0] == '.') {
        continue;
      }
      char full[PATH_MAX];
      int n = snprintf(full, sizeof(full), "%s/%s", rules_path, ent->d_name);
      if (n <= 0 || (size_t)n >= sizeof(full)) {
        continue;
      }
      struct stat est;
      if (stat(full, &est) == 0 && S_ISREG(est.st_mode)) {
        path_list_push(rules, full);
      }
    }
    closedir(d);
    if (rules->count > 1) {
      qsort(rules->paths, (size_t)rules->count, sizeof(*rules->paths),
            compare_str_ptr);
    }
    return 0;
  }
  if (S_ISREG(st.st_mode)) {
    path_list_push(rules, rules_path);
  }
  return 0;
}

static int path_is_excluded(const char *path, const cli_opts_t *opts) {
  if (!path || !opts || !opts->excludes || opts->exclude_count <= 0) {
    return 0;
  }
  const char *base = strrchr(path, '/');
  base = base ? base + 1 : path;
  int i;
  for (i = 0; i < opts->exclude_count; i++) {
    const char *pat = opts->excludes[i];
    if (!pat || !pat[0]) {
      continue;
    }
    if (fnmatch(pat, path, 0) == 0 || fnmatch(pat, base, 0) == 0) {
      return 1;
    }
  }
  return 0;
}

static void filter_excluded_paths(path_list_t *pl, const cli_opts_t *opts) {
  if (!pl || !opts || !opts->excludes || opts->exclude_count <= 0) {
    return;
  }
  int dst = 0;
  int i;
  for (i = 0; i < pl->count; i++) {
    if (path_is_excluded(pl->paths[i], opts)) {
      free(pl->paths[i]);
    } else {
      pl->paths[dst++] = pl->paths[i];
    }
  }
  pl->count = dst;
}

static int corpus_build(corpus_t *c, const cli_opts_t *opts, char *const *paths,
                        int path_count, int *out_reused, int *out_parsed) {
  memset(c, 0, sizeof(*c));
  c->dimension = opts->dimension;
  c->mode = opts->mode;
  c->min_nodes = opts->min_nodes;

  ignore_list_t ig = {0};
  ignore_list_load(&ig, ".");

  path_list_t pl = {0};
  if (path_count <= 0) {
    walk_dir(".", ".", &ig, &pl);
  } else {
    int p;
    for (p = 0; p < path_count; p++) {
      struct stat st;
      if (stat(paths[p], &st) != 0) {
        continue;
      }
      if (S_ISDIR(st.st_mode)) {
        walk_dir(paths[p], paths[p], &ig, &pl);
      } else if (S_ISREG(st.st_mode)) {
        const char *rel = paths[p];
        if (strncmp(rel, "./", 2) == 0) {
          rel += 2;
        }
        path_list_push(&pl, rel);
      }
    }
  }
  ignore_list_free(&ig);
  filter_excluded_paths(&pl, opts);
  if (opts->rules_path && opts->rules_path[0]) {
    path_list_t excl_rules = {0};
    if (collect_audit_rules(opts->rules_path, &excl_rules) == 0 &&
        excl_rules.count > 0) {
      char **excl_real = calloc((size_t)excl_rules.count, sizeof(*excl_real));
      if (excl_real) {
        int r;
        for (r = 0; r < excl_rules.count; r++) {
          char resolved[PATH_MAX];
          excl_real[r] = xstrdup(realpath(excl_rules.paths[r], resolved)
                                     ? resolved
                                     : excl_rules.paths[r]);
        }
        int dst_i = 0;
        int src_i;
        for (src_i = 0; src_i < pl.count; src_i++) {
          char ures[PATH_MAX];
          const char *upath =
              realpath(pl.paths[src_i], ures) ? ures : pl.paths[src_i];
          int excluded = 0;
          for (r = 0; r < excl_rules.count; r++) {
            if (excl_real[r] && strcmp(upath, excl_real[r]) == 0) {
              excluded = 1;
              break;
            }
          }
          if (excluded) {
            free(pl.paths[src_i]);
          } else {
            pl.paths[dst_i++] = pl.paths[src_i];
          }
        }
        pl.count = dst_i;
        for (r = 0; r < excl_rules.count; r++) {
          free(excl_real[r]);
        }
        free(excl_real);
      }
    }
    path_list_free(&excl_rules);
  }
  filter_excluded_paths(&pl, opts);
  if (pl.count > 1) {
    qsort(pl.paths, (size_t)pl.count, sizeof(*pl.paths), compare_str_ptr);
  }

  compile_db_t cc_db = {0};
  if (opts->cc_path) {
    compile_db_load(&cc_db, opts->cc_path);
  } else {
    compile_db_load(&cc_db, "compile_commands.json");
    if (cc_db.count == 0) {
      compile_db_load(&cc_db, "build/compile_commands.json");
    }
  }

  corpus_t cached = {0};
  int has_cache = 0;
  if (!opts->no_cache && opts->cache_path) {
    has_cache = corpus_load_cache(&cached, opts->cache_path, opts->dimension,
                                  opts->mode, opts->min_nodes) == 0;
  }

  int reused = 0, parsed = 0;
  int cpp_fallbacks = 0;
  int cache_dirty = 0;
  int cached_file_count = cached.file_count;
  int i;
  for (i = 0; i < pl.count; i++) {
    const char *fp = pl.paths[i];
    struct stat st;
    if (stat(fp, &st) != 0) {
      continue;
    }
    int64_t mtime_ns =
        (int64_t)st.st_mtim.tv_sec * 1000000000LL + (int64_t)st.st_mtim.tv_nsec;
    int64_t fsize = (int64_t)st.st_size;
    int untrackable_deps = 0;
    uint64_t compile_hash =
        compute_compile_hash(fp, opts->mode, &cc_db, &untrackable_deps);
    int ci = has_cache ? file_find_cached(&cached, fp) : -1;
    int cached_meta_same = (ci >= 0 && cached.files[ci].mtime_ns == mtime_ns &&
                            cached.files[ci].size == fsize &&
                            cached.files[ci].compile_hash == compile_hash);
    /* Strict mode requires an AST. Retry either fallback when include
     * directives cannot be statically validated. */
    int needs_ast_retry =
        is_c_cpp_file(fp) && ci >= 0 && cached.files[ci].parser_used != 1 &&
        ((opts->mode == MODE_AST && cached.files[ci].parser_used == 2) ||
         (opts->mode != MODE_LEXER && untrackable_deps));
    int final_parser = 2;
    int first_unit = c->unit_count;
    if (cached_meta_same && !needs_ast_retry &&
        file_deps_valid(&cached.files[ci])) {
      final_parser = cached.files[ci].parser_used;
      dep_rec_t *moved_deps = cached.files[ci].deps;
      int moved_dcount = cached.files[ci].dep_count;
      cached.files[ci].deps = NULL;
      cached.files[ci].dep_count = 0;
      if (corpus_add_file(c, fp, mtime_ns, fsize, compile_hash, final_parser,
                          moved_deps, moved_dcount) < 0) {
        goto build_failed;
      }
      int u;
      for (u = 0; u < cached.unit_count; u++) {
        if (cached.units[u].file && strcmp(cached.units[u].file, fp) == 0) {
          if (corpus_add_unit(c, &cached.units[u]) < 0) {
            goto build_failed;
          }
          memset(&cached.units[u], 0, sizeof(cached.units[u]));
        }
      }
      reused++;
    } else {
      int parser_used = 2;
      dep_rec_t *deps = NULL;
      int dep_count = 0;
      int parse_rc = parse_file_into_corpus(c, fp, &cc_db, &parser_used, &deps,
                                            &dep_count);
      if (parse_rc >= 0) {
        final_parser = parser_used;
        if (corpus_add_file(c, fp, mtime_ns, fsize, compile_hash, parser_used,
                            deps, dep_count) < 0) {
          goto build_failed;
        }
        parsed++;
        if (!(cached_meta_same && parser_used == 2 &&
              cached.files[ci].parser_used == 2)) {
          cache_dirty = 1;
        }
      } else {
        dep_list_free(deps, dep_count);
        if (ci >= 0) {
          cache_dirty = 1;
        }
        /* A parseable test stays in the corpus for explicit queries. */
        if (parse_rc < -1 || (opts->mode == MODE_AST &&
                              !(opts->no_tests && path_is_test_file(fp)))) {
          fprintf(stderr, "cannot extract source units from '%s'\n", fp);
          goto build_failed;
        }
        continue;
      }
    }
    file_rec_t *file = &c->files[c->file_count - 1];
    file->first_unit = first_unit;
    file->unit_count = c->unit_count - first_unit;
    for (int u = first_unit; u < c->unit_count; u++) {
      c->units[u].file_index = c->file_count - 1;
    }
    if ((opts->mode == MODE_AUTO || opts->mode == MODE_AST) &&
        is_c_cpp_file(fp) && final_parser != 1) {
      if (final_parser == 2) {
        cpp_fallbacks++;
      }
      if (opts->explain_fallback) {
        diagnose_clang_fallback(fp, &cc_db);
      }
    }
  }
  if (cpp_fallbacks > 0 && parsed > 0 && !opts->explain_fallback &&
      !opts->json_out && !opts->sarif_out) {
    fprintf(stderr,
            "note: %d C/C++ file(s) fell back to lexer mode "
            "(re-run with --explain-fallback or --compile-commands)\n",
            cpp_fallbacks);
  }

  corpus_free(&cached);
  compile_db_free(&cc_db);
  path_list_free(&pl);

  if (!opts->no_cache && !opts->skip_cache_write && opts->cache_path &&
      (cache_dirty || !has_cache || cached_file_count != c->file_count)) {
    if (corpus_save_cache(c, opts->cache_path) != 0) {
      if (opts->cache_required) {
        fprintf(stderr, "failed to write cache '%s': %s\n", opts->cache_path,
                strerror(errno));
        corpus_free(c);
        return -1;
      }
      fprintf(stderr, "warning: failed to write cache '%s': %s\n",
              opts->cache_path, strerror(errno));
    }
  }
  if (corpus_finalize_indexes(c, opts) != 0) {
    corpus_free(c);
    return -1;
  }
  if (out_reused) {
    *out_reused = reused;
  }
  if (out_parsed) {
    *out_parsed = parsed;
  }
  return 0;

build_failed:
  corpus_free(&cached);
  compile_db_free(&cc_db);
  path_list_free(&pl);
  corpus_free(c);
  return -1;
}

static int unit_lines(const unit_rec_t *u) {
  int l = u->end_line - u->start_line + 1;
  return l > 0 ? l : 1;
}

/* return compiled active lines for AST units, or raw span otherwise */
static int unit_active_lines(const unit_rec_t *u) {
  if (u->active_lines > 0) {
    return u->active_lines;
  }
  return unit_lines(u);
}

static int units_overlap(const unit_rec_t *a, const unit_rec_t *b) {
  return strcmp(a->file, b->file) == 0 && a->start_line <= b->end_line &&
         b->start_line <= a->end_line;
}

static int kind_matches(const unit_rec_t *u, const char *filter) {
  if (!filter || strcmp(filter, "all") == 0) {
    return 1;
  }
  if (strcmp(filter, "block") == 0) {
    return strcmp(u->kind, "fn") != 0;
  }
  return strcmp(u->kind, filter) == 0;
}

static int str_ends_with_len(const char *s, size_t len, const char *suf) {
  size_t slen = strlen(suf);
  return len >= slen && memcmp(s + len - slen, suf, slen) == 0;
}

/* classify conventional test paths without matching prod functions like
 * test_bit */
static int path_is_test_file(const char *path) {
  if (!path || !path[0]) {
    return 0;
  }
  const char *p = path;
  const char *base = path;
  while (*p) {
    const char *seg = p;
    while (*p && *p != '/' && *p != '\\') {
      p++;
    }
    size_t slen = (size_t)(p - seg);
    if (*p) {
      /* directory segment */
      if ((slen == 4 && memcmp(seg, "test", 4) == 0) ||
          (slen == 5 && memcmp(seg, "tests", 5) == 0) ||
          (slen == 9 && memcmp(seg, "__tests__", 9) == 0)) {
        return 1;
      }
      p++;
      base = p;
    }
  }
  if (!base[0]) {
    return 0;
  }
  if (strcmp(base, "tests.rs") == 0 || strcmp(base, "test.rs") == 0 ||
      strcmp(base, "conftest.py") == 0) {
    return 1;
  }
  const char *dot = strrchr(base, '.');
  size_t stem_len = dot && dot > base ? (size_t)(dot - base) : strlen(base);
  if (stem_len >= 5 && memcmp(base, "test_", 5) == 0) {
    return 1;
  }
  if (str_ends_with_len(base, stem_len, "_test") ||
      str_ends_with_len(base, stem_len, "_tests") ||
      str_ends_with_len(base, stem_len, ".test") ||
      str_ends_with_len(base, stem_len, ".spec") ||
      str_ends_with_len(base, stem_len, "_spec")) {
    return 1;
  }
  return 0;
}

static int unit_is_test(const unit_rec_t *u) {
  if (!u) {
    return 0;
  }
  if (u->is_test) {
    return 1;
  }
  if (path_is_test_file(u->file) ||
      (u->source_file && path_is_test_file(u->source_file))) {
    return 1;
  }
  if (strncmp(u->name, "tests::", 7) == 0 ||
      strncmp(u->name, "test::", 6) == 0 ||
      strstr(u->name, "::tests::") != NULL ||
      strstr(u->name, "::test::") != NULL) {
    return 1;
  }
  return 0;
}

static int unit_allowed(const unit_rec_t *u, const cli_opts_t *opts) {
  if (opts && opts->no_tests && unit_is_test(u)) {
    return 0;
  }
  return 1;
}

static int parse_file_line_spec(const char *spec, char *file_out,
                                size_t file_size, int *start_line,
                                int *end_line) {
  const char *colon = strrchr(spec, ':');
  if (!colon || colon == spec) {
    return 0;
  }
  size_t flen = (size_t)(colon - spec);
  if (flen >= file_size) {
    return 0;
  }
  memcpy(file_out, spec, flen);
  file_out[flen] = '\0';
  if (strncmp(file_out, "./", 2) == 0) {
    memmove(file_out, file_out + 2, strlen(file_out + 2) + 1);
  }
  int s = 0, e = 0;
  if (sscanf(colon + 1, "%d-%d", &s, &e) == 2 && s > 0 && e >= s) {
    *start_line = s;
    *end_line = e;
    return 1;
  }
  if (sscanf(colon + 1, "%d", &s) == 1 && s > 0) {
    *start_line = s;
    *end_line = s;
    return 1;
  }
  return 0;
}

static int find_unit_at(const corpus_t *c, const char *file, int start_line,
                        int end_line) {
  int best = -1;
  int best_span = INT_MAX;
  int i;
  for (i = 0; i < c->unit_count; i++) {
    const unit_rec_t *u = &c->units[i];
    if (strcmp(u->file, file) != 0) {
      continue;
    }
    if (u->start_line <= start_line && u->end_line >= end_line) {
      int span = u->end_line - u->start_line;
      if (span < best_span) {
        best_span = span;
        best = i;
      }
    }
  }
  if (best >= 0) {
    return best;
  }
  /* fallback: best overlapping unit */
  int best_overlap = 0;
  for (i = 0; i < c->unit_count; i++) {
    const unit_rec_t *u = &c->units[i];
    if (strcmp(u->file, file) != 0) {
      continue;
    }
    int lo = u->start_line > start_line ? u->start_line : start_line;
    int hi = u->end_line < end_line ? u->end_line : end_line;
    if (hi >= lo && (hi - lo + 1) > best_overlap) {
      best_overlap = hi - lo + 1;
      best = i;
    }
  }
  return best;
}

static int result_unit_index(const vub_query_result_t *r) {
  if (r->metadata && r->metadata_size == (int)sizeof(int32_t)) {
    int32_t idx32 = 0;
    memcpy(&idx32, r->metadata, sizeof(idx32));
    return (int)idx32;
  }
  int idx = -1;
  if (r->id && sscanf(r->id, "u%d", &idx) == 1) {
    return idx;
  }
  return -1;
}

static int query_unit_neighbors(const corpus_t *c, const float *vec,
                                const char *filter_tag, int k,
                                vub_query_result_t *results) {
  if (vub_count(c->vec_ctx) > 4096) {
    return vub_query_hnsw(c->vec_ctx, vec, filter_tag, k, results);
  }
  return vub_query_exact(c->vec_ctx, vec, filter_tag, k, results);
}

static int token_lower_bound(const vex_token_t *tokens, int count, int offset) {
  int lo = 0, hi = count;
  while (lo < hi) {
    int mid = lo + (hi - lo) / 2;
    if (tokens[mid].offset < offset) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

/* tokenize the whole file once so nested units share storage and comments,
 * strings, and language-specific syntax keep their original context */
static void load_ordered_tokens(const corpus_t *c, file_rec_t *file) {
  if (file->tokens_loaded) {
    return;
  }
  file->tokens_loaded = 1;
  if (file->size <= 0 || file->size > INT_MAX) {
    return;
  }
  size_t len, count = 0;
  char *src = read_entire_file(file->path, &len);
  vex_token_t *tokens = NULL;
  if (!src || len != (size_t)file->size ||
      vex_tokenize_source(file->path, src, len, &tokens, &count) != 0 ||
      count == 0 || count > INT_MAX) {
    free(src);
    free(tokens);
    return;
  }
  file->tokens = malloc(count * sizeof(*file->tokens));
  if (!file->tokens) {
    free(src);
    free(tokens);
    return;
  }
  for (size_t i = 0; i < count; i++) {
    file->tokens[i] = tokens[i].norm_hash;
  }
  for (int i = 0; i < file->unit_count; i++) {
    unit_rec_t *u = &c->units[file->first_unit + i];
    if (u->start_offset < 0 || u->end_offset <= u->start_offset ||
        u->end_offset > (int)len) {
      continue;
    }
    int begin = token_lower_bound(tokens, (int)count, u->start_offset);
    int end = token_lower_bound(tokens, (int)count, u->end_offset);
    /* skip raw tokens for clang units with directives or macro-expanded bodies
     * so comparisons rely on the compiled statement sequence instead */
    if (file->parser_used == 1) {
      int has_directive = 0;
      int has_brace = 0;
      for (int j = begin; j < end; j++) {
        char ch = src[tokens[j].offset];
        if (ch == '#') {
          has_directive = 1;
          break;
        }
        if (ch == '{') {
          has_brace = 1;
        }
      }
      int tok_span = end - begin;
      if (has_directive || (strcmp(u->kind, "fn") == 0 && !has_brace) ||
          (tok_span < INT_MAX / 2 && tok_span * 2 < u->node_count)) {
        continue;
      }
    }
    u->tokens = file->tokens + begin;
    u->token_count = end - begin;
  }
  free(src);
  free(tokens);
}

/* normalized indel similarity, 2 * LCS / (n + m); strip identical ends
 * before bounding the work; negative means unavailable */
static float ordered_similarity(const uint32_t *a, int n, const uint32_t *b,
                                int m) {
  if (n < m) {
    return ordered_similarity(b, m, a, n);
  }
  if (m <= 0) {
    return -1.0f;
  }
  double total = (double)n + m;
  int matches = 0;
  while (m && *a == *b) {
    a++;
    b++;
    n--;
    m--;
    matches++;
  }
  while (m && a[n - 1] == b[m - 1]) {
    n--;
    m--;
    matches++;
  }
  if (m) {
    if (n > VUB_CODE_MAX_LCS_CELLS / m) {
      return -1.0f;
    }
    int row[VUB_CODE_MAX_LCS_SIDE + 1];
    memset(row, 0, ((size_t)m + 1) * sizeof(*row));
    for (int i = 0; i < n; i++) {
      int diag = 0;
      for (int j = 1; j <= m; j++) {
        int prev = row[j];
        if (a[i] == b[j - 1]) {
          row[j] = diag + 1;
        } else if (row[j - 1] > prev) {
          row[j] = row[j - 1];
        }
        diag = prev;
      }
    }
    matches += row[m];
  }
  return (float)(2.0 * matches / total);
}

/* verification can close at most half the gap to 1.0; reuse this bound when
 * pruning cosine-sorted candidate lists */
static float source_score_bound(const cli_opts_t *opts, float cosine) {
  return opts->no_verify ? cosine : (1.0f + cosine) * 0.5f;
}

/* keep fetching while the last candidate's upper bound can still trip CI */
static int source_candidates(const corpus_t *c, const cli_opts_t *opts,
                             const unit_rec_t *query, int k,
                             vub_query_result_t **results, int *capacity) {
  while (k > 0) {
    if (k > *capacity) {
      vub_query_result_t *larger = calloc((size_t)k, sizeof(*larger));
      if (!larger) {
        return -1;
      }
      free(*results);
      *results = larger;
      *capacity = k;
    }
    int found = query_unit_neighbors(c, query->norm_vec, NULL, k, *results);
    if (opts->fail_on_score <= 0.0f || found < k || k >= c->unit_count ||
        source_score_bound(opts, (*results)[found - 1].score) <
            fmaxf(opts->min_score, opts->fail_on_score)) {
      return found;
    }
    vub_query_results_free(*results, found);
    k = k > c->unit_count / 2 ? c->unit_count : k * 2;
  }
  return 0;
}

/* combine token and statement LCS order checks; fall back to statements alone
 * when tokens are unavailable so unordered cosine does not dominate */
static float verify_source_pair(const corpus_t *c, const cli_opts_t *opts,
                                const unit_rec_t *a, const unit_rec_t *b,
                                float cosine) {
  if (opts->no_verify || a->file_index < 0 || a->file_index >= c->file_count ||
      b->file_index < 0 || b->file_index >= c->file_count) {
    return cosine;
  }
  file_rec_t *fa = &c->files[a->file_index], *fb = &c->files[b->file_index];
  load_ordered_tokens(c, fa);
  load_ordered_tokens(c, fb);
  float tokens =
      ordered_similarity(a->tokens, a->token_count, b->tokens, b->token_count);
  float stmts = -1.0f;
  /* AST and lexer statement hashes live in different namespaces */
  if (fa->parser_used == fb->parser_used && a->seq_count >= 3 &&
      b->seq_count >= 3) {
    stmts = ordered_similarity(a->seq_hashes, a->seq_count, b->seq_hashes,
                               b->seq_count);
  }
  float score;
  if (tokens >= 0.0f && stmts >= 0.0f) {
    /* weight token order higher: one edit can change a whole statement hash */
    score = (2.0f * tokens + stmts) / 3.0f;
  } else if (tokens >= 0.0f) {
    score = (2.0f * tokens + cosine) / 3.0f;
  } else if (stmts >= 0.0f) {
    score = stmts;
  } else {
    score = cosine;
  }
  return fminf(score, source_score_bound(opts, cosine));
}

static float source_pair_score(const corpus_t *c, const cli_opts_t *opts,
                               const unit_rec_t *a, const unit_rec_t *b) {
  float cosine =
      vub_compute_dot_product(a->norm_vec, b->norm_vec, c->dimension);
  return verify_source_pair(c, opts, a, b, cosine);
}

static int compare_neighbor_desc(const void *left, const void *right) {
  const vub_query_result_t *a = left, *b = right;
  if (a->score != b->score) {
    return a->score < b->score ? 1 : -1;
  }
  return result_unit_index(a) - result_unit_index(b);
}

/* subcommand: similar */
static int cmd_similar(const corpus_t *c, const cli_opts_t *opts,
                       const char *spec) {
  char file[PATH_MAX];
  int sl = 0, el = 0;
  if (!parse_file_line_spec(spec, file, sizeof(file), &sl, &el)) {
    fprintf(stderr,
            "invalid target '%s' (expected file:line or file:start-end)\n",
            spec);
    return 1;
  }
  int qi = find_unit_at(c, file, sl, el);
  if (qi < 0) {
    fprintf(stderr, "no indexed code unit found at %s:%d\n", file, sl);
    return 1;
  }
  const unit_rec_t *qu = &c->units[qi];
  int fetch_k = opts->top_n * 4 + 16;
  if (fetch_k > c->unit_count) {
    fetch_k = c->unit_count;
  }
  if (fetch_k <= 0) {
    return 0;
  }
  vub_query_result_t *res = calloc((size_t)fetch_k, sizeof(*res));
  if (!res) {
    return 1;
  }
  const char *vub_tag =
      (opts->kind_filter && strcmp(opts->kind_filter, "all") != 0 &&
       strcmp(opts->kind_filter, "block") != 0)
          ? opts->kind_filter
          : NULL;
  int found = query_unit_neighbors(c, qu->norm_vec, vub_tag, fetch_k, res);
  if (!opts->no_verify && found > 0) {
    for (int i = 0; i < found; i++) {
      int ui = result_unit_index(&res[i]);
      if (ui < 0 || ui >= c->unit_count) {
        continue;
      }
      const unit_rec_t *u = &c->units[ui];
      if (!unit_allowed(u, opts) || units_overlap(qu, u) ||
          !kind_matches(u, opts->kind_filter) ||
          unit_lines(u) < opts->min_lines ||
          source_score_bound(opts, res[i].score) < opts->min_score) {
        continue;
      }
      res[i].score = verify_source_pair(c, opts, qu, u, res[i].score);
    }
    qsort(res, (size_t)found, sizeof(*res), compare_neighbor_desc);
  }
  if (opts->json_out) {
    printf("{\"query\":{\"file\":");
    json_print_escaped(qu->file);
    printf(",\"name\":");
    json_print_escaped(qu->name);
    printf(",\"kind\":");
    json_print_escaped(qu->kind);
    printf(",\"start_line\":%d,\"end_line\":%d},\"matches\":[", qu->start_line,
           qu->end_line);
  } else {
    printf("QUERY %s:%d-%d (%s %s, %d lines)\n", qu->file, qu->start_line,
           qu->end_line, qu->kind, qu->name, unit_lines(qu));
  }
  int emitted = 0;
  int i;
  for (i = 0; i < found && emitted < opts->top_n; i++) {
    int ui = result_unit_index(&res[i]);
    if (ui < 0 || ui >= c->unit_count) {
      continue;
    }
    const unit_rec_t *u = &c->units[ui];
    if (!unit_allowed(u, opts) || units_overlap(qu, u) ||
        !kind_matches(u, opts->kind_filter) || res[i].score < opts->min_score ||
        unit_lines(u) < opts->min_lines) {
      continue;
    }
    if (opts->json_out) {
      if (emitted > 0) {
        putchar(',');
      }
      printf("{\"file\":");
      json_print_escaped(u->file);
      printf(",\"name\":");
      json_print_escaped(u->name);
      printf(",\"kind\":");
      json_print_escaped(u->kind);
      printf(",\"start_line\":%d,\"end_line\":%d,\"lines\":%d,\"score\":%.4f}",
             u->start_line, u->end_line, unit_lines(u), res[i].score);
    } else {
      printf("  %s:%d-%d  score=%.3f  kind=%-6s  lines=%-3d  %s\n", u->file,
             u->start_line, u->end_line, res[i].score, u->kind, unit_lines(u),
             u->name);
    }
    emitted++;
  }
  if (opts->json_out) {
    printf("]}\n");
  } else if (emitted == 0) {
    printf("  (no matches >= %.2f)\n", opts->min_score);
  }
  vub_query_results_free(res, found);
  free(res);
  return 0;
}

/* subcommand: search (snippet via --snippet or stdin) */
static int cmd_search(const corpus_t *c, const cli_opts_t *opts) {
  char *buf = NULL;
  size_t len = 0;
  if (opts->snippet) {
    buf = xstrdup(opts->snippet);
    len = buf ? strlen(buf) : 0;
  } else {
    size_t cap = 4096;
    buf = malloc(cap);
    if (buf) {
      size_t r;
      while ((r = fread(buf + len, 1, cap - len - 1, stdin)) > 0) {
        len += r;
        if (len + 1 >= cap) {
          cap *= 2;
          char *nb = realloc(buf, cap);
          if (!nb) {
            free(buf);
            buf = NULL;
            break;
          }
          buf = nb;
        }
      }
      if (buf) {
        buf[len] = '\0';
      }
    }
  }
  if (!buf || len == 0) {
    free(buf);
    fprintf(stderr, "empty snippet (pass --snippet '...' or pipe via stdin)\n");
    return 1;
  }
  vex_code_unit_t q = {0};
  int rc = vex_extract_lexer_snippet(buf, len, c->dimension, &q);
  free(buf);
  if (rc <= 0) {
    fprintf(stderr, "failed to fingerprint snippet\n");
    return 1;
  }
  vex_apply_idf_weights(&q, 1, c->idf);

  int fetch_k = opts->top_n * 3 + 16;
  if (fetch_k > c->unit_count) {
    fetch_k = c->unit_count;
  }
  vub_query_result_t *vres =
      calloc((size_t)(fetch_k > 0 ? fetch_k : 1), sizeof(*vres));
  vub_query_result_t *sres =
      calloc((size_t)(fetch_k > 0 ? fetch_k : 1), sizeof(*sres));
  if (!vres || !sres) {
    free(vres);
    free(sres);
    vex_code_units_free(&q, 1);
    return 1;
  }
  int vfound =
      fetch_k > 0 ? query_unit_neighbors(c, q.vector, NULL, fetch_k, vres) : 0;
  int sfound = 0;
  if (q.seq_count > 0 && fetch_k > 0) {
    vub_seq_event_t *evs = malloc((size_t)q.seq_count * sizeof(*evs));
    if (evs) {
      int s;
      for (s = 0; s < q.seq_count; s++) {
        evs[s].feature_hash = q.seq_hashes[s];
        evs[s].timestamp = (float)s;
      }
      sfound =
          vub_match_sequence(c->seq_ctx, evs, q.seq_count, 1.0f, fetch_k, sres);
      free(evs);
    }
  }

  /* merge dense cosine and sequence alignment hits */
  typedef struct {
    int ui;
    float vec_score;
    float seq_score;
    float combined;
    int aligned_line;
  } search_hit_t;

  int max_hits = (vfound > 0 ? vfound : 0) + (sfound > 0 ? sfound : 0);
  search_hit_t *hits =
      calloc((size_t)(max_hits > 0 ? max_hits : 1), sizeof(*hits));
  int hit_count = 0;
  int i, j;
  for (i = 0; i < vfound; i++) {
    int ui = result_unit_index(&vres[i]);
    if (ui < 0 || ui >= c->unit_count || !unit_allowed(&c->units[ui], opts) ||
        !kind_matches(&c->units[ui], opts->kind_filter)) {
      continue;
    }
    hits[hit_count++] = (search_hit_t){.ui = ui,
                                       .vec_score = vres[i].score,
                                       .seq_score = 0.0f,
                                       .combined = vres[i].score,
                                       .aligned_line = c->units[ui].start_line};
  }
  for (i = 0; i < sfound; i++) {
    int ui = result_unit_index(&sres[i]);
    if (ui < 0 || ui >= c->unit_count || !unit_allowed(&c->units[ui], opts) ||
        !kind_matches(&c->units[ui], opts->kind_filter)) {
      continue;
    }
    int seq_off = (int)roundf(sres[i].start_time);
    int aligned_line = c->units[ui].start_line;
    if (seq_off >= 0 && seq_off < c->units[ui].seq_count) {
      aligned_line = c->units[ui].seq_lines[seq_off];
    }
    float sscore = sres[i].score > 1.0f ? 1.0f : sres[i].score;
    int found_idx = -1;
    for (j = 0; j < hit_count; j++) {
      if (hits[j].ui == ui) {
        found_idx = j;
        break;
      }
    }
    if (found_idx >= 0) {
      if (sscore > hits[found_idx].seq_score) {
        hits[found_idx].seq_score = sscore;
        hits[found_idx].aligned_line = aligned_line;
      }
      hits[found_idx].combined =
          0.6f * hits[found_idx].vec_score + 0.4f * hits[found_idx].seq_score;
    } else {
      hits[hit_count++] = (search_hit_t){.ui = ui,
                                         .vec_score = 0.0f,
                                         .seq_score = sscore,
                                         .combined = 0.5f * sscore,
                                         .aligned_line = aligned_line};
    }
  }
  /* simple descending sort by combined score */
  for (i = 1; i < hit_count; i++) {
    search_hit_t key = hits[i];
    j = i - 1;
    while (j >= 0 && hits[j].combined < key.combined) {
      hits[j + 1] = hits[j];
      j--;
    }
    hits[j + 1] = key;
  }

  if (opts->json_out) {
    putchar('[');
  }
  int emitted = 0;
  for (i = 0; i < hit_count && emitted < opts->top_n; i++) {
    if (hits[i].combined < opts->min_score) {
      continue;
    }
    const unit_rec_t *u = &c->units[hits[i].ui];
    if (opts->json_out) {
      if (emitted > 0) {
        putchar(',');
      }
      printf("{\"file\":");
      json_print_escaped(u->file);
      printf(",\"name\":");
      json_print_escaped(u->name);
      printf(",\"kind\":");
      json_print_escaped(u->kind);
      printf(",\"start_line\":%d,\"end_line\":%d,\"aligned_line\":%d,"
             "\"score\":%.4f,\"vec_score\":%.4f,\"seq_score\":%.4f}",
             u->start_line, u->end_line, hits[i].aligned_line, hits[i].combined,
             hits[i].vec_score, hits[i].seq_score);
    } else {
      printf("%s:%d-%d (align:%d)  score=%.3f  vec=%.3f  seq=%.3f  %s %s\n",
             u->file, u->start_line, u->end_line, hits[i].aligned_line,
             hits[i].combined, hits[i].vec_score, hits[i].seq_score, u->kind,
             u->name);
    }
    emitted++;
  }
  if (opts->json_out) {
    printf("]\n");
  }

  free(hits);
  vub_query_results_free(vres, vfound);
  vub_query_results_free(sres, sfound);
  free(vres);
  free(sres);
  vex_code_units_free(&q, 1);
  return 0;
}

/* pairwise duplicates & union-find clustering */
typedef struct {
  int a;
  int b;
  float score;
  int est_savings;
  float rank_score;
} dupe_pair_t;

static int compare_dupe_desc(const void *left, const void *right) {
  const dupe_pair_t *a = (const dupe_pair_t *)left;
  const dupe_pair_t *b = (const dupe_pair_t *)right;
  if (b->rank_score != a->rank_score) {
    return b->rank_score > a->rank_score ? 1 : -1;
  }
  if (b->est_savings != a->est_savings) {
    return b->est_savings - a->est_savings;
  }
  if (b->score != a->score) {
    return b->score > a->score ? 1 : -1;
  }
  return a->a != b->a ? (a->a - b->a) : (a->b - b->b);
}

static int unit_contains(const unit_rec_t *outer, const unit_rec_t *inner) {
  if (!outer->file || !inner->file || strcmp(outer->file, inner->file) != 0) {
    return 0;
  }
  if (outer->end_offset > outer->start_offset &&
      inner->end_offset > inner->start_offset) {
    return outer->start_offset <= inner->start_offset &&
           outer->end_offset >= inner->end_offset;
  }
  return outer->start_line <= inner->start_line &&
         outer->end_line >= inner->end_line;
}

static int unit_span_size(const unit_rec_t *u) {
  if (u->end_offset > u->start_offset) {
    return u->end_offset - u->start_offset;
  }
  return unit_lines(u);
}

static int unit_strictly_encloses(const unit_rec_t *outer,
                                  const unit_rec_t *inner) {
  if (!unit_contains(outer, inner)) {
    return 0;
  }
  int ospan = unit_span_size(outer);
  int ispan = unit_span_size(inner);
  if (ospan > ispan) {
    return 1;
  }
  return ospan == ispan && strcmp(outer->kind, "fn") == 0 &&
         strcmp(inner->kind, "fn") != 0;
}

static int pair_subsumed_by(const corpus_t *c, const dupe_pair_t *child,
                            const dupe_pair_t *parent) {
  if (child->a == parent->a && child->b == parent->b) {
    return 0;
  }
  const unit_rec_t *ca = &c->units[child->a];
  const unit_rec_t *cb = &c->units[child->b];
  const unit_rec_t *pa = &c->units[parent->a];
  const unit_rec_t *pb = &c->units[parent->b];
  int aligned = (unit_contains(pa, ca) && unit_contains(pb, cb)) ||
                (unit_contains(pa, cb) && unit_contains(pb, ca));
  if (!aligned) {
    return 0;
  }
  int p_span = unit_span_size(pa) + unit_span_size(pb);
  int c_span = unit_span_size(ca) + unit_span_size(cb);
  if (p_span > c_span) {
    return 1;
  }
  return p_span == c_span && strcmp(pa->kind, "fn") == 0 &&
         strcmp(ca->kind, "fn") != 0;
}

static int collect_dupe_pairs(const corpus_t *c, const cli_opts_t *opts,
                              dupe_pair_t **out_pairs, int *out_count) {
  int k = 16;
  if (k > c->unit_count) {
    k = c->unit_count;
  }
  if (k <= 1) {
    *out_pairs = NULL;
    *out_count = 0;
    return 0;
  }
  int res_cap = k;
  vub_query_result_t *res = calloc((size_t)k, sizeof(*res));
  int cap = 128;
  dupe_pair_t *pairs = malloc((size_t)cap * sizeof(*pairs));
  if (!res || !pairs) {
    free(res);
    free(pairs);
    return -1;
  }
  int count = 0;
  int i, j;
  for (i = 0; i < c->unit_count; i++) {
    const unit_rec_t *ua = &c->units[i];
    if (!unit_allowed(ua, opts) || !kind_matches(ua, opts->kind_filter) ||
        unit_active_lines(ua) < opts->min_lines) {
      continue;
    }
    int found = source_candidates(c, opts, ua, k, &res, &res_cap);
    if (found < 0) {
      free(res);
      free(pairs);
      return -1;
    }
    for (j = 0; j < found; j++) {
      if (source_score_bound(opts, res[j].score) < opts->min_score) {
        break;
      }
      int bi = result_unit_index(&res[j]);
      if (bi <= i || bi >= c->unit_count) {
        continue;
      }
      const unit_rec_t *ub = &c->units[bi];
      if (!unit_allowed(ub, opts) || !kind_matches(ub, opts->kind_filter) ||
          unit_active_lines(ub) < opts->min_lines || units_overlap(ua, ub)) {
        continue;
      }
      /* match functions with functions and sub-blocks with sub-blocks */
      if ((strcmp(ua->kind, "fn") == 0) != (strcmp(ub->kind, "fn") == 0)) {
        continue;
      }
      int la = unit_active_lines(ua), lb = unit_active_lines(ub);
      int lo = la < lb ? la : lb;
      int hi = la > lb ? la : lb;
      if (hi * 2 > lo * 3 + 6) {
        continue;
      }
      float score = verify_source_pair(c, opts, ua, ub, res[j].score);
      if (score < opts->min_score) {
        continue;
      }
      if (count == cap) {
        cap *= 2;
        dupe_pair_t *np = realloc(pairs, (size_t)cap * sizeof(*np));
        if (!np) {
          vub_query_results_free(res, found);
          free(res);
          free(pairs);
          return -1;
        }
        pairs = np;
      }
      int same_file = (ua->file && ub->file && strcmp(ua->file, ub->file) == 0);
      float savings_f = (float)lo * score;
      pairs[count++] = (dupe_pair_t){
          .a = i,
          .b = bi,
          .score = score,
          .est_savings = (int)roundf(savings_f),
          .rank_score = same_file ? (savings_f * 1.15f) : savings_f};
    }
    vub_query_results_free(res, found);
  }
  free(res);
  if (count > 1) {
    qsort(pairs, (size_t)count, sizeof(*pairs), compare_dupe_desc);
  }
  *out_pairs = pairs;
  *out_count = count;
  return 0;
}

typedef struct {
  int idx;
  const char *file;
  int start;
  int end;
  int is_fn;
} unit_nest_ord_t;

static int compare_unit_nest(const void *left, const void *right) {
  const unit_nest_ord_t *a = (const unit_nest_ord_t *)left;
  const unit_nest_ord_t *b = (const unit_nest_ord_t *)right;
  int fc = strcmp(a->file, b->file);
  if (fc != 0) {
    return fc;
  }
  if (a->start != b->start) {
    return a->start - b->start;
  }
  if (b->end != a->end) {
    return b->end - a->end;
  }
  if (b->is_fn != a->is_fn) {
    return b->is_fn - a->is_fn;
  }
  return a->idx - b->idx;
}

static size_t pair_key_hash(int a, int b) {
  uint64_t x = ((uint64_t)(uint32_t)a << 32) | (uint64_t)(uint32_t)b;
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  return (size_t)x;
}

/* compute immediate enclosing parent unit index per unit in O(U log U) */
static int *build_unit_parents(const corpus_t *c) {
  int n = c->unit_count;
  if (n <= 0) {
    return NULL;
  }
  int *parent = malloc((size_t)n * sizeof(*parent));
  unit_nest_ord_t *ord = malloc((size_t)n * sizeof(*ord));
  int *stk = malloc((size_t)n * sizeof(*stk));
  if (!parent || !ord || !stk) {
    free(parent);
    free(ord);
    free(stk);
    return NULL;
  }
  int i;
  for (i = 0; i < n; i++) {
    const unit_rec_t *u = &c->units[i];
    parent[i] = -1;
    ord[i].idx = i;
    ord[i].file = u->file ? u->file : "";
    if (u->end_offset > u->start_offset) {
      ord[i].start = u->start_offset;
      ord[i].end = u->end_offset;
    } else {
      ord[i].start = u->start_line;
      ord[i].end = u->end_line;
    }
    ord[i].is_fn = (strcmp(u->kind, "fn") == 0);
  }
  qsort(ord, (size_t)n, sizeof(*ord), compare_unit_nest);
  int top = 0;
  for (i = 0; i < n; i++) {
    int ui = ord[i].idx;
    if (i > 0 && strcmp(ord[i].file, ord[i - 1].file) != 0) {
      top = 0;
    }
    while (top > 0 &&
           !unit_strictly_encloses(&c->units[stk[top - 1]], &c->units[ui])) {
      top--;
    }
    parent[ui] = top > 0 ? stk[top - 1] : -1;
    stk[top++] = ui;
  }
  free(ord);
  free(stk);
  return parent;
}

static int cmd_dupes(const corpus_t *c, const cli_opts_t *opts) {
  dupe_pair_t *pairs = NULL;
  int count = 0;
  if (collect_dupe_pairs(c, opts, &pairs, &count) != 0) {
    return 1;
  }
  /* suppress nested echoes in O(U log U + count * depth^2) via ancestor map */
  if (count > 1) {
    int *parent = build_unit_parents(c);
    uint8_t *drop = calloc((size_t)count, 1);
    size_t hcap = 16;
    while (hcap < (size_t)count * 2U) {
      hcap <<= 1;
    }
    int *ht = malloc(hcap * sizeof(*ht));
    if (parent && drop && ht) {
      size_t hi;
      for (hi = 0; hi < hcap; hi++) {
        ht[hi] = -1;
      }
      int k;
      for (k = 0; k < count; k++) {
        int a = pairs[k].a < pairs[k].b ? pairs[k].a : pairs[k].b;
        int b = pairs[k].a < pairs[k].b ? pairs[k].b : pairs[k].a;
        size_t slot = pair_key_hash(a, b) & (hcap - 1U);
        while (ht[slot] >= 0) {
          slot = (slot + 1U) & (hcap - 1U);
        }
        ht[slot] = k;
      }
      for (k = 0; k < count; k++) {
        int pa;
        for (pa = pairs[k].a; pa >= 0 && !drop[k]; pa = parent[pa]) {
          int pb;
          for (pb = pairs[k].b; pb >= 0; pb = parent[pb]) {
            if (pa == pairs[k].a && pb == pairs[k].b) {
              continue;
            }
            int ka = pa < pb ? pa : pb;
            int kb = pa < pb ? pb : pa;
            size_t slot = pair_key_hash(ka, kb) & (hcap - 1U);
            while (ht[slot] >= 0) {
              int pk = ht[slot];
              int pka = pairs[pk].a < pairs[pk].b ? pairs[pk].a : pairs[pk].b;
              int pkb = pairs[pk].a < pairs[pk].b ? pairs[pk].b : pairs[pk].a;
              if (pka == ka && pkb == kb) {
                if (!(opts->fail_on_score > 0.0f &&
                      pairs[k].score >= opts->fail_on_score &&
                      pairs[pk].score < opts->fail_on_score) &&
                    pair_subsumed_by(c, &pairs[k], &pairs[pk])) {
                  drop[k] = 1;
                }
                break;
              }
              slot = (slot + 1U) & (hcap - 1U);
            }
            if (drop[k]) {
              break;
            }
          }
        }
      }
      int dst = 0;
      for (k = 0; k < count; k++) {
        if (!drop[k]) {
          pairs[dst++] = pairs[k];
        }
      }
      count = dst;
    }
    free(ht);
    free(drop);
    free(parent);
  }
  int limit = count < opts->top_n ? count : opts->top_n;
  int exceeded = 0;
  int sarif_n = 0;
  int i;
  if (opts->fail_on_score > 0.0f) {
    for (i = 0; i < count; i++) {
      if (pairs[i].score >= opts->fail_on_score) {
        exceeded = 1;
        break;
      }
    }
  }
  if (opts->sarif_out) {
    sarif_begin();
  } else if (opts->json_out) {
    putchar('[');
  }
  for (i = 0; i < limit; i++) {
    const unit_rec_t *ua = &c->units[pairs[i].a];
    const unit_rec_t *ub = &c->units[pairs[i].b];
    if (opts->sarif_out) {
      char msg[512];
      char rel[256];
      snprintf(msg, sizeof(msg),
               "near-duplicate of %s:%d-%d (%s, score=%.3f, ~%d LOC)", ub->file,
               ub->start_line, ub->end_line, ub->name, pairs[i].score,
               pairs[i].est_savings);
      snprintf(rel, sizeof(rel), "duplicate partner %s", ub->name);
      const char *lvl =
          (opts->fail_on_score > 0.0f && pairs[i].score >= opts->fail_on_score)
              ? "error"
              : "warning";
      sarif_emit_result(&sarif_n, "vub/duplicate", lvl, msg, ua->file,
                        ua->start_line, ua->end_line, ub->file, ub->start_line,
                        ub->end_line, rel);
    } else if (opts->json_out) {
      if (i > 0) {
        putchar(',');
      }
      printf("{\"score\":%.4f,\"est_savings_loc\":%d,\"a\":{\"file\":",
             pairs[i].score, pairs[i].est_savings);
      json_print_escaped(ua->file);
      printf(",\"name\":");
      json_print_escaped(ua->name);
      printf(",\"kind\":");
      json_print_escaped(ua->kind);
      printf(",\"start_line\":%d,\"end_line\":%d},\"b\":{\"file\":",
             ua->start_line, ua->end_line);
      json_print_escaped(ub->file);
      printf(",\"name\":");
      json_print_escaped(ub->name);
      printf(",\"kind\":");
      json_print_escaped(ub->kind);
      printf(",\"start_line\":%d,\"end_line\":%d}}", ub->start_line,
             ub->end_line);
    } else {
      printf("score=%.3f  savings~%d LOC\n", pairs[i].score,
             pairs[i].est_savings);
      printf("  A: %s:%d-%d  (%s %s, %d lines)\n", ua->file, ua->start_line,
             ua->end_line, ua->kind, ua->name, unit_active_lines(ua));
      printf("  B: %s:%d-%d  (%s %s, %d lines)\n", ub->file, ub->start_line,
             ub->end_line, ub->kind, ub->name, unit_active_lines(ub));
    }
  }
  if (opts->sarif_out) {
    sarif_end();
  } else if (opts->json_out) {
    printf("]\n");
  } else if (limit == 0) {
    printf("(no duplicate pairs >= %.2f with >= %d lines)\n", opts->min_score,
           opts->min_lines);
  }
  free(pairs);
  return exceeded ? 2 : 0;
}

typedef struct {
  int *members;
  int count;
  float avg_sim;
  int median_lines;
  int savings_loc;
  float rank_score;
} cluster_t;

static int compare_int_asc(const void *a, const void *b) {
  int ia = *(const int *)a;
  int ib = *(const int *)b;
  return (ia > ib) - (ia < ib);
}

static int compare_cluster_desc(const void *a, const void *b) {
  const cluster_t *ca = (const cluster_t *)a;
  const cluster_t *cb = (const cluster_t *)b;
  if (cb->rank_score != ca->rank_score) {
    return cb->rank_score > ca->rank_score ? 1 : -1;
  }
  if (cb->savings_loc != ca->savings_loc) {
    return cb->savings_loc - ca->savings_loc;
  }
  if (cb->count != ca->count) {
    return cb->count - ca->count;
  }
  return cb->avg_sim > ca->avg_sim ? 1 : (cb->avg_sim < ca->avg_sim ? -1 : 0);
}

static int cluster_subsumed_by(const corpus_t *c, const cluster_t *child,
                               const cluster_t *parent) {
  if (parent->count < child->count || child->count <= 0) {
    return 0;
  }
  uint8_t *used = calloc((size_t)parent->count, 1);
  if (!used) {
    return 0;
  }
  int strict = 0;
  int i, j;
  for (i = 0; i < child->count; i++) {
    const unit_rec_t *cu = &c->units[child->members[i]];
    int matched = 0;
    for (j = 0; j < parent->count; j++) {
      if (used[j]) {
        continue;
      }
      const unit_rec_t *pu = &c->units[parent->members[j]];
      if (unit_contains(pu, cu)) {
        used[j] = 1;
        matched = 1;
        if (unit_strictly_encloses(pu, cu)) {
          strict = 1;
        }
        break;
      }
    }
    if (!matched) {
      free(used);
      return 0;
    }
  }
  free(used);
  return strict;
}

static void clusters_free(cluster_t *clusters, int count) {
  int i;
  for (i = 0; i < count; i++) {
    free(clusters[i].members);
  }
  free(clusters);
}

static int compare_pair_score_desc(const void *left, const void *right) {
  const dupe_pair_t *a = (const dupe_pair_t *)left;
  const dupe_pair_t *b = (const dupe_pair_t *)right;
  if (b->score != a->score) {
    return b->score > a->score ? 1 : -1;
  }
  if (b->est_savings != a->est_savings) {
    return b->est_savings - a->est_savings;
  }
  return a->a != b->a ? (a->a - b->a) : (a->b - b->b);
}

static int cluster_can_add(const corpus_t *c, const cli_opts_t *opts,
                           const cluster_t *cl, int cand) {
  const unit_rec_t *uc = &c->units[cand];
  int lc = unit_active_lines(uc);
  int l0 = unit_active_lines(&c->units[cl->members[0]]);
  int lo = lc < l0 ? lc : l0;
  int hi = lc > l0 ? lc : l0;
  if (hi * 2 > lo * 3 + 6) {
    return 0;
  }
  double sim_sum = 0.0;
  int m;
  for (m = 0; m < cl->count; m++) {
    const unit_rec_t *um = &c->units[cl->members[m]];
    if (units_overlap(um, uc)) {
      return 0;
    }
    float sim = source_pair_score(c, opts, um, uc);
    if (sim < opts->min_score * 0.90f) {
      return 0;
    }
    sim_sum += (double)sim;
  }
  return (float)(sim_sum / (double)cl->count) >= opts->min_score;
}

static int cluster_push_member(cluster_t *cl, int *mcap, int ui) {
  if (cl->count == *mcap) {
    int nm = *mcap ? *mcap * 2 : 8;
    int *mem = realloc(cl->members, (size_t)nm * sizeof(*mem));
    if (!mem) {
      return -1;
    }
    cl->members = mem;
    *mcap = nm;
  }
  cl->members[cl->count++] = ui;
  return 0;
}

static int build_clusters(const corpus_t *c, const cli_opts_t *opts,
                          cluster_t **out_clusters, int *out_count) {
  dupe_pair_t *pairs = NULL;
  int pair_count = 0;
  if (collect_dupe_pairs(c, opts, &pairs, &pair_count) != 0) {
    return -1;
  }
  if (pair_count == 0) {
    free(pairs);
    *out_clusters = NULL;
    *out_count = 0;
    return 0;
  }
  /* complete-linkage greedy clustering prevents single-linkage snowballing */
  qsort(pairs, (size_t)pair_count, sizeof(*pairs), compare_pair_score_desc);

  int *assigned = malloc((size_t)c->unit_count * sizeof(*assigned));
  int ccap = 64, ccount = 0;
  cluster_t *clusters = calloc((size_t)ccap, sizeof(*clusters));
  int *mcaps = calloc((size_t)ccap, sizeof(*mcaps));
  if (!assigned || !clusters || !mcaps) {
    free(assigned);
    free(clusters);
    free(mcaps);
    free(pairs);
    return -1;
  }
  int i;
  for (i = 0; i < c->unit_count; i++) {
    assigned[i] = -1;
  }
  for (i = 0; i < pair_count; i++) {
    int a = pairs[i].a;
    int b = pairs[i].b;
    int ca = assigned[a];
    int cb = assigned[b];
    if (ca < 0 && cb < 0) {
      if (ccount == ccap) {
        int ncap = ccap * 2;
        cluster_t *nc = realloc(clusters, (size_t)ncap * sizeof(*nc));
        int *nm = realloc(mcaps, (size_t)ncap * sizeof(*nm));
        if (!nc || !nm) {
          clusters_free(nc ? nc : clusters, ccount);
          free(nm ? nm : mcaps);
          free(assigned);
          free(pairs);
          return -1;
        }
        clusters = nc;
        mcaps = nm;
        memset(clusters + ccap, 0, (size_t)(ncap - ccap) * sizeof(*clusters));
        memset(mcaps + ccap, 0, (size_t)(ncap - ccap) * sizeof(*mcaps));
        ccap = ncap;
      }
      int cid = ccount++;
      if (cluster_push_member(&clusters[cid], &mcaps[cid], a) == 0 &&
          cluster_push_member(&clusters[cid], &mcaps[cid], b) == 0) {
        assigned[a] = cid;
        assigned[b] = cid;
      }
    } else if (ca >= 0 && cb < 0) {
      if (cluster_can_add(c, opts, &clusters[ca], b) &&
          cluster_push_member(&clusters[ca], &mcaps[ca], b) == 0) {
        assigned[b] = ca;
      }
    } else if (cb >= 0 && ca < 0) {
      if (cluster_can_add(c, opts, &clusters[cb], a) &&
          cluster_push_member(&clusters[cb], &mcaps[cb], a) == 0) {
        assigned[a] = cb;
      }
    }
  }

  /* compute cluster similarity and reclaimable LOC */
  int out_n = 0;
  for (i = 0; i < ccount; i++) {
    if (clusters[i].count < 2) {
      free(clusters[i].members);
      continue;
    }
    int m = clusters[i].count;
    int *lines = malloc((size_t)m * sizeof(*lines));
    double sim_sum = 0.0;
    int sim_cnt = 0;
    int a, b;
    for (a = 0; a < m; a++) {
      lines[a] = unit_active_lines(&c->units[clusters[i].members[a]]);
      for (b = a + 1; b < m; b++) {
        sim_sum += source_pair_score(c, opts, &c->units[clusters[i].members[a]],
                                     &c->units[clusters[i].members[b]]);
        sim_cnt++;
      }
    }
    qsort(lines, (size_t)m, sizeof(*lines), compare_int_asc);
    int med = lines[m / 2];
    free(lines);
    clusters[i].avg_sim = sim_cnt > 0 ? (float)(sim_sum / (double)sim_cnt) : 0;
    clusters[i].median_lines = med;
    clusters[i].savings_loc = (m - 1) * med;
    int all_same_file = 1;
    const char *f0 = c->units[clusters[i].members[0]].file;
    for (a = 1; a < m; a++) {
      const char *fa = c->units[clusters[i].members[a]].file;
      if (!f0 || !fa || strcmp(f0, fa) != 0) {
        all_same_file = 0;
        break;
      }
    }
    clusters[i].rank_score = all_same_file
                                 ? ((float)clusters[i].savings_loc * 1.15f)
                                 : (float)clusters[i].savings_loc;
    clusters[out_n++] = clusters[i];
  }

  free(mcaps);
  free(assigned);
  free(pairs);
  /* suppress nested block/loop clusters fully enclosed by a parent cluster */
  if (out_n > 1) {
    uint8_t *drop = calloc((size_t)out_n, 1);
    if (drop) {
      int a, b;
      for (a = 0; a < out_n; a++) {
        for (b = 0; b < out_n; b++) {
          if (a == b) {
            continue;
          }
          if (opts->fail_on_score > 0.0f &&
              clusters[a].avg_sim >= opts->fail_on_score &&
              clusters[b].avg_sim < opts->fail_on_score) {
            continue;
          }
          if (cluster_subsumed_by(c, &clusters[a], &clusters[b])) {
            drop[a] = 1;
            break;
          }
        }
      }
      int dst = 0;
      for (a = 0; a < out_n; a++) {
        if (drop[a]) {
          free(clusters[a].members);
        } else {
          clusters[dst++] = clusters[a];
        }
      }
      out_n = dst;
      free(drop);
    }
  }
  if (out_n > 1) {
    qsort(clusters, (size_t)out_n, sizeof(*clusters), compare_cluster_desc);
  }
  *out_clusters = clusters;
  *out_count = out_n;
  return 0;
}

static int cmd_clusters(const corpus_t *c, const cli_opts_t *opts) {
  cluster_t *clusters = NULL;
  int count = 0;
  if (build_clusters(c, opts, &clusters, &count) != 0) {
    return 1;
  }
  int limit = count < opts->top_n ? count : opts->top_n;
  int exceeded = 0;
  int i, m;
  if (opts->fail_on_score > 0.0f) {
    for (i = 0; i < count; i++) {
      if (clusters[i].avg_sim >= opts->fail_on_score) {
        exceeded = 1;
        break;
      }
    }
  }
  if (opts->json_out) {
    putchar('[');
  }
  for (i = 0; i < limit; i++) {
    const cluster_t *cl = &clusters[i];
    if (opts->json_out) {
      if (i > 0) {
        putchar(',');
      }
      printf("{\"id\":%d,\"members_count\":%d,\"avg_sim\":%.4f,"
             "\"median_lines\":%d,\"reclaimable_loc\":%d,\"members\":[",
             i + 1, cl->count, cl->avg_sim, cl->median_lines, cl->savings_loc);
      for (m = 0; m < cl->count; m++) {
        const unit_rec_t *u = &c->units[cl->members[m]];
        if (m > 0) {
          putchar(',');
        }
        printf("{\"file\":");
        json_print_escaped(u->file);
        printf(",\"name\":");
        json_print_escaped(u->name);
        printf(",\"kind\":");
        json_print_escaped(u->kind);
        printf(",\"start_line\":%d,\"end_line\":%d,\"lines\":%d}",
               u->start_line, u->end_line, unit_active_lines(u));
      }
      printf("]}");
    } else {
      printf("CLUSTER #%d  members=%d  avg_sim=%.3f  median_lines=%d  "
             "reclaimable~%d LOC\n",
             i + 1, cl->count, cl->avg_sim, cl->median_lines, cl->savings_loc);
      for (m = 0; m < cl->count; m++) {
        const unit_rec_t *u = &c->units[cl->members[m]];
        printf("  %s:%d-%d  (%s %s, %d lines)\n", u->file, u->start_line,
               u->end_line, u->kind, u->name, unit_active_lines(u));
      }
    }
  }
  if (opts->json_out) {
    printf("]\n");
  } else if (limit == 0) {
    printf("(no clusters found >= %.2f with >= %d lines)\n", opts->min_score,
           opts->min_lines);
  }
  clusters_free(clusters, count);
  return exceeded ? 2 : 0;
}

/* subcommand: bloat (excessively verbose & internally repetitive functions) */
typedef struct {
  int ui;
  int lines;
  int nodes;
  int repeated_stmts;
  int internal_clones;
  float entropy;
  float bloat_score;
} bloat_rec_t;

static int compare_bloat_desc(const void *a, const void *b) {
  const bloat_rec_t *ba = (const bloat_rec_t *)a;
  const bloat_rec_t *bb = (const bloat_rec_t *)b;
  if (bb->bloat_score != ba->bloat_score) {
    return bb->bloat_score > ba->bloat_score ? 1 : -1;
  }
  return bb->lines - ba->lines;
}

static int count_self_repeated_stmts(const unit_rec_t *u) {
  if (u->seq_count < 6) {
    return 0;
  }
  vub_config_t cfg = {.dimension = 1,
                      .max_entries = 1,
                      .metric = VUB_METRIC_COSINE,
                      .max_hash_frequency = 0};
  vub_ctx_t *ctx = vub_init(&cfg);
  if (!ctx) {
    return 0;
  }
  vub_seq_event_t *evs = malloc((size_t)u->seq_count * sizeof(*evs));
  if (!evs) {
    vub_destroy(ctx);
    return 0;
  }
  int i;
  for (i = 0; i < u->seq_count; i++) {
    evs[i].feature_hash = u->seq_hashes[i];
    evs[i].timestamp = (float)i;
  }
  int best_rep = 0;
  if (vub_insert_sequence(ctx, "self", evs, u->seq_count) == 0) {
    vub_query_result_t res[16] = {{0}};
    int found = vub_match_sequence(ctx, evs, u->seq_count, 1.0f, 16, res);
    for (i = 0; i < found; i++) {
      if (fabsf(res[i].start_time) >= 2.0f) {
        int votes = (int)roundf(res[i].score * (float)u->seq_count);
        if (votes > best_rep) {
          best_rep = votes;
        }
      }
    }
    vub_query_results_free(res, found);
  }
  free(evs);
  vub_destroy(ctx);
  return best_rep;
}

static int cmd_bloat(const corpus_t *c, const cli_opts_t *opts) {
  int min_fn_lines = opts->min_lines > 0 ? opts->min_lines : 30;
  bloat_rec_t *recs =
      calloc((size_t)(c->unit_count > 0 ? c->unit_count : 1), sizeof(*recs));
  if (!recs) {
    return 1;
  }
  int rcount = 0;
  int i, j, k;
  for (i = 0; i < c->unit_count; i++) {
    const unit_rec_t *u = &c->units[i];
    if (!unit_allowed(u, opts) || strcmp(u->kind, "fn") != 0) {
      continue;
    }
    int lines = unit_lines(u);
    if (lines < min_fn_lines) {
      continue;
    }
    int rep_stmts = count_self_repeated_stmts(u);
    /* count high-similarity non-overlapping sub-blocks inside this function */
    int subs[128];
    int sc = 0;
    for (j = 0; j < c->unit_count && sc < 128; j++) {
      if (j == i || !unit_allowed(&c->units[j], opts) ||
          strcmp(c->units[j].kind, "fn") == 0) {
        continue;
      }
      if (strcmp(c->units[j].file, u->file) == 0 &&
          c->units[j].start_line >= u->start_line &&
          c->units[j].end_line <= u->end_line) {
        subs[sc++] = j;
      }
    }
    int internal_clones = 0;
    for (j = 0; j < sc; j++) {
      for (k = j + 1; k < sc; k++) {
        if (units_overlap(&c->units[subs[j]], &c->units[subs[k]])) {
          continue;
        }
        float sim =
            source_pair_score(c, opts, &c->units[subs[j]], &c->units[subs[k]]);
        if (sim >= 0.82f) {
          internal_clones++;
        }
      }
    }
    /* structural entropy: unique features relative to expected bucket fill */
    double denom =
        (double)(u->node_count < c->dimension ? u->node_count : c->dimension);
    float entropy =
        denom > 0.0 ? (float)((double)u->unique_features / denom) : 1.0f;
    if (entropy > 1.0f) {
      entropy = 1.0f;
    }
    float rep_ratio =
        u->seq_count > 0 ? (float)rep_stmts / (float)u->seq_count : 0.0f;
    if (rep_ratio > 1.0f) {
      rep_ratio = 1.0f;
    }
    float score = (float)lines * (0.35f + (1.0f - entropy) + 1.2f * rep_ratio) +
                  (float)internal_clones * 25.0f;
    recs[rcount++] = (bloat_rec_t){.ui = i,
                                   .lines = lines,
                                   .nodes = u->node_count,
                                   .repeated_stmts = rep_stmts,
                                   .internal_clones = internal_clones,
                                   .entropy = entropy,
                                   .bloat_score = score};
  }
  if (rcount > 1) {
    qsort(recs, (size_t)rcount, sizeof(*recs), compare_bloat_desc);
  }
  int limit = rcount < opts->top_n ? rcount : opts->top_n;
  if (opts->json_out) {
    putchar('[');
  }
  for (i = 0; i < limit; i++) {
    const unit_rec_t *u = &c->units[recs[i].ui];
    if (opts->json_out) {
      if (i > 0) {
        putchar(',');
      }
      printf("{\"file\":");
      json_print_escaped(u->file);
      printf(",\"name\":");
      json_print_escaped(u->name);
      printf(",\"start_line\":%d,\"end_line\":%d,\"lines\":%d,\"nodes\":%d,"
             "\"repeated_stmts\":%d,\"internal_clones\":%d,\"entropy\":%.3f,"
             "\"bloat_score\":%.1f}",
             u->start_line, u->end_line, recs[i].lines, recs[i].nodes,
             recs[i].repeated_stmts, recs[i].internal_clones, recs[i].entropy,
             recs[i].bloat_score);
    } else {
      printf("%s:%d-%d  %-28s  bloat=%-6.1f  lines=%-4d  rep_stmts=%-3d  "
             "inner_clones=%-2d  entropy=%.2f\n",
             u->file, u->start_line, u->end_line, u->name, recs[i].bloat_score,
             recs[i].lines, recs[i].repeated_stmts, recs[i].internal_clones,
             recs[i].entropy);
    }
  }
  if (opts->json_out) {
    printf("]\n");
  } else if (limit == 0) {
    printf("(no functions >= %d lines found)\n", min_fn_lines);
  }
  free(recs);
  return 0;
}

/* subcommand: sketch (skeleton + parameter-hole extraction dossier) */
typedef struct {
  char *raw;
  uint32_t norm;
  int line_rel;
} sketch_tok_t;

typedef struct {
  sketch_tok_t *toks;
  int count;
} sketch_seq_t;

static void sketch_seq_free(sketch_seq_t *s) {
  int i;
  for (i = 0; i < s->count; i++) {
    free(s->toks[i].raw);
  }
  free(s->toks);
  memset(s, 0, sizeof(*s));
}

static char *extract_line_range_text(const char *file, int start_line,
                                     int end_line) {
  FILE *f = fopen(file, "r");
  if (!f) {
    return NULL;
  }
  size_t cap = 1024, len = 0;
  char *buf = malloc(cap);
  if (!buf) {
    fclose(f);
    return NULL;
  }
  char line[2048];
  int cur = 1;
  while (fgets(line, sizeof(line), f)) {
    if (cur >= start_line && cur <= end_line) {
      size_t n = strlen(line);
      if (len + n + 1 >= cap) {
        while (len + n + 1 >= cap) {
          cap *= 2;
        }
        char *nb = realloc(buf, cap);
        if (!nb) {
          free(buf);
          fclose(f);
          return NULL;
        }
        buf = nb;
      }
      memcpy(buf + len, line, n);
      len += n;
    }
    if (strchr(line, '\n')) {
      cur++;
      if (cur > end_line) {
        break;
      }
    }
  }
  fclose(f);
  buf[len] = '\0';
  return buf;
}

static int sketch_tokenize(const char *path_hint, const char *src,
                           sketch_seq_t *out) {
  vex_token_t *vtoks = NULL;
  size_t vcount = 0;
  size_t slen = strlen(src);
  if (vex_tokenize_source(path_hint, src, slen, &vtoks, &vcount) != 0) {
    return -1;
  }
  if (vcount == 0) {
    out->toks = NULL;
    out->count = 0;
    return 0;
  }
  sketch_tok_t *toks = calloc(vcount, sizeof(*toks));
  if (!toks) {
    free(vtoks);
    return -1;
  }
  size_t i;
  for (i = 0; i < vcount; i++) {
    size_t rlen = vtoks[i].len > 0 ? (size_t)vtoks[i].len : 0;
    char *raw = malloc(rlen + 1);
    if (!raw) {
      size_t k;
      for (k = 0; k < i; k++) {
        free(toks[k].raw);
      }
      free(toks);
      free(vtoks);
      return -1;
    }
    if (rlen > 0) {
      memcpy(raw, src + vtoks[i].offset, rlen);
    }
    raw[rlen] = '\0';
    toks[i] =
        (sketch_tok_t){.raw = raw,
                       .norm = vtoks[i].norm_hash,
                       .line_rel = vtoks[i].line > 0 ? vtoks[i].line - 1 : 0};
  }
  free(vtoks);
  out->toks = toks;
  out->count = (int)vcount;
  return 0;
}

/* align sequence b onto template a using normalized-token LCS (bounded to 600
 * toks) */
static void align_to_template(const sketch_seq_t *a, const sketch_seq_t *b,
                              int *map_a_to_b) {
  int n = a->count < 600 ? a->count : 600;
  int m = b->count < 600 ? b->count : 600;
  int i, j;
  for (i = 0; i < a->count; i++) {
    map_a_to_b[i] = -1;
  }
  if (n == 0 || m == 0) {
    return;
  }
  int stride = m + 1;
  int *dp = calloc((size_t)(n + 1) * (size_t)stride, sizeof(*dp));
  if (!dp) {
    return;
  }
  for (i = n - 1; i >= 0; i--) {
    for (j = m - 1; j >= 0; j--) {
      if (a->toks[i].norm == b->toks[j].norm) {
        dp[i * stride + j] = dp[(i + 1) * stride + (j + 1)] + 1;
      } else {
        int down = dp[(i + 1) * stride + j];
        int right = dp[i * stride + (j + 1)];
        dp[i * stride + j] = down >= right ? down : right;
      }
    }
  }
  i = 0;
  j = 0;
  while (i < n && j < m) {
    if (a->toks[i].norm == b->toks[j].norm) {
      map_a_to_b[i] = j;
      i++;
      j++;
    } else if (dp[(i + 1) * stride + j] >= dp[i * stride + (j + 1)]) {
      i++;
    } else {
      j++;
    }
  }
  free(dp);
}

static int needs_space_between(const char *prev, const char *cur) {
  if (!prev || !cur || !prev[0] || !cur[0]) {
    return 0;
  }
  char p = prev[strlen(prev) - 1];
  char c = cur[0];
  if (c == ';' || c == ',' || c == ')' || c == ']' || c == '[' || c == '.' ||
      strcmp(cur, ":") == 0 || strcmp(cur, "::") == 0 ||
      strcmp(cur, "?") == 0 || strcmp(cur, "->") == 0 ||
      strcmp(cur, "++") == 0 || strcmp(cur, "--") == 0) {
    return 0;
  }
  if (p == '(' || p == '[' || p == '.' || strcmp(prev, "::") == 0 ||
      strcmp(prev, "->") == 0 || strcmp(prev, "!") == 0 ||
      strcmp(prev, "~") == 0) {
    return 0;
  }
  if ((c == '(' || strcmp(cur, "!") == 0) &&
      (isalnum((unsigned char)p) || p == '_')) {
    /* keep space after control keywords */
    if (strcmp(prev, "if") == 0 || strcmp(prev, "for") == 0 ||
        strcmp(prev, "while") == 0 || strcmp(prev, "switch") == 0 ||
        strcmp(prev, "return") == 0 || strcmp(prev, "match") == 0 ||
        strcmp(prev, "else") == 0) {
      return 1;
    }
    return 0;
  }
  return 1;
}

static int sketch_is_structural_punct(const char *tok) {
  if (!tok || !tok[0]) {
    return 0;
  }
  if (tok[1] == '\0') {
    char c = tok[0];
    return c == '(' || c == ')' || c == '{' || c == '}' || c == '[' ||
           c == ']' || c == ';' || c == ',' || c == '.' || c == ':' || c == '?';
  }
  return strcmp(tok, "->") == 0;
}

static int sketch_append_text(char **buf, size_t *len, size_t *cap, int nl,
                              int sp, const char *text) {
  size_t tlen = strlen(text);
  size_t add = (size_t)nl + (size_t)sp + tlen;
  if (*len + add + 2 >= *cap) {
    size_t ncap = *cap;
    while (*len + add + 2 >= ncap) {
      if (ncap > SIZE_MAX / 2) {
        return 0;
      }
      ncap *= 2;
    }
    char *ns = realloc(*buf, ncap);
    if (!ns) {
      return 0;
    }
    *buf = ns;
    *cap = ncap;
  }
  if (nl) {
    (*buf)[(*len)++] = '\n';
  } else if (sp) {
    (*buf)[(*len)++] = ' ';
  }
  memcpy(*buf + *len, text, tlen);
  *len += tlen;
  (*buf)[*len] = '\0';
  return 1;
}

static int emit_sketch_dossier(const corpus_t *c, const cli_opts_t *opts,
                               const int *members, int mcount, int cluster_id) {
  if (mcount < 2) {
    fprintf(stderr, "sketch requires at least 2 code units\n");
    return 1;
  }
  /* pick medoid member (highest average similarity to other members) */
  int medoid = 0;
  double best_sim = -1.0;
  double total_sim = 0.0;
  int sim_pairs = 0;
  int i, j;
  for (i = 0; i < mcount; i++) {
    double s = 0.0;
    for (j = 0; j < mcount; j++) {
      if (i == j) {
        continue;
      }
      double v = source_pair_score(c, opts, &c->units[members[i]],
                                   &c->units[members[j]]);
      s += v;
      if (j > i) {
        total_sim += v;
        sim_pairs++;
      }
    }
    if (s > best_sim) {
      best_sim = s;
      medoid = i;
    }
  }
  float avg_sim = sim_pairs > 0 ? (float)(total_sim / (double)sim_pairs) : 0.0f;

  typedef struct {
    char **vals; /* mcount strings */
  } hole_t;

  int rc = 1;
  sketch_seq_t *seqs = calloc((size_t)mcount, sizeof(*seqs));
  int **maps = NULL;
  hole_t *holes = NULL;
  int hole_cap = 32, hole_count = 0;
  int *tok_hole = NULL;
  int *prev_mj = NULL;
  int *member_inserted = NULL;
  uint8_t *gap_before = NULL;
  char *skeleton = NULL;
  if (!seqs) {
    return 1;
  }
  int total_loc = 0;
  for (i = 0; i < mcount; i++) {
    const unit_rec_t *u = &c->units[members[i]];
    total_loc += unit_active_lines(u);
    char *src = extract_line_range_text(u->file, u->start_line, u->end_line);
    if (!src || sketch_tokenize(u->file, src, &seqs[i]) != 0) {
      free(src);
      fprintf(stderr, "failed to read %s:%d-%d\n", u->file, u->start_line,
              u->end_line);
      goto cleanup;
    }
    free(src);
  }

  const sketch_seq_t *tmpl = &seqs[medoid];
  int tlen = tmpl->count < 600 ? tmpl->count : 600;
  maps = calloc((size_t)mcount, sizeof(*maps));
  if (!maps) {
    goto cleanup;
  }
  for (i = 0; i < mcount; i++) {
    maps[i] = malloc((size_t)(tmpl->count > 0 ? tmpl->count : 1) * sizeof(int));
    if (!maps[i]) {
      goto cleanup;
    }
    if (i == medoid) {
      for (j = 0; j < tmpl->count; j++) {
        maps[i][j] = j;
      }
    } else {
      align_to_template(tmpl, &seqs[i], maps[i]);
    }
  }

  /* build deduplicated parameter hole table ($1, $2, ...) */
  holes = calloc((size_t)hole_cap, sizeof(*holes));
  tok_hole = calloc((size_t)(tlen > 0 ? tlen : 1), sizeof(*tok_hole));
  prev_mj = malloc((size_t)mcount * sizeof(*prev_mj));
  member_inserted = calloc((size_t)mcount, sizeof(*member_inserted));
  gap_before = calloc((size_t)(tlen + 1), sizeof(*gap_before));
  if (!holes || !tok_hole || !prev_mj || !member_inserted || !gap_before) {
    goto cleanup;
  }
  for (j = 0; j < mcount; j++) {
    prev_mj[j] = -1;
  }

  int total_lines = 0;
  int varied_lines = 0;
  int omitted_total = 0;
  int hole_tok_count = 0;

  /* analyze template line by line; collapse structurally divergent lines
   * and detect member insertions instead of creating punctuation/$N noise */
  i = 0;
  while (i < tlen) {
    int line_id = tmpl->toks[i].line_rel;
    int ls = i;
    while (i < tlen && tmpl->toks[i].line_rel == line_id) {
      i++;
    }
    int le = i;
    int line_toks = le - ls;
    int diff_toks = 0;
    int omitted_toks = 0;
    int punct_diff = 0;
    int saw_gap_before = 0;
    int has_inline_insert = 0;
    int k;
    total_lines++;
    for (k = ls; k < le; k++) {
      const char *ref = tmpl->toks[k].raw;
      int all_same = 1;
      int has_omitted = 0;
      int has_punct = sketch_is_structural_punct(ref);
      for (j = 0; j < mcount; j++) {
        int mj = maps[j][k];
        if (mj < 0) {
          all_same = 0;
          has_omitted = 1;
        } else {
          int gap = mj - prev_mj[j] - 1;
          if (gap > 0) {
            member_inserted[j] += gap;
            if (k == ls) {
              gap_before[ls] = 1;
              saw_gap_before = 1;
            } else {
              has_inline_insert = 1;
            }
          }
          prev_mj[j] = mj;
          const char *val = seqs[j].toks[mj].raw;
          if (strcmp(val, ref) != 0) {
            all_same = 0;
            if (sketch_is_structural_punct(val)) {
              has_punct = 1;
            }
          }
        }
      }
      if (!all_same) {
        diff_toks++;
        if (has_omitted) {
          omitted_toks++;
          omitted_total++;
        }
        if (has_punct) {
          punct_diff++;
        }
      }
    }
    if (saw_gap_before) {
      varied_lines++;
      total_lines++;
    }
    int line_diverged =
        (punct_diff > 0 || omitted_toks > 0 || has_inline_insert ||
         (line_toks >= 4 && diff_toks * 2 > line_toks));
    if (line_diverged) {
      varied_lines++;
      for (k = ls; k < le; k++) {
        tok_hole[k] = -1;
      }
      continue;
    }
    for (k = ls; k < le; k++) {
      const char *ref = tmpl->toks[k].raw;
      int all_same = 1;
      for (j = 0; j < mcount; j++) {
        int mj = maps[j][k];
        const char *val = mj >= 0 ? seqs[j].toks[mj].raw : "<omitted>";
        if (strcmp(val, ref) != 0) {
          all_same = 0;
          break;
        }
      }
      if (all_same) {
        continue;
      }
      hole_tok_count++;
      /* reuse existing hole if exact value tuple across all members matches */
      int found_h = 0;
      int h;
      for (h = 0; h < hole_count; h++) {
        int match = 1;
        for (j = 0; j < mcount; j++) {
          int mj = maps[j][k];
          const char *val = mj >= 0 ? seqs[j].toks[mj].raw : "<omitted>";
          if (strcmp(holes[h].vals[j], val) != 0) {
            match = 0;
            break;
          }
        }
        if (match) {
          found_h = h + 1;
          break;
        }
      }
      if (found_h > 0) {
        tok_hole[k] = found_h;
      } else {
        if (hole_count == hole_cap) {
          if (hole_cap > INT_MAX / 2) {
            goto cleanup;
          }
          int next_cap = hole_cap * 2;
          hole_t *nh = realloc(holes, (size_t)next_cap * sizeof(*nh));
          if (!nh) {
            goto cleanup;
          }
          holes = nh;
          hole_cap = next_cap;
        }
        holes[hole_count].vals = calloc((size_t)mcount, sizeof(char *));
        if (!holes[hole_count].vals) {
          goto cleanup;
        }
        for (j = 0; j < mcount; j++) {
          int mj = maps[j][k];
          const char *val = mj >= 0 ? seqs[j].toks[mj].raw : "<omitted>";
          holes[hole_count].vals[j] = xstrdup(val);
          if (!holes[hole_count].vals[j]) {
            hole_count++;
            goto cleanup;
          }
        }
        hole_count++;
        tok_hole[k] = hole_count;
      }
    }
  }

  /* account for trailing inserted tokens in longer members */
  int max_member_toks = tlen;
  int max_inserted = 0;
  for (j = 0; j < mcount; j++) {
    int mlen = seqs[j].count < 600 ? seqs[j].count : 600;
    if (mlen > max_member_toks) {
      max_member_toks = mlen;
    }
    int tail_gap = mlen - 1 - prev_mj[j];
    if (tail_gap > 0) {
      member_inserted[j] += tail_gap;
      gap_before[tlen] = 1;
    }
    if (member_inserted[j] > max_inserted) {
      max_inserted = member_inserted[j];
    }
  }
  if (gap_before[tlen]) {
    varied_lines++;
    total_lines++;
  }

  int high_divergence =
      (hole_count > 20 || (total_lines > 0 && varied_lines * 3 > total_lines) ||
       (max_member_toks > 0 &&
        (omitted_total + max_inserted + hole_tok_count) * 3 >
            max_member_toks * 2) ||
       (tlen > 0 && max_inserted * 3 > tlen));

  /* render invariant skeleton text */
  size_t sk_cap = 2048, sk_len = 0;
  skeleton = malloc(sk_cap);
  if (!skeleton) {
    goto cleanup;
  }
  skeleton[0] = '\0';
  const char *marker = "/* ... varies across instances ... */";
  int prev_line = tlen > 0 ? tmpl->toks[0].line_rel : 0;
  const char *prev_tok = NULL;
  int in_varied = 0;
  for (i = 0; i < tlen; i++) {
    if (gap_before[i] && !in_varied) {
      if (!sketch_append_text(&skeleton, &sk_len, &sk_cap, sk_len > 0, 0,
                              marker)) {
        goto cleanup;
      }
      in_varied = 1;
      prev_tok = NULL;
    }
    if (tok_hole[i] < 0) {
      if (!in_varied) {
        if (!sketch_append_text(&skeleton, &sk_len, &sk_cap, sk_len > 0, 0,
                                marker)) {
          goto cleanup;
        }
        in_varied = 1;
        prev_tok = NULL;
      }
      prev_line = tmpl->toks[i].line_rel;
      continue;
    }
    char piece[64];
    const char *text;
    if (tok_hole[i] > 0) {
      snprintf(piece, sizeof(piece), "$%d", tok_hole[i]);
      text = piece;
    } else {
      text = tmpl->toks[i].raw;
    }
    int nl = (in_varied && sk_len > 0) ||
             (!in_varied && sk_len > 0 && tmpl->toks[i].line_rel != prev_line);
    int sp = !nl && needs_space_between(prev_tok, text);
    if (!sketch_append_text(&skeleton, &sk_len, &sk_cap, nl, sp, text)) {
      goto cleanup;
    }
    in_varied = 0;
    prev_line = tmpl->toks[i].line_rel;
    prev_tok = text;
  }
  if (gap_before[tlen] && !in_varied) {
    if (!sketch_append_text(&skeleton, &sk_len, &sk_cap, sk_len > 0, 0,
                            marker)) {
      goto cleanup;
    }
  }

  int skel_loc = unit_active_lines(&c->units[members[medoid]]);
  int savings_loc = total_loc - skel_loc - mcount;
  if (savings_loc < 0) {
    savings_loc = 0;
  }

  if (opts->json_out) {
    printf("{\"cluster_id\":%d,\"members_count\":%d,\"avg_sim\":%.4f,"
           "\"total_loc\":%d,\"skeleton_loc\":%d,\"est_savings_loc\":%d,"
           "\"param_count\":%d,\"varied_lines\":%d,\"total_lines\":%d,"
           "\"divergent\":%s,\"skeleton\":",
           cluster_id, mcount, avg_sim, total_loc, skel_loc, savings_loc,
           hole_count, varied_lines, total_lines,
           high_divergence ? "true" : "false");
    json_print_escaped(skeleton);
    printf(",\"instances\":[");
    for (i = 0; i < mcount; i++) {
      const unit_rec_t *u = &c->units[members[i]];
      if (i > 0) {
        putchar(',');
      }
      printf("{\"file\":");
      json_print_escaped(u->file);
      printf(",\"name\":");
      json_print_escaped(u->name);
      printf(",\"kind\":");
      json_print_escaped(u->kind);
      printf(",\"start_line\":%d,\"end_line\":%d,\"params\":{", u->start_line,
             u->end_line);
      for (j = 0; j < hole_count; j++) {
        if (j > 0) {
          putchar(',');
        }
        printf("\"$%d\":", j + 1);
        json_print_escaped(holes[j].vals[i]);
      }
      printf("}}");
    }
    printf("]}\n");
  } else {
    if (cluster_id > 0) {
      printf("# Refactor Dossier: Cluster #%d\n", cluster_id);
    } else {
      printf("# Refactor Dossier\n");
    }
    printf("- Members: %d | Avg similarity: %.3f | Parameters: %d\n", mcount,
           avg_sim, hole_count);
    printf(
        "- LOC: %d total -> ~%d shared skeleton + %d calls (~%d LOC saved)\n\n",
        total_loc, skel_loc, mcount, savings_loc);
    if (high_divergence) {
      printf("> Warning: high structural divergence (%d/%d lines vary, %d "
             "params); consider diffing instances directly.\n\n",
             varied_lines, total_lines, hole_count);
    }
    printf("## Shared Skeleton\n```\n%s\n```\n\n", skeleton);
    printf("## Parameter Table\n");
    printf("| Instance | Symbol |");
    int show_holes = hole_count < 12 ? hole_count : 12;
    for (j = 0; j < show_holes; j++) {
      printf(" $%d |", j + 1);
    }
    putchar('\n');
    printf("|---|---|");
    for (j = 0; j < show_holes; j++) {
      printf("---|");
    }
    putchar('\n');
    for (i = 0; i < mcount; i++) {
      const unit_rec_t *u = &c->units[members[i]];
      printf("| %s:%d-%d | %s |", u->file, u->start_line, u->end_line, u->name);
      for (j = 0; j < show_holes; j++) {
        printf(" `%s` |", holes[j].vals[i]);
      }
      putchar('\n');
    }
    if (hole_count > show_holes) {
      printf(
          "\n(%d additional parameters omitted; pass --json for full table)\n",
          hole_count - show_holes);
    }
  }
  rc = 0;

cleanup:
  free(skeleton);
  free(gap_before);
  free(member_inserted);
  free(prev_mj);
  free(tok_hole);
  if (holes) {
    for (i = 0; i < hole_count; i++) {
      if (holes[i].vals) {
        for (j = 0; j < mcount; j++) {
          free(holes[i].vals[j]);
        }
        free(holes[i].vals);
      }
    }
    free(holes);
  }
  if (maps) {
    for (i = 0; i < mcount; i++) {
      free(maps[i]);
    }
    free(maps);
  }
  for (i = 0; i < mcount; i++) {
    sketch_seq_free(&seqs[i]);
  }
  free(seqs);
  return rc;
}

static int cmd_sketch(const corpus_t *c, const cli_opts_t *opts,
                      char *const *specs, int spec_count) {
  if (spec_count <= 0) {
    fprintf(stderr, "usage: vub_code sketch <cluster-id | file:line ...>\n");
    return 1;
  }
  /* numeric single arg selects a cluster from build_clusters */
  if (spec_count == 1 && !strchr(specs[0], ':')) {
    int cid = atoi(specs[0]);
    cluster_t *clusters = NULL;
    int count = 0;
    if (build_clusters(c, opts, &clusters, &count) != 0) {
      return 1;
    }
    if (cid < 1 || cid > count) {
      fprintf(stderr, "cluster #%d out of range (1..%d)\n", cid, count);
      clusters_free(clusters, count);
      return 1;
    }
    int rc = emit_sketch_dossier(c, opts, clusters[cid - 1].members,
                                 clusters[cid - 1].count, cid);
    clusters_free(clusters, count);
    return rc;
  }
  int *members = malloc((size_t)spec_count * sizeof(*members));
  if (!members) {
    return 1;
  }
  int mcount = 0;
  int i;
  for (i = 0; i < spec_count; i++) {
    char file[PATH_MAX];
    int sl = 0, el = 0;
    if (!parse_file_line_spec(specs[i], file, sizeof(file), &sl, &el)) {
      fprintf(stderr, "invalid target '%s'\n", specs[i]);
      free(members);
      return 1;
    }
    int ui = find_unit_at(c, file, sl, el);
    if (ui < 0) {
      fprintf(stderr, "no indexed unit at %s:%d\n", file, sl);
      free(members);
      return 1;
    }
    members[mcount++] = ui;
  }
  int rc = emit_sketch_dossier(c, opts, members, mcount, 0);
  free(members);
  return rc;
}

/* resolve git repository root for canonical diff path matching */
static int git_repo_root(char *out, size_t out_size) {
  int pfd[2];
  if (pipe2(pfd, O_CLOEXEC) < 0) {
    return -1;
  }
  pid_t pid = fork();
  if (pid < 0) {
    close(pfd[0]);
    close(pfd[1]);
    return -1;
  }
  if (pid == 0) {
    close(pfd[0]);
    dup2(pfd[1], STDOUT_FILENO);
    close(pfd[1]);
    int dn = open("/dev/null", O_WRONLY | O_CLOEXEC);
    if (dn >= 0) {
      dup2(dn, STDERR_FILENO);
      close(dn);
    }
    char *argv[] = {"git", "rev-parse", "--show-toplevel", NULL};
    execvp(argv[0], argv);
    _exit(127);
  }
  close(pfd[1]);
  FILE *f = fdopen(pfd[0], "r");
  if (!f) {
    close(pfd[0]);
    while (waitpid(pid, NULL, 0) < 0 && errno == EINTR) {
    }
    return -1;
  }
  char buf[PATH_MAX] = {0};
  int got = fgets(buf, sizeof(buf), f) != NULL;
  int read_err = ferror(f);
  fclose(f);
  int status = 0;
  pid_t wrc;
  while ((wrc = waitpid(pid, &status, 0)) < 0 && errno == EINTR) {
  }
  if (!got || read_err || wrc < 0 || !WIFEXITED(status) ||
      WEXITSTATUS(status) != 0) {
    return -1;
  }
  size_t n = strlen(buf);
  while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r')) {
    buf[--n] = '\0';
  }
  if (n == 0) {
    return -1;
  }
  char resolved[PATH_MAX];
  const char *root = realpath(buf, resolved) ? resolved : buf;
  int wn = snprintf(out, out_size, "%s", root);
  return (wn > 0 && (size_t)wn < out_size) ? 0 : -1;
}

/* decode a git diff "+++ ..." header into a repo-relative path */
static int decode_git_diff_path(const char *line, char *out, size_t out_size) {
  if (strncmp(line, "+++ ", 4) != 0 ||
      strncmp(line, "+++ /dev/null", 13) == 0) {
    return 0;
  }
  const char *p = line + 4;
  char raw[PATH_MAX];
  size_t rlen = 0;
  if (*p == '"') {
    p++;
    while (*p && *p != '"' && *p != '\n' && *p != '\r') {
      unsigned char ch = (unsigned char)*p++;
      if (ch == '\\' && *p) {
        unsigned char e = (unsigned char)*p++;
        if (e == 'a') {
          ch = '\a';
        } else if (e == 'b') {
          ch = '\b';
        } else if (e == 'f') {
          ch = '\f';
        } else if (e == 'n') {
          ch = '\n';
        } else if (e == 'r') {
          ch = '\r';
        } else if (e == 't') {
          ch = '\t';
        } else if (e == 'v') {
          ch = '\v';
        } else if (e >= '0' && e <= '7' && p[0] >= '0' && p[0] <= '7' &&
                   p[1] >= '0' && p[1] <= '7') {
          ch = (unsigned char)(((e - '0') << 6) | ((p[0] - '0') << 3) |
                               (p[1] - '0'));
          p += 2;
        } else {
          ch = e;
        }
      }
      if (rlen + 1 >= sizeof(raw)) {
        return 0;
      }
      raw[rlen++] = (char)ch;
    }
    if (*p != '"') {
      return 0;
    }
    raw[rlen] = '\0';
  } else {
    size_t n = strlen(p);
    while (n > 0 && (p[n - 1] == '\n' || p[n - 1] == '\r')) {
      n--;
    }
    if (n > 0 && p[n - 1] == '\t') {
      n--;
    }
    if (n >= sizeof(raw)) {
      return 0;
    }
    memcpy(raw, p, n);
    raw[n] = '\0';
    rlen = n;
  }
  if (rlen < 3 || raw[0] != 'b' || raw[1] != '/') {
    return 0;
  }
  int wn = snprintf(out, out_size, "%s", raw + 2);
  return wn > 0 && (size_t)wn < out_size;
}

typedef struct {
  int qu;
  int ub;
  float score;
} diff_hit_t;

static int compare_diff_hit_desc(const void *left, const void *right) {
  const diff_hit_t *a = (const diff_hit_t *)left;
  const diff_hit_t *b = (const diff_hit_t *)right;
  if (b->score != a->score) {
    return b->score > a->score ? 1 : -1;
  }
  return a->ub - b->ub;
}

/* subcommand: diff-check (PR duplicate & bug-fix propagation radar) */
static int cmd_diff_check(const corpus_t *c, const cli_opts_t *opts,
                          const char *git_ref) {
  char repo_root[PATH_MAX] = {0};
  if (git_repo_root(repo_root, sizeof(repo_root)) != 0) {
    fprintf(stderr, "git rev-parse --show-toplevel failed\n");
    return 1;
  }
  int pfd[2];
  if (pipe2(pfd, O_CLOEXEC) < 0) {
    return 1;
  }
  pid_t pid = fork();
  if (pid < 0) {
    close(pfd[0]);
    close(pfd[1]);
    return 1;
  }
  if (pid == 0) {
    close(pfd[0]);
    dup2(pfd[1], STDOUT_FILENO);
    close(pfd[1]);
    int dn = open("/dev/null", O_WRONLY | O_CLOEXEC);
    if (dn >= 0) {
      dup2(dn, STDERR_FILENO);
      close(dn);
    }
    if (git_ref && git_ref[0]) {
      char *argv[] = {"git",
                      "-c",
                      "core.quotepath=false",
                      "-c",
                      "diff.noprefix=false",
                      "-c",
                      "diff.mnemonicPrefix=false",
                      "-c",
                      "diff.relative=false",
                      "diff",
                      "--color=never",
                      "--no-relative",
                      "--no-textconv",
                      "--no-ext-diff",
                      "-U0",
                      (char *)git_ref,
                      NULL};
      execvp(argv[0], argv);
    } else {
      char *argv[] = {"git",
                      "-c",
                      "core.quotepath=false",
                      "-c",
                      "diff.noprefix=false",
                      "-c",
                      "diff.mnemonicPrefix=false",
                      "-c",
                      "diff.relative=false",
                      "diff",
                      "--color=never",
                      "--no-relative",
                      "--no-textconv",
                      "--no-ext-diff",
                      "-U0",
                      NULL};
      execvp(argv[0], argv);
    }
    _exit(127);
  }
  close(pfd[1]);
  FILE *f = fdopen(pfd[0], "r");
  if (!f) {
    close(pfd[0]);
    waitpid(pid, NULL, 0);
    return 1;
  }

  int *touched =
      calloc((size_t)(c->unit_count > 0 ? c->unit_count : 1), sizeof(*touched));
  char **unit_real = calloc((size_t)(c->unit_count > 0 ? c->unit_count : 1),
                            sizeof(*unit_real));
  if (!touched || !unit_real) {
    free(touched);
    free(unit_real);
    fclose(f);
    while (waitpid(pid, NULL, 0) < 0 && errno == EINTR) {
    }
    return 1;
  }
  int ui;
  for (ui = 0; ui < c->unit_count; ui++) {
    if (ui > 0 && strcmp(c->units[ui].file, c->units[ui - 1].file) == 0) {
      unit_real[ui] = xstrdup(unit_real[ui - 1]);
    } else {
      char resolved[PATH_MAX];
      unit_real[ui] = xstrdup(
          realpath(c->units[ui].file, resolved) ? resolved : c->units[ui].file);
    }
  }
  char cur_file[PATH_MAX] = {0};
  int in_header = 0;
  char *line = NULL;
  size_t line_cap = 0;
  ssize_t nread;
  int read_err = 0;
  while (1) {
    errno = 0;
    nread = getline(&line, &line_cap, f);
    if (nread < 0) {
      if (!feof(f) || ferror(f)) {
        read_err = 1;
      }
      break;
    }
    if (strncmp(line, "diff --git ", 11) == 0) {
      in_header = 1;
      cur_file[0] = '\0';
    } else if (in_header && strncmp(line, "+++ ", 4) == 0) {
      in_header = 0;
      char rel[PATH_MAX];
      if (decode_git_diff_path(line, rel, sizeof(rel))) {
        char joined[PATH_MAX];
        int jn = snprintf(joined, sizeof(joined), "%s/%s", repo_root, rel);
        if (jn > 0 && (size_t)jn < sizeof(joined)) {
          char resolved[PATH_MAX];
          const char *canon = realpath(joined, resolved) ? resolved : joined;
          snprintf(cur_file, sizeof(cur_file), "%s", canon);
        } else {
          cur_file[0] = '\0';
        }
      } else {
        cur_file[0] = '\0';
      }
    } else if (cur_file[0] && strncmp(line, "@@ ", 3) == 0) {
      in_header = 0;
      const char *plus = strchr(line, '+');
      if (plus) {
        int sl = 0, cnt = 1;
        if (sscanf(plus + 1, "%d,%d", &sl, &cnt) >= 1 && sl > 0) {
          int el = cnt > 0 ? sl + cnt - 1 : sl;
          for (ui = 0; ui < c->unit_count; ui++) {
            const unit_rec_t *u = &c->units[ui];
            if (unit_real[ui] && strcmp(unit_real[ui], cur_file) == 0 &&
                u->start_line <= el && sl <= u->end_line) {
              touched[ui] = 1;
            }
          }
        }
      }
    }
  }
  free(line);
  for (ui = 0; ui < c->unit_count; ui++) {
    free(unit_real[ui]);
  }
  free(unit_real);
  if (ferror(f)) {
    read_err = 1;
  }
  fclose(f);
  int status = 0;
  pid_t wrc;
  while ((wrc = waitpid(pid, &status, 0)) < 0 && errno == EINTR) {
  }
  if (read_err || wrc < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    fprintf(stderr, "git diff failed%s%s\n", git_ref ? " for ref " : "",
            git_ref ? git_ref : "");
    free(touched);
    return 1;
  }

  int base_k = opts->top_n * 3 + 8;
  int min_k = opts->fail_on_score > 0.0f ? 64 : 32;
  if (base_k < min_k) {
    base_k = min_k;
  }
  if (base_k > c->unit_count) {
    base_k = c->unit_count;
  }
  int res_cap = base_k > 0 ? base_k : 1;
  vub_query_result_t *res = calloc((size_t)res_cap, sizeof(*res));
  int hit_cap = 64, hit_count = 0;
  diff_hit_t *hits = malloc((size_t)hit_cap * sizeof(*hits));
  if (!res || !hits) {
    free(res);
    free(hits);
    free(touched);
    return 1;
  }
  int uf_floor = c->dimension / 2;
  if (uf_floor > 24) {
    uf_floor = 24;
  }
  int i, j;
  for (i = 0; i < c->unit_count; i++) {
    if (!touched[i] || !unit_allowed(&c->units[i], opts) ||
        unit_active_lines(&c->units[i]) < opts->min_lines) {
      continue;
    }
    const unit_rec_t *qu = &c->units[i];
    int found = source_candidates(c, opts, qu, base_k, &res, &res_cap);
    if (found < 0) {
      free(res);
      free(hits);
      free(touched);
      return 1;
    }
    for (j = 0; j < found; j++) {
      if (source_score_bound(opts, res[j].score) < opts->min_score) {
        break;
      }
      int bi = result_unit_index(&res[j]);
      if (bi < 0 || bi >= c->unit_count || units_overlap(qu, &c->units[bi])) {
        continue;
      }
      const unit_rec_t *ub = &c->units[bi];
      if (!unit_allowed(ub, opts) ||
          (strcmp(qu->kind, "fn") == 0) != (strcmp(ub->kind, "fn") == 0) ||
          unit_active_lines(ub) < opts->min_lines) {
        continue;
      }
      int la = unit_active_lines(qu), lb = unit_active_lines(ub);
      int lo = la < lb ? la : lb;
      int hi = la > lb ? la : lb;
      if (hi * 2 > lo * 3 + 6) {
        continue;
      }
      /* dampen trivial low-diversity assignment/wrapper stubs */
      int min_uf = qu->unique_features < ub->unique_features
                       ? qu->unique_features
                       : ub->unique_features;
      float dampen = (uf_floor >= 2 && min_uf < uf_floor)
                         ? ((float)min_uf / (float)uf_floor)
                         : 1.0f;
      if (source_score_bound(opts, res[j].score) * dampen < opts->min_score) {
        continue;
      }
      float eff_score =
          verify_source_pair(c, opts, qu, ub, res[j].score) * dampen;
      if (eff_score < opts->min_score) {
        continue;
      }
      if (hit_count == hit_cap) {
        int ncap = hit_cap * 2;
        diff_hit_t *nh = realloc(hits, (size_t)ncap * sizeof(*nh));
        if (!nh) {
          vub_query_results_free(res, found);
          free(res);
          free(hits);
          free(touched);
          return 1;
        }
        hits = nh;
        hit_cap = ncap;
      }
      hits[hit_count++] = (diff_hit_t){.qu = i, .ub = bi, .score = eff_score};
    }
    vub_query_results_free(res, found);
  }
  free(res);

  /* suppress nested block/loop echoes when an enclosing diff pair matched */
  if (hit_count > 1) {
    uint8_t *drop = calloc((size_t)hit_count, 1);
    if (drop) {
      int a, b;
      for (a = 0; a < hit_count; a++) {
        const unit_rec_t *qa = &c->units[hits[a].qu];
        const unit_rec_t *ua = &c->units[hits[a].ub];
        int a_span = unit_span_size(qa) + unit_span_size(ua);
        for (b = 0; b < hit_count; b++) {
          if (a == b) {
            continue;
          }
          if (opts->fail_on_score > 0.0f &&
              hits[a].score >= opts->fail_on_score &&
              hits[b].score < opts->fail_on_score) {
            continue;
          }
          const unit_rec_t *qb = &c->units[hits[b].qu];
          const unit_rec_t *ub = &c->units[hits[b].ub];
          if (unit_contains(qb, qa) && unit_contains(ub, ua)) {
            int b_span = unit_span_size(qb) + unit_span_size(ub);
            if (b_span > a_span ||
                (b_span == a_span && strcmp(qb->kind, "fn") == 0 &&
                 strcmp(qa->kind, "fn") != 0)) {
              drop[a] = 1;
              break;
            }
          }
        }
      }
      int dst = 0;
      for (a = 0; a < hit_count; a++) {
        if (!drop[a]) {
          hits[dst++] = hits[a];
        }
      }
      hit_count = dst;
      free(drop);
    }
  }

  int exceeded = 0;
  int sarif_n = 0;
  if (opts->sarif_out) {
    sarif_begin();
  } else if (opts->json_out) {
    putchar('[');
  }
  int emitted_groups = 0;
  for (i = 0; i < hit_count;) {
    int qi = hits[i].qu;
    const unit_rec_t *qu = &c->units[qi];
    int group_end = i;
    while (group_end < hit_count && hits[group_end].qu == qi) {
      group_end++;
    }
    if (group_end - i > 1) {
      qsort(hits + i, (size_t)(group_end - i), sizeof(*hits),
            compare_diff_hit_desc);
    }
    if (opts->fail_on_score > 0.0f) {
      for (j = i; j < group_end; j++) {
        if (hits[j].score >= opts->fail_on_score) {
          exceeded = 1;
          break;
        }
      }
    }
    int shown = 0;
    for (j = i; j < group_end && shown < opts->top_n; j++) {
      const unit_rec_t *ub = &c->units[hits[j].ub];
      float sc = hits[j].score;
      const char *tag = sc >= 0.85f ? "duplicate" : "sibling";
      if (opts->fail_on_score > 0.0f && sc >= opts->fail_on_score) {
        exceeded = 1;
      }
      if (opts->sarif_out) {
        char msg[512];
        char rel[256];
        char rid[64];
        snprintf(rid, sizeof(rid), "vub/diff-%s", tag);
        snprintf(msg, sizeof(msg),
                 "changed %s (%s) is a %s of %s:%d-%d (%s, score=%.3f)",
                 qu->name, qu->kind, tag, ub->file, ub->start_line,
                 ub->end_line, ub->name, sc);
        snprintf(rel, sizeof(rel), "existing %s %s", ub->kind, ub->name);
        const char *lvl =
            (opts->fail_on_score > 0.0f && sc >= opts->fail_on_score)
                ? "error"
                : "warning";
        sarif_emit_result(&sarif_n, rid, lvl, msg, qu->file, qu->start_line,
                          qu->end_line, ub->file, ub->start_line, ub->end_line,
                          rel);
        shown++;
        continue;
      }
      if (shown == 0) {
        if (opts->json_out) {
          if (emitted_groups > 0) {
            putchar(',');
          }
          printf("{\"changed\":{\"file\":");
          json_print_escaped(qu->file);
          printf(",\"name\":");
          json_print_escaped(qu->name);
          printf(",\"start_line\":%d,\"end_line\":%d},\"related\":[",
                 qu->start_line, qu->end_line);
        } else {
          printf("CHANGED %s:%d-%d (%s %s)\n", qu->file, qu->start_line,
                 qu->end_line, qu->kind, qu->name);
        }
        emitted_groups++;
      }
      if (opts->json_out) {
        if (shown > 0) {
          putchar(',');
        }
        printf("{\"relation\":");
        json_print_escaped(tag);
        printf(",\"score\":%.4f,\"file\":", sc);
        json_print_escaped(ub->file);
        printf(",\"name\":");
        json_print_escaped(ub->name);
        printf(",\"start_line\":%d,\"end_line\":%d}", ub->start_line,
               ub->end_line);
      } else {
        printf("  [%-9s] score=%.3f  %s:%d-%d  (%s %s)\n", tag, sc, ub->file,
               ub->start_line, ub->end_line, ub->kind, ub->name);
      }
      shown++;
    }
    if (shown > 0 && opts->json_out && !opts->sarif_out) {
      printf("]}");
    }
    i = group_end;
  }
  if (opts->sarif_out) {
    sarif_end();
  } else if (opts->json_out) {
    printf("]\n");
  } else if (emitted_groups == 0) {
    printf("(no related duplicates or siblings found for changed code)\n");
  }
  free(hits);
  free(touched);
  return exceeded ? 2 : 0;
}

/* binary and LLVM IR semantic clone commands */
static int is_elf_or_archive(const char *path) {
  FILE *f = fopen(path, "rb");
  if (!f) {
    return 0;
  }
  unsigned char hdr[8] = {0};
  size_t n = fread(hdr, 1, sizeof(hdr), f);
  fclose(f);
  if (n >= 4 && hdr[0] == 0x7f && hdr[1] == 'E' && hdr[2] == 'L' &&
      hdr[3] == 'F') {
    return 1;
  }
  if (n >= 8 &&
      (memcmp(hdr, "!<arch>\n", 8) == 0 || memcmp(hdr, "!<thin>\n", 8) == 0)) {
    return 1;
  }
  return 0;
}

static void walk_binary_dir(const char *dir_path, path_list_t *out) {
  DIR *d = opendir(dir_path);
  if (!d) {
    return;
  }
  struct dirent *ent;
  while ((ent = readdir(d)) != NULL) {
    if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) {
      continue;
    }
    char full[PATH_MAX];
    if (strcmp(dir_path, ".") == 0) {
      snprintf(full, sizeof(full), "%s", ent->d_name);
    } else {
      snprintf(full, sizeof(full), "%s/%s", dir_path, ent->d_name);
    }
    const char *rel = strncmp(full, "./", 2) == 0 ? full + 2 : full;
    if (strcmp(ent->d_name, ".git") == 0 ||
        strcmp(ent->d_name, "vecprjs") == 0 ||
        strcmp(ent->d_name, "node_modules") == 0) {
      continue;
    }
    struct stat st;
    if (lstat(full, &st) != 0) {
      continue;
    }
    if (S_ISDIR(st.st_mode)) {
      walk_binary_dir(full, out);
    } else if (S_ISREG(st.st_mode) &&
               (has_ext(full, ".o") || has_ext(full, ".so") ||
                has_ext(full, ".rlib") || has_ext(full, ".a"))) {
      path_list_push(out, rel);
    }
  }
  closedir(d);
}

static int corpus_build_binary(corpus_t *c, const cli_opts_t *opts,
                               char *const *paths, int path_count) {
  memset(c, 0, sizeof(*c));
  c->dimension = opts->dimension;
  c->mode = MODE_AUTO;
  c->min_nodes = opts->min_nodes;

  path_list_t pl = {0};
  if (path_count <= 0) {
    walk_binary_dir(".", &pl);
  } else {
    int p;
    for (p = 0; p < path_count; p++) {
      struct stat st;
      if (stat(paths[p], &st) != 0) {
        continue;
      }
      if (S_ISDIR(st.st_mode)) {
        walk_binary_dir(paths[p], &pl);
      } else if (S_ISREG(st.st_mode)) {
        const char *rel =
            strncmp(paths[p], "./", 2) == 0 ? paths[p] + 2 : paths[p];
        path_list_push(&pl, rel);
      }
    }
  }
  filter_excluded_paths(&pl, opts);
  if (pl.count > 1) {
    qsort(pl.paths, (size_t)pl.count, sizeof(*pl.paths), compare_str_ptr);
  }

  compile_db_t cc_db = {0};
  if (opts->cc_path) {
    compile_db_load(&cc_db, opts->cc_path);
  } else {
    compile_db_load(&cc_db, "compile_commands.json");
  }

  int max_units = 4096;
  vex_code_unit_t *tmp = calloc((size_t)max_units, sizeof(*tmp));
  if (!tmp) {
    compile_db_free(&cc_db);
    path_list_free(&pl);
    return -1;
  }

  int i, u;
  int stale_objs = 0;
  for (i = 0; i < pl.count; i++) {
    const char *fp = pl.paths[i];
    int is_source = is_c_cpp_file(fp);
    int is_object = !is_source && is_elf_or_archive(fp);
    int n;
  retry_binary:
    n = -1;
    if (is_source) {
      const cc_entry_t *cc = compile_db_find(&cc_db, fp);
      if (cc && cc->flag_count > 0) {
        char abs_src[PATH_MAX];
        const char *clang_path = fp;
        int use_wd = (cc->dir && cc->dir[0] == '/');
        if (use_wd) {
          if (realpath(fp, abs_src)) {
            clang_path = abs_src;
          } else if (fp[0] != '/') {
            char cwd[PATH_MAX];
            if (getcwd(cwd, sizeof(cwd))) {
              int wn = snprintf(abs_src, sizeof(abs_src), "%s/%s", cwd, fp);
              if (wn > 0 && (size_t)wn < sizeof(abs_src)) {
                clang_path = abs_src;
              } else {
                use_wd = 0;
              }
            } else {
              use_wd = 0;
            }
          }
        }
        if (use_wd) {
          const char **all_flags =
              malloc((size_t)(cc->flag_count + 2) * sizeof(*all_flags));
          if (all_flags) {
            int fc = 0, fi;
            all_flags[fc++] = "-working-directory";
            all_flags[fc++] = cc->dir;
            for (fi = 0; fi < cc->flag_count; fi++) {
              all_flags[fc++] = cc->flags[fi];
            }
            n = vex_extract_llvm_units(clang_path, all_flags, fc, c->dimension,
                                       c->min_nodes, tmp, max_units);
            free(all_flags);
          } else {
            n = vex_extract_llvm_units(fp, (const char *const *)cc->flags,
                                       cc->flag_count, c->dimension,
                                       c->min_nodes, tmp, max_units);
          }
        } else {
          n = vex_extract_llvm_units(fp, (const char *const *)cc->flags,
                                     cc->flag_count, c->dimension, c->min_nodes,
                                     tmp, max_units);
        }
      } else {
        const char *flags[8];
        char dirs[6][PATH_MAX + 3];
        int fc = fallback_clang_flags(fp, flags, dirs);
        n = vex_extract_llvm_units(fp, flags, fc, c->dimension, c->min_nodes,
                                   tmp, max_units);
      }
    } else if (is_object) {
      n = vex_extract_object_units(fp, c->dimension, c->min_nodes, tmp,
                                   max_units);
      if (n > 0 && n < max_units) {
        int obj_stale = 0;
        for (u = 0; u < n; u++) {
          if (tmp[u].source_stale) {
            obj_stale = 1;
            break;
          }
        }
        if (obj_stale) {
          stale_objs++;
        }
      }
    }
    if (n == max_units) {
      vex_code_units_free(tmp, n);
      free(tmp);
      tmp = NULL;
      if (max_units <= INT_MAX / 2) {
        max_units *= 2;
        tmp = calloc((size_t)max_units, sizeof(*tmp));
      }
      if (!tmp) {
        compile_db_free(&cc_db);
        path_list_free(&pl);
        corpus_free(c);
        return -1;
      }
      goto retry_binary;
    }
    int explicit_failure = 0;
    if (n == -1 && (is_source || is_object)) {
      int p;
      for (p = 0; p < path_count; p++) {
        const char *arg =
            strncmp(paths[p], "./", 2) == 0 ? paths[p] + 2 : paths[p];
        if (strcmp(arg, fp) == 0) {
          fprintf(stderr, "cannot extract binary units from '%s'\n", fp);
          explicit_failure = 1;
          break;
        }
      }
    }
    if (n < -1 || explicit_failure ||
        (n > 0 &&
         corpus_add_file(c, fp, 0, 0, 0, is_source ? 1 : 2, NULL, 0) < 0)) {
      vex_code_units_free(tmp, n);
      free(tmp);
      compile_db_free(&cc_db);
      path_list_free(&pl);
      corpus_free(c);
      return -1;
    }
    if (n <= 0) {
      continue;
    }
    for (u = 0; u < n; u++) {
      unit_rec_t rec;
      memset(&rec, 0, sizeof(rec));
      rec.file = xstrdup(fp);
      rec.source_file = tmp[u].source_file;
      snprintf(rec.name, sizeof(rec.name), "%s", tmp[u].name);
      snprintf(rec.kind, sizeof(rec.kind), "%s", tmp[u].kind);
      rec.start_line = tmp[u].start_line;
      rec.end_line = tmp[u].end_line;
      rec.start_offset = tmp[u].start_offset;
      rec.end_offset = tmp[u].end_offset;
      rec.node_count = tmp[u].node_count;
      rec.unique_features = tmp[u].unique_features;
      rec.sym_hash = tmp[u].sym_hash;
      rec.seq_count = tmp[u].seq_count;
      rec.seq_hashes = tmp[u].seq_hashes;
      rec.seq_lines = tmp[u].seq_lines;
      rec.raw_vec = tmp[u].vector;
      tmp[u].source_file = NULL;
      tmp[u].vector = NULL;
      tmp[u].seq_hashes = NULL;
      tmp[u].seq_lines = NULL;
      if (!rec.file || corpus_add_unit(c, &rec) != 0) {
        unit_rec_free(&rec);
        vex_code_units_free(tmp + u + 1, n - u - 1);
        free(tmp);
        compile_db_free(&cc_db);
        path_list_free(&pl);
        corpus_free(c);
        return -1;
      }
    }
  }
  free(tmp);
  if (stale_objs > 0) {
    fprintf(stderr,
            "warning: %d object file(s) are older than their source files "
            "(rebuild to refresh)\n",
            stale_objs);
  }
  compile_db_free(&cc_db);
  path_list_free(&pl);
  if (corpus_finalize_indexes(c, opts) != 0) {
    corpus_free(c);
    return -1;
  }
  return 0;
}

static int unit_same_dwarf_origin(const unit_rec_t *ua, const unit_rec_t *ub) {
  if (!ua->source_file || !ub->source_file || ua->start_line <= 0 ||
      ua->start_line != ub->start_line ||
      strcmp(ua->source_file, ub->source_file) != 0) {
    return 0;
  }
  if (ua->sym_hash != 0 && ub->sym_hash != 0) {
    return ua->sym_hash == ub->sym_hash;
  }
  return strcmp(ua->name, ub->name) == 0;
}

static int cmd_bin_dupes(const corpus_t *c, const cli_opts_t *opts) {
  int base_k = 16;
  if (base_k > c->unit_count) {
    base_k = c->unit_count;
  }
  if (base_k <= 1) {
    if (opts->sarif_out) {
      sarif_begin();
      sarif_end();
    } else if (opts->json_out) {
      printf("[]\n");
    } else {
      printf("(fewer than 2 binary/IR functions >= %d instructions)\n",
             opts->min_nodes);
    }
    return 0;
  }
  int res_cap = base_k;
  vub_query_result_t *res = calloc((size_t)res_cap, sizeof(*res));
  int cap = 128, count = 0;
  dupe_pair_t *pairs = malloc((size_t)cap * sizeof(*pairs));
  if (!res || !pairs) {
    free(res);
    free(pairs);
    return 1;
  }
  int i, j;
  for (i = 0; i < c->unit_count; i++) {
    const unit_rec_t *ua = &c->units[i];
    if (!unit_allowed(ua, opts)) {
      continue;
    }
    int cur_k = base_k;
    int found = 0;
    for (;;) {
      if (cur_k > res_cap) {
        vub_query_result_t *nr = calloc((size_t)cur_k, sizeof(*nr));
        if (!nr) {
          free(res);
          free(pairs);
          return 1;
        }
        free(res);
        res = nr;
        res_cap = cur_k;
      }
      found = query_unit_neighbors(c, ua->norm_vec, NULL, cur_k, res);
      int seen_origins[16];
      int distinct_seen = 0;
      for (j = 0; j < found && distinct_seen < base_k; j++) {
        int bi = result_unit_index(&res[j]);
        if (bi < 0 || bi >= c->unit_count || bi == i) {
          continue;
        }
        const unit_rec_t *ub = &c->units[bi];
        if (!unit_allowed(ub, opts) || unit_same_dwarf_origin(ua, ub)) {
          continue;
        }
        int dup_origin = 0;
        int s;
        for (s = 0; s < distinct_seen; s++) {
          if (unit_same_dwarf_origin(&c->units[seen_origins[s]], ub)) {
            dup_origin = 1;
            break;
          }
        }
        if (!dup_origin) {
          seen_origins[distinct_seen++] = bi;
        }
      }
      if (distinct_seen >= base_k || found < cur_k || cur_k >= c->unit_count) {
        break;
      }
      vub_query_results_free(res, found);
      cur_k = cur_k * 2;
      if (cur_k > c->unit_count) {
        cur_k = c->unit_count;
      }
    }
    for (j = 0; j < found; j++) {
      int bi = result_unit_index(&res[j]);
      if (bi <= i || bi >= c->unit_count || res[j].score < opts->min_score) {
        continue;
      }
      const unit_rec_t *ub = &c->units[bi];
      /* filter tests and identical DWARF origins (.pic.o and shared headers) */
      if (!unit_allowed(ub, opts) || unit_same_dwarf_origin(ua, ub)) {
        continue;
      }
      int na = ua->node_count, nb = ub->node_count;
      int lo = na < nb ? na : nb;
      int hi = na > nb ? na : nb;
      if (hi * 2 > lo * 3 + 10) {
        continue;
      }
      int ba = ua->end_offset - ua->start_offset;
      int bb = ub->end_offset - ub->start_offset;
      int savings = (ba > 0 && bb > 0) ? (ba < bb ? ba : bb) : lo;
      int same_file = (ua->file && ub->file && strcmp(ua->file, ub->file) == 0);
      if (count == cap) {
        cap *= 2;
        dupe_pair_t *np = realloc(pairs, (size_t)cap * sizeof(*np));
        if (!np) {
          vub_query_results_free(res, found);
          free(res);
          free(pairs);
          return 1;
        }
        pairs = np;
      }
      pairs[count++] = (dupe_pair_t){
          .a = i,
          .b = bi,
          .score = res[j].score,
          .est_savings = savings,
          .rank_score = same_file ? ((float)savings * 1.15f) : (float)savings};
    }
    vub_query_results_free(res, found);
  }
  free(res);
  if (count > 1) {
    qsort(pairs, (size_t)count, sizeof(*pairs), compare_dupe_desc);
  }

  int limit = count < opts->top_n ? count : opts->top_n;
  int exceeded = 0;
  int sarif_n = 0;
  if (opts->fail_on_score > 0.0f) {
    for (i = 0; i < count; i++) {
      if (pairs[i].score >= opts->fail_on_score) {
        exceeded = 1;
        break;
      }
    }
  }
  if (opts->sarif_out) {
    sarif_begin();
  } else if (opts->json_out) {
    putchar('[');
  }
  for (i = 0; i < limit; i++) {
    const unit_rec_t *ua = &c->units[pairs[i].a];
    const unit_rec_t *ub = &c->units[pairs[i].b];
    int ba = ua->end_offset - ua->start_offset;
    int bb = ub->end_offset - ub->start_offset;
    int has_bytes = ba > 0 && bb > 0;
    if (opts->sarif_out) {
      char msg[512];
      char rel[256];
      snprintf(msg, sizeof(msg),
               "compiled %s function '%s' (%d insns) matches '%s' in %s "
               "(score=%.3f)",
               ua->kind, ua->name, ua->node_count, ub->name, ub->file,
               pairs[i].score);
      snprintf(rel, sizeof(rel), "matching compiled symbol %s", ub->name);
      const char *lvl =
          (opts->fail_on_score > 0.0f && pairs[i].score >= opts->fail_on_score)
              ? "error"
              : "warning";
      const char *af =
          (ua->source_file && ua->start_line > 0) ? ua->source_file : ua->file;
      int al = (ua->source_file && ua->start_line > 0) ? ua->start_line : 1;
      const char *bf =
          (ub->source_file && ub->start_line > 0) ? ub->source_file : ub->file;
      int bl = (ub->source_file && ub->start_line > 0) ? ub->start_line : 1;
      sarif_emit_result(&sarif_n, "vub/bin-duplicate", lvl, msg, af, al, al, bf,
                        bl, bl, rel);
    } else if (opts->json_out) {
      if (i > 0) {
        putchar(',');
      }
      printf("{\"score\":%.4f,\"reclaimable_bytes\":%d,\"a\":{\"file\":",
             pairs[i].score, has_bytes ? (ba < bb ? ba : bb) : 0);
      json_print_escaped(ua->file);
      printf(",\"symbol\":");
      json_print_escaped(ua->name);
      printf(",\"kind\":");
      json_print_escaped(ua->kind);
      printf(",\"instructions\":%d,\"bytes\":%d", ua->node_count, ba);
      if (ua->source_file && ua->start_line > 0) {
        printf(",\"source_file\":");
        json_print_escaped(ua->source_file);
        printf(",\"source_line\":%d", ua->start_line);
      }
      printf("},\"b\":{\"file\":");
      json_print_escaped(ub->file);
      printf(",\"symbol\":");
      json_print_escaped(ub->name);
      printf(",\"kind\":");
      json_print_escaped(ub->kind);
      printf(",\"instructions\":%d,\"bytes\":%d", ub->node_count, bb);
      if (ub->source_file && ub->start_line > 0) {
        printf(",\"source_file\":");
        json_print_escaped(ub->source_file);
        printf(",\"source_line\":%d", ub->start_line);
      }
      printf("}}");
    } else {
      if (has_bytes) {
        printf("score=%.3f  savings~%d bytes\n", pairs[i].score,
               ba < bb ? ba : bb);
      } else {
        printf("score=%.3f  savings~%d insns\n", pairs[i].score,
               pairs[i].est_savings);
      }
      if (ua->source_file && ua->start_line > 0) {
        printf("  A: %s:%s  [%s:%d]  (%s, %d insns, %d bytes)\n", ua->file,
               ua->name, ua->source_file, ua->start_line, ua->kind,
               ua->node_count, ba);
      } else {
        printf("  A: %s:%s  (%s, %d insns, %d bytes)\n", ua->file, ua->name,
               ua->kind, ua->node_count, ba);
      }
      if (ub->source_file && ub->start_line > 0) {
        printf("  B: %s:%s  [%s:%d]  (%s, %d insns, %d bytes)\n", ub->file,
               ub->name, ub->source_file, ub->start_line, ub->kind,
               ub->node_count, bb);
      } else {
        printf("  B: %s:%s  (%s, %d insns, %d bytes)\n", ub->file, ub->name,
               ub->kind, ub->node_count, bb);
      }
    }
  }
  if (opts->sarif_out) {
    sarif_end();
  } else if (opts->json_out) {
    printf("]\n");
  } else if (limit == 0) {
    printf("(no binary/IR duplicate pairs >= %.2f with >= %d instructions)\n",
           opts->min_score, opts->min_nodes);
  }
  free(pairs);
  return exceeded ? 2 : 0;
}

static int cmd_bin_similar(const corpus_t *c, const cli_opts_t *opts,
                           const char *spec) {
  const char *target = strncmp(spec, "./", 2) == 0 ? spec + 2 : spec;
  int qi = -1;
  int i;
  for (i = 0; i < c->unit_count; i++) {
    const unit_rec_t *u = &c->units[i];
    size_t fl = strlen(u->file);
    if (strcmp(u->name, target) == 0 ||
        (strncmp(target, u->file, fl) == 0 && target[fl] == ':' &&
         strcmp(target + fl + 1, u->name) == 0)) {
      qi = i;
      break;
    }
  }
  if (qi < 0) {
    fprintf(stderr, "symbol '%s' not found in indexed binary/IR units\n", spec);
    return 1;
  }
  const unit_rec_t *qu = &c->units[qi];
  int fetch_k = opts->top_n + 8;
  if (fetch_k > c->unit_count) {
    fetch_k = c->unit_count;
  }
  vub_query_result_t *res =
      calloc((size_t)(fetch_k > 0 ? fetch_k : 1), sizeof(*res));
  if (!res) {
    return 1;
  }
  int found = query_unit_neighbors(c, qu->norm_vec, NULL, fetch_k, res);
  if (opts->json_out) {
    printf("{\"query\":{\"file\":");
    json_print_escaped(qu->file);
    printf(",\"symbol\":");
    json_print_escaped(qu->name);
    printf(",\"kind\":");
    json_print_escaped(qu->kind);
    printf(",\"instructions\":%d,\"bytes\":%d", qu->node_count,
           qu->end_offset - qu->start_offset);
    if (qu->source_file && qu->start_line > 0) {
      printf(",\"source_file\":");
      json_print_escaped(qu->source_file);
      printf(",\"source_line\":%d", qu->start_line);
    }
    printf("},\"matches\":[");
  } else if (qu->source_file && qu->start_line > 0) {
    printf("QUERY %s:%s [%s:%d] (%s, %d insns, %d bytes)\n", qu->file, qu->name,
           qu->source_file, qu->start_line, qu->kind, qu->node_count,
           qu->end_offset - qu->start_offset);
  } else {
    printf("QUERY %s:%s (%s, %d insns, %d bytes)\n", qu->file, qu->name,
           qu->kind, qu->node_count, qu->end_offset - qu->start_offset);
  }
  int emitted = 0;
  for (i = 0; i < found && emitted < opts->top_n; i++) {
    int ui = result_unit_index(&res[i]);
    if (ui < 0 || ui == qi || ui >= c->unit_count ||
        res[i].score < opts->min_score) {
      continue;
    }
    const unit_rec_t *u = &c->units[ui];
    if (!unit_allowed(u, opts)) {
      continue;
    }
    if (opts->json_out) {
      if (emitted > 0) {
        putchar(',');
      }
      printf("{\"file\":");
      json_print_escaped(u->file);
      printf(",\"symbol\":");
      json_print_escaped(u->name);
      printf(",\"kind\":");
      json_print_escaped(u->kind);
      printf(",\"instructions\":%d,\"bytes\":%d", u->node_count,
             u->end_offset - u->start_offset);
      if (u->source_file && u->start_line > 0) {
        printf(",\"source_file\":");
        json_print_escaped(u->source_file);
        printf(",\"source_line\":%d", u->start_line);
      }
      printf(",\"score\":%.4f}", res[i].score);
    } else if (u->source_file && u->start_line > 0) {
      printf("  %s:%s  [%s:%d]  score=%.3f  %s  insns=%-4d  bytes=%d\n",
             u->file, u->name, u->source_file, u->start_line, res[i].score,
             u->kind, u->node_count, u->end_offset - u->start_offset);
    } else {
      printf("  %s:%s  score=%.3f  %s  insns=%-4d  bytes=%d\n", u->file,
             u->name, res[i].score, u->kind, u->node_count,
             u->end_offset - u->start_offset);
    }
    emitted++;
  }
  if (opts->json_out) {
    printf("]}\n");
  } else if (emitted == 0) {
    printf("  (no matches >= %.2f)\n", opts->min_score);
  }
  vub_query_results_free(res, found);
  free(res);
  return 0;
}

/* subcommand: audit (example-driven bug/pattern scanner) */
typedef struct {
  char rule_id[128];
  int ui;
  int aligned_line;
  float vec_score;
  float seq_score;
  float score;
} audit_hit_t;

static int compare_audit_desc(const void *a, const void *b) {
  const audit_hit_t *ha = (const audit_hit_t *)a;
  const audit_hit_t *hb = (const audit_hit_t *)b;
  if (hb->score != ha->score) {
    return hb->score > ha->score ? 1 : -1;
  }
  return strcmp(ha->rule_id, hb->rule_id);
}

static void extract_rule_id(const char *path, char *out, size_t out_size) {
  const char *base = strrchr(path, '/');
  base = base ? base + 1 : path;
  const char *dot = strrchr(base, '.');
  size_t n = dot && dot > base ? (size_t)(dot - base) : strlen(base);
  if (n >= out_size) {
    n = out_size - 1;
  }
  memcpy(out, base, n);
  out[n] = '\0';
}

static int cmd_audit(const corpus_t *c, const cli_opts_t *opts) {
  if (!opts->rules_path || !opts->rules_path[0]) {
    fprintf(stderr, "usage: vub_code audit --rules <dir|file> [paths...]\n");
    return 1;
  }
  path_list_t rules = {0};
  if (collect_audit_rules(opts->rules_path, &rules) != 0) {
    fprintf(stderr, "cannot access rules path '%s'\n", opts->rules_path);
    return 1;
  }
  if (rules.count == 0) {
    path_list_free(&rules);
    fprintf(stderr, "no rule files found in '%s'\n", opts->rules_path);
    return 1;
  }

  int hit_cap = 64, hit_count = 0;
  audit_hit_t *hits = malloc((size_t)hit_cap * sizeof(*hits));
  int fetch_k = opts->top_n * 3 + 16;
  if (fetch_k > c->unit_count) {
    fetch_k = c->unit_count;
  }
  vub_query_result_t *vres =
      calloc((size_t)(fetch_k > 0 ? fetch_k : 1), sizeof(*vres));
  vub_query_result_t *sres =
      calloc((size_t)(fetch_k > 0 ? fetch_k : 1), sizeof(*sres));
  if (!hits || !vres || !sres) {
    free(hits);
    free(vres);
    free(sres);
    path_list_free(&rules);
    return 1;
  }

  uint8_t *is_rule_unit =
      calloc((size_t)(c->unit_count > 0 ? c->unit_count : 1), 1);
  char **rule_real = calloc((size_t)rules.count, sizeof(*rule_real));
  int r, i, j;
  int failed = 0;
  if (rule_real) {
    for (r = 0; r < rules.count; r++) {
      char resolved[PATH_MAX];
      if (realpath(rules.paths[r], resolved)) {
        rule_real[r] = xstrdup(resolved);
      } else {
        rule_real[r] = xstrdup(rules.paths[r]);
      }
    }
  }
  if (is_rule_unit && rule_real) {
    for (i = 0; i < c->unit_count; i++) {
      char uresolved[PATH_MAX];
      const char *upath =
          realpath(c->units[i].file, uresolved) ? uresolved : c->units[i].file;
      for (r = 0; r < rules.count; r++) {
        if (rule_real[r] && strcmp(upath, rule_real[r]) == 0) {
          is_rule_unit[i] = 1;
          break;
        }
      }
    }
  }
  if (rule_real) {
    for (r = 0; r < rules.count; r++) {
      free(rule_real[r]);
    }
    free(rule_real);
  }

  for (r = 0; r < rules.count; r++) {
    size_t len = 0;
    char *code = read_entire_file(rules.paths[r], &len);
    if (!code || len == 0) {
      free(code);
      continue;
    }
    vex_code_unit_t q = {0};
    int qrc = vex_extract_lexer_snippet_for_path(rules.paths[r], code, len,
                                                 c->dimension, &q);
    free(code);
    if (qrc <= 0) {
      continue;
    }
    vex_apply_idf_weights(&q, 1, c->idf);
    char rid[128];
    extract_rule_id(rules.paths[r], rid, sizeof(rid));

    int vfound = fetch_k > 0
                     ? query_unit_neighbors(c, q.vector, NULL, fetch_k, vres)
                     : 0;
    int sfound = 0;
    if (q.seq_count > 0 && fetch_k > 0) {
      vub_seq_event_t *evs = malloc((size_t)q.seq_count * sizeof(*evs));
      if (evs) {
        int s;
        for (s = 0; s < q.seq_count; s++) {
          evs[s].feature_hash = q.seq_hashes[s];
          evs[s].timestamp = (float)s;
        }
        sfound = vub_match_sequence(c->seq_ctx, evs, q.seq_count, 1.0f, fetch_k,
                                    sres);
        free(evs);
      }
    }

    int rule_start = hit_count;
    for (i = 0; i < vfound; i++) {
      int ui = result_unit_index(&vres[i]);
      if (ui < 0 || ui >= c->unit_count || (is_rule_unit && is_rule_unit[ui]) ||
          !unit_allowed(&c->units[ui], opts) ||
          !kind_matches(&c->units[ui], opts->kind_filter)) {
        continue;
      }
      if (hit_count == hit_cap) {
        int next_cap = hit_cap <= INT_MAX / 2 &&
                               (size_t)hit_cap <= SIZE_MAX / 2 / sizeof(*hits)
                           ? hit_cap * 2
                           : 0;
        audit_hit_t *nh =
            next_cap ? realloc(hits, (size_t)next_cap * sizeof(*nh)) : NULL;
        if (!nh) {
          failed = 1;
          goto rule_cleanup;
        }
        hits = nh;
        hit_cap = next_cap;
      }
      audit_hit_t h;
      memset(&h, 0, sizeof(h));
      snprintf(h.rule_id, sizeof(h.rule_id), "%s", rid);
      h.ui = ui;
      h.aligned_line = c->units[ui].start_line;
      h.vec_score = vres[i].score;
      h.score = vres[i].score;
      hits[hit_count++] = h;
    }
    for (i = 0; i < sfound; i++) {
      int ui = result_unit_index(&sres[i]);
      if (ui < 0 || ui >= c->unit_count || (is_rule_unit && is_rule_unit[ui]) ||
          !unit_allowed(&c->units[ui], opts) ||
          !kind_matches(&c->units[ui], opts->kind_filter)) {
        continue;
      }
      int seq_off = (int)roundf(sres[i].start_time);
      int aligned = c->units[ui].start_line;
      if (seq_off >= 0 && seq_off < c->units[ui].seq_count) {
        aligned = c->units[ui].seq_lines[seq_off];
      }
      float sscore = sres[i].score > 1.0f ? 1.0f : sres[i].score;
      int existing = -1;
      for (j = rule_start; j < hit_count; j++) {
        if (hits[j].ui == ui) {
          existing = j;
          break;
        }
      }
      if (existing >= 0) {
        if (sscore > hits[existing].seq_score) {
          hits[existing].seq_score = sscore;
          hits[existing].aligned_line = aligned;
        }
        float comb =
            0.65f * hits[existing].vec_score + 0.35f * hits[existing].seq_score;
        if (comb > hits[existing].score) {
          hits[existing].score = comb;
        }
      } else if (sscore >= opts->min_score) {
        if (hit_count == hit_cap) {
          int next_cap = hit_cap <= INT_MAX / 2 &&
                                 (size_t)hit_cap <= SIZE_MAX / 2 / sizeof(*hits)
                             ? hit_cap * 2
                             : 0;
          audit_hit_t *nh =
              next_cap ? realloc(hits, (size_t)next_cap * sizeof(*nh)) : NULL;
          if (!nh) {
            failed = 1;
            goto rule_cleanup;
          }
          hits = nh;
          hit_cap = next_cap;
        }
        audit_hit_t h;
        memset(&h, 0, sizeof(h));
        snprintf(h.rule_id, sizeof(h.rule_id), "%s", rid);
        h.ui = ui;
        h.aligned_line = aligned;
        h.seq_score = sscore;
        h.score = sscore;
        hits[hit_count++] = h;
      }
    }
  rule_cleanup:
    vub_query_results_free(vres, vfound);
    vub_query_results_free(sres, sfound);
    vex_code_units_free(&q, 1);
    if (failed) {
      break;
    }
  }
  free(is_rule_unit);
  free(vres);
  free(sres);
  path_list_free(&rules);
  if (failed) {
    free(hits);
    return 1;
  }

  if (hit_count > 1) {
    qsort(hits, (size_t)hit_count, sizeof(*hits), compare_audit_desc);
  }
  int kept = 0;
  for (i = 0; i < hit_count; i++) {
    if (hits[i].score < opts->min_score) {
      continue;
    }
    int dup = 0;
    for (j = 0; j < kept; j++) {
      if (strcmp(hits[j].rule_id, hits[i].rule_id) == 0 &&
          units_overlap(&c->units[hits[j].ui], &c->units[hits[i].ui])) {
        dup = 1;
        break;
      }
    }
    if (!dup) {
      hits[kept++] = hits[i];
    }
  }

  int limit = kept < opts->top_n ? kept : opts->top_n;
  int exceeded = 0;
  int sarif_n = 0;
  if (opts->fail_on_score > 0.0f) {
    for (i = 0; i < kept; i++) {
      if (hits[i].score >= opts->fail_on_score) {
        exceeded = 1;
        break;
      }
    }
  }
  if (opts->sarif_out) {
    sarif_begin();
  } else if (opts->json_out) {
    putchar('[');
  }
  for (i = 0; i < limit; i++) {
    const unit_rec_t *u = &c->units[hits[i].ui];
    if (opts->sarif_out) {
      char msg[512];
      char rid[160];
      snprintf(rid, sizeof(rid), "vub/audit/%s", hits[i].rule_id);
      snprintf(msg, sizeof(msg),
               "matches pattern '%s' in %s %s (score=%.3f, vec=%.3f, seq=%.3f)",
               hits[i].rule_id, u->kind, u->name, hits[i].score,
               hits[i].vec_score, hits[i].seq_score);
      const char *lvl =
          (opts->fail_on_score > 0.0f && hits[i].score >= opts->fail_on_score)
              ? "error"
              : "warning";
      sarif_emit_result(&sarif_n, rid, lvl, msg, u->file, hits[i].aligned_line,
                        u->end_line, NULL, 0, 0, NULL);
    } else if (opts->json_out) {
      if (i > 0) {
        putchar(',');
      }
      printf("{\"rule\":");
      json_print_escaped(hits[i].rule_id);
      printf(",\"file\":");
      json_print_escaped(u->file);
      printf(",\"name\":");
      json_print_escaped(u->name);
      printf(",\"kind\":");
      json_print_escaped(u->kind);
      printf(",\"start_line\":%d,\"end_line\":%d,\"aligned_line\":%d,"
             "\"score\":%.4f,\"vec_score\":%.4f,\"seq_score\":%.4f}",
             u->start_line, u->end_line, hits[i].aligned_line, hits[i].score,
             hits[i].vec_score, hits[i].seq_score);
    } else {
      printf(
          "[%s] %s:%d-%d (align:%d)  score=%.3f  vec=%.3f  seq=%.3f  %s %s\n",
          hits[i].rule_id, u->file, u->start_line, u->end_line,
          hits[i].aligned_line, hits[i].score, hits[i].vec_score,
          hits[i].seq_score, u->kind, u->name);
    }
  }
  if (opts->sarif_out) {
    sarif_end();
  } else if (opts->json_out) {
    printf("]\n");
  } else if (limit == 0) {
    printf("(no pattern audit matches >= %.2f)\n", opts->min_score);
  }
  free(hits);
  return exceeded ? 2 : 0;
}

/* subcommand: map (cross-module duplication & extraction radar) */
static void module_label(const char *file, const char *root, int depth,
                         int by_file, char *out, size_t out_size) {
  char resolved[PATH_MAX];
  if (root[0] && realpath(file, resolved)) {
    size_t len = strlen(root);
    if (strncmp(resolved, root, len) == 0 &&
        (len == 1 || resolved[len] == '/')) {
      file = resolved + len + (len != 1);
    }
  }
  if (by_file) {
    snprintf(out, out_size, "%s", file);
    return;
  }
  const char *p = file;
  int slashes = 0;
  const char *cut = NULL;
  while (*p) {
    if (*p == '/') {
      slashes++;
      if (slashes == depth) {
        cut = p;
        break;
      }
    }
    p++;
  }
  if (!cut) {
    const char *last = strrchr(file, '/');
    if (last && last > file) {
      cut = last;
    } else {
      snprintf(out, out_size, ".");
      return;
    }
  }
  size_t n = (size_t)(cut - file);
  if (n >= out_size) {
    n = out_size - 1;
  }
  memcpy(out, file, n);
  out[n] = '\0';
}

typedef struct {
  char mod_a[256];
  char mod_b[256];
  int pair_count;
  int total_savings;
  double sim_sum;
  int best_a;
  int best_b;
  float best_score;
} mod_edge_t;

static int compare_mod_edge_desc(const void *a, const void *b) {
  const mod_edge_t *ea = (const mod_edge_t *)a;
  const mod_edge_t *eb = (const mod_edge_t *)b;
  if (eb->total_savings != ea->total_savings) {
    return eb->total_savings - ea->total_savings;
  }
  return eb->pair_count - ea->pair_count;
}

static int path_inside_dir(const char *path, const char *dir) {
  size_t len = strlen(dir);
  return len == 1 || (strncmp(path, dir, len) == 0 &&
                      (path[len] == '/' || path[len] == '\0'));
}

static int map_path_has_production(const corpus_t *c, const cli_opts_t *opts,
                                   const char *path, int is_dir) {
  const char *last_file = NULL;
  int i;
  for (i = 0; i < c->unit_count; i++) {
    const unit_rec_t *unit = &c->units[i];
    if (!unit_allowed(unit, opts) ||
        (last_file && strcmp(last_file, unit->file) == 0)) {
      continue;
    }
    last_file = unit->file;
    char full[PATH_MAX];
    if (realpath(unit->file, full) &&
        (is_dir ? path_inside_dir(full, path) : strcmp(full, path) == 0)) {
      return 1;
    }
  }
  return 0;
}

static void map_scan_root(const corpus_t *c, const cli_opts_t *opts,
                          char *const *paths, int path_count, char *root) {
  if (!realpath(".", root)) {
    root[0] = '\0';
  }
  char common[PATH_MAX] = {0};
  int all_in_cwd = root[0] != '\0';
  int eligible_count = 0, only_is_dir = 0;
  int i;
  for (i = 0; i < path_count; i++) {
    char resolved[PATH_MAX];
    struct stat st;
    if (!realpath(paths[i], resolved) || stat(resolved, &st) != 0) {
      continue;
    }
    int is_dir = S_ISDIR(st.st_mode);
    if (opts->no_tests && path_count > 1 &&
        !map_path_has_production(c, opts, resolved, is_dir)) {
      continue;
    }
    eligible_count++;
    only_is_dir = is_dir;
    if (all_in_cwd && !path_inside_dir(resolved, root)) {
      all_in_cwd = 0;
    }
    if (!is_dir) {
      (void)source_parent(resolved, resolved, sizeof(resolved));
    }
    if (!common[0]) {
      strcpy(common, resolved);
    }
    while (!path_inside_dir(resolved, common)) {
      (void)source_parent(common, common, sizeof(common));
    }
  }
  if ((eligible_count == 1 && only_is_dir) || (!all_in_cwd && common[0])) {
    strcpy(root, common);
  }
}

static int cmd_map(const corpus_t *c, const cli_opts_t *opts,
                   char *const *paths, int path_count) {
  char root[PATH_MAX];
  map_scan_root(c, opts, paths, path_count, root);
  dupe_pair_t *pairs = NULL;
  int pair_count = 0;
  if (collect_dupe_pairs(c, opts, &pairs, &pair_count) != 0) {
    return 1;
  }
  /* Group by file if all eligible files share one directory. */
  int depth = opts->module_depth > 0 ? opts->module_depth : 1;
  int distinct_dirs = 0;
  char first_dir[256] = {0};
  const char *last_file = NULL;
  int i, j;
  int item_count = opts->no_tests ? c->unit_count : c->file_count;
  for (i = 0; i < item_count; i++) {
    if (opts->no_tests && !unit_allowed(&c->units[i], opts)) {
      continue;
    }
    const char *file = opts->no_tests ? c->units[i].file : c->files[i].path;
    if (last_file && strcmp(last_file, file) == 0) {
      continue;
    }
    last_file = file;
    char d[256];
    module_label(file, root, depth, 0, d, sizeof(d));
    if (!first_dir[0]) {
      snprintf(first_dir, sizeof(first_dir), "%s", d);
      distinct_dirs = 1;
    } else if (strcmp(first_dir, d) != 0) {
      distinct_dirs = 2;
      break;
    }
  }
  int by_file = distinct_dirs <= 1;
  char cwd[PATH_MAX];
  const char *label_root = root;
  if (by_file && root[0] && realpath(".", cwd) && path_inside_dir(root, cwd)) {
    label_root = cwd;
  }

  int *pair_kept =
      calloc((size_t)(pair_count > 0 ? pair_count : 1), sizeof(*pair_kept));
  int ecap = 64, ecount = 0;
  mod_edge_t *edges = calloc((size_t)ecap, sizeof(*edges));
  if (!edges || !pair_kept) {
    free(pair_kept);
    free(edges);
    free(pairs);
    return 1;
  }
  for (i = 0; i < pair_count; i++) {
    char ma[256], mb[256];
    module_label(c->units[pairs[i].a].file, label_root, depth, by_file, ma,
                 sizeof(ma));
    module_label(c->units[pairs[i].b].file, label_root, depth, by_file, mb,
                 sizeof(mb));
    if (!opts->include_internal && strcmp(ma, mb) == 0) {
      continue;
    }
    /* skip sub-block pairs already covered by a larger duplicate pair */
    int covered = 0;
    for (j = 0; j < i; j++) {
      if (!pair_kept[j]) {
        continue;
      }
      const unit_rec_t *pa = &c->units[pairs[j].a];
      const unit_rec_t *pb = &c->units[pairs[j].b];
      const unit_rec_t *ca = &c->units[pairs[i].a];
      const unit_rec_t *cb = &c->units[pairs[i].b];
      if ((units_overlap(pa, ca) && units_overlap(pb, cb)) ||
          (units_overlap(pa, cb) && units_overlap(pb, ca))) {
        covered = 1;
        break;
      }
    }
    if (covered) {
      continue;
    }
    pair_kept[i] = 1;
    if (strcmp(ma, mb) > 0) {
      char tmp[256];
      snprintf(tmp, sizeof(tmp), "%s", ma);
      snprintf(ma, sizeof(ma), "%s", mb);
      snprintf(mb, sizeof(mb), "%s", tmp);
    }
    int found = -1;
    for (j = 0; j < ecount; j++) {
      if (strcmp(edges[j].mod_a, ma) == 0 && strcmp(edges[j].mod_b, mb) == 0) {
        found = j;
        break;
      }
    }
    if (found < 0) {
      if (ecount == ecap) {
        ecap *= 2;
        mod_edge_t *ne = realloc(edges, (size_t)ecap * sizeof(*ne));
        if (!ne) {
          free(pair_kept);
          free(edges);
          free(pairs);
          return 1;
        }
        edges = ne;
      }
      found = ecount++;
      memset(&edges[found], 0, sizeof(edges[found]));
      snprintf(edges[found].mod_a, sizeof(edges[found].mod_a), "%s", ma);
      snprintf(edges[found].mod_b, sizeof(edges[found].mod_b), "%s", mb);
      edges[found].best_a = pairs[i].a;
      edges[found].best_b = pairs[i].b;
      edges[found].best_score = pairs[i].score;
    }
    edges[found].pair_count++;
    edges[found].total_savings += pairs[i].est_savings;
    edges[found].sim_sum += (double)pairs[i].score;
    if (pairs[i].score > edges[found].best_score) {
      edges[found].best_score = pairs[i].score;
      edges[found].best_a = pairs[i].a;
      edges[found].best_b = pairs[i].b;
    }
  }
  free(pair_kept);
  free(pairs);
  if (ecount > 1) {
    qsort(edges, (size_t)ecount, sizeof(*edges), compare_mod_edge_desc);
  }
  int limit = ecount < opts->top_n ? ecount : opts->top_n;
  if (opts->json_out) {
    printf("{\"grouped_by\":");
    json_print_escaped(by_file ? "file" : "directory");
    printf(",\"edges\":[");
  }
  for (i = 0; i < limit; i++) {
    const mod_edge_t *e = &edges[i];
    float avg = (float)(e->sim_sum / (double)e->pair_count);
    const unit_rec_t *ba = &c->units[e->best_a];
    const unit_rec_t *bb = &c->units[e->best_b];
    if (opts->json_out) {
      if (i > 0) {
        putchar(',');
      }
      printf("{\"mod_a\":");
      json_print_escaped(e->mod_a);
      printf(",\"mod_b\":");
      json_print_escaped(e->mod_b);
      printf(",\"pairs\":%d,\"avg_sim\":%.4f,\"reclaimable_loc\":%d,"
             "\"top_pair\":{\"score\":%.4f,\"a\":",
             e->pair_count, avg, e->total_savings, e->best_score);
      char loc_a[PATH_MAX + 32], loc_b[PATH_MAX + 32];
      snprintf(loc_a, sizeof(loc_a), "%s:%d-%d", ba->file, ba->start_line,
               ba->end_line);
      snprintf(loc_b, sizeof(loc_b), "%s:%d-%d", bb->file, bb->start_line,
               bb->end_line);
      json_print_escaped(loc_a);
      printf(",\"a_name\":");
      json_print_escaped(ba->name);
      printf(",\"b\":");
      json_print_escaped(loc_b);
      printf(",\"b_name\":");
      json_print_escaped(bb->name);
      printf("}}");
    } else {
      printf("%s <-> %s  pairs=%-3d  avg_sim=%.3f  reclaimable~%d LOC\n",
             e->mod_a, e->mod_b, e->pair_count, avg, e->total_savings);
      printf("  top: %s:%d-%d (%s) <-> %s:%d-%d (%s)  score=%.3f\n", ba->file,
             ba->start_line, ba->end_line, ba->name, bb->file, bb->start_line,
             bb->end_line, bb->name, e->best_score);
    }
  }
  if (opts->json_out) {
    printf("]}\n");
  } else if (limit == 0) {
    printf("(no cross-module duplication pairs >= %.2f)\n", opts->min_score);
  }
  free(edges);
  return 0;
}

static void print_usage(void) {
  fprintf(
      stderr,
      "usage: vub_code <command> [options] [args...]\n\n"
      "commands:\n"
      "  index [paths...]                   index repository and write cache\n"
      "  similar <file:line[-end]> [paths]  find structurally similar code\n"
      "  search [--snippet CODE] [paths]    search by raw snippet or stdin\n"
      "  dupes [paths...]                   list top near-duplicate pairs\n"
      "  clusters [paths...]                group N-way boilerplate families\n"
      "  bloat [paths...]                   rank verbose/repetitive functions\n"
      "  sketch <cluster-id|loc...> [paths] emit skeleton + parameter table\n"
      "  diff-check [git-ref] [paths...]    check git diff for "
      "dupes/siblings\n"
      "  audit --rules <dir|file> [paths]   scan for example bug patterns\n"
      "  map [paths...]                     cross-module duplication matrix\n"
      "  bin-dupes [paths...]               find Type-4/binary/IR clones\n"
      "  bin-similar <file:sym> [paths...]  find similar compiled symbols\n\n"
      "options:\n"
      "  --mode auto|ast|lexer              parser mode (default: auto)\n"
      "  --min-score <float>                similarity threshold\n"
      "  --fail-on-score <float>            exit 2 if any hit >= threshold\n"
      "  --min-lines <int>                  minimum unit lines\n"
      "  --min-nodes <int>                  minimum sub-block nodes/insns\n"
      "  --top <int>                        max results to print\n"
      "  --kind all|fn|block|loop|switch    filter unit kind\n"
      "  --dim <int>                        vector dimension (default: 512)\n"
      "  --index <path>                     cache file (default: "
      ".vub-code.idx)\n"
      "  --no-cache                         do not read or write cache\n"
      "  --no-verify                        use vector scores alone for source "
      "pairs\n"
      "  --no-tests                         exclude test files and test units\n"
      "  --explain-fallback                 print why C/C++ files fell back to "
      "lexer\n"
      "  --compile-commands <path>          explicit compile_commands.json\n"
      "  --exclude <glob>                   exclude matching paths "
      "(repeatable)\n"
      "  --snippet <code-string>            inline snippet for search\n"
      "  --rules <dir|file>                 example pattern dir/file for "
      "audit\n"
      "  --depth <int>                      module dir depth for map "
      "(default: 1)\n"
      "  --include-internal                 include intra-module pairs in "
      "map\n"
      "  --json                             emit structured JSON output\n"
      "  --sarif                            emit SARIF 2.1.0 JSON output\n");
}

int main(int argc, char **argv) {
  if (argc < 2 || strcmp(argv[1], "-h") == 0 ||
      strcmp(argv[1], "--help") == 0) {
    print_usage();
    return argc < 2 ? 1 : 0;
  }
  const char *cmd = argv[1];
  cli_opts_t opts = {.mode = MODE_AUTO,
                     .dimension = VUB_CODE_DEFAULT_DIM,
                     .min_nodes = VUB_CODE_DEFAULT_MIN_NODES,
                     .min_lines = 8,
                     .top_n = 15,
                     .min_score = 0.85f,
                     .fail_on_score = 0.0f,
                     .json_out = 0,
                     .sarif_out = 0,
                     .no_cache = 0,
                     .cache_required = 0,
                     .module_depth = 1,
                     .include_internal = 0,
                     .cache_path = VUB_CODE_DEFAULT_CACHE,
                     .cc_path = NULL,
                     .kind_filter = "all",
                     .snippet = NULL,
                     .rules_path = NULL};
  if (strcmp(cmd, "index") == 0) {
    opts.cache_required = 1;
  } else if (strcmp(cmd, "similar") == 0) {
    opts.min_score = 0.45f;
    opts.min_lines = 1;
    opts.top_n = 10;
  } else if (strcmp(cmd, "search") == 0) {
    /* snippets use normalized lexer features, so match in lexer space */
    opts.mode = MODE_LEXER;
    opts.min_score = 0.35f;
    opts.min_lines = 1;
    opts.top_n = 10;
  } else if (strcmp(cmd, "audit") == 0) {
    opts.mode = MODE_LEXER;
    opts.min_score = 0.65f;
    opts.min_lines = 1;
    opts.top_n = 25;
  } else if (strcmp(cmd, "bloat") == 0) {
    opts.min_lines = 30;
  } else if (strcmp(cmd, "diff-check") == 0) {
    opts.min_score = 0.72f;
    opts.min_lines = 10;
    opts.top_n = 5;
  } else if (strcmp(cmd, "map") == 0) {
    opts.min_score = 0.80f;
    opts.top_n = 20;
  } else if (strcmp(cmd, "bin-dupes") == 0) {
    opts.min_nodes = 15;
    opts.min_score = 0.85f;
    opts.top_n = 20;
  } else if (strcmp(cmd, "bin-similar") == 0) {
    opts.min_nodes = 15;
    opts.min_score = 0.45f;
    opts.top_n = 10;
  }

  char **pos = calloc((size_t)argc, sizeof(*pos));
  const char **excludes = calloc((size_t)argc, sizeof(*excludes));
  opts.excludes = excludes;
  int pos_count = 0;
  int i;
  for (i = 2; i < argc; i++) {
    if (strcmp(argv[i], "--json") == 0) {
      opts.json_out = 1;
    } else if (strcmp(argv[i], "--sarif") == 0) {
      opts.sarif_out = 1;
    } else if (strcmp(argv[i], "--no-cache") == 0) {
      opts.no_cache = 1;
    } else if (strcmp(argv[i], "--no-verify") == 0) {
      opts.no_verify = 1;
    } else if (strcmp(argv[i], "--no-tests") == 0) {
      opts.no_tests = 1;
    } else if (strcmp(argv[i], "--explain-fallback") == 0) {
      opts.explain_fallback = 1;
    } else if (strcmp(argv[i], "--include-internal") == 0) {
      opts.include_internal = 1;
    } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
      const char *m = argv[++i];
      if (strcmp(m, "ast") == 0) {
        opts.mode = MODE_AST;
      } else if (strcmp(m, "lexer") == 0) {
        opts.mode = MODE_LEXER;
      } else {
        opts.mode = MODE_AUTO;
      }
    } else if (strcmp(argv[i], "--min-score") == 0 && i + 1 < argc) {
      opts.min_score = (float)atof(argv[++i]);
    } else if (strcmp(argv[i], "--fail-on-score") == 0 && i + 1 < argc) {
      opts.fail_on_score = (float)atof(argv[++i]);
    } else if (strcmp(argv[i], "--min-lines") == 0 && i + 1 < argc) {
      opts.min_lines = atoi(argv[++i]);
    } else if (strcmp(argv[i], "--min-nodes") == 0 && i + 1 < argc) {
      opts.min_nodes = atoi(argv[++i]);
    } else if (strcmp(argv[i], "--top") == 0 && i + 1 < argc) {
      opts.top_n = atoi(argv[++i]);
    } else if (strcmp(argv[i], "--dim") == 0 && i + 1 < argc) {
      opts.dimension = atoi(argv[++i]);
      if (opts.dimension <= 0) {
        opts.dimension = VUB_CODE_DEFAULT_DIM;
      }
    } else if (strcmp(argv[i], "--depth") == 0 && i + 1 < argc) {
      opts.module_depth = atoi(argv[++i]);
      if (opts.module_depth <= 0) {
        opts.module_depth = 1;
      }
    } else if (strcmp(argv[i], "--index") == 0 && i + 1 < argc) {
      opts.cache_path = argv[++i];
      opts.cache_required = 1;
    } else if (strcmp(argv[i], "--compile-commands") == 0 && i + 1 < argc) {
      opts.cc_path = argv[++i];
    } else if (strcmp(argv[i], "--kind") == 0 && i + 1 < argc) {
      opts.kind_filter = argv[++i];
    } else if (strcmp(argv[i], "--snippet") == 0 && i + 1 < argc) {
      opts.snippet = argv[++i];
    } else if (strcmp(argv[i], "--rules") == 0 && i + 1 < argc) {
      opts.rules_path = argv[++i];
    } else if (strcmp(argv[i], "--exclude") == 0 && i + 1 < argc) {
      if (excludes) {
        excludes[opts.exclude_count++] = argv[++i];
      } else {
        i++;
      }
    } else if (argv[i][0] == '-') {
      fprintf(stderr, "unknown option: %s\n", argv[i]);
      free(excludes);
      free(pos);
      return 1;
    } else {
      pos[pos_count++] = argv[i];
    }
  }

  /* separate command-specific arguments from index root paths */
  char *const *index_paths = pos;
  int index_path_count = pos_count;
  const char *similar_spec = NULL;
  const char *diff_ref = NULL;
  char **sketch_specs = NULL;
  int sketch_spec_count = 0;
  char **inferred_paths = NULL;
  int inferred_count = 0;
  int is_binary_cmd =
      strcmp(cmd, "bin-dupes") == 0 || strcmp(cmd, "bin-similar") == 0;

  if (strcmp(cmd, "similar") == 0 || strcmp(cmd, "bin-similar") == 0) {
    if (pos_count < 1) {
      fprintf(stderr, "usage: vub_code %s <target> [paths...]\n", cmd);
      free(excludes);
      free(pos);
      return 1;
    }
    similar_spec = pos[0];
    index_paths = pos + 1;
    index_path_count = pos_count - 1;
  } else if (strcmp(cmd, "sketch") == 0) {
    if (pos_count < 1) {
      fprintf(
          stderr,
          "usage: vub_code sketch <cluster-id | file:line ...> [paths...]\n");
      free(excludes);
      free(pos);
      return 1;
    }
    sketch_specs = pos;
    if (!strchr(pos[0], ':')) {
      sketch_spec_count = 1;
      index_paths = pos + 1;
      index_path_count = pos_count - 1;
    } else {
      while (sketch_spec_count < pos_count &&
             strchr(pos[sketch_spec_count], ':') != NULL) {
        sketch_spec_count++;
      }
      index_paths = pos + sketch_spec_count;
      index_path_count = pos_count - sketch_spec_count;
      if (index_path_count == 0 && sketch_spec_count > 0) {
        /* index only the explicitly referenced files without clobbering the
         * repository cache */
        inferred_paths =
            calloc((size_t)sketch_spec_count, sizeof(*inferred_paths));
        if (inferred_paths) {
          int si;
          for (si = 0; si < sketch_spec_count; si++) {
            char fbuf[PATH_MAX];
            int sl = 0, el = 0;
            if (!parse_file_line_spec(sketch_specs[si], fbuf, sizeof(fbuf), &sl,
                                      &el)) {
              continue;
            }
            int dup = 0, pi;
            for (pi = 0; pi < inferred_count; pi++) {
              if (strcmp(inferred_paths[pi], fbuf) == 0) {
                dup = 1;
                break;
              }
            }
            if (!dup) {
              char *fc = xstrdup(fbuf);
              if (fc) {
                inferred_paths[inferred_count++] = fc;
              }
            }
          }
          if (inferred_count > 0) {
            index_paths = inferred_paths;
            index_path_count = inferred_count;
            opts.skip_cache_write = 1;
          }
        }
      }
    }
  } else if (strcmp(cmd, "diff-check") == 0) {
    if (pos_count > 0) {
      struct stat st;
      if (stat(pos[0], &st) != 0) {
        diff_ref = pos[0];
        index_paths = pos + 1;
        index_path_count = pos_count - 1;
      }
    }
  }

  double t0 = now_ms();
  corpus_t corpus;
  int reused = 0, parsed = 0;
  int build_rc =
      is_binary_cmd
          ? corpus_build_binary(&corpus, &opts, index_paths, index_path_count)
          : corpus_build(&corpus, &opts, index_paths, index_path_count, &reused,
                         &parsed);
  if (build_rc != 0) {
    fprintf(stderr, "failed to build code index\n");
    for (i = 0; i < inferred_count; i++) {
      free(inferred_paths[i]);
    }
    free(inferred_paths);
    free(excludes);
    free(pos);
    return 1;
  }
  double elapsed = now_ms() - t0;

  int rc = 0;
  if (strcmp(cmd, "index") == 0) {
    int ast_files = 0, ts_files = 0, lex_files = 0, fns = 0, blocks = 0;
    for (i = 0; i < corpus.file_count; i++) {
      if (corpus.files[i].parser_used == 1) {
        ast_files++;
      } else if (corpus.files[i].parser_used == 3) {
        ast_files++;
        ts_files++;
      } else {
        lex_files++;
      }
    }
    for (i = 0; i < corpus.unit_count; i++) {
      if (!unit_allowed(&corpus.units[i], &opts)) {
        continue;
      }
      if (strcmp(corpus.units[i].kind, "fn") == 0) {
        fns++;
      } else {
        blocks++;
      }
    }
    if (opts.json_out) {
      printf("{\"files\":%d,\"ast_files\":%d,\"treesitter_files\":%d,"
             "\"lexer_files\":%d,\"reused_files\":%d,\"parsed_files\":%d,"
             "\"functions\":%d,\"sub_blocks\":%d,\"units\":%d,"
             "\"elapsed_ms\":%.1f}\n",
             corpus.file_count, ast_files, ts_files, lex_files, reused, parsed,
             fns, blocks, fns + blocks, elapsed);
    } else if (ts_files > 0) {
      printf("indexed %d files (%d AST [%d tree-sitter], %d lexer; %d cached, "
             "%d parsed) -> %d units (%d fn, %d sub-blocks) in %.1f ms\n",
             corpus.file_count, ast_files, ts_files, lex_files, reused, parsed,
             fns + blocks, fns, blocks, elapsed);
    } else {
      printf("indexed %d files (%d AST, %d lexer; %d cached, %d parsed) -> "
             "%d units (%d fn, %d sub-blocks) in %.1f ms\n",
             corpus.file_count, ast_files, lex_files, reused, parsed,
             fns + blocks, fns, blocks, elapsed);
    }
  } else if (strcmp(cmd, "similar") == 0) {
    rc = cmd_similar(&corpus, &opts, similar_spec);
  } else if (strcmp(cmd, "search") == 0) {
    rc = cmd_search(&corpus, &opts);
  } else if (strcmp(cmd, "dupes") == 0) {
    rc = cmd_dupes(&corpus, &opts);
  } else if (strcmp(cmd, "clusters") == 0) {
    rc = cmd_clusters(&corpus, &opts);
  } else if (strcmp(cmd, "bloat") == 0) {
    rc = cmd_bloat(&corpus, &opts);
  } else if (strcmp(cmd, "sketch") == 0) {
    rc = cmd_sketch(&corpus, &opts, sketch_specs, sketch_spec_count);
  } else if (strcmp(cmd, "diff-check") == 0) {
    rc = cmd_diff_check(&corpus, &opts, diff_ref);
  } else if (strcmp(cmd, "audit") == 0) {
    rc = cmd_audit(&corpus, &opts);
  } else if (strcmp(cmd, "map") == 0) {
    rc = cmd_map(&corpus, &opts, index_paths, index_path_count);
  } else if (strcmp(cmd, "bin-dupes") == 0) {
    rc = cmd_bin_dupes(&corpus, &opts);
  } else if (strcmp(cmd, "bin-similar") == 0) {
    rc = cmd_bin_similar(&corpus, &opts, similar_spec);
  } else {
    fprintf(stderr, "unknown command: %s\n", cmd);
    print_usage();
    rc = 1;
  }

  corpus_free(&corpus);
  for (i = 0; i < inferred_count; i++) {
    free(inferred_paths[i]);
  }
  free(inferred_paths);
  free(excludes);
  free(pos);
  return rc;
}
