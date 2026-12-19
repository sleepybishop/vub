#include "vex_internal.h"

#ifndef HAVE_TREE_SITTER

int vex_has_tree_sitter(void) { return 0; }

int vex_treesitter_available(const char *filepath) {
  (void)filepath;
  return 0;
}

int vex_extract_treesitter_units(const char *filepath, int dimension,
                                 int min_block_nodes, vex_code_unit_t *units,
                                 int max_units) {
  (void)filepath;
  (void)dimension;
  (void)min_block_nodes;
  (void)units;
  (void)max_units;
  return -1;
}

#else

#include <ctype.h>
#include <dirent.h>
#include <dlfcn.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tree_sitter/api.h>

#ifdef __APPLE__
#define TS_SHLIB_EXT "dylib"
#else
#define TS_SHLIB_EXT "so"
#endif

typedef struct {
  const char *lib_name;
  const char *sym_name;
  const char *const *extensions;
  const char *const *fn_kinds;
  const char *const *scope_kinds;
  const char *const *loop_kinds;
  const char *const *switch_kinds;
  const char *const *block_kinds;
  const char *const *cf_kinds;
  const char *const *init_kinds;
  const char *const *call_kinds;
  const char *const *body_kinds;
} ts_lang_spec_t;

static const char *const ts_rust_exts[] = {".rs", NULL};
static const char *const ts_rust_fns[] = {"function_item", NULL};
static const char *const ts_rust_scopes[] = {"impl_item", "trait_item",
                                             "mod_item", NULL};
static const char *const ts_rust_loops[] = {
    "for_expression", "while_expression", "loop_expression", NULL};
static const char *const ts_rust_switches[] = {"match_expression", NULL};
static const char *const ts_rust_blocks[] = {"block", NULL};
static const char *const ts_rust_cf[] = {
    "if_expression",    "for_expression", "while_expression", "loop_expression",
    "match_expression", "match_arm",      "else_clause",      NULL};
static const char *const ts_rust_inits[] = {
    "struct_expression", "array_expression", "field_initializer_list", NULL};
static const char *const ts_rust_calls[] = {"call_expression",
                                            "macro_invocation", NULL};
static const char *const ts_rust_bodies[] = {"block", NULL};

static const char *const ts_c_exts[] = {".c", ".h", NULL};
static const char *const ts_cpp_exts[] = {".cc",  ".cpp", ".cxx",
                                          ".hpp", ".hxx", NULL};
static const char *const ts_c_fns[] = {"function_definition", NULL};
static const char *const ts_cpp_scopes[] = {
    "class_specifier", "struct_specifier", "namespace_definition", NULL};
static const char *const ts_c_loops[] = {
    "for_statement", "for_range_loop", "while_statement", "do_statement", NULL};
static const char *const ts_c_switches[] = {"switch_statement", NULL};
static const char *const ts_c_blocks[] = {"compound_statement", NULL};
static const char *const ts_c_cf[] = {
    "if_statement",    "for_statement",          "for_range_loop",
    "while_statement", "do_statement",           "switch_statement",
    "case_statement",  "conditional_expression", NULL};
static const char *const ts_c_inits[] = {"initializer_list", "initializer_pair",
                                         NULL};
static const char *const ts_c_calls[] = {"call_expression", NULL};
static const char *const ts_c_bodies[] = {"compound_statement", NULL};

static const char *const ts_py_exts[] = {".py", NULL};
static const char *const ts_py_fns[] = {"function_definition", NULL};
static const char *const ts_py_scopes[] = {"class_definition", NULL};
static const char *const ts_py_loops[] = {"for_statement", "while_statement",
                                          NULL};
static const char *const ts_py_switches[] = {"match_statement", NULL};
static const char *const ts_py_cf[] = {"if_statement",
                                       "elif_clause",
                                       "else_clause",
                                       "for_statement",
                                       "while_statement",
                                       "match_statement",
                                       "case_clause",
                                       "conditional_expression",
                                       NULL};
static const char *const ts_py_inits[] = {"dictionary", "list", "set", "tuple",
                                          NULL};
static const char *const ts_py_calls[] = {"call", NULL};
static const char *const ts_py_bodies[] = {"block", NULL};

static const char *const ts_go_exts[] = {".go", NULL};
static const char *const ts_go_fns[] = {"function_declaration",
                                        "method_declaration", NULL};
static const char *const ts_go_loops[] = {"for_statement", NULL};
static const char *const ts_go_switches[] = {"expression_switch_statement",
                                             "type_switch_statement",
                                             "select_statement", NULL};
static const char *const ts_go_blocks[] = {"block", NULL};
static const char *const ts_go_cf[] = {"if_statement",
                                       "for_statement",
                                       "expression_switch_statement",
                                       "type_switch_statement",
                                       "expression_case",
                                       "default_case",
                                       "select_statement",
                                       NULL};
static const char *const ts_go_inits[] = {"literal_value", NULL};
static const char *const ts_go_calls[] = {"call_expression", NULL};
static const char *const ts_go_bodies[] = {"block", NULL};

static const char *const ts_js_exts[] = {".js", ".jsx", NULL};
static const char *const ts_ts_exts[] = {".ts", NULL};
static const char *const ts_tsx_exts[] = {".tsx", NULL};
static const char *const ts_js_fns[] = {"function_declaration",
                                        "method_definition", NULL};
static const char *const ts_js_scopes[] = {"class_declaration", "class", NULL};
static const char *const ts_js_loops[] = {"for_statement", "for_in_statement",
                                          "while_statement", "do_statement",
                                          NULL};
static const char *const ts_js_switches[] = {"switch_statement", NULL};
static const char *const ts_js_blocks[] = {"statement_block", NULL};
static const char *const ts_js_cf[] = {
    "if_statement",    "for_statement",      "for_in_statement",
    "while_statement", "do_statement",       "switch_statement",
    "switch_case",     "ternary_expression", NULL};
static const char *const ts_js_inits[] = {"object", "array", NULL};
static const char *const ts_js_calls[] = {"call_expression", NULL};
static const char *const ts_js_bodies[] = {"statement_block", NULL};

static const ts_lang_spec_t ts_specs[] = {
    {"rust", "tree_sitter_rust", ts_rust_exts, ts_rust_fns, ts_rust_scopes,
     ts_rust_loops, ts_rust_switches, ts_rust_blocks, ts_rust_cf, ts_rust_inits,
     ts_rust_calls, ts_rust_bodies},
    {"c", "tree_sitter_c", ts_c_exts, ts_c_fns, NULL, ts_c_loops, ts_c_switches,
     ts_c_blocks, ts_c_cf, ts_c_inits, ts_c_calls, ts_c_bodies},
    {"cpp", "tree_sitter_cpp", ts_cpp_exts, ts_c_fns, ts_cpp_scopes, ts_c_loops,
     ts_c_switches, ts_c_blocks, ts_c_cf, ts_c_inits, ts_c_calls, ts_c_bodies},
    {"python", "tree_sitter_python", ts_py_exts, ts_py_fns, ts_py_scopes,
     ts_py_loops, ts_py_switches, NULL, ts_py_cf, ts_py_inits, ts_py_calls,
     ts_py_bodies},
    {"go", "tree_sitter_go", ts_go_exts, ts_go_fns, NULL, ts_go_loops,
     ts_go_switches, ts_go_blocks, ts_go_cf, ts_go_inits, ts_go_calls,
     ts_go_bodies},
    {"javascript", "tree_sitter_javascript", ts_js_exts, ts_js_fns,
     ts_js_scopes, ts_js_loops, ts_js_switches, ts_js_blocks, ts_js_cf,
     ts_js_inits, ts_js_calls, ts_js_bodies},
    {"typescript", "tree_sitter_typescript", ts_ts_exts, ts_js_fns,
     ts_js_scopes, ts_js_loops, ts_js_switches, ts_js_blocks, ts_js_cf,
     ts_js_inits, ts_js_calls, ts_js_bodies},
    {"tsx", "tree_sitter_tsx", ts_tsx_exts, ts_js_fns, ts_js_scopes,
     ts_js_loops, ts_js_switches, ts_js_blocks, ts_js_cf, ts_js_inits,
     ts_js_calls, ts_js_bodies}};

typedef struct {
  int tried;
  const TSLanguage *lang;
  char env_dir[PATH_MAX];
} ts_grammar_cache_t;

static ts_grammar_cache_t ts_cache[sizeof(ts_specs) / sizeof(ts_specs[0])];

static int ts_kind_in(const char *kind, const char *const *list) {
  if (!kind || !list) {
    return 0;
  }
  size_t i;
  for (i = 0; list[i]; i++) {
    if (strcmp(kind, list[i]) == 0) {
      return 1;
    }
  }
  return 0;
}

static int ts_is_comment_kind(const char *kind) {
  return kind &&
         (strcmp(kind, "comment") == 0 || strcmp(kind, "line_comment") == 0 ||
          strcmp(kind, "block_comment") == 0);
}

static int ts_is_noise_kind(const char *kind) {
  return !kind || ts_is_comment_kind(kind) || strcmp(kind, "identifier") == 0 ||
         strcmp(kind, "field_identifier") == 0 ||
         strcmp(kind, "type_identifier") == 0 ||
         strcmp(kind, "shorthand_field_identifier") == 0 ||
         strcmp(kind, "statement_identifier") == 0 ||
         strcmp(kind, "parenthesized_expression") == 0;
}

static int ts_find_spec_idx(const char *filepath) {
  if (!filepath) {
    return -1;
  }
  const char *ext = strrchr(filepath, '.');
  if (!ext) {
    return -1;
  }
  size_t i, e;
  for (i = 0; i < sizeof(ts_specs) / sizeof(ts_specs[0]); i++) {
    for (e = 0; ts_specs[i].extensions && ts_specs[i].extensions[e]; e++) {
      if (strcmp(ext, ts_specs[i].extensions[e]) == 0) {
        return (int)i;
      }
    }
  }
  return -1;
}

static const TSLanguage *ts_try_dlopen_sym(const char *lib_path,
                                           const char *sym_name) {
  void *handle = dlopen(lib_path, RTLD_LAZY | RTLD_LOCAL);
  if (!handle) {
    return NULL;
  }
  void *sym = dlsym(handle, sym_name);
  if (!sym) {
    dlclose(handle);
    return NULL;
  }
  typedef const TSLanguage *(*ts_lang_fn_t)(void);
  ts_lang_fn_t fn = NULL;
  memcpy(&fn, &sym, sizeof(fn));
  const TSLanguage *lang = fn ? fn() : NULL;
  if (!lang) {
    dlclose(handle);
    return NULL;
  }
  /* verify ABI compatibility against the linked libtree-sitter runtime */
  TSParser *probe = ts_parser_new();
  if (!probe) {
    dlclose(handle);
    return NULL;
  }
  bool ok = ts_parser_set_language(probe, lang);
  ts_parser_delete(probe);
  if (!ok) {
    dlclose(handle);
    return NULL;
  }
  return lang;
}

static const TSLanguage *ts_try_dir(const char *dir, const char *lib_name,
                                    const char *sym_name) {
  if (!dir || !dir[0]) {
    return NULL;
  }
  char path[PATH_MAX];
  static const char *const patterns[] = {"%s/libtree-sitter-%s.%s", "%s/%s.%s",
                                         "%s/tree-sitter-%s.%s"};
  size_t p;
  for (p = 0; p < sizeof(patterns) / sizeof(patterns[0]); p++) {
    int n =
        snprintf(path, sizeof(path), patterns[p], dir, lib_name, TS_SHLIB_EXT);
    if (n > 0 && (size_t)n < sizeof(path)) {
      const TSLanguage *lang = ts_try_dlopen_sym(path, sym_name);
      if (lang) {
        return lang;
      }
    }
  }
#ifndef __APPLE__
  /* scan versioned sonames (e.g. fedora runtime libtree-sitter-rust.so.0.23) */
  char prefix[128];
  snprintf(prefix, sizeof(prefix), "libtree-sitter-%s.so.", lib_name);
  size_t plen = strlen(prefix);
  DIR *d = opendir(dir);
  if (d) {
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
      if (strncmp(ent->d_name, prefix, plen) == 0) {
        int n = snprintf(path, sizeof(path), "%s/%s", dir, ent->d_name);
        if (n > 0 && (size_t)n < sizeof(path)) {
          const TSLanguage *lang = ts_try_dlopen_sym(path, sym_name);
          if (lang) {
            closedir(d);
            return lang;
          }
        }
      }
    }
    closedir(d);
  }
#endif
  return NULL;
}

static const TSLanguage *ts_load_grammar(int spec_idx) {
  if (spec_idx < 0 ||
      (size_t)spec_idx >= sizeof(ts_specs) / sizeof(ts_specs[0])) {
    return NULL;
  }
  const char *env_dir = getenv("VUB_TS_GRAMMAR_DIR");
  if (!env_dir) {
    env_dir = "";
  }
  if (strcmp(env_dir, "none") == 0 || strcmp(env_dir, "off") == 0 ||
      strcmp(env_dir, "0") == 0) {
    return NULL;
  }
  ts_grammar_cache_t *slot = &ts_cache[spec_idx];
  if (slot->tried && strcmp(slot->env_dir, env_dir) == 0) {
    return slot->lang;
  }
  slot->tried = 1;
  slot->lang = NULL;
  snprintf(slot->env_dir, sizeof(slot->env_dir), "%s", env_dir);

  const ts_lang_spec_t *sp = &ts_specs[spec_idx];
  const TSLanguage *lang = NULL;

  /* 1. explicit user grammar directory */
  if (env_dir[0]) {
    lang = ts_try_dir(env_dir, sp->lib_name, sp->sym_name);
  }
  /* 2. dynamic linker default search paths */
  if (!lang) {
    char soname[128];
    snprintf(soname, sizeof(soname), "libtree-sitter-%s.%s", sp->lib_name,
             TS_SHLIB_EXT);
    lang = ts_try_dlopen_sym(soname, sp->sym_name);
  }
#ifndef __APPLE__
  if (!lang) {
    char soname[128];
    snprintf(soname, sizeof(soname), "libtree-sitter-%s.so.0", sp->lib_name);
    lang = ts_try_dlopen_sym(soname, sp->sym_name);
  }
#endif
  /* 3. standard distro and homebrew grammar directories */
  if (!lang) {
    static const char *const dirs[] = {"/usr/lib64/tree-sitter",
                                       "/usr/lib/tree-sitter",
                                       "/usr/local/lib/tree-sitter",
                                       "/usr/lib64",
                                       "/usr/lib",
                                       "/usr/local/lib",
                                       "/opt/homebrew/lib"};
    size_t d;
    for (d = 0; !lang && d < sizeof(dirs) / sizeof(dirs[0]); d++) {
      lang = ts_try_dir(dirs[d], sp->lib_name, sp->sym_name);
    }
  }
  slot->lang = lang;
  return lang;
}

static uint32_t ts_node_label(TSNode node, const char *src, size_t src_len) {
  if (!ts_node_is_named(node)) {
    return 0;
  }
  const char *kind = ts_node_type(node);
  if (ts_is_noise_kind(kind)) {
    return 0;
  }
  char label[128];
  size_t len = strlen(kind);
  if (len >= sizeof(label) - 16) {
    len = sizeof(label) - 16;
  }
  memcpy(label, kind, len);

  /* include operator token for binary/unary/assignment expressions */
  TSNode op = ts_node_child_by_field_name(node, "operator", 8);
  if (!ts_node_is_null(op)) {
    uint32_t s = ts_node_start_byte(op);
    uint32_t e = ts_node_end_byte(op);
    if (e > s && e <= src_len) {
      size_t olen = (size_t)(e - s);
      if (olen > 8) {
        olen = 8;
      }
      label[len++] = ':';
      memcpy(label + len, src + s, olen);
      len += olen;
    }
  } else if (strcmp(kind, "if_expression") == 0 ||
             strcmp(kind, "if_statement") == 0) {
    TSNode alt = ts_node_child_by_field_name(node, "alternative", 11);
    if (!ts_node_is_null(alt)) {
      memcpy(label + len, ":else", 5);
      len += 5;
    }
  }
  uint32_t h = vex_murmur3_32_bytes(label, len);
  return h ? h : 1U;
}

typedef struct {
  TSNode node;
  uint32_t anc0;
  uint32_t anc1;
  float scale;
  int in_call;
} ts_feat_frame_t;

static int ts_extract_features(TSNode root, const char *src, size_t src_len,
                               const ts_lang_spec_t *spec, float *vector,
                               int dimension) {
  size_t cap = 256, len = 0;
  ts_feat_frame_t *stack = malloc(cap * sizeof(*stack));
  if (!stack) {
    return -1;
  }
  stack[len++] = (ts_feat_frame_t){
      .node = root, .anc0 = 0, .anc1 = 0, .scale = 1.0f, .in_call = 0};
  int node_count = 0;
  while (len > 0) {
    ts_feat_frame_t fr = stack[--len];
    TSNode node = fr.node;
    if (!ts_node_is_named(node)) {
      continue;
    }
    const char *kind = ts_node_type(node);
    if (ts_is_comment_kind(kind)) {
      continue;
    }
    int is_cf = ts_kind_in(kind, spec->cf_kinds);
    int is_init = ts_kind_in(kind, spec->init_kinds);
    int is_call = ts_kind_in(kind, spec->call_kinds);
    int is_arg_list = fr.in_call && (strcmp(kind, "arguments") == 0 ||
                                     strcmp(kind, "argument_list") == 0 ||
                                     strcmp(kind, "token_tree") == 0);

    uint32_t cur_h = ts_node_label(node, src, src_len);
    uint32_t next_anc0 = fr.anc0;
    uint32_t next_anc1 = fr.anc1;
    if (cur_h != 0) {
      node_count++;
      float w = is_cf ? (fr.scale * 1.6f) : fr.scale;
      vex_add_signed_feature(vector, dimension, vex_mix_hash_pair(0x11U, cur_h),
                             0.25f * w);
      if (fr.anc0 != 0) {
        vex_add_signed_feature(vector, dimension,
                               vex_mix_hash_pair(fr.anc0, cur_h), w);
      }
      if (fr.anc1 != 0) {
        vex_add_signed_feature(
            vector, dimension,
            vex_mix_hash_pair(vex_mix_hash_pair(fr.anc1, fr.anc0), cur_h), w);
      }
      next_anc1 = fr.anc0;
      next_anc0 = cur_h;
    }

    uint32_t nchild = ts_node_named_child_count(node);
    uint32_t ci;
    for (ci = 0; ci < nchild; ci++) {
      TSNode child = ts_node_named_child(node, ci);
      float child_scale = fr.scale;
      if (is_init) {
        child_scale = fr.scale * 0.15f;
      } else if (is_arg_list && ci >= 3) {
        child_scale = fr.scale * 0.15f;
      }
      if (len == cap) {
        if (cap > SIZE_MAX / 2 / sizeof(*stack)) {
          free(stack);
          return -1;
        }
        size_t ncap = cap * 2;
        ts_feat_frame_t *ns = realloc(stack, ncap * sizeof(*stack));
        if (!ns) {
          free(stack);
          return -1;
        }
        stack = ns;
        cap = ncap;
      }
      stack[len++] = (ts_feat_frame_t){.node = child,
                                       .anc0 = next_anc0,
                                       .anc1 = next_anc1,
                                       .scale = child_scale,
                                       .in_call = is_call};
    }
  }
  free(stack);
  return node_count;
}

static int ts_count_active_lines(TSNode root, int start_line, int end_line) {
  int span = end_line - start_line + 1;
  if (span <= 1) {
    return 1;
  }
  if (span > 1000000) {
    return span;
  }
  uint8_t *seen = calloc(((size_t)span + 7) / 8, 1);
  if (!seen) {
    return span;
  }
  seen[0] |= 1U;
  seen[(span - 1) / 8] |= (uint8_t)(1U << ((span - 1) % 8));

  size_t cap = 256, len = 0;
  TSNode *stack = malloc(cap * sizeof(*stack));
  if (!stack) {
    free(seen);
    return span;
  }
  stack[len++] = root;
  while (len > 0) {
    TSNode n = stack[--len];
    if (!ts_node_is_named(n) || ts_is_comment_kind(ts_node_type(n))) {
      continue;
    }
    int sl = (int)ts_node_start_point(n).row + 1;
    int el = (int)ts_node_end_point(n).row + 1;
    if (sl >= start_line && sl <= end_line) {
      int off = sl - start_line;
      seen[off / 8] |= (uint8_t)(1U << (off % 8));
    }
    if (el >= start_line && el <= end_line) {
      int off = el - start_line;
      seen[off / 8] |= (uint8_t)(1U << (off % 8));
    }
    uint32_t nc = ts_node_named_child_count(n);
    uint32_t ci;
    for (ci = 0; ci < nc; ci++) {
      if (len == cap) {
        if (cap > SIZE_MAX / 2 / sizeof(*stack)) {
          break;
        }
        size_t ncap = cap * 2;
        TSNode *ns = realloc(stack, ncap * sizeof(*stack));
        if (!ns) {
          break;
        }
        stack = ns;
        cap = ncap;
      }
      stack[len++] = ts_node_named_child(n, ci);
    }
  }
  free(stack);
  int active = 0;
  int off;
  for (off = 0; off < span; off++) {
    if (seen[off / 8] & (uint8_t)(1U << (off % 8))) {
      active++;
    }
  }
  free(seen);
  return active > 0 ? active : 1;
}

static uint32_t ts_stmt_hash(TSNode stmt, const char *src, size_t src_len,
                             const ts_lang_spec_t *spec) {
  uint32_t acc = 0x811c9dc5U;
  int terms = 0;
  TSNode stack[128];
  int sp = 0;
  stack[sp++] = stmt;
  while (sp > 0) {
    TSNode n = stack[--sp];
    if (!ts_node_is_named(n)) {
      continue;
    }
    const char *kind = ts_node_type(n);
    if (ts_is_comment_kind(kind)) {
      continue;
    }
    if (!ts_node_eq(n, stmt) && ts_kind_in(kind, spec->body_kinds)) {
      continue;
    }
    uint32_t h = ts_node_label(n, src, src_len);
    if (h != 0) {
      acc = vex_mix_hash_pair(acc, h);
      terms++;
    }
    uint32_t nc = ts_node_named_child_count(n);
    uint32_t ci;
    for (ci = nc; ci > 0; ci--) {
      if (sp < (int)(sizeof(stack) / sizeof(stack[0]))) {
        stack[sp++] = ts_node_named_child(n, ci - 1);
      }
    }
  }
  return terms > 0 ? (acc ? acc : 1U) : 0U;
}

static int ts_extract_stmt_seq(TSNode root, const char *src, size_t src_len,
                               const ts_lang_spec_t *spec,
                               uint32_t **out_hashes, int **out_lines,
                               int *out_count) {
  size_t cap = 64;
  uint32_t *hashes = malloc(cap * sizeof(*hashes));
  int *lines = malloc(cap * sizeof(*lines));
  size_t wcap = 256, wlen = 0;
  TSNode *walk = malloc(wcap * sizeof(*walk));
  if (!hashes || !lines || !walk) {
    free(hashes);
    free(lines);
    free(walk);
    return 0;
  }
  int count = 0;
  walk[wlen++] = root;
  while (wlen > 0) {
    TSNode n = walk[--wlen];
    if (!ts_node_is_named(n)) {
      continue;
    }
    const char *kind = ts_node_type(n);
    if (ts_kind_in(kind, spec->body_kinds)) {
      uint32_t nc = ts_node_named_child_count(n);
      uint32_t ci;
      for (ci = 0; ci < nc; ci++) {
        TSNode child = ts_node_named_child(n, ci);
        if (!ts_node_is_named(child) ||
            ts_is_comment_kind(ts_node_type(child))) {
          continue;
        }
        uint32_t sh = ts_stmt_hash(child, src, src_len, spec);
        if (sh == 0) {
          continue;
        }
        if ((size_t)count == cap) {
          size_t ncap = cap * 2;
          uint32_t *nh = realloc(hashes, ncap * sizeof(*nh));
          int *nl = realloc(lines, ncap * sizeof(*nl));
          if (!nh || !nl) {
            free(nh ? nh : hashes);
            free(nl ? nl : lines);
            free(walk);
            return 0;
          }
          hashes = nh;
          lines = nl;
          cap = ncap;
        }
        hashes[count] = sh;
        lines[count] = (int)ts_node_start_point(child).row + 1;
        count++;
      }
    }
    uint32_t nc = ts_node_named_child_count(n);
    uint32_t ci;
    for (ci = nc; ci > 0; ci--) {
      if (wlen == wcap) {
        if (wcap > SIZE_MAX / 2 / sizeof(*walk)) {
          break;
        }
        size_t ncap = wcap * 2;
        TSNode *nw = realloc(walk, ncap * sizeof(*walk));
        if (!nw) {
          break;
        }
        walk = nw;
        wcap = ncap;
      }
      walk[wlen++] = ts_node_named_child(n, ci - 1);
    }
  }
  free(walk);
  if (count == 0) {
    free(hashes);
    free(lines);
    hashes = NULL;
    lines = NULL;
  }
  *out_hashes = hashes;
  *out_lines = lines;
  *out_count = count;
  return 1;
}

static void ts_copy_node_text(TSNode node, const char *src, size_t src_len,
                              char *out, size_t out_size) {
  out[0] = '\0';
  if (ts_node_is_null(node)) {
    return;
  }
  uint32_t s = ts_node_start_byte(node);
  uint32_t e = ts_node_end_byte(node);
  if (e <= s || e > src_len) {
    return;
  }
  size_t n = (size_t)(e - s);
  if (n >= out_size) {
    n = out_size - 1;
  }
  memcpy(out, src + s, n);
  out[n] = '\0';
}

/* extract identifier name from a function or scope node */
static void ts_extract_node_name(TSNode node, const char *src, size_t src_len,
                                 char *out, size_t out_size) {
  out[0] = '\0';
  TSNode name = ts_node_child_by_field_name(node, "name", 4);
  if (!ts_node_is_null(name)) {
    ts_copy_node_text(name, src, src_len, out, out_size);
    return;
  }
  /* rust impl_item: target type is in "type" field */
  TSNode type_n = ts_node_child_by_field_name(node, "type", 4);
  if (strcmp(ts_node_type(node), "impl_item") == 0 &&
      !ts_node_is_null(type_n)) {
    /* unwrap generic_type (e.g. ParserA<T> -> ParserA) */
    TSNode inner = ts_node_child_by_field_name(type_n, "type", 4);
    if (!ts_node_is_null(inner)) {
      type_n = inner;
    }
    ts_copy_node_text(type_n, src, src_len, out, out_size);
    return;
  }
  /* C/C++ function_definition: unwrap declarator chain to identifier */
  TSNode decl = ts_node_child_by_field_name(node, "declarator", 10);
  int guard = 0;
  while (!ts_node_is_null(decl) && guard++ < 16) {
    const char *dk = ts_node_type(decl);
    if (strcmp(dk, "identifier") == 0 || strcmp(dk, "field_identifier") == 0 ||
        strcmp(dk, "qualified_identifier") == 0) {
      ts_copy_node_text(decl, src, src_len, out, out_size);
      return;
    }
    TSNode next = ts_node_child_by_field_name(decl, "declarator", 10);
    if (ts_node_is_null(next)) {
      next = ts_node_child_by_field_name(decl, "name", 4);
    }
    if (ts_node_is_null(next) && strcmp(dk, "parenthesized_declarator") == 0) {
      /* The grammar leaves the inner declarator unlabelled, after any
       * calling-convention modifier. */
      uint32_t i = ts_node_named_child_count(decl);
      while (i > 0) {
        TSNode child = ts_node_named_child(decl, --i);
        if (!ts_node_is_extra(child)) {
          next = child;
          break;
        }
      }
    }
    decl = next;
  }
}

static int ts_attr_text_is_test(const char *src, uint32_t start, uint32_t end,
                                size_t src_len) {
  if (end <= start || end > src_len) {
    return 0;
  }
  return vex_rust_attr_is_test(src + start, end - start);
}

static int ts_has_inner_test_attr(TSNode node, const char *src,
                                  size_t src_len) {
  TSTreeCursor cursor = ts_tree_cursor_new(node);
  int is_test = 0;
  if (ts_tree_cursor_goto_first_child(&cursor)) {
    do {
      TSNode child = ts_tree_cursor_current_node(&cursor);
      const char *kind = ts_node_type(child);
      if (!ts_node_is_named(child) || ts_is_comment_kind(kind) ||
          strcmp(kind, "shebang") == 0) {
        continue;
      }
      if (strcmp(kind, "inner_attribute_item") != 0) {
        break;
      }
      if (ts_attr_text_is_test(src, ts_node_start_byte(child),
                               ts_node_end_byte(child), src_len)) {
        is_test = 1;
        break;
      }
    } while (ts_tree_cursor_goto_next_sibling(&cursor));
  }
  ts_tree_cursor_delete(&cursor);
  return is_test;
}

static int ts_emit_unit(TSNode node, const char *src, size_t src_len,
                        const ts_lang_spec_t *spec, int dimension,
                        const char *name, const char *kind, int min_nodes,
                        int is_test, vex_code_unit_t *unit) {
  float *vec = calloc((size_t)dimension, sizeof(*vec));
  if (!vec) {
    return -1;
  }
  int node_count =
      ts_extract_features(node, src, src_len, spec, vec, dimension);
  if (node_count < 0) {
    free(vec);
    return -1;
  }
  if (node_count < min_nodes) {
    free(vec);
    return 0;
  }
  uint32_t *seq_hashes = NULL;
  int *seq_lines = NULL;
  int seq_count = 0;
  if (!ts_extract_stmt_seq(node, src, src_len, spec, &seq_hashes, &seq_lines,
                           &seq_count)) {
    free(vec);
    return -1;
  }
  TSPoint sp = ts_node_start_point(node);
  TSPoint ep = ts_node_end_point(node);
  int start_line = (int)sp.row + 1;
  int end_line = (int)ep.row + 1;
  int active_lines = ts_count_active_lines(node, start_line, end_line);

  memset(unit, 0, sizeof(*unit));
  unit->vector = vec;
  unit->dimension = dimension;
  unit->seq_hashes = seq_hashes;
  unit->seq_lines = seq_lines;
  unit->seq_count = seq_count;
  unit->start_offset = (int)ts_node_start_byte(node);
  unit->end_offset = (int)ts_node_end_byte(node);
  unit->start_line = start_line;
  unit->start_col = (int)sp.column + 1;
  unit->end_line = end_line;
  unit->end_col = (int)ep.column + 1;
  unit->node_count = node_count;
  unit->active_lines = active_lines;
  unit->unique_features = vex_count_unique_buckets(vec, dimension);
  unit->is_test = is_test ? 1 : 0;
  snprintf(unit->name, sizeof(unit->name), "%s",
           name && name[0] ? name : "<anon>");
  snprintf(unit->kind, sizeof(unit->kind), "%s", kind ? kind : "fn");
  return 1;
}

static int ts_extract_subblocks(TSNode body, const char *src, size_t src_len,
                                const ts_lang_spec_t *spec, const char *fn_name,
                                int dimension, int min_block_nodes, int is_test,
                                vex_code_unit_t *units, int max_units,
                                int *count) {
  if (min_block_nodes <= 0 || ts_node_is_null(body)) {
    return 1;
  }
  size_t cap = 256, len = 0;
  TSNode *stack = malloc(cap * sizeof(*stack));
  if (!stack) {
    return 0;
  }
  stack[len++] = body;
  while (len > 0 && *count < max_units) {
    TSNode n = stack[--len];
    if (!ts_node_is_named(n)) {
      continue;
    }
    const char *kind = ts_node_type(n);
    if (ts_kind_in(kind, spec->fn_kinds)) {
      continue;
    }
    const char *sub_kind = NULL;
    if (ts_kind_in(kind, spec->loop_kinds)) {
      sub_kind = "loop";
    } else if (ts_kind_in(kind, spec->switch_kinds)) {
      sub_kind = "switch";
    } else if (ts_kind_in(kind, spec->block_kinds)) {
      TSNode par = ts_node_parent(n);
      const char *pk = ts_node_is_null(par) ? NULL : ts_node_type(par);
      if (!ts_kind_in(pk, spec->loop_kinds) &&
          !ts_kind_in(pk, spec->switch_kinds)) {
        sub_kind = "block";
      }
    }
    if (sub_kind && !ts_node_eq(n, body)) {
      int span =
          (int)ts_node_end_point(n).row - (int)ts_node_start_point(n).row + 1;
      if (span >= 3) {
        int rc =
            ts_emit_unit(n, src, src_len, spec, dimension, fn_name, sub_kind,
                         min_block_nodes, is_test, &units[*count]);
        if (rc < 0) {
          free(stack);
          return 0;
        }
        if (rc > 0) {
          (*count)++;
        }
      }
    }
    uint32_t nc = ts_node_named_child_count(n);
    uint32_t ci;
    for (ci = nc; ci > 0; ci--) {
      if (len == cap) {
        if (cap > SIZE_MAX / 2 / sizeof(*stack)) {
          free(stack);
          return 0;
        }
        size_t ncap = cap * 2;
        TSNode *ns = realloc(stack, ncap * sizeof(*stack));
        if (!ns) {
          free(stack);
          return 0;
        }
        stack = ns;
        cap = ncap;
      }
      stack[len++] = ts_node_named_child(n, ci - 1);
    }
  }
  free(stack);
  return 1;
}

int vex_has_tree_sitter(void) { return 1; }

int vex_treesitter_available(const char *filepath) {
  int idx = ts_find_spec_idx(filepath);
  if (idx < 0) {
    return 0;
  }
  return ts_load_grammar(idx) != NULL;
}

int vex_extract_treesitter_units(const char *filepath, int dimension,
                                 int min_block_nodes, vex_code_unit_t *units,
                                 int max_units) {
  if (!filepath || filepath[0] == '\0' || dimension <= 0 || !units ||
      max_units <= 0 || (size_t)dimension > SIZE_MAX / sizeof(float)) {
    return -1;
  }
  int spec_idx = ts_find_spec_idx(filepath);
  if (spec_idx < 0) {
    return -1;
  }
  const TSLanguage *lang = ts_load_grammar(spec_idx);
  if (!lang) {
    return -1;
  }
  const ts_lang_spec_t *spec = &ts_specs[spec_idx];

  FILE *f = fopen(filepath, "rb");
  if (!f) {
    return -1;
  }
  if (fseek(f, 0, SEEK_END) != 0) {
    fclose(f);
    return -1;
  }
  long fsize = ftell(f);
  if (fsize < 0 || fseek(f, 0, SEEK_SET) != 0) {
    fclose(f);
    return -1;
  }
  size_t src_len = (size_t)fsize;
  if (src_len > (size_t)UINT32_MAX) {
    fclose(f);
    return -1;
  }
  char *src = malloc(src_len + 1);
  if (!src) {
    fclose(f);
    return -2;
  }
  if (src_len > 0 && fread(src, 1, src_len, f) != src_len) {
    free(src);
    fclose(f);
    return -1;
  }
  src[src_len] = '\0';
  fclose(f);

  TSParser *parser = ts_parser_new();
  if (!parser) {
    free(src);
    return -2;
  }
  if (!ts_parser_set_language(parser, lang)) {
    ts_parser_delete(parser);
    free(src);
    return -1;
  }
  TSTree *tree = ts_parser_parse_string(parser, NULL, src, (uint32_t)src_len);
  ts_parser_delete(parser);
  if (!tree) {
    free(src);
    return -1;
  }

  typedef struct {
    TSNode node;
    char scope[64];
    int in_test;
  } ts_walk_frame_t;

  size_t wcap = 256, wlen = 0;
  ts_walk_frame_t *walk = malloc(wcap * sizeof(*walk));
  if (!walk) {
    ts_tree_delete(tree);
    free(src);
    return -2;
  }
  walk[wlen++] = (ts_walk_frame_t){
      .node = ts_tree_root_node(tree), .scope = "", .in_test = 0};

  int count = 0;
  int error = 0;
  int is_rust = strcmp(spec->lib_name, "rust") == 0;
  while (wlen > 0 && count < max_units) {
    ts_walk_frame_t fr = walk[--wlen];
    TSNode n = fr.node;
    if (!ts_node_is_named(n)) {
      continue;
    }
    const char *kind = ts_node_type(n);
    int node_in_test = fr.in_test;
    if (is_rust && !node_in_test &&
        (strcmp(kind, "source_file") == 0 ||
         strcmp(kind, "declaration_list") == 0)) {
      node_in_test = ts_has_inner_test_attr(n, src, src_len);
    }
    if (ts_kind_in(kind, spec->fn_kinds)) {
      char base_name[96];
      ts_extract_node_name(n, src, src_len, base_name, sizeof(base_name));
      char full_name[192];
      if (fr.scope[0] && base_name[0]) {
        snprintf(full_name, sizeof(full_name), "%s::%s", fr.scope, base_name);
      } else if (base_name[0]) {
        snprintf(full_name, sizeof(full_name), "%s", base_name);
      } else {
        snprintf(full_name, sizeof(full_name), "<anonymous>");
      }
      int rc = ts_emit_unit(n, src, src_len, spec, dimension, full_name, "fn",
                            1, node_in_test, &units[count]);
      if (rc < 0) {
        error = -2;
        break;
      }
      if (rc > 0) {
        count++;
      }
      TSNode body = ts_node_child_by_field_name(n, "body", 4);
      if (count < max_units && !ts_node_is_null(body)) {
        if (!ts_extract_subblocks(body, src, src_len, spec, full_name,
                                  dimension, min_block_nodes, node_in_test,
                                  units, max_units, &count)) {
          error = -2;
          break;
        }
      }
      /* still descend to pick up nested fn definitions inside bodies */
    }

    char next_scope[64];
    snprintf(next_scope, sizeof(next_scope), "%s", fr.scope);
    int next_in_test = node_in_test;
    if (ts_kind_in(kind, spec->scope_kinds)) {
      char sc[64];
      ts_extract_node_name(n, src, src_len, sc, sizeof(sc));
      if (sc[0]) {
        snprintf(next_scope, sizeof(next_scope), "%s", sc);
        if (strcmp(kind, "mod_item") == 0 &&
            (strcmp(sc, "tests") == 0 || strcmp(sc, "test") == 0)) {
          next_in_test = 1;
        }
      }
    }

    /* Attach outer attributes to the next named item in sibling order.
     * Walking once also keeps long groups of doc comments cheap. */
    size_t first = wlen;
    int pending_test = 0;
    TSTreeCursor cursor = ts_tree_cursor_new(n);
    if (ts_tree_cursor_goto_first_child(&cursor)) {
      do {
        TSNode child = ts_tree_cursor_current_node(&cursor);
        if (!ts_node_is_named(child)) {
          continue;
        }
        if (wlen == wcap) {
          if (wcap > SIZE_MAX / 2 / sizeof(*walk)) {
            error = -2;
            break;
          }
          size_t ncap = wcap * 2;
          ts_walk_frame_t *nw = realloc(walk, ncap * sizeof(*walk));
          if (!nw) {
            error = -2;
            break;
          }
          walk = nw;
          wcap = ncap;
        }
        ts_walk_frame_t child_fr;
        child_fr.node = child;
        snprintf(child_fr.scope, sizeof(child_fr.scope), "%s", next_scope);
        child_fr.in_test = next_in_test || pending_test;
        walk[wlen++] = child_fr;
        if (is_rust && !next_in_test) {
          const char *ck = ts_node_type(child);
          if (strcmp(ck, "attribute_item") == 0) {
            pending_test =
                pending_test ||
                ts_attr_text_is_test(src, ts_node_start_byte(child),
                                     ts_node_end_byte(child), src_len);
          } else if (!ts_is_comment_kind(ck)) {
            pending_test = 0;
          }
        }
      } while (ts_tree_cursor_goto_next_sibling(&cursor));
    }
    ts_tree_cursor_delete(&cursor);
    if (wlen > first) {
      size_t last = wlen - 1;
      while (first < last) {
        ts_walk_frame_t tmp = walk[first];
        walk[first++] = walk[last];
        walk[last--] = tmp;
      }
    }
    if (error) {
      break;
    }
  }

  free(walk);
  ts_tree_delete(tree);
  free(src);
  if (error) {
    vex_code_units_free(units, count);
    return error;
  }
  return count;
}

#endif /* HAVE_TREE_SITTER */
