#ifndef VEX_H
#define VEX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* standalone media segment structure */
typedef struct {
  float *vector;

  /* location metadata */
  float start_time;
  float end_time;
  int start_offset;
  int end_offset;
  int start_line;
  int start_col;
  int end_line;
  int end_col;
  float boost;  /* segment relevance weight boost */
  char tag[32]; /* field tag identifier (e.g. "text", "code") */
} vex_segment_t;

/* parse unstructured text file into sentence segments */
int vex_parse_text(const char *filepath, int dimension, vex_segment_t *segments,
                   int max_segments);

/* parse C/C++ source code file into block-level segments */
int vex_parse_code(const char *filepath, int dimension, vex_segment_t *segments,
                   int max_segments);

/* parse code using clang JSON AST structural walk */
int vex_parse_code_ast(const char *filepath, int dimension,
                       vex_segment_t *segments, int max_segments);

/* parse code using LLVM IR instruction histograms */
int vex_parse_code_llvm(const char *filepath, int dimension,
                        vex_segment_t *segments, int max_segments);

/* parse raw object file (.o) using objdump disassembly */
int vex_parse_code_object(const char *filepath, int dimension,
                          vex_segment_t *segments, int max_segments);

/* rich structural code unit with pre-IDF features and statement sequence */
typedef struct {
  float *vector; /* structural n-gram feature vector */
  int dimension;
  uint32_t *seq_hashes; /* ordered statement/line structural hashes */
  int *seq_lines;       /* 1-based source line per sequence event */
  int seq_count;
  int start_offset;
  int end_offset;
  int start_line;
  int start_col;
  int end_line;
  int end_col;
  int node_count;      /* non-noise AST nodes or normalized tokens */
  int active_lines;    /* compiled active lines in source span (0 = raw span) */
  int unique_features; /* count of non-zero feature buckets */
  int source_stale;    /* 1 if any DWARF source/header is newer than object */
  int is_test;         /* 1 if unit is inside a test module or #[test] fn */
  uint64_t sym_hash;   /* hash of untruncated base symbol name for binaries */
  char *source_file;   /* optional DWARF source file path for binary units */
  char name[128];      /* function/method/symbol name */
  char kind[32];       /* "fn", "loop", "switch", "block" */
} vex_code_unit_t;

void vex_code_units_free(vex_code_unit_t *units, int count);

/* extract structural AST n-grams (parent->child, depth-2), sub-function
 * blocks, and statement sequence hashes; extra_flags are forwarded to clang */
int vex_extract_ast_units(const char *filepath, const char *const *extra_flags,
                          int extra_flag_count, int dimension,
                          int min_block_nodes, vex_code_unit_t *units,
                          int max_units);

/* return 1 if compiled with HAVE_TREE_SITTER, else 0 */
int vex_has_tree_sitter(void);

/* return 1 if a tree-sitter grammar .so/.dylib is loadable for filepath */
int vex_treesitter_available(const char *filepath);

/* extract structural AST units using a dynamically loaded tree-sitter grammar;
 * returns >=0 units on success, -1 if unavailable, -2 on allocation error */
int vex_extract_treesitter_units(const char *filepath, int dimension,
                                 int min_block_nodes, vex_code_unit_t *units,
                                 int max_units);

/* fast language-agnostic normalized token n-gram and block extractor */
int vex_extract_lexer_units(const char *filepath, int dimension,
                            int min_block_tokens, vex_code_unit_t *units,
                            int max_units);

/* fingerprint an in-memory code fragment using normalized token n-grams */
int vex_extract_lexer_snippet(const char *code, size_t code_len, int dimension,
                              vex_code_unit_t *out_unit);

/* fingerprint an in-memory fragment with explicit python_mode (-1=auto,0,1) */
int vex_extract_lexer_snippet_ex(const char *code, size_t code_len,
                                 int python_mode, int dimension,
                                 vex_code_unit_t *out_unit);

/* fingerprint an in-memory fragment using path_hint or language auto-detect */
int vex_extract_lexer_snippet_for_path(const char *path_hint, const char *code,
                                       size_t code_len, int dimension,
                                       vex_code_unit_t *out_unit);

/* lightweight normalized token view for source alignment / sketch tools */
typedef struct {
  uint32_t norm_hash;
  int offset;
  int len;
  int line;
} vex_token_t;

/* tokenize source text using the language module selected by path_hint */
int vex_tokenize_source(const char *path_hint, const char *src, size_t len,
                        vex_token_t **out_toks, size_t *out_count);

/* extract ELF/object functions via objdump with symbol names, byte sizes,
 * instruction counts, and signed opcode 2/3-grams; skips stubs below min */
int vex_extract_object_units(const char *filepath, int dimension,
                             int min_instructions, vex_code_unit_t *units,
                             int max_units);

/* extract LLVM IR functions via clang with symbol names, instruction counts,
 * and signed opcode 2/3-grams; skips functions below min_instructions */
int vex_extract_llvm_units(const char *filepath, const char *const *extra_flags,
                           int extra_flag_count, int dimension,
                           int min_instructions, vex_code_unit_t *units,
                           int max_units);

/* compute per-bucket IDF weights across raw unit vectors */
void vex_compute_idf_weights(const vex_code_unit_t *units, int count,
                             int dimension, float *idf_out);

/* apply sublinear TF * IDF weights and L2-normalize unit vectors */
void vex_apply_idf_weights(vex_code_unit_t *units, int count, const float *idf);

#ifdef __cplusplus
}
#endif

#endif /* VEX_H */
