#ifndef VEX_INTERNAL_H
#define VEX_INTERNAL_H

#include "vex.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/types.h>

/* shared normalized token kinds across language lexers */
typedef enum {
  VEX_TOK_IDENT = 1,
  VEX_TOK_KW,
  VEX_TOK_OP,
  VEX_TOK_LBRACE,
  VEX_TOK_RBRACE,
  VEX_TOK_LPAREN,
  VEX_TOK_RPAREN,
  VEX_TOK_SEMI,
  VEX_TOK_LIT,
  VEX_TOK_DOT,
  VEX_TOK_LIFETIME
} vex_tok_kind_t;

typedef struct {
  uint32_t norm_hash;
  uint8_t kind;
  int line;
  int col;
  int end_line;
  int end_col;
  int offset;
  int len;
} vex_tok_t;

typedef struct vex_lang_ops {
  const char *name;
  const char *const *extensions;
  int line_based_stmts;
  int (*tokenize)(const char *src, size_t len, vex_tok_t **out_toks,
                  size_t *out_count);
  int (*extract_units)(const char *src, const vex_tok_t *toks, size_t tok_count,
                       int dimension, int min_block_tokens,
                       vex_code_unit_t *units, int max_units);
} vex_lang_ops_t;

/* core hashing, vector, process, and I/O helpers (vex.c) */
uint32_t vex_murmur3_32_bytes(const void *data, size_t len);
uint32_t vex_murmur3_32_lower(const char *str);
uint32_t vex_mix_hash_pair(uint32_t a, uint32_t b);
void vex_add_signed_feature(float *vector, int dimension, uint32_t hash,
                            float weight);
int vex_count_unique_buckets(const float *vector, int dimension);
void vex_normalize_vector(float *vector, int dimension);
int vex_valid_parse_args(const char *filepath, int dimension,
                         const vex_segment_t *segments, int max_segments);
void vex_free_emitted_segments(vex_segment_t *segments, int count);
int vex_emit_segment(vex_segment_t *seg, float *vector, int dimension,
                     int start_offset, int end_offset, int start_line,
                     int start_col, int end_line, int end_col, const char *tag);
FILE *vex_safe_popen_read(char *const argv[], pid_t *pid_out);
int vex_safe_pclose(FILE *f, pid_t pid);
int vex_read_line(FILE *f, char **buf, size_t *cap);
char *vex_strndup_local(const char *s, size_t n);

/* shared token and opcode unit emitters (vex.c) */
int vex_tok_text_is(const char *src, const vex_tok_t *tk, const char *word);
int vex_kw_in_list(const char *s, size_t n, const char *const *kws);
void vex_refine_ident_tokens(vex_tok_t *toks, size_t count);
int vex_emit_token_unit(const vex_tok_t *toks, size_t start_idx, size_t end_idx,
                        int dimension, int line_based_stmts, const char *name,
                        const char *kind, vex_code_unit_t *unit);
int vex_push_opcode_hash(uint32_t **ops, int *count, int *cap, uint32_t h);
int vex_opcode_emit_unit(const uint32_t *ops, int op_count, int dimension,
                         int byte_size, const char *name, const char *kind,
                         int min_instructions, vex_code_unit_t *unit);

/* language modules and registry */
extern const vex_lang_ops_t vex_lang_py;
extern const vex_lang_ops_t vex_lang_rust;
extern const vex_lang_ops_t vex_lang_generic;

int vex_snippet_looks_like_python(const char *code, size_t len);
int vex_rust_attr_is_test(const char *src, size_t len);
int vex_snippet_looks_like_rust(const char *code, size_t len);
const vex_lang_ops_t *vex_lang_for_path(const char *filepath);

#endif /* VEX_INTERNAL_H */
