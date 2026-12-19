#include "vex_internal.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *const generic_keywords[] = {
    "if",       "else",      "for",    "while",  "do",       "switch",
    "case",     "default",   "return", "break",  "continue", "goto",
    "sizeof",   "struct",    "union",  "enum",   "typedef",  "const",
    "static",   "volatile",  "extern", "inline", "class",    "namespace",
    "template", "try",       "catch",  "throw",  "new",      "delete",
    "fn",       "func",      "match",  "loop",   "impl",     "trait",
    "pub",      "mut",       "let",    "var",    "defer",    "go",
    "select",   "range",     "async",  "await",  "function", "export",
    "extends",  "interface", NULL};

static int generic_tokenize(const char *src, size_t len, vex_tok_t **out_toks,
                            size_t *out_count) {
  size_t cap = 256;
  vex_tok_t *toks = malloc(cap * sizeof(*toks));
  if (!toks) {
    return 0;
  }
  size_t count = 0;
  int line = 1;
  int col = 1;
  size_t i = 0;

  while (i < len) {
    unsigned char c = (unsigned char)src[i];
    if (c == ' ' || c == '\t' || c == '\r' || c == '\f' || c == '\v') {
      i++;
      col++;
      continue;
    }
    if (c == '\n') {
      i++;
      line++;
      col = 1;
      continue;
    }
    /* line comments */
    if (c == '/' && i + 1 < len && src[i + 1] == '/') {
      while (i < len && src[i] != '\n') {
        i++;
        col++;
      }
      continue;
    }
    /* block comments */
    if (c == '/' && i + 1 < len && src[i + 1] == '*') {
      i += 2;
      col += 2;
      while (i + 1 < len && !(src[i] == '*' && src[i + 1] == '/')) {
        if (src[i] == '\n') {
          line++;
          col = 1;
        } else {
          col++;
        }
        i++;
      }
      if (i + 1 < len) {
        i += 2;
        col += 2;
      } else {
        i = len;
      }
      continue;
    }

    if (count == cap) {
      if (cap > SIZE_MAX / 2 / sizeof(*toks)) {
        free(toks);
        return 0;
      }
      size_t ncap = cap * 2;
      vex_tok_t *nt = realloc(toks, ncap * sizeof(*nt));
      if (!nt) {
        free(toks);
        return 0;
      }
      toks = nt;
      cap = ncap;
    }

    int start_line = line;
    int start_col = col;
    int start_off = (int)i;
    vex_tok_t tok = {0};
    tok.line = start_line;
    tok.col = start_col;
    tok.offset = start_off;

    /* string, char, and backtick raw literals */
    if (c == '"' || c == '\'' || c == '`') {
      char q = (char)c;
      i++;
      col++;
      int lit_end_line = line;
      int lit_end_col = col;
      while (i < len) {
        if (src[i] == '\\' && i + 1 < len) {
          if (src[i + 1] == '\n') {
            line++;
            col = 1;
          } else {
            col += 2;
          }
          i += 2;
          lit_end_line = line;
          lit_end_col = col;
          continue;
        }
        if (src[i] == '\n') {
          if (q != '`') {
            lit_end_line = line;
            lit_end_col = col;
            line++;
            col = 1;
            i++;
            break;
          }
          line++;
          col = 1;
          i++;
          lit_end_line = line;
          lit_end_col = col;
          continue;
        }
        if (src[i] == q) {
          i++;
          col++;
          lit_end_line = line;
          lit_end_col = col;
          break;
        }
        i++;
        col++;
        lit_end_line = line;
        lit_end_col = col;
      }
      tok.kind = VEX_TOK_LIT;
      tok.end_line = lit_end_line;
      tok.end_col = lit_end_col;
      tok.len = (int)i - start_off;
      tok.norm_hash = vex_murmur3_32_bytes(q == '\'' ? "CHR" : "STR", 3);
      toks[count++] = tok;
      continue;
    }

    /* numeric literals */
    if (isdigit(c)) {
      while (i < len && (isalnum((unsigned char)src[i]) || src[i] == '_' ||
                         src[i] == '.' || src[i] == '\'')) {
        i++;
        col++;
      }
      tok.kind = VEX_TOK_LIT;
      tok.end_line = line;
      tok.end_col = col;
      tok.len = (int)i - start_off;
      tok.norm_hash = vex_murmur3_32_bytes("NUM", 3);
      toks[count++] = tok;
      continue;
    }

    /* identifiers and keywords */
    if (isalpha(c) || c == '_') {
      size_t start = i;
      while (i < len && (isalnum((unsigned char)src[i]) || src[i] == '_')) {
        i++;
        col++;
      }
      size_t tlen = i - start;
      tok.end_line = line;
      tok.end_col = col;
      tok.len = (int)tlen;
      if (vex_kw_in_list(src + start, tlen, generic_keywords)) {
        tok.kind = VEX_TOK_KW;
        tok.norm_hash = vex_murmur3_32_bytes(src + start, tlen);
      } else {
        tok.kind = VEX_TOK_IDENT;
        tok.norm_hash = vex_murmur3_32_bytes("ID", 2);
      }
      toks[count++] = tok;
      continue;
    }

    /* punctuation and multi-char operators */
    size_t op_len = 1;
    if (i + 1 < len) {
      char n = src[i + 1];
      if ((c == '=' && n == '=') || (c == '!' && n == '=') ||
          (c == '<' && (n == '=' || n == '<')) ||
          (c == '>' && (n == '=' || n == '>')) || (c == '&' && n == '&') ||
          (c == '|' && n == '|') || (c == '-' && (n == '>' || n == '-')) ||
          (c == '+' && (n == '+' || n == '=')) || (c == '-' && n == '=') ||
          (c == '*' && n == '=') || (c == '/' && n == '=') ||
          (c == '%' && n == '=') || (c == '&' && n == '=') ||
          (c == '|' && n == '=') || (c == '^' && n == '=') ||
          (c == ':' && (n == ':' || n == '='))) {
        op_len = 2;
      }
    }
    tok.len = (int)op_len;
    if (op_len == 1 && c == '{') {
      tok.kind = VEX_TOK_LBRACE;
    } else if (op_len == 1 && c == '}') {
      tok.kind = VEX_TOK_RBRACE;
    } else if (op_len == 1 && c == '(') {
      tok.kind = VEX_TOK_LPAREN;
    } else if (op_len == 1 && c == ')') {
      tok.kind = VEX_TOK_RPAREN;
    } else if (op_len == 1 && c == ';') {
      tok.kind = VEX_TOK_SEMI;
    } else if ((op_len == 1 && c == '.') ||
               (op_len == 2 && c == '-' && src[i + 1] == '>')) {
      tok.kind = VEX_TOK_DOT;
    } else {
      tok.kind = VEX_TOK_OP;
    }
    tok.norm_hash = vex_murmur3_32_bytes(src + i, op_len);
    i += op_len;
    col += (int)op_len;
    tok.end_line = line;
    tok.end_col = col;
    toks[count++] = tok;
  }

  vex_refine_ident_tokens(toks, count);
  *out_toks = toks;
  *out_count = count;
  return 1;
}

static int generic_extract_fn_name(const char *src, const vex_tok_t *toks,
                                   size_t lbrace_idx, char *out,
                                   size_t out_size) {
  /* scan backward from '{' for matching ')' -> '(' -> identifier */
  size_t p = lbrace_idx;
  int paren_depth = 0;
  size_t limit = lbrace_idx > 32 ? lbrace_idx - 32 : 0;
  while (p > limit) {
    p--;
    if (toks[p].kind == VEX_TOK_SEMI || toks[p].kind == VEX_TOK_LBRACE ||
        toks[p].kind == VEX_TOK_RBRACE) {
      break;
    }
    if (toks[p].kind == VEX_TOK_RPAREN) {
      paren_depth = 1;
      while (p > 0 && paren_depth > 0) {
        p--;
        if (toks[p].kind == VEX_TOK_RPAREN) {
          paren_depth++;
        } else if (toks[p].kind == VEX_TOK_LPAREN) {
          paren_depth--;
        }
      }
      if (paren_depth == 0 && p > 0 && toks[p - 1].kind == VEX_TOK_IDENT) {
        const vex_tok_t *id = &toks[p - 1];
        size_t n =
            (size_t)id->len < out_size - 1 ? (size_t)id->len : out_size - 1;
        memcpy(out, src + id->offset, n);
        out[n] = '\0';
        return 1;
      }
      break;
    }
  }
  return 0;
}

static const char *generic_control_kind(const char *src, const vex_tok_t *toks,
                                        size_t lbrace_idx) {
  if (lbrace_idx == 0) {
    return NULL;
  }
  size_t p = lbrace_idx - 1;
  if (toks[p].kind == VEX_TOK_KW) {
    if (vex_tok_text_is(src, &toks[p], "do") ||
        vex_tok_text_is(src, &toks[p], "loop")) {
      return "loop";
    }
    return NULL;
  }
  if (toks[p].kind == VEX_TOK_RPAREN) {
    int depth = 1;
    while (p > 0 && depth > 0) {
      p--;
      if (toks[p].kind == VEX_TOK_RPAREN) {
        depth++;
      } else if (toks[p].kind == VEX_TOK_LPAREN) {
        depth--;
      }
    }
    if (depth == 0 && p > 0 && toks[p - 1].kind == VEX_TOK_KW) {
      if (vex_tok_text_is(src, &toks[p - 1], "for") ||
          vex_tok_text_is(src, &toks[p - 1], "while")) {
        return "loop";
      }
      if (vex_tok_text_is(src, &toks[p - 1], "switch")) {
        return "switch";
      }
    }
  } else {
    /* go/rust style: for x := range y { ... } or match x { ... } */
    size_t scan = p;
    size_t back = 0;
    while (back < 16) {
      if (toks[scan].kind == VEX_TOK_SEMI ||
          toks[scan].kind == VEX_TOK_LBRACE ||
          toks[scan].kind == VEX_TOK_RBRACE) {
        break;
      }
      if (toks[scan].kind == VEX_TOK_KW) {
        if (vex_tok_text_is(src, &toks[scan], "for") ||
            vex_tok_text_is(src, &toks[scan], "while")) {
          return "loop";
        }
        if (vex_tok_text_is(src, &toks[scan], "switch") ||
            vex_tok_text_is(src, &toks[scan], "match")) {
          return "switch";
        }
      }
      if (scan == 0) {
        break;
      }
      scan--;
      back++;
    }
  }
  return NULL;
}

static int generic_is_container_brace(const char *src, const vex_tok_t *toks,
                                      size_t lbrace_idx) {
  size_t scan = lbrace_idx;
  size_t back = 0;
  while (scan > 0 && back < 12) {
    scan--;
    back++;
    if (toks[scan].kind == VEX_TOK_SEMI || toks[scan].kind == VEX_TOK_LBRACE ||
        toks[scan].kind == VEX_TOK_RBRACE ||
        toks[scan].kind == VEX_TOK_RPAREN) {
      break;
    }
    if (toks[scan].kind == VEX_TOK_KW &&
        (vex_tok_text_is(src, &toks[scan], "class") ||
         vex_tok_text_is(src, &toks[scan], "namespace") ||
         vex_tok_text_is(src, &toks[scan], "impl") ||
         vex_tok_text_is(src, &toks[scan], "trait") ||
         vex_tok_text_is(src, &toks[scan], "interface") ||
         vex_tok_text_is(src, &toks[scan], "struct") ||
         vex_tok_text_is(src, &toks[scan], "enum"))) {
      return 1;
    }
  }
  return 0;
}

static int generic_extract_units(const char *src, const vex_tok_t *toks,
                                 size_t tok_count, int dimension,
                                 int min_block_tokens, vex_code_unit_t *units,
                                 int max_units) {
  typedef struct {
    size_t open_idx;
    size_t sig_idx;
    int is_fn;
    int is_container;
    char fn_name[128];
    const char *ctrl_kind;
  } brace_frame_t;

  brace_frame_t stack[128];
  int sp = 0;
  int in_fn_depth = 0;
  int count = 0;
  char current_fn[128] = "<top>";
  size_t i;
  for (i = 0; i < tok_count && count < max_units; i++) {
    if (toks[i].kind == VEX_TOK_LBRACE) {
      if (sp >= (int)(sizeof(stack) / sizeof(stack[0]))) {
        sp++;
        continue;
      }
      brace_frame_t *fr = &stack[sp];
      memset(fr, 0, sizeof(*fr));
      fr->open_idx = i;
      fr->sig_idx = i;
      int container_only = 1;
      int k;
      for (k = 0; k < sp; k++) {
        if (!stack[k].is_container) {
          container_only = 0;
          break;
        }
      }
      if (container_only) {
        if (generic_is_container_brace(src, toks, i)) {
          fr->is_container = 1;
        } else if (generic_extract_fn_name(src, toks, i, fr->fn_name,
                                           sizeof(fr->fn_name))) {
          fr->is_fn = 1;
          /* include preceding signature tokens back to previous ';' or '}' */
          size_t s = i;
          while (s > 0 && toks[s - 1].kind != VEX_TOK_SEMI &&
                 toks[s - 1].kind != VEX_TOK_RBRACE &&
                 toks[s - 1].kind != VEX_TOK_LBRACE &&
                 toks[i].line - toks[s - 1].line <= 6) {
            s--;
          }
          fr->sig_idx = s;
          snprintf(current_fn, sizeof(current_fn), "%s", fr->fn_name);
          in_fn_depth++;
        }
      } else if (in_fn_depth > 0) {
        fr->ctrl_kind = generic_control_kind(src, toks, i);
      }
      sp++;
    } else if (toks[i].kind == VEX_TOK_RBRACE && sp > 0) {
      sp--;
      if (sp >= (int)(sizeof(stack) / sizeof(stack[0]))) {
        continue;
      }
      brace_frame_t *fr = &stack[sp];
      size_t span_toks = i - fr->open_idx + 1;
      int span_lines = toks[i].line - toks[fr->open_idx].line + 1;
      if (fr->is_fn) {
        int rc = vex_emit_token_unit(toks, fr->sig_idx, i + 1, dimension, 0,
                                     fr->fn_name, "fn", &units[count]);
        if (rc < 0) {
          vex_code_units_free(units, count);
          return -2;
        }
        if (rc > 0) {
          count++;
        }
        in_fn_depth--;
        if (in_fn_depth == 0) {
          snprintf(current_fn, sizeof(current_fn), "<top>");
        }
      } else if (in_fn_depth > 0 && min_block_tokens > 0 &&
                 (int)span_toks >= min_block_tokens && span_lines >= 3) {
        const char *bkind = fr->ctrl_kind ? fr->ctrl_kind : "block";
        int rc = vex_emit_token_unit(toks, fr->open_idx, i + 1, dimension, 0,
                                     current_fn, bkind, &units[count]);
        if (rc < 0) {
          vex_code_units_free(units, count);
          return -2;
        }
        if (rc > 0) {
          count++;
        }
      }
    }
  }
  return count;
}

const vex_lang_ops_t vex_lang_generic = {.name = "generic",
                                         .extensions = NULL,
                                         .line_based_stmts = 0,
                                         .tokenize = generic_tokenize,
                                         .extract_units =
                                             generic_extract_units};
