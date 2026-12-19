#include "vex_internal.h"
#include <ctype.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *const rust_extensions[] = {".rs", NULL};

static const char *const rust_keywords[] = {
    "fn",     "let",   "mut",         "pub",   "const",  "static", "struct",
    "enum",   "union", "trait",       "impl",  "mod",    "use",    "where",
    "if",     "else",  "match",       "for",   "while",  "loop",   "in",
    "return", "break", "continue",    "async", "await",  "unsafe", "move",
    "ref",    "as",    "dyn",         "type",  "extern", "crate",  "self",
    "Self",   "super", "macro_rules", NULL};

static int rust_is_ident_start(unsigned char c) {
  return isalpha(c) || c == '_';
}

static int rust_is_ident_cont(unsigned char c) {
  return isalnum(c) || c == '_';
}

/* try to scan a rust raw string: r"...", r#"..."#, br#"..."#, cr#"..."# */
static int rust_try_raw_string(const char *src, size_t len, size_t *pos,
                               int *line, int *col) {
  size_t i = *pos;
  size_t p = i;
  if ((src[p] == 'b' || src[p] == 'c') && p + 1 < len && src[p + 1] == 'r') {
    p += 2;
  } else if (src[p] == 'r') {
    p += 1;
  } else {
    return 0;
  }
  size_t hashes = 0;
  while (p < len && src[p] == '#') {
    hashes++;
    p++;
  }
  if (p >= len || src[p] != '"') {
    return 0;
  }
  p++; /* skip opening '"' */
  *col += (int)(p - i);
  while (p < len) {
    if (src[p] == '"') {
      size_t k = 0;
      while (k < hashes && p + 1 + k < len && src[p + 1 + k] == '#') {
        k++;
      }
      if (k == hashes) {
        p += 1 + hashes;
        *col += (int)(1 + hashes);
        *pos = p;
        return 1;
      }
    }
    if (src[p] == '\n') {
      (*line)++;
      *col = 1;
    } else {
      (*col)++;
    }
    p++;
  }
  *pos = p;
  return 1;
}

static size_t rust_utf8_char_len(unsigned char lead) {
  if ((lead & 0x80U) == 0) {
    return 1;
  }
  if ((lead & 0xE0U) == 0xC0U) {
    return 2;
  }
  if ((lead & 0xF0U) == 0xE0U) {
    return 3;
  }
  if ((lead & 0xF8U) == 0xF0U) {
    return 4;
  }
  return 1;
}

/* scan a rust char literal starting at '\'' (either 'x' or '\...'); returns 0
 * if this is actually a lifetime/label like 'a or 'static */
static int rust_try_char_literal(const char *src, size_t len, size_t *pos,
                                 int *col) {
  size_t i = *pos;
  if (i + 2 >= len || src[i] != '\'') {
    return 0;
  }
  if (src[i + 1] == '\\') {
    size_t p = i + 2;
    if (p < len && src[p] != '\n') {
      p++;
    }
    while (p < len && src[p] != '\'' && src[p] != '\n' && p - i <= 16) {
      p++;
    }
    if (p < len && src[p] == '\'') {
      p++;
      *col += (int)(p - i);
      *pos = p;
      return 1;
    }
    return 0;
  }
  if (src[i + 1] == '\n' || src[i + 1] == '\'') {
    return 0;
  }
  size_t cw = rust_utf8_char_len((unsigned char)src[i + 1]);
  if (i + 1 + cw < len && src[i + 1 + cw] == '\'') {
    size_t consumed = 1 + cw + 1;
    *col += (int)consumed;
    *pos = i + consumed;
    return 1;
  }
  return 0;
}

static int rust_tokenize(const char *src, size_t len, vex_tok_t **out_toks,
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
  if (len > 2 && src[0] == '#' && src[1] == '!') {
    size_t next = 2;
    while (next < len && (src[next] == ' ' || src[next] == '\t')) {
      next++;
    }
    if (next < len && src[next] != '[') {
      while (i < len && src[i] != '\n') {
        i++;
      }
    }
  }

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
    /* line comments (//, ///, //!) */
    if (c == '/' && i + 1 < len && src[i + 1] == '/') {
      while (i < len && src[i] != '\n') {
        i++;
        col++;
      }
      continue;
    }
    /* nested block comments */
    if (c == '/' && i + 1 < len && src[i + 1] == '*') {
      int depth = 1;
      i += 2;
      col += 2;
      while (i < len && depth > 0) {
        if (src[i] == '/' && i + 1 < len && src[i + 1] == '*') {
          depth++;
          i += 2;
          col += 2;
        } else if (src[i] == '*' && i + 1 < len && src[i + 1] == '/') {
          depth--;
          i += 2;
          col += 2;
        } else if (src[i] == '\n') {
          line++;
          col = 1;
          i++;
        } else {
          col++;
          i++;
        }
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

    /* raw strings: r"...", r#"..."#, br#"..."#, cr#"..."# */
    if ((c == 'r' || c == 'b' || c == 'c') &&
        rust_try_raw_string(src, len, &i, &line, &col)) {
      tok.kind = VEX_TOK_LIT;
      tok.end_line = line;
      tok.end_col = col;
      tok.len = (int)i - start_off;
      tok.norm_hash = vex_murmur3_32_bytes("STR", 3);
      toks[count++] = tok;
      continue;
    }

    /* byte char literal: b'x' or b'\n' */
    if (c == 'b' && i + 1 < len && src[i + 1] == '\'') {
      size_t qpos = i + 1;
      int qcol = col + 1;
      if (rust_try_char_literal(src, len, &qpos, &qcol)) {
        i = qpos;
        col = qcol;
        tok.kind = VEX_TOK_LIT;
        tok.end_line = line;
        tok.end_col = col;
        tok.len = (int)i - start_off;
        tok.norm_hash = vex_murmur3_32_bytes("CHR", 3);
        toks[count++] = tok;
        continue;
      }
    }

    /* regular, byte (b"..."), or C (c"...") strings */
    if (c == '"' ||
        ((c == 'b' || c == 'c') && i + 1 < len && src[i + 1] == '"')) {
      if (c != '"') {
        i++;
        col++;
      }
      i++; /* skip '"' */
      col++;
      while (i < len) {
        if (src[i] == '\\' && i + 1 < len) {
          if (src[i + 1] == '\n') {
            line++;
            col = 1;
          } else {
            col += 2;
          }
          i += 2;
          continue;
        }
        if (src[i] == '"') {
          i++;
          col++;
          break;
        }
        if (src[i] == '\n') {
          line++;
          col = 1;
          i++;
          continue;
        }
        i++;
        col++;
      }
      tok.kind = VEX_TOK_LIT;
      tok.end_line = line;
      tok.end_col = col;
      tok.len = (int)i - start_off;
      tok.norm_hash = vex_murmur3_32_bytes("STR", 3);
      toks[count++] = tok;
      continue;
    }

    /* char literals vs lifetimes / loop labels */
    if (c == '\'') {
      if (rust_try_char_literal(src, len, &i, &col)) {
        tok.kind = VEX_TOK_LIT;
        tok.end_line = line;
        tok.end_col = col;
        tok.len = (int)i - start_off;
        tok.norm_hash = vex_murmur3_32_bytes("CHR", 3);
        toks[count++] = tok;
        continue;
      }
      if (i + 1 < len && rust_is_ident_start((unsigned char)src[i + 1])) {
        i += 2;
        col += 2;
        while (i < len && rust_is_ident_cont((unsigned char)src[i])) {
          i++;
          col++;
        }
        tok.kind = VEX_TOK_LIFETIME;
        tok.end_line = line;
        tok.end_col = col;
        tok.len = (int)i - start_off;
        tok.norm_hash = vex_murmur3_32_bytes("LT", 2);
        toks[count++] = tok;
        continue;
      }
    }

    /* raw identifiers: r#ident */
    if (c == 'r' && i + 2 < len && src[i + 1] == '#' &&
        rust_is_ident_start((unsigned char)src[i + 2])) {
      i += 3;
      col += 3;
      while (i < len && rust_is_ident_cont((unsigned char)src[i])) {
        i++;
        col++;
      }
      tok.kind = VEX_TOK_IDENT;
      tok.end_line = line;
      tok.end_col = col;
      tok.len = (int)i - start_off;
      tok.norm_hash = vex_murmur3_32_bytes("ID", 2);
      toks[count++] = tok;
      continue;
    }

    /* numeric literals without swallowing '..' ranges or '.method()' */
    if (isdigit(c)) {
      while (i < len) {
        unsigned char nc = (unsigned char)src[i];
        if (isalnum(nc) || nc == '_') {
          i++;
          col++;
        } else if (nc == '.' && i + 1 < len &&
                   isdigit((unsigned char)src[i + 1])) {
          i++;
          col++;
        } else if ((nc == '+' || nc == '-') && i > (size_t)start_off &&
                   (src[i - 1] == 'e' || src[i - 1] == 'E')) {
          i++;
          col++;
        } else {
          break;
        }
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
    if (rust_is_ident_start(c)) {
      size_t start = i;
      while (i < len && rust_is_ident_cont((unsigned char)src[i])) {
        i++;
        col++;
      }
      size_t tlen = i - start;
      tok.end_line = line;
      tok.end_col = col;
      tok.len = (int)tlen;
      if (vex_kw_in_list(src + start, tlen, rust_keywords)) {
        tok.kind = VEX_TOK_KW;
        tok.norm_hash = vex_murmur3_32_bytes(src + start, tlen);
      } else {
        tok.kind = VEX_TOK_IDENT;
        tok.norm_hash = vex_murmur3_32_bytes("ID", 2);
      }
      toks[count++] = tok;
      continue;
    }

    /* punctuation and multi-char rust operators */
    size_t op_len = 1;
    if (i + 2 < len && ((c == '.' && src[i + 1] == '.' && src[i + 2] == '=') ||
                        (c == '<' && src[i + 1] == '<' && src[i + 2] == '=') ||
                        (c == '>' && src[i + 1] == '>' && src[i + 2] == '='))) {
      op_len = 3;
    } else if (i + 1 < len) {
      char n = src[i + 1];
      if ((c == '=' && (n == '=' || n == '>')) || (c == '!' && n == '=') ||
          (c == '<' && (n == '=' || n == '<')) ||
          (c == '>' && (n == '=' || n == '>')) || (c == '&' && n == '&') ||
          (c == '|' && n == '|') || (c == '-' && (n == '>' || n == '=')) ||
          (c == '+' && n == '=') || (c == '*' && n == '=') ||
          (c == '/' && n == '=') || (c == '%' && n == '=') ||
          (c == '&' && n == '=') || (c == '|' && n == '=') ||
          (c == '^' && n == '=') || (c == ':' && n == ':') ||
          (c == '.' && n == '.')) {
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
    } else if (op_len == 1 && c == '.') {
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

static void rust_copy_tok_name(const char *src, const vex_tok_t *tk, char *out,
                               size_t out_size) {
  if (!out || out_size == 0) {
    return;
  }
  size_t n = (size_t)tk->len < out_size - 1 ? (size_t)tk->len : out_size - 1;
  memcpy(out, src + tk->offset, n);
  out[n] = '\0';
}

/* advance past balanced '<...>' generic arguments, ignoring '->' / '=>' */
static size_t rust_skip_angles(const char *src, const vex_tok_t *toks,
                               size_t count, size_t idx) {
  if (idx >= count || !vex_tok_text_is(src, &toks[idx], "<")) {
    return idx;
  }
  int depth = 0;
  int delimiters = 0;
  size_t i;
  for (i = idx; i < count; i++) {
    if (toks[i].kind == VEX_TOK_LBRACE || toks[i].kind == VEX_TOK_LPAREN ||
        vex_tok_text_is(src, &toks[i], "[")) {
      delimiters++;
    } else if (toks[i].kind == VEX_TOK_RBRACE ||
               toks[i].kind == VEX_TOK_RPAREN ||
               vex_tok_text_is(src, &toks[i], "]")) {
      if (delimiters == 0) {
        break;
      }
      delimiters--;
    } else if (delimiters == 0) {
      if (toks[i].kind == VEX_TOK_SEMI) {
        break;
      }
      if (vex_tok_text_is(src, &toks[i], "<")) {
        depth++;
      } else if (vex_tok_text_is(src, &toks[i], ">")) {
        depth--;
      } else if (vex_tok_text_is(src, &toks[i], ">>")) {
        depth -= 2;
      }
      if (depth <= 0) {
        return i + 1;
      }
    }
  }
  return idx;
}

/* advance past balanced '(...)' */
static size_t rust_skip_parens(const vex_tok_t *toks, size_t count,
                               size_t idx) {
  if (idx >= count || toks[idx].kind != VEX_TOK_LPAREN) {
    return idx;
  }
  int depth = 0;
  size_t i = idx;
  while (i < count) {
    if (toks[i].kind == VEX_TOK_LPAREN) {
      depth++;
    } else if (toks[i].kind == VEX_TOK_RPAREN) {
      depth--;
      if (depth <= 0) {
        return i + 1;
      }
    }
    i++;
  }
  return count;
}

/* walk backward from 'fn' over contiguous qualifiers (pub, async, unsafe...) */
static size_t rust_fn_sig_start(const char *src, const vex_tok_t *toks,
                                size_t fn_idx) {
  size_t s = fn_idx;
  while (s > 0) {
    const vex_tok_t *prev = &toks[s - 1];
    if (toks[fn_idx].line - prev->line > 4) {
      break;
    }
    if (prev->kind == VEX_TOK_KW && (vex_tok_text_is(src, prev, "pub") ||
                                     vex_tok_text_is(src, prev, "async") ||
                                     vex_tok_text_is(src, prev, "unsafe") ||
                                     vex_tok_text_is(src, prev, "const") ||
                                     vex_tok_text_is(src, prev, "extern"))) {
      s--;
      continue;
    }
    /* extern "C" fn */
    if (prev->kind == VEX_TOK_LIT && s >= 2 && toks[s - 2].kind == VEX_TOK_KW &&
        vex_tok_text_is(src, &toks[s - 2], "extern")) {
      s -= 2;
      continue;
    }
    /* pub(crate) / pub(super) / pub(in ...) */
    if (prev->kind == VEX_TOK_RPAREN) {
      int depth = 1;
      size_t q = s - 1;
      while (q > 0 && depth > 0) {
        q--;
        if (toks[q].kind == VEX_TOK_RPAREN) {
          depth++;
        } else if (toks[q].kind == VEX_TOK_LPAREN) {
          depth--;
        }
      }
      if (depth == 0 && q > 0 && toks[q - 1].kind == VEX_TOK_KW &&
          vex_tok_text_is(src, &toks[q - 1], "pub")) {
        s = q - 1;
        continue;
      }
    }
    break;
  }
  return s;
}

/* find opening '{' of an item header starting at start_idx, or SIZE_MAX if ';'
 * terminates the declaration first */
static size_t rust_find_header_lbrace(const char *src, const vex_tok_t *toks,
                                      size_t count, size_t start_idx) {
  int pdepth = 0;
  int bdepth = 0;
  size_t i;
  for (i = start_idx; i < count; i++) {
    if (toks[i].kind == VEX_TOK_LPAREN) {
      pdepth++;
    } else if (toks[i].kind == VEX_TOK_RPAREN && pdepth > 0) {
      pdepth--;
    } else if (vex_tok_text_is(src, &toks[i], "[")) {
      bdepth++;
    } else if (vex_tok_text_is(src, &toks[i], "]") && bdepth > 0) {
      bdepth--;
    } else if (pdepth == 0 && bdepth == 0) {
      if (vex_tok_text_is(src, &toks[i], "<")) {
        size_t next = rust_skip_angles(src, toks, count, i);
        if (next > i) {
          i = next - 1;
          continue;
        }
      }
      if (toks[i].kind == VEX_TOK_LBRACE) {
        return i;
      }
      if (toks[i].kind == VEX_TOK_SEMI || toks[i].kind == VEX_TOK_RBRACE) {
        return SIZE_MAX;
      }
    }
  }
  return SIZE_MAX;
}

/* extract target type name from 'impl<T> [Trait for] Type<T> [where ...] {' */
static void rust_extract_impl_name(const char *src, const vex_tok_t *toks,
                                   size_t impl_idx, size_t lbrace_idx,
                                   char *out, size_t out_size) {
  out[0] = '\0';
  size_t p = impl_idx + 1;
  if (p < lbrace_idx && vex_tok_text_is(src, &toks[p], "<")) {
    p = rust_skip_angles(src, toks, lbrace_idx, p);
  }
  /* if 'for' appears at top-level before 'where', target type follows 'for' */
  size_t scan = p;
  int pdepth = 0;
  size_t type_start = p;
  size_t type_end = lbrace_idx;
  while (scan < lbrace_idx) {
    if (toks[scan].kind == VEX_TOK_LPAREN) {
      pdepth++;
    } else if (toks[scan].kind == VEX_TOK_RPAREN && pdepth > 0) {
      pdepth--;
    } else if (pdepth == 0) {
      if (vex_tok_text_is(src, &toks[scan], "<")) {
        size_t next = rust_skip_angles(src, toks, lbrace_idx, scan);
        if (next > scan) {
          scan = next;
          continue;
        }
      } else if (toks[scan].kind == VEX_TOK_KW) {
        if (vex_tok_text_is(src, &toks[scan], "for")) {
          type_start = scan + 1;
        } else if (vex_tok_text_is(src, &toks[scan], "where")) {
          type_end = scan;
          break;
        }
      }
    }
    scan++;
  }
  /* pick the last top-level identifier before '<' in [type_start, type_end) */
  size_t i = type_start;
  while (i < type_end) {
    if (vex_tok_text_is(src, &toks[i], "<")) {
      size_t next = rust_skip_angles(src, toks, type_end, i);
      if (next > i) {
        i = next;
        continue;
      }
    }
    if (toks[i].kind == VEX_TOK_IDENT) {
      rust_copy_tok_name(src, &toks[i], out, out_size);
    }
    i++;
  }
}

static const char *rust_control_kind(const char *src, const vex_tok_t *toks,
                                     size_t lbrace_idx) {
  if (lbrace_idx == 0) {
    return NULL;
  }
  size_t scan = lbrace_idx - 1;
  int pdepth = 0;
  size_t back = 0;
  while (back < 32) {
    if (toks[scan].kind == VEX_TOK_RPAREN) {
      pdepth++;
    } else if (toks[scan].kind == VEX_TOK_LPAREN) {
      if (pdepth > 0) {
        pdepth--;
      } else {
        break;
      }
    } else if (pdepth == 0) {
      if (toks[scan].kind == VEX_TOK_SEMI ||
          toks[scan].kind == VEX_TOK_LBRACE ||
          toks[scan].kind == VEX_TOK_RBRACE ||
          vex_tok_text_is(src, &toks[scan], "=>")) {
        break;
      }
      if (toks[scan].kind == VEX_TOK_KW) {
        if (vex_tok_text_is(src, &toks[scan], "loop") ||
            vex_tok_text_is(src, &toks[scan], "for") ||
            vex_tok_text_is(src, &toks[scan], "while")) {
          return "loop";
        }
        if (vex_tok_text_is(src, &toks[scan], "match")) {
          return "switch";
        }
        if (vex_tok_text_is(src, &toks[scan], "if") ||
            vex_tok_text_is(src, &toks[scan], "else")) {
          return NULL;
        }
      }
    }
    if (scan == 0) {
      break;
    }
    scan--;
    back++;
  }
  return NULL;
}

/* Evaluate the possible truth values of a cfg predicate with test set to
 * a known value and other configuration options unknown. */
enum { CFG_FALSE = 1, CFG_TRUE = 2, CFG_UNKNOWN = 3 };

static int rust_cfg_values(const char *src, const vex_tok_t *toks, size_t *pos,
                           size_t end, int depth, int test) {
  if (*pos >= end || depth >= 128) {
    return 0;
  }
  size_t name = (*pos)++;
  int is_test = vex_tok_text_is(src, &toks[name], "test");
  int is_all = vex_tok_text_is(src, &toks[name], "all");
  int is_any = vex_tok_text_is(src, &toks[name], "any");
  int is_not = vex_tok_text_is(src, &toks[name], "not");
  if (*pos < end && vex_tok_text_is(src, &toks[*pos], "=")) {
    *pos += (*pos + 1 < end) ? 2 : 1;
    return CFG_UNKNOWN;
  }
  if (*pos >= end || toks[*pos].kind != VEX_TOK_LPAREN) {
    if (is_test) {
      return test ? CFG_TRUE : CFG_FALSE;
    }
    if (vex_tok_text_is(src, &toks[name], "true")) {
      return CFG_TRUE;
    }
    if (vex_tok_text_is(src, &toks[name], "false")) {
      return CFG_FALSE;
    }
    return CFG_UNKNOWN;
  }
  (*pos)++;
  int values = is_all ? CFG_TRUE : CFG_FALSE;
  int children = 0;
  while (*pos < end && toks[*pos].kind != VEX_TOK_RPAREN) {
    int child = rust_cfg_values(src, toks, pos, end, depth + 1, test);
    if (!child) {
      return 0;
    }
    if (is_all) {
      values = ((values & CFG_TRUE) && (child & CFG_TRUE) ? CFG_TRUE : 0) |
               ((values | child) & CFG_FALSE);
    } else if (is_any) {
      values = ((values & CFG_FALSE) && (child & CFG_FALSE) ? CFG_FALSE : 0) |
               ((values | child) & CFG_TRUE);
    } else if (is_not) {
      values = ((child & CFG_TRUE) ? CFG_FALSE : 0) |
               ((child & CFG_FALSE) ? CFG_TRUE : 0);
    }
    children++;
    if (*pos < end && vex_tok_text_is(src, &toks[*pos], ",")) {
      (*pos)++;
    } else {
      break;
    }
  }
  if (*pos >= end || toks[*pos].kind != VEX_TOK_RPAREN) {
    return 0;
  }
  (*pos)++;
  if (is_all || is_any || (is_not && children == 1)) {
    return values;
  }
  return CFG_UNKNOWN;
}

static int rust_attr_tokens_is_test(const char *src, const vex_tok_t *toks,
                                    size_t start, size_t end) {
  if (start + 2 >= end || !vex_tok_text_is(src, &toks[start], "#")) {
    return 0;
  }
  int inner = vex_tok_text_is(src, &toks[start + 1], "!");
  size_t bracket = start + 1 + inner;
  size_t name = bracket + 1;
  if (name >= end || !vex_tok_text_is(src, &toks[bracket], "[")) {
    return 0;
  }
  if (vex_tok_text_is(src, &toks[name], "::")) {
    if (++name >= end) {
      return 0;
    }
  }
  size_t pos = name + 1;
  while (pos + 1 < end && vex_tok_text_is(src, &toks[pos], "::")) {
    name = pos + 1;
    pos += 2;
  }
  if (name == bracket + 1 && vex_tok_text_is(src, &toks[name], "cfg") &&
      pos < end && toks[pos].kind == VEX_TOK_LPAREN) {
    pos++;
    size_t start_pred = pos;
    int when_disabled = rust_cfg_values(src, toks, &pos, end, 0, 0);
    if (when_disabled != CFG_FALSE) {
      return 0;
    }
    pos = start_pred;
    int when_enabled = rust_cfg_values(src, toks, &pos, end, 0, 1);
    return (when_enabled & CFG_TRUE) != 0;
  }
  if (inner || pos >= end ||
      (!vex_tok_text_is(src, &toks[pos], "]") &&
       toks[pos].kind != VEX_TOK_LPAREN)) {
    return 0;
  }
  return vex_tok_text_is(src, &toks[name], "test") ||
         (name == bracket + 1 && vex_tok_text_is(src, &toks[name], "bench")) ||
         vex_tok_text_is(src, &toks[name], "rstest") ||
         vex_tok_text_is(src, &toks[name], "wasm_bindgen_test");
}

int vex_rust_attr_is_test(const char *src, size_t len) {
  vex_tok_t *toks = NULL;
  size_t count = 0;
  if (!rust_tokenize(src, len, &toks, &count)) {
    return 0;
  }
  int result = rust_attr_tokens_is_test(src, toks, 0, count);
  free(toks);
  return result;
}

/* Check preceding attributes using their token structure. */
static int rust_has_test_attr(const char *src, const vex_tok_t *toks,
                              size_t item_start) {
  size_t s = item_start;
  while (s > 0 && vex_tok_text_is(src, &toks[s - 1], "]")) {
    int depth = 1;
    size_t q = s - 1;
    while (q > 0 && depth > 0) {
      q--;
      if (vex_tok_text_is(src, &toks[q], "]")) {
        depth++;
      } else if (vex_tok_text_is(src, &toks[q], "[")) {
        depth--;
      }
    }
    if (depth != 0 || q == 0 || !vex_tok_text_is(src, &toks[q - 1], "#")) {
      break;
    }
    if (rust_attr_tokens_is_test(src, toks, q - 1, s)) {
      return 1;
    }
    s = q - 1;
  }
  return 0;
}

static int rust_has_inner_test_attr(const char *src, const vex_tok_t *toks,
                                    size_t count, size_t i) {
  while (i + 2 < count && vex_tok_text_is(src, &toks[i], "#") &&
         vex_tok_text_is(src, &toks[i + 1], "!") &&
         vex_tok_text_is(src, &toks[i + 2], "[")) {
    size_t end = i + 3;
    int depth = 1;
    while (end < count && depth > 0) {
      if (vex_tok_text_is(src, &toks[end], "[")) {
        depth++;
      } else if (vex_tok_text_is(src, &toks[end], "]")) {
        depth--;
      }
      end++;
    }
    if (depth == 0 && rust_attr_tokens_is_test(src, toks, i, end)) {
      return 1;
    }
    i = end;
  }
  return 0;
}

enum { RFRAME_OTHER = 0, RFRAME_CONTAINER, RFRAME_SKIP, RFRAME_FN };

typedef struct {
  size_t lbrace_idx;
  size_t sig_idx;
  int kind;
  int in_test;
  char name[128];
} rust_pending_brace_t;

static int rust_extract_units(const char *src, const vex_tok_t *toks,
                              size_t tok_count, int dimension,
                              int min_block_tokens, vex_code_unit_t *units,
                              int max_units) {
  typedef struct {
    size_t open_idx;
    size_t sig_idx;
    int kind;
    int in_test;
    char name[128];
    const char *ctrl_kind;
  } rust_frame_t;

  size_t frame_cap = 128;
  rust_frame_t *stack = malloc(frame_cap * sizeof(*stack));
  if (!stack) {
    return -2;
  }
  int sp = 0;
  int skip_depth = 0;
  int in_fn_depth = 0;
  int crate_in_test = rust_has_inner_test_attr(src, toks, tok_count, 0);
  int count = 0;
  rust_pending_brace_t pending = {.lbrace_idx = SIZE_MAX};
  size_t i;

  for (i = 0; i < tok_count && count < max_units; i++) {
    if (skip_depth == 0 && pending.lbrace_idx == SIZE_MAX &&
        toks[i].kind == VEX_TOK_KW) {
      int at_item_scope = 1;
      int scope_in_test = crate_in_test;
      int k;
      for (k = 0; k < sp; k++) {
        if (stack[k].in_test) {
          scope_in_test = 1;
        }
        if (stack[k].kind != RFRAME_CONTAINER) {
          at_item_scope = 0;
        }
      }
      if (vex_tok_text_is(src, &toks[i], "macro_rules") && i + 2 < tok_count &&
          vex_tok_text_is(src, &toks[i + 1], "!")) {
        size_t lb = rust_find_header_lbrace(src, toks, tok_count, i + 2);
        if (lb != SIZE_MAX) {
          pending = (rust_pending_brace_t){
              .lbrace_idx = lb, .sig_idx = i, .kind = RFRAME_SKIP};
        }
      } else if (at_item_scope && (vex_tok_text_is(src, &toks[i], "struct") ||
                                   vex_tok_text_is(src, &toks[i], "enum") ||
                                   vex_tok_text_is(src, &toks[i], "union"))) {
        size_t lb = rust_find_header_lbrace(src, toks, tok_count, i + 1);
        if (lb != SIZE_MAX) {
          pending = (rust_pending_brace_t){
              .lbrace_idx = lb, .sig_idx = i, .kind = RFRAME_SKIP};
        }
      } else if (at_item_scope && (vex_tok_text_is(src, &toks[i], "mod") ||
                                   vex_tok_text_is(src, &toks[i], "trait"))) {
        if (i + 1 < tok_count && toks[i + 1].kind == VEX_TOK_IDENT) {
          size_t lb = rust_find_header_lbrace(src, toks, tok_count, i + 2);
          if (lb != SIZE_MAX) {
            size_t attr_anchor = rust_fn_sig_start(src, toks, i);
            pending = (rust_pending_brace_t){
                .lbrace_idx = lb,
                .sig_idx = i,
                .kind = RFRAME_CONTAINER,
                .in_test = scope_in_test ||
                           rust_has_test_attr(src, toks, attr_anchor)};
            rust_copy_tok_name(src, &toks[i + 1], pending.name,
                               sizeof(pending.name));
            if (vex_tok_text_is(src, &toks[i], "mod") &&
                (strcmp(pending.name, "tests") == 0 ||
                 strcmp(pending.name, "test") == 0 ||
                 rust_has_inner_test_attr(src, toks, tok_count, lb + 1))) {
              pending.in_test = 1;
            }
          }
        }
      } else if (at_item_scope && vex_tok_text_is(src, &toks[i], "impl")) {
        size_t lb = rust_find_header_lbrace(src, toks, tok_count, i + 1);
        if (lb != SIZE_MAX) {
          size_t attr_anchor = rust_fn_sig_start(src, toks, i);
          pending = (rust_pending_brace_t){
              .lbrace_idx = lb,
              .sig_idx = i,
              .kind = RFRAME_CONTAINER,
              .in_test =
                  scope_in_test || rust_has_test_attr(src, toks, attr_anchor)};
          rust_extract_impl_name(src, toks, i, lb, pending.name,
                                 sizeof(pending.name));
        }
      } else if (vex_tok_text_is(src, &toks[i], "fn") && i + 1 < tok_count &&
                 toks[i + 1].kind == VEX_TOK_IDENT) {
        size_t p = i + 2;
        if (p < tok_count && vex_tok_text_is(src, &toks[p], "<")) {
          p = rust_skip_angles(src, toks, tok_count, p);
        }
        if (p < tok_count && toks[p].kind == VEX_TOK_LPAREN) {
          p = rust_skip_parens(toks, tok_count, p);
          size_t lb = rust_find_header_lbrace(src, toks, tok_count, p);
          if (lb != SIZE_MAX) {
            size_t sig_start = rust_fn_sig_start(src, toks, i);
            pending = (rust_pending_brace_t){
                .lbrace_idx = lb,
                .sig_idx = sig_start,
                .kind = RFRAME_FN,
                .in_test =
                    scope_in_test || rust_has_test_attr(src, toks, sig_start)};
            char base_name[96];
            rust_copy_tok_name(src, &toks[i + 1], base_name, sizeof(base_name));
            const char *scope = NULL;
            for (k = sp - 1; k >= 0; k--) {
              if (stack[k].kind == RFRAME_CONTAINER && stack[k].name[0]) {
                scope = stack[k].name;
                break;
              }
            }
            if (scope && at_item_scope) {
              size_t used = strlen(scope);
              if (used >= sizeof(pending.name)) {
                used = sizeof(pending.name) - 1;
              }
              memcpy(pending.name, scope, used);
              pending.name[used] = '\0';
              const char separator[] = "::";
              size_t room = sizeof(pending.name) - used - 1;
              strncat(pending.name, separator, room);
              used = strlen(pending.name);
              strncat(pending.name, base_name, sizeof(pending.name) - used - 1);
            } else {
              snprintf(pending.name, sizeof(pending.name), "%s", base_name);
            }
          }
        }
      }
    }

    if (toks[i].kind == VEX_TOK_LBRACE) {
      if (skip_depth > 0) {
        skip_depth++;
        continue;
      }
      int fkind = RFRAME_OTHER;
      int fin_test = 0;
      size_t sig = i;
      char fname[128] = {0};
      if (pending.lbrace_idx == i) {
        fkind = pending.kind;
        fin_test = pending.in_test;
        sig = pending.sig_idx;
        snprintf(fname, sizeof(fname), "%s", pending.name);
        pending.lbrace_idx = SIZE_MAX;
      } else if (sp > 0) {
        fin_test = stack[sp - 1].in_test;
      }
      if (fkind == RFRAME_SKIP) {
        skip_depth = 1;
        continue;
      }
      if ((size_t)sp == frame_cap) {
        size_t next_cap = frame_cap <= (size_t)INT_MAX / 2 &&
                                  frame_cap <= SIZE_MAX / 2 / sizeof(*stack)
                              ? frame_cap * 2
                              : 0;
        rust_frame_t *next =
            next_cap ? realloc(stack, next_cap * sizeof(*stack)) : NULL;
        if (!next) {
          vex_code_units_free(units, count);
          free(stack);
          return -2;
        }
        stack = next;
        frame_cap = next_cap;
      }
      rust_frame_t *fr = &stack[sp];
      memset(fr, 0, sizeof(*fr));
      fr->open_idx = i;
      fr->sig_idx = sig;
      fr->kind = fkind;
      fr->in_test = fin_test;
      snprintf(fr->name, sizeof(fr->name), "%s", fname);
      if (fkind == RFRAME_FN) {
        in_fn_depth++;
      } else if (in_fn_depth > 0) {
        fr->ctrl_kind = rust_control_kind(src, toks, i);
      }
      sp++;
    } else if (toks[i].kind == VEX_TOK_RBRACE) {
      if (skip_depth > 0) {
        skip_depth--;
        continue;
      }
      if (sp <= 0) {
        continue;
      }
      sp--;
      rust_frame_t *fr = &stack[sp];
      size_t span_toks = i - fr->open_idx + 1;
      int span_lines = toks[i].line - toks[fr->open_idx].line + 1;
      if (fr->kind == RFRAME_FN) {
        int rc = vex_emit_token_unit(toks, fr->sig_idx, i + 1, dimension, 0,
                                     fr->name, "fn", &units[count]);
        if (rc < 0) {
          vex_code_units_free(units, count);
          free(stack);
          return -2;
        }
        if (rc > 0) {
          units[count].is_test = fr->in_test ? 1 : 0;
          count++;
        }
        in_fn_depth--;
      } else if (in_fn_depth > 0 && min_block_tokens > 0 &&
                 (int)span_toks >= min_block_tokens && span_lines >= 3) {
        const char *enclosing_fn = "<top>";
        int k;
        for (k = sp - 1; k >= 0; k--) {
          if (stack[k].kind == RFRAME_FN && stack[k].name[0]) {
            enclosing_fn = stack[k].name;
            break;
          }
        }
        const char *bkind = fr->ctrl_kind ? fr->ctrl_kind : "block";
        int rc = vex_emit_token_unit(toks, fr->open_idx, i + 1, dimension, 0,
                                     enclosing_fn, bkind, &units[count]);
        if (rc < 0) {
          vex_code_units_free(units, count);
          free(stack);
          return -2;
        }
        if (rc > 0) {
          units[count].is_test = fr->in_test ? 1 : 0;
          count++;
        }
      }
    }
  }
  free(stack);
  return count;
}

int vex_snippet_looks_like_rust(const char *code, size_t len) {
  int score = 0;
  size_t i = 0;
  while (i < len) {
    if (code[i] == '/' && i + 1 < len && code[i + 1] == '/') {
      while (i < len && code[i] != '\n') {
        i++;
      }
      continue;
    }
    if (code[i] == '"') {
      i++;
      while (i < len && code[i] != '"') {
        if (code[i] == '\\' && i + 1 < len) {
          i += 2;
        } else {
          i++;
        }
      }
      if (i < len) {
        i++;
      }
      continue;
    }
    if ((i == 0 || !rust_is_ident_cont((unsigned char)code[i - 1])) &&
        i + 3 < len && memcmp(code + i, "fn ", 3) == 0 &&
        rust_is_ident_start((unsigned char)code[i + 3])) {
      score += 2;
      i += 3;
      continue;
    }
    if ((i == 0 || !rust_is_ident_cont((unsigned char)code[i - 1])) &&
        i + 8 <= len && memcmp(code + i, "let mut ", 8) == 0) {
      score += 2;
      i += 8;
      continue;
    }
    if ((i == 0 || !rust_is_ident_cont((unsigned char)code[i - 1])) &&
        i + 5 <= len &&
        (memcmp(code + i, "impl ", 5) == 0 ||
         memcmp(code + i, "impl<", 5) == 0)) {
      score += 2;
      i += 5;
      continue;
    }
    if ((i == 0 || !rust_is_ident_cont((unsigned char)code[i - 1])) &&
        i + 6 <= len && memcmp(code + i, "match ", 6) == 0) {
      score += 1;
      i += 6;
      continue;
    }
    if (code[i] == '=' && i + 1 < len && code[i + 1] == '>') {
      score += 1;
      i += 2;
      continue;
    }
    if (code[i] == '#' && i + 1 < len &&
        (code[i + 1] == '[' ||
         (code[i + 1] == '!' && i + 2 < len && code[i + 2] == '['))) {
      score += 2;
      i += 2;
      continue;
    }
    i++;
  }
  return score >= 2;
}

const vex_lang_ops_t vex_lang_rust = {.name = "rust",
                                      .extensions = rust_extensions,
                                      .line_based_stmts = 0,
                                      .tokenize = rust_tokenize,
                                      .extract_units = rust_extract_units};
