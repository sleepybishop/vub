#include "vex_internal.h"
#include <ctype.h>
#include <stdlib.h>
#include <string.h>

static const char *const py_extensions[] = {".py", NULL};

static const char *const py_keywords[] = {
    "if",       "else",  "elif",   "for",    "while",    "return",  "break",
    "continue", "def",   "class",  "try",    "except",   "finally", "with",
    "yield",    "raise", "import", "from",   "pass",     "lambda",  "async",
    "await",    "match", "case",   "as",     "in",       "not",     "and",
    "or",       "is",    "del",    "global", "nonlocal", "assert",  NULL};

static int py_tokenize(const char *src, size_t len, vex_tok_t **out_toks,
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
    /* python line comments */
    if (c == '#') {
      while (i < len && src[i] != '\n') {
        i++;
        col++;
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

    /* single and triple-quoted strings */
    if (c == '"' || c == '\'') {
      char q = (char)c;
      if (i + 2 < len && src[i + 1] == q && src[i + 2] == q) {
        i += 3;
        col += 3;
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
          if (src[i] == q && i + 2 < len && src[i + 1] == q &&
              src[i + 2] == q) {
            i += 3;
            col += 3;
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
          lit_end_line = line;
          lit_end_col = col;
          line++;
          col = 1;
          i++;
          break;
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
                         src[i] == '.')) {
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
      if (vex_kw_in_list(src + start, tlen, py_keywords)) {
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
          (c == '>' && (n == '=' || n == '>')) || (c == '/' && n == '/') ||
          (c == '*' && n == '*') || (c == '-' && n == '>') ||
          (c == '+' && n == '=') || (c == '-' && n == '=') ||
          (c == '*' && n == '=') || (c == '/' && n == '=') ||
          (c == '%' && n == '=') || (c == '&' && n == '=') ||
          (c == '|' && n == '=') || (c == '^' && n == '=') ||
          (c == ':' && n == '=')) {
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

static int py_extract_units(const char *src, const vex_tok_t *toks,
                            size_t tok_count, int dimension,
                            int min_block_tokens, vex_code_unit_t *units,
                            int max_units) {
  (void)min_block_tokens;
  int count = 0;
  size_t i;
  for (i = 0; i < tok_count && count < max_units; i++) {
    if (toks[i].kind != VEX_TOK_KW || !vex_tok_text_is(src, &toks[i], "def")) {
      continue;
    }
    if (i + 1 >= tok_count || toks[i + 1].kind != VEX_TOK_IDENT) {
      continue;
    }
    size_t start_idx = i;
    if (i > 0 && toks[i - 1].line == toks[i].line &&
        vex_tok_text_is(src, &toks[i - 1], "async")) {
      start_idx = i - 1;
    }
    int def_col = toks[start_idx].col;
    int header_line = toks[i].line;
    char fn_name[128] = {0};
    size_t n = (size_t)toks[i + 1].len < sizeof(fn_name) - 1
                   ? (size_t)toks[i + 1].len
                   : sizeof(fn_name) - 1;
    memcpy(fn_name, src + toks[i + 1].offset, n);
    fn_name[n] = '\0';

    int depth = 0;
    int seen_colon = 0;
    size_t end = i + 2;
    while (end < tok_count) {
      if (seen_colon && depth == 0 && toks[end].line > header_line &&
          toks[end].col <= def_col) {
        break;
      }
      if (toks[end].kind == VEX_TOK_LPAREN ||
          toks[end].kind == VEX_TOK_LBRACE ||
          (toks[end].kind == VEX_TOK_OP &&
           vex_tok_text_is(src, &toks[end], "["))) {
        depth++;
      } else if (toks[end].kind == VEX_TOK_RPAREN ||
                 toks[end].kind == VEX_TOK_RBRACE ||
                 (toks[end].kind == VEX_TOK_OP &&
                  vex_tok_text_is(src, &toks[end], "]"))) {
        if (depth > 0) {
          depth--;
        }
      } else if (!seen_colon && depth == 0 && toks[end].kind == VEX_TOK_OP &&
                 vex_tok_text_is(src, &toks[end], ":")) {
        seen_colon = 1;
        header_line = toks[end].line;
      }
      end++;
    }
    if (end > i + 2) {
      int rc = vex_emit_token_unit(toks, start_idx, end, dimension, 1, fn_name,
                                   "fn", &units[count]);
      if (rc < 0) {
        vex_code_units_free(units, count);
        return -2;
      }
      if (rc > 0) {
        count++;
      }
    }
  }
  return count;
}

int vex_snippet_looks_like_python(const char *code, size_t len) {
  int has_c_preproc = 0;
  int has_semi_eol = 0;
  int has_brace = 0;
  int has_py_def = 0;
  int has_py_colon = 0;
  int has_triple_quote = 0;
  int in_block_comment = 0;
  char in_str = 0;
  char in_triple = 0;

  size_t i = 0;
  while (i < len) {
    size_t ls = i;
    while (i < len && code[i] != '\n') {
      i++;
    }
    size_t le = i;
    if (i < len && code[i] == '\n') {
      i++;
    }

    int line_start_clear = (!in_block_comment && !in_str && !in_triple);
    size_t p = ls;
    while (p < le && (code[p] == ' ' || code[p] == '\t' || code[p] == '\r')) {
      p++;
    }
    if (line_start_clear && p < le) {
      size_t rem = le - p;
      const char *s = code + p;
      if ((rem >= 8 && memcmp(s, "#include", 8) == 0) ||
          (rem >= 7 && memcmp(s, "#define", 7) == 0) ||
          (rem >= 6 && memcmp(s, "#ifdef", 6) == 0) ||
          (rem >= 7 && memcmp(s, "#ifndef", 7) == 0) ||
          (rem >= 7 && memcmp(s, "#pragma", 7) == 0) ||
          (rem >= 6 && memcmp(s, "#endif", 6) == 0)) {
        has_c_preproc = 1;
      }
      if ((rem > 4 && memcmp(s, "def ", 4) == 0 &&
           (isalpha((unsigned char)s[4]) || s[4] == '_')) ||
          (rem > 10 && memcmp(s, "async def ", 10) == 0 &&
           (isalpha((unsigned char)s[10]) || s[10] == '_')) ||
          (rem > 5 && memcmp(s, "elif ", 5) == 0)) {
        has_py_def = 1;
      }
    }

    /* scan line tracking comments and string literals */
    char last_code_ch = 0;
    size_t j = ls;
    while (j < le) {
      char ch = code[j];
      if (in_block_comment) {
        if (ch == '*' && j + 1 < le && code[j + 1] == '/') {
          in_block_comment = 0;
          j += 2;
        } else {
          j++;
        }
        continue;
      }
      if (in_triple) {
        if (ch == '\\' && j + 1 < le) {
          j += 2;
          continue;
        }
        if (ch == in_triple && j + 2 < le && code[j + 1] == in_triple &&
            code[j + 2] == in_triple) {
          in_triple = 0;
          j += 3;
          continue;
        }
        j++;
        continue;
      }
      if (in_str) {
        if (ch == '\\' && j + 1 < le) {
          j += 2;
          continue;
        }
        if (ch == in_str) {
          in_str = 0;
        }
        j++;
        continue;
      }
      if (ch == '/' && j + 1 < le && code[j + 1] == '/') {
        int py_div = (j + 2 < le && code[j + 2] == '=') ||
                     isalnum((unsigned char)last_code_ch) ||
                     last_code_ch == '_' || last_code_ch == ']';
        if (py_div) {
          j += 2;
          continue;
        }
        break;
      }
      if (ch == '/' && j + 1 < le && code[j + 1] == '*') {
        in_block_comment = 1;
        j += 2;
        continue;
      }
      if (ch == '#') {
        break;
      }
      if ((ch == '"' || ch == '\'') && j + 2 < le && code[j + 1] == ch &&
          code[j + 2] == ch) {
        has_triple_quote = 1;
        in_triple = ch;
        j += 3;
        continue;
      }
      if (ch == '"' || ch == '\'' || ch == '`') {
        in_str = ch;
        j++;
        continue;
      }
      if (ch == '{') {
        has_brace = 1;
      }
      if (ch != ' ' && ch != '\t' && ch != '\r') {
        last_code_ch = ch;
      }
      j++;
    }
    if (in_str && in_str != '`') {
      in_str = 0;
    }
    if (last_code_ch == ';') {
      has_semi_eol = 1;
    } else if (line_start_clear && last_code_ch == ':' && p < le) {
      size_t rem = le - p;
      const char *s = code + p;
      if ((rem > 3 && memcmp(s, "if ", 3) == 0) ||
          (rem > 4 && memcmp(s, "for ", 4) == 0) ||
          (rem > 6 && memcmp(s, "while ", 6) == 0) ||
          (rem > 5 && memcmp(s, "with ", 5) == 0) ||
          (rem > 6 && memcmp(s, "class ", 6) == 0) ||
          (rem >= 4 && memcmp(s, "try:", 4) == 0) ||
          (rem >= 5 && memcmp(s, "else:", 5) == 0) ||
          (rem >= 7 && memcmp(s, "except", 6) == 0)) {
        has_py_colon = 1;
      }
    }
  }
  if (has_c_preproc || has_semi_eol) {
    return 0;
  }
  return has_py_def || has_triple_quote || (!has_brace && has_py_colon);
}

const vex_lang_ops_t vex_lang_py = {.name = "python",
                                    .extensions = py_extensions,
                                    .line_based_stmts = 1,
                                    .tokenize = py_tokenize,
                                    .extract_units = py_extract_units};
