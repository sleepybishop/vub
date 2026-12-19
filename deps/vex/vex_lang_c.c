#include "vex_internal.h"
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

/* structural JSON tokenizer for stack-bounded AST walks */
typedef struct {
  const char *text;
  size_t length;
  size_t next;
  size_t parent;
  char type;
  uint8_t is_key;
} json_token_t;

typedef struct {
  const char *cursor;
  json_token_t *tokens;
  size_t count;
  size_t capacity;
  int allocation_failed;
} json_parser_t;

static void json_whitespace(json_parser_t *parser) {
  while (*parser->cursor == ' ' || *parser->cursor == '\n' ||
         *parser->cursor == '\r' || *parser->cursor == '\t') {
    parser->cursor++;
  }
}

static int json_value(json_parser_t *parser) {
  enum {
    JSON_VALUE,
    JSON_KEY,
    JSON_OBJECT_FIRST,
    JSON_ARRAY_FIRST,
    JSON_AFTER_VALUE
  } state = JSON_VALUE;
  size_t parent = SIZE_MAX;
  for (;;) {
    json_whitespace(parser);
    if (state == JSON_AFTER_VALUE || state == JSON_OBJECT_FIRST ||
        state == JSON_ARRAY_FIRST) {
      if (parent == SIZE_MAX) {
        return 1;
      }
      char container = parser->tokens[parent].type;
      char close = container == '{' ? '}' : ']';
      if (*parser->cursor == close) {
        parser->cursor++;
        parser->tokens[parent].next = parser->count;
        parent = parser->tokens[parent].parent;
        state = JSON_AFTER_VALUE;
        continue;
      }
      if (state == JSON_AFTER_VALUE) {
        if (*parser->cursor != ',') {
          return 0;
        }
        parser->cursor++;
        json_whitespace(parser);
      }
      state = container == '{' ? JSON_KEY : JSON_VALUE;
    }
    int key = state == JSON_KEY;
    char type = *parser->cursor;
    if (key && type != '"') {
      return 0;
    }
    if (parser->count == parser->capacity) {
      size_t capacity = parser->capacity ? parser->capacity * 2 : 256;
      if (capacity < parser->capacity ||
          capacity > SIZE_MAX / sizeof(*parser->tokens)) {
        parser->allocation_failed = 1;
        return 0;
      }
      json_token_t *tokens =
          realloc(parser->tokens, capacity * sizeof(*tokens));
      if (!tokens) {
        parser->allocation_failed = 1;
        return 0;
      }
      parser->tokens = tokens;
      parser->capacity = capacity;
    }
    size_t index = parser->count++;
    const char *start = parser->cursor;
    parser->tokens[index] = (json_token_t){
        .text = start, .type = type, .parent = parent, .is_key = (uint8_t)key};
    if (type == '{' || type == '[') {
      parent = index;
      parser->cursor++;
      state = type == '{' ? JSON_OBJECT_FIRST : JSON_ARRAY_FIRST;
      continue;
    }
    if (type == '"') {
      parser->cursor++;
      start = parser->cursor;
      while (*parser->cursor && *parser->cursor != '"') {
        unsigned char c = (unsigned char)*parser->cursor++;
        if (c < 0x20) {
          return 0;
        }
        if (c == '\\') {
          char escape = *parser->cursor;
          if (!escape) {
            return 0;
          }
          parser->cursor++;
          if (escape == 'u') {
            int i;
            for (i = 0; i < 4; i++) {
              if (!isxdigit((unsigned char)*parser->cursor)) {
                return 0;
              }
              parser->cursor++;
            }
          } else if (!strchr("\"\\/bfnrt", escape)) {
            return 0;
          }
        }
      }
      if (*parser->cursor != '"') {
        return 0;
      }
      parser->tokens[index].text = start;
      parser->tokens[index].length = (size_t)(parser->cursor - start);
      parser->cursor++;
    } else if (type == 't' || type == 'f' || type == 'n') {
      const char *literal = type == 't'   ? "true"
                            : type == 'f' ? "false"
                                          : "null";
      size_t length = strlen(literal);
      if (strncmp(parser->cursor, literal, length) != 0) {
        return 0;
      }
      parser->cursor += length;
    } else {
      if (*parser->cursor == '-') {
        parser->cursor++;
      }
      if (*parser->cursor == '0') {
        parser->cursor++;
      } else {
        if (*parser->cursor < '1' || *parser->cursor > '9') {
          return 0;
        }
        while (isdigit((unsigned char)*parser->cursor)) {
          parser->cursor++;
        }
      }
      if (*parser->cursor == '.') {
        parser->cursor++;
        if (!isdigit((unsigned char)*parser->cursor)) {
          return 0;
        }
        while (isdigit((unsigned char)*parser->cursor)) {
          parser->cursor++;
        }
      }
      if (*parser->cursor == 'e' || *parser->cursor == 'E') {
        parser->cursor++;
        if (*parser->cursor == '+' || *parser->cursor == '-') {
          parser->cursor++;
        }
        if (!isdigit((unsigned char)*parser->cursor)) {
          return 0;
        }
        while (isdigit((unsigned char)*parser->cursor)) {
          parser->cursor++;
        }
      }
    }
    parser->tokens[index].next = parser->count;
    if (key) {
      json_whitespace(parser);
      if (*parser->cursor != ':') {
        return 0;
      }
      parser->cursor++;
      state = JSON_VALUE;
    } else {
      state = JSON_AFTER_VALUE;
    }
  }
}

static int json_string_is(const json_token_t *token, const char *value) {
  return token->type == '"' && token->length == strlen(value) &&
         memcmp(token->text, value, token->length) == 0;
}

static size_t json_property(const json_token_t *tokens, size_t object,
                            const char *key) {
  size_t end = tokens[object].next;
  if (tokens[object].type != '{') {
    return end;
  }
  size_t i;
  for (i = object + 1; i < end;) {
    size_t value = i + 1;
    if (json_string_is(&tokens[i], key)) {
      return value;
    }
    i = tokens[value].next;
  }
  return end;
}

static size_t ast_next(const json_token_t *tokens, size_t node, size_t root,
                       int descend) {
  if (descend) {
    size_t inner = json_property(tokens, node, "inner");
    if (inner < tokens[node].next && tokens[inner].type == '[' &&
        inner + 1 < tokens[inner].next) {
      return inner + 1;
    }
  }
  while (node != root) {
    size_t siblings = tokens[node].parent;
    if (tokens[node].next < tokens[siblings].next) {
      return tokens[node].next;
    }
    node = tokens[siblings].parent;
  }
  return tokens[root].next;
}

static int json_int_value(const json_token_t *token, int *out) {
  if (!token || !token->text || !isdigit((unsigned char)token->text[0])) {
    return 0;
  }
  char *end = NULL;
  errno = 0;
  long value = strtol(token->text, &end, 10);
  if (errno == ERANGE || end == token->text || value < 0 || value > INT_MAX) {
    return 0;
  }
  *out = (int)value;
  return 1;
}

typedef struct {
  size_t cursor;
  int in_main;
  int line;
} ast_loc_state_t;

typedef struct {
  int valid;
  int in_main;
  int offset;
  int line;
  int col;
  int tok_len;
  int from_macro;
} ast_loc_point_t;

typedef struct {
  char *data;
  size_t len;
} ast_source_t;

static int ast_point_end_offset(const ast_loc_point_t *pt) {
  if (pt->tok_len > 0 && pt->offset <= INT_MAX - pt->tok_len) {
    return pt->offset + pt->tok_len;
  }
  return pt->offset;
}

static void ast_source_advance_char(char c, int *line, int *col) {
  if (c == '\n') {
    (*line)++;
    *col = 1;
  } else {
    (*col)++;
  }
}

/* skip whitespace and comments while tracking line and column */
static size_t ast_skip_ws_comments(const ast_source_t *source, size_t pos,
                                   int *line, int *col) {
  while (pos < source->len) {
    char c = source->data[pos];
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' ||
        c == '\f') {
      ast_source_advance_char(c, line, col);
      pos++;
      continue;
    }
    if (c == '/' && pos + 1 < source->len && source->data[pos + 1] == '/') {
      while (pos < source->len && source->data[pos] != '\n') {
        ast_source_advance_char(source->data[pos], line, col);
        pos++;
      }
      continue;
    }
    if (c == '/' && pos + 1 < source->len && source->data[pos + 1] == '*') {
      ast_source_advance_char(source->data[pos++], line, col);
      ast_source_advance_char(source->data[pos++], line, col);
      while (pos < source->len) {
        if (source->data[pos] == '*' && pos + 1 < source->len &&
            source->data[pos + 1] == '/') {
          ast_source_advance_char(source->data[pos++], line, col);
          ast_source_advance_char(source->data[pos++], line, col);
          break;
        }
        ast_source_advance_char(source->data[pos++], line, col);
      }
      continue;
    }
    break;
  }
  return pos;
}

/* locate closing ')' of a function-like macro invocation in the main file */
static int ast_macro_invocation_end(const ast_source_t *source,
                                    const ast_loc_point_t *exp_pt,
                                    ast_loc_point_t *out_end) {
  if (!source || !source->data || !exp_pt || !exp_pt->valid ||
      !exp_pt->in_main) {
    return 0;
  }
  int end_off = ast_point_end_offset(exp_pt);
  if (end_off < 0 || (size_t)end_off >= source->len) {
    return 0;
  }
  size_t pos = (size_t)end_off;
  int line = exp_pt->line;
  int col = exp_pt->col + (exp_pt->tok_len > 0 ? exp_pt->tok_len : 0);
  pos = ast_skip_ws_comments(source, pos, &line, &col);
  if (pos >= source->len || source->data[pos] != '(') {
    return 0;
  }
  int depth = 0;
  while (pos < source->len) {
    char c = source->data[pos];
    if (c == '/' && pos + 1 < source->len &&
        (source->data[pos + 1] == '/' || source->data[pos + 1] == '*')) {
      pos = ast_skip_ws_comments(source, pos, &line, &col);
      continue;
    }
    if (c == '"' || c == '\'') {
      char quote = c;
      ast_source_advance_char(source->data[pos++], &line, &col);
      while (pos < source->len) {
        char sc = source->data[pos];
        ast_source_advance_char(sc, &line, &col);
        pos++;
        if (sc == '\\' && pos < source->len) {
          ast_source_advance_char(source->data[pos], &line, &col);
          pos++;
          continue;
        }
        if (sc == quote) {
          break;
        }
      }
      continue;
    }
    if (c == '(') {
      depth++;
    } else if (c == ')') {
      depth--;
      if (depth == 0) {
        if (pos > (size_t)INT_MAX) {
          return 0;
        }
        *out_end = (ast_loc_point_t){.valid = 1,
                                     .in_main = 1,
                                     .offset = (int)pos,
                                     .line = line,
                                     .col = col,
                                     .tok_len = 1,
                                     .from_macro = 0};
        return 1;
      }
    }
    ast_source_advance_char(c, &line, &col);
    pos++;
  }
  return 0;
}

static void ast_apply_loc_obj(const json_token_t *tokens, size_t obj,
                              ast_loc_state_t *state,
                              const ast_source_t *source,
                              ast_loc_point_t *out) {
  if (tokens[obj].type != '{') {
    return;
  }
  size_t spelling = json_property(tokens, obj, "spellingLoc");
  size_t expansion = json_property(tokens, obj, "expansionLoc");
  if (spelling < tokens[obj].next && tokens[spelling].type == '{' &&
      expansion < tokens[obj].next && tokens[expansion].type == '{') {
    ast_loc_point_t spell_pt = {.line = state->line, .col = 1};
    ast_loc_point_t exp_pt = {.line = state->line, .col = 1};
    ast_apply_loc_obj(tokens, spelling, state, source, &spell_pt);
    ast_apply_loc_obj(tokens, expansion, state, source, &exp_pt);
    if (out) {
      size_t is_arg = json_property(tokens, expansion, "isMacroArgExpansion");
      int macro_arg =
          is_arg < tokens[expansion].next && tokens[is_arg].type == 't';
      /* use macro-arg spelling only when it sits inside this invocation */
      int use_arg_spelling = 0;
      if (macro_arg && spell_pt.valid && spell_pt.in_main && exp_pt.valid &&
          exp_pt.in_main && spell_pt.offset >= ast_point_end_offset(&exp_pt)) {
        ast_loc_point_t inv_end = {0};
        if (!source || !source->data ||
            (ast_macro_invocation_end(source, &exp_pt, &inv_end) &&
             ast_point_end_offset(&spell_pt) <= inv_end.offset)) {
          use_arg_spelling = 1;
        }
      }
      if (use_arg_spelling) {
        *out = spell_pt;
      } else {
        *out = exp_pt;
        out->from_macro = 1;
      }
    }
    return;
  }
  if (spelling < tokens[obj].next && tokens[spelling].type == '{') {
    ast_apply_loc_obj(tokens, spelling, state, source, out);
    return;
  }
  if (expansion < tokens[obj].next && tokens[expansion].type == '{') {
    ast_apply_loc_obj(tokens, expansion, state, source, out);
    return;
  }
  size_t end = tokens[obj].next;
  size_t included = json_property(tokens, obj, "includedFrom");
  size_t file = json_property(tokens, obj, "file");
  if (included < end) {
    state->in_main = 0;
  } else if (file < end && tokens[file].type == '"') {
    if (json_string_is(&tokens[file], "<built-in>") ||
        json_string_is(&tokens[file], "<command line>") ||
        json_string_is(&tokens[file], "<scratch space>")) {
      state->in_main = 0;
    } else {
      state->in_main = 1;
    }
  }
  size_t line = json_property(tokens, obj, "line");
  int parsed = 0;
  if (line < end && json_int_value(&tokens[line], &parsed)) {
    state->line = parsed;
  }
  if (out) {
    out->in_main = state->in_main;
    out->line = state->line;
    size_t offset = json_property(tokens, obj, "offset");
    if (offset < end && json_int_value(&tokens[offset], &parsed)) {
      out->offset = parsed;
      out->valid = 1;
    }
    size_t col = json_property(tokens, obj, "col");
    if (col < end && json_int_value(&tokens[col], &parsed)) {
      out->col = parsed;
    }
    size_t tok_len = json_property(tokens, obj, "tokLen");
    if (tok_len < end && json_int_value(&tokens[tok_len], &parsed)) {
      out->tok_len = parsed;
    }
  }
}

static void ast_apply_loc_fields(const json_token_t *tokens, size_t obj,
                                 ast_loc_state_t *state, int *out_offset,
                                 int *out_line, int *out_col,
                                 int *out_tok_len) {
  ast_loc_point_t pt = {.in_main = state->in_main,
                        .line = state->line,
                        .col = out_col ? *out_col : 1};
  ast_apply_loc_obj(tokens, obj, state, NULL, &pt);
  if (out_line) {
    *out_line = pt.line;
  }
  if (out_offset && pt.valid) {
    *out_offset = pt.offset;
  }
  if (out_col) {
    *out_col = pt.col;
  }
  if (out_tok_len) {
    *out_tok_len = pt.tok_len;
  }
}

/* advance delta-encoded clang location state up to token index limit */
static void ast_loc_advance(const json_token_t *tokens, size_t token_count,
                            size_t limit, ast_loc_state_t *state) {
  while (state->cursor < limit && state->cursor < token_count) {
    size_t i = state->cursor;
    if (tokens[i].is_key && i + 1 < token_count && tokens[i + 1].type == '{') {
      if (json_string_is(&tokens[i], "includedFrom")) {
        state->cursor = tokens[i + 1].next;
        continue;
      }
      if (json_string_is(&tokens[i], "loc") ||
          json_string_is(&tokens[i], "begin") ||
          json_string_is(&tokens[i], "end") ||
          json_string_is(&tokens[i], "spellingLoc") ||
          json_string_is(&tokens[i], "expansionLoc")) {
        ast_apply_loc_obj(tokens, i + 1, state, NULL, NULL);
        state->cursor = tokens[i + 1].next;
        continue;
      }
    }
    state->cursor++;
  }
}

static int ast_is_function_kind(const json_token_t *kind) {
  return json_string_is(kind, "FunctionDecl") ||
         json_string_is(kind, "CXXMethodDecl") ||
         json_string_is(kind, "CXXConstructorDecl") ||
         json_string_is(kind, "CXXDestructorDecl") ||
         json_string_is(kind, "CXXConversionDecl");
}

static int ast_parent_kind_is(const json_token_t *tokens, size_t node,
                              size_t root, const char *kind_name) {
  if (node == root) {
    return 0;
  }
  size_t siblings = tokens[node].parent;
  size_t parent = tokens[siblings].parent;
  size_t pkind = json_property(tokens, parent, "kind");
  return pkind < tokens[parent].next &&
         json_string_is(&tokens[pkind], kind_name);
}

static int ast_has_child_kind(const json_token_t *tokens, size_t inner,
                              const char *kind_name) {
  size_t child;
  for (child = inner + 1; child < tokens[inner].next;
       child = tokens[child].next) {
    size_t child_kind = json_property(tokens, child, "kind");
    if (child_kind < tokens[child].next &&
        json_string_is(&tokens[child_kind], kind_name)) {
      return 1;
    }
  }
  return 0;
}

static int ast_loc_exp_offset(const json_token_t *tokens, size_t obj,
                              int *out_offset, int *out_tok_len) {
  if (tokens[obj].type != '{') {
    return 0;
  }
  size_t expansion = json_property(tokens, obj, "expansionLoc");
  if (expansion < tokens[obj].next && tokens[expansion].type == '{') {
    return ast_loc_exp_offset(tokens, expansion, out_offset, out_tok_len);
  }
  size_t offset = json_property(tokens, obj, "offset");
  int parsed = 0;
  if (offset >= tokens[obj].next || !json_int_value(&tokens[offset], &parsed)) {
    return 0;
  }
  *out_offset = parsed;
  if (out_tok_len) {
    size_t tok_len = json_property(tokens, obj, "tokLen");
    int len = 0;
    if (tok_len < tokens[obj].next && json_int_value(&tokens[tok_len], &len)) {
      *out_tok_len = len;
    } else {
      *out_tok_len = 0;
    }
  }
  return 1;
}

/* detect explicit class template instantiations even without modern metadata */
static int ast_is_explicit_class_instantiation(const json_token_t *tokens,
                                               size_t node, size_t inner) {
  if (json_property(tokens, node, "TemplateInstantiationPattern") <
      tokens[node].next) {
    return 1;
  }
  size_t range = json_property(tokens, node, "range");
  if (range >= tokens[node].next || tokens[range].type != '{' ||
      inner >= tokens[node].next || tokens[inner].type != '[') {
    return 0;
  }
  size_t begin = json_property(tokens, range, "begin");
  size_t end = json_property(tokens, range, "end");
  int spec_start = 0, spec_end = 0, spec_end_len = 0;
  if (begin >= tokens[range].next || end >= tokens[range].next ||
      !ast_loc_exp_offset(tokens, begin, &spec_start, NULL) ||
      !ast_loc_exp_offset(tokens, end, &spec_end, &spec_end_len)) {
    return 0;
  }
  if (spec_end_len > 0 && spec_end <= INT_MAX - spec_end_len) {
    spec_end += spec_end_len;
  }
  size_t child;
  for (child = inner + 1; child < tokens[inner].next;
       child = tokens[child].next) {
    size_t ckind = json_property(tokens, child, "kind");
    if (ckind < tokens[child].next &&
        (json_string_is(&tokens[ckind], "CXXRecordDecl") ||
         ast_is_function_kind(&tokens[ckind]))) {
      size_t cloc = json_property(tokens, child, "loc");
      int child_off = 0;
      if (cloc < tokens[child].next &&
          ast_loc_exp_offset(tokens, cloc, &child_off, NULL)) {
        return child_off < spec_start || child_off > spec_end;
      }
    }
  }
  return 0;
}

static void ast_expand_main_bounds(const ast_loc_point_t *pt,
                                   ast_loc_point_t *min_start,
                                   ast_loc_point_t *max_end) {
  if (!pt->valid || !pt->in_main) {
    return;
  }
  if (!min_start->valid || pt->offset < min_start->offset ||
      (pt->offset == min_start->offset &&
       (pt->line < min_start->line ||
        (pt->line == min_start->line && pt->col < min_start->col)))) {
    *min_start = *pt;
  }
  int pt_end = ast_point_end_offset(pt);
  int cur_end = max_end->valid ? ast_point_end_offset(max_end) : -1;
  if (!max_end->valid || pt_end > cur_end ||
      (pt_end == cur_end &&
       (pt->line > max_end->line ||
        (pt->line == max_end->line && pt->col > max_end->col)))) {
    *max_end = *pt;
  }
}

/* scan descendant locations when a function's range crosses into an include */
static void ast_scan_subtree_main_bounds(const json_token_t *tokens,
                                         size_t token_count, size_t limit,
                                         ast_loc_state_t state,
                                         const ast_source_t *source,
                                         ast_loc_point_t *min_start,
                                         ast_loc_point_t *max_end) {
  while (state.cursor < limit && state.cursor < token_count) {
    size_t i = state.cursor;
    if (tokens[i].is_key && i + 1 < token_count && tokens[i + 1].type == '{') {
      if (json_string_is(&tokens[i], "includedFrom")) {
        state.cursor = tokens[i + 1].next;
        continue;
      }
      if (json_string_is(&tokens[i], "loc") ||
          json_string_is(&tokens[i], "begin") ||
          json_string_is(&tokens[i], "end") ||
          json_string_is(&tokens[i], "spellingLoc") ||
          json_string_is(&tokens[i], "expansionLoc")) {
        ast_loc_point_t pt = {.line = state.line, .col = 1};
        ast_apply_loc_obj(tokens, i + 1, &state, source, &pt);
        ast_expand_main_bounds(&pt, min_start, max_end);
        state.cursor = tokens[i + 1].next;
        continue;
      }
    }
    state.cursor++;
  }
}

static int ast_is_noise_kind(const json_token_t *kind) {
  return json_string_is(kind, "ImplicitCastExpr") ||
         json_string_is(kind, "ParenExpr") ||
         json_string_is(kind, "DeclRefExpr") ||
         json_string_is(kind, "ConstantExpr") ||
         json_string_is(kind, "ExprWithCleanups") ||
         json_string_is(kind, "MaterializeTemporaryExpr") ||
         json_string_is(kind, "CXXBindTemporaryExpr") ||
         json_string_is(kind, "FullExpr");
}

/* return structural label hash for node, or 0 for transparent noise nodes */
static uint32_t ast_node_label(const json_token_t *tokens, size_t node) {
  size_t kind = json_property(tokens, node, "kind");
  if (kind >= tokens[node].next || tokens[kind].type != '"') {
    return 0;
  }
  if (ast_is_noise_kind(&tokens[kind])) {
    return 0;
  }
  char label[128];
  size_t len = tokens[kind].length;
  if (len >= sizeof(label) - 16) {
    len = sizeof(label) - 16;
  }
  memcpy(label, tokens[kind].text, len);
  if (json_string_is(&tokens[kind], "BinaryOperator") ||
      json_string_is(&tokens[kind], "CompoundAssignOperator") ||
      json_string_is(&tokens[kind], "UnaryOperator")) {
    size_t op = json_property(tokens, node, "opcode");
    if (op < tokens[node].next && tokens[op].type == '"') {
      size_t op_len = tokens[op].length;
      if (op_len > 8) {
        op_len = 8;
      }
      label[len++] = ':';
      memcpy(label + len, tokens[op].text, op_len);
      len += op_len;
    }
  } else if (json_string_is(&tokens[kind], "IfStmt")) {
    size_t has_else = json_property(tokens, node, "hasElse");
    if (has_else < tokens[node].next && tokens[has_else].type == 't') {
      memcpy(label + len, ":else", 5);
      len += 5;
    }
  }
  uint32_t h = vex_murmur3_32_bytes(label, len);
  return h ? h : 1U;
}

static size_t ast_parent_node(const json_token_t *tokens, size_t node,
                              size_t root) {
  if (node == root || tokens[node].parent == SIZE_MAX) {
    return SIZE_MAX;
  }
  size_t arr = tokens[node].parent;
  if (arr == SIZE_MAX || tokens[arr].parent == SIZE_MAX) {
    return SIZE_MAX;
  }
  return tokens[arr].parent;
}

static int ast_is_control_flow_kind(const json_token_t *kind) {
  return json_string_is(kind, "IfStmt") || json_string_is(kind, "ForStmt") ||
         json_string_is(kind, "WhileStmt") || json_string_is(kind, "DoStmt") ||
         json_string_is(kind, "SwitchStmt") ||
         json_string_is(kind, "CaseStmt") ||
         json_string_is(kind, "DefaultStmt") ||
         json_string_is(kind, "ConditionalOperator") ||
         json_string_is(kind, "CXXForRangeStmt");
}

static int ast_is_init_list_kind(const json_token_t *kind) {
  return json_string_is(kind, "InitListExpr") ||
         json_string_is(kind, "DesignatedInitExpr") ||
         json_string_is(kind, "DesignatedInitUpdateExpr");
}

typedef struct {
  size_t node;
  uint32_t anc0;
  uint32_t anc1;
  float scale;
} ast_feat_frame_t;

/* extract weighted parent->child and depth-2 structural AST n-grams iteratively
 */
static int ast_extract_features(const json_token_t *tokens, size_t root,
                                float *vector, int dimension) {
  size_t stack_cap = 256;
  size_t stack_len = 0;
  ast_feat_frame_t *stack = malloc(stack_cap * sizeof(*stack));
  if (!stack) {
    return -1;
  }
  stack[stack_len++] =
      (ast_feat_frame_t){.node = root, .anc0 = 0, .anc1 = 0, .scale = 1.0f};
  int node_count = 0;
  while (stack_len > 0) {
    ast_feat_frame_t fr = stack[--stack_len];
    size_t node = fr.node;
    size_t kind = json_property(tokens, node, "kind");
    int has_kind = (kind < tokens[node].next && tokens[kind].type == '"');
    int is_cf = has_kind && ast_is_control_flow_kind(&tokens[kind]);
    int is_init = has_kind && ast_is_init_list_kind(&tokens[kind]);
    int is_call = has_kind && json_string_is(&tokens[kind], "CallExpr");

    uint32_t cur_h = ast_node_label(tokens, node);
    uint32_t next_anc0 = fr.anc0;
    uint32_t next_anc1 = fr.anc1;
    if (cur_h != 0) {
      node_count++;
      float w = is_cf ? (fr.scale * 1.6f) : fr.scale;
      uint32_t uni = vex_mix_hash_pair(0x11U, cur_h);
      vex_add_signed_feature(vector, dimension, uni, 0.25f * w);
      if (fr.anc0 != 0) {
        uint32_t bi = vex_mix_hash_pair(fr.anc0, cur_h);
        vex_add_signed_feature(vector, dimension, bi, w);
      }
      if (fr.anc1 != 0) {
        uint32_t tri =
            vex_mix_hash_pair(vex_mix_hash_pair(fr.anc1, fr.anc0), cur_h);
        vex_add_signed_feature(vector, dimension, tri, w);
      }
      next_anc1 = fr.anc0;
      next_anc0 = cur_h;
    }

    size_t inner = json_property(tokens, node, "inner");
    if (inner < tokens[node].next && tokens[inner].type == '[') {
      int child_idx = 0;
      size_t child;
      for (child = inner + 1; child < tokens[inner].next;
           child = tokens[child].next, child_idx++) {
        float child_scale = fr.scale;
        if (is_init) {
          /* down-weight flat struct/array initializer lists */
          child_scale = fr.scale * 0.15f;
        } else if (is_call && child_idx >= 4) {
          /* down-weight trailing arguments of long/variadic calls */
          child_scale = fr.scale * 0.15f;
        }
        if (stack_len == stack_cap) {
          if (stack_cap > SIZE_MAX / 2 / sizeof(*stack)) {
            free(stack);
            return -1;
          }
          size_t next_cap = stack_cap * 2;
          ast_feat_frame_t *ns = realloc(stack, next_cap * sizeof(*stack));
          if (!ns) {
            free(stack);
            return -1;
          }
          stack = ns;
          stack_cap = next_cap;
        }
        stack[stack_len++] = (ast_feat_frame_t){.node = child,
                                                .anc0 = next_anc0,
                                                .anc1 = next_anc1,
                                                .scale = child_scale};
      }
    }
  }
  free(stack);
  return node_count;
}

static void ast_histogram(const json_token_t *tokens, size_t root,
                          float *vector, int dimension) {
  (void)ast_extract_features(tokens, root, vector, dimension);
}

static int ast_segments(const json_token_t *tokens, size_t token_count,
                        size_t root, const ast_source_t *source, float *vector,
                        int dimension, vex_segment_t *segments,
                        int max_segments, int *count) {
  ast_loc_state_t loc_state = {.cursor = root, .in_main = 0, .line = 1};
  size_t node = root;
  while (node < tokens[root].next && *count < max_segments) {
    int descend = 1;
    ast_loc_advance(tokens, token_count, node, &loc_state);
    size_t kind = json_property(tokens, node, "kind");
    size_t inner = json_property(tokens, node, "inner");
    size_t implicit = json_property(tokens, node, "isImplicit");
    int is_implicit =
        implicit < tokens[node].next && tokens[implicit].type == 't';
    /* skip implicit and explicit class template instantiations */
    if (kind < tokens[node].next &&
        json_string_is(&tokens[kind], "ClassTemplateSpecializationDecl") &&
        (ast_parent_kind_is(tokens, node, root, "ClassTemplateDecl") ||
         ast_is_explicit_class_instantiation(tokens, node, inner))) {
      descend = 0;
    } else if (!is_implicit && kind < tokens[node].next &&
               ast_is_function_kind(&tokens[kind]) &&
               inner < tokens[node].next && tokens[inner].type == '[') {
      /* skip function template instantiations while keeping primary patterns */
      int is_fn_inst =
          json_property(tokens, node, "TemplateInstantiationPattern") <
              tokens[node].next ||
          (ast_parent_kind_is(tokens, node, root, "FunctionTemplateDecl") &&
           ast_has_child_kind(tokens, inner, "TemplateArgument"));
      if (is_fn_inst) {
        descend = 0;
        node = ast_next(tokens, node, root, descend);
        continue;
      }
      size_t loc = json_property(tokens, node, "loc");
      size_t range = json_property(tokens, node, "range");
      ast_loc_point_t loc_pt = {
          .in_main = loc_state.in_main, .line = loc_state.line, .col = 1};
      ast_loc_point_t begin_pt = {.line = 1, .col = 1};
      ast_loc_point_t end_pt = {.line = 1, .col = 1};
      if (loc < tokens[node].next && tokens[loc].type == '{') {
        ast_apply_loc_obj(tokens, loc, &loc_state, source, &loc_pt);
        loc_state.cursor = tokens[loc].next;
      }
      if (range < tokens[node].next && tokens[range].type == '{') {
        size_t begin = json_property(tokens, range, "begin");
        size_t end = json_property(tokens, range, "end");
        if (begin < tokens[range].next && tokens[begin].type == '{') {
          ast_apply_loc_obj(tokens, begin, &loc_state, source, &begin_pt);
        }
        if (end < tokens[range].next && tokens[end].type == '{') {
          ast_apply_loc_obj(tokens, end, &loc_state, source, &end_pt);
        }
        loc_state.cursor = tokens[range].next;
      }
      int loc_in_main = loc_pt.in_main;
      if (loc_in_main) {
        size_t child;
        size_t body_node = tokens[inner].next;
        for (child = inner + 1; child < tokens[inner].next;
             child = tokens[child].next) {
          size_t child_kind = json_property(tokens, child, "kind");
          if (child_kind < tokens[child].next &&
              (json_string_is(&tokens[child_kind], "CompoundStmt") ||
               json_string_is(&tokens[child_kind], "CXXTryStmt"))) {
            body_node = child;
            break;
          }
        }
        if (body_node < tokens[inner].next) {
          ast_loc_point_t min_start = {.line = 1, .col = 1};
          ast_loc_point_t max_end = {.line = 1, .col = 1};
          ast_expand_main_bounds(&loc_pt, &min_start, &max_end);
          ast_expand_main_bounds(&begin_pt, &min_start, &max_end);
          ast_expand_main_bounds(&end_pt, &min_start, &max_end);
          if (end_pt.valid && end_pt.in_main && end_pt.from_macro) {
            ast_loc_point_t inv_end = {0};
            if (ast_macro_invocation_end(source, &end_pt, &inv_end)) {
              ast_expand_main_bounds(&inv_end, &min_start, &max_end);
            }
          }
          if (!begin_pt.valid || !begin_pt.in_main || !end_pt.valid ||
              !end_pt.in_main) {
            ast_scan_subtree_main_bounds(tokens, token_count, tokens[node].next,
                                         loc_state, source, &min_start,
                                         &max_end);
          }
          int start_offset = min_start.valid ? min_start.offset : 0;
          int start_line = min_start.valid ? min_start.line : loc_pt.line;
          int start_col = min_start.valid ? min_start.col : loc_pt.col;
          int end_offset =
              max_end.valid ? ast_point_end_offset(&max_end) : start_offset;
          int end_line = max_end.valid ? max_end.line : start_line;
          int end_col = max_end.valid ? max_end.col : start_col;
          if (end_offset < start_offset) {
            end_offset = start_offset;
          }
          if (end_line < start_line ||
              (end_line == start_line && end_col < start_col)) {
            end_line = start_line;
            end_col = start_col;
          }
          memset(vector, 0, (size_t)dimension * sizeof(*vector));
          ast_histogram(tokens, node, vector, dimension);
          if (!vex_emit_segment(&segments[*count], vector, dimension,
                                start_offset, end_offset, start_line, start_col,
                                end_line, end_col, "code")) {
            return 0;
          }
          (*count)++;
          descend = 0;
        }
      }
    }
    node = ast_next(tokens, node, root, descend);
  }
  return 1;
}

static void ast_load_source(const char *filepath, ast_source_t *out) {
  out->data = NULL;
  out->len = 0;
  FILE *f = fopen(filepath, "rb");
  if (!f) {
    return;
  }
  size_t cap = 4096;
  size_t len = 0;
  char *buf = malloc(cap);
  if (!buf) {
    fclose(f);
    return;
  }
  for (;;) {
    size_t n = fread(buf + len, 1, cap - len, f);
    len += n;
    if (feof(f)) {
      break;
    }
    if (ferror(f) || cap > SIZE_MAX / 2) {
      free(buf);
      fclose(f);
      return;
    }
    cap *= 2;
    char *grown = realloc(buf, cap);
    if (!grown) {
      free(buf);
      fclose(f);
      return;
    }
    buf = grown;
  }
  fclose(f);
  out->data = buf;
  out->len = len;
}

/* parse AST child edges and emit one histogram per function definition */
int vex_parse_code_ast(const char *filepath, int dimension,
                       vex_segment_t *segments, int max_segments) {
  if (!vex_valid_parse_args(filepath, dimension, segments, max_segments)) {
    return -1;
  }
  char *argv[] = {
      "clang",          "-Xclang", "-ast-dump=json", "-fsyntax-only", "--",
      (char *)filepath, NULL};
  pid_t pid = -1;
  FILE *f = vex_safe_popen_read(argv, &pid);
  if (!f) {
    return -1;
  }
  size_t size = 0;
  size_t capacity = 16384;
  char *json = malloc(capacity);
  int error = json ? 0 : -2;
  while (!error) {
    size_t received = fread(json + size, 1, capacity - size - 1, f);
    size += received;
    if (feof(f) || ferror(f)) {
      if (ferror(f)) {
        error = -1;
      }
      break;
    }
    if (capacity > SIZE_MAX / 2) {
      error = -2;
      break;
    }
    capacity *= 2;
    char *larger = realloc(json, capacity);
    if (!larger) {
      error = -2;
      break;
    }
    json = larger;
  }
  int status = vex_safe_pclose(f, pid);
  if (status < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    error = error ? error : -1;
  }
  json_parser_t parser = {0};
  float *vector = NULL;
  int count = 0;
  if (!error) {
    json[size] = '\0';
    parser.cursor = json;
    if (!json_value(&parser)) {
      error = parser.allocation_failed ? -2 : -1;
    } else {
      json_whitespace(&parser);
      if (*parser.cursor || parser.tokens[0].type != '{') {
        error = -1;
      }
    }
  }
  ast_source_t source = {0};
  if (!error) {
    ast_load_source(filepath, &source);
    vector = calloc((size_t)dimension, sizeof(*vector));
    if (!vector ||
        !ast_segments(parser.tokens, parser.count, 0, &source, vector,
                      dimension, segments, max_segments, &count)) {
      error = -2;
    }
  }
  free(source.data);
  free(vector);
  free(parser.tokens);
  free(json);
  if (error) {
    vex_free_emitted_segments(segments, count);
    return error;
  }
  return count;
}
/* LLVM IR debug metadata tracker to exclude functions from #include headers */
typedef struct {
  int id;
  int val;
} llvm_id_pair_t;

typedef struct {
  llvm_id_pair_t *difiles;
  size_t difile_count;
  size_t difile_cap;
  llvm_id_pair_t *subprogs;
  size_t subprog_count;
  size_t subprog_cap;
  char **line_files;
  size_t line_file_count;
  size_t line_file_cap;
  int has_cu_file;
  int cu_file_id;
  int have_main_st;
  struct stat main_st;
  const char *main_path;
} llvm_dbg_map_t;

static void llvm_dbg_map_free(llvm_dbg_map_t *m) {
  size_t i;
  for (i = 0; i < m->line_file_count; i++) {
    free(m->line_files[i]);
  }
  free(m->line_files);
  free(m->difiles);
  free(m->subprogs);
  memset(m, 0, sizeof(*m));
}

static int llvm_pair_push(llvm_id_pair_t **arr, size_t *count, size_t *cap,
                          int id, int val) {
  if (*count == *cap) {
    size_t ncap = *cap ? *cap * 2 : 32;
    llvm_id_pair_t *na = realloc(*arr, ncap * sizeof(*na));
    if (!na) {
      return 0;
    }
    *arr = na;
    *cap = ncap;
  }
  (*arr)[*count].id = id;
  (*arr)[*count].val = val;
  (*count)++;
  return 1;
}

static int llvm_pair_find(const llvm_id_pair_t *arr, size_t count, int id,
                          int *val_out) {
  size_t i;
  for (i = 0; i < count; i++) {
    if (arr[i].id == id) {
      *val_out = arr[i].val;
      return 1;
    }
  }
  return 0;
}

static int parse_llvm_dbg_id(const char *line) {
  const char *p = strstr(line, "!dbg !");
  if (!p) {
    return -1;
  }
  p += 6;
  if (!isdigit((unsigned char)*p)) {
    return -1;
  }
  char *endp = NULL;
  long v = strtol(p, &endp, 10);
  return (endp > p && v >= 0 && v <= INT_MAX) ? (int)v : -1;
}

static int parse_llvm_quoted_field(const char *line, const char *key, char *out,
                                   size_t out_size) {
  out[0] = '\0';
  const char *p = strstr(line, key);
  if (!p) {
    return 0;
  }
  p += strlen(key);
  if (*p != '"') {
    return 0;
  }
  p++;
  size_t n = 0;
  while (*p && *p != '"' && n + 1 < out_size) {
    if (*p == '\\' && p[1]) {
      p++;
      if (isxdigit((unsigned char)p[0]) && isxdigit((unsigned char)p[1])) {
        char hex[3] = {p[0], p[1], '\0'};
        out[n++] = (char)strtol(hex, NULL, 16);
        p += 2;
        continue;
      }
    }
    out[n++] = *p++;
  }
  out[n] = '\0';
  return *p == '"';
}

static int llvm_dbg_push_line_file(llvm_dbg_map_t *m, const char *path) {
  if (!path || !path[0]) {
    return 1;
  }
  size_t i;
  for (i = 0; i < m->line_file_count; i++) {
    if (strcmp(m->line_files[i], path) == 0) {
      return 1;
    }
  }
  if (m->line_file_count == m->line_file_cap) {
    size_t ncap = m->line_file_cap ? m->line_file_cap * 2 : 16;
    char **nl = realloc(m->line_files, ncap * sizeof(*nl));
    if (!nl) {
      return 0;
    }
    m->line_files = nl;
    m->line_file_cap = ncap;
  }
  size_t plen = strlen(path);
  char *copy = malloc(plen + 1);
  if (!copy) {
    return 0;
  }
  memcpy(copy, path, plen + 1);
  m->line_files[m->line_file_count++] = copy;
  return 1;
}

/* scan physical main file for #line directives to track remapped ownership */
static int llvm_dbg_scan_line_directives(const char *filepath,
                                         llvm_dbg_map_t *m) {
  if (!filepath || !filepath[0]) {
    return 1;
  }
  FILE *sf = fopen(filepath, "rb");
  if (!sf) {
    return 1;
  }
  char *line = NULL;
  size_t cap = 0;
  int lrc;
  int ok = 1;
  while ((lrc = vex_read_line(sf, &line, &cap)) > 0) {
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
    if (strncmp(p, "line", 4) == 0 && (p[4] == ' ' || p[4] == '\t')) {
      p += 4;
      while (*p == ' ' || *p == '\t') {
        p++;
      }
    }
    if (!isdigit((unsigned char)*p)) {
      continue;
    }
    while (isdigit((unsigned char)*p)) {
      p++;
    }
    while (*p == ' ' || *p == '\t') {
      p++;
    }
    if (*p != '"') {
      continue;
    }
    p++;
    char fname[2048];
    size_t n = 0;
    while (*p && *p != '"' && n + 1 < sizeof(fname)) {
      if (*p == '\\' && p[1]) {
        p++;
      }
      fname[n++] = *p++;
    }
    fname[n] = '\0';
    if (*p == '"' && n > 0) {
      if (!llvm_dbg_push_line_file(m, fname)) {
        ok = 0;
        break;
      }
    }
  }
  if (lrc < 0) {
    ok = 0;
  }
  free(line);
  fclose(sf);
  return ok;
}

static int llvm_dbg_matches_line_file(const llvm_dbg_map_t *m,
                                      const char *fname, const char *cand) {
  if (m->line_file_count == 0) {
    return 0;
  }
  struct stat cst;
  int have_cst = (cand && stat(cand, &cst) == 0);
  size_t i;
  for (i = 0; i < m->line_file_count; i++) {
    const char *lf = m->line_files[i];
    if ((fname && strcmp(fname, lf) == 0) || (cand && strcmp(cand, lf) == 0)) {
      return 1;
    }
    if (have_cst) {
      struct stat lst;
      if (stat(lf, &lst) == 0 && lst.st_dev == cst.st_dev &&
          lst.st_ino == cst.st_ino) {
        return 1;
      }
    }
  }
  return 0;
}

static int llvm_dbg_parse_meta_line(const char *line, llvm_dbg_map_t *m) {
  if (line[0] != '!' || !isdigit((unsigned char)line[1])) {
    return 1;
  }
  char *endp = NULL;
  long id = strtol(line + 1, &endp, 10);
  if (endp == line + 1 || id < 0 || id > INT_MAX) {
    return 1;
  }
  if (strstr(endp, "!DICompileUnit(") != NULL) {
    const char *fp = strstr(endp, "file: !");
    if (fp) {
      fp += 7;
      char *fend = NULL;
      long fid = strtol(fp, &fend, 10);
      if (fend > fp && fid >= 0 && fid <= INT_MAX) {
        m->has_cu_file = 1;
        m->cu_file_id = (int)fid;
      }
    }
  } else if (strstr(endp, "!DIFile(") != NULL) {
    char fname[2048];
    char dir[2048];
    int has_fn =
        parse_llvm_quoted_field(endp, "filename: ", fname, sizeof(fname));
    (void)parse_llvm_quoted_field(endp, "directory: ", dir, sizeof(dir));
    int is_main = 0;
    if (has_fn && fname[0]) {
      char joined[4096];
      const char *cand = fname;
      if (fname[0] != '/' && dir[0]) {
        int wn = snprintf(joined, sizeof(joined), "%s/%s", dir, fname);
        if (wn > 0 && (size_t)wn < sizeof(joined)) {
          cand = joined;
        }
      }
      struct stat fst;
      if (m->have_main_st && stat(cand, &fst) == 0) {
        if (fst.st_dev == m->main_st.st_dev &&
            fst.st_ino == m->main_st.st_ino) {
          is_main = 1;
        }
      } else if (m->main_path && strcmp(cand, m->main_path) == 0) {
        is_main = 1;
      }
      if (!is_main && llvm_dbg_matches_line_file(m, fname, cand)) {
        is_main = 1;
      }
    }
    if (!llvm_pair_push(&m->difiles, &m->difile_count, &m->difile_cap, (int)id,
                        is_main)) {
      return 0;
    }
  } else if (strstr(endp, "!DISubprogram(") != NULL) {
    const char *fp = strstr(endp, "file: !");
    if (fp) {
      fp += 7;
      char *fend = NULL;
      long fid = strtol(fp, &fend, 10);
      if (fend > fp && fid >= 0 && fid <= INT_MAX) {
        if (!llvm_pair_push(&m->subprogs, &m->subprog_count, &m->subprog_cap,
                            (int)id, (int)fid)) {
          return 0;
        }
      }
    }
  }
  return 1;
}

static int llvm_dbg_fn_in_main(const llvm_dbg_map_t *m, int dbg_id) {
  if (m->subprog_count == 0 || m->difile_count == 0) {
    return 1;
  }
  if (dbg_id < 0) {
    return 0;
  }
  int file_id = -1;
  if (!llvm_pair_find(m->subprogs, m->subprog_count, dbg_id, &file_id)) {
    return 0;
  }
  if (m->has_cu_file && file_id == m->cu_file_id) {
    return 1;
  }
  int is_main = 0;
  if (!llvm_pair_find(m->difiles, m->difile_count, file_id, &is_main)) {
    return 0;
  }
  return is_main;
}

/* parse code using LLVM IR instruction histograms */
int vex_parse_code_llvm(const char *filepath, int dimension,
                        vex_segment_t *segments, int max_segments) {
  if (!vex_valid_parse_args(filepath, dimension, segments, max_segments)) {
    return -1;
  }
  char *argv[] = {
      "clang", "-O0", "-gline-tables-only", "-S", "-emit-llvm", "-o",
      "-",     "--",  (char *)filepath,     NULL};
  pid_t pid = -1;
  FILE *f = vex_safe_popen_read(argv, &pid);
  if (!f) {
    return -1;
  }

  typedef struct {
    float *vec;
    int dbg_id;
  } pending_llvm_seg_t;

  pending_llvm_seg_t *pending = NULL;
  int pend_count = 0, pend_cap = 0;
  float *vector = calloc((size_t)dimension, sizeof(float));
  if (!vector) {
    vex_safe_pclose(f, pid);
    return -2;
  }

  llvm_dbg_map_t dbg;
  memset(&dbg, 0, sizeof(dbg));
  dbg.main_path = filepath;
  dbg.have_main_st = (stat(filepath, &dbg.main_st) == 0);
  int line_scan_ok = llvm_dbg_scan_line_directives(filepath, &dbg);

  int has_active_seg = 0;
  int cur_dbg_id = -1;
  int error = line_scan_ok ? 0 : -2;
  char *line = NULL;
  size_t line_cap = 0;
  int lrc = 0;

  while (!error && (lrc = vex_read_line(f, &line, &line_cap)) > 0) {
    if (strncmp(line, "define ", 7) == 0) {
      if (has_active_seg) {
        if (pend_count == pend_cap) {
          int ncap = pend_cap ? pend_cap * 2 : 32;
          pending_llvm_seg_t *np = realloc(pending, (size_t)ncap * sizeof(*np));
          if (!np) {
            error = -2;
            break;
          }
          pending = np;
          pend_cap = ncap;
        }
        float *copy = malloc((size_t)dimension * sizeof(float));
        if (!copy) {
          error = -2;
          break;
        }
        memcpy(copy, vector, (size_t)dimension * sizeof(float));
        pending[pend_count].vec = copy;
        pending[pend_count].dbg_id = cur_dbg_id;
        pend_count++;
      }
      memset(vector, 0, (size_t)dimension * sizeof(float));
      cur_dbg_id = parse_llvm_dbg_id(line);
      has_active_seg = 1;
      continue;
    }

    if (has_active_seg && line[0] == '}') {
      if (pend_count == pend_cap) {
        int ncap = pend_cap ? pend_cap * 2 : 32;
        pending_llvm_seg_t *np = realloc(pending, (size_t)ncap * sizeof(*np));
        if (!np) {
          error = -2;
          break;
        }
        pending = np;
        pend_cap = ncap;
      }
      float *copy = malloc((size_t)dimension * sizeof(float));
      if (!copy) {
        error = -2;
        break;
      }
      memcpy(copy, vector, (size_t)dimension * sizeof(float));
      pending[pend_count].vec = copy;
      pending[pend_count].dbg_id = cur_dbg_id;
      pend_count++;
      memset(vector, 0, (size_t)dimension * sizeof(float));
      has_active_seg = 0;
      cur_dbg_id = -1;
      continue;
    }

    if (line[0] == '!') {
      if (!llvm_dbg_parse_meta_line(line, &dbg)) {
        error = -2;
        break;
      }
      continue;
    }

    if (has_active_seg && line[0] == ' ' && line[1] == ' ' && line[2] != ' ' &&
        line[2] != '#') {
      char *ptr = line + 2;
      /* strip SSA result assignment only when instruction begins with % */
      if (*ptr == '%') {
        char *eq = strchr(ptr, '=');
        if (eq) {
          ptr = eq + 1;
          while (*ptr == ' ' || *ptr == '\t') {
            ptr++;
          }
        }
      }

      char mnemonic[64];
      int m_idx = 0;
      while (*ptr && *ptr != ' ' && *ptr != '\t' && *ptr != '\n' &&
             *ptr != '\r' && m_idx < 63) {
        mnemonic[m_idx++] = *ptr++;
      }
      mnemonic[m_idx] = '\0';

      if (m_idx > 0) {
        int dim = (int)(vex_murmur3_32_bytes(mnemonic, (size_t)m_idx) %
                        (uint32_t)dimension);
        vector[dim] += 1.0f;
      }
    }
  }
  if (lrc < 0) {
    error = -2;
  }

  int seg_count = 0;
  if (!error) {
    int pi;
    for (pi = 0; pi < pend_count && seg_count < max_segments; pi++) {
      if (!llvm_dbg_fn_in_main(&dbg, pending[pi].dbg_id)) {
        continue;
      }
      if (!vex_emit_segment(&segments[seg_count], pending[pi].vec, dimension, 0,
                            0, 1, 1, 1, 1, "code")) {
        error = -2;
        break;
      }
      seg_count++;
    }
    if (!error && has_active_seg && seg_count < max_segments &&
        llvm_dbg_fn_in_main(&dbg, cur_dbg_id)) {
      if (!vex_emit_segment(&segments[seg_count], vector, dimension, 0, 0, 1, 1,
                            1, 1, "code")) {
        error = -2;
      } else {
        seg_count++;
      }
    }
  }

  {
    int pi;
    for (pi = 0; pi < pend_count; pi++) {
      free(pending[pi].vec);
    }
    free(pending);
  }
  free(line);
  free(vector);
  llvm_dbg_map_free(&dbg);
  int read_failed = ferror(f);
  int status = vex_safe_pclose(f, pid);
  if (!error && (read_failed || status < 0 || !WIFEXITED(status) ||
                 WEXITSTATUS(status) != 0)) {
    error = -1;
  }
  if (error) {
    vex_free_emitted_segments(segments, seg_count);
    return error;
  }
  return seg_count;
}
static uint32_t ast_stmt_hash(const json_token_t *tokens, size_t stmt) {
  uint32_t acc = 0x811c9dc5U;
  int terms = 0;
  size_t node = stmt;
  while (node < tokens[stmt].next) {
    int descend = 1;
    uint32_t h = ast_node_label(tokens, node);
    if (h != 0) {
      acc = vex_mix_hash_pair(acc, h);
      terms++;
    }
    if (node != stmt) {
      size_t kind = json_property(tokens, node, "kind");
      if (kind < tokens[node].next &&
          json_string_is(&tokens[kind], "CompoundStmt")) {
        descend = 0;
      }
    }
    node = ast_next(tokens, node, stmt, descend);
  }
  return terms > 0 ? (acc ? acc : 1U) : 0U;
}

static int ast_extract_stmt_seq(const json_token_t *tokens, size_t token_count,
                                size_t root, int root_start_line,
                                uint32_t **out_hashes, int **out_lines,
                                int *out_count) {
  size_t cap = 64;
  uint32_t *hashes = malloc(cap * sizeof(*hashes));
  int *lines = malloc(cap * sizeof(*lines));
  if (!hashes || !lines) {
    free(hashes);
    free(lines);
    return 0;
  }
  int count = 0;
  ast_loc_state_t loc = {.cursor = root, .in_main = 1, .line = root_start_line};
  size_t node;
  for (node = root; node < tokens[root].next;
       node = ast_next(tokens, node, root, 1)) {
    size_t kind = json_property(tokens, node, "kind");
    if (kind >= tokens[node].next ||
        !json_string_is(&tokens[kind], "CompoundStmt")) {
      continue;
    }
    size_t inner = json_property(tokens, node, "inner");
    if (inner >= tokens[node].next || tokens[inner].type != '[') {
      continue;
    }
    size_t child;
    for (child = inner + 1; child < tokens[inner].next;
         child = tokens[child].next) {
      if (tokens[child].type != '{') {
        continue;
      }
      ast_loc_advance(tokens, token_count, child, &loc);
      int stmt_line = loc.line;
      size_t range = json_property(tokens, child, "range");
      if (range < tokens[child].next && tokens[range].type == '{') {
        size_t begin = json_property(tokens, range, "begin");
        if (begin < tokens[range].next && tokens[begin].type == '{') {
          ast_loc_state_t probe = loc;
          ast_apply_loc_fields(tokens, begin, &probe, NULL, &stmt_line, NULL,
                               NULL);
        }
      }
      uint32_t sh = ast_stmt_hash(tokens, child);
      if (sh == 0) {
        continue;
      }
      if ((size_t)count == cap) {
        if (cap > SIZE_MAX / 2 / sizeof(*hashes)) {
          free(hashes);
          free(lines);
          return 0;
        }
        size_t next_cap = cap * 2;
        uint32_t *nh = realloc(hashes, next_cap * sizeof(*nh));
        int *nl = realloc(lines, next_cap * sizeof(*nl));
        if (!nh || !nl) {
          free(nh ? nh : hashes);
          free(nl ? nl : lines);
          return 0;
        }
        hashes = nh;
        lines = nl;
        cap = next_cap;
      }
      hashes[count] = sh;
      lines[count] = stmt_line;
      count++;
    }
  }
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

static void ast_copy_token_str(const json_token_t *tok, char *dst,
                               size_t dst_size) {
  if (!dst || dst_size == 0) {
    return;
  }
  dst[0] = '\0';
  if (!tok || tok->type != '"' || !tok->text) {
    return;
  }
  size_t n = tok->length < dst_size - 1 ? tok->length : dst_size - 1;
  memcpy(dst, tok->text, n);
  dst[n] = '\0';
}

static void ast_format_fn_name(const json_token_t *tokens, size_t node,
                               size_t root, char *out, size_t out_size) {
  char name[96] = {0};
  size_t name_tok = json_property(tokens, node, "name");
  if (name_tok < tokens[node].next) {
    ast_copy_token_str(&tokens[name_tok], name, sizeof(name));
  }
  if (!name[0]) {
    snprintf(out, out_size, "<anonymous>");
    return;
  }
  size_t parent = ast_parent_node(tokens, node, root);
  if (parent != SIZE_MAX) {
    size_t pkind = json_property(tokens, parent, "kind");
    if (pkind < tokens[parent].next &&
        (json_string_is(&tokens[pkind], "CXXRecordDecl") ||
         json_string_is(&tokens[pkind], "RecordDecl"))) {
      size_t pname = json_property(tokens, parent, "name");
      if (pname < tokens[parent].next && tokens[pname].type == '"' &&
          tokens[pname].length > 0) {
        char cls[64] = {0};
        ast_copy_token_str(&tokens[pname], cls, sizeof(cls));
        snprintf(out, out_size, "%s::%s", cls, name);
        return;
      }
    }
  }
  snprintf(out, out_size, "%s", name);
}

/* count distinct compiled source lines in main file within [start, end] */
static int ast_count_active_lines(const json_token_t *tokens,
                                  size_t token_count, size_t root,
                                  int start_line, int end_line) {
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

  ast_loc_state_t state = {.cursor = root, .in_main = 1, .line = start_line};
  size_t limit = tokens[root].next;
  while (state.cursor < limit && state.cursor < token_count) {
    size_t i = state.cursor;
    if (tokens[i].is_key && i + 1 < token_count && tokens[i + 1].type == '{') {
      if (json_string_is(&tokens[i], "includedFrom")) {
        state.cursor = tokens[i + 1].next;
        continue;
      }
      if (json_string_is(&tokens[i], "loc") ||
          json_string_is(&tokens[i], "begin") ||
          json_string_is(&tokens[i], "end") ||
          json_string_is(&tokens[i], "spellingLoc") ||
          json_string_is(&tokens[i], "expansionLoc")) {
        ast_loc_point_t pt = {.line = state.line, .col = 1};
        ast_apply_loc_obj(tokens, i + 1, &state, NULL, &pt);
        if (pt.valid && pt.in_main && pt.line >= start_line &&
            pt.line <= end_line) {
          int off = pt.line - start_line;
          seen[off / 8] |= (uint8_t)(1U << (off % 8));
        }
        state.cursor = tokens[i + 1].next;
        continue;
      }
    }
    state.cursor++;
  }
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

static int ast_emit_unit(const json_token_t *tokens, size_t token_count,
                         size_t node, int dimension, int start_offset,
                         int end_offset, int start_line, int start_col,
                         int end_line, int end_col, const char *name,
                         const char *kind, int min_nodes,
                         vex_code_unit_t *unit) {
  float *vec = calloc((size_t)dimension, sizeof(*vec));
  if (!vec) {
    return -1;
  }
  int node_count = ast_extract_features(tokens, node, vec, dimension);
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
  if (!ast_extract_stmt_seq(tokens, token_count, node, start_line, &seq_hashes,
                            &seq_lines, &seq_count)) {
    free(vec);
    return -1;
  }
  int active_lines =
      ast_count_active_lines(tokens, token_count, node, start_line, end_line);
  memset(unit, 0, sizeof(*unit));
  unit->vector = vec;
  unit->dimension = dimension;
  unit->seq_hashes = seq_hashes;
  unit->seq_lines = seq_lines;
  unit->seq_count = seq_count;
  unit->start_offset = start_offset;
  unit->end_offset = end_offset;
  unit->start_line = start_line;
  unit->start_col = start_col;
  unit->end_line = end_line;
  unit->end_col = end_col;
  unit->node_count = node_count;
  unit->active_lines = active_lines;
  unit->unique_features = vex_count_unique_buckets(vec, dimension);
  snprintf(unit->name, sizeof(unit->name), "%s", name ? name : "");
  snprintf(unit->kind, sizeof(unit->kind), "%s", kind ? kind : "fn");
  return 1;
}

static const char *ast_subblock_kind(const json_token_t *tokens, size_t node,
                                     size_t fn_body) {
  if (node == fn_body) {
    return NULL;
  }
  size_t kind = json_property(tokens, node, "kind");
  if (kind >= tokens[node].next || tokens[kind].type != '"') {
    return NULL;
  }
  if (json_string_is(&tokens[kind], "ForStmt") ||
      json_string_is(&tokens[kind], "WhileStmt") ||
      json_string_is(&tokens[kind], "DoStmt") ||
      json_string_is(&tokens[kind], "CXXForRangeStmt")) {
    return "loop";
  }
  if (json_string_is(&tokens[kind], "SwitchStmt")) {
    return "switch";
  }
  if (json_string_is(&tokens[kind], "CompoundStmt")) {
    /* skip direct body of an already-emitted loop or switch */
    size_t parent = ast_parent_node(tokens, node, fn_body);
    if (parent != SIZE_MAX) {
      size_t pkind = json_property(tokens, parent, "kind");
      if (pkind < tokens[parent].next &&
          (json_string_is(&tokens[pkind], "ForStmt") ||
           json_string_is(&tokens[pkind], "WhileStmt") ||
           json_string_is(&tokens[pkind], "DoStmt") ||
           json_string_is(&tokens[pkind], "CXXForRangeStmt") ||
           json_string_is(&tokens[pkind], "SwitchStmt"))) {
        return NULL;
      }
    }
    return "block";
  }
  return NULL;
}

static int ast_extract_subblocks(const json_token_t *tokens, size_t token_count,
                                 size_t fn_body, int fn_start_line,
                                 const char *fn_name, int dimension,
                                 int min_block_nodes, vex_code_unit_t *units,
                                 int max_units, int *count) {
  if (min_block_nodes <= 0) {
    return 1;
  }
  ast_loc_state_t loc = {
      .cursor = fn_body, .in_main = 1, .line = fn_start_line};
  size_t node;
  for (node = fn_body; node < tokens[fn_body].next && *count < max_units;
       node = ast_next(tokens, node, fn_body, 1)) {
    const char *sub_kind = ast_subblock_kind(tokens, node, fn_body);
    if (!sub_kind) {
      continue;
    }
    ast_loc_advance(tokens, token_count, node, &loc);
    size_t range = json_property(tokens, node, "range");
    if (range >= tokens[node].next || tokens[range].type != '{') {
      continue;
    }
    int so = 0, eo = 0, sl = loc.line, sc = 1, el = loc.line, ec = 1, tl = 0;
    size_t begin = json_property(tokens, range, "begin");
    size_t end = json_property(tokens, range, "end");
    if (begin < tokens[range].next && tokens[begin].type == '{') {
      ast_apply_loc_fields(tokens, begin, &loc, &so, &sl, &sc, NULL);
    }
    if (end < tokens[range].next && tokens[end].type == '{') {
      ast_apply_loc_fields(tokens, end, &loc, &eo, &el, &ec, &tl);
      if (tl > 0 && eo <= INT_MAX - tl) {
        eo += tl;
      }
    }
    loc.cursor = tokens[range].next;
    if (!loc.in_main || (el - sl + 1) < 3) {
      continue;
    }
    int rc =
        ast_emit_unit(tokens, token_count, node, dimension, so, eo, sl, sc, el,
                      ec, fn_name, sub_kind, min_block_nodes, &units[*count]);
    if (rc < 0) {
      return 0;
    }
    if (rc > 0) {
      (*count)++;
    }
  }
  return 1;
}

int vex_extract_ast_units(const char *filepath, const char *const *extra_flags,
                          int extra_flag_count, int dimension,
                          int min_block_nodes, vex_code_unit_t *units,
                          int max_units) {
  if (!filepath || filepath[0] == '\0' || dimension <= 0 || !units ||
      max_units <= 0 || extra_flag_count < 0 ||
      (extra_flag_count > 0 && !extra_flags) ||
      (size_t)dimension > SIZE_MAX / sizeof(float)) {
    return -1;
  }
  size_t argc = 7 + (size_t)extra_flag_count;
  char **argv = malloc(argc * sizeof(*argv));
  if (!argv) {
    return -2;
  }
  size_t k = 0;
  argv[k++] = "clang";
  argv[k++] = "-Xclang";
  argv[k++] = "-ast-dump=json";
  argv[k++] = "-fsyntax-only";
  int fi;
  for (fi = 0; fi < extra_flag_count; fi++) {
    argv[k++] = (char *)extra_flags[fi];
  }
  argv[k++] = "--";
  argv[k++] = (char *)filepath;
  argv[k] = NULL;

  pid_t pid = -1;
  FILE *f = vex_safe_popen_read(argv, &pid);
  free(argv);
  if (!f) {
    return -1;
  }

  size_t size = 0;
  size_t capacity = 32768;
  char *json = malloc(capacity);
  int error = json ? 0 : -2;
  while (!error) {
    size_t received = fread(json + size, 1, capacity - size - 1, f);
    size += received;
    if (feof(f) || ferror(f)) {
      if (ferror(f)) {
        error = -1;
      }
      break;
    }
    if (capacity > SIZE_MAX / 2) {
      error = -2;
      break;
    }
    capacity *= 2;
    char *larger = realloc(json, capacity);
    if (!larger) {
      error = -2;
      break;
    }
    json = larger;
  }
  int status = vex_safe_pclose(f, pid);
  if (status < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    error = error ? error : -1;
  }

  json_parser_t parser = {0};
  int count = 0;
  if (!error) {
    json[size] = '\0';
    parser.cursor = json;
    if (!json_value(&parser)) {
      error = parser.allocation_failed ? -2 : -1;
    } else {
      json_whitespace(&parser);
      if (*parser.cursor || parser.tokens[0].type != '{') {
        error = -1;
      }
    }
  }

  ast_source_t source = {0};
  if (!error) {
    ast_load_source(filepath, &source);
    ast_loc_state_t loc_state = {.cursor = 0, .in_main = 0, .line = 1};
    size_t node = 0;
    while (node < parser.tokens[0].next && count < max_units) {
      int descend = 1;
      ast_loc_advance(parser.tokens, parser.count, node, &loc_state);
      size_t kind = json_property(parser.tokens, node, "kind");
      size_t inner = json_property(parser.tokens, node, "inner");
      size_t implicit = json_property(parser.tokens, node, "isImplicit");
      int is_implicit = implicit < parser.tokens[node].next &&
                        parser.tokens[implicit].type == 't';
      /* skip implicit and explicit class template instantiations */
      if (kind < parser.tokens[node].next &&
          json_string_is(&parser.tokens[kind],
                         "ClassTemplateSpecializationDecl") &&
          (ast_parent_kind_is(parser.tokens, node, 0, "ClassTemplateDecl") ||
           ast_is_explicit_class_instantiation(parser.tokens, node, inner))) {
        descend = 0;
      } else if (!is_implicit && kind < parser.tokens[node].next &&
                 ast_is_function_kind(&parser.tokens[kind]) &&
                 inner < parser.tokens[node].next &&
                 parser.tokens[inner].type == '[') {
        /* skip function template instantiations while keeping patterns */
        int is_fn_inst =
            json_property(parser.tokens, node, "TemplateInstantiationPattern") <
                parser.tokens[node].next ||
            (ast_parent_kind_is(parser.tokens, node, 0,
                                "FunctionTemplateDecl") &&
             ast_has_child_kind(parser.tokens, inner, "TemplateArgument"));
        if (is_fn_inst) {
          descend = 0;
          node = ast_next(parser.tokens, node, 0, descend);
          continue;
        }
        size_t loc = json_property(parser.tokens, node, "loc");
        size_t range = json_property(parser.tokens, node, "range");
        ast_loc_point_t loc_pt = {
            .in_main = loc_state.in_main, .line = loc_state.line, .col = 1};
        ast_loc_point_t begin_pt = {.line = 1, .col = 1};
        ast_loc_point_t end_pt = {.line = 1, .col = 1};
        if (loc < parser.tokens[node].next && parser.tokens[loc].type == '{') {
          ast_apply_loc_obj(parser.tokens, loc, &loc_state, &source, &loc_pt);
          loc_state.cursor = parser.tokens[loc].next;
        }
        if (range < parser.tokens[node].next &&
            parser.tokens[range].type == '{') {
          size_t begin = json_property(parser.tokens, range, "begin");
          size_t end = json_property(parser.tokens, range, "end");
          if (begin < parser.tokens[range].next &&
              parser.tokens[begin].type == '{') {
            ast_apply_loc_obj(parser.tokens, begin, &loc_state, &source,
                              &begin_pt);
          }
          if (end < parser.tokens[range].next &&
              parser.tokens[end].type == '{') {
            ast_apply_loc_obj(parser.tokens, end, &loc_state, &source, &end_pt);
          }
          loc_state.cursor = parser.tokens[range].next;
        }
        if (loc_pt.in_main) {
          size_t body = SIZE_MAX;
          size_t child;
          for (child = inner + 1; child < parser.tokens[inner].next;
               child = parser.tokens[child].next) {
            size_t ckind = json_property(parser.tokens, child, "kind");
            if (ckind < parser.tokens[child].next &&
                (json_string_is(&parser.tokens[ckind], "CompoundStmt") ||
                 json_string_is(&parser.tokens[ckind], "CXXTryStmt"))) {
              body = child;
              break;
            }
          }
          if (body != SIZE_MAX) {
            ast_loc_point_t min_start = {.line = 1, .col = 1};
            ast_loc_point_t max_end = {.line = 1, .col = 1};
            ast_expand_main_bounds(&loc_pt, &min_start, &max_end);
            ast_expand_main_bounds(&begin_pt, &min_start, &max_end);
            ast_expand_main_bounds(&end_pt, &min_start, &max_end);
            if (end_pt.valid && end_pt.in_main && end_pt.from_macro) {
              ast_loc_point_t inv_end = {0};
              if (ast_macro_invocation_end(&source, &end_pt, &inv_end)) {
                ast_expand_main_bounds(&inv_end, &min_start, &max_end);
              }
            }
            if (!begin_pt.valid || !begin_pt.in_main || !end_pt.valid ||
                !end_pt.in_main) {
              ast_scan_subtree_main_bounds(parser.tokens, parser.count,
                                           parser.tokens[node].next, loc_state,
                                           &source, &min_start, &max_end);
            }
            int so = min_start.valid ? min_start.offset : 0;
            int sl = min_start.valid ? min_start.line : loc_pt.line;
            int sc = min_start.valid ? min_start.col : loc_pt.col;
            int eo = max_end.valid ? ast_point_end_offset(&max_end) : so;
            int el = max_end.valid ? max_end.line : sl;
            int ec = max_end.valid ? max_end.col : sc;
            if (eo < so) {
              eo = so;
            }
            if (el < sl || (el == sl && ec < sc)) {
              el = sl;
              ec = sc;
            }
            char fn_name[128];
            ast_format_fn_name(parser.tokens, node, 0, fn_name,
                               sizeof(fn_name));
            int rc = ast_emit_unit(parser.tokens, parser.count, node, dimension,
                                   so, eo, sl, sc, el, ec, fn_name, "fn", 1,
                                   &units[count]);
            if (rc < 0) {
              error = -2;
              break;
            }
            if (rc > 0) {
              count++;
            }
            if (count < max_units &&
                !ast_extract_subblocks(parser.tokens, parser.count, body, sl,
                                       fn_name, dimension, min_block_nodes,
                                       units, max_units, &count)) {
              error = -2;
              break;
            }
            descend = 0;
          }
        }
      }
      node = ast_next(parser.tokens, node, 0, descend);
    }
  }
  free(source.data);

  free(parser.tokens);
  free(json);
  if (error) {
    vex_code_units_free(units, count);
    return error;
  }
  return count;
}
static void parse_llvm_define_name(const char *line, char *out,
                                   size_t out_size) {
  out[0] = '\0';
  const char *at = strchr(line, '@');
  if (!at) {
    snprintf(out, out_size, "<llvm_fn>");
    return;
  }
  at++;
  int quoted = (*at == '"');
  if (quoted) {
    at++;
  }
  size_t n = 0;
  while (*at && n + 1 < out_size) {
    if (quoted && *at == '"') {
      break;
    }
    if (!quoted && (*at == '(' || *at == ' ' || *at == '\t' || *at == '\n')) {
      break;
    }
    out[n++] = *at++;
  }
  out[n] = '\0';
  if (!out[0]) {
    snprintf(out, out_size, "<llvm_fn>");
  }
}

int vex_extract_llvm_units(const char *filepath, const char *const *extra_flags,
                           int extra_flag_count, int dimension,
                           int min_instructions, vex_code_unit_t *units,
                           int max_units) {
  if (!filepath || filepath[0] == '\0' || dimension <= 0 || !units ||
      max_units <= 0 || extra_flag_count < 0 ||
      (extra_flag_count > 0 && !extra_flags) ||
      (size_t)dimension > SIZE_MAX / sizeof(float)) {
    return -1;
  }
  if (min_instructions < 1) {
    min_instructions = 1;
  }
  size_t argc = 10 + (size_t)extra_flag_count;
  char **argv = malloc(argc * sizeof(*argv));
  if (!argv) {
    return -2;
  }
  size_t k = 0;
  argv[k++] = "clang";
  argv[k++] = "-O0";
  argv[k++] = "-S";
  argv[k++] = "-emit-llvm";
  argv[k++] = "-o";
  argv[k++] = "-";
  int fi;
  for (fi = 0; fi < extra_flag_count; fi++) {
    argv[k++] = (char *)extra_flags[fi];
  }
  argv[k++] = "-gline-tables-only";
  argv[k++] = "--";
  argv[k++] = (char *)filepath;
  argv[k] = NULL;

  pid_t pid = -1;
  FILE *f = vex_safe_popen_read(argv, &pid);
  free(argv);
  if (!f) {
    return -1;
  }

  typedef struct {
    char name[128];
    uint32_t *ops;
    int op_count;
    int dbg_id;
  } pending_llvm_unit_t;

  pending_llvm_unit_t *pending = NULL;
  int pend_count = 0, pend_cap = 0;
  uint32_t *ops = NULL;
  int op_count = 0, op_cap = 0;
  char fn_name[128] = {0};
  int cur_dbg_id = -1;
  int has_active = 0;
  int error = 0;

  llvm_dbg_map_t dbg;
  memset(&dbg, 0, sizeof(dbg));
  dbg.main_path = filepath;
  dbg.have_main_st = (stat(filepath, &dbg.main_st) == 0);
  if (!llvm_dbg_scan_line_directives(filepath, &dbg)) {
    error = -2;
  }

  char *line = NULL;
  size_t line_cap = 0;
  int lrc = 0;

  while (!error && (lrc = vex_read_line(f, &line, &line_cap)) > 0) {
    if (strncmp(line, "define ", 7) == 0) {
      if (has_active && op_count >= min_instructions) {
        if (pend_count == pend_cap) {
          int ncap = pend_cap ? pend_cap * 2 : 32;
          pending_llvm_unit_t *np =
              realloc(pending, (size_t)ncap * sizeof(*np));
          if (!np) {
            error = -2;
            break;
          }
          pending = np;
          pend_cap = ncap;
        }
        uint32_t *copy = malloc((size_t)op_count * sizeof(*copy));
        if (!copy) {
          error = -2;
          break;
        }
        memcpy(copy, ops, (size_t)op_count * sizeof(*copy));
        snprintf(pending[pend_count].name, sizeof(pending[pend_count].name),
                 "%s", fn_name);
        pending[pend_count].ops = copy;
        pending[pend_count].op_count = op_count;
        pending[pend_count].dbg_id = cur_dbg_id;
        pend_count++;
      }
      op_count = 0;
      parse_llvm_define_name(line, fn_name, sizeof(fn_name));
      cur_dbg_id = parse_llvm_dbg_id(line);
      has_active = 1;
      continue;
    }
    if (has_active && line[0] == '}') {
      if (op_count >= min_instructions) {
        if (pend_count == pend_cap) {
          int ncap = pend_cap ? pend_cap * 2 : 32;
          pending_llvm_unit_t *np =
              realloc(pending, (size_t)ncap * sizeof(*np));
          if (!np) {
            error = -2;
            break;
          }
          pending = np;
          pend_cap = ncap;
        }
        uint32_t *copy = malloc((size_t)op_count * sizeof(*copy));
        if (!copy) {
          error = -2;
          break;
        }
        memcpy(copy, ops, (size_t)op_count * sizeof(*copy));
        snprintf(pending[pend_count].name, sizeof(pending[pend_count].name),
                 "%s", fn_name);
        pending[pend_count].ops = copy;
        pending[pend_count].op_count = op_count;
        pending[pend_count].dbg_id = cur_dbg_id;
        pend_count++;
      }
      op_count = 0;
      has_active = 0;
      cur_dbg_id = -1;
      continue;
    }
    if (line[0] == '!') {
      if (!llvm_dbg_parse_meta_line(line, &dbg)) {
        error = -2;
        break;
      }
      continue;
    }
    if (has_active && line[0] == ' ' && line[1] == ' ' && line[2] != ' ' &&
        line[2] != '#') {
      char *ptr = line + 2;
      if (*ptr == '%') {
        char *eq = strchr(ptr, '=');
        if (eq) {
          ptr = eq + 1;
          while (*ptr == ' ' || *ptr == '\t') {
            ptr++;
          }
        }
      }
      char mnem[64];
      size_t m = 0;
      while (*ptr && *ptr != ' ' && *ptr != '\t' && *ptr != '\n' &&
             *ptr != '\r' && m + 1 < sizeof(mnem)) {
        mnem[m++] = *ptr++;
      }
      mnem[m] = '\0';
      if (m > 0 && !vex_push_opcode_hash(&ops, &op_count, &op_cap,
                                         vex_murmur3_32_bytes(mnem, m))) {
        error = -2;
        break;
      }
    }
  }
  if (lrc < 0) {
    error = -2;
  }

  int unit_count = 0;
  if (!error) {
    int pi;
    for (pi = 0; pi < pend_count && unit_count < max_units; pi++) {
      if (!llvm_dbg_fn_in_main(&dbg, pending[pi].dbg_id)) {
        continue;
      }
      int rc = vex_opcode_emit_unit(pending[pi].ops, pending[pi].op_count,
                                    dimension, 0, pending[pi].name, "ir",
                                    min_instructions, &units[unit_count]);
      if (rc < 0) {
        error = -2;
        break;
      }
      if (rc > 0) {
        unit_count++;
      }
    }
    if (!error && has_active && unit_count < max_units &&
        llvm_dbg_fn_in_main(&dbg, cur_dbg_id)) {
      int rc = vex_opcode_emit_unit(ops, op_count, dimension, 0, fn_name, "ir",
                                    min_instructions, &units[unit_count]);
      if (rc < 0) {
        error = -2;
      } else if (rc > 0) {
        unit_count++;
      }
    }
  }

  {
    int pi;
    for (pi = 0; pi < pend_count; pi++) {
      free(pending[pi].ops);
    }
    free(pending);
  }
  free(line);
  free(ops);
  llvm_dbg_map_free(&dbg);
  int read_failed = ferror(f);
  int status = vex_safe_pclose(f, pid);
  if (!error && (read_failed || status < 0 || !WIFEXITED(status) ||
                 WEXITSTATUS(status) != 0)) {
    error = -1;
  }
  if (error) {
    vex_code_units_free(units, unit_count);
    return error;
  }
  return unit_count;
}
