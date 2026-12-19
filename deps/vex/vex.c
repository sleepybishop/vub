#include "vex.h"
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

/* murmurhash3_x86_32 over raw byte sequences */
static uint32_t murmur3_32_bytes(const void *data, size_t len) {
  const uint8_t *bytes = (const uint8_t *)data;
  const size_t nblocks = len / 4;
  uint32_t h1 = 0;
  const uint32_t c1 = 0xcc9e2d51U;
  const uint32_t c2 = 0x1b873593U;

  size_t i;
  for (i = 0; i < nblocks; i++) {
    uint32_t k1;
    memcpy(&k1, bytes + (i * 4), sizeof(uint32_t));
    k1 *= c1;
    k1 = (k1 << 15) | (k1 >> 17);
    k1 *= c2;

    h1 ^= k1;
    h1 = (h1 << 13) | (h1 >> 19);
    h1 = h1 * 5U + 0xe6546b64U;
  }

  const uint8_t *tail = bytes + (nblocks * 4);
  uint32_t k1 = 0;
  switch (len & 3) {
  case 3:
    k1 ^= (uint32_t)tail[2] << 16;
    /* fallthrough */
  case 2:
    k1 ^= (uint32_t)tail[1] << 8;
    /* fallthrough */
  case 1:
    k1 ^= (uint32_t)tail[0];
    k1 *= c1;
    k1 = (k1 << 15) | (k1 >> 17);
    k1 *= c2;
    h1 ^= k1;
  }

  h1 ^= (uint32_t)len;
  h1 ^= h1 >> 16;
  h1 *= 0x85ebca6bU;
  h1 ^= h1 >> 13;
  h1 *= 0xc2b2ae35U;
  h1 ^= h1 >> 16;
  return h1;
}

/* case-insensitive murmurhash3_x86_32 for text and code tokens */
static uint32_t murmur3_32_lower(const char *str) {
  uint8_t buf[256];
  size_t len = 0;
  while (*str && len < sizeof(buf)) {
    buf[len++] = (uint8_t)tolower((unsigned char)*str++);
  }
  return murmur3_32_bytes(buf, len);
}

static int valid_parse_args(const char *filepath, int dimension,
                            const vex_segment_t *segments, int max_segments) {
  return filepath && filepath[0] != '\0' && dimension > 0 && segments &&
         max_segments > 0 && (size_t)dimension <= SIZE_MAX / sizeof(float);
}

static void free_emitted_segments(vex_segment_t *segments, int count) {
  int i;
  for (i = 0; i < count; i++) {
    free(segments[i].vector);
    memset(&segments[i], 0, sizeof(segments[i]));
  }
}

/* L2 normalization helper */
static void normalize_vector(float *vector, int dimension) {
  double sum_sq = 0.0;
  int i;
  for (i = 0; i < dimension; i++) {
    sum_sq += (double)vector[i] * (double)vector[i];
  }
  if (sum_sq > 0.0) {
    double inv_norm = 1.0 / sqrt(sum_sq);
    for (i = 0; i < dimension; i++) {
      vector[i] = (float)((double)vector[i] * inv_norm);
    }
  }
}

static int emit_segment(vex_segment_t *seg, float *vector, int dimension,
                        int start_offset, int end_offset, int start_line,
                        int start_col, int end_line, int end_col,
                        const char *tag) {
  normalize_vector(vector, dimension);
  memset(seg, 0, sizeof(*seg));
  seg->vector = malloc((size_t)dimension * sizeof(float));
  if (!seg->vector) {
    return 0;
  }
  memcpy(seg->vector, vector, (size_t)dimension * sizeof(float));
  seg->start_offset = start_offset;
  seg->end_offset = end_offset;
  seg->start_line = start_line;
  seg->start_col = start_col;
  seg->end_line = end_line;
  seg->end_col = end_col;
  seg->boost = 1.0f;
  snprintf(seg->tag, sizeof(seg->tag), "%s", tag ? tag : "");
  return 1;
}

/* parse unstructured text file into sentence segments */
int vex_parse_text(const char *filepath, int dimension, vex_segment_t *segments,
                   int max_segments) {
  if (!valid_parse_args(filepath, dimension, segments, max_segments)) {
    return -1;
  }
  FILE *f = fopen(filepath, "r");
  if (!f) {
    return -1;
  }

  float *vector = calloc((size_t)dimension, sizeof(float));
  if (!vector) {
    fclose(f);
    return -2;
  }

  int seg_count = 0;
  int current_line = 1;
  int current_col = 1;
  int char_offset = 0;

  char word[256];
  int word_idx = 0;

  int start_offset = 0;
  int start_line = 1;
  int start_col = 1;
  int in_sentence = 0;
  int has_words = 0;
  int c;

  while ((c = fgetc(f)) != EOF) {
    char_offset++;

    if (isalnum((unsigned char)c)) {
      if (!in_sentence) {
        start_offset = char_offset - 1;
        start_line = current_line;
        start_col = current_col;
        in_sentence = 1;
      }
      if (word_idx < (int)sizeof(word) - 1) {
        word[word_idx++] = (char)c;
      }
    } else if (word_idx > 0) {
      word[word_idx] = '\0';
      vector[murmur3_32_lower(word) % (uint32_t)dimension] += 1.0f;
      word_idx = 0;
      has_words = 1;
    }

    if (c == '.' || c == '?' || c == '!' || c == '\n') {
      if (has_words && seg_count < max_segments) {
        if (!emit_segment(&segments[seg_count], vector, dimension, start_offset,
                          char_offset, start_line, start_col, current_line,
                          current_col, "text")) {
          free_emitted_segments(segments, seg_count);
          free(vector);
          fclose(f);
          return -2;
        }
        seg_count++;
        memset(vector, 0, (size_t)dimension * sizeof(float));
        has_words = 0;
        in_sentence = 0;
      }
    }

    if (c == '\n') {
      current_line++;
      current_col = 1;
    } else {
      current_col++;
    }
  }

  if (ferror(f)) {
    free_emitted_segments(segments, seg_count);
    free(vector);
    fclose(f);
    return -1;
  }

  if (word_idx > 0) {
    word[word_idx] = '\0';
    vector[murmur3_32_lower(word) % (uint32_t)dimension] += 1.0f;
    has_words = 1;
  }

  if (has_words && seg_count < max_segments) {
    if (!emit_segment(&segments[seg_count], vector, dimension, start_offset,
                      char_offset, start_line, start_col, current_line,
                      current_col, "text")) {
      free_emitted_segments(segments, seg_count);
      free(vector);
      fclose(f);
      return -2;
    }
    seg_count++;
  }

  free(vector);
  fclose(f);
  return seg_count;
}

typedef struct {
  FILE *file;
  unsigned char buf[32];
  int count;
} code_stream_t;

static int stream_getc(code_stream_t *stream) {
  if (stream->count > 0) {
    return stream->buf[--stream->count];
  }
  return fgetc(stream->file);
}

static void stream_ungetc(code_stream_t *stream, int c) {
  if (c != EOF && stream->count < (int)sizeof(stream->buf)) {
    stream->buf[stream->count++] = (unsigned char)c;
  }
}

static int raw_string_prefix(const char *prefix, int length) {
  return (length == 1 && prefix[0] == 'R') ||
         (length == 2 && prefix[1] == 'R' &&
          (prefix[0] == 'u' || prefix[0] == 'U' || prefix[0] == 'L')) ||
         (length == 3 && memcmp(prefix, "u8R", 3) == 0);
}

/* probe <=16 delimiter chars before '('; rewind on ordinary strings */
static int try_raw_string_open(code_stream_t *stream, char *delimiter,
                               int *delimiter_length) {
  unsigned char probe[17];
  int count = 0;
  while (count <= 16) {
    int ch = stream_getc(stream);
    if (ch == EOF) {
      break;
    }
    probe[count++] = (unsigned char)ch;
    if (ch == '(') {
      *delimiter_length = count - 1;
      if (*delimiter_length > 0) {
        memcpy(delimiter, probe, (size_t)*delimiter_length);
      }
      return 1;
    }
    if (count > 16 || ch <= ' ' || ch >= 127 || ch == ')' || ch == '\\') {
      break;
    }
  }
  while (count > 0) {
    stream_ungetc(stream, probe[--count]);
  }
  return 0;
}

/* parse C/C++ source code file into block-level segments */
int vex_parse_code(const char *filepath, int dimension, vex_segment_t *segments,
                   int max_segments) {
  if (!valid_parse_args(filepath, dimension, segments, max_segments)) {
    return -1;
  }
  FILE *f = fopen(filepath, "r");
  if (!f) {
    return -1;
  }

  float *vector = calloc((size_t)dimension, sizeof(float));
  if (!vector) {
    fclose(f);
    return -2;
  }

  code_stream_t stream = {.file = f};
  int depth = 0;
  int current_line = 1;
  int current_col = 1;
  int char_offset = 0;
  /* in C files, R may be a macro before an ordinary string */
  const char *extension = strrchr(filepath, '.');
  int allow_raw_strings = !extension || strcmp(extension, ".c") != 0;

  int in_comment = 0; /* 1: block comment, 2: line comment */
  int quote = 0;
  int escape = 0;
  int raw_string = 0;
  char raw_delimiter[16];
  int raw_length = 0;
  int raw_match = 0;
  char literal_prefix[3];
  int literal_prefix_length = 0;
  enum {
    CODE_TOKEN_NONE,
    CODE_TOKEN_IDENTIFIER,
    CODE_TOKEN_NUMBER
  } token = CODE_TOKEN_NONE;
  int previous = 0;

  int seg_count = 0;
  char word[256];
  int word_idx = 0;

  int start_line = 1;
  int start_col = 1;
  int start_offset = 0;

  int c;
  while ((c = stream_getc(&stream)) != EOF) {
    char_offset++;

    if (raw_string) {
      if (raw_match > 0 && raw_match <= raw_length &&
          c == raw_delimiter[raw_match - 1]) {
        raw_match++;
      } else if (raw_match == raw_length + 1 && c == '"') {
        raw_string = 0;
        raw_match = 0;
      } else {
        raw_match = c == ')' ? 1 : 0;
      }
    } else if (in_comment == 1) {
      if (c == '*') {
        int next = stream_getc(&stream);
        if (next == '/') {
          char_offset++;
          current_col++;
          in_comment = 0;
        } else if (next != EOF) {
          stream_ungetc(&stream, next);
        }
      }
    } else if (in_comment == 2) {
      if (c == '\n') {
        in_comment = 0;
      }
    } else if (quote) {
      if (escape) {
        escape = 0;
      } else if (c == '\\') {
        escape = 1;
      } else if (c == quote) {
        quote = 0;
      }
    } else {
      if (c == '/') {
        int next = stream_getc(&stream);
        if (next == '*' || next == '/') {
          char_offset++;
          current_col++;
          in_comment = (next == '*') ? 1 : 2;
          token = CODE_TOKEN_NONE;
          if (word_idx > 0 && depth > 0) {
            word[word_idx] = '\0';
            vector[murmur3_32_lower(word) % (uint32_t)dimension] += 1.0f;
            word_idx = 0;
          }
          goto track_char;
        } else if (next != EOF) {
          stream_ungetc(&stream, next);
        }
      }

      /* track preprocessing numbers so C++ digit separators stay intact */
      int separator = 0;
      int identifier_before = token == CODE_TOKEN_IDENTIFIER;
      if (token == CODE_TOKEN_NUMBER) {
        if (c == '\'') {
          int next = stream_getc(&stream);
          separator =
              next != EOF && (isalnum((unsigned char)next) || next == '_');
          if (next != EOF) {
            stream_ungetc(&stream, next);
          }
        }
        int exponent_sign =
            (c == '+' || c == '-') && (previous == 'e' || previous == 'E' ||
                                       previous == 'p' || previous == 'P');
        if (!isalnum((unsigned char)c) && c != '_' && c != '.' &&
            !exponent_sign && !separator) {
          token = CODE_TOKEN_NONE;
        }
      } else if (token == CODE_TOKEN_IDENTIFIER && !isalnum((unsigned char)c) &&
                 c != '_') {
        token = CODE_TOKEN_NONE;
      }
      if (token == CODE_TOKEN_NONE) {
        if (isdigit((unsigned char)c)) {
          token = CODE_TOKEN_NUMBER;
        } else if (isalpha((unsigned char)c) || c == '_') {
          token = CODE_TOKEN_IDENTIFIER;
        } else if (c == '.') {
          int next = stream_getc(&stream);
          if (next != EOF) {
            if (isdigit((unsigned char)next)) {
              token = CODE_TOKEN_NUMBER;
            }
            stream_ungetc(&stream, next);
          }
        }
      }
      if (token == CODE_TOKEN_IDENTIFIER) {
        if (!identifier_before) {
          literal_prefix_length = 0;
        }
        if (literal_prefix_length < (int)sizeof(literal_prefix)) {
          literal_prefix[literal_prefix_length] = (char)c;
        }
        if (literal_prefix_length <= (int)sizeof(literal_prefix)) {
          literal_prefix_length++;
        }
      }
      previous = c;
      if (separator) {
        goto track_char;
      }

      if (c == '"' || c == '\'') {
        if (allow_raw_strings && c == '"' && identifier_before &&
            raw_string_prefix(literal_prefix, literal_prefix_length) &&
            try_raw_string_open(&stream, raw_delimiter, &raw_length)) {
          raw_string = 1;
          raw_match = 0;
          char_offset += raw_length + 1;
          current_col += raw_length + 1;
        } else {
          quote = c;
        }
        token = CODE_TOKEN_NONE;
        if (word_idx > 0 && depth > 0) {
          word[word_idx] = '\0';
          vector[murmur3_32_lower(word) % (uint32_t)dimension] += 1.0f;
          word_idx = 0;
        }
        goto track_char;
      }

      if (c == '{') {
        if (depth == 0) {
          start_line = current_line;
          start_col = current_col;
          start_offset = char_offset - 1;
          memset(vector, 0, (size_t)dimension * sizeof(float));
        }
        depth++;
        if (word_idx > 0 && depth > 1) {
          word[word_idx] = '\0';
          vector[murmur3_32_lower(word) % (uint32_t)dimension] += 1.0f;
          word_idx = 0;
        }
        goto track_char;
      }

      if (depth > 0) {
        if (isalnum((unsigned char)c) || c == '_') {
          if (word_idx < (int)sizeof(word) - 1) {
            word[word_idx++] = (char)c;
          }
        } else if (word_idx > 0) {
          word[word_idx] = '\0';
          vector[murmur3_32_lower(word) % (uint32_t)dimension] += 1.0f;
          word_idx = 0;
        }
      }

      if (c == '}') {
        if (depth > 0) {
          depth--;
          if (depth == 0 && seg_count < max_segments) {
            if (!emit_segment(&segments[seg_count], vector, dimension,
                              start_offset, char_offset, start_line, start_col,
                              current_line, current_col, "code")) {
              free_emitted_segments(segments, seg_count);
              free(vector);
              fclose(f);
              return -2;
            }
            seg_count++;
          }
        }
        goto track_char;
      }
    }

  track_char:
    if (c == '\n') {
      current_line++;
      current_col = 1;
    } else {
      current_col++;
    }
  }

  if (ferror(f)) {
    free_emitted_segments(segments, seg_count);
    free(vector);
    fclose(f);
    return -1;
  }

  free(vector);
  fclose(f);
  return seg_count;
}

static int create_cloexec_pipe(int p[2]) {
#if (defined(__linux__) && defined(_GNU_SOURCE)) ||                            \
    ((defined(__FreeBSD__) || defined(__OpenBSD__) ||                          \
      defined(__DragonFly__)) &&                                               \
     defined(__BSD_VISIBLE) && __BSD_VISIBLE) ||                               \
    (defined(__NetBSD__) && defined(_NETBSD_SOURCE))
  return pipe2(p, O_CLOEXEC);
#else
  if (pipe(p) < 0) {
    return -1;
  }
  if (fcntl(p[0], F_SETFD, FD_CLOEXEC) < 0 ||
      fcntl(p[1], F_SETFD, FD_CLOEXEC) < 0) {
    int saved = errno;
    close(p[0]);
    close(p[1]);
    errno = saved;
    return -1;
  }
  return 0;
#endif
}

static FILE *safe_popen_read(char *const argv[], pid_t *pid_out) {
  int p[2];
  if (create_cloexec_pipe(p) < 0)
    return NULL;

  pid_t pid = fork();
  if (pid < 0) {
    close(p[0]);
    close(p[1]);
    return NULL;
  }

  if (pid == 0) {
    close(p[0]);
    dup2(p[1], STDOUT_FILENO);
    close(p[1]);

    int devnull = open("/dev/null", O_WRONLY | O_CLOEXEC);
    if (devnull >= 0) {
      dup2(devnull, STDERR_FILENO);
      close(devnull);
    }

    execvp(argv[0], argv);
    _exit(127);
  }

  close(p[1]);
  *pid_out = pid;
  FILE *f = fdopen(p[0], "r");
  if (!f) {
    close(p[0]);
    while (waitpid(pid, NULL, 0) < 0 && errno == EINTR) {
    }
  }
  return f;
}

static int safe_pclose(FILE *f, pid_t pid) {
  fclose(f);
  int status = -1;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) {
      return -1;
    }
  }
  return status;
}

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
    state->in_main = 1;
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

static void ast_histogram(const json_token_t *tokens, size_t root,
                          float *vector, int dimension) {
  size_t node;
  for (node = root; node < tokens[root].next;
       node = ast_next(tokens, node, root, 1)) {
    size_t kind = json_property(tokens, node, "kind");
    if (kind < tokens[node].next && tokens[kind].type == '"') {
      uint32_t hash = murmur3_32_bytes(tokens[kind].text, tokens[kind].length);
      vector[hash % (uint32_t)dimension] += 1.0f;
    }
  }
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
          if (!emit_segment(&segments[*count], vector, dimension, start_offset,
                            end_offset, start_line, start_col, end_line,
                            end_col, "code")) {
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
  if (!valid_parse_args(filepath, dimension, segments, max_segments)) {
    return -1;
  }
  char *argv[] = {
      "clang",          "-Xclang", "-ast-dump=json", "-fsyntax-only", "--",
      (char *)filepath, NULL};
  pid_t pid = -1;
  FILE *f = safe_popen_read(argv, &pid);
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
  int status = safe_pclose(f, pid);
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
    free_emitted_segments(segments, count);
    return error;
  }
  return count;
}

/* parse code using LLVM IR instruction histograms */
int vex_parse_code_llvm(const char *filepath, int dimension,
                        vex_segment_t *segments, int max_segments) {
  if (!valid_parse_args(filepath, dimension, segments, max_segments)) {
    return -1;
  }
  char *argv[] = {"clang",          "-O0", "-S", "-emit-llvm", "-o", "-", "--",
                  (char *)filepath, NULL};
  pid_t pid = -1;
  FILE *f = safe_popen_read(argv, &pid);
  if (!f) {
    return -1;
  }

  float *vector = calloc((size_t)dimension, sizeof(float));
  if (!vector) {
    safe_pclose(f, pid);
    return -2;
  }

  int seg_count = 0;
  char line[1024];
  int has_active_seg = 0;
  int at_line_start = 1;
  int error = 0;

  while (fgets(line, sizeof(line), f)) {
    int line_started = at_line_start;
    at_line_start = (strchr(line, '\n') != NULL);
    if (!line_started) {
      continue;
    }

    if (strncmp(line, "define ", 7) == 0) {
      if (has_active_seg && seg_count < max_segments) {
        if (!emit_segment(&segments[seg_count], vector, dimension, 0, 0, 1, 1,
                          1, 1, "code")) {
          error = -2;
          break;
        }
        seg_count++;
      }
      memset(vector, 0, (size_t)dimension * sizeof(float));
      has_active_seg = 1;
      continue;
    }

    if (has_active_seg && line[0] == '}') {
      if (seg_count < max_segments) {
        if (!emit_segment(&segments[seg_count], vector, dimension, 0, 0, 1, 1,
                          1, 1, "code")) {
          error = -2;
          break;
        }
        seg_count++;
      }
      memset(vector, 0, (size_t)dimension * sizeof(float));
      has_active_seg = 0;
      continue;
    }

    if (strncmp(line, "attributes ", 11) == 0) {
      while (fgets(line, sizeof(line), f)) {
      }
      break;
    }

    if (has_active_seg && line[0] == ' ' && line[1] == ' ' && line[2] != ' ') {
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
        int dim = (int)(murmur3_32_bytes(mnemonic, (size_t)m_idx) %
                        (uint32_t)dimension);
        vector[dim] += 1.0f;
      }
    }
  }

  if (!error && has_active_seg && seg_count < max_segments) {
    if (!emit_segment(&segments[seg_count], vector, dimension, 0, 0, 1, 1, 1, 1,
                      "code")) {
      error = -2;
    } else {
      seg_count++;
    }
  }

  free(vector);
  int read_failed = ferror(f);
  int status = safe_pclose(f, pid);
  if (!error && (read_failed || status < 0 || !WIFEXITED(status) ||
                 WEXITSTATUS(status) != 0)) {
    error = -1;
  }
  if (error) {
    free_emitted_segments(segments, seg_count);
    return error;
  }
  return seg_count;
}

/* check if a line is a function start label in objdump output */
static int is_function_start(const char *line) {
  const char *p = line;
  while (*p == ' ' || *p == '\t') {
    p++;
  }
  int hex_digits = 0;
  while (*p && ((*p >= '0' && *p <= '9') || (*p >= 'a' && *p <= 'f') ||
                (*p >= 'A' && *p <= 'F'))) {
    p++;
    hex_digits++;
  }
  if (hex_digits == 0 || (*p != ' ' && *p != '\t')) {
    return 0;
  }
  while (*p == ' ' || *p == '\t') {
    p++;
  }
  if (*p != '<') {
    return 0;
  }
  p++;
  if (!*p || *p == '>') {
    return 0;
  }
  while (*p && *p != '>') {
    p++;
  }
  return *p == '>' && *(p + 1) == ':';
}

/* parse raw object file (.o) using objdump disassembly */
int vex_parse_code_object(const char *filepath, int dimension,
                          vex_segment_t *segments, int max_segments) {
  if (!valid_parse_args(filepath, dimension, segments, max_segments)) {
    return -1;
  }
  char *argv[] = {"objdump", "-d", "--", (char *)filepath, NULL};
  pid_t pid = -1;
  FILE *f = safe_popen_read(argv, &pid);
  if (!f) {
    return -1;
  }

  float *vector = calloc((size_t)dimension, sizeof(float));
  if (!vector) {
    safe_pclose(f, pid);
    return -2;
  }

  int seg_count = 0;
  char line[1024];
  int has_active_seg = 0;
  int at_line_start = 1;
  int error = 0;

  while (fgets(line, sizeof(line), f)) {
    int line_started = at_line_start;
    at_line_start = (strchr(line, '\n') != NULL);
    if (!line_started) {
      continue;
    }

    if (is_function_start(line)) {
      if (has_active_seg && seg_count < max_segments) {
        if (!emit_segment(&segments[seg_count], vector, dimension, 0, 0, 1, 1,
                          1, 1, "code")) {
          error = -2;
          break;
        }
        seg_count++;
      }
      memset(vector, 0, (size_t)dimension * sizeof(float));
      has_active_seg = 1;
      continue;
    }

    if (!has_active_seg) {
      continue;
    }

    char *p = strchr(line, ':');
    if (p) {
      p++;
      while (*p == ' ' || *p == '\t') {
        p++;
      }
      while (*p && *p != '\n' && *p != '\r') {
        if (*p == '\t' || (*p == ' ' && *(p + 1) == ' ')) {
          while (*p == ' ' || *p == '\t') {
            p++;
          }
          char mnemonic[64];
          int m_len = 0;
          while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r' &&
                 m_len < 63) {
            mnemonic[m_len++] = *p++;
          }
          mnemonic[m_len] = '\0';
          if (m_len > 0) {
            int index = (int)(murmur3_32_lower(mnemonic) % (uint32_t)dimension);
            vector[index] += 1.0f;
          }
          break;
        }
        p++;
      }
    }
  }

  if (!error && has_active_seg && seg_count < max_segments) {
    if (!emit_segment(&segments[seg_count], vector, dimension, 0, 0, 1, 1, 1, 1,
                      "code")) {
      error = -2;
    } else {
      seg_count++;
    }
  }

  free(vector);
  int read_failed = ferror(f);
  int status = safe_pclose(f, pid);
  if (!error && (read_failed || status < 0 || !WIFEXITED(status) ||
                 WEXITSTATUS(status) != 0)) {
    error = -1;
  }
  if (error) {
    free_emitted_segments(segments, seg_count);
    return error;
  }
  return seg_count;
}
