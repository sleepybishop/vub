#include "vex_internal.h"
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

/* murmurhash3_x86_32 over raw byte sequences */
uint32_t vex_murmur3_32_bytes(const void *data, size_t len) {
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
uint32_t vex_murmur3_32_lower(const char *str) {
  uint8_t buf[256];
  size_t len = 0;
  while (*str && len < sizeof(buf)) {
    buf[len++] = (uint8_t)tolower((unsigned char)*str++);
  }
  return vex_murmur3_32_bytes(buf, len);
}

int vex_valid_parse_args(const char *filepath, int dimension,
                         const vex_segment_t *segments, int max_segments) {
  return filepath && filepath[0] != '\0' && dimension > 0 && segments &&
         max_segments > 0 && (size_t)dimension <= SIZE_MAX / sizeof(float);
}

void vex_free_emitted_segments(vex_segment_t *segments, int count) {
  int i;
  for (i = 0; i < count; i++) {
    free(segments[i].vector);
    memset(&segments[i], 0, sizeof(segments[i]));
  }
}

/* L2 normalization helper */
void vex_normalize_vector(float *vector, int dimension) {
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

int vex_emit_segment(vex_segment_t *seg, float *vector, int dimension,
                     int start_offset, int end_offset, int start_line,
                     int start_col, int end_line, int end_col,
                     const char *tag) {
  vex_normalize_vector(vector, dimension);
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
  if (!vex_valid_parse_args(filepath, dimension, segments, max_segments)) {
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
      vector[vex_murmur3_32_lower(word) % (uint32_t)dimension] += 1.0f;
      word_idx = 0;
      has_words = 1;
    }

    if (c == '.' || c == '?' || c == '!' || c == '\n') {
      if (has_words && seg_count < max_segments) {
        if (!vex_emit_segment(&segments[seg_count], vector, dimension,
                              start_offset, char_offset, start_line, start_col,
                              current_line, current_col, "text")) {
          vex_free_emitted_segments(segments, seg_count);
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
    vex_free_emitted_segments(segments, seg_count);
    free(vector);
    fclose(f);
    return -1;
  }

  if (word_idx > 0) {
    word[word_idx] = '\0';
    vector[vex_murmur3_32_lower(word) % (uint32_t)dimension] += 1.0f;
    has_words = 1;
  }

  if (has_words && seg_count < max_segments) {
    if (!vex_emit_segment(&segments[seg_count], vector, dimension, start_offset,
                          char_offset, start_line, start_col, current_line,
                          current_col, "text")) {
      vex_free_emitted_segments(segments, seg_count);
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
  if (!vex_valid_parse_args(filepath, dimension, segments, max_segments)) {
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
            vector[vex_murmur3_32_lower(word) % (uint32_t)dimension] += 1.0f;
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
          vector[vex_murmur3_32_lower(word) % (uint32_t)dimension] += 1.0f;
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
          vector[vex_murmur3_32_lower(word) % (uint32_t)dimension] += 1.0f;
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
          vector[vex_murmur3_32_lower(word) % (uint32_t)dimension] += 1.0f;
          word_idx = 0;
        }
      }

      if (c == '}') {
        if (depth > 0) {
          depth--;
          if (depth == 0 && seg_count < max_segments) {
            if (!vex_emit_segment(&segments[seg_count], vector, dimension,
                                  start_offset, char_offset, start_line,
                                  start_col, current_line, current_col,
                                  "code")) {
              vex_free_emitted_segments(segments, seg_count);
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
    vex_free_emitted_segments(segments, seg_count);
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

FILE *vex_safe_popen_read(char *const argv[], pid_t *pid_out) {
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

int vex_safe_pclose(FILE *f, pid_t pid) {
  fclose(f);
  int status = -1;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) {
      return -1;
    }
  }
  return status;
}

uint32_t vex_mix_hash_pair(uint32_t a, uint32_t b) {
  uint32_t pair[2] = {a, b};
  return vex_murmur3_32_bytes(pair, sizeof(pair));
}

void vex_add_signed_feature(float *vector, int dimension, uint32_t hash,
                            float weight) {
  uint32_t bucket = (hash & 0x7fffffffU) % (uint32_t)dimension;
  float sign = (hash & 0x80000000U) ? -1.0f : 1.0f;
  vector[bucket] += sign * weight;
}

int vex_count_unique_buckets(const float *vector, int dimension) {
  int unique = 0;
  int i;
  for (i = 0; i < dimension; i++) {
    if (vector[i] != 0.0f) {
      unique++;
    }
  }
  return unique;
}

int vex_read_line(FILE *f, char **buf, size_t *cap) {
  errno = 0;
  ssize_t n = getline(buf, cap, f);
  if (n < 0) {
    if (feof(f) && !ferror(f)) {
      return 0;
    }
    return -1;
  }
  return 1;
}

char *vex_strndup_local(const char *s, size_t n) {
  char *out = malloc(n + 1);
  if (!out) {
    return NULL;
  }
  if (n > 0) {
    memcpy(out, s, n);
  }
  out[n] = '\0';
  return out;
}

void vex_code_units_free(vex_code_unit_t *units, int count) {
  if (!units || count <= 0) {
    return;
  }
  int i;
  for (i = 0; i < count; i++) {
    free(units[i].vector);
    free(units[i].seq_hashes);
    free(units[i].seq_lines);
    free(units[i].source_file);
    memset(&units[i], 0, sizeof(units[i]));
  }
}

int vex_tok_text_is(const char *src, const vex_tok_t *tk, const char *word) {
  size_t wlen = strlen(word);
  return (size_t)tk->len == wlen && memcmp(src + tk->offset, word, wlen) == 0;
}

int vex_kw_in_list(const char *s, size_t n, const char *const *kws) {
  size_t i;
  for (i = 0; kws && kws[i]; i++) {
    if (strlen(kws[i]) == n && memcmp(s, kws[i], n) == 0) {
      return 1;
    }
  }
  return 0;
}

/* refine identifiers into CALL / FIELD / ID for higher structural signal */
void vex_refine_ident_tokens(vex_tok_t *toks, size_t count) {
  uint32_t h_call = vex_murmur3_32_bytes("CALL", 4);
  uint32_t h_field = vex_murmur3_32_bytes("FIELD", 5);
  size_t t;
  for (t = 0; t < count; t++) {
    if (toks[t].kind == VEX_TOK_IDENT) {
      if (t + 1 < count && toks[t + 1].kind == VEX_TOK_LPAREN) {
        toks[t].norm_hash = h_call;
      } else if (t > 0 && toks[t - 1].kind == VEX_TOK_DOT) {
        toks[t].norm_hash = h_field;
      }
    }
  }
}

int vex_emit_token_unit(const vex_tok_t *toks, size_t start_idx, size_t end_idx,
                        int dimension, int line_based_stmts, const char *name,
                        const char *kind, vex_code_unit_t *unit) {
  if (end_idx <= start_idx) {
    return 0;
  }
  float *vec = calloc((size_t)dimension, sizeof(*vec));
  if (!vec) {
    return -1;
  }
  size_t n = end_idx - start_idx;
  size_t i;
  for (i = 0; i < n; i++) {
    uint32_t h0 = toks[start_idx + i].norm_hash;
    vex_add_signed_feature(vec, dimension, vex_mix_hash_pair(0x11U, h0), 0.25f);
    if (i + 1 < n) {
      uint32_t h1 = toks[start_idx + i + 1].norm_hash;
      vex_add_signed_feature(vec, dimension, vex_mix_hash_pair(h0, h1), 1.0f);
    }
    if (i + 2 < n) {
      uint32_t h1 = toks[start_idx + i + 1].norm_hash;
      uint32_t h2 = toks[start_idx + i + 2].norm_hash;
      vex_add_signed_feature(vec, dimension,
                             vex_mix_hash_pair(vex_mix_hash_pair(h0, h1), h2),
                             1.0f);
    }
  }

  /* build per-statement sequence hashes */
  size_t seq_cap = 32;
  uint32_t *seq_hashes = malloc(seq_cap * sizeof(*seq_hashes));
  int *seq_lines = malloc(seq_cap * sizeof(*seq_lines));
  if (!seq_hashes || !seq_lines) {
    free(vec);
    free(seq_hashes);
    free(seq_lines);
    return -1;
  }
  int seq_count = 0;
  uint32_t acc = 0x811c9dc5U;
  int stmt_toks = 0;
  int stmt_line = toks[start_idx].line;
  for (i = start_idx; i < end_idx; i++) {
    const vex_tok_t *tk = &toks[i];
    int boundary = line_based_stmts ? (stmt_toks > 0 && tk->line != stmt_line)
                                    : (tk->kind == VEX_TOK_SEMI ||
                                       tk->kind == VEX_TOK_LBRACE ||
                                       tk->kind == VEX_TOK_RBRACE);
    if (boundary && stmt_toks >= 3) {
      if ((size_t)seq_count == seq_cap) {
        size_t ncap = seq_cap * 2;
        uint32_t *nh = realloc(seq_hashes, ncap * sizeof(*nh));
        int *nl = realloc(seq_lines, ncap * sizeof(*nl));
        if (!nh || !nl) {
          free(vec);
          free(nh ? nh : seq_hashes);
          free(nl ? nl : seq_lines);
          return -1;
        }
        seq_hashes = nh;
        seq_lines = nl;
        seq_cap = ncap;
      }
      seq_hashes[seq_count] = acc ? acc : 1U;
      seq_lines[seq_count] = stmt_line;
      seq_count++;
      acc = 0x811c9dc5U;
      stmt_toks = 0;
    } else if (boundary && !line_based_stmts) {
      acc = 0x811c9dc5U;
      stmt_toks = 0;
      continue;
    }
    if (stmt_toks == 0) {
      stmt_line = tk->line;
    }
    acc = vex_mix_hash_pair(acc, tk->norm_hash);
    stmt_toks++;
  }
  if (stmt_toks >= 3) {
    if ((size_t)seq_count == seq_cap) {
      uint32_t *nh = realloc(seq_hashes, (seq_cap + 1) * sizeof(*nh));
      int *nl = realloc(seq_lines, (seq_cap + 1) * sizeof(*nl));
      if (!nh || !nl) {
        free(vec);
        free(nh ? nh : seq_hashes);
        free(nl ? nl : seq_lines);
        return -1;
      }
      seq_hashes = nh;
      seq_lines = nl;
    }
    seq_hashes[seq_count] = acc ? acc : 1U;
    seq_lines[seq_count] = stmt_line;
    seq_count++;
  }
  if (seq_count == 0) {
    free(seq_hashes);
    free(seq_lines);
    seq_hashes = NULL;
    seq_lines = NULL;
  }

  const vex_tok_t *first = &toks[start_idx];
  const vex_tok_t *last = &toks[end_idx - 1];
  memset(unit, 0, sizeof(*unit));
  unit->vector = vec;
  unit->dimension = dimension;
  unit->seq_hashes = seq_hashes;
  unit->seq_lines = seq_lines;
  unit->seq_count = seq_count;
  unit->start_offset = first->offset;
  unit->end_offset = last->offset + last->len;
  unit->start_line = first->line;
  unit->start_col = first->col;
  unit->end_line = last->end_line > 0 ? last->end_line : last->line;
  unit->end_col = last->end_col > 0 ? last->end_col : last->col;
  unit->node_count = (int)n;
  unit->unique_features = vex_count_unique_buckets(vec, dimension);
  snprintf(unit->name, sizeof(unit->name), "%s", name ? name : "<block>");
  snprintf(unit->kind, sizeof(unit->kind), "%s", kind ? kind : "block");
  return 1;
}

int vex_push_opcode_hash(uint32_t **ops, int *count, int *cap, uint32_t h) {
  if (*count == *cap) {
    int ncap = *cap ? *cap * 2 : 64;
    uint32_t *no = realloc(*ops, (size_t)ncap * sizeof(*no));
    if (!no) {
      return 0;
    }
    *ops = no;
    *cap = ncap;
  }
  (*ops)[(*count)++] = h;
  return 1;
}

int vex_opcode_emit_unit(const uint32_t *ops, int op_count, int dimension,
                         int byte_size, const char *name, const char *kind,
                         int min_instructions, vex_code_unit_t *unit) {
  if (op_count < min_instructions || op_count <= 0) {
    return 0;
  }
  float *vec = calloc((size_t)dimension, sizeof(*vec));
  if (!vec) {
    return -1;
  }
  int i;
  for (i = 0; i < op_count; i++) {
    uint32_t h0 = ops[i];
    vex_add_signed_feature(vec, dimension, vex_mix_hash_pair(0x21U, h0), 0.25f);
    if (i + 1 < op_count) {
      vex_add_signed_feature(vec, dimension, vex_mix_hash_pair(h0, ops[i + 1]),
                             1.0f);
    }
    if (i + 2 < op_count) {
      vex_add_signed_feature(
          vec, dimension,
          vex_mix_hash_pair(vex_mix_hash_pair(h0, ops[i + 1]), ops[i + 2]),
          1.0f);
    }
  }
  int seq_count = op_count >= 3 ? op_count - 2 : 0;
  uint32_t *seq_hashes = NULL;
  int *seq_lines = NULL;
  if (seq_count > 0) {
    seq_hashes = malloc((size_t)seq_count * sizeof(*seq_hashes));
    seq_lines = malloc((size_t)seq_count * sizeof(*seq_lines));
    if (!seq_hashes || !seq_lines) {
      free(vec);
      free(seq_hashes);
      free(seq_lines);
      return -1;
    }
    for (i = 0; i < seq_count; i++) {
      uint32_t sh =
          vex_mix_hash_pair(vex_mix_hash_pair(ops[i], ops[i + 1]), ops[i + 2]);
      seq_hashes[i] = sh ? sh : 1U;
      seq_lines[i] = i + 1;
    }
  }
  memset(unit, 0, sizeof(*unit));
  unit->vector = vec;
  unit->dimension = dimension;
  unit->seq_hashes = seq_hashes;
  unit->seq_lines = seq_lines;
  unit->seq_count = seq_count;
  unit->start_offset = 0;
  unit->end_offset = byte_size > 0 ? byte_size : 0;
  unit->start_line = 1;
  unit->end_line = op_count;
  unit->start_col = 1;
  unit->end_col = 1;
  unit->node_count = op_count;
  unit->unique_features = vex_count_unique_buckets(vec, dimension);
  snprintf(unit->name, sizeof(unit->name), "%s", name ? name : "<unknown>");
  snprintf(unit->kind, sizeof(unit->kind), "%s", kind ? kind : "obj");
  return 1;
}

/* registered language backends (checked before generic brace fallback) */
static const vex_lang_ops_t *const vex_lang_registry[] = {&vex_lang_py,
                                                          &vex_lang_rust, NULL};

const vex_lang_ops_t *vex_lang_for_path(const char *filepath) {
  if (filepath) {
    const char *ext = strrchr(filepath, '.');
    if (ext) {
      size_t i;
      for (i = 0; vex_lang_registry[i]; i++) {
        const char *const *exts = vex_lang_registry[i]->extensions;
        size_t e;
        for (e = 0; exts && exts[e]; e++) {
          if (strcmp(ext, exts[e]) == 0) {
            return vex_lang_registry[i];
          }
        }
      }
    }
  }
  return &vex_lang_generic;
}

int vex_extract_lexer_units(const char *filepath, int dimension,
                            int min_block_tokens, vex_code_unit_t *units,
                            int max_units) {
  if (!filepath || filepath[0] == '\0' || dimension <= 0 || !units ||
      max_units <= 0 || (size_t)dimension > SIZE_MAX / sizeof(float)) {
    return -1;
  }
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
  size_t len = (size_t)fsize;
  char *src = malloc(len + 1);
  if (!src) {
    fclose(f);
    return -2;
  }
  if (len > 0 && fread(src, 1, len, f) != len) {
    free(src);
    fclose(f);
    return -1;
  }
  src[len] = '\0';
  fclose(f);

  const vex_lang_ops_t *lang = vex_lang_for_path(filepath);
  vex_tok_t *toks = NULL;
  size_t tok_count = 0;
  if (!lang->tokenize(src, len, &toks, &tok_count)) {
    free(src);
    return -2;
  }
  int count = lang->extract_units(src, toks, tok_count, dimension,
                                  min_block_tokens, units, max_units);
  free(toks);
  free(src);
  return count;
}

int vex_extract_lexer_snippet_ex(const char *code, size_t code_len,
                                 int python_mode, int dimension,
                                 vex_code_unit_t *out_unit) {
  if (!code || code_len == 0 || dimension <= 0 || !out_unit ||
      (size_t)dimension > SIZE_MAX / sizeof(float)) {
    return -1;
  }
  const vex_lang_ops_t *lang = &vex_lang_generic;
  if (python_mode > 0 ||
      (python_mode < 0 && vex_snippet_looks_like_python(code, code_len))) {
    lang = &vex_lang_py;
  } else if (python_mode < 0 && vex_snippet_looks_like_rust(code, code_len)) {
    lang = &vex_lang_rust;
  }
  vex_tok_t *toks = NULL;
  size_t tok_count = 0;
  if (!lang->tokenize(code, code_len, &toks, &tok_count)) {
    return -2;
  }
  if (tok_count == 0) {
    free(toks);
    return 0;
  }
  int rc =
      vex_emit_token_unit(toks, 0, tok_count, dimension, lang->line_based_stmts,
                          "<snippet>", "snippet", out_unit);
  free(toks);
  return rc < 0 ? -2 : rc;
}

int vex_extract_lexer_snippet(const char *code, size_t code_len, int dimension,
                              vex_code_unit_t *out_unit) {
  return vex_extract_lexer_snippet_ex(code, code_len, -1, dimension, out_unit);
}

int vex_extract_lexer_snippet_for_path(const char *path_hint, const char *code,
                                       size_t code_len, int dimension,
                                       vex_code_unit_t *out_unit) {
  if (!code || code_len == 0 || dimension <= 0 || !out_unit ||
      (size_t)dimension > SIZE_MAX / sizeof(float)) {
    return -1;
  }
  const vex_lang_ops_t *lang = NULL;
  if (path_hint) {
    const char *ext = strrchr(path_hint, '.');
    if (ext) {
      size_t i;
      for (i = 0; vex_lang_registry[i]; i++) {
        const char *const *exts = vex_lang_registry[i]->extensions;
        size_t e;
        for (e = 0; exts && exts[e]; e++) {
          if (strcmp(ext, exts[e]) == 0) {
            lang = vex_lang_registry[i];
            break;
          }
        }
        if (lang) {
          break;
        }
      }
    }
  }
  if (!lang) {
    if (vex_snippet_looks_like_python(code, code_len)) {
      lang = &vex_lang_py;
    } else if (vex_snippet_looks_like_rust(code, code_len)) {
      lang = &vex_lang_rust;
    } else {
      lang = &vex_lang_generic;
    }
  }
  vex_tok_t *toks = NULL;
  size_t tok_count = 0;
  if (!lang->tokenize(code, code_len, &toks, &tok_count)) {
    return -2;
  }
  if (tok_count == 0) {
    free(toks);
    return 0;
  }
  int rc =
      vex_emit_token_unit(toks, 0, tok_count, dimension, lang->line_based_stmts,
                          "<snippet>", "snippet", out_unit);
  free(toks);
  return rc < 0 ? -2 : rc;
}

int vex_tokenize_source(const char *path_hint, const char *src, size_t len,
                        vex_token_t **out_toks, size_t *out_count) {
  if (!src || !out_toks || !out_count) {
    return -1;
  }
  *out_toks = NULL;
  *out_count = 0;
  const vex_lang_ops_t *lang = vex_lang_for_path(path_hint);
  vex_tok_t *raw = NULL;
  size_t count = 0;
  if (!lang->tokenize(src, len, &raw, &count)) {
    return -1;
  }
  if (count == 0) {
    free(raw);
    return 0;
  }
  vex_token_t *out = malloc(count * sizeof(*out));
  if (!out) {
    free(raw);
    return -1;
  }
  size_t i;
  for (i = 0; i < count; i++) {
    out[i] = (vex_token_t){.norm_hash = raw[i].norm_hash,
                           .offset = raw[i].offset,
                           .len = raw[i].len,
                           .line = raw[i].line};
  }
  free(raw);
  *out_toks = out;
  *out_count = count;
  return 0;
}

void vex_compute_idf_weights(const vex_code_unit_t *units, int count,
                             int dimension, float *idf_out) {
  if (!idf_out || dimension <= 0) {
    return;
  }
  int d, i;
  int *df = calloc((size_t)dimension, sizeof(*df));
  if (!df) {
    for (d = 0; d < dimension; d++) {
      idf_out[d] = 1.0f;
    }
    return;
  }
  for (i = 0; i < count; i++) {
    if (!units[i].vector || units[i].dimension != dimension) {
      continue;
    }
    for (d = 0; d < dimension; d++) {
      if (units[i].vector[d] != 0.0f) {
        df[d]++;
      }
    }
  }
  for (d = 0; d < dimension; d++) {
    idf_out[d] =
        (float)log(1.0 + (double)(count > 0 ? count : 1) / (double)(df[d] + 1));
  }
  free(df);
}

void vex_apply_idf_weights(vex_code_unit_t *units, int count,
                           const float *idf) {
  if (!units || count <= 0 || !idf) {
    return;
  }
  int i, d;
  for (i = 0; i < count; i++) {
    if (!units[i].vector || units[i].dimension <= 0) {
      continue;
    }
    for (d = 0; d < units[i].dimension; d++) {
      float tf = units[i].vector[d];
      if (tf != 0.0f) {
        float mag = log1pf(fabsf(tf)) * idf[d];
        units[i].vector[d] = tf < 0.0f ? -mag : mag;
      }
    }
    vex_normalize_vector(units[i].vector, units[i].dimension);
  }
}
