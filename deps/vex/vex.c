#include "vex.h"
#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

/* exact byte-sequence murmurhash3_x86_32 for AST kinds, IR mnemonics, and BPE
 * subwords */
static uint32_t murmur3_32_bytes(const void *data, int len) {
  const uint8_t *bytes = (const uint8_t *)data;
  const int nblocks = len / 4;
  uint32_t h1 = 0;
  const uint32_t c1 = 0xcc9e2d51U;
  const uint32_t c2 = 0x1b873593U;

  int i;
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
  int len = 0;
  while (*str && len < (int)sizeof(buf)) {
    buf[len++] = (uint8_t)tolower((unsigned char)*str++);
  }
  return murmur3_32_bytes(buf, len);
}

/* L2 normalization helper */
static void normalize_vector(float *vector, int dimension) {
  float sum_sq = 0.0f;
  int i;
  for (i = 0; i < dimension; i++) {
    sum_sq += vector[i] * vector[i];
  }
  if (sum_sq > 0.0f) {
    float norm = sqrtf(sum_sq);
    for (i = 0; i < dimension; i++) {
      vector[i] /= norm;
    }
  }
}

static int emit_segment(vex_segment_t *seg, float *vector, int dimension,
                        int start_offset, int end_offset, int start_line,
                        int start_col, int end_line, int end_col,
                        const char *tag) {
  normalize_vector(vector, dimension);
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
  seg->start_time = 0.0f;
  seg->end_time = 0.0f;
  seg->coarse_sig = 0;
  seg->boost = 1.0f;
  strncpy(seg->tag, tag, sizeof(seg->tag) - 1);
  seg->tag[sizeof(seg->tag) - 1] = '\0';
  return 1;
}

/* parse unstructured text file into document segments (sentences) */
int vex_parse_text(const char *filepath, int dimension, vex_segment_t *segments,
                   int max_segments) {
  FILE *f = fopen(filepath, "r");
  if (!f) {
    return -1;
  }

  int seg_count = 0;
  int current_line = 1;
  int current_col = 1;
  int char_offset = 0;

  char word[256];
  int word_idx = 0;

  float *vector = calloc((size_t)dimension, sizeof(float));
  if (!vector) {
    fclose(f);
    return -2;
  }

  int start_offset = 0;
  int start_line = 1;
  int start_col = 1;
  int in_sentence = 0;

  int c;
  int has_words = 0;

  while ((c = fgetc(f)) != EOF) {
    char_offset++;

    if (isalnum(c)) {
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
        if (emit_segment(&segments[seg_count], vector, dimension, start_offset,
                         char_offset, start_line, start_col, current_line,
                         current_col, "text")) {
          seg_count++;
        }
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

  if (has_words && seg_count < max_segments) {
    if (emit_segment(&segments[seg_count], vector, dimension, start_offset,
                     char_offset, start_line, start_col, current_line,
                     current_col, "text")) {
      seg_count++;
    }
  }

  free(vector);
  fclose(f);
  return seg_count;
}

/* parse C/C++ source code file into block-level segments */
int vex_parse_code(const char *filepath, int dimension, vex_segment_t *segments,
                   int max_segments) {
  FILE *f = fopen(filepath, "r");
  if (!f) {
    return -1;
  }

  int depth = 0;
  int current_line = 1;
  int current_col = 1;
  int char_offset = 0;

  int in_comment = 0; /* 1 for block comment, 2 for line comment */
  int in_string = 0;
  int escape = 0;

  int seg_count = 0;
  char word[256];
  int word_idx = 0;

  float *vector = calloc((size_t)dimension, sizeof(float));
  if (!vector) {
    fclose(f);
    return -2;
  }

  int start_line = 1;
  int start_col = 1;
  int start_offset = 0;

  int c;
  while ((c = fgetc(f)) != EOF) {
    char_offset++;

    if (in_comment == 1) {
      if (c == '*') {
        int next = fgetc(f);
        if (next == '/') {
          char_offset++;
          in_comment = 0;
        } else if (next != EOF) {
          ungetc(next, f);
        }
      }
    } else if (in_comment == 2) {
      if (c == '\n') {
        in_comment = 0;
      }
    } else if (in_string) {
      if (escape) {
        escape = 0;
      } else if (c == '\\') {
        escape = 1;
      } else if (c == '"') {
        in_string = 0;
      }
    } else {
      if (c == '/') {
        int next = fgetc(f);
        if (next == '*' || next == '/') {
          char_offset++;
          in_comment = (next == '*') ? 1 : 2;
          if (word_idx > 0 && depth > 0) {
            word[word_idx] = '\0';
            vector[murmur3_32_lower(word) % (uint32_t)dimension] += 1.0f;
            word_idx = 0;
          }
          goto track_char;
        } else if (next != EOF) {
          ungetc(next, f);
        }
      }

      if (c == '"') {
        in_string = 1;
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
        if (isalnum(c) || c == '_') {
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
        depth--;
        if (depth == 0 && seg_count < max_segments) {
          if (emit_segment(&segments[seg_count], vector, dimension,
                           start_offset, char_offset, start_line, start_col,
                           current_line, current_col, "code")) {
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

  free(vector);
  fclose(f);
  return seg_count;
}

static FILE *safe_popen_read(char *const argv[], pid_t *pid_out) {
  int p[2];
  if (pipe(p) < 0)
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

    int devnull = open("/dev/null", O_WRONLY);
    if (devnull >= 0) {
      dup2(devnull, STDERR_FILENO);
      close(devnull);
    }

    execvp(argv[0], argv);
    exit(127);
  }

  close(p[1]);
  *pid_out = pid;
  return fdopen(p[0], "r");
}

static int safe_pclose(FILE *f, pid_t pid) {
  fclose(f);
  int status;
  waitpid(pid, &status, 0);
  return status;
}

/* parse code using clang JSON AST structural walk */
int vex_parse_code_ast(const char *filepath, int dimension,
                       vex_segment_t *segments, int max_segments) {
  char *argv[] = {"clang",         "-Xclang",        "-ast-dump=json",
                  "-fsyntax-only", (char *)filepath, NULL};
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
  char line[4096];
  int has_active_seg = 0;

  while (fgets(line, sizeof(line), f)) {
    /* search for kind field: "kind": "Value" */
    char *kind_ptr = strstr(line, "\"kind\":");
    if (kind_ptr) {
      char *start = strchr(kind_ptr + 7, '"');
      if (start) {
        char *end = strchr(start + 1, '"');
        if (end) {
          char kind_name[128];
          int len = (int)(end - (start + 1));
          if (len > 127)
            len = 127;
          memcpy(kind_name, start + 1, (size_t)len);
          kind_name[len] = '\0';

          int dim =
              (int)(murmur3_32_bytes(kind_name, len) % (uint32_t)dimension);
          vector[dim] += 1.0f;

          /* start a new segment on each FunctionDecl */
          if (strcmp(kind_name, "FunctionDecl") == 0) {
            if (has_active_seg && seg_count < max_segments) {
              if (emit_segment(&segments[seg_count], vector, dimension, 0, 0, 1,
                               1, 1, 1, "code")) {
                seg_count++;
              }
              memset(vector, 0, (size_t)dimension * sizeof(float));
            }
            has_active_seg = 1;
          }
        }
      }
    }
  }

  if (has_active_seg && seg_count < max_segments) {
    if (emit_segment(&segments[seg_count], vector, dimension, 0, 0, 1, 1, 1, 1,
                     "code")) {
      seg_count++;
    }
  }

  free(vector);
  safe_pclose(f, pid);
  return seg_count;
}

/* parse code using LLVM IR instruction type histograms */
int vex_parse_code_llvm(const char *filepath, int dimension,
                        vex_segment_t *segments, int max_segments) {
  char ll_path[512];
  snprintf(ll_path, sizeof(ll_path), "%s.ll", filepath);

  char *argv[] = {"clang",          "-O0", "-S", "-emit-llvm", "-o", ll_path,
                  (char *)filepath, NULL};
  pid_t pid = -1;
  FILE *proc = safe_popen_read(argv, &pid);
  if (!proc) {
    return -1;
  }
  int status = safe_pclose(proc, pid);
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    remove(ll_path);
    return -1;
  }

  FILE *f = fopen(ll_path, "r");
  if (!f) {
    remove(ll_path);
    return -1;
  }

  float *vector = calloc((size_t)dimension, sizeof(float));
  if (!vector) {
    fclose(f);
    remove(ll_path);
    return -2;
  }

  int seg_count = 0;
  char line[1024];
  int has_active_seg = 0;

  while (fgets(line, sizeof(line), f)) {
    /* check for function start: define ... @func_name( */
    if (strncmp(line, "define ", 7) == 0) {
      if (has_active_seg && seg_count < max_segments) {
        if (emit_segment(&segments[seg_count], vector, dimension, 0, 0, 1, 1, 1,
                         1, "code")) {
          seg_count++;
        }
        memset(vector, 0, (size_t)dimension * sizeof(float));
      }
      has_active_seg = 1;
      continue;
    }

    /* stop at attributes section at the end of functions */
    if (strncmp(line, "attributes ", 11) == 0) {
      break;
    }

    if (has_active_seg) {
      /* instructions are indent-prefixed by 2 spaces */
      if (line[0] == ' ' && line[1] == ' ' && line[2] != ' ') {
        char *ptr = line + 2;
        char *eq = strchr(ptr, '=');
        if (eq) {
          ptr = eq + 1;
          while (*ptr == ' ')
            ptr++;
        }

        char mnemonic[64];
        int m_idx = 0;
        while (*ptr && *ptr != ' ' && *ptr != '\t' && *ptr != '\n' &&
               m_idx < 63) {
          mnemonic[m_idx++] = *ptr++;
        }
        mnemonic[m_idx] = '\0';

        if (m_idx > 0) {
          int dim =
              (int)(murmur3_32_bytes(mnemonic, m_idx) % (uint32_t)dimension);
          vector[dim] += 1.0f;
        }
      }
    }
  }

  if (has_active_seg && seg_count < max_segments) {
    if (emit_segment(&segments[seg_count], vector, dimension, 0, 0, 1, 1, 1, 1,
                     "code")) {
      seg_count++;
    }
  }

  free(vector);
  fclose(f);
  remove(ll_path);
  return seg_count;
}

/* static BPE rule struct */
typedef struct {
  const char *pair_left;
  const char *pair_right;
  const char *merged;
} bpe_rule_t;

/* static merge vocabulary for english text and C code */
static const bpe_rule_t BPE_RULES[] = {
    {"t", "h", "th"},     {"h", "e", "he"},       {"i", "n", "in"},
    {"e", "r", "er"},     {"a", "n", "an"},       {"r", "e", "re"},
    {"o", "n", "on"},     {"a", "t", "at"},       {"e", "n", "en"},
    {"e", "s", "es"},     {"o", "r", "or"},       {"t", "i", "ti"},
    {"i", "s", "is"},     {"i", "t", "it"},       {"a", "l", "al"},
    {"a", "r", "ar"},     {"d", "e", "de"},       {"c", "o", "co"},
    {"v", "d", "vd"},     {"d", "b", "db"},       {"_", "i", "_i"},
    {"_", "s", "_s"},     {"_", "q", "_q"},       {"_", "e", "_e"},
    {"_", "a", "_a"},     {"_", "c", "_c"},       {"_", "r", "_r"},
    {"_", "t", "_t"},     {"_", "p", "_p"},       {"f", "o", "fo"},
    {"o", "o", "oo"},     {"u", "n", "un"},       {"s", "t", "st"},
    {"_", "l", "_l"},     {"_", "f", "_f"},       {"s", "e", "se"},
    {"n", "t", "nt"},     {"m", "e", "me"},       {"l", "i", "li"},
    {"l", "e", "le"},     {"r", "o", "ro"},       {"t", "e", "te"},
    {"h", "a", "ha"},     {"v", "e", "ve"},       {"a", "s", "as"},
    {"o", "u", "ou"},     {"u", "r", "ur"},       {"c", "a", "ca"},
    {"e", "d", "ed"},     {"i", "c", "ic"},       {"d", "i", "di"},
    {"n", "g", "ng"},     {"vd", "db", "vub"},    {"_q", "u", "_qu"},
    {"_qu", "e", "_que"}, {"_que", "r", "_quer"}, {"_quer", "y", "_query"},
    {"p", "o", "po"},     {"po", "o", "poo"},     {"poo", "l", "pool"},
    {"s", "i", "si"},     {"si", "g", "sig"},     {"c", "o", "coa"},
    {"coa", "r", "coar"}, {"coar", "s", "coarse"}};

#define MAX_WORD_LEN 128

typedef struct {
  uint8_t data[MAX_WORD_LEN];
  int len;
} bpe_token_t;

/* tokenize a single word into BPE subwords and project to vector coordinates */
static void tokenize_word_bpe(const char *word, int dimension, float *vector) {
  int len = (int)strlen(word);
  if (len <= 0)
    return;
  if (len >= MAX_WORD_LEN)
    len = MAX_WORD_LEN - 1;

  bpe_token_t tokens[MAX_WORD_LEN];
  int token_count = 0;

  int i;
  for (i = 0; i < len; i++) {
    tokens[token_count].data[0] = (uint8_t)word[i];
    tokens[token_count].len = 1;
    token_count++;
  }

  int num_rules = (int)(sizeof(BPE_RULES) / sizeof(BPE_RULES[0]));
  int r;
  for (r = 0; r < num_rules; r++) {
    const bpe_rule_t *rule = &BPE_RULES[r];
    int left_len = (int)strlen(rule->pair_left);
    int right_len = (int)strlen(rule->pair_right);
    int merged_len = (int)strlen(rule->merged);

    int merged_any = 1;
    while (merged_any) {
      merged_any = 0;
      int t;
      for (t = 0; t < token_count - 1; t++) {
        if (tokens[t].len == left_len &&
            memcmp(tokens[t].data, rule->pair_left, (size_t)left_len) == 0 &&
            tokens[t + 1].len == right_len &&
            memcmp(tokens[t + 1].data, rule->pair_right, (size_t)right_len) ==
                0) {
          /* stochastic BPE-dropout: skip merge with 10% probability */
          float r_val = (float)rand() / (float)RAND_MAX;
          if (r_val < 0.1f) {
            continue;
          }

          tokens[t].len = merged_len;
          memcpy(tokens[t].data, rule->merged, (size_t)merged_len);
          int k;
          for (k = t + 1; k < token_count - 1; k++) {
            tokens[k] = tokens[k + 1];
          }
          token_count--;
          merged_any = 1;
          break;
        }
      }
    }
  }

  for (i = 0; i < token_count; i++) {
    int dim = (int)(murmur3_32_bytes(tokens[i].data, tokens[i].len) %
                    (uint32_t)dimension);
    vector[dim] += 1.0f;
  }
}

/* parse unstructured text file into segments using BPE subword tokenization */
int vex_parse_text_bpe(const char *filepath, int dimension,
                       vex_segment_t *segments, int max_segments) {
  FILE *f = fopen(filepath, "r");
  if (!f) {
    return -1;
  }
  srand(42); /* deterministic seed for BPE-dropout */

  char line[2048];
  int seg_count = 0;
  int current_line = 1;
  int char_offset = 0;

  float *vector = malloc((size_t)dimension * sizeof(float));
  if (!vector) {
    fclose(f);
    return -2;
  }

  while (fgets(line, sizeof(line), f) && seg_count < max_segments) {
    int start_line = current_line;
    int start_offset = char_offset;
    int line_len = (int)strlen(line);
    char_offset += line_len;

    memset(vector, 0, (size_t)dimension * sizeof(float));
    int has_words = 0;

    char *ptr = line;
    while (*ptr) {
      if (isspace((unsigned char)*ptr)) {
        ptr++;
        continue;
      }

      char word[128];
      int w_idx = 0;

      if (isalnum((unsigned char)*ptr)) {
        while (*ptr && isalnum((unsigned char)*ptr) && w_idx < 127) {
          word[w_idx++] = *ptr++;
        }
      } else {
        word[w_idx++] = *ptr++;
      }
      word[w_idx] = '\0';

      if (w_idx > 0) {
        tokenize_word_bpe(word, dimension, vector);
        has_words = 1;
      }
    }

    if (has_words) {
      if (emit_segment(&segments[seg_count], vector, dimension, start_offset,
                       char_offset, start_line, 1, current_line, line_len,
                       "text")) {
        seg_count++;
      }
    }

    current_line++;
  }

  free(vector);
  fclose(f);
  return seg_count;
}

/* check if a line is a function start label in objdump output */
static int is_function_start(const char *line, char *func_name, int max_len) {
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
  const char *start = p;
  while (*p && *p != '>') {
    p++;
  }
  if (*p != '>') {
    return 0;
  }
  int len = (int)(p - start);
  if (len >= max_len) {
    len = max_len - 1;
  }
  memcpy(func_name, start, (size_t)len);
  func_name[len] = '\0';
  return *(p + 1) == ':';
}

/* parse raw object file (.o) using objdump disassembly */
int vex_parse_code_object(const char *filepath, int dimension,
                          vex_segment_t *segments, int max_segments) {
  char *argv[] = {"objdump", "-d", (char *)filepath, NULL};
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
  char current_tag[32] = "code";

  while (fgets(line, sizeof(line), f)) {
    char func_name[256];
    if (is_function_start(line, func_name, sizeof(func_name))) {
      if (has_active_seg && seg_count < max_segments) {
        if (emit_segment(&segments[seg_count], vector, dimension, 0, 0, 1, 1, 1,
                         1, current_tag)) {
          seg_count++;
        }
        memset(vector, 0, (size_t)dimension * sizeof(float));
      }
      has_active_seg = 1;
      snprintf(current_tag, sizeof(current_tag), "%.*s",
               (int)(sizeof(current_tag) - 1), func_name);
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

  if (has_active_seg && seg_count < max_segments) {
    if (emit_segment(&segments[seg_count], vector, dimension, 0, 0, 1, 1, 1, 1,
                     current_tag)) {
      seg_count++;
    }
  }

  free(vector);
  safe_pclose(f, pid);
  return seg_count;
}
