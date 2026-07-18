#include "vex.h"
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/wait.h>
#include <fcntl.h>

#define PI 3.14159265358979323846

/* Hashing function for text vectorization */
static unsigned long djb2_hash(const char *str) {
  unsigned long hash = 5381;
  int c;
  while ((c = (unsigned char)*str++)) {
    hash = ((hash << 5) + hash) + tolower(c);
  }
  return hash;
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



/* Parse unstructured text file into document segments (sentences) */
int vex_parse_text(const char *filepath, int dimension,
                     vex_segment_t *segments, int max_segments) {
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

  float *vector = malloc(dimension * sizeof(float));
  if (!vector) {
    fclose(f);
    return -2;
  }
  memset(vector, 0, dimension * sizeof(float));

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
    } else {
      if (word_idx > 0) {
        word[word_idx] = '\0';
        unsigned long hash = djb2_hash(word);
        vector[hash % dimension] += 1.0f;
        word_idx = 0;
        has_words = 1;
      }
    }

    if (c == '.' || c == '?' || c == '!' || c == '\n') {
      if (has_words && seg_count < max_segments) {
        normalize_vector(vector, dimension);

        segments[seg_count].vector = malloc(dimension * sizeof(float));
        if (segments[seg_count].vector) {
          memcpy(segments[seg_count].vector, vector, dimension * sizeof(float));

          segments[seg_count].start_offset = start_offset;
          segments[seg_count].end_offset = char_offset;
          segments[seg_count].start_line = start_line;
          segments[seg_count].start_col = start_col;
          segments[seg_count].end_line = current_line;
          segments[seg_count].end_col = current_col;

          segments[seg_count].start_time = 0.0f;
          segments[seg_count].end_time = 0.0f;
          segments[seg_count].coarse_sig = 0;
          segments[seg_count].boost = 1.0f;
          strcpy(segments[seg_count].tag, "text");

          seg_count++;
        }

        memset(vector, 0, dimension * sizeof(float));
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
    normalize_vector(vector, dimension);
    segments[seg_count].vector = malloc(dimension * sizeof(float));
    if (segments[seg_count].vector) {
      memcpy(segments[seg_count].vector, vector, dimension * sizeof(float));
      segments[seg_count].start_offset = start_offset;
      segments[seg_count].end_offset = char_offset;
      segments[seg_count].start_line = start_line;
      segments[seg_count].start_col = start_col;
      segments[seg_count].end_line = current_line;
      segments[seg_count].end_col = current_col;
      segments[seg_count].start_time = 0.0f;
      segments[seg_count].end_time = 0.0f;
      segments[seg_count].coarse_sig = 0;
      segments[seg_count].boost = 1.0f;
      strcpy(segments[seg_count].tag, "text");
      seg_count++;
    }
  }

  free(vector);
  fclose(f);
  return seg_count;
}



/* Parse C/C++ source code file into block-level segments */
int vex_parse_code(const char *filepath, int dimension,
                     vex_segment_t *segments, int max_segments) {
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

  float *vector = malloc(dimension * sizeof(float));
  if (!vector) {
    fclose(f);
    return -2;
  }
  memset(vector, 0, dimension * sizeof(float));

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
        if (next == '*') {
          char_offset++;
          in_comment = 1;
          if (word_idx > 0 && depth > 0) {
            word[word_idx] = '\0';
            unsigned long hash = djb2_hash(word);
            vector[hash % dimension] += 1.0f;
            word_idx = 0;
          }
          goto track_char;
        } else if (next == '/') {
          char_offset++;
          in_comment = 2;
          if (word_idx > 0 && depth > 0) {
            word[word_idx] = '\0';
            unsigned long hash = djb2_hash(word);
            vector[hash % dimension] += 1.0f;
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
          unsigned long hash = djb2_hash(word);
          vector[hash % dimension] += 1.0f;
          word_idx = 0;
        }
        goto track_char;
      }

      if (c == '{') {
        if (depth == 0) {
          start_line = current_line;
          start_col = current_col;
          start_offset = char_offset - 1;
          memset(vector, 0, dimension * sizeof(float));
        }
        depth++;
        if (word_idx > 0 && depth > 1) {
          word[word_idx] = '\0';
          unsigned long hash = djb2_hash(word);
          vector[hash % dimension] += 1.0f;
          word_idx = 0;
        }
        goto track_char;
      }

      if (depth > 0) {
        if (isalnum(c) || c == '_') {
          if (word_idx < (int)sizeof(word) - 1) {
            word[word_idx++] = (char)c;
          }
        } else {
          if (word_idx > 0) {
            word[word_idx] = '\0';
            unsigned long hash = djb2_hash(word);
            vector[hash % dimension] += 1.0f;
            word_idx = 0;
          }
        }
      }

      if (c == '}') {
        depth--;
        if (depth == 0 && seg_count < max_segments) {
          normalize_vector(vector, dimension);
          segments[seg_count].vector = malloc(dimension * sizeof(float));
          if (segments[seg_count].vector) {
            memcpy(segments[seg_count].vector, vector,
                   dimension * sizeof(float));
            segments[seg_count].start_offset = start_offset;
            segments[seg_count].end_offset = char_offset;
            segments[seg_count].start_line = start_line;
            segments[seg_count].start_col = start_col;
            segments[seg_count].end_line = current_line;
            segments[seg_count].end_col = current_col;
            segments[seg_count].start_time = 0.0f;
            segments[seg_count].end_time = 0.0f;
            segments[seg_count].coarse_sig = 0;
            segments[seg_count].boost = 1.0f;
            strcpy(segments[seg_count].tag, "code");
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
  if (pipe(p) < 0) return NULL;
  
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

/* Parse code using Clang JSON AST structural walk */
int vex_parse_code_ast(const char *filepath, int dimension,
                         vex_segment_t *segments, int max_segments) {
  char *argv[] = {"clang", "-Xclang", "-ast-dump=json", "-fsyntax-only", (char *)filepath, NULL};
  pid_t pid = -1;
  FILE *f = safe_popen_read(argv, &pid);
  if (!f) {
    return -1;
  }

  float *vector = malloc(dimension * sizeof(float));
  if (!vector) {
    safe_pclose(f, pid);
    return -2;
  }
  memset(vector, 0, dimension * sizeof(float));

  int seg_count = 0;
  char line[4096];
  char current_func[256] = "global";
  int has_active_seg = 0;

  while (fgets(line, sizeof(line), f)) {
    /* Search for kind field: "kind": "Value" */
    char *kind_ptr = strstr(line, "\"kind\":");
    if (kind_ptr) {
      char *start = strchr(kind_ptr + 7, '"');
      if (start) {
        char *end = strchr(start + 1, '"');
        if (end) {
          char kind_name[128];
          int len = end - (start + 1);
          if (len > 127)
            len = 127;
          memcpy(kind_name, start + 1, len);
          kind_name[len] = '\0';

          /* Hash kind name to vector dimension */
          unsigned int hash = 5381;
          int i;
          for (i = 0; i < len; i++) {
            hash = ((hash << 5) + hash) + kind_name[i];
          }
          int dim = hash % dimension;
          vector[dim] += 1.0f;

          /* If FunctionDecl, start new segment */
          if (strcmp(kind_name, "FunctionDecl") == 0) {
            /* If we have an active segment, finalize it */
            if (has_active_seg && seg_count < max_segments) {
              /* Normalize vector */
              float sum_sq = 0.0f;
              for (i = 0; i < dimension; i++) {
                sum_sq += vector[i] * vector[i];
              }
              if (sum_sq > 0.0f) {
                float norm = sqrtf(sum_sq);
                for (i = 0; i < dimension; i++) {
                  vector[i] /= norm;
                }
              }
              segments[seg_count].vector = malloc(dimension * sizeof(float));
              if (segments[seg_count].vector) {
                memcpy(segments[seg_count].vector, vector,
                       dimension * sizeof(float));
                segments[seg_count].start_line = 1;
                segments[seg_count].end_line = 1;
                segments[seg_count].start_col = 1;
                segments[seg_count].end_col = 1;
                segments[seg_count].start_offset = 0;
                segments[seg_count].end_offset = 0;
                segments[seg_count].start_time = 0.0f;
                segments[seg_count].end_time = 0.0f;
                segments[seg_count].coarse_sig = 0;
                segments[seg_count].boost = 1.0f;
                strcpy(segments[seg_count].tag, "code");
                seg_count++;
              }
              memset(vector, 0, dimension * sizeof(float));
            }

            /* Extract function name if present in the same block/line */
            char *name_ptr = strstr(line, "\"name\":");
            if (name_ptr) {
              char *n_start = strchr(name_ptr + 7, '"');
              if (n_start) {
                char *n_end = strchr(n_start + 1, '"');
                if (n_end) {
                  int n_len = n_end - (n_start + 1);
                  if (n_len > 255)
                    n_len = 255;
                  memcpy(current_func, n_start + 1, n_len);
                  current_func[n_len] = '\0';
                }
              }
            } else {
              strcpy(current_func, "function");
            }
            has_active_seg = 1;
          }
        }
      }
    }
  }

  /* Finalize the last active segment */
  if (has_active_seg && seg_count < max_segments) {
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
    segments[seg_count].vector = malloc(dimension * sizeof(float));
    if (segments[seg_count].vector) {
      memcpy(segments[seg_count].vector, vector, dimension * sizeof(float));
      segments[seg_count].start_line = 1;
      segments[seg_count].end_line = 1;
      segments[seg_count].start_col = 1;
      segments[seg_count].end_col = 1;
      segments[seg_count].start_offset = 0;
      segments[seg_count].end_offset = 0;
      segments[seg_count].start_time = 0.0f;
      segments[seg_count].end_time = 0.0f;
      segments[seg_count].coarse_sig = 0;
      segments[seg_count].boost = 1.0f;
      strcpy(segments[seg_count].tag, "code");
      seg_count++;
    }
  }

  free(vector);
  safe_pclose(f, pid);
  return seg_count;
}

/* Parse code using LLVM IR instruction type histograms */
int vex_parse_code_llvm(const char *filepath, int dimension,
                          vex_segment_t *segments, int max_segments) {
  char ll_path[512];
  snprintf(ll_path, sizeof(ll_path), "%s.ll", filepath);

  char cmd[1024];
  snprintf(cmd, sizeof(cmd), "clang -O0 -S -emit-llvm -o %s %s 2>/dev/null",
           ll_path, filepath);

  int ret = system(cmd);
  if (ret != 0) {
    return -1;
  }

  FILE *f = fopen(ll_path, "r");
  if (!f) {
    return -1;
  }

  float *vector = malloc(dimension * sizeof(float));
  if (!vector) {
    fclose(f);
    remove(ll_path);
    return -2;
  }
  memset(vector, 0, dimension * sizeof(float));

  int seg_count = 0;
  char line[1024];
  int has_active_seg = 0;

  while (fgets(line, sizeof(line), f)) {
    /* Check for function start: define ... @func_name( */
    if (strncmp(line, "define ", 7) == 0) {
      if (has_active_seg && seg_count < max_segments) {
        /* Finalize segment */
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
        segments[seg_count].vector = malloc(dimension * sizeof(float));
        if (segments[seg_count].vector) {
          memcpy(segments[seg_count].vector, vector, dimension * sizeof(float));
          segments[seg_count].start_line = 1;
          segments[seg_count].end_line = 1;
          segments[seg_count].start_col = 1;
          segments[seg_count].end_col = 1;
          segments[seg_count].start_offset = 0;
          segments[seg_count].end_offset = 0;
          segments[seg_count].start_time = 0.0f;
          segments[seg_count].end_time = 0.0f;
          segments[seg_count].coarse_sig = 0;
          segments[seg_count].boost = 1.0f;
          strcpy(segments[seg_count].tag, "code");
          seg_count++;
        }
        memset(vector, 0, dimension * sizeof(float));
      }
      has_active_seg = 1;
      continue;
    }

    /* Attributes markers at the end of the functions section */
    if (strncmp(line, "attributes ", 11) == 0) {
      break;
    }

    if (has_active_seg) {
      /* Extract instruction mnemonic */
      /* Instructions are generally indent-prefixed by 2 spaces */
      if (line[0] == ' ' && line[1] == ' ' && line[2] != ' ') {
        char *ptr = line + 2;
        /* Skip assignment: %name = mnemonic */
        char *eq = strchr(ptr, '=');
        if (eq) {
          ptr = eq + 1;
          while (*ptr == ' ')
            ptr++;
        }

        /* First word is the mnemonic */
        char mnemonic[64];
        int m_idx = 0;
        while (*ptr && *ptr != ' ' && *ptr != '\t' && *ptr != '\n' &&
               m_idx < 63) {
          mnemonic[m_idx++] = *ptr++;
        }
        mnemonic[m_idx] = '\0';

        if (m_idx > 0) {
          /* Hash mnemonic to dimension */
          unsigned int hash = 5381;
          int i;
          for (i = 0; i < m_idx; i++) {
            hash = ((hash << 5) + hash) + mnemonic[i];
          }
          int dim = hash % dimension;
          vector[dim] += 1.0f;
        }
      }
    }
  }

  /* Finalize the last active segment */
  if (has_active_seg && seg_count < max_segments) {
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
    segments[seg_count].vector = malloc(dimension * sizeof(float));
    if (segments[seg_count].vector) {
      memcpy(segments[seg_count].vector, vector, dimension * sizeof(float));
      segments[seg_count].start_line = 1;
      segments[seg_count].end_line = 1;
      segments[seg_count].start_col = 1;
      segments[seg_count].end_col = 1;
      segments[seg_count].start_offset = 0;
      segments[seg_count].end_offset = 0;
      segments[seg_count].start_time = 0.0f;
      segments[seg_count].end_time = 0.0f;
      segments[seg_count].coarse_sig = 0;
      segments[seg_count].boost = 1.0f;
      strcpy(segments[seg_count].tag, "code");
      seg_count++;
    }
  }

  free(vector);
  fclose(f);
  remove(ll_path);
  return seg_count;
}

/* Static BPE rule struct */
typedef struct {
  const char *pair_left;
  const char *pair_right;
  const char *merged;
} bpe_rule_t;

/* Standard static merge vocabulary for English text and C code */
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

/* Tokenize a single word into BPE subwords and project to vector coordinates */
static void tokenize_word_bpe(const char *word, int dimension, float *vector) {
  int len = strlen(word);
  if (len <= 0)
    return;
  if (len >= MAX_WORD_LEN)
    len = MAX_WORD_LEN - 1;

  bpe_token_t tokens[MAX_WORD_LEN];
  int token_count = 0;

  /* Initialize with individual characters (raw bytes) */
  int i;
  for (i = 0; i < len; i++) {
    tokens[token_count].data[0] = (uint8_t)word[i];
    tokens[token_count].len = 1;
    token_count++;
  }

  int num_rules = sizeof(BPE_RULES) / sizeof(BPE_RULES[0]);
  int r;
  for (r = 0; r < num_rules; r++) {
    const bpe_rule_t *rule = &BPE_RULES[r];
    int left_len = strlen(rule->pair_left);
    int right_len = strlen(rule->pair_right);
    int merged_len = strlen(rule->merged);

    int merged_any = 1;
    while (merged_any) {
      merged_any = 0;
      int t;
      for (t = 0; t < token_count - 1; t++) {
        if (tokens[t].len == left_len &&
            memcmp(tokens[t].data, rule->pair_left, left_len) == 0 &&
            tokens[t + 1].len == right_len &&
            memcmp(tokens[t + 1].data, rule->pair_right, right_len) == 0) {
          /* Stochastic BPE-Dropout: skip merge with 10% probability */
          float r_val = (float)rand() / (float)RAND_MAX;
          if (r_val < 0.1f) {
            continue;
          }

          /* Merge */
          tokens[t].len = merged_len;
          memcpy(tokens[t].data, rule->merged, merged_len);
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

  /* Hash BPE subwords (raw byte sequences) to coordinate dimensions */
  for (i = 0; i < token_count; i++) {
    unsigned int hash = 5381;
    int c;
    for (c = 0; c < tokens[i].len; c++) {
      hash = ((hash << 5) + hash) + tokens[i].data[c];
    }
    int dim = hash % dimension;
    vector[dim] += 1.0f;
  }
}

/* Parse unstructured text file into document segments using BPE subword
 * tokenization */
int vex_parse_text_bpe(const char *filepath, int dimension,
                         vex_segment_t *segments, int max_segments) {
  FILE *f = fopen(filepath, "r");
  if (!f) {
    return -1;
  }
  srand(42); /* Ensure deterministic unit tests while using BPE-Dropout */

  char line[2048];
  int seg_count = 0;
  int current_line = 1;
  int char_offset = 0;

  float *vector = malloc(dimension * sizeof(float));
  if (!vector) {
    fclose(f);
    return -2;
  }

  while (fgets(line, sizeof(line), f) && seg_count < max_segments) {
    int start_line = current_line;
    int start_offset = char_offset;
    int line_len = strlen(line);
    char_offset += line_len;

    memset(vector, 0, dimension * sizeof(float));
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

      segments[seg_count].vector = malloc(dimension * sizeof(float));
      if (segments[seg_count].vector) {
        memcpy(segments[seg_count].vector, vector, dimension * sizeof(float));
        segments[seg_count].start_line = start_line;
        segments[seg_count].end_line = current_line;
        segments[seg_count].start_col = 1;
        segments[seg_count].end_col = line_len;
        segments[seg_count].start_offset = start_offset;
        segments[seg_count].end_offset = char_offset;
        segments[seg_count].start_time = 0.0f;
        segments[seg_count].end_time = 0.0f;
        segments[seg_count].coarse_sig = 0;
        segments[seg_count].boost = 1.0f;
        strcpy(segments[seg_count].tag, "text");
        seg_count++;
      }
    }

    current_line++;
  }

  free(vector);
  fclose(f);
  return seg_count;
}

/* Helper function to check if a line is a function start label in objdump output */
static int is_function_start(const char *line, char *func_name, int max_len) {
  /* Pattern is: address <func_name>: */
  /* e.g., 0000000000000000 <add_numbers>: */
  const char *p = line;
  /* Skip leading spaces */
  while (*p == ' ' || *p == '\t') {
    p++;
  }
  /* Skip leading hex digits */
  int hex_digits = 0;
  while (*p && ((*p >= '0' && *p <= '9') || (*p >= 'a' && *p <= 'f') || (*p >= 'A' && *p <= 'F'))) {
    p++;
    hex_digits++;
  }
  if (hex_digits == 0) {
    return 0;
  }
  /* Must be followed by space and '<' */
  if (*p != ' ' && *p != '\t') {
    return 0;
  }
  while (*p == ' ' || *p == '\t') {
    p++;
  }
  if (*p != '<') {
    return 0;
  }
  p++; /* skip '<' */
  const char *start = p;
  while (*p && *p != '>') {
    p++;
  }
  if (*p != '>') {
    return 0;
  }
  int len = p - start;
  if (len >= max_len) {
    len = max_len - 1;
  }
  memcpy(func_name, start, len);
  func_name[len] = '\0';
  p++; /* skip '>' */
  if (*p != ':') {
    return 0;
  }
  return 1;
}

/* Parse raw object file (.o) using objdump disassembly */
int vex_parse_code_object(const char *filepath, int dimension,
                            vex_segment_t *segments, int max_segments) {
  char *argv[] = {"objdump", "-d", (char *)filepath, NULL};
  pid_t pid = -1;
  FILE *f = safe_popen_read(argv, &pid);
  if (!f) {
    return -1;
  }

  float *vector = malloc(dimension * sizeof(float));
  if (!vector) {
    safe_pclose(f, pid);
    return -2;
  }
  memset(vector, 0, dimension * sizeof(float));

  int seg_count = 0;
  char line[1024];
  int has_active_seg = 0;
  char current_tag[32] = "code";

  while (fgets(line, sizeof(line), f)) {
    char func_name[256];
    if (is_function_start(line, func_name, sizeof(func_name))) {
      if (has_active_seg && seg_count < max_segments) {
        /* Finalize segment */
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
        segments[seg_count].vector = malloc(dimension * sizeof(float));
        if (segments[seg_count].vector) {
          memcpy(segments[seg_count].vector, vector, dimension * sizeof(float));
          segments[seg_count].start_line = 1;
          segments[seg_count].end_line = 1;
          segments[seg_count].start_col = 1;
          segments[seg_count].end_col = 1;
          segments[seg_count].start_offset = 0;
          segments[seg_count].end_offset = 0;
          segments[seg_count].start_time = 0.0f;
          segments[seg_count].end_time = 0.0f;
          segments[seg_count].coarse_sig = 0;
          segments[seg_count].boost = 1.0f;
          strcpy(segments[seg_count].tag, current_tag);
          seg_count++;
        }
        memset(vector, 0, dimension * sizeof(float));
      }
      has_active_seg = 1;
      /* Truncate function name if too long for tag */
      int tag_len = strlen(func_name);
      if (tag_len >= 32) {
        tag_len = 31;
      }
      memcpy(current_tag, func_name, tag_len);
      current_tag[tag_len] = '\0';
      continue;
    }

    char *p = strchr(line, ':');
    if (p) {
      p++; /* skip ':' */
      /* skip spaces */
      while (*p == ' ' || *p == '\t') {
        p++;
      }
      /* We are now at the hex bytes. Scan for a double space or tab */
      while (*p && *p != '\n' && *p != '\r') {
        if (*p == '\t' || (*p == ' ' && *(p + 1) == ' ')) {
          /* Found the separator column! Skip all spaces/tabs to reach the mnemonic */
          while (*p == ' ' || *p == '\t') {
            p++;
          }
          /* Now p points to the mnemonic! Extract it */
          char mnemonic[64];
          int m_len = 0;
          while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r' && m_len < 63) {
            mnemonic[m_len++] = *p++;
          }
          mnemonic[m_len] = '\0';
          if (m_len > 0) {
            /* Hash the mnemonic to a dimension index and increment */
            unsigned long hash = 5381;
            int c_idx;
            for (c_idx = 0; c_idx < m_len; c_idx++) {
              hash = ((hash << 5) + hash) + tolower((unsigned char)mnemonic[c_idx]);
            }
            int index = (int)(hash % (unsigned long)dimension);
            vector[index] += 1.0f;
          }
          break;
        }
        p++;
      }
    }
  }

  /* Finalize the last active segment if any */
  if (has_active_seg && seg_count < max_segments) {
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
    segments[seg_count].vector = malloc(dimension * sizeof(float));
    if (segments[seg_count].vector) {
      memcpy(segments[seg_count].vector, vector, dimension * sizeof(float));
      segments[seg_count].start_line = 1;
      segments[seg_count].end_line = 1;
      segments[seg_count].start_col = 1;
      segments[seg_count].end_col = 1;
      segments[seg_count].start_offset = 0;
      segments[seg_count].end_offset = 0;
      segments[seg_count].start_time = 0.0f;
      segments[seg_count].end_time = 0.0f;
      segments[seg_count].coarse_sig = 0;
      segments[seg_count].boost = 1.0f;
      strcpy(segments[seg_count].tag, current_tag);
      seg_count++;
    }
  }

  free(vector);
  safe_pclose(f, pid);
  return seg_count;
}


