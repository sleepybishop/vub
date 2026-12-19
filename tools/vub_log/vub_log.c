#include "vub_engine.h"
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define VUB_LOG_DIM 256
#define VUB_LOG_MAX_ENTRIES 200000
#define VUB_LOG_MAX_BLOCK_LINES 64
#define VUB_LOG_MAX_SLOTS 16
#define VUB_LOG_MAX_SLOT_VALS 64
#define VUB_LOG_MAX_SAMPLE_LEN 64
#define VUB_LOG_DEFAULT_THRESHOLD 0.85f
#define VUB_LOG_DEFAULT_TOP_K 20
#define VUB_LOG_DEFAULT_WINDOW 32.0f

typedef enum { LOG_MODE_AUTO = 0, LOG_MODE_LINE, LOG_MODE_BLOCK } log_mode_t;

typedef enum { SORT_FREQ = 0, SORT_RARE, SORT_FIRST } sort_mode_t;

typedef struct {
  char *data;
  size_t len;
  size_t cap;
} strbuf_t;

typedef struct {
  char kind[16];
  char *field;
  char *value;
} slot_val_t;

typedef struct {
  char kind[16];
  char *field;
  char **uniques;
  int unique_count;
  int unique_cap;
  int overflowed;
  int total_seen;
} slot_stats_t;

typedef struct {
  uint32_t hash;
  float weight;
} feat_item_t;

typedef struct {
  const char *source;
  int start_line;
  int end_line;
  int has_ts;
  double ts_sec;
  char *raw;
  char *tmpl;
  uint32_t tmpl_hash;
  float vec[VUB_LOG_DIM];
  slot_val_t slots[VUB_LOG_MAX_SLOTS];
  int slot_count;
} log_unit_t;

typedef struct {
  log_unit_t *items;
  int count;
  int cap;
} unit_list_t;

typedef struct {
  uint32_t tmpl_hash;
  char *tmpl;
  char *sample_raw;
  char *first_source;
  int first_start_line;
  int first_end_line;
  int first_ordinal;
  int count;
  int merged_into;
  int variant_count;
  float vec[VUB_LOG_DIM];
  slot_stats_t slots[VUB_LOG_MAX_SLOTS];
  int slot_count;
} cluster_t;

typedef struct {
  uint32_t *hashes;
  const char **keys;
  int *vals;
  int cap;
  int count;
} template_map_t;

typedef struct {
  char *source;
  int *line_nums;
  double *ts_secs;
  int *has_ts;
  uint32_t *hashes;
  char **raw_lines;
  char **tmpl_lines;
  int count;
  int cap;
} seq_file_t;

typedef struct {
  const char *output_path;
  const char **baselines;
  int baseline_count;
  int baseline_cap;
  log_mode_t mode;
  sort_mode_t sort_mode;
  float threshold;
  double window;
  float fail_score;
  int has_fail_score;
  int fail_on_novel;
  int top_k;
  int min_count;
  int use_time;
  int raw_out;
  int json;
} cli_opts_t;

/* small dynamic string buffer helpers */
static void sb_init(strbuf_t *sb) {
  sb->data = NULL;
  sb->len = 0;
  sb->cap = 0;
}

static void sb_free(strbuf_t *sb) {
  free(sb->data);
  sb->data = NULL;
  sb->len = 0;
  sb->cap = 0;
}

static int sb_reserve(strbuf_t *sb, size_t extra) {
  size_t need = sb->len + extra + 1;
  if (need <= sb->cap) {
    return 0;
  }
  size_t ncap = sb->cap ? sb->cap : 128;
  while (ncap < need) {
    ncap *= 2;
  }
  char *p = realloc(sb->data, ncap);
  if (!p) {
    return -1;
  }
  sb->data = p;
  sb->cap = ncap;
  return 0;
}

static int sb_append_mem(strbuf_t *sb, const char *s, size_t n) {
  if (sb_reserve(sb, n) != 0) {
    return -1;
  }
  if (n > 0) {
    memcpy(sb->data + sb->len, s, n);
  }
  sb->len += n;
  sb->data[sb->len] = '\0';
  return 0;
}

static int sb_append_str(strbuf_t *sb, const char *s) {
  return sb_append_mem(sb, s, strlen(s));
}

static int sb_append_char(strbuf_t *sb, char c) {
  return sb_append_mem(sb, &c, 1);
}

static char *xstrdup(const char *s) {
  size_t n = strlen(s);
  char *out = malloc(n + 1);
  if (!out) {
    return NULL;
  }
  memcpy(out, s, n + 1);
  return out;
}

static uint32_t log_murmur3_32(const void *key, size_t len, uint32_t seed) {
  const uint8_t *data = (const uint8_t *)key;
  const size_t nblocks = len / 4;
  uint32_t h1 = seed;
  const uint32_t c1 = 0xcc9e2d51U;
  const uint32_t c2 = 0x1b873593U;
  size_t i;

  for (i = 0; i < nblocks; i++) {
    uint32_t k1;
    memcpy(&k1, data + i * 4, sizeof(k1));
    k1 *= c1;
    k1 = (k1 << 15) | (k1 >> 17);
    k1 *= c2;
    h1 ^= k1;
    h1 = (h1 << 13) | (h1 >> 19);
    h1 = h1 * 5U + 0xe6546b64U;
  }

  const uint8_t *tail = data + nblocks * 4;
  uint32_t k1 = 0;
  switch (len & 3U) {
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
    break;
  default:
    break;
  }

  h1 ^= (uint32_t)len;
  h1 ^= h1 >> 16;
  h1 *= 0x85ebca6bU;
  h1 ^= h1 >> 13;
  h1 *= 0xc2b2ae35U;
  h1 ^= h1 >> 16;
  return h1;
}

static uint32_t hash_combine(uint32_t a, uint32_t b) {
  uint32_t pair[2];
  pair[0] = a;
  pair[1] = b;
  return log_murmur3_32(pair, sizeof(pair), 0x9e3779b9U);
}

/* Open-addressed map keyed by the full template and its precomputed hash. */
static int template_map_init(template_map_t *m, int cap) {
  int c = 64;
  while (c < cap) {
    c *= 2;
  }
  m->hashes = calloc((size_t)c, sizeof(*m->hashes));
  m->keys = calloc((size_t)c, sizeof(*m->keys));
  m->vals = malloc((size_t)c * sizeof(int));
  if (!m->hashes || !m->keys || !m->vals) {
    free(m->hashes);
    m->hashes = NULL;
    free(m->keys);
    free(m->vals);
    m->keys = NULL;
    m->vals = NULL;
    return -1;
  }
  int i;
  for (i = 0; i < c; i++) {
    m->vals[i] = -1;
  }
  m->cap = c;
  m->count = 0;
  return 0;
}

static void template_map_free(template_map_t *m) {
  free(m->hashes);
  m->hashes = NULL;
  free(m->keys);
  free(m->vals);
  m->keys = NULL;
  m->vals = NULL;
  m->cap = 0;
  m->count = 0;
}

static int template_map_get(const template_map_t *m, uint32_t hash,
                            const char *key) {
  if (!m->keys || m->cap <= 0) {
    return -1;
  }
  uint32_t mask = (uint32_t)(m->cap - 1);
  uint32_t idx = hash & mask;
  while (m->vals[idx] >= 0) {
    if (m->hashes[idx] == hash && strcmp(m->keys[idx], key) == 0) {
      return m->vals[idx];
    }
    idx = (idx + 1U) & mask;
  }
  return -1;
}

static int template_map_put(template_map_t *m, uint32_t hash, const char *key,
                            int val) {
  if ((m->count + 1) * 10 >= m->cap * 7) {
    template_map_t nm;
    if (template_map_init(&nm, m->cap * 2) != 0) {
      return -1;
    }
    int i;
    for (i = 0; i < m->cap; i++) {
      if (m->vals[i] >= 0) {
        template_map_put(&nm, m->hashes[i], m->keys[i], m->vals[i]);
      }
    }
    template_map_free(m);
    *m = nm;
  }
  uint32_t mask = (uint32_t)(m->cap - 1);
  uint32_t idx = hash & mask;
  while (m->vals[idx] >= 0) {
    if (m->hashes[idx] == hash && strcmp(m->keys[idx], key) == 0) {
      m->vals[idx] = val;
      return 0;
    }
    idx = (idx + 1U) & mask;
  }
  m->hashes[idx] = hash;
  m->keys[idx] = key;
  m->vals[idx] = val;
  m->count++;
  return 0;
}

static void print_json_str(const char *s) {
  putchar('"');
  if (s) {
    const unsigned char *p = (const unsigned char *)s;
    while (*p) {
      unsigned char c = *p++;
      if (c == '"') {
        fputs("\\\"", stdout);
      } else if (c == '\\') {
        fputs("\\\\", stdout);
      } else if (c == '\n') {
        fputs("\\n", stdout);
      } else if (c == '\r') {
        fputs("\\r", stdout);
      } else if (c == '\t') {
        fputs("\\t", stdout);
      } else if (c < 0x20U) {
        printf("\\u%04x", (unsigned)c);
      } else {
        putchar((int)c);
      }
    }
  }
  putchar('"');
}

typedef enum {
  BASELINE_TEXT,
  BASELINE_INDEX,
  BASELINE_UNSUPPORTED
} baseline_kind_t;

typedef enum {
  LOG_INPUT_TEXT,
  LOG_INPUT_BASELINE_BUILD,
  LOG_INPUT_BASELINE_STREAM
} log_input_t;

typedef struct {
  unsigned char bytes[sizeof(VUB_FILE_MAGIC) - 1 + 3 * sizeof(int32_t)];
  size_t len;
  size_t pos;
} baseline_probe_t;

static baseline_kind_t classify_baseline_header(const baseline_probe_t *probe) {
  const size_t prefix_len = sizeof(VUB_FILE_MAGIC_PREFIX) - 1;
  const size_t magic_len = sizeof(VUB_FILE_MAGIC) - 1;
  const unsigned char *header = probe->bytes;
  if (probe->len < magic_len) {
    return BASELINE_TEXT;
  }
  int versioned = memcmp(header, VUB_FILE_MAGIC_PREFIX, prefix_len) == 0 &&
                  isdigit(header[prefix_len]);
  /* VUB2 encoded the signature as a host-order integer. Recognize a file
   * from a big-endian writer as an unsupported index as well. */
  int reversed_legacy = memcmp(header, "2BUV", magic_len) == 0;
  if (!versioned && !reversed_legacy) {
    return BASELINE_TEXT;
  }
  size_t i;
  for (i = magic_len; i < probe->len; i++) {
    if (header[i] < ' ' && !isspace(header[i])) {
      return memcmp(header, VUB_FILE_MAGIC, magic_len) == 0
                 ? BASELINE_INDEX
                 : BASELINE_UNSUPPORTED;
    }
  }
  /* A real log message can start with the version spelling. */
  return BASELINE_TEXT;
}

static void report_unsupported_baseline(const char *source) {
  fprintf(stderr,
          "vub_log: unsupported baseline format in %s. Rebuild "
          "the baseline from its log files.\n",
          source);
}

/* read one line into a dynamically grown buffer; returns -1 on EOF */
static int read_line_with_probe(FILE *fp, char **buf, size_t *cap,
                                size_t *out_len, baseline_probe_t *probe) {
  if (!*buf || *cap == 0) {
    *cap = 512;
    *buf = malloc(*cap);
    if (!*buf) {
      return -2;
    }
  }
  size_t len = 0;
  int ch = 0;
  for (;;) {
    ch = probe && probe->pos < probe->len ? probe->bytes[probe->pos++]
                                          : fgetc(fp);
    if (ch == EOF) {
      break;
    }
    if (len + 2 >= *cap) {
      size_t ncap = (*cap) * 2;
      char *nb = realloc(*buf, ncap);
      if (!nb) {
        return -2;
      }
      *buf = nb;
      *cap = ncap;
    }
    (*buf)[len++] = (char)ch;
    if (ch == '\n') {
      break;
    }
  }
  if (ferror(fp)) {
    return -2;
  }
  if (len == 0 && ch == EOF) {
    return -1;
  }
  while (len > 0 && ((*buf)[len - 1] == '\n' || (*buf)[len - 1] == '\r')) {
    len--;
  }
  (*buf)[len] = '\0';
  if (out_len) {
    *out_len = len;
  }
  return 0;
}

static int read_line_alloc(FILE *fp, char **buf, size_t *cap, size_t *out_len) {
  return read_line_with_probe(fp, buf, cap, out_len, NULL);
}

/* character classifiers */
static int is_digit_c(char c) { return c >= '0' && c <= '9'; }

static int is_hex_c(char c) {
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
         (c >= 'A' && c <= 'F');
}

static int is_alpha_c(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

static int is_alnum_c(char c) { return is_alpha_c(c) || is_digit_c(c); }

static int parse_2digits(const char *s, int *out) {
  if (!is_digit_c(s[0]) || !is_digit_c(s[1])) {
    return 0;
  }
  *out = (s[0] - '0') * 10 + (s[1] - '0');
  return 1;
}

static int parse_4digits(const char *s, int *out) {
  int a = 0, b = 0;
  if (!parse_2digits(s, &a) || !parse_2digits(s + 2, &b)) {
    return 0;
  }
  *out = a * 100 + b;
  return 1;
}

static int parse_month_abbr(const char *s) {
  static const char *months[12] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
  int i;
  for (i = 0; i < 12; i++) {
    if (strncmp(s, months[i], 3) == 0) {
      return i + 1;
    }
  }
  return 0;
}

/* exact Gregorian days since 1970-01-01 */
static double days_from_civil(int y, int m, int d) {
  y -= m <= 2 ? 1 : 0;
  int era = (y >= 0 ? y : y - 399) / 400;
  unsigned yoe = (unsigned)(y - era * 400);
  unsigned doy =
      (153U * (unsigned)(m + (m > 2 ? -3 : 9)) + 2U) / 5U + (unsigned)d - 1U;
  unsigned doe = yoe * 365U + yoe / 4U - yoe / 100U + doy;
  return (double)(era * 146097 + (int)doe - 719468);
}

/* match ISO-8601 timestamp at s; returns consumed length or 0 */
static size_t match_iso_ts(const char *s, size_t len, double *out_sec) {
  int yr = 0, mo = 0, dy = 0, hr = 0, mn = 0, sc = 0;
  if (len < 19) {
    return 0;
  }
  if (!parse_4digits(s, &yr) || (s[4] != '-' && s[4] != '/') ||
      !parse_2digits(s + 5, &mo) || s[7] != s[4] ||
      !parse_2digits(s + 8, &dy) ||
      (s[10] != 'T' && s[10] != ' ' && s[10] != 't') ||
      !parse_2digits(s + 11, &hr) || s[13] != ':' ||
      !parse_2digits(s + 14, &mn) || s[16] != ':' ||
      !parse_2digits(s + 17, &sc)) {
    return 0;
  }
  if (mo < 1 || mo > 12 || dy < 1 || dy > 31 || hr > 23 || mn > 59 || sc > 60) {
    return 0;
  }
  size_t pos = 19;
  double frac = 0.0;
  if (pos < len && (s[pos] == '.' || s[pos] == ',')) {
    size_t fstart = pos + 1;
    double scale = 0.1;
    size_t p = fstart;
    while (p < len && is_digit_c(s[p])) {
      frac += (double)(s[p] - '0') * scale;
      scale *= 0.1;
      p++;
    }
    if (p > fstart) {
      pos = p;
    }
  }
  int tz_off_sec = 0;
  if (pos < len && (s[pos] == 'Z' || s[pos] == 'z')) {
    pos++;
  } else if (pos + 5 <= len && (s[pos] == '+' || s[pos] == '-')) {
    int sign = (s[pos] == '+') ? 1 : -1;
    int zh = 0, zm = 0;
    if (parse_2digits(s + pos + 1, &zh)) {
      if (pos + 6 <= len && s[pos + 3] == ':' &&
          parse_2digits(s + pos + 4, &zm)) {
        if (zh <= 23 && zm <= 59) {
          tz_off_sec = sign * (zh * 3600 + zm * 60);
        }
        pos += 6;
      } else if (parse_2digits(s + pos + 3, &zm)) {
        if (zh <= 23 && zm <= 59) {
          tz_off_sec = sign * (zh * 3600 + zm * 60);
        }
        pos += 5;
      }
    }
  }
  if (out_sec) {
    double days = days_from_civil(yr, mo, dy);
    *out_sec =
        days * 86400.0 + (double)(hr * 3600 + mn * 60 + sc - tz_off_sec) + frac;
  }
  return pos;
}

/* match syslog timestamp "Dec 16 11:04:56" at s */
static size_t match_syslog_ts(const char *s, size_t len, double *out_sec) {
  static const int month_days[12] = {0,   31,  59,  90,  120, 151,
                                     181, 212, 243, 273, 304, 334};
  if (len < 15) {
    return 0;
  }
  int mo = parse_month_abbr(s);
  if (mo == 0 || s[3] != ' ') {
    return 0;
  }
  int dy = 0;
  if (s[4] == ' ' && is_digit_c(s[5])) {
    dy = s[5] - '0';
  } else if (!parse_2digits(s + 4, &dy)) {
    return 0;
  }
  int hr = 0, mn = 0, sc = 0;
  if (s[6] != ' ' || !parse_2digits(s + 7, &hr) || s[9] != ':' ||
      !parse_2digits(s + 10, &mn) || s[12] != ':' ||
      !parse_2digits(s + 13, &sc)) {
    return 0;
  }
  if (dy < 1 || dy > 31 || hr > 23 || mn > 59 || sc > 60) {
    return 0;
  }
  if (out_sec) {
    double days = (double)(month_days[mo - 1] + (dy - 1));
    *out_sec = days * 86400.0 + (double)(hr * 3600 + mn * 60 + sc);
  }
  return 15;
}

/* match bare HH:MM:SS(.frac)? at s */
static size_t match_time_only(const char *s, size_t len, double *out_sec) {
  int hr = 0, mn = 0, sc = 0;
  if (len < 8) {
    return 0;
  }
  if (!parse_2digits(s, &hr) || s[2] != ':' || !parse_2digits(s + 3, &mn) ||
      s[5] != ':' || !parse_2digits(s + 6, &sc)) {
    return 0;
  }
  if (hr > 23 || mn > 59 || sc > 60) {
    return 0;
  }
  size_t pos = 8;
  double frac = 0.0;
  if (pos < len && (s[pos] == '.' || s[pos] == ',')) {
    size_t p = pos + 1;
    double scale = 0.1;
    while (p < len && is_digit_c(s[p])) {
      frac += (double)(s[p] - '0') * scale;
      scale *= 0.1;
      p++;
    }
    if (p > pos + 1) {
      pos = p;
    }
  }
  if (out_sec) {
    *out_sec = (double)(hr * 3600 + mn * 60 + sc) + frac;
  }
  return pos;
}

/* strip optional leading timestamp prefix (returns byte offset of body) */
enum { TS_NONE, TS_ABSOLUTE, TS_CLOCK };

static size_t parse_leading_timestamp(const char *s, size_t len, int *has_ts,
                                      double *out_sec) {
  *has_ts = TS_NONE;
  *out_sec = 0.0;
  size_t p = 0;
  int bracketed = 0;
  if (p < len && s[p] == '[') {
    bracketed = 1;
    p++;
    while (p < len && s[p] == ' ') {
      p++;
    }
  }
  int ts_kind = TS_ABSOLUTE;
  size_t consumed = match_iso_ts(s + p, len - p, out_sec);
  if (consumed == 0) {
    consumed = match_syslog_ts(s + p, len - p, out_sec);
  }
  if (consumed == 0) {
    consumed = match_time_only(s + p, len - p, out_sec);
    if (consumed) {
      ts_kind = TS_CLOCK;
    }
  }
  if (consumed == 0 && bracketed) {
    /* dmesg / kernel style [ 1234.567890] */
    size_t q = p;
    int saw_dot = 0;
    while (q < len && is_digit_c(s[q])) {
      q++;
    }
    if (q > p && q < len && s[q] == '.') {
      saw_dot = 1;
      q++;
      size_t fstart = q;
      while (q < len && is_digit_c(s[q])) {
        q++;
      }
      if (q > fstart && q < len && s[q] == ']') {
        char numbuf[64];
        size_t nlen = q - p;
        if (nlen < sizeof(numbuf)) {
          memcpy(numbuf, s + p, nlen);
          numbuf[nlen] = '\0';
          *out_sec = strtod(numbuf, NULL);
          consumed = nlen;
        }
      }
    }
    (void)saw_dot;
  }
  if (consumed == 0) {
    return 0;
  }
  p += consumed;
  if (bracketed) {
    if (p < len && s[p] == ']') {
      p++;
    } else {
      return 0;
    }
  }
  if (p < len && s[p] != ' ' && s[p] != '\t' && s[p] != ':' && s[p] != '-') {
    return 0;
  }
  while (p < len && (s[p] == ' ' || s[p] == '\t')) {
    p++;
  }
  if (p + 1 < len && s[p] == '-' && s[p + 1] == ' ') {
    p += 2;
  }
  *has_ts = ts_kind;
  return p;
}

/* match UUID 8-4-4-4-12 */
static size_t match_uuid(const char *s, size_t len) {
  static const int groups[5] = {8, 4, 4, 4, 12};
  if (len < 36) {
    return 0;
  }
  size_t p = 0;
  int g;
  for (g = 0; g < 5; g++) {
    int k;
    for (k = 0; k < groups[g]; k++) {
      if (!is_hex_c(s[p++])) {
        return 0;
      }
    }
    if (g < 4 && s[p++] != '-') {
      return 0;
    }
  }
  if (p < len && is_alnum_c(s[p])) {
    return 0;
  }
  return 36;
}

/* match IPv4 dotted quad */
static size_t match_ipv4(const char *s, size_t len) {
  size_t p = 0;
  int part;
  for (part = 0; part < 4; part++) {
    int val = 0;
    int digits = 0;
    while (p < len && is_digit_c(s[p]) && digits < 3) {
      val = val * 10 + (s[p] - '0');
      p++;
      digits++;
    }
    if (digits == 0 || val > 255) {
      return 0;
    }
    if (part < 3) {
      if (p >= len || s[p] != '.') {
        return 0;
      }
      p++;
    }
  }
  if (p < len && (is_alnum_c(s[p]) || s[p] == '.')) {
    return 0;
  }
  return p;
}

/* match URL starting with http:// or https:// */
static size_t match_url(const char *s, size_t len) {
  size_t p = 0;
  if (len > 8 && strncmp(s, "https://", 8) == 0) {
    p = 8;
  } else if (len > 7 && strncmp(s, "http://", 7) == 0) {
    p = 7;
  } else {
    return 0;
  }
  while (p < len && !isspace((unsigned char)s[p]) && s[p] != '"' &&
         s[p] != '\'' && s[p] != ')' && s[p] != ']' && s[p] != '>' &&
         s[p] != ',') {
    p++;
  }
  return p;
}

static int is_code_ext(const char *base, size_t blen) {
  const char *dot = NULL;
  size_t i;
  for (i = 0; i < blen; i++) {
    if (base[i] == '.') {
      dot = base + i;
    }
  }
  if (!dot || dot == base) {
    return 0;
  }
  const char *ext = dot + 1;
  size_t elen = blen - (size_t)(ext - base);
  if (elen == 0 || elen > 5) {
    return 0;
  }
  static const char *exts[] = {"c",   "h",   "cc",  "hh",  "cpp",  "hpp",
                               "py",  "go",  "rs",  "js",  "ts",   "jsx",
                               "tsx", "rb",  "pl",  "pm",  "java", "kt",
                               "sh",  "sql", "lua", "php", "cs",   "swift"};
  size_t k;
  for (k = 0; k < sizeof(exts) / sizeof(exts[0]); k++) {
    if (strlen(exts[k]) == elen && strncmp(ext, exts[k], elen) == 0) {
      return 1;
    }
  }
  return 0;
}

/* match unix path like /a/b/file.c or ./src/net.c */
static size_t match_path(const char *s, size_t len, const char **out_base,
                         size_t *out_blen) {
  size_t p = 0;
  if (len >= 2 && s[0] == '/' &&
      (is_alnum_c(s[1]) || s[1] == '_' || s[1] == '.')) {
    p = 1;
  } else if (len >= 3 && s[0] == '.' && s[1] == '/' &&
             (is_alnum_c(s[2]) || s[2] == '_')) {
    p = 2;
  } else {
    return 0;
  }
  int slashes = 1;
  size_t last_slash = (s[0] == '/') ? 0 : 1;
  while (p < len) {
    char c = s[p];
    if (is_alnum_c(c) || c == '_' || c == '-' || c == '.' || c == '/' ||
        c == '+' || c == '@') {
      if (c == '/') {
        slashes++;
        last_slash = p;
      }
      p++;
    } else {
      break;
    }
  }
  while (p > 1 && (s[p - 1] == '.' || s[p - 1] == ',')) {
    p--;
  }
  if (slashes < 2 && p < 4) {
    return 0;
  }
  const char *base = s + last_slash + 1;
  size_t blen = (p > last_slash + 1) ? (p - (last_slash + 1)) : 0;
  if (slashes < 2 && !is_code_ext(base, blen)) {
    return 0;
  }
  if (out_base) {
    *out_base = base;
  }
  if (out_blen) {
    *out_blen = blen;
  }
  return p;
}

static int is_known_alnum_const(const char *tok, size_t len) {
  static const char *known[] = {
      "HTTP1", "HTTP2",  "HTTP3",   "UTF8",    "UTF16",   "IPv4",    "IPv6",
      "IPV4",  "IPV6",   "SHA1",    "SHA256",  "SHA512",  "MD5",     "BASE64",
      "SQ8",   "AVX2",   "AVX512",  "SSE2",    "SSE4",    "E2BIG",   "LZ4",
      "ZSTD",  "TLS12",  "TLS13",   "X86",     "ARM64",   "AARCH64", "INT32",
      "INT64", "UINT32", "UINT64",  "F32",     "F64",     "S3",      "EC2",
      "K8S",   "OOM",    "SIGSEGV", "SIGABRT", "SIGKILL", "SIGTERM", "SIGPIPE"};
  size_t i;
  for (i = 0; i < sizeof(known) / sizeof(known[0]); i++) {
    if (strlen(known[i]) == len && strncmp(tok, known[i], len) == 0) {
      return 1;
    }
  }
  return 0;
}

static int is_anchor_token(const char *tok, size_t len) {
  if (len >= 4) {
    if (strncmp(tok, "ERROR", 5) == 0 || strncmp(tok, "FATAL", 5) == 0 ||
        strncmp(tok, "PANIC", 5) == 0 || strncmp(tok, "WARN", 4) == 0 ||
        strncmp(tok, "CRIT", 4) == 0 || strncmp(tok, "ALERT", 5) == 0 ||
        strncmp(tok, "error", 5) == 0 || strncmp(tok, "fatal", 5) == 0 ||
        strncmp(tok, "panic", 5) == 0 || strncmp(tok, "SIG", 3) == 0 ||
        strncmp(tok, "ASAN", 4) == 0 || strncmp(tok, "UBSAN", 5) == 0 ||
        strncmp(tok, "AddressSanitizer", 16) == 0 ||
        strncmp(tok, "Traceback", 9) == 0) {
      return 1;
    }
    /* uppercase errno-style codes like ETIMEDOUT, ECONNREFUSED */
    if (tok[0] == 'E' && len >= 5 && len <= 16) {
      size_t i;
      int all_up = 1;
      for (i = 1; i < len; i++) {
        if (!(tok[i] >= 'A' && tok[i] <= 'Z')) {
          all_up = 0;
          break;
        }
      }
      if (all_up) {
        return 1;
      }
    }
  }
  /* CamelCase exception/error names */
  if (len >= 6 &&
      (strstr(tok, "Error") != NULL || strstr(tok, "Exception") != NULL ||
       strstr(tok, "Timeout") != NULL || strstr(tok, "Overflow") != NULL)) {
    return 1;
  }
  return 0;
}

typedef struct {
  uint32_t *hashes;
  float *weights;
  int count;
  int cap;
} tok_vec_t;

static int tok_vec_push(tok_vec_t *tv, const char *s, size_t n, float w) {
  if (n == 0) {
    return 0;
  }
  if (tv->count >= tv->cap) {
    int ncap = tv->cap ? tv->cap * 2 : 64;
    uint32_t *nh = realloc(tv->hashes, (size_t)ncap * sizeof(uint32_t));
    float *nw = realloc(tv->weights, (size_t)ncap * sizeof(float));
    if (!nh || !nw) {
      free(nh ? nh : tv->hashes);
      free(nw ? nw : tv->weights);
      tv->hashes = NULL;
      tv->weights = NULL;
      return -1;
    }
    tv->hashes = nh;
    tv->weights = nw;
    tv->cap = ncap;
  }
  tv->hashes[tv->count] = log_murmur3_32(s, n, 0x13579bdfU);
  tv->weights[tv->count] = w;
  tv->count++;
  return 0;
}

static char *extract_slot_field(const strbuf_t *tmpl) {
  if (!tmpl || !tmpl->data || tmpl->len == 0) {
    return NULL;
  }
  const char *d = tmpl->data;
  size_t end = tmpl->len;
  while (end > 0 &&
         (d[end - 1] == ' ' || d[end - 1] == '\t' || d[end - 1] == '"' ||
          d[end - 1] == '\'' || d[end - 1] == '(' || d[end - 1] == '[' ||
          d[end - 1] == '{')) {
    end--;
  }
  if (end == 0 || d[end - 1] == '\n') {
    return NULL;
  }
  char sep = 0;
  if (d[end - 1] == '=' || d[end - 1] == ':') {
    sep = d[end - 1];
    end--;
    while (end > 0 && (d[end - 1] == ' ' || d[end - 1] == '\t' ||
                       d[end - 1] == '"' || d[end - 1] == '\'')) {
      end--;
    }
  }
  size_t tok_end = end;
  while (end > 0) {
    char c = d[end - 1];
    if (is_alnum_c(c) || c == '_' || c == '-' || c == '.' || c == '<' ||
        c == '>') {
      end--;
    } else {
      break;
    }
  }
  size_t tlen = tok_end - end;
  if (tlen == 0) {
    return NULL;
  }
  char *out = malloc(tlen + (sep ? 2U : 1U));
  if (!out) {
    return NULL;
  }
  int keyed = (sep == '=' || sep == ':' || d[tok_end - 1] == '_');
  size_t k;
  for (k = 0; k < tlen; k++) {
    out[k] = keyed ? d[end + k] : (char)tolower((unsigned char)d[end + k]);
  }
  if (sep) {
    out[tlen++] = sep;
  }
  out[tlen] = '\0';
  return out;
}

static int record_slot(const strbuf_t *tmpl, slot_val_t *slots, int *slot_count,
                       const char *kind, const char *val, size_t vlen) {
  if (!slots || !slot_count || *slot_count >= VUB_LOG_MAX_SLOTS) {
    return 0;
  }
  slot_val_t *sv = &slots[*slot_count];
  sv->value = malloc(vlen + 1);
  if (!sv->value) {
    return -1;
  }
  snprintf(sv->kind, sizeof(sv->kind), "%s", kind);
  sv->field = extract_slot_field(tmpl);
  memcpy(sv->value, val, vlen);
  sv->value[vlen] = '\0';
  (*slot_count)++;
  return 0;
}

static int is_unit_suffix(const char *s, size_t rem, size_t *out_ulen) {
  static const char *units[] = {
      "KiB", "MiB", "GiB", "TiB", "ms", "us", "ns", "KB", "MB", "GB", "TB",
      "kB",  "mB",  "gB",  "Hz",  "s",  "m",  "h",  "d",  "B",  "b",  "%"};
  size_t i;
  for (i = 0; i < sizeof(units) / sizeof(units[0]); i++) {
    size_t ulen = strlen(units[i]);
    if (rem >= ulen && strncmp(s, units[i], ulen) == 0) {
      if (rem == ulen || !is_alnum_c(s[ulen])) {
        *out_ulen = ulen;
        return 1;
      }
    }
  }
  return 0;
}

/* normalize one log line body into template string, tokens, and variable slots
 */
static int normalize_line_body(const char *s, size_t len, strbuf_t *tmpl,
                               tok_vec_t *tv, slot_val_t *slots,
                               int *slot_count) {
  size_t i = 0;
  int prev_was_in = 0;
  while (i < len) {
    char c = s[i];
    if (c == ' ' || c == '\t') {
      size_t start = i;
      while (i < len && (s[i] == ' ' || s[i] == '\t')) {
        i++;
      }
      /* collapse runs of spaces inside body to single space */
      if (start > 0 && i < len) {
        if (sb_append_char(tmpl, ' ') != 0) {
          return -1;
        }
      }
      continue;
    }

    /* inline ISO timestamp or time */
    double dummy_ts = 0.0;
    size_t tlen = match_iso_ts(s + i, len - i, &dummy_ts);
    if (tlen == 0) {
      tlen = match_time_only(s + i, len - i, &dummy_ts);
    }
    if (tlen > 0) {
      if (record_slot(tmpl, slots, slot_count, "<TS>", s + i, tlen) != 0) {
        return -1;
      }
      if (sb_append_str(tmpl, "<TS>") != 0 ||
          tok_vec_push(tv, "<TS>", 4, 0.5f) != 0) {
        return -1;
      }
      i += tlen;
      prev_was_in = 0;
      continue;
    }

    /* URL */
    size_t ulen = match_url(s + i, len - i);
    if (ulen > 0) {
      if (record_slot(tmpl, slots, slot_count, "<URL>", s + i, ulen) != 0) {
        return -1;
      }
      if (sb_append_str(tmpl, "<URL>") != 0 ||
          tok_vec_push(tv, "<URL>", 5, 0.8f) != 0) {
        return -1;
      }
      i += ulen;
      prev_was_in = 0;
      continue;
    }

    /* UUID */
    size_t uuid_len = match_uuid(s + i, len - i);
    if (uuid_len > 0) {
      if (record_slot(tmpl, slots, slot_count, "<UUID>", s + i, uuid_len) !=
          0) {
        return -1;
      }
      if (sb_append_str(tmpl, "<UUID>") != 0 ||
          tok_vec_push(tv, "<UUID>", 6, 0.6f) != 0) {
        return -1;
      }
      i += uuid_len;
      prev_was_in = 0;
      continue;
    }

    /* IPv4 */
    size_t ip_len = match_ipv4(s + i, len - i);
    if (ip_len > 0) {
      if (record_slot(tmpl, slots, slot_count, "<IP>", s + i, ip_len) != 0) {
        return -1;
      }
      if (sb_append_str(tmpl, "<IP>") != 0 ||
          tok_vec_push(tv, "<IP>", 4, 0.7f) != 0) {
        return -1;
      }
      i += ip_len;
      prev_was_in = 0;
      continue;
    }

    /* hex literal 0x... */
    if (i + 2 < len && s[i] == '0' && (s[i + 1] == 'x' || s[i + 1] == 'X') &&
        is_hex_c(s[i + 2])) {
      size_t j = i + 2;
      while (j < len && is_hex_c(s[j])) {
        j++;
      }
      if (record_slot(tmpl, slots, slot_count, "<HEX>", s + i, j - i) != 0) {
        return -1;
      }
      if (sb_append_str(tmpl, "<HEX>") != 0 ||
          tok_vec_push(tv, "<HEX>", 5, 0.5f) != 0) {
        return -1;
      }
      i = j;
      prev_was_in = 0;
      continue;
    }

    /* file path */
    if (c == '/' || (c == '.' && i + 1 < len && s[i + 1] == '/')) {
      const char *base = NULL;
      size_t blen = 0;
      size_t plen = match_path(s + i, len - i, &base, &blen);
      if (plen > 0) {
        if (record_slot(tmpl, slots, slot_count, "<PATH>", s + i, plen) != 0) {
          return -1;
        }
        if (base && blen > 0 && is_code_ext(base, blen)) {
          if (sb_append_str(tmpl, "<PATH>/") != 0 ||
              sb_append_mem(tmpl, base, blen) != 0 ||
              tok_vec_push(tv, base, blen, 1.3f) != 0) {
            return -1;
          }
        } else {
          if (sb_append_str(tmpl, "<PATH>") != 0 ||
              tok_vec_push(tv, "<PATH>", 6, 0.6f) != 0) {
            return -1;
          }
        }
        i += plen;
        prev_was_in = 0;
        continue;
      }
    }

    /* number (with optional leading sign when not attached to alnum) */
    int signed_num = 0;
    if ((c == '-' || c == '+') && i + 1 < len && is_digit_c(s[i + 1]) &&
        (i == 0 || !is_alnum_c(s[i - 1]))) {
      signed_num = 1;
    }
    if (is_digit_c(c) || signed_num) {
      size_t j = i + (signed_num ? 1U : 0U);
      int all_hex = !signed_num;
      int has_hex_alpha = 0;
      int has_dot = 0;
      while (j < len && is_digit_c(s[j])) {
        j++;
      }
      if (!signed_num && j < len && is_hex_c(s[j])) {
        size_t k = j;
        while (k < len && is_hex_c(s[k])) {
          if (!is_digit_c(s[k])) {
            has_hex_alpha = 1;
          }
          k++;
        }
        if (has_hex_alpha && (k == len || !is_alnum_c(s[k])) && k - i >= 5) {
          if (record_slot(tmpl, slots, slot_count, "<HEX>", s + i, k - i) !=
              0) {
            return -1;
          }
          if (sb_append_str(tmpl, "<HEX>") != 0 ||
              tok_vec_push(tv, "<HEX>", 5, 0.5f) != 0) {
            return -1;
          }
          i = k;
          prev_was_in = 0;
          continue;
        }
      }
      if (j < len && s[j] == '.' && j + 1 < len && is_digit_c(s[j + 1])) {
        has_dot = 1;
        all_hex = 0;
        j++;
        while (j < len && is_digit_c(s[j])) {
          j++;
        }
      }
      /* check if followed by opaque mixed alnum like 7f8b9c-x2k9p */
      if (!has_dot && !signed_num && j < len && is_alpha_c(s[j])) {
        size_t unit_len = 0;
        if (is_unit_suffix(s + j, len - j, &unit_len)) {
          if (record_slot(tmpl, slots, slot_count, "<NUM>", s + i, j - i) !=
              0) {
            return -1;
          }
          if (sb_append_str(tmpl, "<NUM>") != 0 ||
              sb_append_mem(tmpl, s + j, unit_len) != 0) {
            return -1;
          }
          char utok[32];
          snprintf(utok, sizeof(utok), "<NUM>%.*s", (int)unit_len, s + j);
          if (tok_vec_push(tv, utok, strlen(utok), 0.7f) != 0) {
            return -1;
          }
          i = j + unit_len;
          prev_was_in = 0;
          continue;
        }
        size_t k = j;
        while (k < len && is_alnum_c(s[k])) {
          k++;
        }
        if (record_slot(tmpl, slots, slot_count, "<ID>", s + i, k - i) != 0) {
          return -1;
        }
        if (sb_append_str(tmpl, "<ID>") != 0 ||
            tok_vec_push(tv, "<ID>", 4, 0.5f) != 0) {
          return -1;
        }
        i = k;
        prev_was_in = 0;
        continue;
      }
      (void)all_hex;
      if (record_slot(tmpl, slots, slot_count, "<NUM>", s + i, j - i) != 0) {
        return -1;
      }
      if (sb_append_str(tmpl, "<NUM>") != 0 ||
          tok_vec_push(tv, "<NUM>", 5, 0.5f) != 0) {
        return -1;
      }
      i = j;
      prev_was_in = 0;
      continue;
    }

    /* word / identifier / bare hex / mixed ID */
    if (is_alpha_c(c) || c == '_') {
      size_t j = i + 1;
      int digits = 0;
      int alphas = is_alpha_c(c) ? 1 : 0;
      int hex_chars = is_hex_c(c) ? 1 : 0;
      while (j < len && (is_alnum_c(s[j]) || s[j] == '_')) {
        if (is_digit_c(s[j])) {
          digits++;
        }
        if (is_alpha_c(s[j])) {
          alphas++;
        }
        if (is_hex_c(s[j])) {
          hex_chars++;
        }
        j++;
      }
      size_t wlen = j - i;

      /* email address check: user@domain.tld */
      if (j < len && s[j] == '@' && j + 1 < len && is_alnum_c(s[j + 1])) {
        size_t k = j + 1;
        int has_dot = 0;
        while (k < len && (is_alnum_c(s[k]) || s[k] == '.' || s[k] == '-' ||
                           s[k] == '_')) {
          if (s[k] == '.') {
            has_dot = 1;
          }
          k++;
        }
        if (has_dot) {
          if (record_slot(tmpl, slots, slot_count, "<EMAIL>", s + i, k - i) !=
              0) {
            return -1;
          }
          if (sb_append_str(tmpl, "<EMAIL>") != 0 ||
              tok_vec_push(tv, "<EMAIL>", 7, 0.6f) != 0) {
            return -1;
          }
          i = k;
          prev_was_in = 0;
          continue;
        }
      }

      /* bare hex token (>=8 hex chars with digits and alpha, or >=16 hex) */
      if ((wlen >= 8 && hex_chars == (int)wlen && digits > 0 && alphas > 0) ||
          (wlen >= 16 && hex_chars == (int)wlen)) {
        if (record_slot(tmpl, slots, slot_count, "<HEX>", s + i, wlen) != 0) {
          return -1;
        }
        if (sb_append_str(tmpl, "<HEX>") != 0 ||
            tok_vec_push(tv, "<HEX>", 5, 0.5f) != 0) {
          return -1;
        }
        i = j;
        prev_was_in = 0;
        continue;
      }

      /* prefix_<digits/hex> like user_98123 or req_8f91a2c3 */
      int handled_underscore = 0;
      if (digits > 0) {
        size_t last_us = 0;
        size_t k;
        for (k = i; k < j; k++) {
          if (s[k] == '_') {
            last_us = k;
          }
        }
        if (last_us > i && last_us + 1 < j) {
          size_t suflen = j - (last_us + 1);
          int suf_digits = 0;
          int suf_hex = 0;
          for (k = last_us + 1; k < j; k++) {
            if (is_digit_c(s[k])) {
              suf_digits++;
            }
            if (is_hex_c(s[k])) {
              suf_hex++;
            }
          }
          if (suf_digits == (int)suflen) {
            size_t plen = (last_us + 1) - i;
            if (sb_append_mem(tmpl, s + i, plen) != 0) {
              return -1;
            }
            if (record_slot(tmpl, slots, slot_count, "<NUM>", s + last_us + 1,
                            suflen) != 0) {
              return -1;
            }
            if (sb_append_str(tmpl, "<NUM>") != 0 ||
                tok_vec_push(tv, s + i, plen, 1.0f) != 0) {
              return -1;
            }
            handled_underscore = 1;
          } else if (suflen >= 6 && suf_hex == (int)suflen && suf_digits > 0) {
            size_t plen = (last_us + 1) - i;
            if (sb_append_mem(tmpl, s + i, plen) != 0) {
              return -1;
            }
            if (record_slot(tmpl, slots, slot_count, "<HEX>", s + last_us + 1,
                            suflen) != 0) {
              return -1;
            }
            if (sb_append_str(tmpl, "<HEX>") != 0 ||
                tok_vec_push(tv, s + i, plen, 1.0f) != 0) {
              return -1;
            }
            handled_underscore = 1;
          }
        }
      }
      if (handled_underscore) {
        i = j;
        prev_was_in = 0;
        continue;
      }

      /* opaque mixed alnum ID like x2k9p (k8s pod suffix) */
      if (digits >= 2 && alphas > 0 && wlen >= 5 &&
          !is_known_alnum_const(s + i, wlen)) {
        /* avoid normalizing snake_case function names with a digit like
         * sha256_init */
        int has_us = 0;
        size_t k;
        for (k = i; k < j; k++) {
          if (s[k] == '_') {
            has_us = 1;
            break;
          }
        }
        if (!has_us) {
          if (record_slot(tmpl, slots, slot_count, "<ID>", s + i, wlen) != 0) {
            return -1;
          }
          if (sb_append_str(tmpl, "<ID>") != 0 ||
              tok_vec_push(tv, "<ID>", 4, 0.5f) != 0) {
            return -1;
          }
          i = j;
          prev_was_in = 0;
          continue;
        }
      }

      /* normal structural word */
      float w = 1.0f;
      if (prev_was_in || is_anchor_token(s + i, wlen)) {
        w = 1.6f;
      }
      if (sb_append_mem(tmpl, s + i, wlen) != 0 ||
          tok_vec_push(tv, s + i, wlen, w) != 0) {
        return -1;
      }
      prev_was_in = (wlen == 2 && strncmp(s + i, "in", 2) == 0);
      i = j;
      continue;
    }

    /* punctuation / operators */
    if (sb_append_char(tmpl, c) != 0) {
      return -1;
    }
    i++;
    prev_was_in = 0;
  }
  return 0;
}

static int compare_feat_hash(const void *a, const void *b) {
  const feat_item_t *fa = (const feat_item_t *)a;
  const feat_item_t *fb = (const feat_item_t *)b;
  if (fa->hash < fb->hash) {
    return -1;
  }
  if (fa->hash > fb->hash) {
    return 1;
  }
  return 0;
}

/* build L2-normalized signed feature vector from token stream and line hashes
 */
static void build_unit_vector(const tok_vec_t *tv, const uint32_t *line_hashes,
                              int line_count, float vec[VUB_LOG_DIM]) {
  memset(vec, 0, sizeof(float) * VUB_LOG_DIM);
  int max_feats = tv->count * 3 + line_count * 2 + 4;
  feat_item_t *feats = malloc((size_t)max_feats * sizeof(feat_item_t));
  if (!feats) {
    return;
  }
  int n = 0;
  int i;
  for (i = 0; i < tv->count; i++) {
    feats[n].hash = tv->hashes[i];
    feats[n].weight = tv->weights[i];
    n++;
    if (i + 1 < tv->count) {
      feats[n].hash = hash_combine(tv->hashes[i], tv->hashes[i + 1]);
      feats[n].weight = 0.85f * 0.5f * (tv->weights[i] + tv->weights[i + 1]);
      n++;
    }
    if (i + 2 < tv->count) {
      uint32_t h12 = hash_combine(tv->hashes[i], tv->hashes[i + 1]);
      feats[n].hash = hash_combine(h12, tv->hashes[i + 2]);
      feats[n].weight = 0.65f;
      n++;
    }
  }
  if (line_count > 1) {
    for (i = 0; i < line_count; i++) {
      feats[n].hash = hash_combine(0x4c494e45U, line_hashes[i]);
      feats[n].weight = 1.2f;
      n++;
      if (i + 1 < line_count) {
        feats[n].hash = hash_combine(line_hashes[i], line_hashes[i + 1]);
        feats[n].weight = 0.9f;
        n++;
      }
    }
  }

  if (n > 1) {
    qsort(feats, (size_t)n, sizeof(feat_item_t), compare_feat_hash);
  }

  for (i = 0; i < n;) {
    uint32_t h = feats[i].hash;
    float max_w = feats[i].weight;
    int j = i + 1;
    while (j < n && feats[j].hash == h) {
      if (feats[j].weight > max_w) {
        max_w = feats[j].weight;
      }
      j++;
    }
    float tf = 1.0f + logf((float)(j - i));
    float val = max_w * tf;
    uint32_t bucket = h % (uint32_t)VUB_LOG_DIM;
    uint32_t sign_bit = (h >> 16) & 1U;
    vec[bucket] += sign_bit ? -val : val;
    i = j;
  }
  free(feats);

  double norm2 = 0.0;
  for (i = 0; i < VUB_LOG_DIM; i++) {
    norm2 += (double)vec[i] * (double)vec[i];
  }
  if (norm2 > 1e-12) {
    float inv = (float)(1.0 / sqrt(norm2));
    for (i = 0; i < VUB_LOG_DIM; i++) {
      vec[i] *= inv;
    }
  } else {
    vec[0] = 1.0f;
  }
}

/* check whether a line starts a continuation of an active block */
static int is_continuation_line(const char *line, size_t len, int has_ts,
                                const char *prev_line, log_mode_t mode) {
  if (mode == LOG_MODE_LINE) {
    return 0;
  }
  if (len == 0) {
    return 0;
  }
  if (has_ts) {
    return 0;
  }
  if (line[0] == ' ' || line[0] == '\t') {
    return 1;
  }
  static const char *prefixes[] = {"Caused by:",
                                   "at ",
                                   "During handling of",
                                   "The above exception",
                                   "SUMMARY:",
                                   "READ of size",
                                   "WRITE of size",
                                   "freed by thread",
                                   "previously allocated",
                                   "Direct leak of",
                                   "Indirect leak of",
                                   "goroutine ",
                                   "created by ",
                                   "note: ",
                                   "stack backtrace:"};
  size_t k;
  for (k = 0; k < sizeof(prefixes) / sizeof(prefixes[0]); k++) {
    size_t plen = strlen(prefixes[k]);
    if (len >= plen && strncmp(line, prefixes[k], plen) == 0) {
      return 1;
    }
  }
  /* ASan / Valgrind ==PID== continuation lines (not a new ==PID==ERROR:) */
  if (prev_line && strncmp(prev_line, "==", 2) == 0 &&
      strncmp(line, "==", 2) == 0 && strstr(line, "ERROR:") == NULL) {
    return 1;
  }
  if (mode == LOG_MODE_BLOCK) {
    /* in explicit block mode, non-timestamped lines stay in current block */
    if (strncmp(line, "ERROR", 5) == 0 || strncmp(line, "WARN", 4) == 0 ||
        strncmp(line, "INFO", 4) == 0 || strncmp(line, "FATAL", 5) == 0 ||
        strncmp(line, "DEBUG", 5) == 0 || strncmp(line, "Traceback", 9) == 0 ||
        strncmp(line, "panic:", 6) == 0 ||
        (strncmp(line, "==", 2) == 0 && strstr(line, "ERROR:") != NULL)) {
      return 0;
    }
    return 1;
  }
  return 0;
}

static void unit_free(log_unit_t *u) {
  free(u->raw);
  free(u->tmpl);
  u->raw = NULL;
  u->tmpl = NULL;
  int s;
  for (s = 0; s < u->slot_count && s < VUB_LOG_MAX_SLOTS; s++) {
    free(u->slots[s].value);
    free(u->slots[s].field);
    u->slots[s].field = NULL;
  }
  u->slot_count = 0;
}

static void unit_list_free(unit_list_t *list) {
  int i;
  for (i = 0; i < list->count; i++) {
    unit_free(&list->items[i]);
  }
  free(list->items);
  list->items = NULL;
  list->count = 0;
  list->cap = 0;
}

static int unit_list_push(unit_list_t *list, const log_unit_t *u) {
  if (list->count >= list->cap) {
    int ncap = list->cap ? list->cap * 2 : 256;
    log_unit_t *ni = realloc(list->items, (size_t)ncap * sizeof(log_unit_t));
    if (!ni) {
      return -1;
    }
    list->items = ni;
    list->cap = ncap;
  }
  list->items[list->count++] = *u;
  return 0;
}

/* finalize a pending block of raw lines into one log_unit_t */
static int flush_block(unit_list_t *out, const char *source, char **lines,
                       int line_count, int start_line, int has_ts,
                       double ts_sec) {
  if (line_count <= 0) {
    return 0;
  }
  strbuf_t raw_sb, tmpl_sb;
  sb_init(&raw_sb);
  sb_init(&tmpl_sb);
  tok_vec_t tv;
  memset(&tv, 0, sizeof(tv));
  uint32_t stack_hashes[VUB_LOG_MAX_BLOCK_LINES];
  uint32_t *line_hashes = stack_hashes;
  if (line_count > VUB_LOG_MAX_BLOCK_LINES) {
    line_hashes = malloc((size_t)line_count * sizeof(*line_hashes));
    if (!line_hashes) {
      return -1;
    }
  }
  log_unit_t u;
  memset(&u, 0, sizeof(u));
  u.source = source;
  u.start_line = start_line;
  u.end_line = start_line + line_count - 1;
  u.has_ts = has_ts;
  u.ts_sec = ts_sec;

  int i;
  for (i = 0; i < line_count; i++) {
    size_t llen = strlen(lines[i]);
    if (i > 0) {
      if (sb_append_char(&raw_sb, '\n') != 0 ||
          sb_append_char(&tmpl_sb, '\n') != 0) {
        goto fail;
      }
    }
    if (sb_append_mem(&raw_sb, lines[i], llen) != 0) {
      goto fail;
    }
    int lts = 0;
    double lsec = 0.0;
    size_t off = parse_leading_timestamp(lines[i], llen, &lts, &lsec);
    while (off < llen && (lines[i][off] == ' ' || lines[i][off] == '\t')) {
      off++;
    }
    size_t tmpl_start = tmpl_sb.len;
    if (normalize_line_body(lines[i] + off, llen - off, &tmpl_sb, &tv, u.slots,
                            &u.slot_count) != 0) {
      goto fail;
    }
    size_t tmpl_part_len = tmpl_sb.len - tmpl_start;
    line_hashes[i] =
        log_murmur3_32(tmpl_sb.data ? tmpl_sb.data + tmpl_start : "",
                       tmpl_part_len, 0x2468ace0U);
  }

  u.raw = raw_sb.data ? raw_sb.data : xstrdup("");
  u.tmpl = tmpl_sb.data ? tmpl_sb.data : xstrdup("");
  if (!u.raw || !u.tmpl) {
    goto fail;
  }
  u.tmpl_hash = log_murmur3_32(u.tmpl, strlen(u.tmpl), 0x517cc1b7U);
  build_unit_vector(&tv, line_hashes, line_count, u.vec);
  if (line_hashes != stack_hashes) {
    free(line_hashes);
  }
  free(tv.hashes);
  free(tv.weights);

  if (unit_list_push(out, &u) != 0) {
    unit_free(&u);
    return -1;
  }
  return 0;

fail:
  if (line_hashes != stack_hashes) {
    free(line_hashes);
  }
  {
    int s;
    for (s = 0; s < u.slot_count && s < VUB_LOG_MAX_SLOTS; s++) {
      free(u.slots[s].value);
      free(u.slots[s].field);
    }
  }
  sb_free(&raw_sb);
  sb_free(&tmpl_sb);
  free(tv.hashes);
  free(tv.weights);
  return -1;
}

static int parse_stream_units(FILE *fp, const char *source, log_mode_t mode,
                              log_input_t input, unit_list_t *out) {
  baseline_probe_t probe = {0};
  if (input != LOG_INPUT_TEXT) {
    probe.len = fread(probe.bytes, 1, sizeof(probe.bytes), fp);
    if (ferror(fp)) {
      return -1;
    }
    baseline_kind_t kind = classify_baseline_header(&probe);
    if (kind == BASELINE_UNSUPPORTED) {
      report_unsupported_baseline(source);
      return -1;
    }
    if (kind == BASELINE_INDEX) {
      if (input == LOG_INPUT_BASELINE_BUILD) {
        fprintf(stderr,
                "vub_log: %s is a saved baseline index. Supply raw "
                "log input to build a baseline.\n",
                source);
      } else {
        fprintf(stderr, "vub_log: saved baseline %s requires a regular file\n",
                source);
      }
      return -1;
    }
  }
  char *buf = NULL;
  size_t cap = 0;
  size_t len = 0;
  char **blk = NULL;
  int blk_count = 0;
  int blk_cap = 0;
  int blk_start_line = 0;
  int blk_has_ts = 0;
  double blk_ts_sec = 0.0;
  int line_no = 0;
  int rc = 0;

  while ((rc = read_line_with_probe(fp, &buf, &cap, &len, &probe)) == 0) {
    line_no++;
    /* check blank line */
    size_t p = 0;
    while (p < len && (buf[p] == ' ' || buf[p] == '\t')) {
      p++;
    }
    if (p == len) {
      if (blk_count > 0) {
        if (flush_block(out, source, blk, blk_count, blk_start_line, blk_has_ts,
                        blk_ts_sec) != 0) {
          goto err;
        }
        int k;
        for (k = 0; k < blk_count; k++) {
          free(blk[k]);
        }
        blk_count = 0;
      }
      continue;
    }

    int has_ts = 0;
    double ts_sec = 0.0;
    (void)parse_leading_timestamp(buf, len, &has_ts, &ts_sec);

    int cont = 0;
    if (blk_count > 0) {
      cont = is_continuation_line(buf, len, has_ts, blk[blk_count - 1], mode);
    }

    if (!cont && blk_count > 0) {
      if (flush_block(out, source, blk, blk_count, blk_start_line, blk_has_ts,
                      blk_ts_sec) != 0) {
        goto err;
      }
      int k;
      for (k = 0; k < blk_count; k++) {
        free(blk[k]);
      }
      blk_count = 0;
    }

    char *copy = xstrdup(buf);
    if (!copy) {
      goto err;
    }
    if (blk_count == blk_cap) {
      int ncap = blk_cap ? blk_cap * 2 : VUB_LOG_MAX_BLOCK_LINES;
      char **nb = realloc(blk, (size_t)ncap * sizeof(*nb));
      if (!nb) {
        free(copy);
        goto err;
      }
      blk = nb;
      blk_cap = ncap;
    }
    if (blk_count == 0) {
      blk_start_line = line_no;
      blk_has_ts = has_ts;
      blk_ts_sec = ts_sec;
    }
    blk[blk_count++] = copy;

    if (mode == LOG_MODE_LINE) {
      if (flush_block(out, source, blk, blk_count, blk_start_line, blk_has_ts,
                      blk_ts_sec) != 0) {
        goto err;
      }
      free(blk[0]);
      blk_count = 0;
    }
  }

  if (rc == -2) {
    goto err;
  }

  if (blk_count > 0) {
    if (flush_block(out, source, blk, blk_count, blk_start_line, blk_has_ts,
                    blk_ts_sec) != 0) {
      goto err;
    }
    int k;
    for (k = 0; k < blk_count; k++) {
      free(blk[k]);
    }
  }
  free(blk);
  free(buf);
  return 0;

err: {
  int k;
  for (k = 0; k < blk_count; k++) {
    free(blk[k]);
  }
}
  free(blk);
  free(buf);
  return -1;
}

static int parse_log_units(const char *path, log_mode_t mode, log_input_t input,
                           unit_list_t *out) {
  if (!path || strcmp(path, "-") == 0) {
    return parse_stream_units(stdin, "<stdin>", mode, input, out);
  }
  FILE *fp = fopen(path, "rb");
  if (!fp) {
    fprintf(stderr, "vub_log: cannot open %s: %s\n", path, strerror(errno));
    return -1;
  }
  int rc = parse_stream_units(fp, path, mode, input, out);
  fclose(fp);
  return rc;
}

static int parse_file_units(const char *path, log_mode_t mode,
                            unit_list_t *out) {
  return parse_log_units(path, mode, LOG_INPUT_TEXT, out);
}

/* slot cardinality tracker */
static void slot_stats_add(slot_stats_t *st, const char *kind,
                           const char *field, const char *val) {
  if (st->total_seen == 0) {
    snprintf(st->kind, sizeof(st->kind), "%s", kind);
    free(st->field);
    st->field = (field && field[0]) ? xstrdup(field) : NULL;
  }
  st->total_seen++;
  int i;
  for (i = 0; i < st->unique_count; i++) {
    if (strcmp(st->uniques[i], val) == 0) {
      return;
    }
  }
  if (st->unique_count >= VUB_LOG_MAX_SLOT_VALS) {
    st->overflowed = 1;
    return;
  }
  if (st->unique_count >= st->unique_cap) {
    int ncap = st->unique_cap ? st->unique_cap * 2 : 8;
    char **nu = realloc(st->uniques, (size_t)ncap * sizeof(char *));
    if (!nu) {
      return;
    }
    st->uniques = nu;
    st->unique_cap = ncap;
  }
  char *cp = xstrdup(val);
  if (cp) {
    st->uniques[st->unique_count++] = cp;
  }
}

static void slot_stats_merge(slot_stats_t *dst, const slot_stats_t *src) {
  if (src->total_seen == 0) {
    return;
  }
  int prev_total = dst->total_seen;
  if (prev_total == 0 && src->unique_count == 0) {
    snprintf(dst->kind, sizeof(dst->kind), "%s", src->kind);
    free(dst->field);
    dst->field = (src->field && src->field[0]) ? xstrdup(src->field) : NULL;
  }
  int i;
  for (i = 0; i < src->unique_count; i++) {
    slot_stats_add(dst, src->kind, src->field, src->uniques[i]);
  }
  dst->total_seen = prev_total + src->total_seen;
  if (src->overflowed) {
    dst->overflowed = 1;
  }
}

static int slot_field_is_keyed(const char *f) {
  if (!f) {
    return 0;
  }
  size_t n = strlen(f);
  return n > 0 && (f[n - 1] == '=' || f[n - 1] == ':' || f[n - 1] == '_');
}

static int slot_field_base_eq(const char *a, const char *b) {
  if (!a || !b) {
    return 0;
  }
  size_t na = strlen(a);
  size_t nb = strlen(b);
  if (na > 0 && (a[na - 1] == '=' || a[na - 1] == ':')) {
    na--;
  }
  if (nb > 0 && (b[nb - 1] == '=' || b[nb - 1] == ':')) {
    nb--;
  }
  return na > 0 && na == nb && memcmp(a, b, na) == 0;
}

static void cluster_merge_slots(cluster_t *dst, const cluster_t *src) {
  int map[VUB_LOG_MAX_SLOTS];
  uint8_t used[VUB_LOG_MAX_SLOTS];
  memset(used, 0, sizeof(used));
  int s, k;
  for (s = 0; s < src->slot_count && s < VUB_LOG_MAX_SLOTS; s++) {
    map[s] = -1;
  }
  /* pass 1: align slots 1-to-1 by exact (kind, field) */
  for (s = 0; s < src->slot_count && s < VUB_LOG_MAX_SLOTS; s++) {
    if (!src->slots[s].field || !src->slots[s].field[0]) {
      continue;
    }
    int best = -1;
    int best_dist = INT32_MAX;
    for (k = 0; k < dst->slot_count && k < VUB_LOG_MAX_SLOTS; k++) {
      if (used[k] || strcmp(dst->slots[k].kind, src->slots[s].kind) != 0 ||
          !dst->slots[k].field ||
          strcmp(dst->slots[k].field, src->slots[s].field) != 0) {
        continue;
      }
      int dist = k > s ? (k - s) : (s - k);
      if (dist < best_dist) {
        best = k;
        best_dist = dist;
      }
    }
    if (best >= 0) {
      map[s] = best;
      used[best] = 1;
    }
  }
  /* pass 2: align by base field name (ignoring trailing '=' or ':') */
  for (s = 0; s < src->slot_count && s < VUB_LOG_MAX_SLOTS; s++) {
    if (map[s] >= 0 || !src->slots[s].field || !src->slots[s].field[0]) {
      continue;
    }
    int best = -1;
    int best_dist = INT32_MAX;
    for (k = 0; k < dst->slot_count && k < VUB_LOG_MAX_SLOTS; k++) {
      if (used[k] || strcmp(dst->slots[k].kind, src->slots[s].kind) != 0 ||
          !slot_field_base_eq(dst->slots[k].field, src->slots[s].field)) {
        continue;
      }
      int dist = k > s ? (k - s) : (s - k);
      if (dist < best_dist) {
        best = k;
        best_dist = dist;
      }
    }
    if (best >= 0) {
      map[s] = best;
      used[best] = 1;
    }
  }
  /* pass 3: align unkeyed slots 1-to-1 by kind, or append distinct slots */
  for (s = 0; s < src->slot_count && s < VUB_LOG_MAX_SLOTS; s++) {
    if (map[s] >= 0) {
      continue;
    }
    if (!slot_field_is_keyed(src->slots[s].field)) {
      if (s < dst->slot_count && !used[s] &&
          strcmp(dst->slots[s].kind, src->slots[s].kind) == 0 &&
          !slot_field_is_keyed(dst->slots[s].field)) {
        map[s] = s;
        used[s] = 1;
      } else {
        for (k = 0; k < dst->slot_count && k < VUB_LOG_MAX_SLOTS; k++) {
          if (!used[k] && strcmp(dst->slots[k].kind, src->slots[s].kind) == 0 &&
              !slot_field_is_keyed(dst->slots[k].field)) {
            map[s] = k;
            used[k] = 1;
            break;
          }
        }
      }
    }
    if (map[s] < 0 && dst->slot_count < VUB_LOG_MAX_SLOTS) {
      int target = dst->slot_count++;
      memset(&dst->slots[target], 0, sizeof(dst->slots[target]));
      map[s] = target;
      used[target] = 1;
    }
  }
  for (s = 0; s < src->slot_count && s < VUB_LOG_MAX_SLOTS; s++) {
    if (map[s] >= 0) {
      slot_stats_merge(&dst->slots[map[s]], &src->slots[s]);
    }
  }
}

static void slot_stats_free(slot_stats_t *st) {
  int i;
  for (i = 0; i < st->unique_count; i++) {
    free(st->uniques[i]);
  }
  free(st->uniques);
  free(st->field);
  st->uniques = NULL;
  st->field = NULL;
  st->unique_count = 0;
  st->unique_cap = 0;
}

static void cluster_free(cluster_t *c) {
  free(c->tmpl);
  free(c->sample_raw);
  free(c->first_source);
  int i;
  for (i = 0; i < c->slot_count; i++) {
    slot_stats_free(&c->slots[i]);
  }
}

static vub_ctx_t *create_log_ctx(int max_entries, int max_hash_freq) {
  vub_config_t cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.dimension = VUB_LOG_DIM;
  cfg.max_entries = max_entries > 64 ? max_entries : 64;
  cfg.metric = VUB_METRIC_COSINE;
  cfg.max_hash_frequency = max_hash_freq;
  cfg.hnsw_m = 16;
  cfg.hnsw_ef_construction = 100;
  cfg.hnsw_ef_search = 64;
  cfg.hnsw_delta_limit = 4096;
  return vub_init(&cfg);
}

static int query_log_ctx(vub_ctx_t *ctx, const float *vec, int top_k,
                         vub_query_result_t *results) {
  if (vub_count(ctx) <= 2048) {
    return vub_query_exact(ctx, vec, NULL, top_k, results);
  }
  return vub_query_hnsw(ctx, vec, NULL, top_k, results);
}

/* A prefix gives the empty normalized template a valid nonempty engine ID. */
static const char template_id_prefix[] = "log:";

static char *make_template_id(const char *tmpl) {
  size_t len = strlen(tmpl);
  if (len > SIZE_MAX - sizeof(template_id_prefix)) {
    return NULL;
  }
  char *id = malloc(len + sizeof(template_id_prefix));
  if (id) {
    memcpy(id, template_id_prefix, sizeof(template_id_prefix) - 1);
    memcpy(id + sizeof(template_id_prefix) - 1, tmpl, len + 1);
  }
  return id;
}

static const char *template_from_id(const char *id) {
  size_t prefix_len = sizeof(template_id_prefix) - 1;
  return id && strncmp(id, template_id_prefix, prefix_len) == 0
             ? id + prefix_len
             : NULL;
}

/* insert unique templates from a unit list into a vub_ctx_t */
static int insert_units_into_ctx(vub_ctx_t *ctx, const unit_list_t *units,
                                 int *inserted_out) {
  int inserted = 0;
  int i;
  /* The engine publishes batch changes only at the end. Track templates
   * already inserted in this batch independently of its read snapshot. */
  template_map_t pending;
  if (template_map_init(&pending, units->count) != 0) {
    return -1;
  }
  if (vub_begin_bulk_load(ctx) != 0) {
    template_map_free(&pending);
    return -1;
  }
  int failed = 0;
  for (i = 0; i < units->count; i++) {
    const log_unit_t *u = &units->items[i];
    if (template_map_get(&pending, u->tmpl_hash, u->tmpl) >= 0) {
      continue;
    }
    char *id = make_template_id(u->tmpl);
    if (!id) {
      failed = 1;
      break;
    }
    if (vub_find(ctx, id)) {
      free(id);
      continue;
    }
    vub_segment_t seg;
    memset(&seg, 0, sizeof(seg));
    seg.vector = (float *)u->vec;
    seg.start_line = u->start_line;
    seg.end_line = u->end_line;
    seg.start_time = (float)u->ts_sec;
    seg.end_time = (float)u->ts_sec;
    seg.boost = 1.0f;
    snprintf(seg.tag, sizeof(seg.tag), "log");

    int rc = vub_insert_segments(ctx, id, &seg, 1, NULL, 0);
    free(id);
    if (rc != 0 || template_map_put(&pending, u->tmpl_hash, u->tmpl, i) != 0) {
      failed = 1;
      break;
    }
    inserted++;
  }
  template_map_free(&pending);
  if (vub_end_bulk_load(ctx) != 0 || failed) {
    return -1;
  }
  if (inserted_out) {
    *inserted_out = inserted;
  }
  return 0;
}

static int compare_cluster_first(const void *a, const void *b) {
  const cluster_t *ca = *(const cluster_t *const *)a;
  const cluster_t *cb = *(const cluster_t *const *)b;
  return ca->first_ordinal - cb->first_ordinal;
}

static int compare_cluster_freq_desc(const void *a, const void *b) {
  const cluster_t *ca = *(const cluster_t *const *)a;
  const cluster_t *cb = *(const cluster_t *const *)b;
  if (ca->count != cb->count) {
    return cb->count - ca->count;
  }
  return ca->first_ordinal - cb->first_ordinal;
}

static int compare_cluster_rare_asc(const void *a, const void *b) {
  const cluster_t *ca = *(const cluster_t *const *)a;
  const cluster_t *cb = *(const cluster_t *const *)b;
  if (ca->count != cb->count) {
    return ca->count - cb->count;
  }
  return ca->first_ordinal - cb->first_ordinal;
}

/* print compact single-line preview of a potentially multi-line string */
static void print_indented_template(const char *tmpl) {
  const char *p = tmpl;
  int line = 0;
  while (*p) {
    const char *nl = strchr(p, '\n');
    if (line > 0) {
      fputs("        ", stdout);
    }
    if (nl) {
      fwrite(p, 1, (size_t)(nl - p), stdout);
      putchar('\n');
      p = nl + 1;
    } else {
      fputs(p, stdout);
      putchar('\n');
      break;
    }
    line++;
    if (line >= 6) {
      fputs("        ...\n", stdout);
      break;
    }
  }
}

static void print_slot_summary_text(const cluster_t *c) {
  int shown = 0;
  int i;
  for (i = 0; i < c->slot_count; i++) {
    const slot_stats_t *st = &c->slots[i];
    if (st->unique_count <= 0) {
      continue;
    }
    if (shown == 0) {
      fputs("        vars: ", stdout);
    } else {
      fputs(", ", stdout);
    }
    printf("%s (%d%s unique", st->kind, st->unique_count,
           st->overflowed ? "+" : "");
    if (st->unique_count == 1) {
      printf(": %.*s)", VUB_LOG_MAX_SAMPLE_LEN - 1, st->uniques[0]);
    } else {
      printf(": %.*s, %.*s%s)", VUB_LOG_MAX_SAMPLE_LEN - 1, st->uniques[0],
             VUB_LOG_MAX_SAMPLE_LEN - 1, st->uniques[1],
             st->unique_count > 2 ? ", ..." : "");
    }
    shown++;
    if (shown >= 5) {
      break;
    }
  }
  if (shown > 0) {
    putchar('\n');
  }
}

/* command: cluster */
static int cmd_cluster(const cli_opts_t *opts, char **files, int file_count) {
  unit_list_t units;
  memset(&units, 0, sizeof(units));
  int i;
  if (file_count == 0) {
    if (parse_file_units("-", opts->mode, &units) != 0) {
      unit_list_free(&units);
      return 1;
    }
  } else {
    for (i = 0; i < file_count; i++) {
      if (parse_file_units(files[i], opts->mode, &units) != 0) {
        unit_list_free(&units);
        return 1;
      }
    }
  }

  /* stage 1: exact template bucketing */
  template_map_t map;
  if (template_map_init(&map, units.count > 64 ? units.count : 64) != 0) {
    unit_list_free(&units);
    return 1;
  }
  cluster_t *clusters = NULL;
  int ccount = 0;
  int ccap = 0;

  for (i = 0; i < units.count; i++) {
    const log_unit_t *u = &units.items[i];
    int idx = template_map_get(&map, u->tmpl_hash, u->tmpl);
    if (idx < 0) {
      if (ccount >= ccap) {
        int ncap = ccap ? ccap * 2 : 128;
        cluster_t *nc = realloc(clusters, (size_t)ncap * sizeof(cluster_t));
        if (!nc) {
          goto fail;
        }
        clusters = nc;
        ccap = ncap;
      }
      idx = ccount++;
      cluster_t *c = &clusters[idx];
      memset(c, 0, sizeof(*c));
      c->tmpl_hash = u->tmpl_hash;
      c->tmpl = xstrdup(u->tmpl);
      c->sample_raw = xstrdup(u->raw);
      c->first_source = xstrdup(u->source);
      c->first_start_line = u->start_line;
      c->first_end_line = u->end_line;
      c->first_ordinal = i;
      c->merged_into = -1;
      c->variant_count = 1;
      c->slot_count = u->slot_count;
      memcpy(c->vec, u->vec, sizeof(c->vec));
      if (!c->tmpl || !c->sample_raw || !c->first_source) {
        goto fail;
      }
      if (template_map_put(&map, u->tmpl_hash, u->tmpl, idx) != 0) {
        goto fail;
      }
    }
    cluster_t *c = &clusters[idx];
    c->count++;
    int s;
    int slim = u->slot_count < c->slot_count ? u->slot_count : c->slot_count;
    for (s = 0; s < slim; s++) {
      slot_stats_add(&c->slots[s], u->slots[s].kind, u->slots[s].field,
                     u->slots[s].value);
    }
  }
  template_map_free(&map);

  /* stage 2: merge near-duplicate templates via vub cosine search */
  if (ccount > 1 && opts->threshold < 0.9999f) {
    /* process largest clusters first so dominant template becomes canonical */
    cluster_t **order = malloc((size_t)ccount * sizeof(cluster_t *));
    int *orig_idx = malloc((size_t)ccount * sizeof(int));
    if (!order || !orig_idx) {
      free(order);
      free(orig_idx);
      goto fail;
    }
    for (i = 0; i < ccount; i++) {
      order[i] = &clusters[i];
    }
    qsort(order, (size_t)ccount, sizeof(cluster_t *),
          compare_cluster_freq_desc);
    for (i = 0; i < ccount; i++) {
      orig_idx[i] = (int)(order[i] - clusters);
    }
    free(order);

    vub_ctx_t *ctx = create_log_ctx(ccount + 16, 0);
    if (!ctx) {
      free(orig_idx);
      goto fail;
    }
    for (i = 0; i < ccount; i++) {
      int ci = orig_idx[i];
      cluster_t *c = &clusters[ci];
      int merged = 0;
      if (vub_count(ctx) > 0) {
        vub_query_result_t res;
        int n = query_log_ctx(ctx, c->vec, 1, &res);
        if (n > 0) {
          if (res.score >= opts->threshold && res.id) {
            int parent = (int)strtol(res.id + 2, NULL, 10);
            if (parent >= 0 && parent < ccount && parent != ci) {
              clusters[parent].count += c->count;
              clusters[parent].variant_count++;
              cluster_merge_slots(&clusters[parent], c);
              if (c->first_ordinal < clusters[parent].first_ordinal) {
                clusters[parent].first_ordinal = c->first_ordinal;
                clusters[parent].first_start_line = c->first_start_line;
                clusters[parent].first_end_line = c->first_end_line;
                char *source = clusters[parent].first_source;
                clusters[parent].first_source = c->first_source;
                c->first_source = source;
                char *sample = clusters[parent].sample_raw;
                clusters[parent].sample_raw = c->sample_raw;
                c->sample_raw = sample;
              }
              c->merged_into = parent;
              merged = 1;
            }
          }
          vub_query_result_free(&res);
        }
      }
      if (!merged) {
        char id[32];
        snprintf(id, sizeof(id), "c_%d", ci);
        vub_segment_t seg;
        memset(&seg, 0, sizeof(seg));
        seg.vector = c->vec;
        seg.boost = 1.0f;
        snprintf(seg.tag, sizeof(seg.tag), "cl");
        (void)vub_insert_segments(ctx, id, &seg, 1, NULL, 0);
      }
    }
    vub_destroy(ctx);
    free(orig_idx);
  }

  /* collect active clusters meeting min_count */
  cluster_t **active =
      malloc((size_t)(ccount > 0 ? ccount : 1) * sizeof(cluster_t *));
  if (!active) {
    goto fail;
  }
  int acount = 0;
  for (i = 0; i < ccount; i++) {
    if (clusters[i].merged_into < 0 && clusters[i].count >= opts->min_count) {
      active[acount++] = &clusters[i];
    }
  }
  if (acount > 1) {
    if (opts->sort_mode == SORT_FREQ) {
      qsort(active, (size_t)acount, sizeof(cluster_t *),
            compare_cluster_freq_desc);
    } else if (opts->sort_mode == SORT_RARE) {
      qsort(active, (size_t)acount, sizeof(cluster_t *),
            compare_cluster_rare_asc);
    } else {
      qsort(active, (size_t)acount, sizeof(cluster_t *), compare_cluster_first);
    }
  }

  int limit = (opts->top_k > 0 && opts->top_k < acount) ? opts->top_k : acount;
  if (opts->json) {
    printf("{\"command\":\"cluster\",\"total_units\":%d,\"unique_clusters\":%d,"
           "\"clusters\":[",
           units.count, acount);
    for (i = 0; i < limit; i++) {
      const cluster_t *c = active[i];
      double pct = units.count > 0
                       ? (100.0 * (double)c->count / (double)units.count)
                       : 0.0;
      if (i > 0) {
        putchar(',');
      }
      printf("{\"rank\":%d,\"count\":%d,\"percent\":%.2f,\"variants\":%d,"
             "\"source\":",
             i + 1, c->count, pct, c->variant_count);
      print_json_str(c->first_source);
      printf(",\"start_line\":%d,\"end_line\":%d,\"template\":",
             c->first_start_line, c->first_end_line);
      print_json_str(c->tmpl);
      fputs(",\"sample\":", stdout);
      print_json_str(c->sample_raw);
      fputs(",\"vars\":[", stdout);
      int s, first_s = 1;
      for (s = 0; s < c->slot_count; s++) {
        const slot_stats_t *st = &c->slots[s];
        if (st->unique_count <= 0) {
          continue;
        }
        if (!first_s) {
          putchar(',');
        }
        first_s = 0;
        fputs("{\"kind\":", stdout);
        print_json_str(st->kind);
        printf(",\"unique\":%d,\"overflow\":%s,\"samples\":[", st->unique_count,
               st->overflowed ? "true" : "false");
        int u_i;
        int lim_u = st->unique_count < 4 ? st->unique_count : 4;
        for (u_i = 0; u_i < lim_u; u_i++) {
          if (u_i > 0) {
            putchar(',');
          }
          char sample[VUB_LOG_MAX_SAMPLE_LEN];
          const char *value = st->uniques[u_i];
          size_t len = strnlen(value, sizeof(sample) - 1);
          while (len > 0 && ((unsigned char)value[len] & 0xc0) == 0x80) {
            len--;
          }
          memcpy(sample, value, len);
          sample[len] = '\0';
          print_json_str(sample);
        }
        fputs("]}", stdout);
      }
      fputs("]}", stdout);
    }
    puts("]}");
  } else {
    printf("clustered %d units into %d structural templates (showing %d)\n",
           units.count, acount, limit);
    for (i = 0; i < limit; i++) {
      const cluster_t *c = active[i];
      double pct = units.count > 0
                       ? (100.0 * (double)c->count / (double)units.count)
                       : 0.0;
      printf("[%d] %dx (%.1f%%", i + 1, c->count, pct);
      if (c->variant_count > 1) {
        printf(", %d variants", c->variant_count);
      }
      printf(") %s:%d", c->first_source, c->first_start_line);
      if (c->first_end_line > c->first_start_line) {
        printf("-%d", c->first_end_line);
      }
      fputs("\n        ", stdout);
      print_indented_template(c->tmpl);
      print_slot_summary_text(c);
    }
  }

  free(active);
  for (i = 0; i < ccount; i++) {
    cluster_free(&clusters[i]);
  }
  free(clusters);
  unit_list_free(&units);
  return 0;

fail:
  template_map_free(&map);
  for (i = 0; i < ccount; i++) {
    cluster_free(&clusters[i]);
  }
  free(clusters);
  unit_list_free(&units);
  return 1;
}

/* command: baseline -o <out.vub> [files...] */
static int cmd_baseline(const cli_opts_t *opts, char **files, int file_count) {
  if (!opts->output_path || opts->output_path[0] == '\0') {
    fprintf(stderr, "vub_log: baseline requires -o <out.vub>\n");
    return 1;
  }
  unit_list_t units;
  memset(&units, 0, sizeof(units));
  int i;
  if (file_count == 0) {
    if (parse_log_units("-", opts->mode, LOG_INPUT_BASELINE_BUILD, &units) !=
        0) {
      unit_list_free(&units);
      return 1;
    }
  } else {
    for (i = 0; i < file_count; i++) {
      if (parse_log_units(files[i], opts->mode, LOG_INPUT_BASELINE_BUILD,
                          &units) != 0) {
        unit_list_free(&units);
        return 1;
      }
    }
  }

  vub_ctx_t *ctx = create_log_ctx(units.count + 64, 0);
  if (!ctx) {
    unit_list_free(&units);
    return 1;
  }
  int inserted = 0;
  if (insert_units_into_ctx(ctx, &units, &inserted) != 0) {
    fprintf(stderr, "vub_log: failed to build baseline index\n");
    vub_destroy(ctx);
    unit_list_free(&units);
    return 1;
  }
  if (vub_save(ctx, opts->output_path) != 0) {
    fprintf(stderr, "vub_log: failed to save baseline to %s\n",
            opts->output_path);
    vub_destroy(ctx);
    unit_list_free(&units);
    return 1;
  }

  if (opts->json) {
    printf("{\"command\":\"baseline\",\"output\":");
    print_json_str(opts->output_path);
    printf(",\"total_units\":%d,\"unique_templates\":%d}\n", units.count,
           inserted);
  } else {
    printf("saved baseline %s (%d unique templates from %d units)\n",
           opts->output_path, inserted, units.count);
  }

  vub_destroy(ctx);
  unit_list_free(&units);
  return 0;
}

static baseline_kind_t detect_baseline_kind(const char *path) {
  struct stat st;
  if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) {
    return BASELINE_TEXT;
  }
  int fd = open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
  if (fd < 0) {
    return BASELINE_TEXT;
  }
  baseline_probe_t probe = {0};
  if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
    while (probe.len < sizeof(probe.bytes)) {
      ssize_t n =
          read(fd, probe.bytes + probe.len, sizeof(probe.bytes) - probe.len);
      if (n > 0) {
        probe.len += (size_t)n;
      } else if (n == 0 || errno != EINTR) {
        break;
      }
    }
  }
  close(fd);
  return classify_baseline_header(&probe);
}

static int merge_vub_baseline(vub_ctx_t *dst, const char *path) {
  int first = vub_count(dst) == 0;
  vub_ctx_t *src = first ? dst : create_log_ctx(VUB_LOG_MAX_ENTRIES, 0);
  if (!src) {
    return -1;
  }
  if (vub_load(src, path) != 0) {
    fprintf(stderr, "vub_log: failed to load baseline index %s\n", path);
    if (!first) {
      vub_destroy(src);
    }
    return -1;
  }
  int nentries = vub_count(src);
  if (nentries == 0) {
    if (!first) {
      vub_destroy(src);
    }
    return 0;
  }
  float probe[VUB_LOG_DIM];
  memset(probe, 0, sizeof(probe));
  vub_query_result_t *res = calloc((size_t)nentries, sizeof(*res));
  if (!res) {
    if (!first) {
      vub_destroy(src);
    }
    return -1;
  }
  int found = vub_query_exact(src, probe, NULL, nentries, res);
  if (found < nentries) {
    fprintf(stderr, "vub_log: incomplete baseline read from %s (%d/%d)\n", path,
            found > 0 ? found : 0, nentries);
    vub_query_results_free(res, found > 0 ? found : 0);
    free(res);
    if (!first) {
      vub_destroy(src);
    }
    return -1;
  }
  int rc = 0;
  int k;
  for (k = 0; k < found; k++) {
    if (!res[k].id) {
      rc = -1;
      break;
    }
    vub_entry_t *ent = vub_find(src, res[k].id);
    if (!ent || ent->segment_count <= 0 || !template_from_id(ent->id)) {
      fprintf(stderr, "vub_log: incomplete baseline entry in %s\n", path);
      rc = -1;
      break;
    }
    if (first || vub_find(dst, ent->id)) {
      continue;
    }
    if (vub_count(dst) >= VUB_LOG_MAX_ENTRIES) {
      fprintf(stderr,
              "vub_log: baseline capacity (%d) exceeded while merging %s\n",
              VUB_LOG_MAX_ENTRIES, path);
      rc = -1;
      break;
    }
    if (vub_insert_segments(dst, ent->id, ent->segments, ent->segment_count,
                            NULL, 0) < 0) {
      fprintf(stderr, "vub_log: failed to merge baseline index %s\n", path);
      rc = -1;
      break;
    }
  }
  vub_query_results_free(res, found > 0 ? found : 0);
  free(res);
  if (!first) {
    vub_destroy(src);
  }
  return rc;
}

/* load baseline from saved .vub file(s) or raw healthy log file(s) */
static vub_ctx_t *load_baseline_ctx(const cli_opts_t *opts,
                                    int *loaded_templates) {
  vub_ctx_t *ctx = create_log_ctx(VUB_LOG_MAX_ENTRIES, 0);
  if (!ctx) {
    return NULL;
  }
  int i;
  for (i = 0; i < opts->baseline_count; i++) {
    const char *path = opts->baselines[i];
    baseline_kind_t kind =
        strcmp(path, "-") == 0 ? BASELINE_TEXT : detect_baseline_kind(path);
    if (kind == BASELINE_UNSUPPORTED) {
      report_unsupported_baseline(path);
      vub_destroy(ctx);
      return NULL;
    }
    if (kind == BASELINE_INDEX) {
      if (merge_vub_baseline(ctx, path) != 0) {
        vub_destroy(ctx);
        return NULL;
      }
      continue;
    }
    unit_list_t bu;
    memset(&bu, 0, sizeof(bu));
    if (parse_log_units(path, opts->mode, LOG_INPUT_BASELINE_STREAM, &bu) !=
        0) {
      unit_list_free(&bu);
      vub_destroy(ctx);
      return NULL;
    }
    int ins = 0;
    if (insert_units_into_ctx(ctx, &bu, &ins) != 0) {
      unit_list_free(&bu);
      vub_destroy(ctx);
      return NULL;
    }
    unit_list_free(&bu);
  }
  if (loaded_templates) {
    *loaded_templates = vub_count(ctx);
  }
  return ctx;
}

typedef struct {
  uint32_t tmpl_hash;
  char *tmpl;
  char *sample_raw;
  char *first_source;
  int first_start_line;
  int first_end_line;
  int count;
  float closest_score;
  char *closest_tmpl;
} novel_group_t;

static int compare_novel_score_asc(const void *a, const void *b) {
  const novel_group_t *na = (const novel_group_t *)a;
  const novel_group_t *nb = (const novel_group_t *)b;
  if (na->closest_score < nb->closest_score) {
    return -1;
  }
  if (na->closest_score > nb->closest_score) {
    return 1;
  }
  return nb->count - na->count;
}

/* command: novel --baseline <path> [files...] */
static int cmd_novel(const cli_opts_t *opts, char **files, int file_count) {
  if (opts->baseline_count == 0) {
    fprintf(stderr, "vub_log: novel requires --baseline <file.log|base.vub>\n");
    return 1;
  }
  int base_templates = 0;
  vub_ctx_t *base = load_baseline_ctx(opts, &base_templates);
  if (!base) {
    return 1;
  }

  unit_list_t units;
  memset(&units, 0, sizeof(units));
  int i;
  if (file_count == 0) {
    if (parse_file_units("-", opts->mode, &units) != 0) {
      vub_destroy(base);
      unit_list_free(&units);
      return 1;
    }
  } else {
    for (i = 0; i < file_count; i++) {
      if (parse_file_units(files[i], opts->mode, &units) != 0) {
        vub_destroy(base);
        unit_list_free(&units);
        return 1;
      }
    }
  }

  template_map_t novel_map;
  if (template_map_init(&novel_map, 128) != 0) {
    vub_destroy(base);
    unit_list_free(&units);
    return 1;
  }
  novel_group_t *groups = NULL;
  int gcount = 0;
  int gcap = 0;
  int novel_total = 0;
  int failed = 0;

  for (i = 0; i < units.count; i++) {
    const log_unit_t *u = &units.items[i];
    char *id = make_template_id(u->tmpl);
    if (!id) {
      failed = 1;
      break;
    }
    int known = vub_find(base, id) != NULL;
    free(id);
    if (known) {
      continue;
    }

    float best_score = 0.0f;
    char *closest_tmpl = NULL;
    if (vub_count(base) > 0) {
      vub_query_result_t res;
      int n = query_log_ctx(base, u->vec, 1, &res);
      if (n > 0) {
        best_score = res.score;
        const char *tmpl = template_from_id(res.id);
        if (tmpl) {
          closest_tmpl = xstrdup(tmpl);
        }
        vub_query_result_free(&res);
      }
    }
    if (best_score >= opts->threshold) {
      free(closest_tmpl);
      continue;
    }

    novel_total++;
    if (opts->raw_out && !opts->json) {
      printf("%s:%d: %s\n", u->source, u->start_line, u->raw);
      free(closest_tmpl);
      continue;
    }

    int idx = template_map_get(&novel_map, u->tmpl_hash, u->tmpl);
    if (idx < 0) {
      if (gcount >= gcap) {
        int ncap = gcap ? gcap * 2 : 64;
        novel_group_t *ng =
            realloc(groups, (size_t)ncap * sizeof(novel_group_t));
        if (!ng) {
          free(closest_tmpl);
          break;
        }
        groups = ng;
        gcap = ncap;
      }
      idx = gcount++;
      novel_group_t *g = &groups[idx];
      memset(g, 0, sizeof(*g));
      g->tmpl_hash = u->tmpl_hash;
      g->tmpl = xstrdup(u->tmpl);
      g->sample_raw = xstrdup(u->raw);
      g->first_source = xstrdup(u->source);
      g->first_start_line = u->start_line;
      g->first_end_line = u->end_line;
      g->closest_score = best_score;
      g->closest_tmpl = closest_tmpl;
      template_map_put(&novel_map, u->tmpl_hash, u->tmpl, idx);
    } else {
      free(closest_tmpl);
    }
    groups[idx].count++;
  }

  if (!failed && (!opts->raw_out || opts->json)) {
    if (gcount > 1) {
      qsort(groups, (size_t)gcount, sizeof(novel_group_t),
            compare_novel_score_asc);
    }
    int limit =
        (opts->top_k > 0 && opts->top_k < gcount) ? opts->top_k : gcount;
    if (opts->json) {
      printf("{\"command\":\"novel\",\"baseline_templates\":%d,"
             "\"scanned_units\":%d,\"novel_units\":%d,\"unique_novel\":%d,"
             "\"threshold\":%.3f,\"findings\":[",
             base_templates, units.count, novel_total, gcount,
             (double)opts->threshold);
      for (i = 0; i < limit; i++) {
        const novel_group_t *g = &groups[i];
        if (i > 0) {
          putchar(',');
        }
        printf("{\"count\":%d,\"closest_score\":%.4f,\"source\":", g->count,
               (double)g->closest_score);
        print_json_str(g->first_source);
        printf(",\"start_line\":%d,\"end_line\":%d,\"template\":",
               g->first_start_line, g->first_end_line);
        print_json_str(g->tmpl);
        fputs(",\"sample\":", stdout);
        print_json_str(g->sample_raw);
        if (g->closest_tmpl) {
          fputs(",\"closest_baseline\":", stdout);
          print_json_str(g->closest_tmpl);
        }
        putchar('}');
      }
      puts("]}");
    } else {
      printf("novel: %d unseen units (%d unique) out of %d scanned "
             "(baseline: %d templates, threshold: %.2f)\n",
             novel_total, gcount, units.count, base_templates,
             (double)opts->threshold);
      for (i = 0; i < limit; i++) {
        const novel_group_t *g = &groups[i];
        printf("[%d] %dx  closest=%.3f  %s:%d", i + 1, g->count,
               (double)g->closest_score, g->first_source, g->first_start_line);
        if (g->first_end_line > g->first_start_line) {
          printf("-%d", g->first_end_line);
        }
        fputs("\n        ", stdout);
        print_indented_template(g->tmpl);
      }
    }
  }

  int exit_code = 0;
  if (failed) {
    fprintf(stderr, "vub_log: unable to construct a template ID\n");
    exit_code = 1;
  } else if (opts->fail_on_novel && novel_total > 0) {
    exit_code = 2;
  }

  for (i = 0; i < gcount; i++) {
    free(groups[i].tmpl);
    free(groups[i].sample_raw);
    free(groups[i].first_source);
    free(groups[i].closest_tmpl);
  }
  free(groups);
  template_map_free(&novel_map);
  vub_destroy(base);
  unit_list_free(&units);
  return exit_code;
}

typedef struct {
  int unit_idx;
  float score;
} match_hit_t;

/* read an entire query snippet as one unified unit */
static int parse_snippet_single_unit(const char *path, unit_list_t *out) {
  FILE *fp = NULL;
  int close_fp = 0;
  const char *source = "<stdin>";
  if (!path || strcmp(path, "-") == 0) {
    fp = stdin;
  } else {
    fp = fopen(path, "rb");
    if (!fp) {
      fprintf(stderr, "vub_log: cannot open %s: %s\n", path, strerror(errno));
      return -1;
    }
    close_fp = 1;
    source = path;
  }
  char *buf = NULL;
  size_t cap = 0, len = 0;
  char **lines = NULL;
  int count = 0, lcap = 0;
  int line_no = 0, first_line = 0;
  int has_ts = 0;
  double ts_sec = 0.0;
  int rc = 0;
  while ((rc = read_line_alloc(fp, &buf, &cap, &len)) == 0) {
    line_no++;
    size_t p = 0;
    while (p < len && (buf[p] == ' ' || buf[p] == '\t')) {
      p++;
    }
    if (p == len) {
      continue;
    }
    if (count == lcap) {
      int ncap = lcap ? lcap * 2 : 32;
      char **nl = realloc(lines, (size_t)ncap * sizeof(*nl));
      if (!nl) {
        rc = -2;
        break;
      }
      lines = nl;
      lcap = ncap;
    }
    if (count == 0) {
      first_line = line_no;
      (void)parse_leading_timestamp(buf, len, &has_ts, &ts_sec);
    }
    lines[count] = xstrdup(buf);
    if (!lines[count]) {
      rc = -2;
      break;
    }
    count++;
  }
  free(buf);
  if (close_fp) {
    fclose(fp);
  }
  int ret = -1;
  if (rc != -2 && count > 0) {
    ret = flush_block(out, source, lines, count, first_line, has_ts, ts_sec);
  }
  int i;
  for (i = 0; i < count; i++) {
    free(lines[i]);
  }
  free(lines);
  return ret;
}

/* command: match <snippet_file|-> <corpus_files...> */
static int cmd_match(const cli_opts_t *opts, char **args, int argc) {
  if (argc < 2) {
    fprintf(stderr, "vub_log: match requires <snippet|-> <corpus...>\n");
    return 1;
  }
  /* parse entire query snippet as one unified unit */
  unit_list_t q_units;
  memset(&q_units, 0, sizeof(q_units));
  if (parse_snippet_single_unit(args[0], &q_units) != 0 || q_units.count == 0) {
    fprintf(stderr, "vub_log: failed to read query snippet from %s\n", args[0]);
    unit_list_free(&q_units);
    return 1;
  }

  unit_list_t corpus;
  memset(&corpus, 0, sizeof(corpus));
  int i;
  for (i = 1; i < argc; i++) {
    if (parse_file_units(args[i], opts->mode, &corpus) != 0) {
      unit_list_free(&q_units);
      unit_list_free(&corpus);
      return 1;
    }
  }

  vub_ctx_t *ctx = create_log_ctx(corpus.count + 64, 0);
  if (!ctx) {
    unit_list_free(&q_units);
    unit_list_free(&corpus);
    return 1;
  }
  if (vub_begin_bulk_load(ctx) != 0) {
    vub_destroy(ctx);
    unit_list_free(&q_units);
    unit_list_free(&corpus);
    return 1;
  }
  for (i = 0; i < corpus.count; i++) {
    char id[32];
    snprintf(id, sizeof(id), "u_%d", i);
    vub_segment_t seg;
    memset(&seg, 0, sizeof(seg));
    seg.vector = corpus.items[i].vec;
    seg.start_line = corpus.items[i].start_line;
    seg.end_line = corpus.items[i].end_line;
    seg.boost = 1.0f;
    snprintf(seg.tag, sizeof(seg.tag), "doc");
    (void)vub_insert_segments(ctx, id, &seg, 1, NULL, 0);
  }
  if (vub_end_bulk_load(ctx) != 0) {
    vub_destroy(ctx);
    unit_list_free(&q_units);
    unit_list_free(&corpus);
    return 1;
  }

  int k = opts->top_k > 0 ? opts->top_k : VUB_LOG_DEFAULT_TOP_K;
  vub_query_result_t *res = calloc((size_t)k, sizeof(vub_query_result_t));
  if (!res) {
    vub_destroy(ctx);
    unit_list_free(&q_units);
    unit_list_free(&corpus);
    return 1;
  }

  int n = query_log_ctx(ctx, q_units.items[0].vec, k, res);
  if (n < 0) {
    n = 0;
  }

  int shown = 0;
  int fail_hit = 0;
  if (opts->json) {
    fputs("{\"command\":\"match\",\"query_template\":", stdout);
    print_json_str(q_units.items[0].tmpl);
    printf(",\"corpus_units\":%d,\"matches\":[", corpus.count);
    for (i = 0; i < n; i++) {
      if (res[i].score < opts->threshold) {
        continue;
      }
      int uidx = (int)strtol(res[i].id + 2, NULL, 10);
      if (uidx < 0 || uidx >= corpus.count) {
        continue;
      }
      const log_unit_t *u = &corpus.items[uidx];
      if (opts->has_fail_score && res[i].score >= opts->fail_score) {
        fail_hit = 1;
      }
      if (shown > 0) {
        putchar(',');
      }
      shown++;
      printf("{\"rank\":%d,\"score\":%.4f,\"source\":", shown,
             (double)res[i].score);
      print_json_str(u->source);
      printf(",\"start_line\":%d,\"end_line\":%d,\"template\":", u->start_line,
             u->end_line);
      print_json_str(u->tmpl);
      fputs(",\"raw\":", stdout);
      print_json_str(u->raw);
      putchar('}');
    }
    puts("]}");
  } else {
    printf("match: searched %d corpus units (threshold=%.2f)\n", corpus.count,
           (double)opts->threshold);
    for (i = 0; i < n; i++) {
      if (res[i].score < opts->threshold) {
        continue;
      }
      int uidx = (int)strtol(res[i].id + 2, NULL, 10);
      if (uidx < 0 || uidx >= corpus.count) {
        continue;
      }
      const log_unit_t *u = &corpus.items[uidx];
      if (opts->has_fail_score && res[i].score >= opts->fail_score) {
        fail_hit = 1;
      }
      shown++;
      printf("[%d] score=%.3f  %s:%d", shown, (double)res[i].score, u->source,
             u->start_line);
      if (u->end_line > u->start_line) {
        printf("-%d", u->end_line);
      }
      fputs("\n        ", stdout);
      print_indented_template(u->tmpl);
    }
    if (shown == 0) {
      puts("no matches above threshold");
    }
  }

  vub_query_results_free(res, n);
  free(res);
  vub_destroy(ctx);
  unit_list_free(&q_units);
  unit_list_free(&corpus);
  return fail_hit ? 2 : 0;
}

/* sequence file parsing for trace */
static void seq_file_free(seq_file_t *sf) {
  int i;
  for (i = 0; i < sf->count; i++) {
    free(sf->raw_lines[i]);
    free(sf->tmpl_lines[i]);
  }
  free(sf->source);
  free(sf->line_nums);
  free(sf->ts_secs);
  free(sf->has_ts);
  free(sf->hashes);
  free(sf->raw_lines);
  free(sf->tmpl_lines);
  memset(sf, 0, sizeof(*sf));
}

static int parse_seq_file(const char *path, seq_file_t *sf) {
  memset(sf, 0, sizeof(*sf));
  FILE *fp = NULL;
  int close_fp = 0;
  if (!path || strcmp(path, "-") == 0) {
    fp = stdin;
    sf->source = xstrdup("<stdin>");
  } else {
    fp = fopen(path, "rb");
    if (!fp) {
      fprintf(stderr, "vub_log: cannot open %s: %s\n", path, strerror(errno));
      return -1;
    }
    close_fp = 1;
    sf->source = xstrdup(path);
  }
  if (!sf->source) {
    if (close_fp) {
      fclose(fp);
    }
    return -1;
  }

  char *buf = NULL;
  size_t cap = 0;
  size_t len = 0;
  int line_no = 0;
  int rc = 0;

  while ((rc = read_line_alloc(fp, &buf, &cap, &len)) == 0) {
    line_no++;
    size_t p = 0;
    while (p < len && (buf[p] == ' ' || buf[p] == '\t')) {
      p++;
    }
    if (p == len) {
      continue;
    }
    int hts = 0;
    double sec = 0.0;
    size_t off = parse_leading_timestamp(buf, len, &hts, &sec);
    while (off < len && (buf[off] == ' ' || buf[off] == '\t')) {
      off++;
    }
    strbuf_t tsb;
    sb_init(&tsb);
    tok_vec_t tv;
    memset(&tv, 0, sizeof(tv));
    if (normalize_line_body(buf + off, len - off, &tsb, &tv, NULL, NULL) != 0) {
      sb_free(&tsb);
      free(tv.hashes);
      free(tv.weights);
      goto fail;
    }
    free(tv.hashes);
    free(tv.weights);

    if (sf->count >= sf->cap) {
      int ncap = sf->cap ? sf->cap * 2 : 256;
      int *nln = realloc(sf->line_nums, (size_t)ncap * sizeof(int));
      double *nts = realloc(sf->ts_secs, (size_t)ncap * sizeof(double));
      int *nht = realloc(sf->has_ts, (size_t)ncap * sizeof(int));
      uint32_t *nh = realloc(sf->hashes, (size_t)ncap * sizeof(uint32_t));
      char **nr = realloc(sf->raw_lines, (size_t)ncap * sizeof(char *));
      char **nt = realloc(sf->tmpl_lines, (size_t)ncap * sizeof(char *));
      if (!nln || !nts || !nht || !nh || !nr || !nt) {
        free(nln ? nln : sf->line_nums);
        free(nts ? nts : sf->ts_secs);
        free(nht ? nht : sf->has_ts);
        free(nh ? nh : sf->hashes);
        free(nr ? nr : sf->raw_lines);
        free(nt ? nt : sf->tmpl_lines);
        sf->line_nums = NULL;
        sf->ts_secs = NULL;
        sf->has_ts = NULL;
        sf->hashes = NULL;
        sf->raw_lines = NULL;
        sf->tmpl_lines = NULL;
        sb_free(&tsb);
        goto fail;
      }
      sf->line_nums = nln;
      sf->ts_secs = nts;
      sf->has_ts = nht;
      sf->hashes = nh;
      sf->raw_lines = nr;
      sf->tmpl_lines = nt;
      sf->cap = ncap;
    }
    int idx = sf->count;
    sf->line_nums[idx] = line_no;
    sf->ts_secs[idx] = sec;
    sf->has_ts[idx] = hts;
    sf->tmpl_lines[idx] = tsb.data ? tsb.data : xstrdup("");
    sf->raw_lines[idx] = xstrdup(buf);
    if (!sf->tmpl_lines[idx] || !sf->raw_lines[idx]) {
      goto fail;
    }
    sf->hashes[idx] = log_murmur3_32(sf->tmpl_lines[idx],
                                     strlen(sf->tmpl_lines[idx]), 0x517cc1b7U);
    sf->count++;
  }

  free(buf);
  if (close_fp) {
    fclose(fp);
  }
  if (rc == -2) {
    seq_file_free(sf);
    return -1;
  }
  return 0;

fail:
  free(buf);
  if (close_fp) {
    fclose(fp);
  }
  seq_file_free(sf);
  return -1;
}

typedef struct {
  int file_idx;
  int start_line;
  int end_line;
  int matched_events;
  int total_events;
  double align_score;
  float order_score;
  int *matched_indices;
  int matched_count;
} trace_hit_t;

/* Put untimed events on the surrounding clock by interpolating within a
 * run and extrapolating by one second per source line at either end. */
static double trace_prepare_clock(seq_file_t *s) {
  const double day = 86400.0;
  double day_offset = 0.0, prev_clock = 0.0, base = 0.0;
  int last = -1;
  int i;
  for (i = 0; i < s->count; i++) {
    if (!s->has_ts[i]) {
      continue;
    }
    if (s->has_ts[i] == TS_CLOCK) {
      double clock = s->ts_secs[i];
      if (last >= 0 && s->has_ts[last] == TS_CLOCK &&
          prev_clock - clock > day / 2) {
        day_offset += day;
      }
      prev_clock = clock;
      s->ts_secs[i] += day_offset;
    } else {
      day_offset = 0.0;
    }
    if (last < 0) {
      base = s->ts_secs[i];
    }
    double step = last < 0 ? 1.0
                           : (s->ts_secs[i] - s->ts_secs[last]) /
                                 (s->line_nums[i] - s->line_nums[last]);
    int j;
    for (j = last + 1; j < i; j++) {
      s->ts_secs[j] =
          s->ts_secs[i] - step * (s->line_nums[i] - s->line_nums[j]);
    }
    last = i;
  }
  for (i = last + 1; i < s->count; i++) {
    int anchor = last < 0 ? 0 : last;
    double time = last < 0 ? 0.0 : s->ts_secs[last];
    s->ts_secs[i] = time + (s->line_nums[i] - s->line_nums[anchor]);
  }
  return base;
}

static float trace_order_score(int matched, int total) {
  return (float)matched / (float)total;
}

/* Find the smallest count accepted by the same float comparison used on
 * completed matches, including thresholds exactly at a rounded ratio. */
static int trace_min_matches(int total, float threshold) {
  int lo = 1, hi = total;
  while (lo < hi) {
    int mid = lo + (hi - lo) / 2;
    if (trace_order_score(mid, total) < threshold) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

static double trace_event_coordinate(const seq_file_t *s, int i, int use_time,
                                     double base_ts, int relative_lines) {
  if (use_time) {
    return s->ts_secs[i] - base_ts;
  }
  int line_base = relative_lines ? s->line_nums[0] : 0;
  return (double)(s->line_nums[i] - line_base);
}

static int compare_trace_hit_desc(const void *a, const void *b) {
  const trace_hit_t *ha = (const trace_hit_t *)a;
  const trace_hit_t *hb = (const trace_hit_t *)b;
  if (ha->order_score > hb->order_score) {
    return -1;
  }
  if (ha->order_score < hb->order_score) {
    return 1;
  }
  if (ha->align_score > hb->align_score) {
    return -1;
  }
  if (ha->align_score < hb->align_score) {
    return 1;
  }
  return (ha->end_line - ha->start_line) - (hb->end_line - hb->start_line);
}

static int trace_hits_add(trace_hit_t **hits, int *hit_count, int *hit_cap,
                          trace_hit_t cand, float threshold) {
  if (cand.order_score < threshold) {
    free(cand.matched_indices);
    return 0;
  }
  /* Keep the array ordered by file and start line until final ranking.
   * Disjoint intervals are also ordered by end line, so locate overlaps
   * by binary search instead of rescanning every prior match. */
  int lo = 0, hi = *hit_count;
  while (lo < hi) {
    int mid = lo + (hi - lo) / 2;
    const trace_hit_t *old = &(*hits)[mid];
    if (old->file_idx < cand.file_idx ||
        (old->file_idx == cand.file_idx && old->end_line < cand.start_line)) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  int first = lo, end = first;
  while (end < *hit_count && (*hits)[end].file_idx == cand.file_idx &&
         (*hits)[end].start_line <= cand.end_line) {
    const trace_hit_t *old = &(*hits)[end];
    int cand_span = cand.end_line - cand.start_line;
    int old_span = old->end_line - old->start_line;
    int cand_better =
        cand.order_score > old->order_score ||
        (cand.order_score == old->order_score &&
         (cand.align_score > old->align_score ||
          (cand.align_score == old->align_score && cand_span < old_span)));
    if (!cand_better) {
      free(cand.matched_indices);
      return 0;
    }
    end++;
  }
  if (first == end && *hit_count == *hit_cap) {
    int ncap = *hit_cap ? *hit_cap * 2 : 32;
    trace_hit_t *nh = realloc(*hits, (size_t)ncap * sizeof(*nh));
    if (!nh) {
      free(cand.matched_indices);
      return -1;
    }
    *hits = nh;
    *hit_cap = ncap;
  }
  int h;
  for (h = first; h < end; h++) {
    free((*hits)[h].matched_indices);
  }
  memmove(*hits + first + 1, *hits + end,
          (size_t)(*hit_count - end) * sizeof(**hits));
  (*hits)[first] = cand;
  *hit_count += 1 - (end - first);
  return 0;
}

static void lcs_row_fwd(const seq_file_t *t, const int *cand, int t0, int tlen,
                        const seq_file_t *q, int q0, int qlen, int *out_row,
                        int *tmp_row) {
  memset(out_row, 0, (size_t)(qlen + 1) * sizeof(*out_row));
  int *prev = out_row;
  int *curr = tmp_row;
  int i, j;
  for (i = 0; i < tlen; i++) {
    uint32_t th = t->hashes[cand[t0 + i]];
    curr[0] = 0;
    for (j = 1; j <= qlen; j++) {
      if (th == q->hashes[q0 + j - 1]) {
        curr[j] = prev[j - 1] + 1;
      } else {
        curr[j] = prev[j] >= curr[j - 1] ? prev[j] : curr[j - 1];
      }
    }
    int *sw = prev;
    prev = curr;
    curr = sw;
  }
  if (prev != out_row) {
    memcpy(out_row, prev, (size_t)(qlen + 1) * sizeof(*out_row));
  }
}

static void lcs_row_rev(const seq_file_t *t, const int *cand, int t0, int tlen,
                        const seq_file_t *q, int q0, int qlen, int *out_row,
                        int *tmp_row) {
  memset(out_row, 0, (size_t)(qlen + 1) * sizeof(*out_row));
  int *prev = out_row;
  int *curr = tmp_row;
  int i, j;
  for (i = tlen - 1; i >= 0; i--) {
    uint32_t th = t->hashes[cand[t0 + i]];
    curr[0] = 0;
    for (j = 1; j <= qlen; j++) {
      if (th == q->hashes[q0 + qlen - j]) {
        curr[j] = prev[j - 1] + 1;
      } else {
        curr[j] = prev[j] >= curr[j - 1] ? prev[j] : curr[j - 1];
      }
    }
    int *sw = prev;
    prev = curr;
    curr = sw;
  }
  if (prev != out_row) {
    memcpy(out_row, prev, (size_t)(qlen + 1) * sizeof(*out_row));
  }
}

/* linear-space Hirschberg LCS for exact partial matches above DP cutoff */
static void hirschberg_lcs(const seq_file_t *t, const int *cand, int t0,
                           int tlen, const seq_file_t *q, int q0, int qlen,
                           int *indices, int *matched, int *scratch,
                           size_t stride) {
  if (tlen <= 0 || qlen <= 0) {
    return;
  }
  if (tlen == 1) {
    uint32_t th = t->hashes[cand[t0]];
    int j;
    for (j = 0; j < qlen; j++) {
      if (th == q->hashes[q0 + j]) {
        indices[(*matched)++] = cand[t0];
        return;
      }
    }
    return;
  }
  if (qlen == 1) {
    uint32_t qh = q->hashes[q0];
    int i;
    if (*matched == 0) {
      for (i = tlen - 1; i >= 0; i--) {
        if (t->hashes[cand[t0 + i]] == qh) {
          indices[(*matched)++] = cand[t0 + i];
          return;
        }
      }
    } else {
      for (i = 0; i < tlen; i++) {
        if (t->hashes[cand[t0 + i]] == qh) {
          indices[(*matched)++] = cand[t0 + i];
          return;
        }
      }
    }
    return;
  }
  int mid = tlen / 2;
  int *top = scratch;
  int *bot = scratch + stride;
  int *tmp = scratch + 2 * stride;
  lcs_row_fwd(t, cand, t0, mid, q, q0, qlen, top, tmp);
  lcs_row_rev(t, cand, t0 + mid, tlen - mid, q, q0, qlen, bot, tmp);
  int split_q = 0;
  int best = -1;
  int j;
  for (j = 0; j <= qlen; j++) {
    int score = top[j] + bot[qlen - j];
    if (score > best || (score == best && *matched > 0)) {
      best = score;
      split_q = j;
    }
  }
  if (*matched > 0) {
    if (top[qlen] == best) {
      split_q = qlen;
    }
  } else {
    if (bot[qlen] == best) {
      split_q = 0;
    } else if (top[qlen] == best) {
      split_q = qlen;
    }
  }
  hirschberg_lcs(t, cand, t0, mid, q, q0, split_q, indices, matched, scratch,
                 stride);
  hirschberg_lcs(t, cand, t0 + mid, tlen - mid, q, q0 + split_q, qlen - split_q,
                 indices, matched, scratch, stride);
}

typedef struct {
  int s;
  int e;
} trace_span_t;

static int cand_find_index(const int *cand, int n, int target) {
  int lo = 0, hi = n - 1;
  while (lo <= hi) {
    int mid = lo + (hi - lo) / 2;
    if (cand[mid] == target) {
      return mid;
    }
    if (cand[mid] < target) {
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return -1;
}

static int *build_lcs_suffix_dp(const seq_file_t *q, const seq_file_t *t,
                                const int *cand, int sub_len) {
  size_t cols = (size_t)q->count + 1;
  size_t rows = (size_t)sub_len + 1;
  int *dp = calloc(rows * cols, sizeof(*dp));
  if (!dp) {
    return NULL;
  }
  int ti, qi;
  for (ti = sub_len - 1; ti >= 0; ti--) {
    for (qi = q->count - 1; qi >= 0; qi--) {
      int best = dp[(size_t)(ti + 1) * cols + (size_t)qi];
      int skip_q = dp[(size_t)ti * cols + (size_t)(qi + 1)];
      if (skip_q > best) {
        best = skip_q;
      }
      if (t->hashes[cand[ti]] == q->hashes[qi]) {
        int take = 1 + dp[(size_t)(ti + 1) * cols + (size_t)(qi + 1)];
        if (take > best) {
          best = take;
        }
      }
      dp[(size_t)ti * cols + (size_t)qi] = best;
    }
  }
  return dp;
}

static int find_one_partial_trace_slice(
    const seq_file_t *q, double q_base_ts, const seq_file_t *t, const int *cand,
    int sub_len, const int *shared_dp, int file_idx, double align_score,
    double aligned_offset, int use_time, double t_base_ts, float threshold,
    trace_hit_t **hits, int *hit_count, int *hit_cap, int *out_s, int *out_e) {
  if (sub_len <= 0 || q->count <= 0) {
    return 0;
  }
  size_t cols = (size_t)q->count + 1;
  size_t rows = (size_t)sub_len + 1;
  if (shared_dp) {
    int best_len = shared_dp[0];
    if (best_len <= 0 || trace_order_score(best_len, q->count) < threshold) {
      return 0;
    }
  }
  int *indices = malloc((size_t)q->count * sizeof(int));
  if (!indices) {
    return -1;
  }
  int matched = 0;
  int ti, qi;
  if (shared_dp || rows <= (4U * 1024U * 1024U) / cols) {
    int *owned_dp = NULL;
    const int *dp = shared_dp;
    if (!dp) {
      owned_dp = build_lcs_suffix_dp(q, t, cand, sub_len);
      if (!owned_dp) {
        free(indices);
        return -1;
      }
      dp = owned_dp;
    }
    int best_len = dp[0];
    if (best_len > 0 && trace_order_score(best_len, q->count) >= threshold) {
      int start_ti = -1, start_qi = -1;
      double best_dist = 0.0;
      for (ti = 0; ti < sub_len; ti++) {
        for (qi = 0; qi < q->count; qi++) {
          if (t->hashes[cand[ti]] == q->hashes[qi] &&
              1 + dp[(size_t)(ti + 1) * cols + (size_t)(qi + 1)] == best_len) {
            double tv =
                trace_event_coordinate(t, cand[ti], use_time, t_base_ts, 0);
            double q_rel =
                trace_event_coordinate(q, qi, use_time, q_base_ts, 1);
            double dist = fabs(tv - ((double)aligned_offset + q_rel));
            if (start_ti < 0 || dist < best_dist - 1e-6) {
              start_ti = ti;
              start_qi = qi;
              best_dist = dist;
            }
            break;
          }
        }
      }
      if (start_ti >= 0) {
        indices[matched++] = cand[start_ti];
        ti = start_ti + 1;
        qi = start_qi + 1;
        while (ti < sub_len && qi < q->count &&
               dp[(size_t)ti * cols + (size_t)qi] > 0) {
          int cur = dp[(size_t)ti * cols + (size_t)qi];
          if (t->hashes[cand[ti]] == q->hashes[qi] &&
              1 + dp[(size_t)(ti + 1) * cols + (size_t)(qi + 1)] == cur) {
            indices[matched++] = cand[ti];
            ti++;
            qi++;
          } else if (dp[(size_t)(ti + 1) * cols + (size_t)qi] >
                     dp[(size_t)ti * cols + (size_t)(qi + 1)]) {
            ti++;
          } else {
            qi++;
          }
        }
      }
    }
    free(owned_dp);
  } else {
    size_t stride = (size_t)q->count + 1;
    int *scratch = malloc(3U * stride * sizeof(*scratch));
    if (!scratch) {
      free(indices);
      return -1;
    }
    hirschberg_lcs(t, cand, 0, sub_len, q, 0, q->count, indices, &matched,
                   scratch, stride);
    free(scratch);
  }

  if (matched == 0) {
    free(indices);
    return 0;
  }
  float order_score = trace_order_score(matched, q->count);
  if (order_score < threshold) {
    free(indices);
    return 0;
  }
  /* tighten entire subsequence rightward before discarding its interior */
  int ms = cand_find_index(cand, sub_len, indices[0]);
  int me = cand_find_index(cand, sub_len, indices[matched - 1]);
  if (ms >= 0 && me > ms && matched > 1) {
    int k = matched - 2;
    int pos;
    for (pos = me - 1; pos >= ms && k >= 0; pos--) {
      if (t->hashes[cand[pos]] == t->hashes[indices[k]]) {
        indices[k] = cand[pos];
        k--;
      }
    }
    ms = cand_find_index(cand, sub_len, indices[0]);
  }
  trace_hit_t hit;
  memset(&hit, 0, sizeof(hit));
  hit.file_idx = file_idx;
  hit.align_score = align_score;
  hit.start_line = t->line_nums[indices[0]];
  hit.end_line = t->line_nums[indices[matched - 1]];
  hit.matched_events = matched;
  hit.total_events = q->count;
  hit.order_score = order_score;
  hit.matched_indices = indices;
  hit.matched_count = matched;
  if (trace_hits_add(hits, hit_count, hit_cap, hit, threshold) != 0) {
    return -1;
  }
  if (out_s) {
    *out_s = ms;
  }
  if (out_e) {
    *out_e = me;
  }
  return 1;
}

static int find_partial_trace_slice(const seq_file_t *q, double q_base_ts,
                                    const seq_file_t *t, const int *cand,
                                    int sub_len, int file_idx,
                                    double align_score, double aligned_offset,
                                    int use_time, double t_base_ts,
                                    float threshold, trace_hit_t **hits,
                                    int *hit_count, int *hit_cap) {
  if (sub_len <= 0 || q->count <= 0) {
    return 0;
  }
  int min_needed = trace_min_matches(q->count, threshold);
  if (sub_len < min_needed) {
    return 0;
  }
  size_t cols = (size_t)q->count + 1;
  size_t rows = (size_t)sub_len + 1;
  int *full_dp = NULL;
  if (rows <= (4U * 1024U * 1024U) / cols) {
    full_dp = build_lcs_suffix_dp(q, t, cand, sub_len);
    if (!full_dp) {
      return -1;
    }
    if (full_dp[0] < min_needed) {
      free(full_dp);
      return 0;
    }
  }
  trace_span_t stack_buf[64];
  trace_span_t *work = stack_buf;
  int wtop = 0, wcap = 64;
  work[wtop++] = (trace_span_t){.s = 0, .e = sub_len};
  int total = 0;
  while (wtop > 0) {
    trace_span_t cur = work[--wtop];
    int slen = cur.e - cur.s;
    if (slen < min_needed) {
      continue;
    }
    /* reuse the suffix DP table directly for every right-hand suffix slice */
    const int *slice_dp =
        (full_dp && cur.e == sub_len) ? (full_dp + (size_t)cur.s * cols) : NULL;
    int ms = -1, me = -1;
    int rc = find_one_partial_trace_slice(
        q, q_base_ts, t, cand + cur.s, slen, slice_dp, file_idx, align_score,
        aligned_offset, use_time, t_base_ts, threshold, hits, hit_count,
        hit_cap, &ms, &me);
    if (rc < 0) {
      if (work != stack_buf) {
        free(work);
      }
      free(full_dp);
      return -1;
    }
    if (rc > 0 && ms >= 0 && me >= ms) {
      total += rc;
      int left_len = ms;
      int right_lo = cur.s + me + 1;
      int right_len = cur.e - right_lo;
      if (left_len >= min_needed || right_len >= min_needed) {
        if (wtop + 2 > wcap) {
          int ncap = wcap * 2;
          trace_span_t *nw = malloc((size_t)ncap * sizeof(*nw));
          if (!nw) {
            if (work != stack_buf) {
              free(work);
            }
            free(full_dp);
            return -1;
          }
          memcpy(nw, work, (size_t)wtop * sizeof(*nw));
          if (work != stack_buf) {
            free(work);
          }
          work = nw;
          wcap = ncap;
        }
        if (right_len >= min_needed) {
          work[wtop++] = (trace_span_t){.s = right_lo, .e = cur.e};
        }
        if (left_len >= min_needed) {
          work[wtop++] = (trace_span_t){.s = cur.s, .e = cur.s + ms};
        }
      }
    }
  }
  if (work != stack_buf) {
    free(work);
  }
  free(full_dp);
  return total;
}

typedef struct {
  double min;
  double max;
} trace_query_bounds_t;

/* Verify an ordered set of window events. This takes ownership of cand. */
static int verify_trace_candidates(const seq_file_t *q, double q_base_ts,
                                   const seq_file_t *t, int *cand, int wlen,
                                   int file_idx, double align_score,
                                   double aligned_offset, int use_time,
                                   double t_base_ts, float threshold,
                                   trace_hit_t **hits, int *hit_count,
                                   int *hit_cap) {
  int ti, qi;
  /* emit all disjoint minimal-span full occurrences in O(q->count) space */
  trace_span_t *full_spans = NULL;
  int full_count = 0, full_cap = 0;
  if (wlen >= q->count && q->count > 0) {
    int cursor = 0;
    while (wlen - cursor >= q->count) {
      qi = 0;
      for (ti = cursor; ti < wlen; ti++) {
        if (t->hashes[cand[ti]] == q->hashes[qi] && ++qi == q->count) {
          break;
        }
      }
      if (qi != q->count) {
        break;
      }
      int e = ti;
      int *indices = malloc((size_t)q->count * sizeof(*indices));
      if (!indices) {
        free(full_spans);
        free(cand);
        return -1;
      }
      for (qi = q->count - 1; qi >= 0; ti--) {
        if (t->hashes[cand[ti]] == q->hashes[qi]) {
          indices[qi--] = cand[ti];
        }
      }
      int s = ti + 1;
      trace_hit_t hit = {.file_idx = file_idx,
                         .align_score = align_score,
                         .start_line = t->line_nums[indices[0]],
                         .end_line = t->line_nums[indices[q->count - 1]],
                         .matched_events = q->count,
                         .total_events = q->count,
                         .order_score = 1.0f,
                         .matched_indices = indices,
                         .matched_count = q->count};
      if (trace_hits_add(hits, hit_count, hit_cap, hit, threshold) != 0) {
        free(full_spans);
        free(cand);
        return -1;
      }
      if (full_count == full_cap) {
        int ncap = full_cap ? full_cap * 2 : 8;
        trace_span_t *ns = realloc(full_spans, (size_t)ncap * sizeof(*ns));
        if (!ns) {
          free(full_spans);
          free(cand);
          return -1;
        }
        full_spans = ns;
        full_cap = ncap;
      }
      full_spans[full_count++] = (trace_span_t){.s = s, .e = e};
      cursor = e + 1;
    }
  }

  int total_emitted = full_count;
  if (full_count == 0) {
    int prc = 0;
    /* Use the same rounded score as partial verification. For a one-event
     * query no nonempty proper subsequence can match. */
    if (q->count > 1 &&
        trace_order_score(q->count - 1, q->count) >= threshold) {
      prc = find_partial_trace_slice(
          q, q_base_ts, t, cand, wlen, file_idx, align_score, aligned_offset,
          use_time, t_base_ts, threshold, hits, hit_count, hit_cap);
    }
    free(full_spans);
    free(cand);
    return prc;
  }

  /* also scan uncovered gaps around full matches for disjoint partial traces */
  int min_needed = trace_min_matches(q->count, threshold);
  if (min_needed < q->count) {
    int gap_lo = 0;
    int g;
    for (g = 0; g <= full_count; g++) {
      int gap_hi = (g < full_count) ? full_spans[g].s : wlen;
      if (gap_hi - gap_lo >= min_needed) {
        int prc = find_partial_trace_slice(
            q, q_base_ts, t, cand + gap_lo, gap_hi - gap_lo, file_idx,
            align_score, aligned_offset, use_time, t_base_ts, threshold, hits,
            hit_count, hit_cap);
        if (prc < 0) {
          free(full_spans);
          free(cand);
          return -1;
        }
        total_emitted += prc;
      }
      if (g < full_count) {
        gap_lo = full_spans[g].e + 1;
      }
    }
  }
  free(full_spans);
  free(cand);
  return total_emitted;
}

typedef struct {
  uint32_t hash;
  double coord;
} trace_query_coord_t;

typedef struct {
  double coord;
  int index;
  int group;
} trace_target_coord_t;

static int compare_trace_query_coord(const void *a, const void *b) {
  const trace_query_coord_t *qa = a, *qb = b;
  if (qa->hash != qb->hash) {
    return qa->hash < qb->hash ? -1 : 1;
  }
  return (qa->coord > qb->coord) - (qa->coord < qb->coord);
}

static int compare_trace_target_coord(const void *a, const void *b) {
  const trace_target_coord_t *ta = a, *tb = b;
  if (ta->coord != tb->coord) {
    return ta->coord < tb->coord ? -1 : 1;
  }
  return ta->index - tb->index;
}

static int trace_query_group(const trace_query_coord_t *query, int count,
                             uint32_t hash) {
  int lo = 0, hi = count;
  while (lo < hi) {
    int mid = lo + (hi - lo) / 2;
    if (query[mid].hash < hash) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo < count && query[lo].hash == hash ? lo : -1;
}

/* Coordinates in a hash group are sorted. For a fixed target event,
 * rounded offsets are descending in the query coordinate. */
static int trace_vote_bound(const trace_query_coord_t *query, int lo, int hi,
                            double target, double width, double bin,
                            double shift, int inclusive) {
  while (lo < hi) {
    int mid = lo + (hi - lo) / 2;
    double vote_bin = round((target - (query[mid].coord + shift)) / width);
    if (vote_bin > bin || (inclusive && vote_bin == bin)) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

static int trace_event_votes(const trace_query_coord_t *query,
                             const int *limits, int group, double target,
                             double center_bin, double width) {
  int shifted = fmod(fabs(center_bin), 2.0) >= 1.0;
  double shift = shifted ? width * 0.5 : 0.0;
  double bin = (center_bin - shifted) * 0.5;
  int end = group + limits[group];
  int first = trace_vote_bound(query, group, end, target, width, bin, shift, 0);
  int last = trace_vote_bound(query, first, end, target, width, bin, shift, 1);
  return last - first;
}

typedef struct {
  trace_target_coord_t *events;
  int count;
  int has_alternates;
} trace_target_index_t;

static int trace_index_target(const seq_file_t *t, int use_time, double base_ts,
                              const trace_query_coord_t *query, int qcount,
                              trace_target_index_t *index) {
  size_t cap = t->count ? (size_t)t->count : 1;
  trace_target_coord_t *events = malloc(cap * sizeof(*events));
  if (!events) {
    return -1;
  }
  int n = 0;
  int prev_ts = -1, next_ts = 0;
  int i;
  for (i = 0; i < t->count; i++) {
    if (t->has_ts[i]) {
      prev_ts = i;
    }
    int group = trace_query_group(query, qcount, t->hashes[i]);
    if (group < 0) {
      continue;
    }
    double primary = trace_event_coordinate(t, i, use_time, base_ts, 0);
    double coords[3] = {primary};
    int count = 1;
    if (use_time && !t->has_ts[i] && prev_ts >= 0) {
      if (next_ts <= i) {
        for (next_ts = i + 1; next_ts < t->count && !t->has_ts[next_ts];
             next_ts++) {
        }
      }
      if (next_ts < t->count) {
        /* A query may begin or end inside this untimed run. Keep both
         * one-sided clocks so unrelated timestamps outside it do not
         * displace an otherwise exact embedded cascade. */
        double from_prev = t->ts_secs[prev_ts] - base_ts +
                           (t->line_nums[i] - t->line_nums[prev_ts]);
        double from_next = t->ts_secs[next_ts] - base_ts -
                           (t->line_nums[next_ts] - t->line_nums[i]);
        if (from_prev != primary) {
          coords[count++] = from_prev;
        }
        if (from_next != primary && from_next != from_prev) {
          coords[count++] = from_next;
        }
      }
    }
    if (count > 1) {
      index->has_alternates = 1;
    }
    if (count > INT_MAX - n) {
      free(events);
      return -1;
    }
    if ((size_t)(n + count) > cap) {
      if (cap > SIZE_MAX / 2 / sizeof(*events)) {
        free(events);
        return -1;
      }
      cap *= 2;
      trace_target_coord_t *grown = realloc(events, cap * sizeof(*events));
      if (!grown) {
        free(events);
        return -1;
      }
      events = grown;
    }
    int k;
    for (k = 0; k < count; k++) {
      events[n++] = (trace_target_coord_t){coords[k], i, group};
    }
  }
  if (use_time) {
    qsort(events, (size_t)n, sizeof(*events), compare_trace_target_coord);
  }
  index->events = events;
  index->count = n;
  return 0;
}

static int trace_target_bound(const trace_target_coord_t *events, int n,
                              double coordinate, int inclusive) {
  int lo = 0, hi = n;
  while (lo < hi) {
    int mid = lo + (hi - lo) / 2;
    if (events[mid].coord < coordinate ||
        (inclusive && events[mid].coord == coordinate)) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

typedef struct {
  int index;
  int votes;
} trace_window_event_t;

static int compare_trace_window_index(const void *a, const void *b) {
  const trace_window_event_t *ea = a, *eb = b;
  return ea->index - eb->index;
}

static int verify_trace_event_slice(
    const seq_file_t *q, double q_base_ts, const seq_file_t *t, int file_idx,
    const trace_target_coord_t *events, int count, double center_bin,
    const trace_query_coord_t *query, const int *limits, double base_ts,
    const cli_opts_t *opts, trace_hit_t **hits, int *hit_count, int *hit_cap) {
  if (count == 0) {
    return 0;
  }
  int *cand = malloc((size_t)count * sizeof(*cand));
  trace_window_event_t *ordered = malloc((size_t)count * sizeof(*ordered));
  if (!cand || !ordered) {
    free(cand);
    free(ordered);
    return -1;
  }
  int i;
  for (i = 0; i < count; i++) {
    ordered[i].index = events[i].index;
    ordered[i].votes =
        trace_event_votes(query, limits, events[i].group, events[i].coord,
                          center_bin, opts->window);
  }
  if (opts->use_time) {
    qsort(ordered, (size_t)count, sizeof(*ordered), compare_trace_window_index);
  }
  uint64_t votes = 0;
  int wlen = 0;
  for (i = 0; i < count;) {
    int event_idx = ordered[i].index;
    int best_votes = ordered[i++].votes;
    while (i < count && ordered[i].index == event_idx) {
      if (ordered[i].votes > best_votes) {
        best_votes = ordered[i].votes;
      }
      i++;
    }
    cand[wlen++] = event_idx;
    votes += (uint64_t)best_votes;
  }
  free(ordered);
  return verify_trace_candidates(
      q, q_base_ts, t, cand, wlen, file_idx, (double)votes / q->count,
      center_bin * (opts->window * 0.5), opts->use_time, base_ts,
      opts->threshold, hits, hit_count, hit_cap);
}

/* The coarse index proposes offsets. Refine each window and its vote count
 * using target and query clock coordinates at their original precision. */
static int verify_trace_window(const seq_file_t *q, double q_base_ts,
                               trace_query_bounds_t bounds, const seq_file_t *t,
                               int file_idx, const trace_target_index_t *index,
                               double center_bin,
                               const trace_query_coord_t *query,
                               const int *limits, double base_ts,
                               const cli_opts_t *opts, trace_hit_t **hits,
                               int *hit_count, int *hit_cap) {
  double offset = center_bin * (opts->window * 0.5);
  double lo = offset + bounds.min - opts->window * 1.5;
  double hi = offset + bounds.max + opts->window * 1.5;
  int first = trace_target_bound(index->events, index->count, lo, 0);
  int end = trace_target_bound(index->events, index->count, hi, 1);
  if (end - first < trace_min_matches(q->count, opts->threshold)) {
    return 0;
  }
  return verify_trace_event_slice(
      q, q_base_ts, t, file_idx, index->events + first, end - first, center_bin,
      query, limits, base_ts, opts, hits, hit_count, hit_cap);
}

/* Every occupied offset window has a leftmost relevant event. For each
 * distinct half-bin containing such an event, use its latest possible left
 * boundary; that window covers all events of earlier windows with the same
 * leftmost event. Screen with the count of each query hash in the window, an
 * upper bound on the possible ordered match, before doing sequence alignment.
 * This reaches qualified windows even if repeated events dominate the vote
 * leaderboard or are filtered by the inverted index frequency limit. */
static int verify_remaining_trace_windows(
    const seq_file_t *q, double q_base_ts, trace_query_bounds_t bounds,
    const seq_file_t *t, int file_idx, const trace_target_index_t *index,
    const trace_query_coord_t *query, const int *limits, double base_ts,
    const cli_opts_t *opts, trace_hit_t **hits, int *hit_count, int *hit_cap) {
  const trace_target_coord_t *events = index->events;
  int n = index->count;
  int *counts = calloc((size_t)q->count, sizeof(*counts));
  int *refs =
      index->has_alternates ? calloc((size_t)t->count, sizeof(*refs)) : NULL;
  if (!counts || (index->has_alternates && !refs)) {
    free(refs);
    free(counts);
    return -1;
  }
  int min_needed = trace_min_matches(q->count, opts->threshold);
  double half = opts->window * 0.5;
  double span = bounds.max - bounds.min + opts->window * 3.0;
  int left = 0, right = 0, coverage = 0, last_verified_right = -1;
  int rc = 0;
  while (left < n) {
    double bin = floor((events[left].coord - bounds.min) / half) + 3.0;
    double lo = (bin - 3.0) * half + bounds.min;
    double hi = lo + span;
    while (right < n && events[right].coord <= hi) {
      const trace_target_coord_t *event = &events[right++];
      if ((!refs || refs[event->index]++ == 0) &&
          ++counts[event->group] <= limits[event->group]) {
        coverage++;
      }
    }
    if (coverage >= min_needed && right != last_verified_right) {
      if (verify_trace_event_slice(q, q_base_ts, t, file_idx, events + left,
                                   right - left, bin, query, limits, base_ts,
                                   opts, hits, hit_count, hit_cap) < 0) {
        rc = -1;
        break;
      }
      last_verified_right = right;
    }
    if (opts->use_time && coverage >= min_needed) {
      /* The broad window establishes coverage. Try the other half-bin
       * centers whose vote ranges start near its leftmost event. This
       * recovers high-precision centers the coarse index may have missed. */
      int shift;
      for (shift = 1; shift <= 6; shift++) {
        if (verify_trace_window(q, q_base_ts, bounds, t, file_idx, index,
                                bin - shift, query, limits, base_ts, opts, hits,
                                hit_count, hit_cap) < 0) {
          rc = -1;
          break;
        }
      }
      if (rc < 0) {
        break;
      }
    }
    do {
      const trace_target_coord_t *event = &events[left++];
      if ((!refs || --refs[event->index] == 0) &&
          counts[event->group]-- <= limits[event->group]) {
        coverage--;
      }
    } while (left < n && events[left].coord < lo + half);
  }
  free(refs);
  free(counts);
  return rc;
}

/* command: trace <cascade_file> [log_files...|stdin] */
static int cmd_trace(const cli_opts_t *opts, char **args, int argc) {
  if (argc < 1) {
    fprintf(stderr, "vub_log: trace requires <cascade_file> [log_file...]\n");
    return 1;
  }
  seq_file_t q;
  if (parse_seq_file(args[0], &q) != 0 || q.count == 0) {
    fprintf(stderr, "vub_log: cascade file %s has no events\n", args[0]);
    seq_file_free(&q);
    return 1;
  }

  int tcount = (argc > 1) ? (argc - 1) : 1;
  seq_file_t *targets = calloc((size_t)tcount, sizeof(seq_file_t));
  double *base_ts = calloc((size_t)tcount, sizeof(double));
  if (!targets || !base_ts) {
    free(targets);
    free(base_ts);
    seq_file_free(&q);
    return 1;
  }

  int i;
  for (i = 0; i < tcount; i++) {
    const char *path = (argc > 1) ? args[i + 1] : "-";
    if (parse_seq_file(path, &targets[i]) != 0) {
      int k;
      for (k = 0; k < i; k++) {
        seq_file_free(&targets[k]);
      }
      free(targets);
      free(base_ts);
      seq_file_free(&q);
      return 1;
    }
    if (opts->use_time) {
      base_ts[i] = trace_prepare_clock(&targets[i]);
    }
  }

  double q_base_ts = opts->use_time ? trace_prepare_clock(&q) : 0.0;

  vub_ctx_t *ctx = create_log_ctx(tcount + 16, 4096);
  if (!ctx) {
    goto fail;
  }
  for (i = 0; i < tcount; i++) {
    if (targets[i].count == 0) {
      continue;
    }
    vub_seq_event_t *evs =
        malloc((size_t)targets[i].count * sizeof(vub_seq_event_t));
    if (!evs) {
      vub_destroy(ctx);
      goto fail;
    }
    int j;
    for (j = 0; j < targets[i].count; j++) {
      evs[j].feature_hash = targets[i].hashes[j];
      evs[j].timestamp = (float)trace_event_coordinate(
          &targets[i], j, opts->use_time, base_ts[i], 0);
    }
    char id[32];
    snprintf(id, sizeof(id), "f_%d", i);
    int irc = vub_insert_sequence(ctx, id, evs, targets[i].count);
    free(evs);
    if (irc != 0) {
      vub_destroy(ctx);
      goto fail;
    }
  }

  vub_seq_event_t *q_evs = malloc((size_t)q.count * sizeof(vub_seq_event_t));
  vub_seq_event_t *q_evs_half =
      malloc((size_t)q.count * sizeof(vub_seq_event_t));
  if (!q_evs || !q_evs_half) {
    free(q_evs);
    free(q_evs_half);
    vub_destroy(ctx);
    goto fail;
  }
  /* The first event or the first available timestamp establishes zero. */
  trace_query_bounds_t bounds = {0};
  for (i = 0; i < q.count; i++) {
    double coord = trace_event_coordinate(&q, i, opts->use_time, q_base_ts, 1);
    q_evs[i].feature_hash = q.hashes[i];
    q_evs[i].timestamp = (float)coord;
    q_evs_half[i].feature_hash = q.hashes[i];
    q_evs_half[i].timestamp = (float)(coord + opts->window * 0.5);
    bounds.min = fmin(bounds.min, coord);
    bounds.max = fmax(bounds.max, coord);
  }

  int cand_k = opts->top_k > 0 ? opts->top_k * 2 : 40;
  if (cand_k < 16) {
    cand_k = 16;
  }
  vub_query_result_t *r0 = calloc((size_t)cand_k, sizeof(vub_query_result_t));
  vub_query_result_t *r1 = calloc((size_t)cand_k, sizeof(vub_query_result_t));
  if (!r0 || !r1) {
    free(r0);
    free(r1);
    free(q_evs);
    free(q_evs_half);
    vub_destroy(ctx);
    goto fail;
  }

  int n0 =
      vub_match_sequence(ctx, q_evs, q.count, (float)opts->window, cand_k, r0);
  int n1 = vub_match_sequence(ctx, q_evs_half, q.count, (float)opts->window,
                              cand_k, r1);
  if (n0 < 0) {
    n0 = 0;
  }
  if (n1 < 0) {
    n1 = 0;
  }

  int hit_cap = n0 + n1 + 16;
  trace_hit_t *hits = calloc((size_t)hit_cap, sizeof(trace_hit_t));
  if (!hits) {
    vub_query_results_free(r0, n0);
    vub_query_results_free(r1, n1);
    free(r0);
    free(r1);
    free(q_evs);
    free(q_evs_half);
    vub_destroy(ctx);
    goto fail;
  }
  int hit_count = 0;
  int verify_err = 0;
  trace_query_coord_t *query = malloc((size_t)q.count * sizeof(*query));
  int *limits = calloc((size_t)q.count, sizeof(*limits));
  if (!query || !limits) {
    verify_err = 1;
  } else {
    for (i = 0; i < q.count; i++) {
      query[i] = (trace_query_coord_t){
          q_evs[i].feature_hash,
          trace_event_coordinate(&q, i, opts->use_time, q_base_ts, 1)};
    }
    qsort(query, (size_t)q.count, sizeof(*query), compare_trace_query_coord);
    for (i = 0; i < q.count;) {
      int next = i + 1;
      while (next < q.count && query[next].hash == query[i].hash) {
        next++;
      }
      limits[i] = next - i;
      i = next;
    }
  }
  for (i = 0; i < tcount && !verify_err; i++) {
    trace_target_index_t index = {0};
    if (trace_index_target(&targets[i], opts->use_time, base_ts[i], query,
                           q.count, &index) != 0) {
      verify_err = 1;
      break;
    }
    int pass;
    for (pass = 0; pass < 2 && !verify_err; pass++) {
      vub_query_result_t *arr = pass == 0 ? r0 : r1;
      int count = pass == 0 ? n0 : n1;
      int j;
      for (j = 0; j < count; j++) {
        if (!arr[j].id || strtol(arr[j].id + 2, NULL, 10) != i) {
          continue;
        }
        double center_bin =
            2.0 * round((double)arr[j].start_time / opts->window) + pass;
        if (verify_trace_window(&q, q_base_ts, bounds, &targets[i], i, &index,
                                center_bin, query, limits, base_ts[i], opts,
                                &hits, &hit_count, &hit_cap) < 0) {
          verify_err = 1;
          break;
        }
      }
    }
    if (!verify_err &&
        verify_remaining_trace_windows(&q, q_base_ts, bounds, &targets[i], i,
                                       &index, query, limits, base_ts[i], opts,
                                       &hits, &hit_count, &hit_cap) != 0) {
      verify_err = 1;
    }
    free(index.events);
  }
  free(query);
  free(limits);
  if (verify_err) {
    fprintf(stderr, "vub_log: trace verification failed\n");
    for (i = 0; i < hit_count; i++) {
      free(hits[i].matched_indices);
    }
    free(hits);
    vub_query_results_free(r0, n0);
    vub_query_results_free(r1, n1);
    free(r0);
    free(r1);
    free(q_evs);
    free(q_evs_half);
    vub_destroy(ctx);
    goto fail;
  }

  if (hit_count > 1) {
    qsort(hits, (size_t)hit_count, sizeof(trace_hit_t), compare_trace_hit_desc);
  }
  int limit =
      (opts->top_k > 0 && opts->top_k < hit_count) ? opts->top_k : hit_count;
  int fail_hit = 0;

  if (opts->json) {
    printf("{\"command\":\"trace\",\"cascade_events\":%d,\"window\":%.2f,"
           "\"matches\":[",
           q.count, (double)opts->window);
    for (i = 0; i < limit; i++) {
      const trace_hit_t *h = &hits[i];
      const seq_file_t *tf = &targets[h->file_idx];
      if (opts->has_fail_score && h->order_score >= opts->fail_score) {
        fail_hit = 1;
      }
      if (i > 0) {
        putchar(',');
      }
      printf("{\"rank\":%d,\"source\":", i + 1);
      print_json_str(tf->source);
      printf(",\"start_line\":%d,\"end_line\":%d,\"matched\":%d,\"total\":%d,"
             "\"score\":%.4f,\"align_score\":%.4f,\"lines\":[",
             h->start_line, h->end_line, h->matched_events, h->total_events,
             (double)h->order_score, (double)h->align_score);
      int m;
      for (m = 0; m < h->matched_count; m++) {
        int ti = h->matched_indices[m];
        if (m > 0) {
          putchar(',');
        }
        printf("{\"line\":%d,\"raw\":", tf->line_nums[ti]);
        print_json_str(tf->raw_lines[ti]);
        putchar('}');
      }
      fputs("]}", stdout);
    }
    puts("]}");
  } else {
    printf("trace: cascade (%d events, window=%.1f%s) -> %d match%s\n", q.count,
           (double)opts->window, opts->use_time ? "s" : " lines", limit,
           limit == 1 ? "" : "es");
    for (i = 0; i < limit; i++) {
      const trace_hit_t *h = &hits[i];
      const seq_file_t *tf = &targets[h->file_idx];
      if (opts->has_fail_score && h->order_score >= opts->fail_score) {
        fail_hit = 1;
      }
      printf("[%d] score=%.3f (%d/%d events)  %s:%d-%d\n", i + 1,
             (double)h->order_score, h->matched_events, h->total_events,
             tf->source, h->start_line, h->end_line);
      int m;
      for (m = 0; m < h->matched_count; m++) {
        int ti = h->matched_indices[m];
        printf("        L%d: %s\n", tf->line_nums[ti], tf->raw_lines[ti]);
      }
    }
  }

  for (i = 0; i < hit_count; i++) {
    free(hits[i].matched_indices);
  }
  free(hits);
  vub_query_results_free(r0, n0);
  vub_query_results_free(r1, n1);
  free(r0);
  free(r1);
  free(q_evs);
  free(q_evs_half);
  vub_destroy(ctx);
  for (i = 0; i < tcount; i++) {
    seq_file_free(&targets[i]);
  }
  free(targets);
  free(base_ts);
  seq_file_free(&q);
  return fail_hit ? 2 : 0;

fail:
  for (i = 0; i < tcount; i++) {
    seq_file_free(&targets[i]);
  }
  free(targets);
  free(base_ts);
  seq_file_free(&q);
  return 1;
}

static void print_usage(void) {
  puts("usage: vub_log <command> [options] [args...]\n"
       "\n"
       "commands:\n"
       "  cluster  [file...]                    collapse logs into templates + "
       "variable stats\n"
       "  baseline -o <out.vub> [file...]       build reusable baseline index\n"
       "  novel    --baseline <path> [file...]  emit structurally unseen "
       "lines/blocks\n"
       "  match    <snippet|-> <corpus...>      find similar crashes/blocks in "
       "corpus\n"
       "  trace    <cascade> [file...]          locate interleaved failure "
       "cascade\n"
       "\n"
       "options:\n"
       "  -o, --output <path>       output path (for baseline)\n"
       "  --baseline <path>         baseline log file or .vub index "
       "(repeatable)\n"
       "  --mode <auto|line|block>  unit grouping mode (default: auto)\n"
       "  --threshold <float>       similarity threshold (default: 0.85, "
       "trace: 0.60)\n"
       "  --top-k <int>             max results/clusters (default: 20)\n"
       "  --min-count <int>         minimum cluster count (default: 1)\n"
       "  --sort <freq|rare|first>  cluster sort order (default: freq)\n"
       "  --window <float>          trace bin width in lines or seconds "
       "(default: 32)\n"
       "  --use-time                use parsed timestamps (seconds) in trace\n"
       "  --raw                     emit raw unseen lines/blocks (for novel)\n"
       "  --fail-on-novel           exit 2 when novel anomalies exist\n"
       "  --fail-on-score <float>   exit 2 when match/trace meets score\n"
       "  --json                    emit JSON output\n"
       "  -h, --help                show this help");
}

static int add_baseline_opt(cli_opts_t *opts, const char *path) {
  if (opts->baseline_count >= opts->baseline_cap) {
    int ncap = opts->baseline_cap ? opts->baseline_cap * 2 : 4;
    const char **nb =
        realloc(opts->baselines, (size_t)ncap * sizeof(const char *));
    if (!nb) {
      return -1;
    }
    opts->baselines = nb;
    opts->baseline_cap = ncap;
  }
  opts->baselines[opts->baseline_count++] = path;
  return 0;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    print_usage();
    return 1;
  }
  if (strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0) {
    print_usage();
    return 0;
  }

  const char *cmd = argv[1];
  cli_opts_t opts;
  memset(&opts, 0, sizeof(opts));
  opts.mode = LOG_MODE_AUTO;
  opts.sort_mode = SORT_FREQ;
  opts.threshold =
      (strcmp(cmd, "trace") == 0) ? 0.60f : VUB_LOG_DEFAULT_THRESHOLD;
  opts.window = VUB_LOG_DEFAULT_WINDOW;
  opts.top_k = VUB_LOG_DEFAULT_TOP_K;
  opts.min_count = 1;

  char **pos = calloc((size_t)argc, sizeof(char *));
  if (!pos) {
    return 1;
  }
  int pos_count = 0;

  int i;
  for (i = 2; i < argc; i++) {
    const char *a = argv[i];
    if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
      print_usage();
      free(pos);
      free(opts.baselines);
      return 0;
    } else if ((strcmp(a, "-o") == 0 || strcmp(a, "--output") == 0) &&
               i + 1 < argc) {
      opts.output_path = argv[++i];
    } else if (strcmp(a, "--baseline") == 0 && i + 1 < argc) {
      if (add_baseline_opt(&opts, argv[++i]) != 0) {
        free(pos);
        free(opts.baselines);
        return 1;
      }
    } else if (strcmp(a, "--mode") == 0 && i + 1 < argc) {
      const char *m = argv[++i];
      if (strcmp(m, "auto") == 0) {
        opts.mode = LOG_MODE_AUTO;
      } else if (strcmp(m, "line") == 0) {
        opts.mode = LOG_MODE_LINE;
      } else if (strcmp(m, "block") == 0) {
        opts.mode = LOG_MODE_BLOCK;
      } else {
        fprintf(stderr, "vub_log: unknown mode '%s'\n", m);
        free(pos);
        free(opts.baselines);
        return 1;
      }
    } else if (strcmp(a, "--sort") == 0 && i + 1 < argc) {
      const char *s = argv[++i];
      if (strcmp(s, "freq") == 0) {
        opts.sort_mode = SORT_FREQ;
      } else if (strcmp(s, "rare") == 0) {
        opts.sort_mode = SORT_RARE;
      } else if (strcmp(s, "first") == 0) {
        opts.sort_mode = SORT_FIRST;
      } else {
        fprintf(stderr, "vub_log: unknown sort '%s'\n", s);
        free(pos);
        free(opts.baselines);
        return 1;
      }
    } else if (strcmp(a, "--threshold") == 0 && i + 1 < argc) {
      opts.threshold = (float)strtod(argv[++i], NULL);
    } else if (strcmp(a, "--window") == 0 && i + 1 < argc) {
      opts.window = strtod(argv[++i], NULL);
      if (!isfinite(opts.window) || opts.window <= 0.0) {
        opts.window = VUB_LOG_DEFAULT_WINDOW;
      }
    } else if (strcmp(a, "--top-k") == 0 && i + 1 < argc) {
      opts.top_k = (int)strtol(argv[++i], NULL, 10);
    } else if (strcmp(a, "--min-count") == 0 && i + 1 < argc) {
      opts.min_count = (int)strtol(argv[++i], NULL, 10);
    } else if (strcmp(a, "--fail-on-score") == 0 && i + 1 < argc) {
      opts.fail_score = (float)strtod(argv[++i], NULL);
      opts.has_fail_score = 1;
    } else if (strcmp(a, "--fail-on-novel") == 0) {
      opts.fail_on_novel = 1;
    } else if (strcmp(a, "--use-time") == 0) {
      opts.use_time = 1;
    } else if (strcmp(a, "--raw") == 0) {
      opts.raw_out = 1;
    } else if (strcmp(a, "--json") == 0) {
      opts.json = 1;
    } else if (a[0] == '-' && a[1] != '\0') {
      fprintf(stderr, "vub_log: unknown option '%s'\n", a);
      free(pos);
      free(opts.baselines);
      return 1;
    } else {
      pos[pos_count++] = argv[i];
    }
  }

  int rc = 1;
  if (strcmp(cmd, "cluster") == 0) {
    rc = cmd_cluster(&opts, pos, pos_count);
  } else if (strcmp(cmd, "baseline") == 0) {
    rc = cmd_baseline(&opts, pos, pos_count);
  } else if (strcmp(cmd, "novel") == 0) {
    rc = cmd_novel(&opts, pos, pos_count);
  } else if (strcmp(cmd, "match") == 0) {
    rc = cmd_match(&opts, pos, pos_count);
  } else if (strcmp(cmd, "trace") == 0) {
    rc = cmd_trace(&opts, pos, pos_count);
  } else {
    fprintf(stderr, "vub_log: unknown command '%s'\n", cmd);
    print_usage();
    rc = 1;
  }

  free(pos);
  free(opts.baselines);
  return rc;
}
