#include "vex_internal.h"
#include "vex_platform.h"
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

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

/* LLVM objdump rejects "--". Use an absolute pathname so filenames cannot
 * be parsed as options or response files. */
static FILE *open_objdump(const char *filepath, int lines, pid_t *pid) {
  char *path = realpath(filepath, NULL);
  if (!path) {
    return NULL;
  }
  char *argv[6] = {"objdump", "-d"};
  int n = 2;
  if (lines) {
    argv[n++] = "-l";
#ifdef __APPLE__
    /* On arm64 an ltmp label can otherwise hide the first function. */
    argv[n++] = "--show-all-symbols";
#endif
  }
  argv[n] = path;
  FILE *f = vex_safe_popen_read(argv, pid);
  free(path);
  return f;
}

/* parse raw object file (.o) using objdump disassembly */
int vex_parse_code_object(const char *filepath, int dimension,
                          vex_segment_t *segments, int max_segments) {
  if (!vex_valid_parse_args(filepath, dimension, segments, max_segments)) {
    return -1;
  }
  pid_t pid = -1;
  FILE *f = open_objdump(filepath, 0, &pid);
  if (!f) {
    return -1;
  }

  float *vector = calloc((size_t)dimension, sizeof(float));
  if (!vector) {
    vex_safe_pclose(f, pid);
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
        if (!vex_emit_segment(&segments[seg_count], vector, dimension, 0, 0, 1,
                              1, 1, 1, "code")) {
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
            int index =
                (int)(vex_murmur3_32_lower(mnemonic) % (uint32_t)dimension);
            vector[index] += 1.0f;
          }
          break;
        }
        p++;
      }
    }
  }

  if (!error && has_active_seg && seg_count < max_segments) {
    if (!vex_emit_segment(&segments[seg_count], vector, dimension, 0, 0, 1, 1,
                          1, 1, "code")) {
      error = -2;
    } else {
      seg_count++;
    }
  }

  free(vector);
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
static int parse_objdump_fn_header(const char *line, uint64_t *addr_out,
                                   char *name_out, size_t name_size) {
  if (!is_function_start(line)) {
    return 0;
  }
  const char *p = line;
  while (*p == ' ' || *p == '\t') {
    p++;
  }
  char *end = NULL;
  unsigned long long addr = strtoull(p, &end, 16);
  const char *lt = strchr(line, '<');
  const char *gt = lt ? strchr(lt + 1, '>') : NULL;
  if (!lt || !gt || gt <= lt + 1) {
    return 0;
  }
  size_t n = (size_t)(gt - (lt + 1));
  if (n >= name_size) {
    n = name_size - 1;
  }
  memcpy(name_out, lt + 1, n);
  name_out[n] = '\0';
  if (addr_out) {
    *addr_out = (uint64_t)addr;
  }
  return 1;
}

/* detect objdump alignment padding such as nop, nopw, cs nopw, int3, 66 90 */
static int objdump_is_padding_insn(const char *insn) {
  const char *p = insn;
  for (;;) {
    while (*p == ' ' || *p == '\t') {
      p++;
    }
    const char *start = p;
    while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') {
      p++;
    }
    size_t len = (size_t)(p - start);
    if (len == 0) {
      return 0;
    }
    if ((len == 3 && strncasecmp(start, "nop", 3) == 0) ||
        (len == 4 && (strncasecmp(start, "nopw", 4) == 0 ||
                      strncasecmp(start, "nopl", 4) == 0 ||
                      strncasecmp(start, "nopq", 4) == 0 ||
                      strncasecmp(start, "int3", 4) == 0))) {
      return 1;
    }
    if (len == 4 && strncasecmp(start, "xchg", 4) == 0) {
      while (*p == ' ' || *p == '\t') {
        p++;
      }
      return strncasecmp(p, "%ax,%ax", 7) == 0 ||
             strncasecmp(p, "ax,ax", 5) == 0 ||
             strncasecmp(p, "%eax,%eax", 9) == 0;
    }
    if ((len == 2 && strncasecmp(start, "cs", 2) == 0) ||
        (len == 6 && strncasecmp(start, "data16", 6) == 0) ||
        (len == 3 && strncasecmp(start, "rep", 3) == 0) ||
        (len == 4 && strncasecmp(start, "repz", 4) == 0) ||
        (len == 3 && strncasecmp(start, "bnd", 3) == 0)) {
      continue;
    }
    return 0;
  }
}

static int parse_objdump_insn(const char *line, uint64_t *addr_out,
                              int *byte_len_out, char *mnemonic_out,
                              size_t mnem_size, int *is_pad_out) {
  const char *colon = strchr(line, ':');
  if (!colon) {
    return 0;
  }
  const char *a = line;
  while (*a == ' ' || *a == '\t') {
    a++;
  }
  if (!isxdigit((unsigned char)*a)) {
    return 0;
  }
  char *aend = NULL;
  unsigned long long addr = strtoull(a, &aend, 16);
  if (aend != colon) {
    return 0;
  }
  const char *p = colon + 1;
  while (*p == ' ' || *p == '\t') {
    p++;
  }
  /* count raw hex byte pairs before mnemonic column */
  int bytes = 0;
  while (*p && *p != '\n' && *p != '\r') {
    if (*p == '\t' || (*p == ' ' && p[1] == ' ')) {
      while (*p == ' ' || *p == '\t') {
        p++;
      }
      const char *insn_start = p;
      size_t m = 0;
      while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r' &&
             m + 1 < mnem_size) {
        mnemonic_out[m++] = *p++;
      }
      mnemonic_out[m] = '\0';
      if (m == 0) {
        return 0;
      }
      if (addr_out) {
        *addr_out = (uint64_t)addr;
      }
      if (byte_len_out) {
        *byte_len_out = bytes > 0 ? bytes : 1;
      }
      if (is_pad_out) {
        *is_pad_out = objdump_is_padding_insn(insn_start);
      }
      return 1;
    }
    if (isxdigit((unsigned char)p[0]) && isxdigit((unsigned char)p[1])) {
      bytes++;
      p += 2;
      if (*p == ' ') {
        p++;
      }
    } else {
      p++;
    }
  }
  return 0;
}
typedef struct {
  uint32_t hash;
  uint64_t start_addr;
  uint64_t end_addr;
  int is_pad;
} obj_insn_t;

typedef struct {
  char *member;
  char *section;
  char *name;
  uint64_t addr;
  uint64_t size;
  int is_func;
} elf_sym_extent_t;

typedef struct {
  elf_sym_extent_t *items;
  size_t count;
  size_t cap;
} elf_sym_table_t;

static void elf_sym_table_free(elf_sym_table_t *tbl) {
  size_t i;
  for (i = 0; i < tbl->count; i++) {
    free(tbl->items[i].member);
    free(tbl->items[i].section);
    free(tbl->items[i].name);
  }
  free(tbl->items);
  memset(tbl, 0, sizeof(*tbl));
}
static uint16_t elf_rd16(const unsigned char *p, int le) {
  return le ? (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8))
            : (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

static uint32_t elf_rd32(const unsigned char *p, int le) {
  return le ? ((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
               ((uint32_t)p[3] << 24))
            : (((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
               ((uint32_t)p[2] << 8) | (uint32_t)p[3]);
}

static uint64_t elf_rd64(const unsigned char *p, int le) {
  uint64_t lo = elf_rd32(le ? p : p + 4, le);
  uint64_t hi = elf_rd32(le ? p + 4 : p, le);
  return lo | (hi << 32);
}

static char *elf_dup_strtab(const unsigned char *buf, size_t len,
                            uint64_t tab_off, uint64_t tab_size, uint32_t idx) {
  if (tab_off > len || tab_size > len - tab_off || idx >= tab_size) {
    return vex_strndup_local("", 0);
  }
  size_t off = (size_t)(tab_off + idx);
  size_t lim = (size_t)(tab_off + tab_size);
  size_t n = 0;
  while (off + n < lim && buf[off + n] != '\0' && n < 65536U) {
    n++;
  }
  return vex_strndup_local((const char *)(buf + off), n);
}

static void elf_parse_buffer(const unsigned char *buf, size_t len,
                             const char *member_name, elf_sym_table_t *tbl) {
  if (len < 64 || buf[0] != 0x7f || buf[1] != 'E' || buf[2] != 'L' ||
      buf[3] != 'F') {
    return;
  }
  int is64 = (buf[4] == 2);
  int is32 = (buf[4] == 1);
  int le = (buf[5] == 1);
  if ((!is64 && !is32) || (buf[5] != 1 && buf[5] != 2)) {
    return;
  }
  uint64_t shoff = is64 ? elf_rd64(buf + 40, le) : elf_rd32(buf + 32, le);
  uint16_t shentsize = is64 ? elf_rd16(buf + 58, le) : elf_rd16(buf + 46, le);
  uint64_t shnum = is64 ? elf_rd16(buf + 60, le) : elf_rd16(buf + 48, le);
  uint32_t shstrndx = is64 ? elf_rd16(buf + 62, le) : elf_rd16(buf + 50, le);
  uint16_t min_sh = is64 ? 64 : 40;
  if (shoff == 0 || shentsize < min_sh || shoff > len ||
      shentsize > len - shoff) {
    return;
  }
  if (shnum == 0) {
    const unsigned char *sh0 = buf + shoff;
    shnum = is64 ? elf_rd64(sh0 + 32, le) : elf_rd32(sh0 + 20, le);
  }
  if (shstrndx == 0xffffU) {
    const unsigned char *sh0 = buf + shoff;
    shstrndx = is64 ? elf_rd32(sh0 + 40, le) : elf_rd32(sh0 + 24, le);
  }
  if (shnum == 0 || shnum > (len - shoff) / shentsize) {
    return;
  }
  uint64_t shstr_off = 0, shstr_size = 0;
  if (shstrndx < shnum) {
    const unsigned char *sh = buf + shoff + (size_t)shstrndx * shentsize;
    shstr_off = is64 ? elf_rd64(sh + 24, le) : elf_rd32(sh + 16, le);
    shstr_size = is64 ? elf_rd64(sh + 32, le) : elf_rd32(sh + 20, le);
  }

  uint64_t si;
  for (si = 0; si < shnum; si++) {
    const unsigned char *sh = buf + shoff + (size_t)si * shentsize;
    uint32_t sh_type = elf_rd32(sh + 4, le);
    if (sh_type != 2U && sh_type != 11U) { /* SHT_SYMTAB or SHT_DYNSYM */
      continue;
    }
    uint64_t sym_off = is64 ? elf_rd64(sh + 24, le) : elf_rd32(sh + 16, le);
    uint64_t sym_size = is64 ? elf_rd64(sh + 32, le) : elf_rd32(sh + 20, le);
    uint32_t str_idx = is64 ? elf_rd32(sh + 40, le) : elf_rd32(sh + 24, le);
    uint64_t entsize = is64 ? elf_rd64(sh + 56, le) : elf_rd32(sh + 36, le);
    uint64_t min_sym = is64 ? 24 : 16;
    if (entsize < min_sym || str_idx >= shnum || sym_off > len ||
        sym_size > len - sym_off) {
      continue;
    }
    const unsigned char *str_sh = buf + shoff + (size_t)str_idx * shentsize;
    uint64_t str_off =
        is64 ? elf_rd64(str_sh + 24, le) : elf_rd32(str_sh + 16, le);
    uint64_t str_size =
        is64 ? elf_rd64(str_sh + 32, le) : elf_rd32(str_sh + 20, le);
    uint64_t nsyms = sym_size / entsize;
    uint64_t k;
    for (k = 0; k < nsyms; k++) {
      const unsigned char *sym = buf + sym_off + (size_t)(k * entsize);
      uint32_t st_name = elf_rd32(sym, le);
      unsigned char st_info = is64 ? sym[4] : sym[12];
      uint16_t st_shndx = is64 ? elf_rd16(sym + 6, le) : elf_rd16(sym + 14, le);
      uint64_t st_value = is64 ? elf_rd64(sym + 8, le) : elf_rd32(sym + 4, le);
      uint64_t st_size = is64 ? elf_rd64(sym + 16, le) : elf_rd32(sym + 8, le);
      unsigned char st_type = (unsigned char)(st_info & 0x0fU);
      if (st_size == 0 || st_shndx == 0 || st_shndx >= 0xff00U ||
          st_shndx >= shnum) {
        continue;
      }
      if (st_type != 2U && st_type != 10U && st_type != 0U) {
        continue;
      }
      if (tbl->count == tbl->cap) {
        size_t ncap = tbl->cap ? tbl->cap * 2 : 64;
        elf_sym_extent_t *ni = realloc(tbl->items, ncap * sizeof(*ni));
        if (!ni) {
          return;
        }
        tbl->items = ni;
        tbl->cap = ncap;
      }
      elf_sym_extent_t *e = &tbl->items[tbl->count++];
      memset(e, 0, sizeof(*e));
      const unsigned char *tsh = buf + shoff + (size_t)st_shndx * shentsize;
      uint32_t sec_name_idx = elf_rd32(tsh, le);
      e->member = member_name
                      ? vex_strndup_local(member_name, strlen(member_name))
                      : NULL;
      e->section =
          elf_dup_strtab(buf, len, shstr_off, shstr_size, sec_name_idx);
      e->name = elf_dup_strtab(buf, len, str_off, str_size, st_name);
      e->addr = st_value;
      e->size = st_size;
      e->is_func = (st_type == 2U || st_type == 10U);
    }
  }
}

/* read ELF symbol extents from raw ELF files or static .a archives */
static void elf_load_sym_extents(const char *filepath, elf_sym_table_t *tbl) {
  memset(tbl, 0, sizeof(*tbl));
  FILE *f = fopen(filepath, "rb");
  if (!f) {
    return;
  }
  if (fseek(f, 0, SEEK_END) != 0) {
    fclose(f);
    return;
  }
  long fsz = ftell(f);
  if (fsz < 64 || fsz > 128L * 1024L * 1024L || fseek(f, 0, SEEK_SET) != 0) {
    fclose(f);
    return;
  }
  size_t len = (size_t)fsz;
  unsigned char *buf = malloc(len);
  if (!buf) {
    fclose(f);
    return;
  }
  if (fread(buf, 1, len, f) != len) {
    free(buf);
    fclose(f);
    return;
  }
  fclose(f);

  if (len >= 8 && memcmp(buf, "!<arch>\n", 8) == 0) {
    const unsigned char *gnu_names = NULL;
    size_t gnu_names_len = 0;
    size_t off = 8;
    while (off + 60 <= len) {
      const unsigned char *hdr = buf + off;
      if (hdr[58] != '`' || hdr[59] != '\n') {
        break;
      }
      char sz_str[11];
      memcpy(sz_str, hdr + 48, 10);
      sz_str[10] = '\0';
      char *endp = NULL;
      unsigned long msz = strtoul(sz_str, &endp, 10);
      size_t data_off = off + 60;
      if (!endp || endp == sz_str || msz > len - data_off) {
        break;
      }
      if (hdr[0] == '/' && hdr[1] == '/' &&
          (hdr[2] == ' ' || hdr[2] == '\0' || hdr[2] == '/')) {
        gnu_names = buf + data_off;
        gnu_names_len = (size_t)msz;
      } else if (!(hdr[0] == '/' && hdr[1] == ' ') &&
                 memcmp(hdr, "/SYM64/", 7) != 0) {
        char mname[512] = {0};
        const unsigned char *payload = buf + data_off;
        size_t payload_len = (size_t)msz;
        if (hdr[0] == '/' && isdigit((unsigned char)hdr[1]) && gnu_names) {
          char off_str[16];
          memcpy(off_str, hdr + 1, 15);
          off_str[15] = '\0';
          unsigned long noff = strtoul(off_str, NULL, 10);
          if (noff < gnu_names_len) {
            size_t n = 0;
            while (noff + n < gnu_names_len && gnu_names[noff + n] != '\n' &&
                   gnu_names[noff + n] != '/' && n + 1 < sizeof(mname)) {
              mname[n] = (char)gnu_names[noff + n];
              n++;
            }
            mname[n] = '\0';
          }
        } else if (memcmp(hdr, "#1/", 3) == 0) {
          char nlen_str[14];
          memcpy(nlen_str, hdr + 3, 13);
          nlen_str[13] = '\0';
          unsigned long nlen = strtoul(nlen_str, NULL, 10);
          if (nlen <= payload_len) {
            size_t copy =
                nlen < sizeof(mname) - 1 ? (size_t)nlen : sizeof(mname) - 1;
            memcpy(mname, payload, copy);
            mname[copy] = '\0';
            payload += nlen;
            payload_len -= (size_t)nlen;
          }
        } else {
          size_t n = 16;
          while (n > 0 && hdr[n - 1] == ' ') {
            n--;
          }
          if (n > 0 && hdr[n - 1] == '/') {
            n--;
          }
          memcpy(mname, hdr, n);
          mname[n] = '\0';
        }
        if (payload_len >= 64 && payload[0] == 0x7f && payload[1] == 'E' &&
            payload[2] == 'L' && payload[3] == 'F') {
          elf_parse_buffer(payload, payload_len, mname[0] ? mname : NULL, tbl);
        }
      }
      off = data_off + (size_t)msz + ((size_t)msz & 1U);
    }
  } else {
    elf_parse_buffer(buf, len, NULL, tbl);
  }
  free(buf);
}

static void elf_lookup_sym_info(const elf_sym_table_t *tbl, const char *member,
                                const char *section, uint64_t addr,
                                const char *name, uint64_t *size_out,
                                int *is_func_out) {
  uint64_t best_size = 0;
  int best_func = 0;
  uint64_t fb_size = 0;
  int fb_func = 0;
  size_t i;
  for (i = 0; i < tbl->count; i++) {
    const elf_sym_extent_t *e = &tbl->items[i];
    if (e->addr != addr) {
      continue;
    }
    if (member && member[0] && e->member && e->member[0] &&
        strcmp(e->member, member) != 0) {
      continue;
    }
    if (section && section[0] && e->section && e->section[0] &&
        strcmp(e->section, section) != 0) {
      continue;
    }
    if (name && name[0] && e->name && strcmp(e->name, name) == 0) {
      if (e->is_func || !best_func) {
        best_size = e->size;
        best_func = e->is_func;
        if (best_func) {
          break;
        }
      }
    } else if (e->is_func && fb_size == 0) {
      fb_size = e->size;
      fb_func = 1;
    }
  }
  if (best_size > 0) {
    *size_out = best_size;
    *is_func_out = best_func;
  } else {
    *size_out = fb_size;
    *is_func_out = fb_func;
  }
}

static int parse_objdump_member_header(const char *line, char **out_member) {
  const char *marker = strstr(line, ":     file format ");
  if (!marker) {
    marker = strstr(line, ":\tfile format ");
  }
  if (!marker || marker == line) {
    return 0;
  }
  size_t n = (size_t)(marker - line);
  char *copy = vex_strndup_local(line, n);
  if (!copy) {
    return -1;
  }
  free(*out_member);
  *out_member = copy;
  return 1;
}

static int parse_objdump_section_header(const char *line, char **out_sec) {
  static const char prefix[] = "Disassembly of section ";
  if (strncmp(line, prefix, sizeof(prefix) - 1) != 0) {
    return 0;
  }
  const char *p = line + sizeof(prefix) - 1;
  const char *colon = strrchr(p, ':');
  size_t n = colon ? (size_t)(colon - p) : strlen(p);
  while (n > 0 && (p[n - 1] == '\n' || p[n - 1] == '\r' || p[n - 1] == ' ')) {
    n--;
  }
  if (n == 0) {
    return 0;
  }
  char *copy = vex_strndup_local(p, n);
  if (!copy) {
    return -1;
  }
  free(*out_sec);
  *out_sec = copy;
  return 1;
}

static int push_obj_insn(obj_insn_t **insns, int *count, int *cap,
                         uint32_t hash, uint64_t start_addr, uint64_t end_addr,
                         int is_pad) {
  if (*count == *cap) {
    int ncap = *cap ? *cap * 2 : 64;
    obj_insn_t *ni = realloc(*insns, (size_t)ncap * sizeof(*ni));
    if (!ni) {
      return 0;
    }
    *insns = ni;
    *cap = ncap;
  }
  (*insns)[*count].hash = hash;
  (*insns)[*count].start_addr = start_addr;
  (*insns)[*count].end_addr = end_addr;
  (*insns)[*count].is_pad = is_pad;
  (*count)++;
  return 1;
}

static int parse_objdump_dwarf_fn(const char *line, char *out,
                                  size_t out_size) {
  if (!line || line[0] == ' ' || line[0] == '\t' || line[0] == '\n' ||
      line[0] == '\r') {
    return 0;
  }
  size_t n = strlen(line);
  while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r' ||
                   line[n - 1] == ' ' || line[n - 1] == '\t')) {
    n--;
  }
  if (n < 4 || line[n - 1] != ':' || line[n - 2] != ')' || line[n - 3] != '(') {
    return 0;
  }
  size_t flen = n - 3;
  if (flen >= out_size) {
    flen = out_size - 1;
  }
  memcpy(out, line, flen);
  out[flen] = '\0';
  return 1;
}

static int objdump_dwarf_fn_matches(const char *dwarf_fn,
                                    const char *sym_name) {
  if (!dwarf_fn || !dwarf_fn[0] || !sym_name || !sym_name[0]) {
    return 0;
  }
  if (strcmp(dwarf_fn, sym_name) == 0) {
    return 1;
  }
  size_t dlen = strlen(dwarf_fn);
  return strncmp(sym_name, dwarf_fn, dlen) == 0 && sym_name[dlen] == '.';
}

static int parse_objdump_dwarf_loc(const char *line, char *file_out,
                                   size_t file_size, int *line_out) {
  if (!line || line[0] == ' ' || line[0] == '\t' || line[0] == '\n' ||
      line[0] == '\r') {
    return 0;
  }
  size_t n = strlen(line);
  while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r' ||
                   line[n - 1] == ' ' || line[n - 1] == '\t')) {
    n--;
  }
  const char *disc = strstr(line, " (discriminator ");
  if (disc && (size_t)(disc - line) < n) {
    n = (size_t)(disc - line);
  }
  size_t colon = n;
  while (colon > 0 && line[colon - 1] != ':') {
    colon--;
  }
  if (colon <= 1 || colon >= n) {
    return 0;
  }
  size_t path_len = colon - 1;
  if (line[path_len - 1] == ')') {
    return 0;
  }
  size_t k;
  for (k = colon; k < n; k++) {
    if (!isdigit((unsigned char)line[k])) {
      return 0;
    }
  }
  char lbuf[32];
  size_t llen = n - colon;
  if (llen == 0 || llen >= sizeof(lbuf)) {
    return 0;
  }
  memcpy(lbuf, line + colon, llen);
  lbuf[llen] = '\0';
  long lno = strtol(lbuf, NULL, 10);
  if (lno <= 0 || lno > INT_MAX) {
    return 0;
  }
  if (path_len >= file_size) {
    path_len = file_size - 1;
  }
  memcpy(file_out, line, path_len);
  file_out[path_len] = '\0';
  *line_out = (int)lno;
  return 1;
}

/* Decode named Rust v0 functions in a crate or module. As for legacy symbols,
 * group generic instantiations by their base path. Keep other forms raw. */
static int rust_demangle_v0_path(const char *raw, char *out, size_t out_size) {
  if (strncmp(raw, "_R", 2) != 0)
    return 0;
  const char *p = raw + 2;
  int generic = *p == 'I';
  if (generic)
    p++;
  if (strncmp(p, "Nv", 2) != 0)
    return 0;
  p += 2;
  size_t parts = 2; /* crate and function */
  while (strncmp(p, "Nt", 2) == 0) {
    parts++;
    p += 2;
  }
  if (*p++ != 'C')
    return 0;

  const char *end = raw + strlen(raw);
  size_t used = 0;
  for (size_t i = 0; i < parts; i++) {
    if (*p == 's') { /* base-62 disambiguator */
      p++;
      while (isalnum((unsigned char)*p))
        p++;
      if (*p++ != '_')
        return 0;
    }
    if (!isdigit((unsigned char)*p))
      return 0;
    char *next;
    unsigned long len = strtoul(p, &next, 10);
    p = next + (*next == '_');
    if (!len || len > (size_t)(end - p) ||
        len + (i ? 2 : 0) >= out_size - used)
      return 0;
    if (i) {
      out[used++] = ':';
      out[used++] = ':';
    }
    memcpy(out + used, p, len);
    used += len;
    p += len;
  }
  out[used] = '\0';
  return generic ? strchr(p, 'E') != NULL : p == end;
}

/* demangle Rust legacy _ZN...17h<16-hex>E symbols, stripping the trailing
 * monomorphization hash so generic instantiations share a clean base name */
static int rust_demangle_legacy(const char *raw, char *out, size_t out_size) {
  if (!raw || !out || out_size == 0) {
    return 0;
  }
  static const char *const markers[] = {".isra.",     ".constprop.", ".part.",
                                        ".lto_priv.", ".llvm.",      ".cold."};
  size_t raw_len = strlen(raw);
  size_t m;
  for (m = 0; m < sizeof(markers) / sizeof(markers[0]); m++) {
    const char *p = strstr(raw, markers[m]);
    if (p && (size_t)(p - raw) < raw_len) {
      raw_len = (size_t)(p - raw);
    }
  }
  if (raw_len > 5 && memcmp(raw + raw_len - 5, ".cold", 5) == 0) {
    raw_len -= 5;
  }
  size_t pos = 0;
  if (raw_len >= 4 && memcmp(raw, "_ZN", 3) == 0) {
    pos = 3;
  } else if (raw_len >= 3 && memcmp(raw, "ZN", 2) == 0) {
    pos = 2;
  } else {
    return 0;
  }
  if (raw[raw_len - 1] != 'E') {
    return 0;
  }
  size_t end = raw_len - 1;
  /* parse length-prefixed segments and confirm trailing 17h<16-hex> hash */
  const char *seg_ptr[64];
  size_t seg_len[64];
  int seg_count = 0;
  while (pos < end && seg_count < 64) {
    if (!isdigit((unsigned char)raw[pos])) {
      return 0;
    }
    size_t slen = 0;
    while (pos < end && isdigit((unsigned char)raw[pos])) {
      if (slen > 100000) {
        return 0;
      }
      slen = slen * 10 + (size_t)(raw[pos] - '0');
      pos++;
    }
    if (slen == 0 || pos + slen > end) {
      return 0;
    }
    seg_ptr[seg_count] = raw + pos;
    seg_len[seg_count] = slen;
    seg_count++;
    pos += slen;
  }
  if (pos != end || seg_count < 2) {
    return 0;
  }
  /* verify last segment is a Rust 17-char hash: h + 16 hex digits */
  const char *hseg = seg_ptr[seg_count - 1];
  if (seg_len[seg_count - 1] != 17 || hseg[0] != 'h') {
    return 0;
  }
  size_t k;
  for (k = 1; k < 17; k++) {
    if (!isxdigit((unsigned char)hseg[k])) {
      return 0;
    }
  }
  seg_count--; /* strip trailing hash component */

  size_t w = 0;
  int s;
  for (s = 0; s < seg_count; s++) {
    if (s > 0) {
      if (w + 2 < out_size) {
        out[w++] = ':';
        out[w++] = ':';
      }
    }
    const char *p = seg_ptr[s];
    size_t n = seg_len[s];
    size_t j = 0;
    if (n >= 2 && p[0] == '_' && p[1] == '$') {
      j = 1;
    }
    while (j < n && w + 1 < out_size) {
      if (p[j] == '.' && j + 1 < n && p[j + 1] == '.') {
        if (w + 2 < out_size) {
          out[w++] = ':';
          out[w++] = ':';
        }
        j += 2;
      } else if (p[j] == '$') {
        const char *q = p + j;
        size_t rem = n - j;
        if (rem >= 4 && memcmp(q, "$LT$", 4) == 0) {
          out[w++] = '<';
          j += 4;
        } else if (rem >= 4 && memcmp(q, "$GT$", 4) == 0) {
          out[w++] = '>';
          j += 4;
        } else if (rem >= 4 && memcmp(q, "$RF$", 4) == 0) {
          out[w++] = '&';
          j += 4;
        } else if (rem >= 4 && memcmp(q, "$BP$", 4) == 0) {
          out[w++] = '*';
          j += 4;
        } else if (rem >= 3 && memcmp(q, "$C$", 3) == 0) {
          out[w++] = ',';
          j += 3;
        } else if (rem >= 4 && memcmp(q, "$LP$", 4) == 0) {
          out[w++] = '(';
          j += 4;
        } else if (rem >= 4 && memcmp(q, "$RP$", 4) == 0) {
          out[w++] = ')';
          j += 4;
        } else if (rem >= 5 && memcmp(q, "$u20$", 5) == 0) {
          out[w++] = ' ';
          j += 5;
        } else {
          out[w++] = p[j++];
        }
      } else {
        out[w++] = p[j++];
      }
    }
  }
  out[w] = '\0';
  return w > 0;
}

/* hash full linkage name after stripping only known compiler clone suffixes */
static uint64_t elf_sym_base_hash(const char *name) {
  if (!name || !name[0]) {
    return 0;
  }
  static const char *const markers[] = {".isra.",     ".constprop.", ".part.",
                                        ".lto_priv.", ".llvm.",      ".cold."};
  size_t len = strlen(name);
  size_t i;
  for (i = 0; i < sizeof(markers) / sizeof(markers[0]); i++) {
    const char *p = strstr(name, markers[i]);
    if (p && (size_t)(p - name) < len) {
      len = (size_t)(p - name);
    }
  }
  if (len > 5 && memcmp(name + len - 5, ".cold", 5) == 0) {
    len -= 5;
  }
  uint64_t h = 14695981039346656037ULL;
  for (i = 0; i < len; i++) {
    h ^= (uint64_t)(unsigned char)name[i];
    h *= 1099511628211ULL;
  }
  return h ? h : 1ULL;
}

/* use ELF symbol extents when known, else strip trailing padding */
static int flush_obj_function(const obj_insn_t *insns, int insn_count,
                              uint64_t fn_start, uint64_t fn_sym_size,
                              const char *fn_name, uint64_t fn_sym_hash,
                              const char *src_file, int src_line, int dimension,
                              int min_instructions, vex_code_unit_t *unit) {
  int eff = insn_count;
  if (fn_sym_size > 0) {
    while (eff > 0 && insns[eff - 1].start_addr >= fn_start &&
           insns[eff - 1].start_addr - fn_start >= fn_sym_size) {
      eff--;
    }
  } else {
    while (eff > 0 && insns[eff - 1].is_pad) {
      eff--;
    }
  }
  if (eff <= 0) {
    return 0;
  }
  uint32_t *ops = malloc((size_t)eff * sizeof(*ops));
  if (!ops) {
    return -1;
  }
  uint64_t fn_end = fn_start;
  int i;
  for (i = 0; i < eff; i++) {
    ops[i] = insns[i].hash;
    if (insns[i].end_addr > fn_end) {
      fn_end = insns[i].end_addr;
    }
  }
  uint64_t sz = fn_sym_size > 0 ? fn_sym_size
                                : (fn_end > fn_start ? (fn_end - fn_start) : 0);
  int bsz = sz > (uint64_t)INT_MAX ? INT_MAX : (int)sz;
  int rc = vex_opcode_emit_unit(ops, eff, dimension, bsz, fn_name, "obj",
                                min_instructions, unit);
  free(ops);
  if (rc > 0) {
    unit->sym_hash = fn_sym_hash;
    if (src_file && src_file[0] && src_line > 0) {
      char *copy = vex_strndup_local(src_file, strlen(src_file));
      if (!copy) {
        vex_code_units_free(unit, 1);
        return -1;
      }
      unit->source_file = copy;
      unit->start_line = src_line;
      unit->end_line = src_line;
    }
  }
  return rc;
}

int vex_extract_object_units(const char *filepath, int dimension,
                             int min_instructions, vex_code_unit_t *units,
                             int max_units) {
  if (!filepath || filepath[0] == '\0' || dimension <= 0 || !units ||
      max_units <= 0 || (size_t)dimension > SIZE_MAX / sizeof(float)) {
    return -1;
  }
  if (min_instructions < 1) {
    min_instructions = 1;
  }
  elf_sym_table_t syms;
  elf_load_sym_extents(filepath, &syms);

  pid_t pid = -1;
  FILE *f = open_objdump(filepath, 1, &pid);
  if (!f) {
    elf_sym_table_free(&syms);
    return -1;
  }

  obj_insn_t *insns = NULL;
  int insn_count = 0, insn_cap = 0;
  char *cur_member = NULL;
  char *cur_section = NULL;
  char fn_name[128] = {0};
  char fn_full_name[4096] = {0};
  uint64_t fn_sym_hash = 0;
  char cur_dwarf_fn[256] = {0};
  char *fn_src_file = NULL;
  int fn_src_line = 0;
  int fn_src_exact = 0;
  uint64_t fn_start = 0;
  uint64_t fn_sym_size = 0;
  int has_active = 0;
  int unit_count = 0;
  int error = 0;
  int has_obj_mt = 0;
  int64_t obj_mt = 0;
  struct stat obj_st;
  if (stat(filepath, &obj_st) == 0) {
    has_obj_mt = 1;
    obj_mt = vex_mtime_ns(&obj_st);
  }
  int obj_stale = 0, macho = 0;
  char last_checked_file[PATH_MAX] = {0};
  char *line = NULL;
  size_t line_cap = 0;
  int lrc;

  while ((lrc = vex_read_line(f, &line, &line_cap)) > 0) {
    int mrc = parse_objdump_member_header(line, &cur_member);
    if (mrc < 0) {
      error = -2;
      break;
    }
    if (mrc > 0) {
      macho = strstr(line, "file format mach-o") != NULL;
      if (has_active && unit_count < max_units) {
        int rc =
            flush_obj_function(insns, insn_count, fn_start, fn_sym_size,
                               fn_name, fn_sym_hash, fn_src_file, fn_src_line,
                               dimension, min_instructions, &units[unit_count]);
        if (rc < 0) {
          error = -2;
          break;
        }
        if (rc > 0) {
          unit_count++;
        }
      }
      insn_count = 0;
      has_active = 0;
      fn_sym_hash = 0;
      cur_dwarf_fn[0] = '\0';
      free(fn_src_file);
      fn_src_file = NULL;
      fn_src_line = 0;
      fn_src_exact = 0;
      free(cur_section);
      cur_section = NULL;
      continue;
    }
    int src = parse_objdump_section_header(line, &cur_section);
    if (src < 0) {
      error = -2;
      break;
    }
    if (src > 0) {
      if (has_active && unit_count < max_units) {
        int rc =
            flush_obj_function(insns, insn_count, fn_start, fn_sym_size,
                               fn_name, fn_sym_hash, fn_src_file, fn_src_line,
                               dimension, min_instructions, &units[unit_count]);
        if (rc < 0) {
          error = -2;
          break;
        }
        if (rc > 0) {
          unit_count++;
        }
      }
      insn_count = 0;
      has_active = 0;
      fn_sym_hash = 0;
      cur_dwarf_fn[0] = '\0';
      free(fn_src_file);
      fn_src_file = NULL;
      fn_src_line = 0;
      fn_src_exact = 0;
      continue;
    }
    uint64_t addr = 0;
    char next_name[4096];
    if (parse_objdump_fn_header(line, &addr, next_name, sizeof(next_name))) {
      if (macho && has_active && addr == fn_start &&
          strncmp(next_name, "ltmp", 4) == 0) {
        continue;
      }
      /* Mach-O adds a leading underscore to C and Rust linkage names. */
      if (macho && next_name[0] == '_') {
        memmove(next_name, next_name + 1, strlen(next_name));
      }
      uint64_t next_size = 0;
      int next_is_func = 0;
      elf_lookup_sym_info(&syms, cur_member, cur_section, addr, next_name,
                          &next_size, &next_is_func);
      /* keep interior non-function labels inside the active function extent */
      if (has_active && fn_sym_size > 0 && addr > fn_start &&
          addr - fn_start < fn_sym_size && !(next_is_func && next_size > 0)) {
        continue;
      }
      if (has_active && unit_count < max_units) {
        int rc =
            flush_obj_function(insns, insn_count, fn_start, fn_sym_size,
                               fn_name, fn_sym_hash, fn_src_file, fn_src_line,
                               dimension, min_instructions, &units[unit_count]);
        if (rc < 0) {
          error = -2;
          break;
        }
        if (rc > 0) {
          unit_count++;
        }
      }
      insn_count = 0;
      fn_start = addr;
      fn_sym_size = next_size;
      char demangled[4096];
      if (rust_demangle_legacy(next_name, demangled, sizeof(demangled)) ||
          rust_demangle_v0_path(next_name, demangled, sizeof(demangled))) {
        snprintf(fn_name, sizeof(fn_name), "%.*s", (int)(sizeof(fn_name) - 1),
                 demangled);
        fn_sym_hash = elf_sym_base_hash(demangled);
      } else {
        snprintf(fn_name, sizeof(fn_name), "%.*s", (int)(sizeof(fn_name) - 1),
                 next_name);
        fn_sym_hash = elf_sym_base_hash(next_name);
      }
      snprintf(fn_full_name, sizeof(fn_full_name), "%s", next_name);
      cur_dwarf_fn[0] = '\0';
      free(fn_src_file);
      fn_src_file = NULL;
      fn_src_line = 0;
      fn_src_exact = 0;
      has_active = 1;
      continue;
    }
    if (!has_active) {
      continue;
    }
    /* LLVM objdump prints source locations as comments. */
    const char *debug_line = strncmp(line, "; ", 2) == 0 ? line + 2 : line;
    if (parse_objdump_dwarf_fn(debug_line, cur_dwarf_fn,
                               sizeof(cur_dwarf_fn))) {
      continue;
    }
    char loc_file[PATH_MAX];
    int loc_line = 0;
    if (parse_objdump_dwarf_loc(debug_line, loc_file, sizeof(loc_file),
                                &loc_line)) {
      if (has_obj_mt && !obj_stale &&
          strcmp(loc_file, last_checked_file) != 0) {
        struct stat src_st;
        if (stat(loc_file, &src_st) == 0) {
          int64_t src_mt = vex_mtime_ns(&src_st);
          if (src_mt > obj_mt) {
            obj_stale = 1;
          }
        }
        snprintf(last_checked_file, sizeof(last_checked_file), "%s", loc_file);
      }
      int exact = cur_dwarf_fn[0] != '\0' &&
                  objdump_dwarf_fn_matches(cur_dwarf_fn, fn_full_name);
      if (!fn_src_file || (exact && !fn_src_exact)) {
        char resolved[PATH_MAX];
        const char *canon = realpath(loc_file, resolved) ? resolved : loc_file;
        char *copy = vex_strndup_local(canon, strlen(canon));
        if (!copy) {
          error = -2;
          break;
        }
        free(fn_src_file);
        fn_src_file = copy;
        fn_src_line = loc_line;
        fn_src_exact = exact;
      }
      continue;
    }
    int ins_bytes = 0;
    int is_pad = 0;
    char mnem[64];
    if (parse_objdump_insn(line, &addr, &ins_bytes, mnem, sizeof(mnem),
                           &is_pad)) {
      if (!push_obj_insn(&insns, &insn_count, &insn_cap,
                         vex_murmur3_32_lower(mnem), addr,
                         addr + (uint64_t)ins_bytes, is_pad)) {
        error = -2;
        break;
      }
    }
  }
  if (lrc < 0) {
    error = -2;
  }

  if (!error && has_active && unit_count < max_units) {
    int rc =
        flush_obj_function(insns, insn_count, fn_start, fn_sym_size, fn_name,
                           fn_sym_hash, fn_src_file, fn_src_line, dimension,
                           min_instructions, &units[unit_count]);
    if (rc < 0) {
      error = -2;
    } else if (rc > 0) {
      unit_count++;
    }
  }

  free(fn_src_file);
  free(line);
  free(cur_member);
  free(cur_section);
  free(insns);
  elf_sym_table_free(&syms);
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
  if (obj_stale) {
    int ui;
    for (ui = 0; ui < unit_count; ui++) {
      units[ui].source_stale = 1;
    }
  }
  return unit_count;
}
