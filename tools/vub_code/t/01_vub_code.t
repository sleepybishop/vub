#!/usr/bin/env perl
use strict;
use warnings;
use Cwd qw(abs_path getcwd);
use File::Path qw(make_path);
use File::Temp qw(tempdir);
use Test::More;

my $tool = abs_path('./vub_code');
ok(-x $tool, 'vub_code executable exists');

my $dir = tempdir(CLEANUP => 1);
make_path("$dir/inc");

sub write_file {
    my ($path, $content) = @_;
    open my $fh, '>', $path or die "write $path: $!";
    print {$fh} $content;
    close $fh or die "close $path: $!";
}

sub run_tool {
    my (@args) = @_;
    open my $pipe, '-|', $tool, @args or die "run vub_code: $!";
    local $/;
    my $out = <$pipe>;
    close $pipe;
    return ($? >> 8, defined $out ? $out : '');
}

# Custom header resolved via compile_commands.json -I and -D flags
write_file("$dir/inc/custom_defs.h", <<'H');
#ifndef CUSTOM_SCALE
#error "CUSTOM_SCALE must be defined by compile_commands.json"
#endif
typedef struct {
  int *data;
  int len;
} vec_buf_t;
H

# C fixture with a 3-way structural boilerplate family + an unrelated function
write_file("$dir/codecs.c", <<'C');
#include "custom_defs.h"

int encode_alpha(const vec_buf_t *buf, int limit) {
  int acc = 0;
  int i;
  for (i = 0; i < buf->len && i < limit; i++) {
    int v = buf->data[i] * CUSTOM_SCALE;
    if (v > 100) {
      acc += v - 10;
    } else {
      acc += v + 3;
    }
  }
  return acc;
}

int encode_beta(const vec_buf_t *src, int cap) {
  int total = 0;
  int idx;
  for (idx = 0; idx < src->len && idx < cap; idx++) {
    int val = src->data[idx] * CUSTOM_SCALE;
    if (val > 250) {
      total += val - 20;
    } else {
      total += val + 7;
    }
  }
  return total;
}

int encode_gamma(const vec_buf_t *in, int max_n) {
  int sum = 0;
  int k;
  for (k = 0; k < in->len && k < max_n; k++) {
    int cur = in->data[k] * CUSTOM_SCALE;
    if (cur > 500) {
      sum += cur - 40;
    } else {
      sum += cur + 11;
    }
  }
  return sum;
}

int unrelated_switch(int op, int a, int b) {
  switch (op) {
  case 0:
    return a ^ b;
  case 1:
    return (a << 2) | (b & 3);
  case 2:
    return b ? (a / b) : -1;
  default:
    return ~a;
  }
}

/* verbose function with copy-pasted internal loops for bloat detection */
int verbose_pipeline(const vec_buf_t *a, const vec_buf_t *b,
                     const vec_buf_t *c, int limit) {
  int out = 0;
  int i = 0;
  while (i < a->len && i < limit) {
    int x = (a->data[i] ^ 0x55) + i;
    if ((x & 3) == 0) {
      out ^= x << 1;
    } else {
      out += x >> 1;
    }
    i++;
  }
  i = 0;
  while (i < b->len && i < limit) {
    int y = (b->data[i] ^ 0xaa) + i;
    if ((y & 3) == 0) {
      out ^= y << 1;
    } else {
      out += y >> 1;
    }
    i++;
  }
  i = 0;
  while (i < c->len && i < limit) {
    int z = (c->data[i] ^ 0x33) + i;
    if ((z & 3) == 0) {
      out ^= z << 1;
    } else {
      out += z >> 1;
    }
    i++;
  }
  return out;
}
C

# Non-C file (Python) exercising the fast normalized lexer fallback
write_file("$dir/helper.py", <<'PY');
def scan_left(items, bound):
    acc = 0
    for x in items:
        if x > bound:
            acc += x - 1
        else:
            acc += x + 1
    return acc

def scan_right(values, ceiling):
    total = 0
    for y in values:
        if y > ceiling:
            total += y - 2
        else:
            total += y + 2
    return total
PY

write_file("$dir/compile_commands.json", <<"JSON");
[
  {
    "directory": "$dir",
    "command": "clang -Iinc -DCUSTOM_SCALE=4 -c codecs.c",
    "file": "codecs.c"
  }
]
JSON

my $orig = getcwd();
chdir $dir or die "chdir: $!";
my $idx = "$dir/cache.idx";

# 1. Index using compile_commands.json (AST for C + lexer for Python)
my ($rc, $out) = run_tool('index', '--json', '--index', $idx, 'codecs.c', 'helper.py');
is($rc, 0, 'index succeeds with compile_commands.json and mixed languages');
like($out, qr/"ast_files":1/, 'C file parsed via clang AST using compile_commands.json');
like($out, qr/"lexer_files":1/, 'Python file parsed via normalized lexer fallback');
like($out, qr/"parsed_files":2/, 'initial index parses both files');

# 2. Cached second run reuses both files without re-parsing
($rc, $out) = run_tool('index', '--json', '--index', $idx, 'codecs.c', 'helper.py');
is($rc, 0, 'cached index run succeeds');
like($out, qr/"reused_files":2.*"parsed_files":0/, 'cached run reuses unmodified files');

# 3. Structural ripgrep: similar <file:line> finds Type-2 clones and ranks unrelated low
($rc, $out) = run_tool('similar', 'codecs.c:4', '--json', '--index', $idx, '--kind', 'fn', 'codecs.c');
is($rc, 0, 'similar command succeeds');
like($out, qr/"name":"encode_beta"/, 'similar finds renamed clone encode_beta');
like($out, qr/"name":"encode_gamma"/, 'similar finds renamed clone encode_gamma');
unlike($out, qr/"name":"unrelated_switch"/, 'similar filters out unrelated switch function');

# 4. Snippet search finds structural clone with renamed identifiers
($rc, $out) = run_tool(
    'search', '--json', '--no-cache',
    '--snippet', 'int r = 0; for (int q = 0; q < arr->len && q < lim; q++) { int t = arr->data[q] * S; if (t > 9) r += t - 1; else r += t + 2; } return r;',
    'codecs.c'
);
is($rc, 0, 'snippet search succeeds');
like($out, qr/"name":"encode_(alpha|beta|gamma)"/, 'snippet search matches boilerplate family');

# 5. Clusters groups the 3-way boilerplate family cleanly
($rc, $out) = run_tool('clusters', '--json', '--index', $idx, '--kind', 'fn', '--min-score', '0.85', '--min-lines', '8', 'codecs.c');
is($rc, 0, 'clusters command succeeds');
like($out, qr/"members_count":3/, 'clusters discovers 3-way boilerplate family');
like($out, qr/encode_alpha.*encode_beta.*encode_gamma/s, 'cluster includes all 3 codecs');
unlike($out, qr/unrelated_switch/, 'cluster does not chain unrelated function');

# 6. Sketch emits skeleton with $1/$2 holes and parameter table for cluster #1
($rc, $out) = run_tool('sketch', '1', '--json', '--index', $idx, '--kind', 'fn', '--min-score', '0.85', '--min-lines', '8', 'codecs.c');
is($rc, 0, 'sketch cluster #1 succeeds');
like($out, qr/"members_count":3/, 'sketch dossier covers all 3 cluster members');
like($out, qr/"skeleton":"[^"]*\$1[^"]*"/, 'sketch emits parameterized skeleton');
like($out, qr/"encode_alpha".*"encode_beta".*"encode_gamma"/s, 'sketch parameter table lists all 3 instances');

# 7. Bloat flags verbose_pipeline with internal loop clones
($rc, $out) = run_tool('bloat', '--json', '--index', $idx, '--min-lines', '15', 'codecs.c');
is($rc, 0, 'bloat command succeeds');
like($out, qr/^\[\{"file":"codecs\.c","name":"verbose_pipeline".*"internal_clones":[1-9]/, 'bloat ranks verbose_pipeline first with internal clones');

# 8. diff-check detects a newly added near-duplicate in git working tree
system('git', 'init', '-q') == 0 or die "git init failed";
system('git', 'config', 'user.email', 'test@example.com') == 0 or die;
system('git', 'config', 'user.name', 'tester') == 0 or die;
system('git', 'add', 'codecs.c', 'compile_commands.json', 'inc/custom_defs.h') == 0 or die;
system('git', 'commit', '-q', '-m', 'init') == 0 or die;

open my $app, '>>', "$dir/codecs.c" or die;
print {$app} <<'C';

int encode_delta(const vec_buf_t *p, int n) {
  int res = 0;
  int j;
  for (j = 0; j < p->len && j < n; j++) {
    int item = p->data[j] * CUSTOM_SCALE;
    if (item > 900) {
      res += item - 50;
    } else {
      res += item + 13;
    }
  }
  return res;
}
C
close $app;

($rc, $out) = run_tool('diff-check', '--json', '--index', $idx, '--min-score', '0.80', 'codecs.c');
is($rc, 0, 'diff-check command succeeds');
like($out, qr/"name":"encode_delta"/, 'diff-check maps git hunk to new function encode_delta');
like($out, qr/"relation":"duplicate".*"name":"encode_(alpha|beta|gamma)"/, 'diff-check flags near-duplicate of existing codec');

# 9. diff-check --sarif + --fail-on-score CI gate exits 2 with SARIF 2.1.0
($rc, $out) = run_tool('diff-check', '--sarif', '--fail-on-score', '0.85', '--index', $idx, '--min-score', '0.80', 'codecs.c');
is($rc, 2, 'diff-check --fail-on-score exits 2 when threshold exceeded');
like($out, qr/"version":"2\.1\.0"/, 'diff-check --sarif emits SARIF 2.1.0 header');
like($out, qr/"ruleId":"vub\/diff-duplicate".*"level":"error"/, 'diff-check --sarif emits error-level duplicate finding');

# 10. Example-driven bug pattern audit + SARIF + fail-on-score
make_path("$dir/rules");
write_file("$dir/rules/unchecked_realloc.c", <<'C');
buf = realloc(buf, cap * sizeof(*buf));
buf[count++] = item;
C
write_file("$dir/buggy.c", <<'C');
#include <stdlib.h>

int push_unsafe(int *arr, int n, int cap, int x) {
  if (n == cap) {
    cap *= 2;
    arr = realloc(arr, (size_t)cap * sizeof(*arr));
    arr[n++] = x;
  }
  return n;
}

int clean_add(int a, int b) {
  return a + b;
}
C
($rc, $out) = run_tool('audit', '--rules', "$dir/rules", '--json', '--no-cache', '--min-score', '0.50', 'buggy.c');
is($rc, 0, 'audit command succeeds without fail gate');
like($out, qr/"rule":"unchecked_realloc".*"name":"push_unsafe"/, 'audit detects unchecked_realloc example pattern');
unlike($out, qr/"name":"clean_add"/, 'audit ignores unrelated clean function');

($rc, $out) = run_tool('audit', '--rules', "$dir/rules", '--sarif', '--fail-on-score', '0.50', '--no-cache', '--min-score', '0.50', 'buggy.c');
is($rc, 2, 'audit --fail-on-score exits 2 on matching bug pattern');
like($out, qr/"ruleId":"vub\/audit\/unchecked_realloc"/, 'audit --sarif emits pattern ruleId');

# 11. Cross-module duplication radar (map)
make_path("$dir/mod_a", "$dir/mod_b");
write_file("$dir/mod_a/a.c", <<'C');
int checksum_a(const int *xs, int n) {
  int h = 17;
  int i;
  for (i = 0; i < n; i++) {
    int v = xs[i] * 31;
    if (v > 100) {
      h = (h * 13) ^ (v - 7);
    } else {
      h = (h * 7) ^ (v + 3);
    }
  }
  return h;
}
C
write_file("$dir/mod_b/b.c", <<'C');
int checksum_b(const int *vals, int len) {
  int acc = 29;
  int k;
  for (k = 0; k < len; k++) {
    int item = vals[k] * 31;
    if (item > 200) {
      acc = (acc * 13) ^ (item - 9);
    } else {
      acc = (acc * 7) ^ (item + 5);
    }
  }
  return acc;
}
C
($rc, $out) = run_tool('map', '--json', '--no-cache', '--min-score', '0.80', 'mod_a', 'mod_b');
is($rc, 0, 'map command succeeds');
like($out, qr/"grouped_by":"directory"/, 'map groups multi-directory repos by directory');
like($out, qr/"mod_a":"mod_a","mod_b":"mod_b".*"pairs":1/, 'map detects cross-module duplication between mod_a and mod_b');

# 12. Binary (.o) and LLVM IR Type-4 clone detection (bin-dupes, bin-similar)
write_file("$dir/type4.c", <<'C');
int tiny_stub(int x) { return x + 1; }

int sum_for_loop(const int *a, int n, int bias) {
  int acc = 0;
  int i;
  for (i = 0; i < n; i++) {
    int v = a[i] * 3 + bias;
    if (v > 50) {
      acc += v - 5;
    } else {
      acc += v + 2;
    }
  }
  return acc;
}

int sum_while_loop(const int *p, int count, int offset) {
  int total = 0;
  int idx = 0;
  while (idx < count) {
    int cur = p[idx] * 3 + offset;
    if (cur > 50) {
      total += cur - 5;
    } else {
      total += cur + 2;
    }
    idx++;
  }
  return total;
}
C
system('clang', '-O1', '-c', "$dir/type4.c", '-o', "$dir/type4.o") == 0 or die "clang compile failed";

($rc, $out) = run_tool('bin-dupes', '--json', '--min-nodes', '10', '--min-score', '0.80', 'type4.o');
is($rc, 0, 'bin-dupes succeeds on compiled .o object file');
like($out, qr/"symbol":"sum_(for|while)_loop".*"symbol":"sum_(for|while)_loop"/, 'bin-dupes catches Type-4 for/while semantic clone in ELF object');
unlike($out, qr/"symbol":"tiny_stub"/, 'bin-dupes skips tiny stub below min-nodes');
like($out, qr/"reclaimable_bytes":[1-9]/, 'bin-dupes reports non-zero reclaimable byte size');

($rc, $out) = run_tool('bin-dupes', '--sarif', '--fail-on-score', '0.80', '--min-nodes', '10', '--min-score', '0.80', 'type4.c');
is($rc, 2, 'bin-dupes on LLVM IR exits 2 with --fail-on-score');
like($out, qr/"ruleId":"vub\/bin-duplicate"/, 'bin-dupes --sarif emits valid binary duplicate ruleId');

($rc, $out) = run_tool('bin-similar', 'type4.o:sum_for_loop', '--json', '--min-nodes', '10', '--min-score', '0.50', 'type4.o');
is($rc, 0, 'bin-similar succeeds on ELF symbol');
like($out, qr/"symbol":"sum_while_loop"/, 'bin-similar matches sum_while_loop to sum_for_loop');

# 13. diff-check multi-function hunks and git failure propagation
write_file("$dir/multi_hunk.c", <<'C');
#define CUSTOM_SCALE 4
#include "inc/custom_defs.h"

int benign_helper(int x) {
  int y = x * 2;
  if (y > 10) {
    return y - 3;
  }
  return y + 1;
}

int encode_epsilon(const vec_buf_t *p, int n) {
  int res = 0;
  int j;
  for (j = 0; j < p->len && j < n; j++) {
    int item = p->data[j] * CUSTOM_SCALE;
    if (item > 900) {
      res += item - 50;
    } else {
      res += item + 13;
    }
  }
  return res;
}
C
system('git', 'add', 'multi_hunk.c') == 0 or die "git add multi_hunk.c failed";
($rc, $out) = run_tool('diff-check', 'HEAD', '--no-cache', '--min-score', '0.80',
                       '--fail-on-score', '0.85', '--min-lines', '5',
                       'codecs.c', 'multi_hunk.c');
is($rc, 2, 'diff-check inspects every function in a multi-function git hunk');
like($out, qr/encode_epsilon/, 'diff-check surfaces second function added in same hunk');

($rc, $out) = run_tool('diff-check', 'nonexistent_git_ref_xyz', '--no-cache', 'codecs.c');
is($rc, 1, 'diff-check propagates git failure instead of returning 0');

# 14. Cache write failure reporting and AST cache invalidation on header/flag change
($rc, $out) = run_tool('index', '--index', "$dir/no_such_subdir/bad.idx", 'codecs.c');
is($rc, 1, 'index reports failure when cache cannot be written');

my $hdr_dir = "$dir/hdr_cache_test";
mkdir $hdr_dir or die "mkdir $hdr_dir: $!";
write_file("$hdr_dir/cfg.h", "#define SCALE_VAL 3\n");
write_file("$hdr_dir/use_cfg.c", <<'C');
#include "cfg.h"
int compute_scaled(const int *a, int n) {
  int acc = 0;
  for (int i = 0; i < n; i++) {
    acc += a[i] * SCALE_VAL;
  }
  return acc;
}
C
my $hcache = "$hdr_dir/cache.idx";
($rc, $out) = run_tool('index', '--json', '--index', $hcache, "$hdr_dir/use_cfg.c");
is($rc, 0, 'header-dependent C file indexes with cache');
like($out, qr/"parsed_files":1/, 'initial header-dependent run parses file');
($rc, $out) = run_tool('index', '--json', '--index', $hcache, "$hdr_dir/use_cfg.c");
like($out, qr/"reused_files":1,"parsed_files":0/, 'unchanged header reuses cache');
write_file("$hdr_dir/cfg.h", "#define SCALE_VAL 123456\n");
utime(time() + 2, time() + 2, "$hdr_dir/cfg.h");
($rc, $out) = run_tool('index', '--json', '--index', $hcache, "$hdr_dir/use_cfg.c");
like($out, qr/"reused_files":0,"parsed_files":1/, 'modified local header invalidates AST cache');

# 15. Audit excludes rules inside target corpus and dupes evaluates fail gate before top-n
my $audit_dir = "$dir/audit_self";
mkdir $audit_dir or die "mkdir $audit_dir: $!";
mkdir "$audit_dir/rules" or die "mkdir rules: $!";
write_file("$audit_dir/rules/self_rule.c", <<'C');
void bad_pattern(char *buf, int n) {
  buf = realloc(buf, (size_t)n * 2);
  if (!buf) {
    return;
  }
  buf[0] = 0;
}
C
write_file("$audit_dir/clean.c", <<'C');
int clean_sum(int a, int b) {
  return a + b;
}
C
($rc, $out) = run_tool('audit', '--rules', "$audit_dir/rules", '--no-cache',
                       '--min-score', '0.50', '--fail-on-score', '0.70', $audit_dir);
is($rc, 0, 'audit excludes rule files located inside the scanned target directory');
unlike($out, qr/self_rule\.c/, 'audit output does not self-match rule file');

my $gate_dir = "$dir/gate_test";
mkdir $gate_dir or die "mkdir $gate_dir: $!";
write_file("$gate_dir/pairs.c", <<'C');
int big_a(const int *a, int n) {
  int s = 0;
  for (int i = 0; i < n; i++) {
    int v = a[i] * 2;
    if (v > 10) s += v - 1;
    else s += v + 1;
    if (s > 100) s ^= i;
    if (s < -100) s += 3;
    s += (v & 3);
    s -= (i & 1);
    if (v == 7) s += 9;
    if (v == 9) s -= 4;
    if (v == 11) s += 2;
    if (v == 13) s -= 5;
  }
  return s;
}
int big_b(const int *a, int n) {
  int s = 0;
  for (int i = 0; i < n; i++) {
    int v = a[i] * 2;
    if (v > 10) s += v - 1;
    else s += v + 1;
    if (s > 100) s ^= i;
    if (s < -100) s += 3;
    s += (v & 3);
    s -= (i & 1);
    if (v == 7) s += 9;
    if (v == 9) s -= 4;
    if (v == 11) s += 2;
    if (v == 13) s -= 5;
    if (v == 17) s += 8;
  }
  return s;
}
int small_exact_a(const int *x, int n) {
  int r = 0;
  for (int i = 0; i < n; i++) {
    if (x[i] > 0) r += x[i] * 7;
    else r -= x[i] * 3;
  }
  return r;
}
int small_exact_b(const int *x, int n) {
  int r = 0;
  for (int i = 0; i < n; i++) {
    if (x[i] > 0) r += x[i] * 7;
    else r -= x[i] * 3;
  }
  return r;
}
C
($rc, $out) = run_tool('dupes', '--no-cache', '--top', '1', '--min-lines', '5',
                       '--min-score', '0.70', '--fail-on-score', '0.99', $gate_dir);
is($rc, 2, 'dupes evaluates --fail-on-score across all pairs before --top truncation');

# 16. Python async/multiline bodies, C++ template deduplication, and macro ranges
my $py_dir = "$dir/py_multi";
mkdir $py_dir or die "mkdir $py_dir: $!";
write_file("$py_dir/async_fn.py", <<'PY');
async def fetch_alpha(
    items,
    scale,
):
    total = 0
    for x in items:
        v = x * scale
        if v > 10:
            total += v - 2
        else:
            total += v + 3
    return total

def fetch_beta(
    values,
    factor,
) -> int:
    acc = 0
    for y in values:
        w = y * factor
        if w > 10:
            acc += w - 2
        else:
            acc += w + 3
    return acc
PY
($rc, $out) = run_tool('dupes', '--no-cache', '--json', '--min-lines', '5',
                       '--min-score', '0.80', $py_dir);
is($rc, 0, 'dupes succeeds on Python async and multiline functions');
like($out, qr/"name":"fetch_(alpha|beta)".*"name":"fetch_(alpha|beta)"/,
     'Python async def and multiline signature bodies are extracted and matched');

my $cpp_dir = "$dir/cpp_tpl";
mkdir $cpp_dir or die "mkdir $cpp_dir: $!";
write_file("$cpp_dir/tpl.cpp", <<'CPP');
template <typename T>
T compute_tpl(const T *a, int n) {
  T acc = 0;
  for (int i = 0; i < n; i++) {
    if (a[i] > 0) {
      acc += a[i] * 2;
    } else {
      acc -= a[i];
    }
  }
  return acc;
}
int use_tpl(const int *ai, const double *ad, int n) {
  return compute_tpl(ai, n) + (int)compute_tpl(ad, n);
}
#define DEF_CALC(name, k) int name(int x) { return (x > 0) ? (x * k) : (x - k); }
DEF_CALC(
  macro_calc,
  7
)
CPP
($rc, $out) = run_tool('index', '--no-cache', '--json', '--mode', 'ast', $cpp_dir);
is($rc, 0, 'C++ template and macro file indexes via AST');
like($out, qr/"functions":3\b/, 'C++ template instantiations are counted once per source definition');
($rc, $out) = run_tool('similar', "$cpp_dir/tpl.cpp:17-20", '--no-cache', '--mode', 'ast',
                       '--json', '--min-score', '0.0', $cpp_dir);
is($rc, 0, 'similar resolves function-generating macro by full multi-line invocation span');
like($out, qr/"name":"macro_calc".*"start_line":17,"end_line":20/,
     'vex_extract_ast_units preserves full multi-line macro invocation range');

# 17. diff-check resolves Git paths and indexed paths canonically (subdir + absolute paths)
my $git_canon = "$dir/git_canon";
mkdir $git_canon or die "mkdir $git_canon: $!";
mkdir "$git_canon/sub" or die "mkdir sub: $!";
write_file("$git_canon/sub/a.c", <<'C');
int canon_alpha(const int *a, int n) {
  int s = 0;
  for (int i = 0; i < n; i++) {
    if (a[i] > 0) s += a[i] * 3;
    else s -= a[i] * 2;
  }
  return s;
}
int canon_beta(const int *b, int m) {
  int t = 0;
  for (int j = 0; j < m; j++) {
    if (b[j] > 0) t += b[j] * 3;
    else t -= b[j] * 2;
  }
  return t;
}
C
chdir $git_canon or die "chdir $git_canon: $!";
system('git', 'init', '-q') == 0 or die "git init failed";
system('git', 'config', 'user.email', 'test@example.com') == 0 or die "git config email failed";
system('git', 'config', 'user.name', 'Test User') == 0 or die "git config name failed";
system('git', 'add', 'sub/a.c') == 0 or die "git add failed";
system('git', 'commit', '-q', '-m', 'init') == 0 or die "git commit failed";
write_file("$git_canon/sub/a.c", <<'C');
int canon_alpha(const int *a, int n) {
  int s = 1;
  for (int i = 0; i < n; i++) {
    if (a[i] > 0) s += a[i] * 3;
    else s -= a[i] * 2;
  }
  return s;
}
int canon_beta(const int *b, int m) {
  int t = 0;
  for (int j = 0; j < m; j++) {
    if (b[j] > 0) t += b[j] * 3;
    else t -= b[j] * 2;
  }
  return t;
}
C
($rc, $out) = run_tool('diff-check', '--no-cache', '--min-lines', '4', '--min-score', '0.70',
                       "$git_canon/sub/a.c");
is($rc, 0, 'diff-check succeeds with absolute indexed path');
like($out, qr/canon_alpha/, 'diff-check matches git diff path against absolute indexed path');
chdir "$git_canon/sub" or die "chdir sub: $!";
($rc, $out) = run_tool('diff-check', '--no-cache', '--min-lines', '4', '--min-score', '0.70', '.');
is($rc, 0, 'diff-check succeeds from inside subdirectory');
like($out, qr/canon_alpha/, 'diff-check matches git diff path when run from a subdirectory');
chdir $dir or die "chdir back: $!";

# 18. audit excludes rules before neighbor selection (even with many rules inside target dir)
my $audit_crowd = "$dir/audit_crowd";
mkdir $audit_crowd or die "mkdir $audit_crowd: $!";
mkdir "$audit_crowd/rules" or die "mkdir rules: $!";
for my $ri (1 .. 30) {
    write_file("$audit_crowd/rules/r_$ri.c", <<'C');
void crowd_bad(char *p, int n) {
  p = realloc(p, (size_t)n * 4);
  if (!p) {
    return;
  }
  p[0] = 1;
  p[1] = 2;
}
C
}
write_file("$audit_crowd/app.c", <<'C');
void real_bug(char *buf, int len) {
  buf = realloc(buf, (size_t)len * 4);
  if (!buf) {
    return;
  }
  buf[0] = 1;
  buf[1] = 2;
  buf[2] = 3;
}
C
($rc, $out) = run_tool('audit', '--rules', "$audit_crowd/rules", '--no-cache',
                       '--top', '1', '--min-score', '0.50', $audit_crowd);
is($rc, 0, 'audit succeeds when many rule files live inside target dir');
like($out, qr/app\.c/, 'audit finds real target match without rule files crowding out fetch_k');
unlike($out, qr/r_\d+\.c/, 'audit excludes all rule files from corpus results');

# 19. forced -include header edits invalidate AST cache
my $forced_dir = "$dir/forced_inc";
mkdir $forced_dir or die "mkdir $forced_dir: $!";
write_file("$forced_dir/forced.h", "#define FORCED_VAL 1\n");
write_file("$forced_dir/src.c", <<'C');
int use_forced(int x) {
  int s = FORCED_VAL;
  for (int i = 0; i < x; i++) {
    s += i * 2;
  }
  return s;
}
C
write_file("$forced_dir/compile_commands.json",
    qq{[{"directory":"$forced_dir","command":"cc -include forced.h -c src.c","file":"src.c"}]\n});
my $forced_idx = "$forced_dir/idx.vub";
($rc, $out) = run_tool('index', '--mode', 'ast', '--compile-commands',
                       "$forced_dir/compile_commands.json", '--index', $forced_idx,
                       '--json', "$forced_dir/src.c");
is($rc, 0, 'initial AST index with -include succeeds');
like($out, qr/"parsed_files":1\b/, 'initial run parses src.c');
($rc, $out) = run_tool('index', '--mode', 'ast', '--compile-commands',
                       "$forced_dir/compile_commands.json", '--index', $forced_idx,
                       '--json', "$forced_dir/src.c");
like($out, qr/"reused_files":1\b/, 'unchanged -include reuses AST cache');
sleep 1;
write_file("$forced_dir/forced.h", "#define FORCED_VAL (1 + 2 + 3)\n");
($rc, $out) = run_tool('index', '--mode', 'ast', '--compile-commands',
                       "$forced_dir/compile_commands.json", '--index', $forced_idx,
                       '--json', "$forced_dir/src.c");
is($rc, 0, 're-index after -include header change succeeds');
like($out, qr/"parsed_files":1\b/, 'editing forced -include header invalidates AST cache');

# 20. unwritable default cache allows read-only search commands to finish
my $ro_dir = "$dir/ro_search";
mkdir $ro_dir or die "mkdir $ro_dir: $!";
write_file("$ro_dir/dup.c", <<'C');
int ro_a(const int *a, int n) {
  int s = 0;
  for (int i = 0; i < n; i++) {
    if (a[i] > 0) s += a[i] * 5;
    else s -= a[i] * 3;
  }
  return s;
}
int ro_b(const int *b, int n) {
  int t = 0;
  for (int i = 0; i < n; i++) {
    if (b[i] > 0) t += b[i] * 5;
    else t -= b[i] * 3;
  }
  return t;
}
C
chmod 0555, $ro_dir or die "chmod 0555 $ro_dir: $!";
chdir $ro_dir or die "chdir $ro_dir: $!";
($rc, $out) = run_tool('dupes', '--min-lines', '4', '--min-score', '0.80', '.');
is($rc, 0, 'dupes succeeds when implicit default cache directory is unwritable');
like($out, qr/ro_(a|b)/, 'dupes still emits matches when default cache cannot be written');
($rc, $out) = run_tool('dupes', '--index', "$ro_dir/explicit.idx", '--min-lines', '4', '.');
ok($rc != 0, 'dupes with explicit unwritable --index still reports error');
chdir $dir or die "chdir back: $!";
chmod 0755, $ro_dir or die "chmod 0755 $ro_dir: $!";

# 21. Python multiline docstrings with unmatched brackets do not break nesting
my $py_doc = "$dir/py_doc";
mkdir $py_doc or die "mkdir $py_doc: $!";
write_file("$py_doc/doc.py", <<'PY');
def doc_alpha(items, scale):
    """
    Compute scaled total:
      1) handles (unbalanced parens [and brackets {and braces:
      def fake_inside_docstring():
    """
    total = 0
    for x in items:
        v = x * scale
        if v > 10:
            total += v - 2
        else:
            total += v + 3
    return total

def doc_beta(values, factor):
    '''
    Another docstring with ( [ { :
    '''
    acc = 0
    for y in values:
        w = y * factor
        if w > 10:
            acc += w - 2
        else:
            acc += w + 3
    return acc
PY
($rc, $out) = run_tool('index', '--no-cache', '--json', $py_doc);
is($rc, 0, 'Python file with punctuation-heavy docstrings indexes cleanly');
like($out, qr/"functions":2\b/, 'unbalanced docstring punctuation does not merge functions or emit fake defs');
($rc, $out) = run_tool('dupes', '--no-cache', '--json', '--min-lines', '5',
                       '--min-score', '0.80', $py_doc);
like($out, qr/"name":"doc_(alpha|beta)".*"name":"doc_(alpha|beta)"/,
     'functions following punctuation-heavy docstrings are extracted and matched');

# 22. ELF binary extraction preserves in-body instructions while stripping trailing padding
my $elf_dir = "$dir/elf_body";
mkdir $elf_dir or die "mkdir $elf_dir: $!";
write_file("$elf_dir/insns.c", <<'C');
int fn_plain(int x) {
  int s = x * 3 + 1;
  if (s > 10) s -= 4;
  return s;
}
int fn_with_nops(int x) {
  int s = x * 3 + 1;
  __asm__ volatile("nop\nnop\nnop\nnop\nnop\nnop");
  if (s > 10) s -= 4;
  return s;
}
C
my $cc_rc = system('cc', '-O0', '-c', "$elf_dir/insns.c", '-o', "$elf_dir/insns.o");
SKIP: {
    skip 'C compiler unavailable for ELF body test', 2 if $cc_rc != 0;
    ($rc, $out) = run_tool('bin-similar', "$elf_dir/insns.o:fn_with_nops",
                           '--min-nodes', '1', '--min-score', '0.0', '--json',
                           "$elf_dir/insns.o");
    is($rc, 0, 'bin-similar succeeds on object file with in-body nops');
    my ($q_insns) = $out =~ /"query":\{[^}]*"instructions":(\d+)/;
    my ($m_insns) = $out =~ /"symbol":"fn_plain"[^}]*"instructions":(\d+)/;
    ok(defined $q_insns && defined $m_insns && $q_insns >= $m_insns + 6,
       'in-body executable nop instructions are preserved inside ELF functions');
}

# 23. diff-check decodes Git paths with spaces, quotes, and diff.noprefix=true
my $git_esc = "$dir/git_esc";
mkdir $git_esc or die "mkdir $git_esc: $!";
mkdir "$git_esc/space dir" or die "mkdir space dir: $!";
my $sp_file = "$git_esc/space dir/my file.c";
my $qt_file = qq{$git_esc/has"quote.c};
write_file($sp_file, <<'C');
int sp_alpha(const int *a, int n) {
  int s = 0;
  for (int i = 0; i < n; i++) {
    if (a[i] > 0) s += a[i] * 5;
    else s -= a[i] * 2;
  }
  return s;
}
int sp_beta(const int *b, int m) {
  int t = 0;
  for (int j = 0; j < m; j++) {
    if (b[j] > 0) t += b[j] * 5;
    else t -= b[j] * 2;
  }
  return t;
}
C
write_file($qt_file, <<'C');
int qt_alpha(const int *a, int n) {
  int s = 0;
  for (int i = 0; i < n; i++) {
    if (a[i] > 0) s += a[i] * 7;
    else s -= a[i] * 3;
  }
  return s;
}
int qt_beta(const int *b, int m) {
  int t = 0;
  for (int j = 0; j < m; j++) {
    if (b[j] > 0) t += b[j] * 7;
    else t -= b[j] * 3;
  }
  return t;
}
C
chdir $git_esc or die "chdir $git_esc: $!";
system('git', 'init', '-q') == 0 or die "git init failed";
system('git', 'config', 'user.email', 'test@example.com') == 0 or die "git config email failed";
system('git', 'config', 'user.name', 'Test User') == 0 or die "git config name failed";
system('git', 'config', 'diff.noprefix', 'true') == 0 or die "git config noprefix failed";
system('git', 'add', 'space dir/my file.c', 'has"quote.c') == 0 or die "git add failed";
system('git', 'commit', '-q', '-m', 'init') == 0 or die "git commit failed";
write_file($sp_file, <<'C');
int sp_alpha(const int *a, int n) {
  int s = 1;
  for (int i = 0; i < n; i++) {
    if (a[i] > 0) s += a[i] * 5;
    else s -= a[i] * 2;
  }
  return s;
}
int sp_beta(const int *b, int m) {
  int t = 0;
  for (int j = 0; j < m; j++) {
    if (b[j] > 0) t += b[j] * 5;
    else t -= b[j] * 2;
  }
  return t;
}
C
write_file($qt_file, <<'C');
int qt_alpha(const int *a, int n) {
  int s = 1;
  for (int i = 0; i < n; i++) {
    if (a[i] > 0) s += a[i] * 7;
    else s -= a[i] * 3;
  }
  return s;
}
int qt_beta(const int *b, int m) {
  int t = 0;
  for (int j = 0; j < m; j++) {
    if (b[j] > 0) t += b[j] * 7;
    else t -= b[j] * 3;
  }
  return t;
}
C
($rc, $out) = run_tool('diff-check', '--no-cache', '--min-lines', '4', '--min-score', '0.70', '.');
is($rc, 0, 'diff-check succeeds with spaced, quoted paths and diff.noprefix=true');
like($out, qr/sp_alpha/, 'diff-check strips trailing tab on spaced Git paths');
like($out, qr/qt_alpha/, 'diff-check decodes C-quoted Git paths');
chdir $dir or die "chdir back: $!";

# 24. audit excludes only top-level rule files actually loaded, not subdirectories
my $audit_sub = "$dir/audit_sub";
mkdir $audit_sub or die "mkdir $audit_sub: $!";
mkdir "$audit_sub/pkg" or die "mkdir pkg: $!";
write_file("$audit_sub/top_rule.c", <<'C');
void bad_alloc(char *p, int n) {
  p = realloc(p, (size_t)n * 8);
  if (!p) {
    return;
  }
  p[0] = 0;
  p[1] = 1;
}
C
write_file("$audit_sub/pkg/victim.c", <<'C');
void victim_alloc(char *buf, int len) {
  buf = realloc(buf, (size_t)len * 8);
  if (!buf) {
    return;
  }
  buf[0] = 0;
  buf[1] = 1;
}
C
($rc, $out) = run_tool('audit', '--rules', $audit_sub, '--no-cache',
                       '--min-score', '0.50', $audit_sub);
is($rc, 0, 'audit succeeds when rules dir contains target subdirectories');
like($out, qr/victim\.c/, 'audit scans target files inside subdirectories of rules_path');
unlike($out, qr/top_rule\.c/, 'audit still excludes top-level loaded rule files');

# 25. forced headers resolve in compilation dir and cache validates headers Clang actually read
my $cc_dep = "$dir/cc_dep";
mkdir $cc_dep or die "mkdir $cc_dep: $!";
mkdir "$cc_dep/build" or die "mkdir build: $!";
mkdir "$cc_dep/inc" or die "mkdir inc: $!";
mkdir "$cc_dep/src" or die "mkdir src: $!";
write_file("$cc_dep/src/forced.h", "#define REAL_VAL 999\n");
write_file("$cc_dep/inc/forced.h", "#define MACRO_HDR \"computed.h\"\n");
write_file("$cc_dep/inc/computed.h", "#define REAL_VAL 10\n");
write_file("$cc_dep/src/main.c", <<'C');
#include MACRO_HDR
int calc_dep(int x) {
  int s = REAL_VAL;
  for (int i = 0; i < x; i++) {
    s += i * 3;
  }
  return s;
}
C
write_file("$cc_dep/build/compile_commands.json",
    qq{[{"directory":"$cc_dep/build","command":"cc -I ../inc -include forced.h -c ../src/main.c","file":"../src/main.c"}]\n});
my $dep_idx = "$cc_dep/dep.idx";
($rc, $out) = run_tool('index', '--mode', 'ast', '--compile-commands',
                       "$cc_dep/build/compile_commands.json", '--index', $dep_idx,
                       '--json', "$cc_dep/src/main.c");
is($rc, 0, 'AST index resolves -include via compilation dir / -I and macro-computed #include');
like($out, qr/"parsed_files":1\b/, 'initial dep-tracked run parses main.c');
($rc, $out) = run_tool('index', '--mode', 'ast', '--compile-commands',
                       "$cc_dep/build/compile_commands.json", '--index', $dep_idx,
                       '--json', "$cc_dep/src/main.c");
like($out, qr/"reused_files":1\b/, 'unchanged Clang-read headers reuse AST cache');
sleep 1;
write_file("$cc_dep/inc/computed.h", "#define REAL_VAL (10 + 20 + 30)\n");
($rc, $out) = run_tool('index', '--mode', 'ast', '--compile-commands',
                       "$cc_dep/build/compile_commands.json", '--index', $dep_idx,
                       '--json', "$cc_dep/src/main.c");
is($rc, 0, 're-index succeeds after editing macro-computed header');
like($out, qr/"parsed_files":1\b/, 'cache invalidates when header Clang actually read changes');

# 26. Python snippet search & multiline trailing literal end_line
my $py_snip = "$dir/py_snip";
mkdir $py_snip or die "mkdir $py_snip: $!";
write_file("$py_snip/mod.py", <<'PY');
def trailing_doc(items):
    total = 0
    for x in items:
        total += x
    return """
    line one
    line two
    line three
    line four
    """

def compute_py(values, factor):
    """
    compute scaled values (with parens
    """
    # accumulate positive and negative items
    acc = 0
    for y in values:
        w = y * factor
        if w > 10:
            acc += w - 2
        else:
            acc += w + 3
    return acc
PY
($rc, $out) = run_tool('similar', "$py_snip/mod.py:1-10", '--no-cache', '--json',
                       '--min-score', '0.0', $py_snip);
is($rc, 0, 'similar succeeds on Python function ending in multiline docstring');
like($out, qr/"name":"trailing_doc".*"start_line":1,"end_line":10\b/,
     'multiline Python literal preserves closing end_line on unit');
my $py_q = <<'PY';
def target_py(xs, k):
    """
    helper docstring (unclosed
    """
    # comment ignored consistently with Python corpus
    s = 0
    for a in xs:
        b = a * k
        if b > 10:
            s += b - 2
        else:
            s += b + 3
    return s
PY
($rc, $out) = run_tool('search', '--no-cache', '--json', '--min-score', '0.90',
                       '--snippet', $py_q, $py_snip);
is($rc, 0, 'search succeeds on Python snippet with # comment and triple-quoted docstring');
like($out, qr/"name":"compute_py".*"score":1\.0000/,
     'Python snippet tokenization matches indexed Python corpus at score 1.0000');

# 27. ELF symbol extents preserve intentional trailing int3/nop inside st_size
my $elf_ext = "$dir/elf_ext";
mkdir $elf_ext or die "mkdir $elf_ext: $!";
write_file("$elf_ext/trap.s", <<'ASM');
.text
.globl trap_end
.type trap_end, @function
trap_end:
  nop
  int3
.size trap_end, .-trap_end
.p2align 4
.globl helper_after
.type helper_after, @function
helper_after:
  nop
  ret
.size helper_after, .-helper_after
ASM
my $as_rc = system('cc', '-c', "$elf_ext/trap.s", '-o', "$elf_ext/trap.o");
SKIP: {
    skip 'x86 assembler unavailable for ELF extent test', 2 if $as_rc != 0;
    ($rc, $out) = run_tool('bin-similar', "$elf_ext/trap.o:trap_end",
                           '--min-nodes', '1', '--min-score', '0.0', '--json',
                           "$elf_ext/trap.o");
    is($rc, 0, 'bin-similar extracts ELF function ending in intentional int3');
    like($out, qr/"symbol":"trap_end","kind":"obj","instructions":2,"bytes":2\b/,
         'ELF symbol extent keeps exact st_size code and excludes .p2align padding');
}

# 28. diff-check resists color.diff=always and diff.relative=true from subdirs
chdir $git_canon or die "chdir $git_canon: $!";
system('git', 'config', 'color.diff', 'always') == 0 or die "git config color.diff failed";
system('git', 'config', 'color.ui', 'always') == 0 or die "git config color.ui failed";
system('git', 'config', 'diff.relative', 'true') == 0 or die "git config diff.relative failed";
chdir "$git_canon/sub" or die "chdir sub: $!";
($rc, $out) = run_tool('diff-check', '--no-cache', '--min-lines', '4', '--min-score', '0.70', '.');
is($rc, 0, 'diff-check succeeds with color.diff=always and diff.relative=true');
like($out, qr/canon_alpha/, 'diff-check forces plain repo-relative git diff output');
chdir $dir or die "chdir back: $!";

# 29. symlinked header retargeting invalidates cache even with same size/mtime
my $sym_dir = "$dir/sym_dep";
mkdir $sym_dir or die "mkdir $sym_dir: $!";
write_file("$sym_dir/dev.h",  "#define MODE_VAL 111\n");
write_file("$sym_dir/prod.h", "#define MODE_VAL 222\n");
my $fixed_t = time() - 10;
utime($fixed_t, $fixed_t, "$sym_dir/dev.h", "$sym_dir/prod.h");
symlink("$sym_dir/dev.h", "$sym_dir/active.h") or die "symlink: $!";
write_file("$sym_dir/app.c", <<'C');
#include "active.h"
int sym_fn(int x) {
  int s = MODE_VAL;
  for (int i = 0; i < x; i++) s += i;
  return s;
}
C
my $sym_idx = "$sym_dir/sym.idx";
($rc, $out) = run_tool('index', '--mode', 'ast', '--index', $sym_idx, '--json', "$sym_dir/app.c");
is($rc, 0, 'AST index with symlinked header succeeds');
like($out, qr/"parsed_files":1\b/, 'initial symlinked header run parses file');
($rc, $out) = run_tool('index', '--mode', 'ast', '--index', $sym_idx, '--json', "$sym_dir/app.c");
like($out, qr/"reused_files":1\b/, 'unchanged symlinked header reuses cache');
unlink("$sym_dir/active.h") or die "unlink active.h: $!";
symlink("$sym_dir/prod.h", "$sym_dir/active.h") or die "symlink prod: $!";
($rc, $out) = run_tool('index', '--mode', 'ast', '--index', $sym_idx, '--json', "$sym_dir/app.c");
is($rc, 0, 're-index after repointing header symlink succeeds');
like($out, qr/"parsed_files":1\b/, 'repointing header symlink invalidates AST cache');

# 30. cached lexer fallback retries AST when missing header later appears + -include=/-idirafter
my $late_dir = "$dir/late_hdr";
mkdir $late_dir or die "mkdir $late_dir: $!";
mkdir "$late_dir/after" or die "mkdir after: $!";
write_file("$late_dir/late.c", <<'C');
#include "late_gen.h"
int late_fn(int x) {
  int s = LATE_K;
  for (int i = 0; i < x; i++) s += i * 2;
  return s;
}
C
my $late_idx = "$late_dir/late.idx";
($rc, $out) = run_tool('index', '--index', $late_idx, '--json', "$late_dir/late.c");
is($rc, 0, 'initial auto-mode index falls back to lexer when header missing');
write_file("$late_dir/late_gen.h", "#define LATE_K 7\n");
($rc, $out) = run_tool('index', '--index', $late_idx, '--json', "$late_dir/late.c");
is($rc, 0, 're-index succeeds once missing header appears');
like($out, qr/"ast_files":1.*"parsed_files":1\b/,
     'cached lexer fallback upgrades to AST parse when header becomes available');

write_file("$late_dir/after/eq_forced.h", "#define EQ_VAL 5\n");
write_file("$late_dir/eq.c", <<'C');
int eq_fn(int x) {
  int s = EQ_VAL;
  for (int i = 0; i < x; i++) s += i * 3;
  return s;
}
C
write_file("$late_dir/compile_commands.json",
    qq{[{"directory":"$late_dir","command":"cc -idirafter after -include=eq_forced.h -funsigned-char -c eq.c","file":"eq.c"}]\n});
($rc, $out) = run_tool('index', '--mode', 'ast', '--no-cache', '--compile-commands',
                       "$late_dir/compile_commands.json", '--json', "$late_dir/eq.c");
is($rc, 0, 'AST index preserves -idirafter, -include=, and -funsigned-char flags');
like($out, qr/"ast_files":1.*"functions":1\b/, 'forced -include= resolved via -idirafter parses cleanly');

# 31. embedded Python-like text in C comments/strings does not trigger Python snippet mode
my $c_emb = "$dir/c_embed";
mkdir $c_emb or die "mkdir $c_emb: $!";
write_file("$c_emb/embed.c", <<'C');
int emb_calc(const int *arr, int n) {
  int total = 0;
  for (int i = 0; i < n; i++) {
    if (arr[i] > 5) {
      total += arr[i] * 2;
    } else {
      total -= arr[i];
    }
  }
  return total;
}
C
my $c_snip = <<'C';
/*
def fake_py(x):
  return """doc"""
*/
int other_calc(const int *v, int m) {
  int acc = 0;
  for (int j = 0; j < m; j++) {
    if (v[j] > 5) {
      acc += v[j] * 2;
    } else {
      acc -= v[j];
    }
  }
  return acc;
}
C
($rc, $out) = run_tool('search', '--no-cache', '--json', '--min-score', '0.85',
                       '--snippet', $c_snip, $c_emb);
is($rc, 0, 'search succeeds on C snippet with Python-like text inside block comment');
like($out, qr/"name":"emb_calc"/, 'embedded comment text does not misclassify C snippet as Python');

# 32. long ELF section names (>=64 chars), interior labels, and .a archive extents
my $elf_adv = "$dir/elf_adv";
mkdir $elf_adv or die "mkdir $elf_adv: $!";
write_file("$elf_adv/adv.s", <<'ASM');
.section .text.very_long_mangled_section_name_exceeding_sixty_four_bytes_0123456789,"ax",@progbits
.globl long_sec_trap
.type long_sec_trap, @function
long_sec_trap:
  nop
  int3
.size long_sec_trap, .-long_sec_trap
.p2align 4
.text
.globl fn_with_inner_lbl
.type fn_with_inner_lbl, @function
fn_with_inner_lbl:
  nop
inner_lbl_inside_fn:
  nop
  ret
.size fn_with_inner_lbl, .-fn_with_inner_lbl
.p2align 4
ASM
my $adv_rc = system('cc', '-c', "$elf_adv/adv.s", '-o', "$elf_adv/adv.o");
my $ar_rc = ($adv_rc == 0) ? system('ar', 'rcs', "$elf_adv/libadv.a", "$elf_adv/adv.o") : 1;
SKIP: {
    skip 'x86 assembler/ar unavailable for advanced ELF test', 6 if $adv_rc != 0 || $ar_rc != 0;
    ($rc, $out) = run_tool('bin-similar', "$elf_adv/adv.o:long_sec_trap",
                           '--min-nodes', '1', '--min-score', '0.0', '--json',
                           "$elf_adv/adv.o");
    is($rc, 0, 'bin-similar succeeds on ELF function in >64-char section');
    like($out, qr/"symbol":"long_sec_trap","kind":"obj","instructions":2,"bytes":2\b/,
         'long ELF section name preserves exact st_size extent');

    ($rc, $out) = run_tool('bin-similar', "$elf_adv/adv.o:fn_with_inner_lbl",
                           '--min-nodes', '1', '--min-score', '0.0', '--json',
                           "$elf_adv/adv.o");
    is($rc, 0, 'bin-similar succeeds on ELF function containing interior label');
    like($out, qr/"symbol":"fn_with_inner_lbl","kind":"obj","instructions":3\b/,
         'interior non-function label stays inside active ELF function');

    ($rc, $out) = run_tool('bin-similar', "$elf_adv/libadv.a:long_sec_trap",
                           '--min-nodes', '1', '--min-score', '0.0', '--json',
                           "$elf_adv/libadv.a");
    is($rc, 0, 'bin-similar succeeds on .a archive member');
    like($out, qr/"symbol":"long_sec_trap","kind":"obj","instructions":2,"bytes":2\b/,
         'ELF symbol extents are loaded for static .a archive members');
}

# 33. LLVM IR extraction excludes #included header functions (C static inline and C++ STL)
my $ir_inc = "$dir/ir_inc";
mkdir $ir_inc or die "mkdir $ir_inc: $!";
write_file("$ir_inc/shared.h", <<'H');
static inline int shared_header_loop(int x) {
  int s = 0;
  for (int i = 0; i < x; i++) {
    if (i % 2 == 0) s += i * 3;
    else s -= i * 2;
  }
  return s;
}
H
write_file("$ir_inc/one.c", <<'C');
#include "shared.h"
int only_one(int n) {
  int a = shared_header_loop(n);
  return a * 5 + 1;
}
C
write_file("$ir_inc/two.c", <<'C');
#include "shared.h"
int only_two(int n) {
  int r = shared_header_loop(n);
  for (int i = 0; i < n; i++) {
    if (r > 100) r ^= i;
    else r += i * 7;
  }
  return r;
}
C
($rc, $out) = run_tool('bin-dupes', '--min-nodes', '5', '--min-score', '0.85',
                       "$ir_inc/one.c", "$ir_inc/two.c");
is($rc, 0, 'bin-dupes succeeds on C files sharing a static inline header');
unlike($out, qr/shared_header_loop/,
       'LLVM IR extraction filters out #included static inline header functions');

# 34. diff-check ignores added "++ " lines inside hunks (rendered as "+++ ...")
my $git_plus = "$dir/git_plus";
mkdir $git_plus or die "mkdir $git_plus: $!";
write_file("$git_plus/plus.c", <<'C');
int first_fn(int x) {
  int c = x;
  return c;
}
int dup_a(const int *a, int n) {
  int s = 0;
  for (int i = 0; i < n; i++) {
    if (a[i] > 0) s += a[i] * 5;
    else s -= a[i] * 2;
  }
  return s;
}
int dup_b(const int *b, int m) {
  int t = 0;
  for (int j = 0; j < m; j++) {
    if (b[j] > 0) t += b[j] * 5;
    else t -= b[j] * 2;
  }
  return t;
}
C
chdir $git_plus or die "chdir $git_plus: $!";
system('git', 'init', '-q') == 0 or die "git init failed";
system('git', 'config', 'user.email', 'test@example.com') == 0 or die "git config email failed";
system('git', 'config', 'user.name', 'Test User') == 0 or die "git config name failed";
system('git', 'add', 'plus.c') == 0 or die "git add failed";
system('git', 'commit', '-q', '-m', 'init') == 0 or die "git commit failed";
write_file("$git_plus/plus.c", <<'C');
int first_fn(int x) {
  int c = x;
++ c;
  return c;
}
int dup_a(const int *a, int n) {
  int s = 1;
  for (int i = 0; i < n; i++) {
    if (a[i] > 0) s += a[i] * 5;
    else s -= a[i] * 2;
  }
  return s;
}
int dup_b(const int *b, int m) {
  int t = 0;
  for (int j = 0; j < m; j++) {
    if (b[j] > 0) t += b[j] * 5;
    else t -= b[j] * 2;
  }
  return t;
}
C
($rc, $out) = run_tool('diff-check', '--no-cache', '--min-lines', '4', '--min-score', '0.70', '.');
is($rc, 0, 'diff-check succeeds when an earlier hunk adds a line starting with "++ "');
like($out, qr/dup_a/, 'added "++ " line does not clear cur_file for subsequent hunks');
chdir $dir or die "chdir back: $!";

# 35. -isystem-after flag is preserved and not mangled into -isystem <dir>/-after
my $isa_dir = "$dir/isys_after";
mkdir $isa_dir or die "mkdir $isa_dir: $!";
mkdir "$isa_dir/sysafter" or die "mkdir sysafter: $!";
write_file("$isa_dir/sysafter/after_hdr.h", "#define AFTER_K 42\n");
write_file("$isa_dir/isa.c", <<'C');
#include <after_hdr.h>
int isa_fn(int n) {
  int s = AFTER_K;
  for (int i = 0; i < n; i++) s += i * 2;
  return s;
}
C
write_file("$isa_dir/compile_commands.json",
    qq{[{"directory":"$isa_dir","command":"cc -isystem-after sysafter -c isa.c","file":"isa.c"}]\n});
($rc, $out) = run_tool('index', '--mode', 'ast', '--no-cache', '--compile-commands',
                       "$isa_dir/compile_commands.json", '--json', "$isa_dir/isa.c");
is($rc, 0, 'AST index preserves -isystem-after cleanly');
like($out, qr/"ast_files":1.*"functions":1\b/, '-isystem-after resolves header without mangling flag');

# 36. Python snippet with floor division // in control header stays in Python mode
my $py_div = "$dir/py_div";
mkdir $py_div or die "mkdir $py_div: $!";
write_file("$py_div/div.py", <<'PY');
def half_sum(items):
    total = 0
    for x in items:
        if x // 2:
            # accumulate scaled halves
            total += x // 2
        else:
            total += 1
    return total
PY
my $py_div_q = <<'PY';
for v in values:
    if v // 2:
        # keep comment ignored in Python mode
        acc += v // 2
    else:
        acc += 1
PY
($rc, $out) = run_tool('search', '--no-cache', '--min-nodes', '10', '--json',
                       '--min-score', '0.50', '--snippet', $py_div_q, $py_div);
is($rc, 0, 'search succeeds on Python snippet with // floor division in if-header');
like($out, qr/"name":"half_sum"/, 'Python // operator does not trigger C++ comment cutoff');

# 37. Nested block/loop echo suppression in dupes and clusters
my $nest_dir = "$dir/nested_echo";
mkdir $nest_dir or die "mkdir $nest_dir: $!";
write_file("$nest_dir/pools.c", <<'C');
int str_pool_compact(int *buf, int n, int lim) {
  int out = 0;
  for (int i = 0; i < n; i++) {
    int acc = 0;
    for (int j = 0; j < lim; j++) {
      if (buf[i] + j > 10) {
        acc += buf[i] * 3 + j;
      } else {
        acc -= buf[i] * 2 - j;
      }
    }
    if (acc > 0) {
      buf[out++] = acc;
    }
  }
  return out;
}

int items_pool_compact(int *arr, int len, int cap) {
  int dst = 0;
  for (int a = 0; a < len; a++) {
    int sum = 0;
    for (int b = 0; b < cap; b++) {
      if (arr[a] + b > 10) {
        sum += arr[a] * 3 + b;
      } else {
        sum -= arr[a] * 2 - b;
      }
    }
    if (sum > 0) {
      arr[dst++] = sum;
    }
  }
  return dst;
}
C
($rc, $out) = run_tool('dupes', '--no-cache', '--min-lines', '5', '--min-score', '0.80',
                       '--json', "$nest_dir/pools.c");
is($rc, 0, 'dupes succeeds on functions with nested loops');
like($out, qr/"name":"str_pool_compact".*"name":"items_pool_compact"/,
     'dupes keeps the enclosing function pair');
unlike($out, qr/"kind":"loop"/,
       'dupes suppresses nested loop echoes contained inside reported function pair');

($rc, $out) = run_tool('clusters', '--no-cache', '--min-lines', '5', '--min-score', '0.80',
                       '--json', "$nest_dir/pools.c");
is($rc, 0, 'clusters succeeds on functions with nested loops');
like($out, qr/"name":"str_pool_compact".*"name":"items_pool_compact"/,
     'clusters keeps the enclosing function cluster');
unlike($out, qr/"kind":"loop"/,
       'clusters suppresses nested loop echo clusters enclosed by parent cluster');

# 38. bin-dupes --exclude and DWARF file:line dedup (.pic.o and shared headers)
my $bd_dir = "$dir/bin_dwarf";
mkdir $bd_dir or die "mkdir $bd_dir: $!";
write_file("$bd_dir/common_heap.h", <<'H');
static inline int heapify_down(int *h, int n, int idx) {
  int swaps = 0;
  while (idx * 2 + 1 < n) {
    int child = idx * 2 + 1;
    if (child + 1 < n && h[child + 1] < h[child]) child++;
    if (h[idx] <= h[child]) break;
    int tmp = h[idx];
    h[idx] = h[child];
    h[child] = tmp;
    idx = child;
    swaps++;
  }
  return swaps;
}
H
write_file("$bd_dir/mod_a.c", <<'C');
#include "common_heap.h"
int mod_a_run(int *h, int n) { return heapify_down(h, n, 0); }
int clone_a(const int *x, int n) {
  int s = 0;
  for (int i = 0; i < n; i++) {
    if (x[i] > 7) s += x[i] * 3 + 1;
    else s -= x[i] * 2 - 5;
  }
  return s;
}
C
write_file("$bd_dir/mod_b.c", <<'C');
#include "common_heap.h"
int mod_b_run(int *h, int n) { return heapify_down(h, n, 0); }
int clone_b(const int *y, int m) {
  int t = 0;
  for (int j = 0; j < m; j++) {
    if (y[j] > 7) t += y[j] * 3 + 1;
    else t -= y[j] * 2 - 5;
  }
  return t;
}
C
my $bd_rc =
    system('cc', '-g', '-O0', '-c', "$bd_dir/mod_a.c", '-o', "$bd_dir/mod_a.o") == 0 &&
    system('cc', '-g', '-O0', '-fPIC', '-c', "$bd_dir/mod_a.c", '-o', "$bd_dir/mod_a.pic.o") == 0 &&
    system('cc', '-g', '-O0', '-c', "$bd_dir/mod_b.c", '-o', "$bd_dir/mod_b.o") == 0;
SKIP: {
    skip 'C compiler unavailable for DWARF bin-dupes test', 5 unless $bd_rc;
    ($rc, $out) = run_tool('bin-dupes', '--min-nodes', '10', '--min-score', '0.85', '--json',
                           "$bd_dir/mod_a.o", "$bd_dir/mod_a.pic.o", "$bd_dir/mod_b.o");
    is($rc, 0, 'bin-dupes succeeds with -g .o and .pic.o files');
    unlike($out, qr/"symbol":"heapify_down"/,
           'DWARF file:line dedup filters shared-header static inline instantiations');
    unlike($out, qr/\{"file":"[^"]*mod_a\.o","symbol":"clone_a"[^{}]*\},"b":\{"file":"[^"]*mod_a\.pic\.o","symbol":"clone_a"/,
           'DWARF file:line dedup filters same-source .o vs .pic.o pairs');
    like($out, qr/"symbol":"clone_a".*"symbol":"clone_b"|"symbol":"clone_b".*"symbol":"clone_a"/,
         'bin-dupes still surfaces true clones from distinct source locations');

    ($rc, $out) = run_tool('bin-dupes', '--exclude', '*.pic.o', '--min-nodes', '10',
                           '--min-score', '0.85', '--json',
                           "$bd_dir/mod_a.o", "$bd_dir/mod_a.pic.o", "$bd_dir/mod_b.o");
    unlike($out, qr/mod_a\.pic\.o/, '--exclude filters matching positional object paths');
}

# 39. diff-check filters tiny field-assignment stub false positives
my $stub_dir = "$dir/git_stub";
mkdir $stub_dir or die "mkdir $stub_dir: $!";
write_file("$stub_dir/stubs.c", <<'C');
typedef struct { int a, b, c, d, e, f, g, h; } cfg_a_t;
typedef struct { int p, q, r, s, t, u, v, w; } cfg_b_t;
void init_cfg_a(cfg_a_t *x) {
  x->a = 0;
  x->b = 0;
  x->c = 0;
  x->d = 0;
  x->e = 0;
  x->f = 0;
  x->g = 0;
  x->h = 0;
}
C
chdir $stub_dir or die "chdir $stub_dir: $!";
system('git', 'init', '-q') == 0 or die "git init failed";
system('git', 'config', 'user.email', 'test@example.com') == 0 or die;
system('git', 'config', 'user.name', 'Test User') == 0 or die;
system('git', 'add', 'stubs.c') == 0 or die;
system('git', 'commit', '-q', '-m', 'init') == 0 or die;
write_file("$stub_dir/stubs.c", <<'C');
typedef struct { int a, b, c, d, e, f, g, h; } cfg_a_t;
typedef struct { int p, q, r, s, t, u, v, w; } cfg_b_t;
void init_cfg_a(cfg_a_t *x) {
  x->a = 0;
  x->b = 0;
  x->c = 0;
  x->d = 0;
  x->e = 0;
  x->f = 0;
  x->g = 0;
  x->h = 0;
}
void init_cfg_b(cfg_b_t *y) {
  y->p = 0;
  y->q = 0;
  y->r = 0;
  y->s = 0;
  y->t = 0;
  y->u = 0;
  y->v = 0;
  y->w = 0;
}
C
($rc, $out) = run_tool('diff-check', '--no-cache', '--json', 'stubs.c');
is($rc, 0, 'diff-check succeeds on field-assignment stubs');
is($out, "[]\n", 'diff-check suppresses repetitive field-assignment stub false positives');
chdir $dir or die "chdir back: $!";

# 40. Same-file ranking bonus puts same-TU duplicates above equal-sized cross-file pairs
my $sf_dir = "$dir/same_file_rank";
mkdir $sf_dir or die "mkdir $sf_dir: $!";
write_file("$sf_dir/alpha.c", <<'C');
int same_one(const int *a, int n) {
  int s = 0;
  for (int i = 0; i < n; i++) {
    if (a[i] > 10) s += a[i] * 3 + 1;
    else s -= a[i] * 2 - 4;
  }
  return s;
}
int same_two(const int *b, int m) {
  int t = 0;
  for (int j = 0; j < m; j++) {
    if (b[j] > 10) t += b[j] * 3 + 1;
    else t -= b[j] * 2 - 4;
  }
  return t;
}
C
write_file("$sf_dir/beta.c", <<'C');
int cross_one(const int *c, int k) {
  int r = 0;
  for (int p = 0; p < k; p++) {
    if (c[p] > 10) r += c[p] * 3 + 1;
    else r -= c[p] * 2 - 4;
  }
  return r;
}
C
($rc, $out) = run_tool('dupes', '--no-cache', '--min-lines', '5', '--min-score', '0.85',
                       '--top', '1', '--json', "$sf_dir/alpha.c", "$sf_dir/beta.c");
is($rc, 0, 'dupes succeeds on same-file vs cross-file ranking test');
like($out, qr/"name":"same_one".*"name":"same_two"|"name":"same_two".*"name":"same_one"/,
     'same-file duplicate pair ranks ahead of equal-sized cross-file pair');

# 41. --help prints usage: vub_code and documents --exclude
my $help_out = `"$tool" --help 2>&1`;
my $help_rc = $? >> 8;
is($help_rc, 0, '--help exits 0');
like($help_out, qr/usage: vub_code /, '--help uses vub_code binary name with underscore');
like($help_out, qr/--exclude <glob>/, '--help documents --exclude option');

# 42. CI --fail-on-score does not hide a child match that crosses the gate while its parent does not
my $ci_nest = "$dir/ci_nest";
mkdir $ci_nest or die "mkdir $ci_nest: $!";
write_file("$ci_nest/gate.c", <<'C');
int outer_one(int *a, int n, int bias) {
  int total = bias + 1;
  for (int i = 0; i < n; i++) {
    int v = a[i] * 7 + 3;
    if (v > 50) {
      total += v - 11;
    } else if (v < -50) {
      total -= v + 9;
    } else {
      total ^= v * 2;
    }
  }
  return total;
}

int outer_two(int *b, int m, int bias) {
  int res = 0;
  if (bias > 0) {
    res = bias * 3;
  }
  for (int j = 0; j < m; j++) {
    int w = b[j] * 7 + 3;
    if (w > 50) {
      res += w - 11;
    } else if (w < -50) {
      res -= w + 9;
    } else {
      res ^= w * 2;
    }
  }
  return res + 2;
}
C
($rc, $out) = run_tool('dupes', '--no-cache', '--min-lines', '5', '--min-score', '0.75',
                       '--fail-on-score', '0.99', '--json', "$ci_nest/gate.c");
is($rc, 2, 'dupes --fail-on-score exits 2 when nested loop crosses threshold even if parent does not');
like($out, qr/"kind":"loop"/,
     'CI-failing nested match stays visible when parent pair is below fail-on-score');

# 43. diff-check scales diversity penalty to --dim
chdir $git_plus or die "chdir $git_plus: $!";
($rc, $out) = run_tool('diff-check', '--no-cache', '--dim', '16', '--min-lines', '4',
                       '--min-score', '0.70', '.');
is($rc, 0, 'diff-check succeeds with small --dim 16');
like($out, qr/dup_a/, 'diversity penalty scales with --dim instead of wiping out matches at --dim 16');
chdir $dir or die "chdir back: $!";

# 44. bin-dupes distinguishes symbols on same DWARF line and expands k past >16 same-origin copies
my $bd_adv = "$dir/bin_dwarf_adv";
mkdir $bd_adv or die "mkdir $bd_adv: $!";
write_file("$bd_adv/same_line.c", <<'C');
#define MAKE_TWO(A, B) \
  int A(const int *x, int n) { int s = 0; for (int i = 0; i < n; i++) { if (x[i] > 5) s += x[i] * 3 + 1; else s -= x[i] * 2 - 4; } return s; } \
  int B(const int *y, int m) { int t = 0; for (int j = 0; j < m; j++) { if (y[j] > 5) t += y[j] * 3 + 1; else t -= y[j] * 2 - 4; } return t; }
MAKE_TWO(macro_clone_a, macro_clone_b)
C
my $sl_ok = system('cc', '-g', '-O0', '-c', "$bd_adv/same_line.c", '-o', "$bd_adv/same_line.o") == 0;
my @many_objs;
if ($sl_ok) {
    write_file("$bd_adv/shared_many.h", <<'H');
static inline int shared_many_fn(const int *x, int n) {
  int s = 0;
  for (int i = 0; i < n; i++) {
    if (x[i] > 5) s += x[i] * 3 + 1;
    else s -= x[i] * 2 - 4;
  }
  return s;
}
H
    for my $idx (1 .. 18) {
        write_file("$bd_adv/u_$idx.c", qq{#include "shared_many.h"\nint call_$idx(const int *p, int n) { return shared_many_fn(p, n) + $idx; }\n});
        my $obj = "$bd_adv/u_$idx.o";
        $sl_ok = 0 if system('cc', '-g', '-O0', '-c', "$bd_adv/u_$idx.c", '-o', $obj) != 0;
        push @many_objs, $obj;
    }
    write_file("$bd_adv/distinct_clone.c", <<'C');
int distinct_clone_fn(const int *y, int m) {
  int t = 0;
  for (int j = 0; j < m; j++) {
    if (y[j] > 5) t += y[j] * 3 + 1;
    else t -= y[j] * 2 - 4;
  }
  return t;
}
C
    $sl_ok = 0 if system('cc', '-g', '-O0', '-c', "$bd_adv/distinct_clone.c", '-o', "$bd_adv/distinct_clone.o") != 0;
    push @many_objs, "$bd_adv/distinct_clone.o";
}
SKIP: {
    skip 'C compiler unavailable for advanced DWARF bin-dupes test', 4 unless $sl_ok;
    ($rc, $out) = run_tool('bin-dupes', '--min-nodes', '10', '--min-score', '0.85', '--json',
                           "$bd_adv/same_line.o");
    is($rc, 0, 'bin-dupes succeeds on two symbols sharing one DWARF source line');
    like($out, qr/"symbol":"macro_clone_a".*"symbol":"macro_clone_b"|"symbol":"macro_clone_b".*"symbol":"macro_clone_a"/,
         'distinct symbols on the same DWARF source line are not suppressed');

    ($rc, $out) = run_tool('bin-dupes', '--min-nodes', '10', '--min-score', '0.85', '--json',
                           @many_objs);
    is($rc, 0, 'bin-dupes succeeds with 18 same-origin shared-header copies');
    like($out, qr/"symbol":"distinct_clone_fn"/,
         'bin-dupes expands k past >16 same-origin copies to find distinct-origin clones');
}

# 45. LLVM IR extraction preserves #line-remapped generated functions
my $gen_dir = "$dir/gen_ir";
mkdir $gen_dir or die "mkdir $gen_dir: $!";
write_file("$gen_dir/gen_a.c", <<'C');
#line 10 "parser_a.y"
int gen_eval_a(const int *a, int n) {
  int s = 0;
  for (int i = 0; i < n; i++) {
    if (a[i] > 3) s += a[i] * 5 + 1;
    else s -= a[i] * 2 - 3;
  }
  return s;
}
C
write_file("$gen_dir/gen_b.c", <<'C');
#line 10 "parser_b.y"
int gen_eval_b(const int *b, int m) {
  int t = 0;
  for (int j = 0; j < m; j++) {
    if (b[j] > 3) t += b[j] * 5 + 1;
    else t -= b[j] * 2 - 3;
  }
  return t;
}
C
($rc, $out) = run_tool('bin-dupes', '--min-nodes', '10', '--min-score', '0.85', '--json',
                       "$gen_dir/gen_a.c", "$gen_dir/gen_b.c");
is($rc, 0, 'bin-dupes succeeds on #line-remapped generated C files');
like($out, qr/"symbol":"gen_eval_a".*"symbol":"gen_eval_b"|"symbol":"gen_eval_b".*"symbol":"gen_eval_a"/,
     'LLVM IR filter preserves generated functions with #line remapped source locations');

# 46. -idirafter does not shadow standard system headers for -include
my $sys_dir = "$dir/sys_order";
mkdir $sys_dir or die "mkdir $sys_dir: $!";
mkdir "$sys_dir/compat" or die "mkdir compat: $!";
write_file("$sys_dir/compat/stdbool.h", "#error compat polyfill must not shadow system stdbool.h\n");
write_file("$sys_dir/app.c", <<'C');
bool check_flag(int x) {
  bool ok = false;
  for (int i = 0; i < x; i++) {
    if (i > 3) ok = true;
  }
  return ok;
}
C
write_file("$sys_dir/compile_commands.json",
    qq{[{"directory":"$sys_dir","command":"cc -idirafter compat -include stdbool.h -c app.c","file":"app.c"}]\n});
($rc, $out) = run_tool('index', '--mode', 'ast', '--no-cache', '--compile-commands',
                       "$sys_dir/compile_commands.json", '--json', "$sys_dir/app.c");
is($rc, 0, 'AST index succeeds when -idirafter has a fallback stdbool.h');
like($out, qr/"ast_files":1.*"functions":1\b/,
     'system stdbool.h wins over -idirafter compat fallback for -include');

# 47. diff-check CI gate stays independent of --top 1
chdir $git_plus or die "chdir $git_plus: $!";
($rc, $out) = run_tool('diff-check', '--no-cache', '--top', '1', '--min-lines', '4',
                       '--min-score', '0.70', '--fail-on-score', '0.85', '.');
is($rc, 2, 'diff-check --top 1 --fail-on-score still exits 2 on real duplicate');
chdir $dir or die "chdir back: $!";

# 48. -working-directory isolates deferred -include from unrelated files in vub_code CWD
my $wd_dir = "$dir/wd_iso";
mkdir $wd_dir or die "mkdir $wd_dir: $!";
mkdir "$wd_dir/build" or die "mkdir build: $!";
mkdir "$wd_dir/after" or die "mkdir after: $!";
mkdir "$wd_dir/run_cwd" or die "mkdir run_cwd: $!";
write_file("$wd_dir/run_cwd/def_hdr.h", "#error stray CWD header must not shadow compilation dir\n");
write_file("$wd_dir/after/def_hdr.h", "#define WD_MAGIC 77\n");
write_file("$wd_dir/src_wd.c", <<'C');
int wd_fn(int n) {
  int s = WD_MAGIC;
  for (int i = 0; i < n; i++) s += i * 2;
  return s;
}
C
write_file("$wd_dir/build/compile_commands.json",
    qq{[{"directory":"$wd_dir/build","command":"cc -idirafter ../after -include def_hdr.h -c ../src_wd.c","file":"../src_wd.c"}]\n});
chdir "$wd_dir/run_cwd" or die "chdir run_cwd: $!";
($rc, $out) = run_tool('index', '--mode', 'ast', '--no-cache', '--compile-commands',
                       "$wd_dir/build/compile_commands.json", '--json', "$wd_dir/src_wd.c");
is($rc, 0, 'AST index ignores stray header in vub_code CWD via -working-directory');
like($out, qr/"ast_files":1.*"functions":1\b/,
     'deferred -include resolves from compilation dir / -idirafter instead of vub_code CWD');
chdir $dir or die "chdir back: $!";

# 49. Physical #line ownership: main .c with #line "*.inc" preserved, header with #line "*.c" excluded
my $phys_dir = "$dir/phys_line";
mkdir $phys_dir or die "mkdir $phys_dir: $!";
write_file("$phys_dir/hdr_line.h", <<'H');
#line 10 "header_pretend_source.c"
static inline int hdr_remapped_fn(const int *a, int n) {
  int s = 0;
  for (int i = 0; i < n; i++) {
    if (a[i] > 4) s += a[i] * 7 + 1;
    else s -= a[i] * 3 - 2;
  }
  return s;
}
H
write_file("$phys_dir/main_a.c", <<'C');
#include "hdr_line.h"
#line 20 "rules_gen.inc"
int main_inc_a(const int *a, int n) {
  int s = hdr_remapped_fn(a, n);
  for (int i = 0; i < n; i++) {
    if (a[i] > 9) s += a[i] * 5 + 3;
    else s -= a[i] * 2 - 1;
  }
  return s;
}
C
write_file("$phys_dir/main_b.c", <<'C');
#include "hdr_line.h"
#line 20 "rules_gen_b.inc"
int main_inc_b(const int *b, int m) {
  int t = hdr_remapped_fn(b, m);
  for (int j = 0; j < m; j++) {
    if (b[j] > 9) t += b[j] * 5 + 3;
    else t -= b[j] * 2 - 1;
  }
  return t;
}
C
($rc, $out) = run_tool('bin-dupes', '--min-nodes', '10', '--min-score', '0.85', '--json',
                       "$phys_dir/main_a.c", "$phys_dir/main_b.c");
is($rc, 0, 'bin-dupes succeeds on physical #line ownership test');
like($out, qr/"symbol":"main_inc_a".*"symbol":"main_inc_b"|"symbol":"main_inc_b".*"symbol":"main_inc_a"/,
     'physical #line "*.inc" inside main .c is preserved');
unlike($out, qr/"symbol":"hdr_remapped_fn"/,
       '#line "*.c" inside an #included header does not leak into main TU');

# 50. Long (>130-char) distinct symbols on same DWARF line stay distinct via full sym_hash
my $long_sym_dir = "$dir/long_sym";
mkdir $long_sym_dir or die "mkdir $long_sym_dir: $!";
my $pfx = 'very_long_shared_linkage_prefix_' . ('x' x 105);
write_file("$long_sym_dir/long.c", <<"C");
#define MAKE_LONG(A, B) \\
  int A(const int *x, int n) { int s = 0; for (int i = 0; i < n; i++) { if (x[i] > 5) s += x[i] * 3 + 1; else s -= x[i] * 2 - 4; } return s; } \\
  int B(const int *y, int m) { int t = 0; for (int j = 0; j < m; j++) { if (y[j] > 5) t += y[j] * 3 + 1; else t -= y[j] * 2 - 4; } return t; }
MAKE_LONG(${pfx}_alpha, ${pfx}_beta)
C
my $ls_ok = system('cc', '-g', '-O0', '-c', "$long_sym_dir/long.c", '-o', "$long_sym_dir/long.o") == 0;
SKIP: {
    skip 'C compiler unavailable for long-symbol DWARF test', 2 unless $ls_ok;
    ($rc, $out) = run_tool('bin-dupes', '--min-nodes', '10', '--min-score', '0.85', '--json',
                           "$long_sym_dir/long.o");
    is($rc, 0, 'bin-dupes succeeds on >130-char symbols sharing a DWARF line');
    like($out, qr/"score":1\.0000/,
         'untruncated sym_hash distinguishes >127-char symbols on the same DWARF source line');
}

sub run_tool_err {
    my (@args) = @_;
    my $err_file = "$dir/stderr_capture.txt";
    unlink $err_file;
    my $pid = open my $pipe, '-|';
    die "fork failed: $!" unless defined $pid;
    if ($pid == 0) {
        open STDERR, '>', $err_file or die "redir stderr: $!";
        exec $tool, @args or die "exec failed: $!";
    }
    local $/;
    my $stdout = <$pipe>;
    close $pipe;
    my $code = $? >> 8;
    my $stderr = '';
    if (open my $efh, '<', $err_file) {
        $stderr = <$efh>;
        close $efh;
    }
    return ($code, defined $stdout ? $stdout : '', defined $stderr ? $stderr : '');
}

# 51. Lexer-fallback cache hit on repeat runs + --explain-fallback diagnostic
{
local $ENV{VUB_TS_GRAMMAR_DIR} = 'none';
my $fb_dir = "$dir/fb_cache";
mkdir $fb_dir or die "mkdir $fb_dir: $!";
write_file("$fb_dir/miss.c", <<'C');
#include "not_yet_present.h"
int fb_fn(int n) {
  int s = MAGIC_OFF;
  for (int i = 0; i < n; i++) {
    s += i * 3;
  }
  return s;
}
C
my $fb_idx = "$fb_dir/fb.idx";
my $err = '';
($rc, $out, $err) = run_tool_err('index', '--index', $fb_idx, "$fb_dir/miss.c");
is($rc, 0, 'initial lexer-fallback index succeeds');
like($out, qr/1 lexer; 0 cached, 1 parsed/, 'first run parses missing-header file in lexer mode');
like($err, qr/fell back to lexer mode.*--explain-fallback/, 'first run prints fallback hint to stderr');

($rc, $out, $err) = run_tool_err('index', '--index', $fb_idx, '--json', "$fb_dir/miss.c");
is($rc, 0, 'second lexer-fallback index succeeds');
like($out, qr/"lexer_files":1,"reused_files":1,"parsed_files":0/,
     'cached lexer-fallback file reuses cache instead of retrying Clang');

($rc, $out, $err) = run_tool_err('index', '--index', $fb_idx, '--explain-fallback', '--json', "$fb_dir/miss.c");
is($rc, 0, '--explain-fallback succeeds on cached lexer-fallback file');
like($err, qr/fallback:.*miss\.c:.*not_yet_present\.h/,
     '--explain-fallback prints clang error diagnostic even for cached fallback');

write_file("$fb_dir/not_yet_present.h", "#define MAGIC_OFF 9\n");
($rc, $out, $err) = run_tool_err('index', '--index', $fb_idx, '--json', "$fb_dir/miss.c");
is($rc, 0, 're-index succeeds after missing header appears');
like($out, qr/"ast_files":1.*"parsed_files":1/,
     'cached lexer-fallback file still upgrades to AST when missing header appears');
}

# 52. #ifdef-collapsed 1-statement wrappers do not inflate active LOC or savings
my $ifdef_dir = "$dir/ifdef_loc";
mkdir $ifdef_dir or die "mkdir $ifdef_dir: $!";
write_file("$ifdef_dir/wrappers.c", <<'C');
extern int raw_send(int fd, const void *buf, int len);
extern int raw_write(int fd, const void *buf, int len);

int socket_write_wrap(int fd, const void *buf, int len) {
#ifdef NEVER_DEFINED_WIN32
  int a = len + 1;
  int b = a * 2;
  int c = b - 3;
  int d = c + 4;
  int e = d * 5;
  int f = e - 6;
  int g = f + 7;
  int h = g * 8;
  int k = h - 9;
  int m = k + 10;
  int n = m * 11;
  int p = n - 12;
  int q = p + 13;
  int r = q * 14;
  int s = r - 15;
  int t = s + 16;
  int u = t * 17;
  int v = u - 18;
  int w = v + 19;
  int x = w * 20;
  return x;
#else
  return raw_send(fd, buf, len);
#endif
}

int tun_write_wrap(int fd, const void *buf, int len) {
#ifdef NEVER_DEFINED_WIN32
  int a = len + 1;
  int b = a * 2;
  int c = b - 3;
  int d = c + 4;
  int e = d * 5;
  int f = e - 6;
  int g = f + 7;
  int h = g * 8;
  int k = h - 9;
  int m = k + 10;
  int n = m * 11;
  int p = n - 12;
  int q = p + 13;
  int r = q * 14;
  int s = r - 15;
  int t = s + 16;
  int u = t * 17;
  int v = u - 18;
  int w = v + 19;
  int x = w * 20;
  return x;
#else
  return raw_write(fd, buf, len);
#endif
}
C
($rc, $out) = run_tool('dupes', '--no-cache', '--min-lines', '8', '--min-score', '0.85', '--json', "$ifdef_dir/wrappers.c");
is($rc, 0, 'dupes succeeds on #ifdef-collapsed wrapper fixture');
unlike($out, qr/socket_write_wrap/, '#ifdef-collapsed 1-statement wrapper is filtered by active AST LOC');

# 53. Flat C99 designated-initializer structs & long variadic calls do not cause false dupes
my $flat_dir = "$dir/flat_noise";
mkdir $flat_dir or die "mkdir $flat_dir: $!";
write_file("$flat_dir/flat.c", <<'C');
#include <stdio.h>
typedef struct {
  int f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12;
} big_cfg_t;

int plan_job(const int *arr, int n, big_cfg_t *out) {
  int sum = 0;
  for (int i = 0; i < n; i++) {
    if (arr[i] > 10) {
      sum += arr[i] * 3;
    } else {
      sum -= arr[i];
    }
  }
  big_cfg_t cfg = {
    .f1 = sum, .f2 = n, .f3 = 1, .f4 = 2,
    .f5 = 3, .f6 = 4, .f7 = 5, .f8 = 6,
    .f9 = 7, .f10 = 8, .f11 = 9, .f12 = 10
  };
  *out = cfg;
  return sum;
}

int dispatch_worker(int mode, int seed, big_cfg_t *out) {
  int res = seed;
  while (res > 0) {
    switch (mode & 3) {
      case 0: res = res / 2 - 1; break;
      case 1: res = res - 7; break;
      default: res = 0; break;
    }
    mode++;
  }
  big_cfg_t cfg = {
    .f1 = res, .f2 = mode, .f3 = 11, .f4 = 12,
    .f5 = 13, .f6 = 14, .f7 = 15, .f8 = 16,
    .f9 = 17, .f10 = 18, .f11 = 19, .f12 = 20
  };
  *out = cfg;
  return mode;
}

void emit_stats_a(FILE *fp, const int *v, int n) {
  int hi = 0;
  for (int i = 0; i < n; i++) {
    if (v[i] > hi) hi = v[i];
  }
  fprintf(fp, "%d %d %d %d %d %d %d %d %d %d\n",
          hi, n, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
}

void emit_stats_b(FILE *fp, int code, int a, int b) {
  int tag = 0;
  switch (code) {
    case 1: tag = a + b; break;
    case 2: tag = a - b; break;
    case 3: tag = a * b; break;
    default: tag = -1; break;
  }
  fprintf(fp, "%d %d %d %d %d %d %d %d %d %d\n",
          tag, code, a, b, a + 1, b + 1, a + 2, b + 2, a + 3, b + 3);
}
C
($rc, $out) = run_tool('dupes', '--no-cache', '--kind', 'fn', '--min-lines', '8', '--min-score', '0.85', '--json', "$flat_dir/flat.c");
is($rc, 0, 'dupes succeeds on designated-initializer and variadic fprintf fixture');
unlike($out, qr/plan_job.*dispatch_worker|dispatch_worker.*plan_job/,
       'down-weighted designated-initializer structs do not falsely pair unrelated functions');
unlike($out, qr/emit_stats_a.*emit_stats_b|emit_stats_b.*emit_stats_a/,
       'down-weighted trailing variadic fprintf arguments do not falsely pair unrelated functions');

# 54. sketch infers target files without repo path, preserves cache, and handles divergence cleanly
my $sk_dir = "$dir/sketch_ux";
mkdir $sk_dir or die "mkdir $sk_dir: $!";
write_file("$sk_dir/div.c", <<'C');
int policy_alpha(int a, int b, int c) {
  int acc = a + b;
  if (acc > 10 && c != 0) {
    acc = acc * 2 - c;
  } else {
    acc += 5;
  }
  for (int i = 0; i < c; i++) {
    acc += i * a;
  }
  return acc;
}

int policy_beta(int x, int y, int z) {
  int res = x - y;
  while (res > 0) {
    switch (z & 1) {
      case 0: res -= 3; break;
      default: res = res / 2; break;
    }
    z++;
  }
  return res + y * 4;
}
C
my $keep_idx = "$sk_dir/repo.idx";
($rc, $out) = run_tool('index', '--index', $keep_idx, '--json', "$dir/codecs.c");
is($rc, 0, 'seed cache with codecs.c before sketch');
my $idx_size_before = -s $keep_idx;

($rc, $out) = run_tool('sketch', "$sk_dir/div.c:1-12", "$sk_dir/div.c:14-24", '--index', $keep_idx, '--json');
is($rc, 0, 'sketch with explicit file:start-end works without passing repo path');
is(-s $keep_idx, $idx_size_before, 'sketch with inferred files does not clobber existing index cache');
like($out, qr/"divergent":true/, 'sketch flags high structural divergence in JSON');
like($out, qr/varies across instances/, 'sketch collapses structurally divergent lines instead of punctuation holes');
unlike($out, qr/"\$[0-9]+":"[();,\{\}\.]"|"\$[0-9]+":"<omitted>"/,
       'sketch does not parameterize structural punctuation or <omitted> tokens');

($rc, $out) = run_tool('sketch', "$sk_dir/div.c:1-12", "$sk_dir/div.c:14-24", '--no-cache');
is($rc, 0, 'sketch text mode succeeds on divergent pair');
like($out, qr/Warning: high structural divergence/, 'sketch text mode warns on high divergence');

# 55. bin-dupes / bin-similar show DWARF source_file:line and warn on stale .o files
my $bd_ui_dir = "$dir/bin_dwarf_ui";
mkdir $bd_ui_dir or die "mkdir $bd_ui_dir: $!";
write_file("$bd_ui_dir/clones.c", <<'C');
int bin_clone_one(const int *a, int n) {
  int s = 0;
  for (int i = 0; i < n; i++) {
    if (a[i] > 3) s += a[i] * 5 + 1;
    else s -= a[i] * 2 - 4;
  }
  return s;
}

int bin_clone_two(const int *b, int m) {
  int t = 0;
  int j = 0;
  while (j < m) {
    if (b[j] > 3) t += b[j] * 5 + 1;
    else t -= b[j] * 2 - 4;
    j++;
  }
  return t;
}
C
my $bd_ok = system('cc', '-g', '-O2', '-c', "$bd_ui_dir/clones.c", '-o', "$bd_ui_dir/clones.o") == 0;
my $err = '';
SKIP: {
    skip 'C compiler unavailable for bin-dupes DWARF UI test', 7 unless $bd_ok;
    ($rc, $out, $err) = run_tool_err('bin-dupes', '--min-nodes', '10', '--min-score', '0.85', "$bd_ui_dir/clones.o");
    is($rc, 0, 'bin-dupes text mode succeeds with DWARF info');
    like($out, qr/\[[^\]]*clones\.c:\d+\]/, 'bin-dupes text output displays DWARF source_file:line');
    unlike($err, qr/older than their source files/, 'fresh .o file does not trigger stale warning');

    ($rc, $out) = run_tool('bin-dupes', '--min-nodes', '10', '--min-score', '0.85', '--json', "$bd_ui_dir/clones.o");
    like($out, qr/"source_file":"[^"]*clones\.c","source_line":[1-9]\d*/,
         'bin-dupes JSON includes DWARF source_file and source_line');

    ($rc, $out) = run_tool('bin-similar', "$bd_ui_dir/clones.o:bin_clone_one", '--min-nodes', '10', '--json', "$bd_ui_dir/clones.o");
    is($rc, 0, 'bin-similar succeeds with DWARF info');
    like($out, qr/"source_file":"[^"]*clones\.c","source_line":[1-9]\d*/,
         'bin-similar JSON includes DWARF source_file and source_line');

    my $future = time() + 15;
    utime($future, $future, "$bd_ui_dir/clones.c") or die "utime failed: $!";
    ($rc, $out, $err) = run_tool_err('bin-dupes', '--min-nodes', '10', '--min-score', '0.85', "$bd_ui_dir/clones.o");
    like($err, qr/warning: 1 object file\(s\) are older than their source files/,
         'bin-dupes warns on stderr when .o is older than its DWARF source file');
}

# 56. Exact AST active_lines preserves real multi-line clones and matches cluster/sketch output
my $act_dir = "$dir/active_lines";
mkdir $act_dir or die "mkdir $act_dir: $!";
write_file("$act_dir/multi.c", <<'C');
extern int sink_fn(int a, int b, int c, int d, int e, int f);

int multiline_one(int x, int y) {
  return sink_fn(
      x + 1,
      y * 2,
      x - y,
      x * y,
      (x > 0 ? x : -x),
      (y > 0 ? y : -y)
  );
}

int multiline_two(int p, int q) {
  return sink_fn(
      p + 1,
      q * 2,
      p - q,
      p * q,
      (p > 0 ? p : -p),
      (q > 0 ? q : -q)
  );
}
C
($rc, $out) = run_tool('dupes', '--no-cache', '--min-lines', '8', '--min-score', '0.85', '--json', "$act_dir/multi.c");
is($rc, 0, 'dupes succeeds on single-statement multi-line clone fixture');
like($out, qr/multiline_one.*multiline_two|multiline_two.*multiline_one/,
     'exact active AST lines preserves real multi-line single-statement clones');

write_file("$act_dir/padded.c", <<'C');
int padded_alpha(const int *a, int n) {
#ifdef NEVER_ENABLED_PAD
  int dead1 = 1;
  int dead2 = 2;
  int dead3 = 3;
  int dead4 = 4;
  int dead5 = 5;
  int dead6 = 6;
  int dead7 = 7;
  int dead8 = 8;
  int dead9 = 9;
  int dead10 = 10;
#endif
  int s = 0;
  for (int i = 0; i < n; i++) {
    if (a[i] > 4) {
      s += a[i] * 3;
    } else {
      s -= a[i];
    }
  }
  return s;
}

int padded_beta(const int *b, int m) {
#ifdef NEVER_ENABLED_PAD
  int dead1 = 1;
  int dead2 = 2;
  int dead3 = 3;
  int dead4 = 4;
  int dead5 = 5;
  int dead6 = 6;
  int dead7 = 7;
  int dead8 = 8;
  int dead9 = 9;
  int dead10 = 10;
#endif
  int t = 0;
  for (int j = 0; j < m; j++) {
    if (b[j] > 4) {
      t += b[j] * 3;
    } else {
      t -= b[j];
    }
  }
  return t;
}
C
($rc, $out) = run_tool('clusters', '--no-cache', '--kind', 'fn', '--min-lines', '8', '--min-score', '0.85', '--json', "$act_dir/padded.c");
is($rc, 0, 'clusters succeeds on #ifdef-padded clone fixture');
my ($med_lines) = ($out =~ /"median_lines":(\d+)/);
my ($mem_lines) = ($out =~ /"lines":(\d+)/);
ok(defined $med_lines && $med_lines >= 8 && $med_lines <= 13,
   'cluster median_lines reflects active AST lines without dead #ifdef lines');
is($mem_lines, $med_lines, 'cluster member lines match cluster median_lines consistently');
($rc, $out) = run_tool('sketch', '1', '--no-cache', '--kind', 'fn', '--min-lines', '8', '--min-score', '0.85', '--json', "$act_dir/padded.c");
is($rc, 0, 'sketch succeeds on #ifdef-padded cluster');
my ($skel_loc) = ($out =~ /"skeleton_loc":(\d+)/);
is($skel_loc, $med_lines, 'sketch skeleton_loc matches active AST lines consistently');

# 57. Iterative AST feature extraction traverses valid nodes beyond depth 256
my $deep_dir = "$dir/deep_ast";
mkdir $deep_dir or die "mkdir $deep_dir: $!";
my $chain_a = "  if (x == 0) { r = 1; }\n";
my $chain_b = "  if (y == 0) { t = 1; }\n";
for my $k (1 .. 270) {
    $chain_a .= "  else if (x == $k) { r = $k; }\n";
    $chain_b .= "  else if (y == $k) { t = $k; }\n";
}
write_file("$deep_dir/deep.c", <<"C");
int deep_a(int x) {
  int r = 0;
$chain_a  else { r = x * 7 + 3; }
  return r;
}

int deep_b(int y) {
  int t = 0;
$chain_b  else { t = y * 7 + 3; }
  return t;
}
C
($rc, $out) = run_tool('dupes', '--mode', 'ast', '--no-cache', '--kind', 'fn', '--min-score', '0.95', '--json', "$deep_dir/deep.c");
is($rc, 0, 'AST dupes succeeds on >256-deep else-if chain');
like($out, qr/deep_a.*deep_b|deep_b.*deep_a/, 'iterative AST traversal indexes and matches >256-deep AST cleanly');

# 58. Cached fallback retries on macro-computed #include and resolves CCDB-relative -I dirs
{
local $ENV{VUB_TS_GRAMMAR_DIR} = 'none';
my $dep_dir = "$dir/fb_deps";
make_path("$dep_dir/build", "$dep_dir/inc", "$dep_dir/other_cwd");
write_file("$dep_dir/macro_inc.c", <<'C');
#define DYNHDR "late_macro.h"
#include DYNHDR
int macro_inc_fn(int n) {
  int s = MACRO_K;
  for (int i = 0; i < n; i++) s += i * 2;
  return s;
}
C
my $mi_idx = "$dep_dir/mi.idx";
($rc, $out) = run_tool('index', '--index', $mi_idx, '--json', "$dep_dir/macro_inc.c");
is($rc, 0, 'initial macro-computed #include index falls back to lexer');
like($out, qr/"lexer_files":1/, 'macro-computed #include starts in lexer mode');
write_file("$dep_dir/late_macro.h", "#define MACRO_K 42\n");
($rc, $out) = run_tool('index', '--index', $mi_idx, '--json', "$dep_dir/macro_inc.c");
is($rc, 0, 're-index retries cached fallback with untrackable macro #include');
like($out, qr/"ast_files":1.*"parsed_files":1/,
     'macro-computed #include upgrades to AST once header appears');

write_file("$dep_dir/cc_rel.c", <<'C');
#include "rel_late.h"
int cc_rel_fn(int n) {
  int s = REL_VAL;
  for (int i = 0; i < n; i++) s += i * 5;
  return s;
}
C
write_file("$dep_dir/build/compile_commands.json",
    qq{[{"directory":"$dep_dir/build","command":"cc -I../inc -c ../cc_rel.c","file":"../cc_rel.c"}]\n});
my $cr_idx = "$dep_dir/cr.idx";
chdir "$dep_dir/other_cwd" or die "chdir other_cwd: $!";
($rc, $out) = run_tool('index', '--index', $cr_idx, '--compile-commands',
                       "$dep_dir/build/compile_commands.json", '--json', "$dep_dir/cc_rel.c");
is($rc, 0, 'initial CCDB-relative -I index falls back when header missing');
like($out, qr/"lexer_files":1/, 'CCDB-relative -I starts in lexer mode');
write_file("$dep_dir/inc/rel_late.h", "#define REL_VAL 11\n");
($rc, $out) = run_tool('index', '--index', $cr_idx, '--compile-commands',
                       "$dep_dir/build/compile_commands.json", '--json', "$dep_dir/cc_rel.c");
is($rc, 0, 're-index from another CWD invalidates cache when header appears in CCDB-relative -I');
like($out, qr/"ast_files":1.*"parsed_files":1/,
     'CCDB-relative -I header appearance upgrades cached fallback to AST');
chdir $dir or die "chdir back: $!";
}

# 59. sketch detects insertions in longer member and marks divergence
my $ins_dir = "$dir/sketch_ins";
mkdir $ins_dir or die "mkdir $ins_dir: $!";
write_file("$ins_dir/ins.c", <<'C');
int base_short(int a, int b) {
  int s = a + b;
  if (s > 10) {
    s -= 4;
  }
  return s;
}

int base_with_inserts(int a, int b) {
  int s = a + b;
  int extra1 = a * 3;
  int extra2 = b * 5;
  if (extra1 > extra2) {
    s += extra1 - extra2;
  } else {
    s += extra2 - extra1;
  }
  for (int i = 0; i < 4; i++) {
    s += i * 2;
  }
  if (s > 10) {
    s -= 4;
  }
  return s;
}
C
($rc, $out) = run_tool('sketch', "$ins_dir/ins.c:1-7", "$ins_dir/ins.c:9-25", '--no-cache', '--json');
is($rc, 0, 'sketch succeeds when second member has large insertions');
like($out, qr/"divergent":true/, 'sketch flags insertion-only structural divergence');
like($out, qr/varies across instances/, 'sketch emits varies marker for inserted block');

# 60 & 61. Stale inlined header detection and RFC 3986 SARIF artifact URIs for spaced DWARF paths
my $sp_dir = "$dir/space dir";
mkdir $sp_dir or die "mkdir $sp_dir: $!";
write_file("$sp_dir/inl_helper.h", <<'H');
static inline int inl_mix(int v) {
  return (v * 3) ^ (v >> 1);
}
H
write_file("$sp_dir/sp clones.c", <<'C');
#include "inl_helper.h"
int sp_clone_a(const int *a, int n) {
  int s = 0;
  for (int i = 0; i < n; i++) {
    if (a[i] > 3) s += inl_mix(a[i]) * 5 + 1;
    else s -= a[i] * 2 - 4;
  }
  return s;
}

int sp_clone_b(const int *b, int m) {
  int t = 0;
  int j = 0;
  while (j < m) {
    if (b[j] > 3) t += inl_mix(b[j]) * 5 + 1;
    else t -= b[j] * 2 - 4;
    j++;
  }
  return t;
}
C
my $sp_ok = system('cc', '-g', '-O2', '-c', "$sp_dir/sp clones.c", '-o', "$sp_dir/sp_clones.o") == 0;
SKIP: {
    skip 'C compiler unavailable for inlined-header/SARIF-URI test', 4 unless $sp_ok;
    ($rc, $out, $err) = run_tool_err('bin-dupes', '--min-nodes', '10', '--min-score', '0.85', '--sarif', "$sp_dir/sp_clones.o");
    is($rc, 0, 'bin-dupes --sarif succeeds on spaced DWARF path');
    like($out, qr/"uri":"file:\/\/\/[^"]*space%20dir\/sp%20clones\.c"/,
         'SARIF encodes absolute DWARF path with spaces as percent-encoded file:// URI');
    unlike($err, qr/older than their source files/, 'fresh .o with fresh inlined header has no stale warning');

    my $fut = time() + 20;
    utime($fut, $fut, "$sp_dir/inl_helper.h") or die "utime inl_helper.h: $!";
    ($rc, $out, $err) = run_tool_err('bin-dupes', '--min-nodes', '10', '--min-score', '0.85', "$sp_dir/sp_clones.o");
    like($err, qr/warning: 1 object file\(s\) are older than their source files/,
         'bin-dupes warns when an inlined DWARF header is newer than the .o file');
}

# 62. First-class Rust source support: lifetimes, raw strings, nested comments, generics, impl/mod, sketch, search, audit
my $rs_dir = "$dir/rust_src";
mkdir $rs_dir or die "mkdir $rs_dir: $!";
write_file("$rs_dir/parser.rs", <<'RS');
/* outer /* nested block comment with { unmatched } brace */ still comment */
macro_rules! make_noise {
    ($x:expr) => {
        fn fake_in_macro(a: i32) -> i32 {
            let mut s = a;
            for i in 0..10 { s += i; }
            s
        }
    };
}

struct ParserA<T> {
    seed: T,
}

struct ParserB<U> {
    init: U,
}

impl<T> ParserA<T>
where
    T: Clone,
{
    pub fn parse_chunk<'a>(&self, buf: &'a str, sep: char) -> (usize, usize) {
        let mut hits = 0usize;
        let mut misses = 0usize;
        let _banner = r#"raw { unmatched } "quote" string"#;
        'outer: for ch in buf.chars() {
            if ch == sep || ch == '\n' {
                hits += 1;
                if hits > 100 {
                    break 'outer;
                }
            } else {
                misses += 1;
            }
        }
        (hits, misses)
    }
}

impl<U> ParserB<U>
where
    U: Clone,
{
    pub fn scan_chunk<'b>(&self, input: &'b str, delim: char) -> (usize, usize) {
        let mut found = 0usize;
        let mut skipped = 0usize;
        let _header = r##"another { unmatched } "# still raw"##;
        'scan: for ch in input.chars() {
            if ch == delim || ch == '\n' {
                found += 1;
                if found > 100 {
                    break 'scan;
                }
            } else {
                skipped += 1;
            }
        }
        (found, skipped)
    }
}

#[cfg(test)]
mod tests {
    fn helper_one(xs: &[i32]) -> i32 {
        let mut acc = 0;
        for &v in xs {
            match v {
                0 => acc += 1,
                n if n > 5 => acc += n * 3,
                n => acc -= n,
            }
        }
        acc
    }

    fn helper_two(ys: &[i32]) -> i32 {
        let mut sum = 0;
        for &w in ys {
            match w {
                0 => sum += 1,
                m if m > 5 => sum += m * 3,
                m => sum -= m,
            }
        }
        sum
    }
}
RS

($rc, $out) = run_tool('dupes', '--no-cache', '--kind', 'fn', '--min-lines', '8', '--min-score', '0.90', '--json', "$rs_dir/parser.rs");
is($rc, 0, 'dupes succeeds on Rust source with lifetimes, raw strings, generics, and impl/mod');
like($out, qr/"name":"ParserA::parse_chunk".*"name":"ParserB::scan_chunk"|"name":"ParserB::scan_chunk".*"name":"ParserA::parse_chunk"/,
     'Rust extractor qualifies impl<T> generic methods with lifetimes and matches clones');
like($out, qr/"name":"tests::helper_one".*"name":"tests::helper_two"|"name":"tests::helper_two".*"name":"tests::helper_one"/,
     'Rust extractor qualifies functions inside #[cfg(test)] mod blocks and matches clones');
unlike($out, qr/fake_in_macro/,
       'Rust extractor skips macro_rules! definitions');

($rc, $out) = run_tool('sketch', "$rs_dir/parser.rs:24-39", "$rs_dir/parser.rs:46-61", '--no-cache', '--json');
is($rc, 0, 'sketch succeeds on Rust generic methods with lifetimes and raw strings');
like($out, qr/"divergent":false/, 'sketch aligns Rust lifetimes and raw strings cleanly without false divergence');
like($out, qr/"\$[0-9]+":"'a"/, 'sketch preserves Rust lifetimes as clean single tokens');
unlike($out, qr/ : | :: /, 'sketch formats Rust colons and :: paths without stray spaces');

my $rs_snip = <<'RS';
pub fn check<'z>(data: &'z str, sep: char) -> (usize, usize) {
    let mut a = 0usize;
    let mut b = 0usize;
    let _msg = r#"ignored { }"#;
    'lp: for c in data.chars() {
        if c == sep || c == '\n' {
            a += 1;
            if a > 50 { break 'lp; }
        } else {
            b += 1;
        }
    }
    (a, b)
}
RS
($rc, $out) = run_tool('search', '--no-cache', '--json', '--snippet', $rs_snip, "$rs_dir/parser.rs");
is($rc, 0, 'snippet search succeeds on Rust snippet');
like($out, qr/"name":"Parser[AB]::(parse|scan)_chunk"/,
     'Rust snippet auto-detection matches Rust impl method');

my $rs_rule = "$rs_dir/match_rule.rs";
write_file($rs_rule, <<'RS');
for &v in xs {
    match v {
        0 => acc += 1,
        n if n > 5 => acc += n * 3,
        n => acc -= n,
    }
}
RS
($rc, $out) = run_tool('audit', '--rules', $rs_rule, '--no-cache', '--min-score', '0.50', '--json', "$rs_dir/parser.rs");
is($rc, 0, 'audit succeeds with .rs rule file');
like($out, qr/"name":"tests::helper_(one|two)"/,
     'audit uses Rust language tokenizer for .rs rule files');

# 63. Rust compiled .rlib support: directory walk, demangling, and monomorphization dedup
my $rlib_dir = "$dir/rust_bin";
mkdir $rlib_dir or die "mkdir $rlib_dir: $!";
write_file("$rlib_dir/demo.rs", <<'RS');
#[inline(never)]
pub fn generic_accum<T: Copy + core::ops::Add<Output = T> + From<u8>>(xs: &[T]) -> T {
    let mut acc = T::from(0u8);
    for &x in xs {
        acc = acc + x;
        acc = acc + x;
    }
    acc
}

pub fn call_u32(xs: &[u32]) -> u32 { generic_accum(xs) }
pub fn call_u64(xs: &[u64]) -> u64 { generic_accum(xs) }

#[inline(never)]
pub fn rust_sum_for(xs: &[i32]) -> i32 {
    let mut s = 0i32;
    for i in 0..xs.len() {
        let v = xs[i];
        if v > 3 {
            s = s.wrapping_add(v.wrapping_mul(5)).wrapping_add(1);
        } else {
            s = s.wrapping_sub(v.wrapping_mul(2)).wrapping_add(4);
        }
    }
    s
}

#[inline(never)]
pub fn rust_sum_while(ys: &[i32]) -> i32 {
    let mut t = 0i32;
    let mut j = 0usize;
    while j < ys.len() {
        let w = ys[j];
        if w > 3 {
            t = t.wrapping_add(w.wrapping_mul(5)).wrapping_add(1);
        } else {
            t = t.wrapping_sub(w.wrapping_mul(2)).wrapping_add(4);
        }
        j += 1;
    }
    t
}
RS
my $rustc_ok = system('rustc', '--crate-type=rlib', '-g', '-O', "$rlib_dir/demo.rs", '-o', "$rlib_dir/libdemo.rlib") == 0;
SKIP: {
    skip 'rustc unavailable for Rust .rlib binary tests', 8 unless $rustc_ok;
    ($rc, $out) = run_tool('bin-dupes', '--min-nodes', '10', '--min-score', '0.85', '--json', $rlib_dir);
    is($rc, 0, 'bin-dupes walks directory containing Rust .rlib archive');
    like($out, qr/"symbol":"demo::rust_sum_(for|while)".*"symbol":"demo::rust_sum_(for|while)"/,
         'bin-dupes demangles Rust symbols and detects Type-4 clones in .rlib');
    unlike($out, qr/"symbol":"_ZN4demo/,
           'bin-dupes does not expose raw mangled Rust _ZN symbols');
    unlike($out, qr/"symbol":"demo::generic_accum"/,
           'bin-dupes deduplicates monomorphized Rust generic instantiations sharing DWARF origin');
    ($rc, $out) = run_tool('bin-similar', 'demo::rust_sum_for', '--min-nodes', '10', '--json', $rlib_dir);
    is($rc, 0, 'bin-similar accepts a qualified Rust symbol');
    like($out, qr/"query":\{"file":"[^"]+","symbol":"demo::rust_sum_for"/,
         'qualified symbol selects the requested function');
    ($rc, $out) = run_tool('bin-similar', "$rlib_dir/libdemo.rlib:demo::rust_sum_for", '--min-nodes', '10', '--json', $rlib_dir);
    is($rc, 0, 'bin-similar accepts file plus qualified symbol');
    like($out, qr/"query":\{"file":"[^"]+","symbol":"demo::rust_sum_for"/,
         'file-qualified symbol also selects the requested function');
}

# 64. Optional tree-sitter runtime: clean disable/fallback, plus live Rust & C tree-sitter AST tests
{
    local $ENV{VUB_TS_GRAMMAR_DIR} = 'none';
    ($rc, $out) = run_tool('index', '--no-cache', '--json', "$rs_dir/parser.rs");
    is($rc, 0, 'index succeeds when VUB_TS_GRAMMAR_DIR=none disables tree-sitter');
    like($out, qr/"treesitter_files":0,"lexer_files":1.*"functions":[4-9]/,
         'VUB_TS_GRAMMAR_DIR=none falls back cleanly to modular Rust lexer');
}
my $built_with_ts = (`ldd $tool 2>/dev/null` // '') =~ /libtree-sitter/;
my @rust_grammars = grep { -f $_ } (
    glob('/usr/lib64/libtree-sitter-rust.so*'),
    glob('/usr/lib/libtree-sitter-rust.so*'),
    glob('/usr/lib64/tree-sitter/rust.so'),
    glob('/usr/lib/tree-sitter/rust.so'),
);
SKIP: {
    skip 'tree-sitter-rust unavailable in build or system', 4 unless $built_with_ts && @rust_grammars;
    ($rc, $out) = run_tool('index', '--mode', 'ast', '--no-cache', '--json', "$rs_dir/parser.rs");
    is($rc, 0, 'index --mode ast succeeds on Rust via dynamically loaded libtree-sitter-rust');
    like($out, qr/"ast_files":1,"treesitter_files":1,"lexer_files":0.*"functions":[4-9]/,
         'tree-sitter-rust reports ast_files=1, treesitter_files=1 and extracts Rust functions');
    ($rc, $out) = run_tool('dupes', '--mode', 'ast', '--no-cache', '--kind', 'fn', '--min-lines', '8', '--min-score', '0.90', '--json', "$rs_dir/parser.rs");
    is($rc, 0, 'dupes --mode ast succeeds on Rust via tree-sitter-rust');
    like($out, qr/"name":"ParserA::parse_chunk".*"name":"ParserB::scan_chunk"|"name":"ParserB::scan_chunk".*"name":"ParserA::parse_chunk"/,
         'tree-sitter-rust AST matches qualified Rust impl methods');
}

my @c_grammars = grep { -f $_ } (
    glob('/usr/lib64/libtree-sitter-c.so*'),
    glob('/usr/lib/libtree-sitter-c.so*'),
    glob('/usr/lib64/tree-sitter/c.so'),
    glob('/usr/lib/tree-sitter/c.so'),
);
SKIP: {
    skip 'tree-sitter-c unavailable in build or system', 19 unless $built_with_ts && @c_grammars;
    my $tsc_dir = "$dir/ts_c_rescue";
    mkdir $tsc_dir or die "mkdir $tsc_dir: $!";
    write_file("$tsc_dir/no_hdr.c", <<'C');
#include "missing_for_ts.h"
int rescued_fn(int n) {
  int s = MISSING_CONST;
  for (int i = 0; i < n; i++) {
    s += i * 3;
  }
  return s;
}

int (*make_callback(int enabled))(int) {
  int callback_body(int);
  return enabled ? callback_body : 0;
}
C
    my $tsc_idx = "$tsc_dir/tsc.idx";
    my $strict_idx = "$tsc_dir/strict.idx";
    ($rc, $out) = run_tool('index', '--index', $tsc_idx, '--json', "$tsc_dir/no_hdr.c");
    is($rc, 0, 'tree-sitter-c rescues missing-header C file into AST mode');
    like($out, qr/"ast_files":1,"treesitter_files":1,"lexer_files":0/,
         'missing-header C file parsed via tree-sitter-c AST instead of lexer');
    ($rc, $out) = run_tool('index', '--mode', 'ast', '--index', $strict_idx, '--json', "$tsc_dir/no_hdr.c");
    is($rc, 0, 'strict AST mode accepts tree-sitter-c fallback');
    like($out, qr/"ast_files":1,"treesitter_files":1,"lexer_files":0/,
         'strict AST mode indexes the available C AST');
    ($rc, $out) = run_tool('index', '--mode', 'ast', '--index', $strict_idx, '--json', "$tsc_dir/no_hdr.c");
    is($rc, 0, 'strict AST mode succeeds with an unchanged fallback cache');
    like($out, qr/"treesitter_files":1,"lexer_files":0,"reused_files":1,"parsed_files":0/,
         'strict AST mode reuses Tree-sitter C output when tracked inputs are unchanged');
    ($rc, $out) = run_tool('similar', "$tsc_dir/no_hdr.c:3", '--mode', 'ast', '--no-cache', '--json', "$tsc_dir/no_hdr.c");
    is($rc, 0, 'similar locates the tree-sitter C function');
    like($out, qr/"name":"rescued_fn"/, 'C AST function name comes from the declarator');
    ($rc, $out) = run_tool('similar', "$tsc_dir/no_hdr.c:10", '--mode', 'ast',
        '--no-cache', '--min-nodes', '1', '--json', "$tsc_dir/no_hdr.c");
    is($rc, 0, 'similar finds the C function returning a function pointer');
    like($out, qr/"query":\{[^}]*"name":"make_callback"/,
         'C AST follows the parenthesized declarator to the function name');
    ($rc, $out) = run_tool('index', '--index', $tsc_idx, '--json', "$tsc_dir/no_hdr.c");
    like($out, qr/"treesitter_files":1,"lexer_files":0,"reused_files":1,"parsed_files":0/,
         'cached tree-sitter-c AST entry reuses cache on repeat run');
    ($rc, $out, $err) = run_tool_err('index', '--index', $tsc_idx, '--explain-fallback', '--json', "$tsc_dir/no_hdr.c");
    like($err, qr/fallback:.*no_hdr\.c:.*missing_for_ts\.h/,
         '--explain-fallback still explains why Clang fell back to tree-sitter-c');
    write_file("$tsc_dir/missing_for_ts.h", "#define MISSING_CONST 5\n");
    ($rc, $out) = run_tool('index', '--index', $tsc_idx, '--json', "$tsc_dir/no_hdr.c");
    is($rc, 0, 're-index succeeds when missing header appears');
    like($out, qr/"ast_files":1,"treesitter_files":0,"lexer_files":0.*"parsed_files":1/,
         'tree-sitter-c fallback upgrades to full Clang AST once missing header appears');
    ($rc, $out) = run_tool('index', '--mode', 'ast', '--index', $strict_idx, '--json', "$tsc_dir/no_hdr.c");
    like($out, qr/"ast_files":1,"treesitter_files":0,"lexer_files":0.*"parsed_files":1/,
         'a newly available tracked header also upgrades the strict AST cache');

    write_file("$tsc_dir/macro.c", <<'C');
#define DYNHDR "late_macro.h"
#include DYNHDR
int macro_fn(int n) { return n + MACRO_K; }
C
    my $macro_idx = "$tsc_dir/macro.idx";
    my @macro_args = ('index', '--mode', 'ast', '--index', $macro_idx, '--json', "$tsc_dir/macro.c");
    ($rc, $out) = run_tool(@macro_args);
    like($out, qr/"treesitter_files":1,"lexer_files":0,"reused_files":0,"parsed_files":1/,
         'strict AST initially falls back for an unresolved macro-computed include');
    ($rc, $out) = run_tool(@macro_args);
    like($out, qr/"treesitter_files":1,"lexer_files":0,"reused_files":0,"parsed_files":1/,
         'strict AST retries a fallback with an untrackable include');
    write_file("$tsc_dir/late_macro.h", "#define MACRO_K 42\n");
    ($rc, $out) = run_tool(@macro_args);
    is($rc, 0, 'strict AST retries when the macro-computed header appears');
    like($out, qr/"ast_files":1,"treesitter_files":0,"lexer_files":0.*"parsed_files":1/,
         'strict AST upgrades to Clang for the newly available untrackable header');
}

# 65. --no-tests filters inline Rust test modules/attrs and test files without false positives
{
    my $nt_dir = "$dir/no_tests_demo";
    mkdir $nt_dir or die "mkdir $nt_dir: $!";
    mkdir "$nt_dir/src" or die "mkdir $nt_dir/src: $!";
    mkdir "$nt_dir/tests" or die "mkdir $nt_dir/tests: $!";

    write_file("$nt_dir/src/core.rs", <<'RS');
pub struct ProdA;
pub struct ProdB;

impl ProdA {
    pub fn process_items(items: &[i32], limit: i32) -> i32 {
        let mut total = 0;
        let mut seen = 0;
        for &val in items {
            if val <= 0 {
                continue;
            }
            if val > limit {
                total += val * 3 - limit;
            } else {
                total += val * 2 + 1;
            }
            seen += 1;
        }
        total + seen
    }
}

impl ProdB {
    pub fn process_entries(entries: &[i32], cap: i32) -> i32 {
        let mut acc = 0;
        let mut count = 0;
        for &elem in entries {
            if elem <= 0 {
                continue;
            }
            if elem > cap {
                acc += elem * 3 - cap;
            } else {
                acc += elem * 2 + 1;
            }
            count += 1;
        }
        acc + count
    }
}

#[test]
fn standalone_check_a() {
    let data = [1, 2, 3, 4, 5, 6];
    let mut out = 0;
    for &x in &data {
        if x % 2 == 0 {
            out += x * 7 + 2;
        } else {
            out += x * 5 - 1;
        }
    }
    assert!(out > 0);
}

#[tokio::test]
fn standalone_check_b() {
    let vals = [1, 2, 3, 4, 5, 6];
    let mut sum = 0;
    for &y in &vals {
        if y % 2 == 0 {
            sum += y * 7 + 2;
        } else {
            sum += y * 5 - 1;
        }
    }
    assert!(sum > 0);
}

#[cfg(test)]
mod tests {
    fn helper_case_a(xs: &[i32]) -> i32 {
        let mut s = 1;
        for &v in xs {
            if v > 10 {
                s = s.wrapping_mul(3).wrapping_add(v);
            } else {
                s = s.wrapping_add(v * 2 + 5);
            }
        }
        s
    }

    fn helper_case_b(ys: &[i32]) -> i32 {
        let mut r = 1;
        for &w in ys {
            if w > 10 {
                r = r.wrapping_mul(3).wrapping_add(w);
            } else {
                r = r.wrapping_add(w * 2 + 5);
            }
        }
        r
    }
}
RS

    write_file("$nt_dir/src/codec_tests.rs", <<'RS');
pub fn codec_roundtrip_a(buf: &[u8]) -> u32 {
    let mut h: u32 = 17;
    for &b in buf {
        if b > 64 {
            h = h.wrapping_mul(31).wrapping_add(b as u32);
        } else {
            h = h.wrapping_mul(19).wrapping_add((b as u32) ^ 7);
        }
    }
    h
}

pub fn codec_roundtrip_b(raw: &[u8]) -> u32 {
    let mut c: u32 = 17;
    for &x in raw {
        if x > 64 {
            c = c.wrapping_mul(31).wrapping_add(x as u32);
        } else {
            c = c.wrapping_mul(19).wrapping_add((x as u32) ^ 7);
        }
    }
    c
}
RS

    write_file("$nt_dir/tests/integration.c", <<'C');
int integ_verify_a(const int *arr, int n, int thr) {
  int acc = 0;
  for (int i = 0; i < n; i++) {
    if (arr[i] > thr) {
      acc += arr[i] * 4 - thr;
    } else if (arr[i] < 0) {
      acc -= arr[i] * 2;
    } else {
      acc += arr[i] + 3;
    }
  }
  return acc;
}

int integ_verify_b(const int *vec, int len, int bound) {
  int sum = 0;
  for (int j = 0; j < len; j++) {
    if (vec[j] > bound) {
      sum += vec[j] * 4 - bound;
    } else if (vec[j] < 0) {
      sum -= vec[j] * 2;
    } else {
      sum += vec[j] + 3;
    }
  }
  return sum;
}
C

    write_file("$nt_dir/src/prod_bits.c", <<'C');
int test_bit_alpha(const unsigned int *words, int n, unsigned int mask) {
  int hits = 0;
  for (int i = 0; i < n; i++) {
    unsigned int w = words[i] & mask;
    if (w != 0U) {
      hits += (int)(w & 1U) + (int)((w >> 1) & 1U);
    } else {
      hits--;
    }
  }
  return hits;
}

int test_bit_beta(const unsigned int *slots, int count, unsigned int bits) {
  int found = 0;
  for (int k = 0; k < count; k++) {
    unsigned int v = slots[k] & bits;
    if (v != 0U) {
      found += (int)(v & 1U) + (int)((v >> 1) & 1U);
    } else {
      found--;
    }
  }
  return found;
}
C

    my $nt_idx = "$nt_dir/nt.idx";
    ($rc, $out) = run_tool('index', '--index', $nt_idx, '--json', $nt_dir);
    is($rc, 0, 'no-tests fixture indexes cleanly');

    ($rc, $out) = run_tool('dupes', '--index', $nt_idx, '--kind', 'fn', '--min-lines', '8', '--min-score', '0.85', '--top', '20', '--json', $nt_dir);
    is($rc, 0, 'dupes without --no-tests succeeds on mixed fixture');
    like($out, qr/ProdA::process_items/, 'default dupes includes production Rust methods');
    like($out, qr/helper_case_a/, 'default dupes includes inline #[cfg(test)] mod tests');
    like($out, qr/standalone_check_a/, 'default dupes includes #[test]/#[tokio::test] functions');
    like($out, qr/codec_tests\.rs/, 'default dupes includes *_tests.rs file');
    like($out, qr/tests\/integration\.c/, 'default dupes includes tests/ directory file');
    like($out, qr/test_bit_alpha/, 'default dupes includes production test_bit_* functions');

    ($rc, $out) = run_tool('dupes', '--no-tests', '--index', $nt_idx, '--kind', 'fn', '--min-lines', '8', '--min-score', '0.85', '--top', '20', '--json', $nt_dir);
    is($rc, 0, 'dupes --no-tests succeeds using same cache');
    like($out, qr/ProdA::process_items/, '--no-tests keeps production Rust methods');
    like($out, qr/test_bit_alpha/, '--no-tests does not falsely exclude prod test_bit_* functions');
    unlike($out, qr/helper_case_/, '--no-tests excludes inline #[cfg(test)] mod tests helpers');
    unlike($out, qr/standalone_check_/, '--no-tests excludes #[test] and #[tokio::test] functions');
    unlike($out, qr/codec_tests\.rs/, '--no-tests excludes *_tests.rs file');
    unlike($out, qr/tests\/integration\.c/, '--no-tests excludes tests/ directory file');

    ($rc, $out) = run_tool('index', '--index', $nt_idx, '--json', $nt_dir);
    like($out, qr/"reused_files":4,"parsed_files":0/,
         '--no-tests shares cache without invalidating or re-parsing');

    ($rc, $out) = run_tool('clusters', '--no-tests', '--index', $nt_idx, '--kind', 'fn', '--min-lines', '8', '--min-score', '0.85', '--json', $nt_dir);
    is($rc, 0, 'clusters --no-tests succeeds');
    unlike($out, qr/helper_case_|standalone_check_|codec_tests\.rs|tests\/integration\.c/,
           'clusters --no-tests excludes all test units');

    {
        local $ENV{VUB_TS_GRAMMAR_DIR} = 'none';
        ($rc, $out) = run_tool('dupes', '--no-tests', '--no-cache', '--kind', 'fn', '--min-lines', '8', '--min-score', '0.85', '--json', "$nt_dir/src/core.rs");
        is($rc, 0, 'dupes --no-tests succeeds via Rust lexer fallback');
        like($out, qr/ProdA::process_items/, 'Rust lexer --no-tests keeps production methods');
        unlike($out, qr/helper_case_|standalone_check_/,
               'Rust lexer --no-tests excludes #[cfg(test)] mod tests and #[test]/#[tokio::test]');
    }
}


# 66. Test predicates and ordinary documentation are classified consistently.
my $attrs_rs = "$dir/attrs.rs";
write_file($attrs_rs, <<'RS');
#[doc = "See cfg(test) for an example"]
fn documented() { let x = 1; }
#[cfg(all(unix, test))]
fn test_only() { let x = 2; }
#[cfg(any(unix, test))]
fn shared() { let x = 3; }
#[tokio::test]
async fn async_test() { let x = 4; }
#[::core::prelude::v1::test]
fn rooted_core_test() { let x = 5; }
#[::tokio::test]
async fn rooted_tokio_test() { let x = 6; }
#[cfg(any(test, false))]
fn false_or_test() { let x = 7; }
#[cfg(any(test, true))]
fn true_or_test() { let x = 8; }
RS
for my $mode ('lexer', 'ast') {
    SKIP: {
        skip 'tree-sitter-rust unavailable in build or system', 5
            if $mode eq 'ast' && !($built_with_ts && @rust_grammars);
        my @args = ('--mode', $mode, '--no-tests', '--no-cache', '--min-nodes', '1', '--json', $attrs_rs);
        ($rc, $out) = run_tool('index', @args);
        is($rc, 0, "Rust $mode classifies test attributes");
        like($out, qr/"functions":3,/, "Rust $mode keeps the three production functions");
        ($rc, $out) = run_tool('similar', "$attrs_rs:2", '--kind', 'fn',
            '--min-lines', '1', '--min-score', '0', @args);
        is($rc, 0, "Rust $mode searches the filtered corpus");
        like($out, qr/"name":"true_or_test"/, "Rust $mode keeps any(test,true)");
        unlike($out, qr/"name":"(?:rooted_core_test|rooted_tokio_test|false_or_test)"/,
            "Rust $mode excludes rooted test attributes and any(test,false)");
    }
}
($rc, $out) = run_tool('similar', "$attrs_rs:4", '--mode', 'lexer', '--no-tests', '--no-cache', '--min-nodes', '1', '--json', $attrs_rs);
is($rc, 0, 'similar can use an explicitly selected test function as a query');
like($out, qr/"query":\{[^}]*"name":"test_only"/, 'test function remains selectable');


# 67. Production matches remain discoverable when a test suite has many copies.
my $crowded_tests_dir = "$dir/crowded_tests";
make_path("$crowded_tests_dir/src/tests");
my $routine = <<'C';
int weighted_sum(const int *values, int len) {
  int total = 0;
  for (int i = 0; i < len; i++) {
    if (values[i] > 5) {
      total += values[i] * 3;
    } else {
      total += values[i] + 2;
    }
  }
  return total;
}
C
write_file("$crowded_tests_dir/rule.c", $routine);
write_file("$crowded_tests_dir/src/production.c", $routine);
my $test_routines = '';
for my $i (1 .. 64) {
    my $copy = $routine;
    $copy =~ s/weighted_sum/weighted_sum_$i/;
    $test_routines .= $copy;
}
write_file("$crowded_tests_dir/src/tests/cases.c", $test_routines);
my $crowded_tests_idx = "$crowded_tests_dir/cache.idx";
($rc, $out) = run_tool('index', '--mode', 'lexer', '--index', $crowded_tests_idx, '--json', "$crowded_tests_dir/src");
is($rc, 0, 'large test suite and production function share one index');
($rc, $out) = run_tool('audit', '--mode', 'lexer', '--no-tests', '--rules', "$crowded_tests_dir/rule.c",
    '--index', $crowded_tests_idx, '--kind', 'fn', '--min-score', '0.85', '--fail-on-score', '0.85',
    '--top', '1', '--json', "$crowded_tests_dir/src");
is($rc, 2, 'audit gate finds production pattern among numerous test functions');
like($out, qr/"file":"[^"]+production\.c"/, 'audit returns the production match');

# 68. Excluded test paths and files containing only test units keep file-level edges.
my $test_map_dir = "$dir/test_map";
make_path("$test_map_dir/src", "$test_map_dir/tests", "$test_map_dir/examples");
write_file("$test_map_dir/src/a.c", $routine);
write_file("$test_map_dir/src/b.c", $routine =~ s/weighted_sum/weighted_other/r);
chdir $test_map_dir or die "chdir $test_map_dir: $!";
my @map_args = ('map', '--mode', 'lexer', '--no-tests', '--no-cache',
    '--json', '--kind', 'fn', '--min-lines', '8', '--min-score', '0.85');
my ($base_rc, $base_map) = run_tool(@map_args, 'src');
is($base_rc, 0, 'map succeeds with two production files in one directory');
like($base_map, qr/"grouped_by":"file".*"mod_a":"src\/a\.c","mod_b":"src\/b\.c"/,
     'map finds the original production edge by file');
write_file('tests/check.c', $routine);
write_file('examples/probe.rs', "#[cfg(test)]\nfn testing_only() { let x = 1; }\n");
($rc, $out) = run_tool(@map_args, 'src', 'tests', 'examples');
is($rc, 0, 'map succeeds after adding test files in other directories');
is($out, $base_map, 'files containing only excluded tests leave map grouping and edges unchanged');

# 69. Strict AST extraction ignores ordinary failures from excluded tests.
{
    local $ENV{VUB_TS_GRAMMAR_DIR} = 'none';
    write_file('tests/checks.rs', "fn check_rust() { let x = 1; }\n");
    my @strict_args = ('index', '--mode', 'ast', '--index', 'strict.idx', '--json');
    ($rc, $out) = run_tool(@strict_args, '--no-tests', 'src', 'tests');
    is($rc, 0, 'strict AST builds the C corpus when an excluded Rust test has no grammar');
    like($out, qr/"ast_files":3,"treesitter_files":0,"lexer_files":0/,
         'strict AST preserves successfully extracted test units for explicit queries');
    my $cache_inode = (stat 'strict.idx')[1];
    ($rc, $out) = run_tool(@strict_args, '--no-tests', 'src', 'tests');
    like($out, qr/"reused_files":3,"parsed_files":0/, 'excluded parse failure leaves strict AST entries reusable');
    is((stat 'strict.idx')[1], $cache_inode, 'repeating the excluded failure leaves the cache file in place');
    ($rc, $out) = run_tool('similar', 'tests/check.c:1', '--index', 'strict.idx',
        '--mode', 'ast', '--no-tests', '--json', 'src', 'tests');
    is($rc, 0, 'strict AST still accepts an explicitly selected, parseable test as a query');
    like($out, qr/"query":\{[^}]*"file":"tests\/check\.c"/, 'the C test provides the query');
    ($rc, $out) = run_tool_err(@strict_args, 'src', 'tests');
    is($rc, 1, 'strict AST still fails when the unparseable test is included');
    write_file('src/ordinary.rs', "fn production_rust() { let x = 1; }\n");
    ($rc, $out) = run_tool_err(@strict_args, '--no-tests', 'src', 'tests');
    is($rc, 1, 'strict AST still fails on an included source without a grammar');
}

# Explicit extraction failures differ from valid inputs without binary units.
write_file('missing_ir.c', "#include <vub_missing_generated_header.h>\n");
($rc, $out, my $binary_err) = run_tool_err('bin-dupes', '--json', 'missing_ir.c');
is($rc, 1, 'bin-dupes fails when an explicit LLVM input cannot compile');
like($binary_err, qr/cannot extract binary units.*missing_ir[.]c/,
     'binary extraction failure identifies the explicit input');
write_file('empty_ir.c', 'extern int declaration_only(void);');
($rc, $out) = run_tool('bin-dupes', '--json', 'empty_ir.c');
is($rc, 0, 'a binary input with no units is valid');

make_path('archives/nested');
system('ar', 'rcs', 'archives/nested/libclones.a', "$dir/type4.o") == 0
    or die "ar failed";
($rc, $out) = run_tool('bin-dupes', '--json', '--min-nodes', '10',
    '--min-score', '0.80', 'archives');
is($rc, 0, 'binary scan accepts a directory containing a nested static archive');
like($out, qr!archives/nested/libclones[.]a.*"symbol":"sum_!,
     'recursive binary discovery includes the static archive');

# Clang sees nested fallback headers and environment include paths.
make_path('nested_source', 'sdk_high', 'sdk_low');
for my $sdk ('parent', 'CPATH', 'C_INCLUDE_PATH', 'CPLUS_INCLUDE_PATH') {
    local @ENV{qw(CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH)};
    delete @ENV{qw(CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH)};
    my $stem = lc $sdk;
    my $source = "nested_source/$stem.c";
    my $header = $sdk eq 'parent' ? "nested_source/$stem.h" : "sdk_high/$stem.h";
    write_file($source,
        "#include <$stem.h>\n#if ENABLE_SECOND\nint extra(void) { return 2; }\n#endif\nint option_user(void) { return 1; }\n");
    write_file($sdk eq 'parent' ? $header : "sdk_low/$stem.h", "#define ENABLE_SECOND 0\n");
    my @cc_args;
    if ($sdk ne 'parent') {
        $ENV{$sdk} = "$test_map_dir/sdk_high:$test_map_dir/sdk_low";
    }
    if ($sdk eq 'CPLUS_INCLUDE_PATH') {
        write_file('cpp_commands.json',
            qq([{"directory":"$test_map_dir","file":"$source","arguments":["clang","-xc++","$source"]}]));
        @cc_args = ('--compile-commands', 'cpp_commands.json');
    }
    my @index_args = ('index', '--mode', 'ast', '--json', '--index', "$source.idx",
        @cc_args, $source);
    ($rc, $out) = run_tool(@index_args);
    like($out, qr/"parsed_files":1,"functions":1,/, "$sdk provides the initial Clang header");
    ($rc, $out) = run_tool(@index_args);
    like($out, qr/"reused_files":1,"parsed_files":0,/, "$sdk reuses an unchanged Clang entry");
    write_file($header, "#define ENABLE_SECOND 1 /* updated */\n");
    ($rc, $out) = run_tool(@index_args);
    like($out, qr/"parsed_files":1,"functions":2,/, "$sdk updates the cached selection");
    if ($sdk ne 'parent') {
        $ENV{$sdk} = "$test_map_dir/sdk_low:$test_map_dir/sdk_high";
        ($rc, $out) = run_tool(@index_args);
        like($out, qr/"parsed_files":1,"functions":1,/, "$sdk order changes invalidate the cache");
    }
}

# Root-relative module labels come from the production inputs.
make_path('modules/alpha', 'modules/beta', 'neighbor');
write_file('modules/alpha/a.c', $routine);
write_file('modules/alpha/b.c', $routine =~ s/weighted_sum/weighted_other/r);
write_file('modules/beta/c.c', $routine =~ s/weighted_sum/weighted_third/r);
my (undef, $nested_map) = run_tool(@map_args, 'modules');
my $module_edge = qr/"grouped_by":"directory".*"mod_a":"alpha","mod_b":"beta","pairs":2/;
like($nested_map, $module_edge, 'module depth is relative to a single source directory');
($rc, $out) = run_tool(@map_args, "$test_map_dir/modules");
like($out, $module_edge, 'absolute scan root gives the same module labels and pair count');
($rc, $out) = run_tool(@map_args, 'modules', 'tests', 'examples');
is($out, $nested_map, 'test-only roots leave the nested production edges unchanged');
chdir 'neighbor' or die "chdir neighbor: $!";
($rc, $out) = run_tool(@map_args, '../modules/alpha', '../modules/beta');
like($out, $module_edge, 'inputs outside the working directory use their common root');
chdir '..' or die "restore test directory: $!";

# Array bounds are part of a generic signature. Test-only inner attributes
# cover the entire body of the crate or module.
write_file('inner_module.rs', <<'RS');
mod harness {
    #![cfg(test)]
    fn compile_test() { let case = 1; }
    mod helpers { fn assist_test() { let case = 2; } }
}
fn take<T: AsRef<[i32; 4]>>(list: T) {
    let items = list.as_ref();
}
RS
write_file('inner_crate.rs', <<'RS');
#!/usr/bin/env rust-script
#![allow(unused)]
#![cfg(test)]
fn crate_test() { let case = 3; }
RS
for my $mode ('lexer', 'ast') {
    SKIP: {
        skip 'tree-sitter-rust unavailable in build or system', 4
            if $mode eq 'ast' && !($built_with_ts && @rust_grammars);
        my @args = ('index', '--mode', $mode, '--no-cache', '--json', '--min-nodes', '1',
            'inner_module.rs', 'inner_crate.rs');
        ($rc, $out) = run_tool(@args);
        is($rc, 0, "Rust $mode extracts functions with generic array bounds");
        like($out, qr/"functions":4,/, "Rust $mode sees all four functions");
        ($rc, $out) = run_tool(@args, '--no-tests');
        is($rc, 0, "Rust $mode filters inner test attributes");
        like($out, qr/"functions":1,/, "Rust $mode keeps only the sibling production function");
    }
}
SKIP: {
    skip 'tree-sitter-rust unavailable in build or system', 2
        unless $built_with_ts && @rust_grammars;
    write_file('wide.rs', ("//! Module documentation.\n" x 1024) .
        "fn wide() {\n  let mut i = 0;\n" .
        ("  while i < 5 {\n    i += 1;\n  }\n" x 300) . "}\n");
    ($rc, $out) = run_tool('index', '--mode', 'ast', '--no-cache', '--json',
        '--min-nodes', '1', 'wide.rs');
    is($rc, 0, 'tree-sitter extracts a wide Rust function after long documentation');
    like($out, qr/"functions":1,"sub_blocks":300,/,
         'all 300 direct loops are indexed');
}

chdir $orig or die "chdir back: $!";
done_testing();
