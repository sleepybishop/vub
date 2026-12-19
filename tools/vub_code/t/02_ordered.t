#!/usr/bin/env perl
use strict;
use warnings;
use Cwd qw(abs_path getcwd);
use File::Temp qw(tempdir);
use JSON::PP qw(decode_json);
use Test::More;

my $tool = abs_path('./vub_code');
my $orig = getcwd();
my $dir = tempdir(CLEANUP => 1);
chdir $dir or die "chdir $dir: $!";

sub routine {
    my ($name, $var, @ops) = @_;
    open my $fh, '>', "$name.c" or die "write $name.c: $!";
    print {$fh} "unsigned $name(unsigned $var) {\n";
    print {$fh} "  $var $_ 3;\n" for @ops;
    print {$fh} "  return $var;\n}\n";
    close $fh or die "close $name.c: $!";
}

sub run_tool {
    my ($expected, $cmd, @args) = @_;
    open my $pipe, '-|', $tool, $cmd, '--json', '--kind', 'fn', @args
        or die "run vub_code: $!";
    local $/;
    my $out = <$pipe>;
    close $pipe;
    is($?, $expected << 8, "$cmd @args exits $expected") or diag($out);
    return decode_json($out);
}

# Keeping the first operator in place preserves even the lexer n-grams at
# the opening brace. The extra statement breaks the vector tie deliberately.
my @ops = qw(+= -= *= /= %= ^= |= &= <<= >>=);
routine('original', 'x', @ops);
routine('renamed', 'y', @ops);
routine('reversed', 'z', $ops[0], reverse @ops[1 .. $#ops]);
routine('inserted', 'v', @ops[0 .. 3], '+=', @ops[4 .. $#ops]);

my @pair = qw(--mode lexer original.c reversed.c);
my @family = (@pair, 'inserted.c', 'renamed.c');
my @query = ('similar', 'original.c:2', @family, '--min-score', 0);
my $fresh = run_tool(0, @query);
is_deeply([map { $_->{name} } @{$fresh->{matches}}],
          [qw(renamed inserted reversed)], 'statement order outranks identical feature counts');
is(run_tool(0, 'index', @family)->{reused_files}, 4, 'all four files reused');
is_deeply(run_tool(0, @query), $fresh, 'cached sequences give the same ranking and scores');

my @top = ('similar', 'original.c:2', @pair, 'inserted.c', '--top', 1);
is(run_tool(0, @top)->{matches}[0]{name}, 'inserted', 'rerank before limiting results');
is(run_tool(0, 'similar', 'original.c:2', '--mode', 'ast', '--top', 1,
            qw(original.c inserted.c reversed.c))->{matches}[0]{name},
   'inserted', 'AST statement order also distinguishes the reordered body');

is_deeply(run_tool(0, 'dupes', @pair, '--fail-on-score', 0.85), [],
          'reordering alone does not trigger the duplicate gate');
my $groups = run_tool(0, 'clusters', @family);
is_deeply([map { [sort map { $_->{name} } @{$_->{members}}] } @$groups],
          [[qw(inserted original renamed)]], 'cluster excludes the reordered body');

# Intent-to-add exposes only the two new routines to git diff without a commit.
system(qw(git init -q)) == 0 or die "git init failed";
system(qw(git add original.c)) == 0 or die "git add failed";
system(qw(git add -N reversed.c renamed.c)) == 0 or die "git add -N failed";
my @gate = ('diff-check', '--min-score', 0.85, '--fail-on-score', 0.85);
is_deeply(run_tool(0, @gate, @pair), [], 'reordered code clears the diff gate');
my $review = run_tool(0, 'diff-check', @pair, '--min-score', 0, '--fail-on-score', 0.85);
is($review->[0]{related}[0]{relation}, 'sibling', 'lowering the display threshold keeps CI green');
my $hits = run_tool(2, @gate, @pair, 'renamed.c');
is_deeply([map { $_->{changed}{name} } @$hits], ['renamed'],
          'only the renamed copy trips the diff gate');

is(run_tool(0, @top, '--no-verify')->{matches}[0]{name}, 'reversed',
   'vector-only search favors the reordered body');
is(run_tool(2, @gate, @pair, '--no-verify')->[0]{related}[0]{score}, 1,
   'opting out restores the original vector-only CI score');

# A guard introduces vector features, but leaves the rest of the body intact.
open my $guard, '>', 'guarded.c' or die $!;
print {$guard} "unsigned guarded(unsigned x) {\n  if (!x || x > 1000) return 0;\n";
print {$guard} "  x $_ 3;\n" for @ops;
print {$guard} "  return x;\n}\n";
close $guard or die $!;
system(qw(git add -N guarded.c)) == 0 or die 'git add -N failed';
my @promoted = qw(--mode lexer --min-score 0.87 --fail-on-score 0.87 original.c guarded.c);
for my $cmd ('dupes', 'diff-check') {
    is_deeply(run_tool(0, $cmd, @promoted, '--no-verify'), [],
              "$cmd vector score falls below the cutoff");
    is(scalar @{run_tool(2, $cmd, @promoted)}, 1,
       "$cmd verifies candidates before the display and CI thresholds");
}

# An identical long prefix must not mask reordering beyond the sketch limit.
my @prefix = ('+=') x 200;
my @tail = map { ($_) x 100 } @ops;
routine('long_one', 'x', @prefix, @tail);
routine('long_two', 'y', @prefix, reverse @tail);
is_deeply(run_tool(0, 'dupes', qw(--mode lexer --min-score 0.75 long_one.c long_two.c)), [],
          'large token comparison falls back to ordered statements without cosine dilution');

# Clang units containing preprocessor directives rely on compiled statement order.
open my $pp, '>', 'ifdef_order.c' or die $!;
print {$pp} "unsigned pp_fwd(unsigned x) {\n#ifdef UNUSED_BRANCH\n  x = 0;\n#endif\n";
print {$pp} "  x $_ 3;\n" for @ops;
print {$pp} "  return x;\n}\n";
print {$pp} "unsigned pp_rev(unsigned y) {\n#ifdef UNUSED_BRANCH\n  y = 0;\n#endif\n";
print {$pp} "  y $_ 3;\n" for ($ops[0], reverse @ops[1 .. $#ops]);
print {$pp} "  return y;\n}\n";
close $pp or die $!;
is_deeply(run_tool(0, 'dupes', qw(--mode ast --min-score 0.75 ifdef_order.c)), [],
          'Clang #ifdef unit falls back to compiled statement order');
is(scalar @{run_tool(0, 'dupes', qw(--mode ast --min-score 0.75 --no-verify ifdef_order.c))}, 1,
   'Clang #ifdef pair still matches under vector-only scoring');

# Macro-generated Clang functions must not lose matches to unexpanded call tokens.
open my $mac, '>', 'macro_fn.c' or die $!;
print {$mac} "#define DEF_SEQ(fn, v) unsigned fn(unsigned v) { \\\n";
print {$mac} "  v $_ 3; \\\n" for @ops;
print {$mac} "  return v; }\n";
print {$mac} "DEF_SEQ(\n  macro_ver,\n  a\n)\n";
print {$mac} "unsigned plain_ver(unsigned b) {\n";
print {$mac} "  b $_ 3;\n" for @ops;
print {$mac} "  return b;\n}\n";
close $mac or die $!;
my $mac_sim = run_tool(0, 'similar', 'macro_fn.c:18',
                       qw(--mode ast --min-lines 1 --min-score 0.90 macro_fn.c));
is($mac_sim->{matches}[0]{name}, 'macro_ver',
   'Clang macro-generated function matches hand-written equivalent');

# Cross-module map respects ordered verification.
mkdir 'mod_a' or die "mkdir mod_a: $!";
mkdir 'mod_b' or die "mkdir mod_b: $!";
for my $pair (['mod_a/a.c', 'mod_a_fn', 'x', \@ops],
              ['mod_b/b.c', 'mod_b_fn', 'y', [$ops[0], reverse @ops[1 .. $#ops]]]) {
    open my $mf, '>', $pair->[0] or die "write $pair->[0]: $!";
    print {$mf} "unsigned $pair->[1](unsigned $pair->[2]) {\n";
    print {$mf} "  $pair->[2] $_ 3;\n" for @{$pair->[3]};
    print {$mf} "  return $pair->[2];\n}\n";
    close $mf or die "close $pair->[0]: $!";
}
my $map_ver = run_tool(0, 'map', qw(--mode lexer mod_a mod_b));
my $map_raw = run_tool(0, 'map', qw(--mode lexer --no-verify mod_a mod_b));
is(scalar @{$map_ver->{edges}}, 0, 'map filters reordered cross-module pair');
is(scalar @{$map_raw->{edges}}, 1, 'map --no-verify retains vector-only cross-module pair');

chdir $orig or die "chdir $orig: $!";
done_testing();
