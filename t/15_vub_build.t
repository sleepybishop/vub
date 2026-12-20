#!/usr/bin/env perl
use strict;
use warnings;
use Cwd qw(getcwd);
use File::Copy qw(copy);
use File::Path qw(make_path);
use File::Temp qw(tempdir);
use FindBin;
use Test::More;

# Exercise the real dependency graph without rebuilding the shared checkout.
my $directory = tempdir(CLEANUP => 1);
make_path("$directory/src", "$directory/deps/vex",
    "$directory/tools/vub_code", "$directory/tools/vub_log");
copy("$FindBin::Bin/../Makefile", "$directory/Makefile") or die "copy Makefile: $!";
copy("$FindBin::Bin/../tree-sitter.mk", "$directory/tree-sitter.mk")
    or die "copy tree-sitter.mk: $!";
copy("$FindBin::Bin/../deps/vex/Makefile", "$directory/deps/vex/Makefile")
    or die "copy VEX Makefile: $!";
for my $tool ('vub_code', 'vub_log') {
    copy("$FindBin::Bin/../tools/$tool/Makefile", "$directory/tools/$tool/Makefile")
        or die "copy $tool Makefile: $!";
}
sub write_fixture {
    my ($path, $text) = @_;
    open my $file, '>', "$directory/$path" or die "write $path: $!";
    print {$file} $text;
    close $file or die "close $path: $!";
}
write_fixture('src/vub_math.c', "int fixture_math;\n");
write_fixture('src/vub_engine.c', "int fixture_engine;\n");
write_fixture('src/vub_arena.c', "int fixture_arena;\n");
write_fixture('src/vub_test_features.c', <<'C');
#include <stdio.h>
extern int vex_fixture_value(void);
int main(void) { printf("%d\n", vex_fixture_value()); return 0; }
C
write_fixture('deps/vex/vex.h', "#define VEX_FIXTURE_VALUE 7\n");
write_fixture('deps/vex/vex.c', <<'C');
#include "vex.h"
int vex_fixture_value(void) { return VEX_FIXTURE_VALUE; }
C
my $original = getcwd();
chdir $directory or die "chdir: $!";
sub build_fixture {
    my (@args) = @_;
    @args = ('src/vub_test_features') unless @args;
    open my $pipe, '-|', 'make', '-j1', @args or die "make: $!";
    local $/;
    my $output = <$pipe>;
    close $pipe;
    my $status = $?;
    diag($output) if $status;
    # The make shipped with macOS compares mtimes in whole seconds.
    # Keep the next source edit or configuration change after this build.
    sleep 1 if $^O eq 'darwin';
    return wantarray ? ($status == 0, $output) : $status == 0;
}
sub executable_value {
    my ($exe) = @_;
    $exe //= './src/vub_test_features';
    open my $pipe, '-|', $exe or return '';
    local $/;
    my $output = <$pipe>;
    close $pipe;
    return $? == 0 ? $output : '';
}
ok(scalar build_fixture(), 'root Makefile builds the VEX-dependent fixture');
is(executable_value(), "7\n", 'first executable contains the initial VEX code');
write_fixture('deps/vex/vex.c', <<'C');
#include "vex.h"
int vex_fixture_value(void) { return VEX_FIXTURE_VALUE + 4; }
C
ok(scalar build_fixture(), 'root build accepts a VEX-only source edit');
is(executable_value(), "11\n", 'VEX source edit rebuilds archive and dependent executable');
write_fixture('deps/vex/vex.h', "#define VEX_FIXTURE_VALUE 13\n");
ok(scalar build_fixture(), 'root build accepts a VEX-only header edit');
is(executable_value(), "17\n", 'VEX header edit rebuilds archive and dependent executable');
SKIP: {
    skip 'tree-sitter development package unavailable', 16
        if system('pkg-config', '--exists', 'tree-sitter') != 0;
    write_fixture('deps/vex/vex.c', <<'C');
#include "vex.h"
int vex_fixture_value(void) {
#ifdef HAVE_TREE_SITTER
    return VEX_FIXTURE_VALUE + 100;
#else
    return VEX_FIXTURE_VALUE;
#endif
}
C
    write_fixture('tools/vub_code/vub_code.c', <<'C');
#include <stdio.h>
extern int vex_fixture_value(void);
int main(void) {
    int n = vex_fixture_value();
#ifdef HAVE_TREE_SITTER
    n += 1000;
#endif
    printf("%d\n", n);
    return 0;
}
C
    write_fixture('tools/vub_log/vub_log.c', <<'C');
#include <stdio.h>
int main(void) {
#ifdef HAVE_TREE_SITTER
    puts("enabled");
#else
    puts("disabled");
#endif
    return 0;
}
C
    my @root_targets = ('src/vub_test_features', 'tools');
    ok(scalar build_fixture('HAVE_TREE_SITTER=1', @root_targets),
       'top-level build enables Tree-sitter');
    is(executable_value(), "113\n", 'root executable is linked to enabled libvex');
    is(executable_value('./tools/vub_code/vub_code'), "1113\n",
       'code tool and libvex agree on the enabled configuration');
    is(executable_value('./tools/vub_log/vub_log'), "enabled\n",
       'log tool uses the enabled configuration');

    ok(scalar build_fixture('-C', 'tools/vub_code', 'HAVE_TREE_SITTER=0'),
       'standalone code build disables Tree-sitter incrementally');
    is(executable_value('./tools/vub_code/vub_code'), "13\n",
       'standalone code tool and libvex agree on the disabled configuration');
    ok(scalar build_fixture('HAVE_TREE_SITTER=0', @root_targets),
       'top-level build disables Tree-sitter incrementally');
    is(executable_value(), "13\n", 'root executable relinks against disabled libvex');
    is(executable_value('./tools/vub_log/vub_log'), "disabled\n",
       'log tool recompiles with Tree-sitter disabled');

    ok(scalar build_fixture('-C', 'deps/vex', 'HAVE_TREE_SITTER=1'),
       'standalone libvex build enables Tree-sitter again');
    ok(scalar build_fixture('HAVE_TREE_SITTER=1', @root_targets),
       'top-level build re-enables Tree-sitter incrementally');
    is(executable_value(), "113\n", 'root executable relinks against re-enabled libvex');
    is(executable_value('./tools/vub_code/vub_code'), "1113\n",
       'code tool recompiles and relinks with Tree-sitter re-enabled');
    is(executable_value('./tools/vub_log/vub_log'), "enabled\n",
       'log tool recompiles with Tree-sitter re-enabled');
    my ($ok, $build_output) = build_fixture('HAVE_TREE_SITTER=1', @root_targets);
    ok($ok, 'repeating the enabled build succeeds');
    unlike($build_output, qr/touch .*vub-tree-sitter| -c | -o /,
           'unchanged configuration does not rebuild or relink');
}
chdir $original or die "restore cwd: $!";
done_testing();
