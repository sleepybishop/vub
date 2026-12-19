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
make_path("$directory/src", "$directory/deps/vex");
copy("$FindBin::Bin/../Makefile", "$directory/Makefile") or die "copy Makefile: $!";
copy("$FindBin::Bin/../tree-sitter.mk", "$directory/tree-sitter.mk")
    or die "copy tree-sitter.mk: $!";
copy("$FindBin::Bin/../deps/vex/Makefile", "$directory/deps/vex/Makefile")
    or die "copy VEX Makefile: $!";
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
    open my $pipe, '-|', 'make', '-j1', 'src/vub_test_features' or die "make: $!";
    local $/;
    my $output = <$pipe>;
    close $pipe;
    my $status = $?;
    diag($output) if $status;
    return $status == 0;
}
sub executable_value {
    open my $pipe, '-|', './src/vub_test_features' or return '';
    local $/;
    my $output = <$pipe>;
    close $pipe;
    return $? == 0 ? $output : '';
}
ok(build_fixture(), 'root Makefile builds the VEX-dependent fixture');
is(executable_value(), "7\n", 'first executable contains the initial VEX code');
write_fixture('deps/vex/vex.c', <<'C');
#include "vex.h"
int vex_fixture_value(void) { return VEX_FIXTURE_VALUE + 4; }
C
ok(build_fixture(), 'root build accepts a VEX-only source edit');
is(executable_value(), "11\n", 'VEX source edit rebuilds archive and dependent executable');
write_fixture('deps/vex/vex.h', "#define VEX_FIXTURE_VALUE 13\n");
ok(build_fixture(), 'root build accepts a VEX-only header edit');
is(executable_value(), "17\n", 'VEX header edit rebuilds archive and dependent executable');
chdir $original or die "restore cwd: $!";
done_testing();
