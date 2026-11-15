#!/usr/bin/env perl
use strict;
use warnings;
use Cwd qw(abs_path getcwd);
use File::Temp qw(tempdir);
use Test::More;

my $support = abs_path('./vub_test_support');
my $benchmark = abs_path('./vub_bench_matrix');
subtest 'parser regressions' => sub {
    open my $pipe, '-|', $support or die "support regression: $!";
    local $/;
    my $output = <$pipe>;
    close $pipe;
    my $status = $?;
    print map { "# $_\n" } split /\n/, $output;
    is($status, 0, 'support regression executable succeeds');
    unlike($output, qr/^not ok/m, 'all support assertions pass');
    my ($plan) = $output =~ /^1\.\.(\d+)$/m;
    ok(defined $plan && $output =~ /^ok \Q$plan\E -/m,
       'support executable reaches its final assertion');
};

my $original = getcwd();
my $directory = tempdir(CLEANUP => 1);
chdir $directory or die "chdir: $!";
open my $existing, '>', 'vub_matrix_data.bin' or die "create fixture: $!";
print {$existing} "unrelated data\n";
close $existing;
my @args = ('--entries', 2, '--operations', 2, '--writes', 1, '--threads', 1,
            '--segments', 1, '--dimension', 2, '--hnsw-m', 2,
            '--hnsw-ef-construction', 8, '--hnsw-ef-search', 8,
            '--hnsw-delta-limit', 2);
sub run_benchmark {
    my (@extra) = @_;
    open my $pipe, '-|', $benchmark, @args, @extra or die "benchmark: $!";
    local $/;
    my $output = <$pipe>;
    close $pipe;
    return ($? >> 8, $output);
}
sub fixture_preserved {
    open my $file, '<', 'vub_matrix_data.bin' or return 0;
    local $/;
    my $contents = <$file>;
    close $file;
    return $contents eq "unrelated data\n";
}
{
    local $ENV{TMPDIR} = $directory;
    my ($status, $output) = run_benchmark('--scale-search');
    is($status, 0, 'search-only benchmark succeeds');
    ok(fixture_preserved(), 'search-only benchmark preserves existing data');
    ($status, $output) = run_benchmark();
    is($status, 0, 'full benchmark succeeds');
    ok(fixture_preserved(), 'full benchmark preserves existing data');
    my @leftovers = glob "$directory/vub-matrix-*";
    is(scalar @leftovers, 0, 'benchmark removes its own temporary output');
}
{
    local $ENV{TMPDIR} = "$directory/nonexistent";
    my ($status, $output) = run_benchmark();
    isnt($status, 0, 'failed persistence scenario makes benchmark exit nonzero');
    like($output, qr/scenario=save .*failures=1/, 'save failure remains visible');
    ok(fixture_preserved(), 'failed benchmark also preserves unrelated data');
}
chdir $original or die "restore cwd: $!";
done_testing();
