#!/usr/bin/env perl
use strict;
use warnings;
use Test::More;
use Time::HiRes qw(sleep);

plan tests => 6;

$ENV{VUB_HOST} = '127.0.0.1';
$ENV{VUB_PORT} = 8999;

unlink 'vub_test_data.bin';

# Start vub_server
my $pid = fork();
if ($pid == 0) {
    exec('./vub_server', '../t/vub_test.ini') or die "Failed to exec: $!";
}
sleep(1.0);

my $cleaned_up = 0;
END {
    if ($pid && !$cleaned_up) {
        kill('TERM', $pid);
        waitpid($pid, 0);
        unlink 'vub_test_data.bin';
        $cleaned_up = 1;
    }
}

# Write a temporary C code file to index
my $test_code_file = 'test_code.c';
open(my $fh, '>', $test_code_file) or die "Could not open $test_code_file: $!";
print $fh <<'EOF';
int add_numbers(int a, int b) {
    int result = a + b;
    return result;
}

void greet_user() {
    printf("hello developer\n");
}
EOF
close($fh);

# Test 1: Insert C code file (which should parse into 2 braced block segments)
my $insert_out = `./vub_tool insert doc_code test_code.c`;
like($insert_out, qr/Status:\s*ok/, 'insert doc_code status is ok');

# Test 2: Query first code block (body contains result and return)
my $query1_out = `./vub_tool query "result return" 1`;
like($query1_out, qr/doc_code/, 'query matches doc_code');
like($query1_out, qr/Lines:\s*1:\d+\s*-\s*4:\d+/, 'surfaces matching location in add_numbers block (lines 1 to 4)');

# Test 3: Query second code block (body contains printf and developer)
my $query2_out = `./vub_tool query "printf developer hello" 1`;
like($query2_out, qr/doc_code/, 'query matches doc_code');
like($query2_out, qr/Lines:\s*6:\d+\s*-\s*8:\d+/, 'surfaces matching location in greet_user block (lines 6 to 8)');

# Test 4: Shutdown server
my $shutdown_out = `./vub_tool shutdown`;
like($shutdown_out, qr/ok:\s*shutting\s*down/, 'shutdown server status ok');

# Cleanup
waitpid($pid, 0);
$cleaned_up = 1;
unlink $test_code_file;
unlink 'vub_test_data.bin';
