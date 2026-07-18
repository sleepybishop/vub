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

# Write test document with multiple sentences (paragraphs)
# We place it in the current directory (vub/src during tests)
my $test_doc = 'loc_test.txt';
open(my $fh, '>', $test_doc) or die "Could not open $test_doc: $!";
print $fh "Deep learning and neural networks are subfields of artificial intelligence.\n";
print $fh "They are used for natural language processing and computer vision.\n";
close($fh);

# Test 1: Insert document using vub_tool (will parse into multiple segments)
my $insert_out = `./vub_tool insert doc_loc loc_test.txt`;
like($insert_out, qr/Status:\s*ok/, 'insert doc with segments status is ok');

# Test 2: Query first sentence ("neural networks")
my $query1_out = `./vub_tool query "neural networks" 1`;
like($query1_out, qr/doc_loc/, 'query matches doc_loc');
like($query1_out, qr/Lines:\s*1:1\s*-\s*1:\d+,\s*Offset:\s*0-\d+/, 'surfaces matching location in first sentence (line 1)');

# Test 3: Query second sentence ("computer vision")
my $query2_out = `./vub_tool query "computer vision" 1`;
like($query2_out, qr/doc_loc/, 'query matches doc_loc');
like($query2_out, qr/Lines:\s*2:1\s*-\s*2:\d+,\s*Offset:\s*\d+-\d+/, 'surfaces matching location in second sentence (line 2)');

# Shutdown server
my $shutdown_out = `./vub_tool shutdown`;
like($shutdown_out, qr/ok:\s*shutting\s*down/, 'shutdown command returns ok');

# Cleanup
waitpid($pid, 0);
$cleaned_up = 1;
unlink $test_doc;
unlink 'vub_test_data.bin';
