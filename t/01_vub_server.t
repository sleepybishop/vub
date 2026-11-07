#!/usr/bin/env perl
use strict;
use warnings;
use Test::More;
use Time::HiRes qw(sleep);

plan tests => 10;

# Environment setup
$ENV{VUB_HOST} = '127.0.0.1';
$ENV{VUB_PORT} = 8999;

# Ensure clean slate: delete test storage file
unlink 'vub_test_data.bin';

# Start vub_server in the background pointing to the test config
my $pid = fork();
if (!defined $pid) {
    die "Failed to fork: $!";
}

if ($pid == 0) {
    # Child process: execute server
    # The tests run from the vub/src/ directory, where the vub_server binary is located.
    exec('./vub_server', '../t/vub_test.ini') or die "Failed to exec vub_server: $!";
}

# Wait for server to bind to port and initialize
sleep(1.0);

# Ensure we clean up the server process even if tests exit early
my $cleaned_up = 0;
END {
    if ($pid && !$cleaned_up) {
        # Send SIGTERM to the server if it is still running
        kill('TERM', $pid);
        waitpid($pid, 0);
        unlink 'vub_test_data.bin';
        $cleaned_up = 1;
    }
}

# Test 1: Check status reports correct values
my $status_out = `./vub_tool status`;
like($status_out, qr/status:\s*ok/, 'status command returns ok');
like($status_out, qr/dimension:\s*128/, 'status reports correct dimension (128)');

# Test 2: Check ping command
my $ping_out = `./vub_tool ping`;
is($ping_out, "pong\n", 'ping command returns pong');

# Test 3: Insert text document
my $insert_out = `./vub_tool insert doc1 "artificial intelligence and machine learning"`;
like($insert_out, qr/Status:\s*ok/, 'insert response status is ok');
like($insert_out, qr/Action:\s*inserted/, 'insert action is reported as inserted');

# Test 4: Query similarity
my $query_out = `./vub_tool query "machine learning" 1`;
like($query_out, qr/Status:\s*ok/, 'query response status is ok');
like($query_out, qr/ID:\s*doc1,\s*Score:\s*0\.[0-9]+/, 'query returns doc1 with similarity score');

# Test 4.5: Get popular tags
my $poptags_out = `./vub_tool get_popular_tags 5`;
like($poptags_out, qr/ok:\s*count=/, 'get_popular_tags returns popular tags count');

# Test 5: Delete document
my $delete_out = `./vub_tool delete doc1`;
like($delete_out, qr/ok:\s*deleted/, 'delete response is ok: deleted');

# Test 6: Shutdown server gracefully
my $shutdown_out = `./vub_tool shutdown`;
like($shutdown_out, qr/ok:\s*shutting\s*down/, 'shutdown command returns ok: shutting down');

# Wait for child to exit completely
waitpid($pid, 0);
$cleaned_up = 1;
unlink 'vub_test_data.bin';
