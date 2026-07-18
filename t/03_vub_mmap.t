#!/usr/bin/env perl
use strict;
use warnings;
use Test::More;
use Time::HiRes qw(sleep);

plan tests => 7;

$ENV{VUB_HOST} = '127.0.0.1';
$ENV{VUB_PORT} = 8999;

unlink 'vub_test_data.bin';

# 1. Start vub_server with an empty database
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

# 2. Insert two different documents
my $insert1 = `./vub_tool insert doc_m1 "quantum computing and physics research"`;
like($insert1, qr/Status:\s*ok/, 'insert doc_m1 status is ok');

my $insert2 = `./vub_tool insert doc_m2 "organic coffee beans roasting temperature"`;
like($insert2, qr/Status:\s*ok/, 'insert doc_m2 status is ok');

# 3. Save database state and shut down server gracefully
my $save_out = `./vub_tool save`;
like($save_out, qr/saved\s+to/, 'save command reports successful save');

my $shutdown_out = `./vub_tool shutdown`;
like($shutdown_out, qr/ok:\s*shutting\s*down/, 'shutdown server');
waitpid($pid, 0);

# 4. Relaunch vub_server to trigger memory-mapped zero-copy load of existing state
$pid = fork();
if ($pid == 0) {
    exec('./vub_server', '../t/vub_test.ini') or die "Failed to exec: $!";
}
sleep(1.0);
$cleaned_up = 0; # reset for the new pid

# 5. Query to verify memory-mapped vectors are successfully queried
my $query_out = `./vub_tool query "physics and quantum" 1`;
like($query_out, qr/doc_m1/, 'query matches doc_m1 from loaded memory-map');

my $query_out2 = `./vub_tool query "coffee roasting" 1`;
like($query_out2, qr/doc_m2/, 'query matches doc_m2 from loaded memory-map');

# 6. Shut down server
my $shutdown_out2 = `./vub_tool shutdown`;
like($shutdown_out2, qr/ok:\s*shutting\s*down/, 'second shutdown server');
waitpid($pid, 0);
$cleaned_up = 1;

unlink 'vub_test_data.bin';
