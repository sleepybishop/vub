#!/usr/bin/env perl
use strict;
use warnings;
use Cwd qw(abs_path);
use File::Temp qw(tempdir);
use JSON::PP qw(decode_json);
use Test::More;

my $tool = abs_path('./vub_log');
ok(-x $tool, 'vub_log executable exists');

my $dir = tempdir(CLEANUP => 1);

sub write_file {
    my ($path, $content) = @_;
    open my $fh, '>', $path or die "write $path: $!";
    print {$fh} $content;
    close $fh or die "close $path: $!";
}

sub run_tool {
    my (@args) = @_;
    open my $pipe, '-|', $tool, @args or die "run vub_log: $!";
    local $/;
    my $out = <$pipe>;
    close $pipe;
    return ($? >> 8, defined $out ? $out : '');
}

sub run_tool_stdin {
    my ($input_path, @args) = @_;
    my $cmd = join(' ', map { quotemeta($_) } ($tool, @args)) .
              ' < ' . quotemeta($input_path);
    my $out = `$cmd`;
    return ($? >> 8, defined $out ? $out : '');
}

# 1. Mixed structured/unstructured log clustering + variable cardinality
my $app_log = "$dir/app.log";
write_file($app_log, <<'LOG');
2026-12-16T11:00:01.100Z ERROR [worker-1] pool: connect 10.0.1.4:5432 failed (req=a1b2c3d4e5f6): ETIMEDOUT after 5001ms
2026-12-16T11:00:02.210Z ERROR [worker-2] pool: connect 10.0.1.5:5432 failed (req=99f0e1d2c3b4): ETIMEDOUT after 5009ms
2026-12-16T11:00:03.320Z ERROR [worker-3] pool: connect 10.0.1.6:5432 failed (req=12ab34cd56ef): ETIMEDOUT after 5012ms
2026-12-16T11:00:04.430Z ERROR [worker-4] pool: connect 10.0.1.4:5432 failed (req=ff00ee11dd22): ETIMEDOUT after 5003ms
2026-12-16T11:00:05.500Z INFO [worker-1] http: GET /api/v1/health status=200 latency=1.2ms trace=550e8400-e29b-41d4-a716-446655440000
2026-12-16T11:00:06.500Z INFO [worker-2] http: GET /api/v1/health status=200 latency=1.5ms trace=550e8400-e29b-41d4-a716-446655440001
2026-12-16T11:00:07.600Z {"ts":"2026-12-16T11:00:07Z","level":"info","pod":"api-7f8b9c-x2k9p","msg":"accepted conn from 192.168.1.10"}
2026-12-16T11:00:08.600Z {"ts":"2026-12-16T11:00:08Z","level":"info","pod":"api-9a4e1d-m8n3q","msg":"accepted conn from 192.168.1.11"}
2026-12-16T11:00:09.900Z FATAL [worker-9] storage: checksum mismatch on block 99812 expected 0xdeadbeef got 0xcafebabe
LOG

my ($rc, $out) = run_tool('cluster', $app_log);
is($rc, 0, 'cluster succeeds on app.log');
like($out, qr/clustered 9 units into 4 structural templates/, 'collapses 9 lines into 4 templates');
like($out, qr/\[1\] 4x .*pool: connect <IP>:<NUM> failed \(req=<HEX>\): ETIMEDOUT after <NUM>ms/s,
     'normalizes IP, port, hex req ID, and duration unit');
like($out, qr/<IP> \(3 unique:/, 'tracks unique IP cardinality (3 unique across 4 lines)');
like($out, qr/pod":"api-<HEX>-<ID>"/, 'normalizes k8s pod suffixes inside JSON logs');

($rc, $out) = run_tool('cluster', '--sort', 'rare', '--top-k', '1', $app_log);
is($rc, 0, 'cluster --sort rare succeeds');
like($out, qr/checksum mismatch on block <NUM> expected <HEX> got <HEX>/,
     'sort rare surfaces singleton FATAL first');

($rc, $out) = run_tool_stdin($app_log, 'cluster', '--json');
is($rc, 0, 'cluster reads from stdin with --json');
like($out, qr/"command":"cluster".*"total_units":9.*"unique_clusters":4/,
     'stdin cluster JSON reports exact counts');

# 2. Multi-line stack trace grouping (ASan crashes)
my $crash_log = "$dir/crashes.log";
write_file($crash_log, <<'LOG');
==1001==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x602000000014
    #0 0x55a1b2c3 in parse_header /home/ci/build-42/src/net.c:88
    #1 0x55a1b2f0 in handle_conn /home/ci/build-42/src/server.c:214

==2044==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x6020000000f8
    #0 0x7fa19901 in parse_header /tmp/workspace-99/src/net.c:88
    #1 0x7fa19955 in handle_conn /tmp/workspace-99/src/server.c:214

==3099==ERROR: AddressSanitizer: use-after-free on address 0x603000000120
    #0 0x55bb1100 in evict_entry /home/ci/build-42/src/cache.c:302
    #1 0x55bb1180 in flush_ring /home/ci/build-42/src/cache.c:411
LOG

($rc, $out) = run_tool('cluster', $crash_log);
is($rc, 0, 'cluster succeeds on multi-line ASan stack traces');
like($out, qr/clustered 3 units into 2 structural templates/,
     'groups 3 multi-line traces into 2 distinct crash clusters');
like($out, qr/\[1\] 2x .*AddressSanitizer: heap-buffer-overflow.*<PATH>\/net\.c:<NUM>/s,
     'preserves source basename while stripping CI build paths');

# 3. Baseline persistence (.vub) + novel anomaly detection + CI gate
my $healthy_log = "$dir/healthy.log";
write_file($healthy_log, <<'LOG');
2026-12-16T10:00:01Z INFO [worker-1] http: GET /api/v1/health status=200 latency=1.1ms
2026-12-16T10:00:02Z INFO [worker-2] http: GET /api/v1/health status=200 latency=1.4ms
2026-12-16T10:00:03Z INFO [worker-1] db: pool idle=8 active=2 wait=0.3ms
2026-12-16T10:00:04Z INFO [worker-3] scheduler: heartbeat ok node=10.0.1.2
LOG

my $base_vub = "$dir/healthy.vub";
($rc, $out) = run_tool('baseline', '-o', $base_vub, $healthy_log);
is($rc, 0, 'baseline saves reusable .vub index');
ok(-s $base_vub > 0, 'baseline .vub file is non-empty');
{
    open my $fh, '<:raw', $base_vub or die "open $base_vub: $!";
    read($fh, my $magic, 4);
    close $fh;
    is($magic, 'VUB3', 'baseline writes the current VUB3 format');
}
like($out, qr/3 unique templates from 4 units/, 'baseline deduplicates healthy templates');

my $clean_log = "$dir/clean.log";
write_file($clean_log, <<'LOG');
2026-12-16T12:00:01Z INFO [worker-99] http: GET /api/v1/health status=200 latency=2.9ms
2026-12-16T12:00:02Z INFO [worker-42] db: pool idle=4 active=6 wait=1.8ms
2026-12-16T12:00:03Z INFO [worker-17] scheduler: heartbeat ok node=10.0.9.8
LOG

($rc, $out) = run_tool('novel', '--baseline', $base_vub, '--fail-on-novel', $clean_log);
is($rc, 0, 'novel --fail-on-novel exits 0 on healthy log with new variables');
like($out, qr/novel: 0 unseen units/, 'zero false-positive novel lines on clean log');

my $incident_log = "$dir/incident.log";
write_file($incident_log, <<'LOG');
2026-12-16T12:05:01Z INFO [worker-11] http: GET /api/v1/health status=200 latency=1.3ms
2026-12-16T12:05:02Z INFO [worker-12] db: pool idle=5 active=5 wait=0.9ms
2026-12-16T12:05:03Z ERROR [worker-12] tls: certificate expired for peer 10.9.8.7 (serial=9f8e7d6c5b4a)
2026-12-16T12:05:04Z ERROR [worker-13] tls: certificate expired for peer 10.9.8.8 (serial=1a2b3c4d5e6f)
2026-12-16T12:05:05Z INFO [worker-14] scheduler: heartbeat ok node=10.0.1.9
2026-12-16T12:05:06Z FATAL [worker-15] storage: wal corruption at offset 0x0040f120
LOG

($rc, $out) = run_tool('novel', '--baseline', $base_vub, '--fail-on-novel', $incident_log);
is($rc, 2, 'novel --fail-on-novel exits 2 when unseen errors appear');
like($out, qr/novel: 3 unseen units \(2 unique\) out of 6 scanned/,
     'isolates exactly 3 unseen lines (2 unique templates) from incident log');
like($out, qr/certificate expired for peer <IP>/, 'surfaces novel TLS error');
like($out, qr/wal corruption at offset <HEX>/, 'surfaces novel WAL error');
unlike($out, qr/heartbeat ok/, 'suppresses known baseline lines');

($rc, $out) = run_tool('novel', '--baseline', $healthy_log, '--raw', $incident_log);
is($rc, 0, 'novel works directly with raw healthy log baseline and --raw');
like($out, qr/certificate expired for peer 10\.9\.8\.7/, '--raw outputs raw unseen line');
unlike($out, qr/heartbeat ok/, '--raw omits baseline-matching lines');

# 4. Historical crash match (block similarity)
my $query_crash = "$dir/query_crash.txt";
write_file($query_crash, <<'LOG');
==9988==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x602000001234
    #0 0x40123400 in parse_header /var/build/job-77/src/net.c:88
    #1 0x40123490 in handle_conn /var/build/job-77/src/server.c:214
LOG

($rc, $out) = run_tool('match', '--threshold', '0.85', '--fail-on-score', '0.90',
                       $query_crash, $crash_log, $app_log);
is($rc, 2, 'match --fail-on-score exits 2 on matching historical crash');
like($out, qr/score=1\.000.*crashes\.log:1-3/, 'matches historical heap-buffer-overflow trace at score 1.000');
unlike($out, qr/use-after-free/, 'filters out unrelated use-after-free trace');

($rc, $out) = run_tool_stdin($query_crash, 'match', '--json', '-', $crash_log);
is($rc, 0, 'match reads query snippet from stdin (-)');
like($out, qr/"command":"match".*"score":1\.0000/, 'stdin match JSON returns 1.0000 hit');

# 5. Interleaved multi-step failure cascade via vub_match_sequence (trace)
my $cascade = "$dir/cascade.log";
write_file($cascade, <<'LOG');
2026-12-16T09:00:00Z WARN [raft-1] consensus: lease expired for leader 10.0.0.1 term=4
2026-12-16T09:00:01Z WARN [raft-1] net: reconnect backoff 250ms to peer 10.0.0.2:9000
2026-12-16T09:00:02Z ERROR [raft-1] storage: rejected stale epoch write term=4 expected=5
2026-12-16T09:00:03Z FATAL [raft-1] daemon: aborting after unrecoverable split-brain
LOG

my $noisy = "$dir/noisy.log";
my $noisy_text = '';
for my $i (1 .. 60) {
    $noisy_text .= sprintf("2026-12-16T14:00:%02dZ INFO [worker-%d] heartbeat ok node=10.1.0.%d\n",
                           $i % 60, $i % 4, ($i % 50) + 1);
}
# Interleave the 4 cascade events across lines 61..82 with unrelated traffic in between
$noisy_text .= "2026-12-16T14:01:01Z WARN [raft-7] consensus: lease expired for leader 10.9.9.1 term=19\n";
for my $i (1 .. 5) {
    $noisy_text .= "2026-12-16T14:01:01Z INFO [worker-$i] http: GET /metrics status=200 latency=0.${i}ms\n";
}
$noisy_text .= "2026-12-16T14:01:02Z WARN [raft-7] net: reconnect backoff 500ms to peer 10.9.9.2:9000\n";
for my $i (1 .. 6) {
    $noisy_text .= "2026-12-16T14:01:02Z INFO [worker-$i] cache: hit ratio=98.${i}%\n";
}
$noisy_text .= "2026-12-16T14:01:03Z ERROR [raft-7] storage: rejected stale epoch write term=19 expected=20\n";
for my $i (1 .. 5) {
    $noisy_text .= "2026-12-16T14:01:03Z INFO [worker-$i] heartbeat ok node=10.1.0.$i\n";
}
$noisy_text .= "2026-12-16T14:01:04Z FATAL [raft-7] daemon: aborting after unrecoverable split-brain\n";
for my $i (1 .. 50) {
    $noisy_text .= sprintf("2026-12-16T14:02:%02dZ INFO [worker-%d] heartbeat ok node=10.1.0.%d\n",
                           $i % 60, $i % 4, ($i % 50) + 1);
}
write_file($noisy, $noisy_text);

($rc, $out) = run_tool('trace', '--window', '32', '--fail-on-score', '0.95', $cascade, $noisy);
is($rc, 2, 'trace --fail-on-score exits 2 on full cascade alignment');
like($out, qr/score=1\.000 \(4\/4 events\)  \Q$noisy\E:61-80/,
     'pinpoints exact 4/4 interleaved cascade span (lines 61-80) inside noisy log');

($rc, $out) = run_tool('trace', '--use-time', '--window', '5', '--json', $cascade, $noisy);
is($rc, 0, 'trace --use-time --json succeeds');
like($out, qr/"command":"trace".*"start_line":61,"end_line":80,"matched":4,"total":4,"score":1\.0000/,
     'timestamp-based trace alignment finds exact span in JSON output');

# 6. Multiple saved .vub baselines loaded and merged cleanly
my $b1_log = "$dir/b1.log";
my $b2_log = "$dir/b2.log";
my $b1_vub = "$dir/b1.vub";
my $b2_vub = "$dir/b2.vub";
my $mix_log = "$dir/mix.log";
write_file($b1_log, "2026-12-16T10:00:01Z INFO [svc-a] alpha service ready port=8001\n");
write_file($b2_log, "2026-12-16T10:00:02Z INFO [svc-b] beta worker connected peer=10.0.0.5\n");
write_file($mix_log, <<'LOG');
2026-12-16T10:01:01Z INFO [svc-a] alpha service ready port=8002
2026-12-16T10:01:02Z INFO [svc-b] beta worker connected peer=10.0.0.9
2026-12-16T10:01:03Z ERROR [svc-c] gamma disk checksum mismatch sector=9911
LOG
($rc, $out) = run_tool('baseline', '-o', $b1_vub, $b1_log);
is($rc, 0, 'saves first .vub baseline');
($rc, $out) = run_tool('baseline', '-o', $b2_vub, $b2_log);
is($rc, 0, 'saves second .vub baseline');
($rc, $out) = run_tool('novel', '--baseline', $b1_vub, '--baseline', $b2_vub,
                       '--raw', '--threshold', '0.85', $mix_log);
is($rc, 0, 'novel loads multiple .vub baseline indexes');
like($out, qr/gamma disk checksum mismatch/, 'multi-baseline novel surfaces unseen line');
unlike($out, qr/alpha service ready|beta worker connected/,
       'multi-baseline novel suppresses templates from both .vub baselines');

# 7. Merging near-duplicate clusters retains variable slot statistics
my $merge_log = "$dir/merge_slots.log";
write_file($merge_log, <<'LOG');
2026-12-16T10:00:01Z ERROR [db] connection timeout peer=10.0.0.1 retrying soon
2026-12-16T10:00:02Z ERROR [db] connection timeout peer=10.0.0.2 retrying soon
2026-12-16T10:00:03Z ERROR [db] connection timeout peer=10.0.0.3 retrying now
LOG
($rc, $out) = run_tool('cluster', '--threshold', '0.70', '--json', $merge_log);
is($rc, 0, 'cluster merge succeeds');
like($out, qr/"count":3.*"variants":2.*"unique":3/,
     'merged log cluster retains variable slot cardinality from merged variants');

# 8. Match uses the entire multi-line query snippet
my $m_corpus = "$dir/match_multi.log";
my $m_query  = "$dir/match_query.txt";
write_file($m_corpus, <<'LOG');
ERROR: request failed in gateway
    caused by: dns lookup timeout host=api.internal

ERROR: request failed in gateway
    caused by: tls certificate expired issuer=rootca
LOG
write_file($m_query, <<'LOG');
ERROR: request failed in gateway
caused by: tls certificate expired issuer=rootca
LOG
($rc, $out) = run_tool('match', '--mode', 'block', '--top-k', '1', '--json', $m_query, $m_corpus);
is($rc, 0, 'match succeeds on multi-line query snippet');
like($out, qr/tls certificate expired/, 'match uses all lines of query snippet to rank corpus');

# 9. Exact LCS trace alignment with repeated earlier event + month-boundary/TZ timestamps
my $rep_log = "$dir/rep_trace.log";
write_file($rep_log, <<'LOG');
2026-02-28T23:59:59Z WARN [raft-7] consensus: lease expired for leader 10.9.9.1 term=19
2026-02-28T23:59:59Z ERROR [raft-7] storage: rejected stale epoch write term=18 expected=19
2026-03-01T00:00:00Z WARN [raft-7] net: reconnect backoff 500ms to peer 10.9.9.2:9000
2026-03-01T02:00:01+02:00 ERROR [raft-7] storage: rejected stale epoch write term=19 expected=20
2026-03-01T00:00:02Z FATAL [raft-7] daemon: aborting after unrecoverable split-brain
LOG
($rc, $out) = run_tool('trace', '--use-time', '--window', '10', '--json', $cascade, $rep_log);
is($rc, 0, 'trace succeeds across Feb->Mar boundary, TZ offset, and repeated earlier event');
like($out, qr/"matched":4,"total":4,"score":1\.0000/,
     'trace finds exact 4/4 subsequence across month boundary, TZ offset, and earlier duplicate event');

# 10. Read errors (such as passing a directory) fail instead of returning 0
($rc, $out) = run_tool('cluster', $dir);
ok($rc != 0, 'cluster reports non-zero error when input cannot be read as a log file');

# 11. match handles query snippets longer than VUB_LOG_MAX_BLOCK_LINES (64) without overflow
my $long_q = "$dir/long_query.txt";
my $long_c = "$dir/long_corpus.log";
my $long_txt = '';
for my $li (1 .. 100) {
    $long_txt .= "    frame #$li in worker_step_$li src/engine.c:$li\n";
}
write_file($long_q, "ERROR: deep stack overflow\n$long_txt");
write_file($long_c, "ERROR: deep stack overflow\n$long_txt\n\nINFO: unrelated heartbeat ok\n");
($rc, $out) = run_tool('match', '--mode', 'block', '--top-k', '1', '--json', $long_q, $long_c);
is($rc, 0, 'match handles >64-line query snippet cleanly');
like($out, qr/"score":1\.0000.*"start_line":1,"end_line":101\b/,
     'long >64-line corpus block and query snippet share consistent block boundaries at score 1.0000');

# 12. Streamed raw baseline via FIFO is not drained by .vub magic detection
require POSIX;
my $fifo = "$dir/baseline.fifo";
POSIX::mkfifo($fifo, 0600) or die "mkfifo $fifo: $!";
my $stream_tgt = "$dir/stream_target.log";
write_file($stream_tgt, <<'LOG');
2026-12-16T10:00:01Z INFO [api] streamed healthy message id=100
2026-12-16T10:00:02Z ERROR [api] streamed unseen failure code=999
LOG
my $writer = fork();
die "fork failed: $!" unless defined $writer;
if ($writer == 0) {
    open my $fh, '>', $fifo or POSIX::_exit(1);
    print {$fh} "2026-12-16T09:00:01Z INFO [api] streamed healthy message id=42\n";
    close $fh;
    POSIX::_exit(0);
}
($rc, $out) = run_tool('novel', '--baseline', $fifo, '--raw', '--threshold', '0.85', $stream_tgt);
waitpid($writer, 0);
is($rc, 0, 'novel succeeds with FIFO-streamed baseline');
like($out, qr/streamed unseen failure/, 'FIFO baseline surfaces novel log line');
unlike($out, qr/streamed healthy message/, 'FIFO baseline suppresses healthy line without being drained');

# 13. Corrupt second .vub baseline reports an error during merge
my $bad_vub = "$dir/bad.vub";
{
    open my $bfh, '>:raw', $bad_vub or die "open $bad_vub: $!";
    print {$bfh} "VUB3\x00\x00\x00\x00";
    close $bfh;
}
($rc, $out) = run_tool('novel', '--baseline', $b1_vub, '--baseline', $bad_vub, $mix_log);
ok($rc != 0, 'novel fails when merging a corrupt second .vub baseline');
my $old_baseline = "$dir/renamed-legacy.log";
my $legacy_bytes = 'VUB2' . pack('l3', 256, 0, 0);
write_file($old_baseline, $legacy_bytes);
($rc, $out) = run_tool('novel', '--baseline', $old_baseline, $mix_log);
is($rc, 1, 'renamed VUB2 index is rejected instead of read as a log');
($rc, $out) = run_tool('novel', '--baseline', $b1_vub, '--baseline', $old_baseline, $mix_log);
is($rc, 1, 'VUB2 index is rejected as a secondary baseline');
($rc, $out) = run_tool_stdin($old_baseline, 'novel', '--baseline', '-', $mix_log);
is($rc, 1, 'binary VUB2 index is rejected on raw baseline stdin');
my $bogus_baseline = "$dir/bogus.vub";
for my $version_and_file (['VUB2', $old_baseline], ['VUB3', $base_vub]) {
    my ($version, $file) = @$version_and_file;
    ($rc, $out) = run_tool('baseline', '-o', $bogus_baseline, $file);
    is($rc, 1, "baseline builder rejects a saved $version index file");
    ($rc, $out) = run_tool_stdin($file, 'baseline', '-o', $bogus_baseline);
    is($rc, 1, "baseline builder rejects a saved $version index on stdin");
}
ok(!-e $bogus_baseline, 'baseline builder does not write output for saved-index input');
($rc, $out) = run_tool_stdin($healthy_log, 'novel', '--baseline', '-', '--fail-on-novel', $healthy_log);
is($rc, 0, 'raw baseline stdin still matches the healthy log');

my $old_fifo = "$dir/legacy.fifo";
POSIX::mkfifo($old_fifo, 0600) or die "mkfifo $old_fifo: $!";
my $legacy_writer = fork();
die "fork failed: $!" unless defined $legacy_writer;
if ($legacy_writer == 0) {
    open my $fh, '>:raw', $old_fifo or POSIX::_exit(1);
    print {$fh} $legacy_bytes;
    close $fh;
    POSIX::_exit(0);
}
($rc, $out) = run_tool('novel', '--baseline', $old_fifo, $mix_log);
waitpid($legacy_writer, 0);
is($rc, 1, 'binary VUB2 index is rejected on a streamed baseline FIFO');

my $text_baseline = "$dir/version-message.vub";
write_file($text_baseline, "VUB2 worker completed startup\n");
($rc, $out) = run_tool('novel', '--baseline', $text_baseline, '--fail-on-novel', $text_baseline);
is($rc, 0, 'text baseline can begin with a version spelling and use a .vub extension');

# 14. Merged cluster aligns variable slots with their fields instead of colliding by kind
my $field_log = "$dir/field_merge.log";
write_file($field_log, <<'LOG');
2026-12-16T10:00:01Z ERROR [proxy] forward failed id=ab12cd src=10.0.0.1 dst=10.0.9.1 latency=12ms
2026-12-16T10:00:02Z ERROR [proxy] forward failed id=ef34ab src=10.0.0.2 dst=10.0.9.2 latency=14ms
2026-12-16T10:00:03Z ERROR [proxy] forward failed src=10.0.0.3 dst=10.0.9.3 retries=2 latency=16ms
LOG
($rc, $out) = run_tool('cluster', '--threshold', '0.55', '--json', $field_log);
is($rc, 0, 'cluster merge with shifted keyed fields succeeds');
like($out, qr/"kind":"<IP>","unique":3,"overflow":false,"samples":\["10\.0\.0\.1","10\.0\.0\.2","10\.0\.0\.3"\]/,
     'src=<IP> slot merges only src IP values across shifted variants');
like($out, qr/"kind":"<IP>","unique":3,"overflow":false,"samples":\["10\.0\.9\.1","10\.0\.9\.2","10\.0\.9\.3"\]/,
     'dst=<IP> slot stays aligned separately from src=<IP>');

# 15. Overlapping trace windows preserve distinct cascade occurrences
my $two_occ = "$dir/two_occ.log";
my $two_txt = '';
for my $i (1 .. 5) {
    $two_txt .= "2026-12-16T14:00:0${i}Z INFO [worker-1] heartbeat ok node=10.1.0.$i\n";
}
$two_txt .= "2026-12-16T14:01:01Z WARN [raft-7] consensus: lease expired for leader 10.9.9.1 term=1\n";
$two_txt .= "2026-12-16T14:01:02Z WARN [raft-7] net: reconnect backoff 100ms to peer 10.9.9.2:9000\n";
$two_txt .= "2026-12-16T14:01:03Z ERROR [raft-7] storage: rejected stale epoch write term=1 expected=2\n";
$two_txt .= "2026-12-16T14:01:04Z FATAL [raft-7] daemon: aborting after unrecoverable split-brain\n";
for my $i (1 .. 12) {
    $two_txt .= "2026-12-16T14:01:10Z INFO [worker-2] heartbeat ok node=10.1.0.$i\n";
}
$two_txt .= "2026-12-16T14:02:01Z WARN [raft-8] consensus: lease expired for leader 10.9.8.1 term=2\n";
$two_txt .= "2026-12-16T14:02:02Z WARN [raft-8] net: reconnect backoff 200ms to peer 10.9.8.2:9000\n";
$two_txt .= "2026-12-16T14:02:03Z ERROR [raft-8] storage: rejected stale epoch write term=2 expected=3\n";
$two_txt .= "2026-12-16T14:02:04Z FATAL [raft-8] daemon: aborting after unrecoverable split-brain\n";
write_file($two_occ, $two_txt);
($rc, $out) = run_tool('trace', '--window', '16', '--json', $cascade, $two_occ);
is($rc, 0, 'trace succeeds with two occurrences inside overlapping windows');
like($out, qr/"start_line":6,"end_line":9,"matched":4,"total":4/,
     'preserves first occurrence inside overlapping trace window');
like($out, qr/"start_line":22,"end_line":25,"matched":4,"total":4/,
     'preserves second occurrence inside overlapping trace window');

# 16. Full-subsequence detection still works above the 4M DP matrix limit
my $big_q = "$dir/big_cascade.log";
my $big_t = "$dir/big_target.log";
my @ev_names;
my $tag = 'aaa';
for my $i (1 .. 250) {
    push @ev_names, $tag;
    $tag++;
}
my $bq_txt = join('', map { "INFO stage_$_ completed\n" } @ev_names);
write_file($big_q, $bq_txt);
my $bt_txt = "INFO stage_$ev_names[0] completed\n";
$bt_txt .= "INFO stage_$ev_names[1] completed\n";
for my $i (0 .. 16999) {
    my $nm = $ev_names[$i % 10];
    $bt_txt .= "INFO stage_$nm completed\n";
}
$bt_txt .= $bq_txt;
write_file($big_t, $bt_txt);
($rc, $out) = run_tool('trace', '--window', '20000', '--json', $big_q, $big_t);
is($rc, 0, 'trace succeeds above 4M DP matrix limit');
like($out, qr/"matched":250,"total":250,"score":1\.0000/,
     'exact full-subsequence detection succeeds above 4M matrix limit with earlier repeated events');

# 17. Preserve all disjoint cascade occurrences even with identical timestamps
my $same_ts = "$dir/same_ts.log";
my $same_txt = '';
for my $occ (1 .. 3) {
    $same_txt .= "2026-12-16T15:00:00Z WARN [raft-$occ] consensus: lease expired for leader 10.9.$occ.1 term=$occ\n";
    $same_txt .= "2026-12-16T15:00:00Z WARN [raft-$occ] net: reconnect backoff 100ms to peer 10.9.$occ.2:9000\n";
    $same_txt .= "2026-12-16T15:00:00Z ERROR [raft-$occ] storage: rejected stale epoch write term=$occ expected=9\n";
    $same_txt .= "2026-12-16T15:00:00Z FATAL [raft-$occ] daemon: aborting after unrecoverable split-brain\n";
}
write_file($same_ts, $same_txt);
($rc, $out) = run_tool('trace', '--use-time', '--window', '32', '--json', $cascade, $same_ts);
is($rc, 0, 'trace succeeds with 3 disjoint same-timestamp occurrences in one bin');
like($out, qr/"start_line":1,"end_line":4,"matched":4,"total":4/, 'emits first same-timestamp occurrence');
like($out, qr/"start_line":5,"end_line":8,"matched":4,"total":4/, 'emits second same-timestamp occurrence');
like($out, qr/"start_line":9,"end_line":12,"matched":4,"total":4/, 'emits third same-timestamp occurrence');

# 18. Partial trace matches above 4M matrix cutoff use linear-space Hirschberg LCS
my $big_t_partial = "$dir/big_target_partial.log";
my @partial_evs = (@ev_names[0 .. 119], @ev_names[123 .. 249]); # skip 3 consecutive events (> look+2)
my $btp_txt = "INFO stage_$ev_names[0] completed\nINFO stage_$ev_names[1] completed\n";
for my $i (0 .. 16999) {
    my $nm = $ev_names[$i % 10];
    $btp_txt .= "INFO stage_$nm completed\n";
}
$btp_txt .= join('', map { "INFO stage_$_ completed\n" } @partial_evs);
write_file($big_t_partial, $btp_txt);
($rc, $out) = run_tool('trace', '--window', '20000', '--threshold', '0.90', '--json',
                       $big_q, $big_t_partial);
is($rc, 0, 'trace succeeds on partial match above 4M DP matrix cutoff');
like($out, qr/"matched":247,"total":250\b/,
     'Hirschberg LCS recovers exact 247/250 partial match above 4M matrix cutoff');

# 19. Long hierarchical field names sharing a >30-char suffix stay distinct during merge
my $long_field_log = "$dir/long_fields.log";
write_file($long_field_log, <<'LOG');
2026-12-16T10:00:01Z ERROR [mesh] relay drop id=ab12cd client.edge.network.connection.peer_ip=10.0.0.1 server.edge.network.connection.peer_ip=10.0.9.1
2026-12-16T10:00:02Z ERROR [mesh] relay drop id=ef34ab client.edge.network.connection.peer_ip=10.0.0.2 server.edge.network.connection.peer_ip=10.0.9.2
2026-12-16T10:00:03Z ERROR [mesh] relay drop client.edge.network.connection.peer_ip=10.0.0.3 server.edge.network.connection.peer_ip=10.0.9.3 retries=2
LOG
($rc, $out) = run_tool('cluster', '--threshold', '0.55', '--json', $long_field_log);
is($rc, 0, 'cluster merge succeeds with >30-char hierarchical field names');
like($out, qr/"kind":"<IP>","unique":3,"overflow":false,"samples":\["10\.0\.0\.1","10\.0\.0\.2","10\.0\.0\.3"\]/,
     'long client.* field stays distinct from long server.* field with same 30-char suffix');
like($out, qr/"kind":"<IP>","unique":3,"overflow":false,"samples":\["10\.0\.9\.1","10\.0\.9\.2","10\.0\.9\.3"\]/,
     'long server.* field stays aligned separately');

# 20. Disjoint partial trace alongside full match in same window is still reported
my $full_and_part = "$dir/full_and_partial.log";
write_file($full_and_part, <<'LOG');
2026-12-16T16:00:01Z WARN [raft-1] consensus: lease expired for leader 10.9.1.1 term=1
2026-12-16T16:00:02Z WARN [raft-1] net: reconnect backoff 100ms to peer 10.9.1.2:9000
2026-12-16T16:00:03Z ERROR [raft-1] storage: rejected stale epoch write term=1 expected=2
2026-12-16T16:00:04Z FATAL [raft-1] daemon: aborting after unrecoverable split-brain
2026-12-16T16:00:05Z INFO [worker-1] heartbeat ok node=10.1.0.1
2026-12-16T16:00:06Z WARN [raft-2] consensus: lease expired for leader 10.9.2.1 term=2
2026-12-16T16:00:07Z ERROR [raft-2] storage: rejected stale epoch write term=2 expected=3
2026-12-16T16:00:08Z FATAL [raft-2] daemon: aborting after unrecoverable split-brain
LOG
($rc, $out) = run_tool('trace', '--window', '32', '--threshold', '0.70', '--json',
                       $cascade, $full_and_part);
is($rc, 0, 'trace succeeds with disjoint partial occurrence beside full match');
like($out, qr/"start_line":1,"end_line":4,"matched":4,"total":4/,
     'reports full 4/4 occurrence in window');
like($out, qr/"start_line":6,"end_line":8,"matched":3,"total":4/,
     'also reports disjoint 3/4 partial occurrence in same window');

# 21. Keyed fields preserve case so userId= and userid= stay distinct
my $case_log = "$dir/case_fields.log";
write_file($case_log, <<'LOG');
2026-12-16T10:00:01Z ERROR [auth] deny req=ab12cd userId=10.0.0.1 userid=10.0.9.1
2026-12-16T10:00:02Z ERROR [auth] deny req=ef34ab userId=10.0.0.2 userid=10.0.9.2
2026-12-16T10:00:03Z ERROR [auth] deny userId=10.0.0.3 userid=10.0.9.3 retries=2
LOG
($rc, $out) = run_tool('cluster', '--threshold', '0.55', '--json', $case_log);
is($rc, 0, 'cluster merge succeeds with case-sensitive keyed fields');
like($out, qr/"kind":"<IP>","unique":3,"overflow":false,"samples":\["10\.0\.0\.1","10\.0\.0\.2","10\.0\.0\.3"\]/,
     'userId=<IP> stays distinct from userid=<IP>');
like($out, qr/"kind":"<IP>","unique":3,"overflow":false,"samples":\["10\.0\.9\.1","10\.0\.9\.2","10\.0\.9\.3"\]/,
     'userid=<IP> stays aligned separately');

# 22. Hirschberg LCS keeps end_line tight when trailing noise repeats last event
my $big_t_trail = "$dir/big_target_trail.log";
my $btt_txt = join('', map { "INFO stage_$_ completed\n" } @partial_evs);
for my $i (0 .. 16999) {
    my $nm = $ev_names[249 - ($i % 10)];
    $btt_txt .= "INFO stage_$nm completed\n";
}
write_file($big_t_trail, $btt_txt);
($rc, $out) = run_tool('trace', '--window', '20000', '--threshold', '0.90', '--json',
                       $big_q, $big_t_trail);
is($rc, 0, 'trace succeeds on partial match above 4M cutoff with trailing repeats');
like($out, qr/"start_line":1,"end_line":247,"matched":247,"total":250\b/,
     'Hirschberg LCS keeps end_line tight without stretching into trailing repeated events');

# 23. Multiple disjoint partial traces within the same gap/window are all reported
my $two_partials = "$dir/two_partials.log";
write_file($two_partials, <<'LOG');
2026-12-16T17:00:01Z WARN [raft-1] consensus: lease expired for leader 10.9.1.1 term=1
2026-12-16T17:00:02Z ERROR [raft-1] storage: rejected stale epoch write term=1 expected=2
2026-12-16T17:00:03Z FATAL [raft-1] daemon: aborting after unrecoverable split-brain
2026-12-16T17:00:04Z INFO [worker-1] heartbeat ok node=10.1.0.1
2026-12-16T17:00:05Z WARN [raft-2] consensus: lease expired for leader 10.9.2.1 term=2
2026-12-16T17:00:06Z ERROR [raft-2] storage: rejected stale epoch write term=2 expected=3
2026-12-16T17:00:07Z FATAL [raft-2] daemon: aborting after unrecoverable split-brain
LOG
($rc, $out) = run_tool('trace', '--window', '32', '--threshold', '0.70', '--json',
                       $cascade, $two_partials);
is($rc, 0, 'trace succeeds with two disjoint partial occurrences in one window');
like($out, qr/"start_line":1,"end_line":3,"matched":3,"total":4/,
     'reports first 3/4 partial occurrence in window');
like($out, qr/"start_line":5,"end_line":7,"matched":3,"total":4/,
     'reports second disjoint 3/4 partial occurrence in same window');

# 24. Hirschberg right-subtree tie-breaking keeps earliest valid end_line
my $big_t_mid_trail = "$dir/big_target_mid_trail.log";
my @first_half = @ev_names[0 .. 119];
my @second_half = @ev_names[123 .. 249];
my $bmt_txt = join('', map { "INFO stage_$_ completed\n" } @first_half);
for my $i (0 .. 8999) {
    $bmt_txt .= "INFO stage_$ev_names[0] completed\n";
}
$bmt_txt .= join('', map { "INFO stage_$_ completed\n" } @second_half);
for my $i (0 .. 8999) {
    $bmt_txt .= "INFO stage_$ev_names[249] completed\n";
}
write_file($big_t_mid_trail, $bmt_txt);
($rc, $out) = run_tool('trace', '--window', '25000', '--threshold', '0.90', '--json',
                       $big_q, $big_t_mid_trail);
is($rc, 0, 'trace succeeds on split partial match above 4M cutoff with trailing repeats');
like($out, qr/"end_line":9247,"matched":247,"total":250\b/,
     'Hirschberg right-subtree keeps earliest valid end_line instead of stretching to trailing repeat');

# 25. Back-to-back partial traces [A,B,D] then [A,B,C] are tightened without discarding interior
my $btb_part = "$dir/btb_partial.log";
write_file($btb_part, <<'LOG');
2026-12-16T18:00:01Z WARN [raft-1] consensus: lease expired for leader 10.9.1.1 term=1
2026-12-16T18:00:02Z WARN [raft-1] net: reconnect backoff 100ms to peer 10.9.1.2:9000
2026-12-16T18:00:03Z FATAL [raft-1] daemon: aborting after unrecoverable split-brain
2026-12-16T18:00:04Z WARN [raft-2] consensus: lease expired for leader 10.9.2.1 term=2
2026-12-16T18:00:05Z WARN [raft-2] net: reconnect backoff 100ms to peer 10.9.2.2:9000
2026-12-16T18:00:06Z ERROR [raft-2] storage: rejected stale epoch write term=2 expected=3
LOG
($rc, $out) = run_tool('trace', '--window', '32', '--threshold', '0.70', '--json',
                       $cascade, $btb_part);
is($rc, 0, 'trace succeeds on back-to-back [A,B,D] and [A,B,C] partial traces');
like($out, qr/"start_line":1,"end_line":3,"matched":3,"total":4/,
     'preserves first [A,B,D] partial trace on lines 1-3');
like($out, qr/"start_line":4,"end_line":6,"matched":3,"total":4/,
     'tightens and preserves second [A,B,C] partial trace on lines 4-6');


# 26. Long variable values retain identity while display samples stay bounded.
my $long_slots = "$dir/long_slots.log";
my $prefix = 'https://example.com/' . ('segment/' x 12);
write_file($long_slots, "INFO fetch url=${prefix}alpha\nINFO fetch url=${prefix}beta\n");
($rc, $out) = run_tool('cluster', '--threshold', '1', '--json', $long_slots);
is($rc, 0, 'cluster accepts long URL variable values');
like($out, qr/"kind":"<URL>","unique":2,"overflow":false/,
     'long values sharing a display prefix count as distinct values');

# 27. The earliest input occurrence supplies the merged cluster position and sample.
my $first_merge = "$dir/first_merge.log";
write_file($first_merge, "INFO storage request delayed on host alpha\n" .
    "ERROR rotation stopped\n" .
    ("INFO storage request delayed on host beta retrying\n" x 3));
($rc, $out) = run_tool('cluster', '--threshold', '0.55', '--sort', 'first', '--json', $first_merge);
is($rc, 0, 'cluster sorts merged variants by earliest occurrence');
like($out, qr/"rank":1,"count":4,.*?"start_line":1,"end_line":1/,
     'earliest occurrence remains the first cluster after merge');


# 28. Trace qualification is independent of how many earlier events repeat.
my $busy_query = "$dir/busy_query.log";
my $busy_target = "$dir/busy_target.log";
write_file($busy_query, "INFO poll started\nINFO job staged\nINFO worker assigned\nINFO job published\n");
write_file($busy_target, ("INFO poll started\n" x 300) .
    ("INFO heartbeat received\n" x 20) .
    "INFO poll started\nINFO job staged\nINFO job published\n");
($rc, $out) = run_tool('trace', '--window', '4', '--threshold', '0.75', '--top-k', '1',
    '--fail-on-score', '0.75', '--json', $busy_query, $busy_target);
is($rc, 2, 'late qualifying fractional trace trips the gate');
like($out, qr/"start_line":321,"end_line":323,"matched":3,"total":4/,
     'top trace is the later ordered occurrence');

my $common_query = "$dir/common_query.log";
my $common_target = "$dir/common_target.log";
write_file($common_query, "INFO poll started\n" x 3);
write_file($common_target, "INFO poll started\n" x 4097);
($rc, $out) = run_tool('trace', '--window', '4', '--threshold', '1', '--top-k', '1',
    '--fail-on-score', '1', '--json', $common_query, $common_target);
is($rc, 2, 'complete traces remain visible for very common event templates');
like($out, qr/"matched":3,"total":3,"score":1\.0000/,
     'frequent template still contributes to complete trace match');

# 29. Time windows include every query coordinate while preserving event order.
my $out_of_order = "$dir/out_of_order.log";
write_file($out_of_order, <<'LOG');
2026-12-16T10:00:00Z INFO starting service
2026-12-16T10:30:00Z INFO examine queue
2026-12-16T10:00:01Z INFO close connection
LOG
my @strict_time = ('trace', '--use-time', '--window', '2', '--threshold', '1',
    '--fail-on-score', '1', '--json');
($rc, $out) = run_tool(@strict_time, $out_of_order, $out_of_order);
is($rc, 2, 'trace qualifies when the middle timestamp is far beyond both endpoints');
like($out, qr/"start_line":1,"end_line":3,"matched":3,"total":3/,
     'full time trace keeps the logged event order');

my $off_grid_query = "$dir/off_grid_query.log";
my $off_grid_target = "$dir/off_grid_target.log";
write_file($off_grid_query, <<'LOG');
2026-12-16T10:00:00Z INFO starting service
2026-12-16T09:59:59.500Z INFO examine queue
2026-12-16T10:00:01Z INFO close connection
LOG
write_file($off_grid_target, <<'LOG');
2026-12-16T10:00:00Z INFO unrelated heartbeat
2026-12-16T10:00:00.625Z INFO starting service
2026-12-16T10:00:01Z INFO examine queue
2026-12-16T10:00:07.875Z INFO close connection
LOG
($rc, $out) = run_tool(@strict_time, $off_grid_query, $off_grid_target);
is($rc, 2, 'supplemental time windows shift with the negative fractional query minimum');
like($out, qr/"start_line":2,"end_line":4,"matched":3,"total":3/,
     'supplemental window includes both ends of the ordered trace');

my $mixed_time = "$dir/mixed_time.log";
write_file($mixed_time, ("\n" x 20) . <<'LOG');
INFO starting service
2026-12-16T10:00:05Z INFO examine queue
2026-12-16T10:00:04Z INFO close connection
LOG
($rc, $out) = run_tool(@strict_time, $mixed_time, $mixed_time);
is($rc, 2, 'mixed time trace uses the same fallback origin for an untimestamped first event');
like($out, qr/"start_line":21,"end_line":23,"matched":3,"total":3/,
     'relative fallback coordinates preserve the reported source lines');

my $precise_time = "$dir/precise_time.log";
write_file($precise_time, <<'LOG');
2026-12-01T10:00:00Z INFO starting service
2026-12-16T10:00:00.050Z INFO examine queue
2026-12-01T10:00:01Z INFO close connection
LOG
($rc, $out) = run_tool('trace', '--use-time', '--window', '0.01', '--threshold', '1',
    '--fail-on-score', '1', '--json', $precise_time, $precise_time);
is($rc, 2, 'time verification retains subsecond precision for distant coordinates');
like($out, qr/"start_line":1,"end_line":3,"matched":3,"total":3/,
     'time bounds retain the distant event at a narrow window');

# 30. A near-perfect threshold only admits a full trace.
my $almost_query = "$dir/almost_query.log";
my $almost_target = "$dir/almost_target.log";
my $repeats = "INFO poll started\n" x 20000;
write_file($almost_query, $repeats . "INFO job published\n");
write_file($almost_target, "INFO job published\n" . $repeats);
($rc, $out) = run_tool('trace', '--window', '25000', '--threshold', '0.99999',
    '--fail-on-score', '0.99999', '--json', $almost_query, $almost_target);
is($rc, 0, 'near-perfect threshold rejects the long partial match');
like($out, qr/"matches":\[\]/, 'a large full-count window with wrong order produces no matches');

# Count-based pruning must use the same comparison as the final threshold.
my @threshold_events = map { "INFO stage_$_ completed\n" } @ev_names[0..99];
my $threshold_query = "$dir/threshold_query.log";
my $threshold_target = "$dir/threshold_target.log";
write_file($threshold_query, join('', @threshold_events));
write_file($threshold_target, join('', @threshold_events[0..59]));
($rc, $out) = run_tool('trace', '--window', '150', '--fail-on-score', '0.60',
    '--json', $threshold_query, $threshold_target);
is($rc, 2, 'default threshold admits a 60 out of 100 trace');
like($out, qr/"matched":60,"total":100,"score":0[.]6000/, 'boundary score is reported');
($rc, $out) = run_tool('trace', '--window', '150', '--threshold', '0.6001',
    '--json', $threshold_query, $threshold_target);
like($out, qr/"matches":\[\]/, 'a higher threshold screens out the same trace');

# Untimed events can occur inside, before, or after the query's clock anchors.
my $clock_query = "$dir/clock_query.log";
my $clock_target = "$dir/clock_target.log";
for my $case (
    ["10:00:00 request received\nqueue delayed\n10:00:02 commit failed\n",
     "09:00:00 idle heartbeat\n", '', 2, 4],
    ["request received\nqueue delayed\n10:00:02 commit failed\n",
     "09:00:00 idle heartbeat\n", '', 2, 4],
    ["10:00:00 request received\nqueue delayed\ncommit failed\n",
     '', "11:00:00 idle heartbeat\n", 1, 3],
) {
    my ($cascade, $lead, $trail, $start, $end) = @$case;
    write_file($clock_query, $cascade);
    write_file($clock_target, $lead . $cascade . $trail);
    ($rc, $out) = run_tool(@strict_time, $clock_query, $clock_target);
    is($rc, 2, "mixed-time trace matches the embedded cascade on lines $start-$end");
    like($out, qr/"start_line":$start,"end_line":$end,"matched":3,"total":3/,
         'all timed and untimed events appear in order');
}
write_file($clock_query, "23:59:59 request received\n00:00:01 commit failed\n");
write_file($clock_target, "09:00:00 request received\n17:00:00 commit failed\n");
($rc, $out) = run_tool(@strict_time, $clock_query, $clock_target);
is($rc, 0, 'midnight rollover does not admit hours of drift');
like($out, qr/"matches":\[\]/, 'ordinary daytime gap produces no full match');
write_file($clock_target, "23:59:58 idle heartbeat\n23:59:59 request received\n00:00:01 commit failed\n");
($rc, $out) = run_tool(@strict_time, $clock_query, $clock_target);
is($rc, 2, 'clock-only timestamps find a true two-second midnight rollover');
like($out, qr/"start_line":2,"end_line":3,"matched":2,"total":2/,
     'exact rollover preserves source lines');

# Float offset proposals cannot decide the final subsecond alignment score.
my $off_clock = "$dir/off_clock.log";
my $exact_clock = "$dir/exact_clock.log";
write_file($clock_query, "2026-12-01T10:00:00Z request received\n" .
    "2026-12-16T10:00:01.050Z commit failed\n");
write_file($off_clock, "2026-12-01T10:00:00Z request received\n" .
    "2026-12-16T10:00:01.001Z commit failed\n");
write_file($exact_clock, "2026-12-01T10:00:00Z request received\n" .
    "2026-12-16T10:00:01.050Z commit failed\n");
($rc, $out) = run_tool('trace', '--use-time', '--window', '0.01', '--threshold', '1',
    '--json', $clock_query, $off_clock, $exact_clock);
my $clock_matches = decode_json($out)->{matches};
is($clock_matches->[0]{source}, $exact_clock, 'precise match outranks the 49ms-shifted cascade');
is($clock_matches->[0]{align_score}, 1, 'exact vote ranking retains full precision');

# Force common event hashes out of the coarse index and test the precise
# supplemental offset that has four of the five votes.
my @clock_events = map { "INFO stage_$_ completed\n" } @ev_names[0..4];
write_file($clock_query, "2026-12-01T10:00:00Z $clock_events[0]" .
    join('', map { sprintf("2026-12-16T10:00:%02dZ %s", $_ - 1, $clock_events[$_]) } 1..4));
write_file($off_clock, "2026-12-01T10:00:00Z idle heartbeat\n" .
    "2026-12-01T10:00:00.050Z $clock_events[0]" .
    join('', map { sprintf("2026-12-16T10:00:%02d.035Z %s", $_ - 1, $clock_events[$_]) } 1..4));
my $clock_noise = "$dir/clock_noise.log";
write_file($clock_noise, join('', map { ("09:00:00 $_" x 4097) } reverse @clock_events));
($rc, $out) = run_tool('trace', '--use-time', '--window', '0.01', '--threshold', '1',
    '--json', $clock_query, $off_clock, $clock_noise);
$clock_matches = decode_json($out)->{matches};
is($clock_matches->[0]{align_score}, 0.8, 'supplemental bin keeps the four precise votes');

# The sample's byte limit can fall inside a UTF-8 code point.
my $utf8_log = "$dir/utf8_sample.log";
my $url_prefix = 'https://example.org/' . ('a' x (62 - length('https://example.org/')));
write_file($utf8_log, "INFO open endpoint=$url_prefix" . pack('C*', 0xc3, 0xa9) . "/path\n");
($rc, $out) = run_tool('cluster', '--json', $utf8_log);
my $utf8_result = eval { decode_json($out) };
ok($utf8_result, 'cluster JSON with a truncated URL remains valid UTF-8');
is($utf8_result && $utf8_result->{clusters}[0]{vars}[0]{samples}[0], $url_prefix,
    'URL sample ends at a complete code point');

done_testing();
