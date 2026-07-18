#!/usr/bin/env perl
use strict;
use warnings;
# Execute the native compiled C fingerprint test binary in vub/src
exec('./vub_test_sequence') or die "Cannot exec ./vub_test_sequence: $!";
