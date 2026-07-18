#!/usr/bin/env perl
use strict;
use warnings;
# Execute the native compiled C features test binary in vub/src
exec('./vub_test_features') or die "Cannot exec ./vub_test_features: $!";
