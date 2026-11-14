#!/usr/bin/env perl
use strict;
use warnings;
exec('./vub_test_regressions') or die "Cannot exec ./vub_test_regressions: $!";
