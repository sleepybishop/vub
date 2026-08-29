#!/usr/bin/env perl
use strict;
use warnings;
exec('./vub_test_robustness') or die "Cannot exec ./vub_test_robustness: $!";
