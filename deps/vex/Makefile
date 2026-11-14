# Makefile for libvex static library

CC = gcc
AR = ar
CFLAGS = -Wall -Wextra -std=c99 -g -O2 -MMD -MP -D_GNU_SOURCE
LDFLAGS = -lm

all: libvex.a

libvex.a: vex.o
	$(AR) rcs libvex.a vex.o

vex.o: vex.c vex.h
	$(CC) $(CFLAGS) -c vex.c -o vex.o

clean:
	rm -f *.o *.d libvex.a

.PHONY: all clean

-include vex.d
