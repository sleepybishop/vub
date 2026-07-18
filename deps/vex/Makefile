# Makefile for libvex static library

CC = gcc
CFLAGS = -Wall -Wextra -std=c99 -g -O2 -D_GNU_SOURCE
LDFLAGS = -lm

all: libvex.a

libvex.a: vex.o
	ar rcs libvex.a vex.o

vex.o: vex.c vex.h
	$(CC) $(CFLAGS) -c vex.c -o vex.o

clean:
	rm -f *.o libvex.a
