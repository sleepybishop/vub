# Makefile for libvex static library

CC = gcc
AR = ar
CFLAGS = -Wall -Wextra -std=c99 -g -O2 -MMD -MP -D_GNU_SOURCE
LDFLAGS = -lm

SRCS = $(sort $(wildcard *.c))
HDRS = $(sort $(wildcard *.h))
OBJS = $(SRCS:.c=.o)
DEPS = $(SRCS:.c=.d)

all: libvex.a

libvex.a: $(OBJS)
	$(AR) rcs libvex.a $(OBJS)

%.o: %.c $(HDRS)
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(OBJS) $(DEPS) libvex.a

.PHONY: all clean

-include $(DEPS)
