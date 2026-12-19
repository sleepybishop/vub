# Makefile for vub_log structural log clustering and trace alignment tool

VUB_DIR ?= ../..
VUB_INC ?= $(VUB_DIR)/src
LIBVUB ?= $(VUB_DIR)/src/libvub.a

CC ?= gcc
CFLAGS ?= -Wall -Wextra -std=c99 -g -O2 -MMD -MP -D_GNU_SOURCE
LDFLAGS ?= -lm -lpthread
.DEFAULT_GOAL := all
include $(VUB_DIR)/tree-sitter.mk

TOOL_CFLAGS = $(CFLAGS) $(TS_CFLAGS) -I$(VUB_INC)
TOOL_LDFLAGS = $(LDFLAGS) $(TS_LDFLAGS)

TARGET = vub_log

all: $(TARGET)

ifeq ($(VUB_LIBRARIES_READY),)
$(LIBVUB): | libraries

.PHONY: libraries
libraries:
	$(MAKE) -C $(VUB_DIR) src/libvub.a HAVE_TREE_SITTER=$(HAVE_TREE_SITTER)
endif

vub_log.o: vub_log.c $(TS_STAMP)
	$(CC) $(TOOL_CFLAGS) -c $< -o $@

$(TARGET): vub_log.o $(LIBVUB)
	$(CC) $(TOOL_CFLAGS) $^ -o $@ $(TOOL_LDFLAGS)

check: $(TARGET)
	prove -v t/

indent:
	clang-format -i *.c *.h 2>/dev/null || indent -kr -i4 -nut *.c *.h 2>/dev/null || true

clean:
	rm -f *.o *.d $(TARGET) .vub-tree-sitter-*

.PHONY: all clean check indent

-include $(wildcard *.d)
