# Makefile for vub_code structural search and refactor dossier tool

VUB_DIR ?= ../..
VUB_INC ?= $(VUB_DIR)/src
VEX_DIR ?= $(VUB_DIR)/deps/vex
LIBVUB ?= $(VUB_DIR)/src/libvub.a
LIBVEX ?= $(VEX_DIR)/libvex.a

CC ?= gcc
CFLAGS ?= -Wall -Wextra -std=c99 -g -O2 -MMD -MP -D_GNU_SOURCE
LDFLAGS ?= -lm -lpthread
.DEFAULT_GOAL := all
include $(VUB_DIR)/tree-sitter.mk

TOOL_CFLAGS = $(CFLAGS) $(TS_CFLAGS) -I$(VUB_INC) -I$(VEX_DIR)
TOOL_LDFLAGS = $(LDFLAGS) $(TS_LDFLAGS)

TARGET = vub_code

all: $(TARGET)

ifeq ($(VUB_LIBRARIES_READY),)
$(LIBVUB) $(LIBVEX): | libraries

.PHONY: libraries
libraries:
	$(MAKE) -C $(VUB_DIR) src/libvub.a deps/vex/libvex.a HAVE_TREE_SITTER=$(HAVE_TREE_SITTER)
endif

vub_code.o: vub_code.c $(TS_STAMP)
	$(CC) $(TOOL_CFLAGS) -c $< -o $@

$(TARGET): vub_code.o $(LIBVUB) $(LIBVEX)
	$(CC) $(TOOL_CFLAGS) $^ -o $@ $(TOOL_LDFLAGS)

check: $(TARGET)
	prove -v t/

indent:
	clang-format -i *.c *.h 2>/dev/null || indent -kr -i4 -nut *.c *.h 2>/dev/null || true

clean:
	rm -f *.o *.d $(TARGET) .vub-tree-sitter-*

.PHONY: all clean check indent

-include $(wildcard *.d)
