# Makefile for compiling the vub library, benchmarks, and test suite

CC = gcc
AR = ar
CFLAGS = -Wall -Wextra -std=c99 -g -O2 -MMD -MP -D_GNU_SOURCE -I./deps/vex
LDFLAGS = -lm -lpthread

.DEFAULT_GOAL := all
include tree-sitter.mk

BUILD_CFLAGS = $(CFLAGS) $(TS_CFLAGS)
BUILD_LDFLAGS = $(LDFLAGS) $(TS_LDFLAGS)

LIBVUB = src/libvub.a
TOOLS = tools/vub_code tools/vub_log
ENGINE_OBJS = \
    src/vub_math.o \
    src/vub_engine.o \
    src/vub_arena.o

TARGETS = \
    $(LIBVUB) \
    src/vub_bench_matrix \
    src/vub_test_sequence \
    src/vub_test_features \
    src/vub_test_ekg \
    src/vub_test_robustness \
    src/vub_test_concurrency \
    src/vub_test_search \
    src/vub_test_regressions \
    src/vub_test_support \
    src/vub_test_search_regressions \
    src/vub_test_math

all: $(TARGETS) tools

tools: $(LIBVUB) deps/vex/libvex.a
	@set -e; for d in $(TOOLS); do \
		$(MAKE) -C $$d CC="$(CC)" CFLAGS="$(CFLAGS)" LDFLAGS="$(LDFLAGS)" HAVE_TREE_SITTER=$(HAVE_TREE_SITTER) VUB_LIBRARIES_READY=1; \
	done

%.o: %.c $(TS_STAMP)
	$(CC) $(BUILD_CFLAGS) -c $< -o $@

$(LIBVUB): $(ENGINE_OBJS)
	$(AR) rcs $@ $^

deps/vex/libvex.a: FORCE
	$(MAKE) -C deps/vex CC="$(CC)" AR="$(AR)" CFLAGS="$(CFLAGS)" HAVE_TREE_SITTER=$(HAVE_TREE_SITTER)

FORCE:

src/vub_bench_matrix: src/vub_bench_matrix.o $(LIBVUB)
	$(CC) $(BUILD_CFLAGS) $^ -o $@ $(BUILD_LDFLAGS)

src/vub_test_sequence: src/vub_test_sequence.o $(LIBVUB)
	$(CC) $(BUILD_CFLAGS) $^ -o $@ $(BUILD_LDFLAGS)

src/vub_test_ekg: src/vub_test_ekg.o $(LIBVUB)
	$(CC) $(BUILD_CFLAGS) $^ -o $@ $(BUILD_LDFLAGS)

src/vub_test_features: src/vub_test_features.o $(LIBVUB) deps/vex/libvex.a
	$(CC) $(BUILD_CFLAGS) $^ -o $@ $(BUILD_LDFLAGS)

src/vub_test_robustness: src/vub_test_robustness.o $(LIBVUB)
	$(CC) $(BUILD_CFLAGS) $^ -o $@ $(BUILD_LDFLAGS)

src/vub_test_concurrency: src/vub_test_concurrency.o $(LIBVUB)
	$(CC) $(BUILD_CFLAGS) $^ -o $@ $(BUILD_LDFLAGS)

src/vub_test_search: src/vub_test_search.o $(LIBVUB)
	$(CC) $(BUILD_CFLAGS) $^ -o $@ $(BUILD_LDFLAGS)

# Redirect libc calls only in the regression build. Apple's linker lacks --wrap.
src/%.fault.o: src/%.c src/vub_test_faults.h $(TS_STAMP)
	$(CC) $(BUILD_CFLAGS) -DVUB_TEST_FAULTS -include src/vub_test_faults.h -c $< -o $@

src/vub_test_regressions: src/vub_test_regressions.o src/vub_engine.fault.o \
                          src/vub_arena.fault.o src/vub_math.o
	$(CC) $(BUILD_CFLAGS) $^ -o $@ $(BUILD_LDFLAGS)

src/vub_test_support: src/vub_test_support.o $(LIBVUB) deps/vex/libvex.a
	$(CC) $(BUILD_CFLAGS) $^ -o $@ $(BUILD_LDFLAGS)

src/vub_test_search_regressions: src/vub_test_search_regressions.o $(LIBVUB)
	$(CC) $(BUILD_CFLAGS) $^ -o $@ $(BUILD_LDFLAGS)

src/vub_test_math: src/vub_test_math.o $(LIBVUB)
	$(CC) $(BUILD_CFLAGS) $^ -o $@ $(BUILD_LDFLAGS)

indent:
	clang-format -i src/*.c src/*.h deps/vex/*.c deps/vex/*.h 2>/dev/null || indent -kr -i4 -nut src/*.c src/*.h deps/vex/*.c deps/vex/*.h 2>/dev/null || true
	@set -e; for d in $(TOOLS); do \
		$(MAKE) -C $$d indent; \
	done

clean:
	rm -f src/*.o src/*.d $(TARGETS) .vub-tree-sitter-*
	$(MAKE) -C deps/vex clean
	@set -e; for d in $(TOOLS); do \
		$(MAKE) -C $$d clean; \
	done

check: all
	cd src && prove -v ../t/
	@set -e; for d in $(TOOLS); do \
		$(MAKE) -C $$d check CC="$(CC)" CFLAGS="$(CFLAGS)" LDFLAGS="$(LDFLAGS)" HAVE_TREE_SITTER=$(HAVE_TREE_SITTER) VUB_LIBRARIES_READY=1; \
	done

bench-100k: src/vub_bench_matrix
	./src/vub_bench_matrix --entries 100000 --operations 200 --writes 1 --threads 4 --segments 1 --dimension 128 --hnsw-delta-limit 1048576 --scale-search

bench-1m: src/vub_bench_matrix
	./src/vub_bench_matrix --entries 1000000 --operations 50 --writes 1 --threads 4 --segments 1 --dimension 128 --hnsw-delta-limit 1048576 --scale-search

.PHONY: FORCE all tools clean check indent bench-100k bench-1m

-include $(wildcard src/*.d)
