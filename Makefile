# Makefile for compiling the vub project

CC = gcc
CFLAGS = -Wall -Wextra -std=c99 -g -O2 -MMD -MP -D_GNU_SOURCE -DPICOEV=1
CFLAGS += -I./deps/picoev -I./deps/inih -I./deps/bsd -I./deps/cmsgpack -I./deps/vex -isystem ./deps/augments/src

LDFLAGS = -lm -lpthread

DEPS_OBJS = \
    deps/picoev/picoev_epoll.o \
    deps/inih/ini.o \
    deps/cmsgpack/cmsgpack.o

ENGINE_OBJS = \
    src/vub_math.o \
    src/vub_engine.o \
    src/vub_arena.o \
    deps/augments/src/interval_tree.o \
    deps/augments/src/range_sum.o \
    deps/augments/src/range_min.o \
    deps/augments/src/lcp_tree.o \
    deps/augments/src/max_subarray.o \
    deps/augments/src/hash_tree.o

TARGETS = src/vub_server src/vub_tool src/vub_bench src/vub_bench_matrix src/vub_test_sequence src/vub_test_features src/vub_test_ekg src/vub_test_robustness src/vub_test_concurrency src/vub_test_search

all: $(TARGETS)

deps/augments/src/%.o: deps/augments/src/%.c
	$(CC) $(filter-out -Wall -Wextra, $(CFLAGS)) -w -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

src/vub_server: src/vub_server.o $(ENGINE_OBJS) $(DEPS_OBJS)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

src/vub_tool: src/vub_tool.o $(DEPS_OBJS) deps/vex/libvex.a
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

deps/vex/libvex.a:
	$(MAKE) -C deps/vex

src/vub_bench: src/vub_bench.o $(ENGINE_OBJS) $(DEPS_OBJS)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

src/vub_bench_matrix: src/vub_bench_matrix.o $(ENGINE_OBJS) $(DEPS_OBJS)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

src/vub_test_sequence: src/vub_test_sequence.o $(ENGINE_OBJS) $(DEPS_OBJS)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

src/vub_test_ekg: src/vub_test_ekg.o $(ENGINE_OBJS) $(DEPS_OBJS)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

src/vub_test_features: src/vub_test_features.o $(ENGINE_OBJS) $(DEPS_OBJS) deps/vex/libvex.a
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

src/vub_test_robustness: src/vub_test_robustness.o $(ENGINE_OBJS) $(DEPS_OBJS)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

src/vub_test_concurrency: src/vub_test_concurrency.o $(ENGINE_OBJS) $(DEPS_OBJS)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

src/vub_test_search: src/vub_test_search.o $(ENGINE_OBJS) $(DEPS_OBJS)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

indent:
	clang-format -i src/*.c src/*.h 2>/dev/null || indent -kr -i4 -nut src/*.c src/*.h 2>/dev/null || true

clean:
	rm -f src/*.o src/vub_server src/vub_tool src/vub_bench src/vub_bench_matrix src/vub_test_sequence src/vub_test_features src/vub_test_ekg src/vub_test_robustness src/vub_test_concurrency src/vub_test_search
	rm -f src/*.d deps/picoev/*.d deps/inih/*.d deps/cmsgpack/*.d deps/augments/src/*.d
	rm -f deps/picoev/*.o deps/inih/*.o deps/cmsgpack/*.o deps/augments/src/*.o
	$(MAKE) -C deps/vex clean

check: all
	cd src && prove -v ../t/

bench-100k: src/vub_bench_matrix
	./src/vub_bench_matrix --entries 100000 --operations 200 --writes 1 --threads 4 --segments 1 --dimension 128 --hnsw-delta-limit 1048576 --scale-search

bench-1m: src/vub_bench_matrix
	./src/vub_bench_matrix --entries 1000000 --operations 50 --writes 1 --threads 4 --segments 1 --dimension 128 --hnsw-delta-limit 1048576 --scale-search

.PHONY: all clean check indent bench-100k bench-1m

-include $(wildcard src/*.d deps/picoev/*.d deps/inih/*.d deps/cmsgpack/*.d deps/augments/src/*.d)
