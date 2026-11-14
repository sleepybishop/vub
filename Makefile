# Makefile for compiling the vub library, benchmarks, and test suite

CC = gcc
AR = ar
CFLAGS = -Wall -Wextra -std=c99 -g -O2 -MMD -MP -D_GNU_SOURCE -I./deps/vex
LDFLAGS = -lm -lpthread

LIBVUB = src/libvub.a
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

all: $(TARGETS)

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

$(LIBVUB): $(ENGINE_OBJS)
	$(AR) rcs $@ $^

deps/vex/libvex.a: deps/vex/vex.c deps/vex/vex.h deps/vex/Makefile
	$(MAKE) -C deps/vex CC="$(CC)" AR="$(AR)" CFLAGS="$(CFLAGS)"

src/vub_bench_matrix: src/vub_bench_matrix.o $(LIBVUB)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

src/vub_test_sequence: src/vub_test_sequence.o $(LIBVUB)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

src/vub_test_ekg: src/vub_test_ekg.o $(LIBVUB)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

src/vub_test_features: src/vub_test_features.o $(LIBVUB) deps/vex/libvex.a
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

src/vub_test_robustness: src/vub_test_robustness.o $(LIBVUB)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

src/vub_test_concurrency: src/vub_test_concurrency.o $(LIBVUB)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

src/vub_test_search: src/vub_test_search.o $(LIBVUB)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

src/vub_test_regressions: src/vub_test_regressions.o $(LIBVUB)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS) -Wl,--wrap=calloc -Wl,--wrap=malloc -Wl,--wrap=fsync -Wl,--wrap=fclose -Wl,--wrap=fdopen -Wl,--wrap=fflush

src/vub_test_support: src/vub_test_support.o $(LIBVUB) deps/vex/libvex.a
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

src/vub_test_search_regressions: src/vub_test_search_regressions.o $(LIBVUB)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

src/vub_test_math: src/vub_test_math.o $(LIBVUB)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

indent:
	clang-format -i src/*.c src/*.h deps/vex/*.c deps/vex/*.h 2>/dev/null || indent -kr -i4 -nut src/*.c src/*.h deps/vex/*.c deps/vex/*.h 2>/dev/null || true

clean:
	rm -f src/*.o src/*.d $(TARGETS)
	$(MAKE) -C deps/vex clean

check: all
	cd src && prove -v ../t/

bench-100k: src/vub_bench_matrix
	./src/vub_bench_matrix --entries 100000 --operations 200 --writes 1 --threads 4 --segments 1 --dimension 128 --hnsw-delta-limit 1048576 --scale-search

bench-1m: src/vub_bench_matrix
	./src/vub_bench_matrix --entries 1000000 --operations 50 --writes 1 --threads 4 --segments 1 --dimension 128 --hnsw-delta-limit 1048576 --scale-search

.PHONY: all clean check indent bench-100k bench-1m

-include $(wildcard src/*.d)
