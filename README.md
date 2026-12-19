# VUB

A hub for vectors — VUB is a small, embeddable C99 vector search library built
to link straight into your app as a static archive (`src/libvub.a`), with no
dependencies beyond `libm` and POSIX threads.

## What it does

- **Segmented documents**: Store one or more vector segments per document, each
  with optional field tags, relevance boosts, and location spans (timestamps,
  byte offsets, or line/column ranges), alongside arbitrary binary metadata.
- **Multiple search modes**: Pick between exact search (`vub_query_exact`),
  HNSW approximate nearest neighbors (`vub_query_hnsw`), symmetric SQ8
  quantization (`vub_query_sq8`), recency-first search (`vub_query_recent`),
  time-range queries (`vub_query_range`), or sparse time-series sequence
  matching (`vub_match_sequence`).
- **Metrics**: Cosine similarity, Euclidean distance, and dot product.
- **Persistence & bulk loads**: Save and reload databases from a single file
  (`vub_save` / `vub_load`), or wrap large imports in `vub_begin_bulk_load` /
  `vub_end_bulk_load` to index in one pass while readers keep seeing the prior
  snapshot.

## Quick start

Include `src/vub_engine.h` and link `src/libvub.a` with `-lm -lpthread`:

```c
#include "vub_engine.h"
#include <stdio.h>

int main(void) {
  vub_config_t cfg = {
      .dimension = 3,
      .max_entries = 1024,
      .metric = VUB_METRIC_COSINE,
  };
  vub_ctx_t *db = vub_init(&cfg);

  float vec[3] = {1.0f, 0.0f, 0.0f};
  vub_segment_t seg = {.vector = vec, .boost = 1.0f, .tag = "title"};
  vub_insert_segments(db, "doc-1", &seg, 1, NULL, 0);

  vub_query_result_t hits[5] = {0};
  int n = vub_query(db, vec, NULL, 5, hits);
  for (int i = 0; i < n; i++) {
    printf("%s (score: %.3f)\n", hits[i].id, hits[i].score);
  }

  vub_query_results_free(hits, n);
  vub_destroy(db);
  return 0;
}
```

## Building & testing

You will need a C99 compiler, POSIX threads, and Perl (`prove`) to run the test
suite; the code-parser tests also look for `clang` and `objdump` on `PATH`.

```sh
make        # build src/libvub.a, tests, and benchmarks
make check  # run the test suite
```

Benchmarks are available via `make bench-100k` and `make bench-1m`.

## Good to know

- **Concurrency**: Readers can share a `vub_ctx_t` concurrently without locking.
  Writes (insert, append, delete, load, compact, bulk load, destroy) need
  exclusive access to that context.
- **Memory ownership**: Query results own their `id` and `metadata` buffers —
  release them with `vub_query_result_free` or `vub_query_results_free`.
  Entries returned by `vub_find` are borrowed and read-only.
- **API & ABI**: See `src/vub_engine.h` for the full API. Because entry and
  segment structs are public, rebuild callers when upgrading the library.

