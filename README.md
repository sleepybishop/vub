# VUB

a hub for vectors

Build the static C library and run the tests with `make check`. The build needs
a C99 compiler, POSIX threads, and Perl; the code-parser tests also need `clang`
on `PATH`. Link `src/libvub.a` with `-lm -lpthread` and include
`src/vub_engine.h`. Rebuild callers when updating the library: context and
segment structures are public and their layouts are not a stable binary ABI.

Concurrent queries may share a context. Callers must exclude all readers and
other writers while inserting, appending, deleting, loading, compacting,
beginning/ending bulk loading, or destroying that context. Independent contexts
can initialize concurrently. Query results own their IDs and metadata; release
them with `vub_query_result_free` or `vub_query_results_free`. Entries returned by
`vub_find` are borrowed and must not be modified or freed by the caller.

Bulk loading preserves the published view present at `vub_begin_bulk_load`.
Queries, lookup, count, and save keep observing that view until
`vub_end_bulk_load` succeeds, including when the batch replaces or deletes
existing documents. A failed end leaves the batch open for retry; load is
rejected while a batch is open. A failed load preserves the previous database.
Sequence mutations likewise preserve their prior state if rebuilding postings
fails. Dense insert/append can report an index-compaction allocation error after
the data mutation has committed; the exact delta remains searchable.

HNSW retains a permanent layer-zero connectivity chain and falls back to exact
search when deleted or filtered candidates leave fewer than the requested
number of results. This improves result availability but can increase query
cost for heavily filtered or heavily deleted indexes. It remains an approximate
search; use `vub_query_exact` for exhaustive ranking.

SQ8 clips coordinates to `[-1, 1]` and scores the reconstructed vector. Its cosine
normalization uses the reconstructed norm, so scores stay within the cosine
range before applying boosts; quantization can still change directions and
rankings, especially for small vectors. Exact cosine scoring handles finite
large and subnormal coordinates with wider intermediates when needed.

Arena storage is retained until load or destroy. Index compaction rebuilds
indexes but does not reclaim replaced/deleted entry storage. Repeated appends
also retain previous segment arrays; applications with sustained mutation
should account for that memory growth.

CI runs the full suite with AddressSanitizer/UndefinedBehaviorSanitizer and a
focused ThreadSanitizer suite for concurrent reads and initialization. Regression
tests include allocation/I/O failure injection, concurrent saves, graph
connectivity, bulk visibility, parser boundaries, and incremental builds.
