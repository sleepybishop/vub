# VUB

a hub for vectors

Build the static C library and run the tests with `make check`. The build needs
a C99 compiler, POSIX threads, and Perl; the code-parser tests also need `clang`
and `objdump` on `PATH`. Link `src/libvub.a` with `-lm -lpthread` and include
`src/vub_engine.h`. Database contexts (`vub_ctx_t`) are opaque; rebuild callers
when updating the library, as entry and segment structures are public and their
layouts are not a stable binary ABI.

Concurrent queries are lock-free and may share a context across threads. Callers
must exclude all readers and other writers while inserting, appending, deleting,
loading, compacting, beginning/ending bulk loading, or destroying that context.
Independent contexts can initialize concurrently. Query results own their IDs
and metadata; release them with `vub_query_result_free` or
`vub_query_results_free`. Entries returned by `vub_find` are borrowed and must
not be modified or freed by the caller.

Recent queries visit documents in reverse insertion order and each document's
segments in reverse append order, breaking score ties in that same order.
Replacement and append preserve a document's position; deleting and reinserting
it makes it newest. This ordering survives deletion, compaction, bulk loading,
and save/load.

Bulk loading preserves the published view present at `vub_begin_bulk_load`.
Queries, lookup, count, and save keep observing that view until
`vub_end_bulk_load` succeeds, including when the batch replaces or deletes
existing documents. A failed end leaves the batch open for retry; load is
rejected while a batch is open. Failed mutations, sequence updates, and loads
roll back cleanly and preserve live state. Opportunistic HNSW compaction is
best-effort: if memory is exhausted during background compaction, the committed
entry remains searchable in the exact delta until `vub_compact_index` succeeds.

HNSW maintains a contiguous graph vector layout, heuristic neighbor diversity
for both forward and reverse links, a permanent layer-zero connectivity chain,
and exact rescoring of candidate segments. It falls back to exact search when
deleted or filtered candidates leave fewer than the requested number of results;
use `vub_query_exact` for guaranteed exhaustive ranking.

SQ8 uses symmetric signed `int8_t` quantization with a per-segment `absmax / 127`
scale and cached dequantized norm, preserving orthogonality and arbitrary vector
magnitudes without `[-1, 1]` clipping. Exact cosine, dot-product, and Euclidean
kernels fall back to `double` intermediates when `float` overflows, and cosine,
Euclidean, and SQ8 Euclidean kernels also fall back when `float` underflows.
Positive segment boosts (`boost > 1`) improve ranking across all metrics and
negative scores; negative boosts are rejected.

Arena allocations are 16-byte aligned and rewound on failed writes, while
committed arena storage is retained until load or destroy. Index compaction
rebuilds indexes without reclaiming replaced or deleted entry storage, and
repeated appends retain previous segment arrays.

CI runs the full suite with AddressSanitizer/UndefinedBehaviorSanitizer and a
focused ThreadSanitizer suite for concurrent reads and initialization. Regression
tests cover allocation/I/O fault injection, concurrent saves, graph
connectivity, bulk visibility, parser boundaries, and incremental builds.
