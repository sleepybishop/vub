#include "interval_tree.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <time.h>

#define NUM_SEGMENTS 10000
#define NUM_QUERIES 10000

/* Get current time in seconds */
static double get_time_sec() {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return tv.tv_sec + tv.tv_usec * 1e-6;
}

/* Helper allocator for the Interval Tree */
static void *default_alloc(size_t size, void *user_data) {
  (void)user_data;
  return malloc(size);
}

static void default_free(void *ptr, void *user_data) {
  (void)user_data;
  free(ptr);
}

/* Mock segment structure */
typedef struct {
  size_t start_time;
  size_t end_time;
  size_t id;
} mock_segment_t;

/* Callback to count matches in Interval Tree */
static int itree_match_cb(itree_node *node, void *arg) {
  (void)node;
  int *count = (int *)arg;
  (*count)++;
  return 0; /* Continue searching */
}

int main() {
  printf("==================================================\n");
  printf(" VUB SEGMENT INTERVAL TREE BENCHMARK\n");
  printf("==================================================\n");
  printf("Segments: %d\n", NUM_SEGMENTS);
  printf("Queries:  %d\n", NUM_QUERIES);
  printf("--------------------------------------------------\n");

  /* Initialize segments */
  mock_segment_t *segs = malloc(NUM_SEGMENTS * sizeof(mock_segment_t));
  srand(42);

  size_t max_time = 100000;
  int i;
  for (i = 0; i < NUM_SEGMENTS; i++) {
    size_t start = rand() % max_time;
    size_t duration = 10 + (rand() % 110); /* 10s to 2 minutes */
    segs[i].start_time = start;
    segs[i].end_time = start + duration;
    segs[i].id = i;
  }

  /* 1. Build Interval Tree */
  tree_allocator alloc = {
      .alloc = default_alloc, .free = default_free, .user_data = NULL};

  itree tree;
  interval_tree_init(&tree, &alloc);

  for (i = 0; i < NUM_SEGMENTS; i++) {
    int added = interval_tree_add(&tree, segs[i].start_time, segs[i].end_time,
                                  segs[i].id);
    if (!added) {
      segs[i].id =
          (size_t)-1; /* Mark as skipped due to duplicate interval key */
    }
  }

  /* Generate random queries */
  typedef struct {
    size_t low;
    size_t high;
  } query_t;

  query_t *queries = malloc(NUM_QUERIES * sizeof(query_t));
  for (i = 0; i < NUM_QUERIES; i++) {
    size_t low = rand() % max_time;
    size_t duration = 30 + (rand() % 90); /* 30s to 2 minutes query window */
    queries[i].low = low;
    queries[i].high = low + duration;
  }

  /* 2. Baseline: Linear Array Scan */
  printf("Running Baseline (Linear Scan) Bench...\n");
  double t_start = get_time_sec();
  int baseline_total_matches = 0;
  int q;
  for (q = 0; q < NUM_QUERIES; q++) {
    size_t q_low = queries[q].low;
    size_t q_high = queries[q].high;
    int matches = 0;

    for (i = 0; i < NUM_SEGMENTS; i++) {
      if (segs[i].id != (size_t)-1 && segs[i].start_time <= q_high &&
          segs[i].end_time >= q_low) {
        matches++;
      }
    }
    baseline_total_matches += matches;
  }
  double t_end = get_time_sec();
  double baseline_time = t_end - t_start;
  printf(
      "Baseline completed in %.4f seconds (Avg latency: %.2f us per query)\n",
      baseline_time, (baseline_time / NUM_QUERIES) * 1e6);
  printf("Total matches found: %d\n\n", baseline_total_matches);

  /* 3. Augmented Tree Search */
  printf("Running Augmented Search (Interval Tree) Bench...\n");
  t_start = get_time_sec();
  int itree_total_matches = 0;
  for (q = 0; q < NUM_QUERIES; q++) {
    size_t q_low = queries[q].low;
    size_t q_high = queries[q].high;
    int matches = 0;

    interval_tree_find(&tree, q_low, q_high, 1, itree_match_cb, &matches);
    itree_total_matches += matches;
  }
  t_end = get_time_sec();
  double itree_time = t_end - t_start;
  printf("Interval Tree completed in %.4f seconds (Avg latency: %.2f us per "
         "query)\n",
         itree_time, (itree_time / NUM_QUERIES) * 1e6);
  printf("Total matches found: %d\n\n", itree_total_matches);

  /* 4. Comparison Summary */
  printf("--------------------------------------------------\n");
  printf(" COMPARISON SUMMARY\n");
  printf("--------------------------------------------------\n");
  printf("Matches consistency check: %s\n",
         (baseline_total_matches == itree_total_matches) ? "PASSED" : "FAILED");
  double speedup = baseline_time / itree_time;
  printf("Speedup Factor:            %.2fx faster\n", speedup);
  printf("Performance Benefit:       %.2f%% reduction in query time\n",
         (1.0 - (itree_time / baseline_time)) * 100.0);
  printf("==================================================\n");

  /* Cleanup */
  free(segs);
  free(queries);
  interval_tree_destroy(&tree);

  return 0;
}
