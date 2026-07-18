#include "max_subarray.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <time.h>

#define NUM_ELEMENTS 10000
#define NUM_QUERIES 10000

/* Get current time in seconds */
static double get_time_sec() {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return tv.tv_sec + tv.tv_usec * 1e-6;
}

/* Helper allocator for the Max Subarray Tree */
static void *default_alloc(size_t size, void *user_data) {
  (void)user_data;
  return malloc(size);
}

static void default_free(void *ptr, void *user_data) {
  (void)user_data;
  free(ptr);
}

/* Baseline: Linear Kadane's Algorithm for Range Maximum Subarray Sum */
static double baseline_range_max_subarray(const double *arr, int low,
                                          int high) {
  double max_so_far = -1e9;
  double max_ending_here = 0.0;
  int i;
  int has_positive = 0;
  double max_element = -1e9;

  for (i = low; i <= high; i++) {
    if (arr[i] > max_element) {
      max_element = arr[i];
    }
    if (arr[i] >= 0.0) {
      has_positive = 1;
    }
    max_ending_here += arr[i];
    if (max_ending_here < 0.0) {
      max_ending_here = 0.0;
    } else if (max_ending_here > max_so_far) {
      max_so_far = max_ending_here;
    }
  }

  /* If all numbers are negative, return the maximum single element in range */
  if (!has_positive) {
    return max_element;
  }
  return max_so_far;
}

int main() {
  printf("==================================================\n");
  printf(" VUB CONTIGUOUS RELEVANCE MAX SUBARRAY TREE BENCH\n");
  printf("==================================================\n");
  printf("Elements: %d\n", NUM_ELEMENTS);
  printf("Queries:  %d\n", NUM_QUERIES);
  printf("--------------------------------------------------\n");

  /* Initialize values */
  double *vals = malloc(NUM_ELEMENTS * sizeof(double));
  srand(42);

  int i, q;
  for (i = 0; i < NUM_ELEMENTS; i++) {
    /* Generate relevance scores centered around -0.1 to 0.4 (mix of positive &
     * negative values) */
    vals[i] = -0.5 + ((double)rand() / (double)RAND_MAX) * 1.2;
  }

  /* 1. Build Max Subarray Sum Tree */
  tree_allocator alloc = {
      .alloc = default_alloc, .free = default_free, .user_data = NULL};

  sub_tree tree;
  sub_tree_init(&tree, &alloc);

  for (i = 0; i < NUM_ELEMENTS; i++) {
    sub_tree_add(&tree, i, vals[i]);
  }

  /* Generate random range queries */
  typedef struct {
    int low;
    int high;
  } query_t;

  query_t *queries = malloc(NUM_QUERIES * sizeof(query_t));
  for (i = 0; i < NUM_QUERIES; i++) {
    int low = rand() % (NUM_ELEMENTS - 100);
    int window = 50 + (rand() % 950); /* Query windows from 50 to 1000 items */
    queries[i].low = low;
    queries[i].high =
        (low + window < NUM_ELEMENTS) ? (low + window) : (NUM_ELEMENTS - 1);
  }

  /* 2. Baseline vs Tree Mismatch Check */
  printf("Checking mismatches...\n");
  int mismatches = 0;
  for (q = 0; q < NUM_QUERIES; q++) {
    double base_val =
        baseline_range_max_subarray(vals, queries[q].low, queries[q].high);
    double tree_val = sub_tree_query(&tree, queries[q].low, queries[q].high);
    if (fabs(base_val - tree_val) > 1e-4) {
      mismatches++;
      if (mismatches <= 5) {
        printf("Mismatch %d: Query [%d, %d]: Baseline=%f, Tree=%f\n",
               mismatches, queries[q].low, queries[q].high, base_val, tree_val);
      }
    }
  }
  printf("Total mismatches: %d / %d\n", mismatches, NUM_QUERIES);

  /* 2. Baseline: Linear Kadane scan */
  printf("Running Baseline (Linear Kadane) Bench...\n");
  double t_start = get_time_sec();
  double baseline_total = 0.0;
  for (q = 0; q < NUM_QUERIES; q++) {
    baseline_total +=
        baseline_range_max_subarray(vals, queries[q].low, queries[q].high);
  }
  double t_end = get_time_sec();
  double baseline_time = t_end - t_start;
  printf(
      "Baseline completed in %.4f seconds (Avg latency: %.2f us per query)\n",
      baseline_time, (baseline_time / NUM_QUERIES) * 1e6);

  /* 3. Augmented Tree Search */
  printf("Running Augmented Search (MAXSUB Tree) Bench...\n");
  t_start = get_time_sec();
  double tree_total = 0.0;
  for (q = 0; q < NUM_QUERIES; q++) {
    tree_total += sub_tree_query(&tree, queries[q].low, queries[q].high);
  }
  t_end = get_time_sec();
  double tree_time = t_end - t_start;
  printf("MAXSUB Tree completed in %.4f seconds (Avg latency: %.2f us per "
         "query)\n",
         tree_time, (tree_time / NUM_QUERIES) * 1e6);

  /* 4. Comparison Summary */
  printf("--------------------------------------------------\n");
  printf(" COMPARISON SUMMARY\n");
  printf("--------------------------------------------------\n");
  printf("Matches consistency check: %s (diff=%e)\n",
         (fabs(baseline_total - tree_total) < 1e-4) ? "PASSED" : "FAILED",
         fabs(baseline_total - tree_total));
  double speedup = baseline_time / tree_time;
  printf("Speedup Factor:            %.2fx faster\n", speedup);
  printf("Performance Benefit:       %.2f%% reduction in query time\n",
         (1.0 - (tree_time / baseline_time)) * 100.0);
  printf("==================================================\n");

  /* Cleanup */
  free(vals);
  free(queries);
  sub_tree_destroy(&tree);

  return 0;
}
