#include "hash_tree.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <time.h>

#define SEQ_LEN 5000
#define NUM_COMPARE_OPS 50000

/* Get current time in seconds */
static double get_time_sec() {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return tv.tv_sec + tv.tv_usec * 1e-6;
}

/* Helper allocator for the Hash Tree */
static void *default_alloc(size_t size, void *user_data) {
  (void)user_data;
  return malloc(size);
}

static void default_free(void *ptr, void *user_data) {
  (void)user_data;
  free(ptr);
}

int main() {
  printf("==================================================\n");
  printf(" VUB SEQUENCE IDENTITY HASH TREE BENCHMARK\n");
  printf("==================================================\n");
  printf("Sequence Length: %d\n", SEQ_LEN);
  printf("Comparisons:     %d\n", NUM_COMPARE_OPS);
  printf("--------------------------------------------------\n");

  /* Initialize two identical sequences and one slightly different one */
  char *seq_a = malloc(SEQ_LEN * sizeof(char));
  char *seq_b = malloc(SEQ_LEN * sizeof(char));
  char *seq_c = malloc(SEQ_LEN * sizeof(char));

  srand(42);
  int i;
  for (i = 0; i < SEQ_LEN; i++) {
    char val = 'A' + (rand() % 26);
    seq_a[i] = val;
    seq_b[i] = val;
    seq_c[i] = val;
  }
  /* Make seq_c slightly different at the very end to force worst-case linear
   * scan */
  seq_c[SEQ_LEN - 1] ^= 1;

  /* 1. Build Hash Trees for the three sequences */
  tree_allocator alloc = {
      .alloc = default_alloc, .free = default_free, .user_data = NULL};

  hash_tree_tree tree_a, tree_b, tree_c;
  hash_tree_init(&tree_a, &alloc);
  hash_tree_init(&tree_b, &alloc);
  hash_tree_init(&tree_c, &alloc);

  for (i = 0; i < SEQ_LEN; i++) {
    hash_tree_insert(&tree_a, i, seq_a[i]);
    hash_tree_insert(&tree_b, i, seq_b[i]);
    hash_tree_insert(&tree_c, i, seq_c[i]);
  }

  /* Extract hashes */
  uint64_t hash_val_a = hash_tree_hash(&tree_a);
  uint64_t hash_val_b = hash_tree_hash(&tree_b);
  uint64_t hash_val_c = hash_tree_hash(&tree_c);

  printf("Sequence A Hash: %llu\n", (unsigned long long)hash_val_a);
  printf("Sequence B Hash: %llu\n", (unsigned long long)hash_val_b);
  printf("Sequence C Hash: %llu\n", (unsigned long long)hash_val_c);
  printf("--------------------------------------------------\n");

  /* 2. Baseline: Linear character comparison */
  printf("Running Baseline (Linear Scan Comparison) Bench...\n");
  double t_start = get_time_sec();
  int equal_count_base = 0;
  int op;
  for (op = 0; op < NUM_COMPARE_OPS; op++) {
    /* Alternate between comparing A==B (identical, worst-case scan) and A==C
     * (almost identical) */
    if (op % 2 == 0) {
      if (memcmp(seq_a, seq_b, SEQ_LEN) == 0) {
        equal_count_base++;
      }
    } else {
      if (memcmp(seq_a, seq_c, SEQ_LEN) == 0) {
        equal_count_base++;
      }
    }
  }
  double t_end = get_time_sec();
  double baseline_time = t_end - t_start;
  printf("Baseline completed in %.4f seconds (Avg latency: %.2f ns per "
         "comparison)\n",
         baseline_time, (baseline_time / NUM_COMPARE_OPS) * 1e9);

  /* 3. Hash Tree rolling hash comparison */
  printf("Running Hash Tree rolling hash comparison Bench...\n");
  t_start = get_time_sec();
  int equal_count_tree = 0;
  for (op = 0; op < NUM_COMPARE_OPS; op++) {
    if (op % 2 == 0) {
      if (hash_val_a == hash_val_b) {
        equal_count_tree++;
      }
    } else {
      if (hash_val_a == hash_val_c) {
        equal_count_tree++;
      }
    }
  }
  t_end = get_time_sec();
  double tree_time = t_end - t_start;
  printf("Hash Tree completed in %.4f seconds (Avg latency: %.2f ns per "
         "comparison)\n",
         tree_time, (tree_time / NUM_COMPARE_OPS) * 1e9);

  /* 4. Comparison Summary */
  printf("--------------------------------------------------\n");
  printf(" COMPARISON SUMMARY\n");
  printf("--------------------------------------------------\n");
  printf("Matches consistency check: %s\n",
         (equal_count_base == equal_count_tree) ? "PASSED" : "FAILED");
  double speedup = baseline_time / tree_time;
  printf("Speedup Factor:            %.2fx faster\n", speedup);
  printf("Performance Benefit:       %.2f%% reduction in compare time\n",
         (1.0 - (tree_time / baseline_time)) * 100.0);
  printf("==================================================\n");

  /* Cleanup */
  free(seq_a);
  free(seq_b);
  free(seq_c);
  hash_tree_destroy(&tree_a);
  hash_tree_destroy(&tree_b);
  hash_tree_destroy(&tree_c);

  return 0;
}
