#define URCU_IMPLEMENTATION
#include "urcu.h"
#include <assert.h>
#include <stdio.h>
#include <unistd.h>

#define NUM_READER_THREADS 4
#define ITERATIONS 10000

typedef struct {
  int value;
} test_obj_t;

_Atomic(test_obj_t *) shared_obj = NULL;
urcu_t rcu;

_Atomic int free_count = 0;

void test_free_fn(void *ptr) {
  test_obj_t *obj = (test_obj_t *)ptr;
  (void)obj;
  __atomic_fetch_add(&free_count, 1, __ATOMIC_SEQ_CST);
  free(ptr);
}

void *reader_thread(void *arg) {
  int thread_id = (int)(intptr_t)arg;
  urcu_register_thread(&rcu);

  for (int i = 0; i < ITERATIONS; i++) {
    urcu_read_lock(&rcu);

    /* Safely read the shared object under RCU read-side lock */
    test_obj_t *obj = __atomic_load_n(&shared_obj, __ATOMIC_ACQUIRE);
    if (obj) {
      assert(obj->value >= 0);
    }

    urcu_read_unlock(&rcu);

    /* Tiny yield to simulate work */
    if (i % 100 == 0) {
      struct timespec ts = {0, 1000}; /* 1 microsecond */
      nanosleep(&ts, NULL);
    }
  }

  urcu_unregister_thread(&rcu);
  return NULL;
}

int main() {
  printf("==================================================\n");
  printf(" RUNNING USERSPACE RCU / EBR UNIT TESTS\n");
  printf("==================================================\n");

  urcu_init(&rcu, 100);

  /* Set initial shared object */
  test_obj_t *initial = (test_obj_t *)malloc(sizeof(test_obj_t));
  initial->value = 42;
  __atomic_store_n(&shared_obj, initial, __ATOMIC_RELEASE);

  /* Spawn reader threads */
  pthread_t threads[NUM_READER_THREADS];
  for (int i = 0; i < NUM_READER_THREADS; i++) {
    int ret =
        pthread_create(&threads[i], NULL, reader_thread, (void *)(intptr_t)i);
    assert(ret == 0);
  }

  /* Writer thread: periodically update object, retire old one, and run GC */
  int retired_count = 0;
  for (int i = 0; i < 100; i++) {
    test_obj_t *new_obj = (test_obj_t *)malloc(sizeof(test_obj_t));
    new_obj->value = i;

    /* Update pointer atomically */
    test_obj_t *old_obj =
        __atomic_exchange_n(&shared_obj, new_obj, __ATOMIC_ACQ_REL);

    /* Retire old pointer */
    urcu_retire(&rcu, old_obj, test_free_fn);
    retired_count++;

    /* Run garbage collection */
    urcu_gc(&rcu);

    struct timespec ts = {0, 1000000}; /* 1 ms */
    nanosleep(&ts, NULL);
  }

  /* Wait for reader threads to complete */
  for (int i = 0; i < NUM_READER_THREADS; i++) {
    pthread_join(threads[i], NULL);
  }

  /* Perform final synchronize and GC to clean up any remaining retired objects
   */
  printf("Synchronizing RCU readers...\n");
  urcu_synchronize(&rcu);
  urcu_gc(&rcu);

  /* Free final object */
  test_obj_t *final_obj = __atomic_load_n(&shared_obj, __ATOMIC_ACQUIRE);
  urcu_retire(&rcu, final_obj, test_free_fn);
  retired_count++;
  urcu_gc(&rcu);

  printf("Expected retired objects to be freed: %d\n", retired_count);
  printf("Actual objects freed via test_free_fn: %d\n", free_count);

  /* Assert all retired objects were safely freed */
  assert(free_count == retired_count);

  urcu_destroy(&rcu);
  printf("All tests passed successfully.\n");
  printf("==================================================\n");

  return 0;
}
