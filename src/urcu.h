/*
 * urcu.h - userspace RCU / epoch-based reclamation (EBR)
 */

#ifndef URCU_H
#define URCU_H

#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>

#define URCU_MAX_THREADS 64

#if __STDC_VERSION__ >= 201112L
#define URCU_THREAD_LOCAL _Thread_local
#else
#define URCU_THREAD_LOCAL __thread
#endif

typedef struct {
  uint64_t epoch;
  bool active;
  /* prevent false sharing by padding to CPU cache-line size */
  char pad[64 - sizeof(uint64_t) - sizeof(bool)];
} urcu_reader_t;

typedef struct {
  void *ptr;
  void (*free_fn)(void *);
  uint64_t epoch;
} urcu_retired_t;

typedef struct urcu_tls_s urcu_tls_t;

typedef struct {
  uint64_t instance_id;
  uint64_t global_epoch;
  urcu_reader_t readers[URCU_MAX_THREADS];
  urcu_tls_t *tls_slots[URCU_MAX_THREADS];
  pthread_mutex_t registry_mutex;
  void *published_state;

  /* retired objects waiting for reclamation (single-writer model) */
  urcu_retired_t *retired_queue;
  int retired_count;
  int retired_capacity;
} urcu_t;

/* thread-local registration state */
extern URCU_THREAD_LOCAL int urcu_thread_idx;
extern URCU_THREAD_LOCAL urcu_t *urcu_thread_owner;
extern URCU_THREAD_LOCAL uint64_t urcu_thread_owner_id;
extern URCU_THREAD_LOCAL void *urcu_reader_state;

#ifdef __cplusplus
extern "C" {
#endif

/* initialize the RCU context */
void urcu_init(urcu_t *rcu, int initial_capacity);

/* destroy the RCU context, freeing all remaining retired pointers */
void urcu_destroy(urcu_t *rcu);

/* register the calling thread as an active RCU reader */
int urcu_register_thread(urcu_t *rcu);

/* unregister the calling thread from RCU registry */
void urcu_unregister_thread(urcu_t *rcu);

/* enter an RCU read-side critical section */
static inline void urcu_read_lock(urcu_t *rcu) {
  int idx = urcu_thread_idx;
  if (idx < 0 || urcu_thread_owner != rcu ||
      urcu_thread_owner_id != rcu->instance_id) {
    idx = urcu_register_thread(rcu);
  }
  if (idx < 0) {
    /* fail fast to prevent silent memory corruption */
    abort();
  }
  uint64_t g_epoch = __atomic_load_n(&rcu->global_epoch, __ATOMIC_ACQUIRE);
  __atomic_store_n(&rcu->readers[idx].epoch, g_epoch, __ATOMIC_RELEASE);
  __atomic_store_n(&rcu->readers[idx].active, true, __ATOMIC_SEQ_CST);
  /* publication pointers are loaded after the active flag becomes visible */
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
  urcu_reader_state = __atomic_load_n(&rcu->published_state, __ATOMIC_SEQ_CST);
}

/* exit an RCU read-side critical section */
static inline void urcu_read_unlock(urcu_t *rcu) {
  urcu_t *owner = urcu_thread_owner ? urcu_thread_owner : rcu;
  int idx = urcu_thread_idx;
  if (idx >= 0 && owner) {
    __atomic_store_n(&owner->readers[idx].active, false, __ATOMIC_SEQ_CST);
  }
  urcu_reader_state = NULL;
}

static inline void *urcu_current_state(const urcu_t *rcu) {
  return (urcu_thread_owner == rcu && urcu_thread_owner_id == rcu->instance_id)
             ? urcu_reader_state
             : NULL;
}

static inline void *urcu_publish_state(urcu_t *rcu, void *state) {
  return __atomic_exchange_n(&rcu->published_state, state, __ATOMIC_SEQ_CST);
}

/* defer reclamation of a memory pointer until all current readers exit */
void urcu_retire(urcu_t *rcu, void *ptr, void (*free_fn)(void *));

/* reclaim retired objects that are no longer accessed by any active reader */
void urcu_gc(urcu_t *rcu);

/* wait synchronously until all current reader threads have finished */
void urcu_synchronize(urcu_t *rcu);

#ifdef __cplusplus
}
#endif

#endif /* URCU_H */

#ifdef URCU_IMPLEMENTATION

struct urcu_tls_s {
  urcu_t *owner;
  uint64_t owner_id;
  int idx;
};

URCU_THREAD_LOCAL int urcu_thread_idx = -1;
URCU_THREAD_LOCAL urcu_t *urcu_thread_owner = NULL;
URCU_THREAD_LOCAL uint64_t urcu_thread_owner_id = 0;
URCU_THREAD_LOCAL void *urcu_reader_state = NULL;

static pthread_mutex_t urcu_global_tls_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t urcu_tls_key_once = PTHREAD_ONCE_INIT;
static pthread_key_t urcu_tls_key;
static uint64_t urcu_next_instance_id = 1;

static void urcu_tls_destructor(void *ptr) {
  urcu_tls_t *tls = (urcu_tls_t *)ptr;
  if (!tls) {
    return;
  }
  pthread_mutex_lock(&urcu_global_tls_mutex);
  if (tls->owner && tls->idx >= 0 && tls->idx < URCU_MAX_THREADS) {
    urcu_t *rcu = tls->owner;
    int idx = tls->idx;
    if (rcu->tls_slots[idx] == tls) {
      __atomic_store_n(&rcu->readers[idx].active, false, __ATOMIC_SEQ_CST);
      __atomic_store_n(&rcu->readers[idx].epoch, 0, __ATOMIC_RELEASE);
      rcu->tls_slots[idx] = NULL;
    }
  }
  pthread_mutex_unlock(&urcu_global_tls_mutex);
  free(tls);
}

static void urcu_init_tls_key(void) {
  pthread_key_create(&urcu_tls_key, urcu_tls_destructor);
}

void urcu_init(urcu_t *rcu, int initial_capacity) {
  pthread_once(&urcu_tls_key_once, urcu_init_tls_key);
  rcu->instance_id =
      __atomic_fetch_add(&urcu_next_instance_id, 1, __ATOMIC_RELAXED);
  rcu->global_epoch = 1;
  for (int i = 0; i < URCU_MAX_THREADS; i++) {
    rcu->readers[i].epoch = 0;
    rcu->readers[i].active = false;
    rcu->tls_slots[i] = NULL;
  }
  pthread_mutex_init(&rcu->registry_mutex, NULL);
  rcu->published_state = NULL;
  rcu->retired_count = 0;
  rcu->retired_capacity = initial_capacity;
  if (initial_capacity > 0) {
    rcu->retired_queue =
        (urcu_retired_t *)malloc(initial_capacity * sizeof(urcu_retired_t));
  } else {
    rcu->retired_queue = NULL;
  }
}

void urcu_destroy(urcu_t *rcu) {
  pthread_mutex_lock(&urcu_global_tls_mutex);
  for (int i = 0; i < URCU_MAX_THREADS; i++) {
    urcu_tls_t *tls = rcu->tls_slots[i];
    if (tls) {
      tls->owner = NULL;
      tls->owner_id = 0;
      tls->idx = -1;
      rcu->tls_slots[i] = NULL;
    }
    __atomic_store_n(&rcu->readers[i].active, false, __ATOMIC_SEQ_CST);
    __atomic_store_n(&rcu->readers[i].epoch, 0, __ATOMIC_RELEASE);
  }
  if (urcu_thread_owner == rcu && urcu_thread_owner_id == rcu->instance_id) {
    urcu_thread_idx = -1;
    urcu_thread_owner = NULL;
    urcu_thread_owner_id = 0;
    urcu_reader_state = NULL;
  }
  pthread_mutex_unlock(&urcu_global_tls_mutex);

  if (rcu->retired_queue) {
    for (int i = 0; i < rcu->retired_count; i++) {
      if (rcu->retired_queue[i].free_fn) {
        rcu->retired_queue[i].free_fn(rcu->retired_queue[i].ptr);
      } else {
        free(rcu->retired_queue[i].ptr);
      }
    }
    free(rcu->retired_queue);
    rcu->retired_queue = NULL;
  }
  pthread_mutex_destroy(&rcu->registry_mutex);
}

int urcu_register_thread(urcu_t *rcu) {
  pthread_once(&urcu_tls_key_once, urcu_init_tls_key);
  urcu_tls_t *tls = (urcu_tls_t *)pthread_getspecific(urcu_tls_key);
  if (!tls) {
    tls = (urcu_tls_t *)calloc(1, sizeof(urcu_tls_t));
    if (!tls) {
      return -1;
    }
    tls->idx = -1;
    if (pthread_setspecific(urcu_tls_key, tls) != 0) {
      free(tls);
      return -1;
    }
  }

  pthread_mutex_lock(&urcu_global_tls_mutex);
  /* if previously bound to another live RCU instance, release that slot first
   */
  if (tls->owner && tls->idx >= 0 && tls->idx < URCU_MAX_THREADS) {
    urcu_t *prev = tls->owner;
    int prev_idx = tls->idx;
    if (prev->tls_slots[prev_idx] == tls) {
      __atomic_store_n(&prev->readers[prev_idx].active, false,
                       __ATOMIC_SEQ_CST);
      __atomic_store_n(&prev->readers[prev_idx].epoch, 0, __ATOMIC_RELEASE);
      prev->tls_slots[prev_idx] = NULL;
    }
    tls->owner = NULL;
    tls->owner_id = 0;
    tls->idx = -1;
  }

  pthread_mutex_lock(&rcu->registry_mutex);
  int idx = -1;
  for (int i = 0; i < URCU_MAX_THREADS; i++) {
    bool active = __atomic_load_n(&rcu->readers[i].active, __ATOMIC_SEQ_CST);
    uint64_t epoch = __atomic_load_n(&rcu->readers[i].epoch, __ATOMIC_ACQUIRE);
    if (!active && epoch == 0) {
      idx = i;
      break;
    }
  }
  if (idx != -1) {
    __atomic_store_n(&rcu->readers[idx].epoch, 1, __ATOMIC_RELEASE);
    __atomic_store_n(&rcu->readers[idx].active, false, __ATOMIC_SEQ_CST);
    rcu->tls_slots[idx] = tls;
    tls->owner = rcu;
    tls->owner_id = rcu->instance_id;
    tls->idx = idx;
    urcu_thread_idx = idx;
    urcu_thread_owner = rcu;
    urcu_thread_owner_id = rcu->instance_id;
  }
  pthread_mutex_unlock(&rcu->registry_mutex);
  pthread_mutex_unlock(&urcu_global_tls_mutex);
  return idx;
}

void urcu_unregister_thread(urcu_t *rcu) {
  if (!rcu || urcu_thread_owner != rcu ||
      urcu_thread_owner_id != rcu->instance_id) {
    return;
  }
  pthread_once(&urcu_tls_key_once, urcu_init_tls_key);
  urcu_tls_t *tls = (urcu_tls_t *)pthread_getspecific(urcu_tls_key);

  pthread_mutex_lock(&urcu_global_tls_mutex);
  pthread_mutex_lock(&rcu->registry_mutex);
  int idx = urcu_thread_idx;
  if (idx >= 0 && idx < URCU_MAX_THREADS) {
    __atomic_store_n(&rcu->readers[idx].active, false, __ATOMIC_SEQ_CST);
    __atomic_store_n(&rcu->readers[idx].epoch, 0, __ATOMIC_RELEASE);
    if (rcu->tls_slots[idx] == tls) {
      rcu->tls_slots[idx] = NULL;
    }
  }
  if (tls && tls->owner == rcu) {
    tls->owner = NULL;
    tls->owner_id = 0;
    tls->idx = -1;
  }
  urcu_thread_idx = -1;
  urcu_thread_owner = NULL;
  urcu_thread_owner_id = 0;
  urcu_reader_state = NULL;
  pthread_mutex_unlock(&rcu->registry_mutex);
  pthread_mutex_unlock(&urcu_global_tls_mutex);
}

void urcu_retire(urcu_t *rcu, void *ptr, void (*free_fn)(void *)) {
  if (!ptr) {
    return;
  }
  uint64_t current = __atomic_load_n(&rcu->global_epoch, __ATOMIC_ACQUIRE);

  if (rcu->retired_count >= rcu->retired_capacity) {
    int new_cap = rcu->retired_capacity == 0 ? 64 : rcu->retired_capacity * 2;
    urcu_retired_t *new_queue = (urcu_retired_t *)realloc(
        rcu->retired_queue, new_cap * sizeof(urcu_retired_t));
    if (!new_queue) {
      /* preserve safety under memory pressure; leak rather than free early */
      return;
    }
    rcu->retired_queue = new_queue;
    rcu->retired_capacity = new_cap;
  }

  rcu->retired_queue[rcu->retired_count++] =
      (urcu_retired_t){.ptr = ptr, .free_fn = free_fn, .epoch = current};

  __atomic_add_fetch(&rcu->global_epoch, 1, __ATOMIC_ACQ_REL);
}

void urcu_gc(urcu_t *rcu) {
  uint64_t global_epoch = __atomic_load_n(&rcu->global_epoch, __ATOMIC_ACQUIRE);
  uint64_t oldest_active = global_epoch;

  for (int i = 0; i < URCU_MAX_THREADS; i++) {
    uint64_t registered_epoch =
        __atomic_load_n(&rcu->readers[i].epoch, __ATOMIC_ACQUIRE);
    if (registered_epoch != 0) {
      bool active = __atomic_load_n(&rcu->readers[i].active, __ATOMIC_SEQ_CST);
      if (active) {
        uint64_t r_epoch =
            __atomic_load_n(&rcu->readers[i].epoch, __ATOMIC_ACQUIRE);
        if (r_epoch < oldest_active) {
          oldest_active = r_epoch;
        }
      }
    }
  }

  int write_idx = 0;
  for (int i = 0; i < rcu->retired_count; i++) {
    if (rcu->retired_queue[i].epoch < oldest_active) {
      if (rcu->retired_queue[i].free_fn) {
        rcu->retired_queue[i].free_fn(rcu->retired_queue[i].ptr);
      } else {
        free(rcu->retired_queue[i].ptr);
      }
    } else {
      rcu->retired_queue[write_idx++] = rcu->retired_queue[i];
    }
  }
  rcu->retired_count = write_idx;
}

void urcu_synchronize(urcu_t *rcu) {
  uint64_t target_epoch =
      __atomic_add_fetch(&rcu->global_epoch, 1, __ATOMIC_ACQ_REL);
  while (1) {
    bool pending_readers = false;
    for (int i = 0; i < URCU_MAX_THREADS; i++) {
      uint64_t registered_epoch =
          __atomic_load_n(&rcu->readers[i].epoch, __ATOMIC_ACQUIRE);
      if (registered_epoch != 0) {
        bool active =
            __atomic_load_n(&rcu->readers[i].active, __ATOMIC_SEQ_CST);
        if (active) {
          uint64_t r_epoch =
              __atomic_load_n(&rcu->readers[i].epoch, __ATOMIC_ACQUIRE);
          if (r_epoch < target_epoch) {
            pending_readers = true;
            break;
          }
        }
      }
    }
    if (!pending_readers) {
      break;
    }
    struct timespec ts = {0, 1000000}; /* 1 ms */
    nanosleep(&ts, NULL);
  }
}

#endif /* URCU_IMPLEMENTATION */
