#ifndef VUB_ARENA_H
#define VUB_ARENA_H

#include <stdint.h>
#include <stdlib.h>

/* Page structure in the arena */
typedef struct vub_page {
  struct vub_page *next;
  size_t size;
  size_t offset;
  uint8_t data[];
} vub_page_t;

/* Arena context structure */
typedef struct {
  size_t page_size;
  vub_page_t *first_page;
  vub_page_t *current_page;
} vub_arena_t;

/* Arena functions */
vub_arena_t *vub_arena_create(size_t page_size);
void *vub_arena_alloc(vub_arena_t *arena, size_t size);
void vub_arena_destroy(vub_arena_t *arena);

#endif /* VUB_ARENA_H */
