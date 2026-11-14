#ifndef VUB_ARENA_H
#define VUB_ARENA_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#define VUB_ARENA_ALIGN 16U

/* page structure in the arena */
typedef struct vub_page {
  struct vub_page *next;
  size_t size;
  size_t offset;
  size_t reserved;
  uint8_t data[];
} vub_page_t;

/* arena context structure */
typedef struct {
  size_t page_size;
  vub_page_t *first_page;
  vub_page_t *current_page;
} vub_arena_t;

/* checkpoint for rolling back partial arena allocations */
typedef struct {
  vub_page_t *page;
  size_t offset;
} vub_arena_mark_t;

/* arena functions */
vub_arena_t *vub_arena_create(size_t page_size);
void *vub_arena_alloc(vub_arena_t *arena, size_t size);
vub_arena_mark_t vub_arena_mark(const vub_arena_t *arena);
void vub_arena_rewind(vub_arena_t *arena, vub_arena_mark_t mark);
void vub_arena_destroy(vub_arena_t *arena);

#endif /* VUB_ARENA_H */
