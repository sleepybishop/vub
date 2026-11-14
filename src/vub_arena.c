#include "vub_arena.h"
#include <stdint.h>

vub_arena_t *vub_arena_create(size_t page_size) {
  if (page_size <= sizeof(vub_page_t) + VUB_ARENA_ALIGN) {
    return NULL;
  }
  vub_arena_t *arena = malloc(sizeof(vub_arena_t));
  if (!arena) {
    return NULL;
  }
  arena->page_size = page_size;
  arena->first_page = NULL;
  arena->current_page = NULL;
  return arena;
}

void *vub_arena_alloc(vub_arena_t *arena, size_t size) {
  const size_t align_mask = VUB_ARENA_ALIGN - 1U;
  if (!arena || size == 0 || size > SIZE_MAX - align_mask) {
    return NULL;
  }

  /* align allocation size to 16 bytes */
  size = (size + align_mask) & ~align_mask;

  vub_page_t *page = arena->current_page;
  if (!page || size > page->size - page->offset) {
    if (size > SIZE_MAX - sizeof(vub_page_t) - align_mask) {
      return NULL;
    }
    size_t min_page_bytes = sizeof(vub_page_t) + align_mask + size;
    size_t next_page_size = arena->page_size;
    if (next_page_size < min_page_bytes) {
      next_page_size = min_page_bytes;
    }

    vub_page_t *new_page = malloc(next_page_size);
    if (!new_page) {
      return NULL;
    }

    uintptr_t raw = (uintptr_t)new_page->data;
    uintptr_t aligned = (raw + (uintptr_t)align_mask) & ~(uintptr_t)align_mask;
    new_page->next = NULL;
    new_page->size = next_page_size - sizeof(vub_page_t);
    new_page->offset = (size_t)(aligned - raw);
    new_page->reserved = 0;

    if (!arena->first_page) {
      arena->first_page = new_page;
    } else {
      arena->current_page->next = new_page;
    }
    arena->current_page = new_page;
    page = new_page;
  }

  void *ptr = &page->data[page->offset];
  page->offset += size;
  return ptr;
}

vub_arena_mark_t vub_arena_mark(const vub_arena_t *arena) {
  vub_arena_mark_t mark = {NULL, 0};
  if (arena && arena->current_page) {
    mark.page = arena->current_page;
    mark.offset = arena->current_page->offset;
  }
  return mark;
}

void vub_arena_rewind(vub_arena_t *arena, vub_arena_mark_t mark) {
  if (!arena) {
    return;
  }
  vub_page_t *victim = mark.page ? mark.page->next : arena->first_page;
  while (victim) {
    vub_page_t *next = victim->next;
    free(victim);
    victim = next;
  }
  if (mark.page) {
    mark.page->next = NULL;
    mark.page->offset = mark.offset;
    arena->current_page = mark.page;
  } else {
    arena->first_page = NULL;
    arena->current_page = NULL;
  }
}

void vub_arena_destroy(vub_arena_t *arena) {
  if (!arena) {
    return;
  }
  vub_arena_mark_t empty = {NULL, 0};
  vub_arena_rewind(arena, empty);
  free(arena);
}
