#include "vub_arena.h"
#include <stdint.h>
#include <string.h>

vub_arena_t *vub_arena_create(size_t page_size) {
  if (page_size <= sizeof(vub_page_t)) {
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
  if (!arena || size == 0 || size > SIZE_MAX - 7) {
    return NULL;
  }

  /* Align size to 8 bytes */
  size = (size + 7) & ~7;

  vub_page_t *page = arena->current_page;
  if (!page || size > page->size - page->offset) {
    /* Allocate a new page */
    size_t next_page_size = arena->page_size;
    if (size > SIZE_MAX - sizeof(vub_page_t)) {
      return NULL;
    }
    if (size > next_page_size - sizeof(vub_page_t)) {
      next_page_size = size + sizeof(vub_page_t);
    }

    vub_page_t *new_page = malloc(next_page_size);
    if (!new_page) {
      return NULL;
    }

    new_page->next = NULL;
    new_page->size = next_page_size - sizeof(vub_page_t);
    new_page->offset = 0;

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

void vub_arena_destroy(vub_arena_t *arena) {
  if (!arena) {
    return;
  }
  vub_page_t *page = arena->first_page;
  while (page) {
    vub_page_t *next = page->next;
    free(page);
    page = next;
  }
  free(arena);
}
