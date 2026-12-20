#ifndef VUB_TEST_FAULTS_H
#define VUB_TEST_FAULTS_H

#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

void *vub_test_malloc(size_t);
void *vub_test_calloc(size_t, size_t);
FILE *vub_test_fdopen(int, const char *);
int vub_test_fclose(FILE *);
int vub_test_fflush(FILE *);
int vub_test_fsync(int);

#ifdef VUB_TEST_FAULTS
#define malloc vub_test_malloc
#define calloc vub_test_calloc
#define fdopen vub_test_fdopen
#define fclose vub_test_fclose
#define fflush vub_test_fflush
#define fsync vub_test_fsync
#endif

#endif
