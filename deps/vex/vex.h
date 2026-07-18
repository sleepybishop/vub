#ifndef VEX_H
#define VEX_H

#include <stdint.h>

/* Standalone media segment structure matching database layout */
typedef struct {
  float *vector;
  uint32_t coarse_sig;

  /* Location Metadata */
  float start_time;
  float end_time;
  int start_offset;
  int end_offset;
  int start_line;
  int start_col;
  int end_line;
  int end_col;
  float boost;  /* Segment relevance weight boost */
  char tag[32]; /* Field tag identifier (e.g. "title", "body") */
} vex_segment_t;

/* Parse unstructured text file into document segments (split by sentences) */
int vex_parse_text(const char *filepath, int dimension,
                     vex_segment_t *segments, int max_segments);

/* Parse text using BPE subword tokenization */
int vex_parse_text_bpe(const char *filepath, int dimension,
                         vex_segment_t *segments, int max_segments);

/* Parse C/C++ source code file into block-level segments */
int vex_parse_code(const char *filepath, int dimension,
                     vex_segment_t *segments, int max_segments);

/* Parse code using Clang JSON AST structural walk */
int vex_parse_code_ast(const char *filepath, int dimension,
                         vex_segment_t *segments, int max_segments);

/* Parse code using LLVM IR instruction type histograms */
int vex_parse_code_llvm(const char *filepath, int dimension,
                          vex_segment_t *segments, int max_segments);

/* Parse raw object file (.o) using objdump disassembly */
int vex_parse_code_object(const char *filepath, int dimension,
                            vex_segment_t *segments, int max_segments);

#endif /* VEX_H */
