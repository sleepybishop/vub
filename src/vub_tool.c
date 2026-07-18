#include <arpa/inet.h>
#include <ctype.h>
#include <math.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../deps/cmsgpack/cmsgpack.h"
#include "vex.h"

#define MAX_PARSED_SEGMENTS 1000

/* Check if a file exists */
static int file_exists(const char *path) {
  struct stat buffer;
  return (stat(path, &buffer) == 0);
}

/* Check if path ends in code extensions (case-insensitive) */
static int ends_with_code(const char *path) {
  size_t len = strlen(path);
  if (len < 2) {
    return 0;
  }
  if (strcasecmp(path + len - 2, ".c") == 0 ||
      strcasecmp(path + len - 2, ".h") == 0) {
    return 1;
  }
  if (len < 4) {
    return 0;
  }
  if (strcasecmp(path + len - 4, ".cpp") == 0 ||
      strcasecmp(path + len - 4, ".hpp") == 0 ||
      strcasecmp(path + len - 3, ".cc") == 0) {
    return 1;
  }
  return 0;
}

/* Hashing Vectorizer to convert unstructured text to a dense vector */
static void text_to_vector(const char *text, float *vector, int dimension) {
  int i;
  for (i = 0; i < dimension; i++) {
    vector[i] = 0.0f;
  }

  char *copy = strdup(text);
  char *saveptr = NULL;
  char *token = strtok_r(copy, " \t\r\n,.!?;:()[]{}'\"-", &saveptr);
  while (token) {
    /* djb2 hashing algorithm */
    unsigned long hash = 5381;
    int c;
    char *p = token;
    while ((c = (unsigned char)*p++)) {
      hash = ((hash << 5) + hash) + tolower(c);
    }

    int index = (int)(hash % (unsigned long)dimension);
    vector[index] += 1.0f;

    token = strtok_r(NULL, " \t\r\n,.!?;:()[]{}'\"-", &saveptr);
  }
  free(copy);

  /* Normalize the vector (L2 norm) */
  float sum_sq = 0.0f;
  for (i = 0; i < dimension; i++) {
    sum_sq += vector[i] * vector[i];
  }
  if (sum_sq > 0.0f) {
    float norm = sqrtf(sum_sq);
    for (i = 0; i < dimension; i++) {
      vector[i] /= norm;
    }
  }
}

static int connect_to_server(const char *host, int port) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    return -1;
  }

  struct sockaddr_in addr = {0};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (inet_pton(AF_INET, host, &addr.sin_addr) <= 0) {
    close(fd);
    return -1;
  }

  if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
    close(fd);
    return -1;
  }

  return fd;
}

static void send_text_cmd(int fd, const char *cmd) {
  write(fd, cmd, strlen(cmd));
  write(fd, "\n", 1);

  char buf[4096];
  ssize_t r;
  while ((r = read(fd, buf, sizeof(buf) - 1)) > 0) {
    buf[r] = '\0';
    printf("%s", buf);
    /* If we read less than buffer size and there is no more data, we can stop.
       This is a simple synchronous client. */
    if (r < (ssize_t)sizeof(buf) - 1) {
      break;
    }
  }
}

static void send_msgpack_cmd(int fd, cmsgpack *req) {
  FILE *stream = fdopen(fd, "wb");
  if (!stream) {
    fprintf(stderr, "error: fdopen failed\n");
    return;
  }

  cmsgpack_encode(req, stream);
  fflush(stream);

  /* Read response */
  unsigned char buf[65536];
  size_t total = 0;
  ssize_t r;

  /* Since we closed the write end of socket or we are waiting, we read.
     Note: standard socket shutdown(fd, SHUT_WR) can tell the server we are
     done, but here we just read. */
  while ((r = read(fd, buf + total, sizeof(buf) - total)) > 0) {
    total += r;
    const unsigned char *endptr = NULL;
    cmsgpack *resp = cmsgpack_parse2(buf, total, &endptr);
    if (resp) {
      /* Successfully parsed response */
      cmsgpack *status_item = cmsgpack_get_map_item(resp, "status");
      if (status_item && status_item->type == CMSGPACK_STRING) {
        printf("Status: %s\n", status_item->valuestring);
      }

      cmsgpack *message_item = cmsgpack_get_map_item(resp, "message");
      if (message_item && message_item->type == CMSGPACK_STRING) {
        printf("Message: %s\n", message_item->valuestring);
      }

      cmsgpack *action_item = cmsgpack_get_map_item(resp, "action");
      if (action_item && action_item->type == CMSGPACK_STRING) {
        printf("Action: %s\n", action_item->valuestring);
      }

      cmsgpack *results_item = cmsgpack_get_map_item(resp, "results");
      if (results_item && results_item->type == CMSGPACK_ARRAY) {
        int size = cmsgpack_get_array_size(results_item);
        printf("Found %d matches:\n", size);
        int i;
        for (i = 0; i < size; i++) {
          cmsgpack *match = cmsgpack_get_array_item(results_item, i);
          cmsgpack *id_item = cmsgpack_get_map_item(match, "id");
          cmsgpack *score_item = cmsgpack_get_map_item(match, "score");
          if (id_item && score_item) {
            printf("  %d. ID: %s, Score: %.6f", i + 1, id_item->valuestring,
                   score_item->valuedouble);
            cmsgpack *st = cmsgpack_get_map_item(match, "start_time");
            cmsgpack *et = cmsgpack_get_map_item(match, "end_time");
            cmsgpack *so = cmsgpack_get_map_item(match, "start_offset");
            cmsgpack *eo = cmsgpack_get_map_item(match, "end_offset");
            cmsgpack *sl = cmsgpack_get_map_item(match, "start_line");
            cmsgpack *sc = cmsgpack_get_map_item(match, "start_col");
            cmsgpack *el = cmsgpack_get_map_item(match, "end_line");
            cmsgpack *ec = cmsgpack_get_map_item(match, "end_col");

            if (st && et &&
                (st->valuedouble > 0.0f || et->valuedouble > 0.0f)) {
              printf(" [Time: %.2f - %.2f s]", st->valuedouble,
                     et->valuedouble);
            } else if (sl && el && (sl->valueint > 0 || el->valueint > 0)) {
              printf(" [Lines: %d:%d - %d:%d, Offset: %d-%d]",
                     (int)sl->valueint, (int)sc->valueint, (int)el->valueint,
                     (int)ec->valueint, (int)so->valueint, (int)eo->valueint);
            } else if (so && eo && (so->valueint > 0 || eo->valueint > 0)) {
              printf(" [Offset: %d - %d]", (int)so->valueint,
                     (int)eo->valueint);
            }
            printf("\n");
          }
        }
      }

      cmsgpack *count_item = cmsgpack_get_map_item(resp, "count");
      if (count_item && count_item->type == CMSGPACK_INT) {
        printf("Dimension: %d\n",
               (int)cmsgpack_get_map_item(resp, "dimension")->valueint);
        printf("Vector count: %d\n", (int)count_item->valueint);
        printf("Max entries: %d\n",
               (int)cmsgpack_get_map_item(resp, "max_entries")->valueint);
        printf("Metric: %s\n",
               cmsgpack_get_map_item(resp, "metric")->valuestring);
      }

      cmsgpack_delete(resp);
      break;
    }
  }
  fclose(stream);
}

int main(int argc, char **argv) {
  const char *host = getenv("VUB_HOST") ? getenv("VUB_HOST") : "127.0.0.1";
  int port = getenv("VUB_PORT") ? atoi(getenv("VUB_PORT")) : 8000;
  int dimension = 128; /* Default dimension */

  if (argc < 2) {
    fprintf(stderr, "Usage: %s <command> [args]\n", argv[0]);
    fprintf(stderr, "Commands:\n");
    fprintf(stderr,
            "  status                Show database status (text protocol)\n");
    fprintf(stderr,
            "  ping                  Ping database server (text protocol)\n");
    fprintf(stderr,
            "  save                  Save database state (text protocol)\n");
    fprintf(
        stderr,
        "  shutdown              Shutdown database server (text protocol)\n");
    fprintf(stderr,
            "  delete <id>           Delete an entry by ID (text protocol)\n");
    fprintf(stderr, "  analyze_scoring_range <low> <high> Analyze segment "
                    "scores in a range (text protocol)\n");
    fprintf(stderr, "  insert <id> <text|file> Insert text or parse text "
                    "file (MsgPack protocol)\n");
    fprintf(stderr, "  query <text|file> [top_k] Query documents by similarity "
                    "(MsgPack protocol)\n");
    return 1;
  }

  int fd = connect_to_server(host, port);
  if (fd < 0) {
    fprintf(stderr, "error: could not connect to vub server at %s:%d\n", host,
            port);
    return 1;
  }

  const char *cmd = argv[1];

  if (strcmp(cmd, "status") == 0) {
    send_text_cmd(fd, "status");
  } else if (strcmp(cmd, "ping") == 0) {
    send_text_cmd(fd, "ping");
  } else if (strcmp(cmd, "save") == 0) {
    send_text_cmd(fd, "save");
  } else if (strcmp(cmd, "shutdown") == 0) {
    send_text_cmd(fd, "shutdown");
  } else if (strcmp(cmd, "delete") == 0) {
    if (argc < 3) {
      fprintf(stderr, "error: delete requires an ID\n");
      close(fd);
      return 1;
    }
    char temp_cmd[256];
    snprintf(temp_cmd, sizeof(temp_cmd), "delete %s", argv[2]);
    send_text_cmd(fd, temp_cmd);
  } else if (strcmp(cmd, "analyze_scoring_range") == 0) {
    if (argc < 4) {
      fprintf(stderr,
              "error: analyze_scoring_range requires low_idx and high_idx\n");
      close(fd);
      return 1;
    }
    char temp_cmd[256];
    snprintf(temp_cmd, sizeof(temp_cmd), "analyze_scoring_range %s %s", argv[2],
             argv[3]);
    send_text_cmd(fd, temp_cmd);
  } else if (strcmp(cmd, "get_tags_common_prefix") == 0) {
    send_text_cmd(fd, "get_tags_common_prefix");
  } else if (strcmp(cmd, "query_max_subarray") == 0) {
    if (argc < 4) {
      fprintf(stderr,
              "error: query_max_subarray requires low_idx and high_idx\n");
      close(fd);
      return 1;
    }
    char temp_cmd[256];
    snprintf(temp_cmd, sizeof(temp_cmd), "query_max_subarray %s %s", argv[2],
             argv[3]);
    send_text_cmd(fd, temp_cmd);
  } else if (strcmp(cmd, "get_tags_sequence_hash") == 0) {
    send_text_cmd(fd, "get_tags_sequence_hash");
  } else if (strcmp(cmd, "get_popular_tags") == 0) {
    char temp_cmd[256];
    if (argc >= 3) {
      snprintf(temp_cmd, sizeof(temp_cmd), "get_popular_tags %s", argv[2]);
    } else {
      snprintf(temp_cmd, sizeof(temp_cmd), "get_popular_tags");
    }
    send_text_cmd(fd, temp_cmd);
  } else if (strcmp(cmd, "insert") == 0) {
    if (argc < 4) {
      fprintf(stderr, "error: insert requires ID and text/filepath\n");
      close(fd);
      return 1;
    }

    const char *id = argv[2];
    const char *text = argv[3];

    vex_segment_t *segs = malloc(MAX_PARSED_SEGMENTS * sizeof(vex_segment_t));
    int seg_count = 0;
    if (file_exists(text)) {
      if (ends_with_code(text)) {
        seg_count = vex_parse_code(text, dimension, segs, MAX_PARSED_SEGMENTS);
      } else {
        seg_count = vex_parse_text(text, dimension, segs, MAX_PARSED_SEGMENTS);
      }
      if (seg_count <= 0) {
        fprintf(stderr, "error: failed to parse file %s (%d)\n", text,
                seg_count);
        free(segs);
        close(fd);
        return 1;
      }
    } else {
      segs[0].vector = malloc(dimension * sizeof(float));
      text_to_vector(text, segs[0].vector, dimension);
      segs[0].start_time = 0.0f;
      segs[0].end_time = 0.0f;
      segs[0].start_offset = 0;
      segs[0].end_offset = strlen(text);
      segs[0].start_line = 1;
      segs[0].start_col = 1;
      segs[0].end_line = 1;
      segs[0].end_col = strlen(text) + 1;
      seg_count = 1;
    }

    cmsgpack *req = cmsgpack_create_map();
    cmsgpack_add_string_to_map(req, "cmd", "insert");
    cmsgpack_add_string_to_map(req, "id", id);

    cmsgpack *segs_arr = cmsgpack_create_array();
    int s;
    for (s = 0; s < seg_count; s++) {
      cmsgpack *seg_map = cmsgpack_create_map();
      cmsgpack *vec_arr = cmsgpack_create_array();
      int i;
      for (i = 0; i < dimension; i++) {
        cmsgpack_add_item_to_array(vec_arr,
                                   cmsgpack_create_number(segs[s].vector[i]));
      }
      cmsgpack_add_item_to_map(seg_map, "vector", vec_arr);
      cmsgpack_add_number_to_map(seg_map, "start_time", segs[s].start_time);
      cmsgpack_add_number_to_map(seg_map, "end_time", segs[s].end_time);
      cmsgpack_add_number_to_map(seg_map, "start_offset", segs[s].start_offset);
      cmsgpack_add_number_to_map(seg_map, "end_offset", segs[s].end_offset);
      cmsgpack_add_number_to_map(seg_map, "start_line", segs[s].start_line);
      cmsgpack_add_number_to_map(seg_map, "start_col", segs[s].start_col);
      cmsgpack_add_number_to_map(seg_map, "end_line", segs[s].end_line);
      cmsgpack_add_number_to_map(seg_map, "end_col", segs[s].end_col);
      cmsgpack_add_item_to_array(segs_arr, seg_map);
    }
    cmsgpack_add_item_to_map(req, "segments", segs_arr);

    send_msgpack_cmd(fd, req);
    cmsgpack_delete(req);

    for (s = 0; s < seg_count; s++) {
      free(segs[s].vector);
    }
    free(segs);
  } else if (strcmp(cmd, "query") == 0) {
    if (argc < 3) {
      fprintf(stderr, "error: query requires text/filepath\n");
      close(fd);
      return 1;
    }

    const char *text = argv[2];
    int top_k = (argc >= 4) ? atoi(argv[3]) : 5;

    vex_segment_t *query_segs = malloc(10 * sizeof(vex_segment_t));
    float *vector = malloc(dimension * sizeof(float));
    if (file_exists(text)) {
      int ret;
      if (ends_with_code(text)) {
        ret = vex_parse_code(text, dimension, query_segs, 10);
      } else {
        ret = vex_parse_text(text, dimension, query_segs, 10);
      }
      if (ret <= 0) {
        fprintf(stderr, "error: failed to parse file %s (%d)\n", text, ret);
        free(vector);
        free(query_segs);
        close(fd);
        return 1;
      }
      memcpy(vector, query_segs[0].vector, dimension * sizeof(float));
      int s;
      for (s = 0; s < ret; s++) {
        free(query_segs[s].vector);
      }
    } else {
      text_to_vector(text, vector, dimension);
    }
    free(query_segs);

    cmsgpack *req = cmsgpack_create_map();
    cmsgpack_add_string_to_map(req, "cmd", "query");
    cmsgpack_add_number_to_map(req, "top_k", top_k);

    cmsgpack *vec_arr = cmsgpack_create_array();
    int i;
    for (i = 0; i < dimension; i++) {
      cmsgpack_add_item_to_array(vec_arr, cmsgpack_create_number(vector[i]));
    }
    cmsgpack_add_item_to_map(req, "vector", vec_arr);

    send_msgpack_cmd(fd, req);
    cmsgpack_delete(req);
    free(vector);
  } else {
    fprintf(stderr, "error: unknown command '%s'\n", cmd);
    close(fd);
    return 1;
  }

  return 0;
}
