#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <sys/signalfd.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/un.h>
#include <unistd.h>

#include "../deps/cmsgpack/cmsgpack.h"
#include "../deps/inih/ini.h"
#include "../deps/picoev/picoev.h"
#include "vub_engine.h"

#define BACKLOG 512
#define MAX_FDS 8192
#define TIMEOUT_SECS 10
#define MAX_REQUEST_BYTES (1024 * 1024)
#define MAX_QUERY_RESULTS 10000

typedef struct {
  int used;
  int alloc;
  char *buf;
} iobuf_t;

typedef struct {
  int fd;
  iobuf_t in;
  FILE *stream;
  vub_ctx_t *sdb;
} client_ctx_t;

typedef struct {
  int id;
  pthread_t thread_id;
  picoev_loop *loop;
  int socket_fd;
  int done;
  int r_pipefd[2];
  vub_ctx_t *sdb;
} worker_ctx_t;

typedef struct {
  int dimension;
  int max_entries;
  vub_metric_t metric;
  char *storage_file;
  char *bind_address;
  int port;
  char *socket_file;
  int thread_count;
  int hnsw_m;
  int hnsw_ef_construction;
  int hnsw_ef_search;
  int hnsw_delta_limit;
  int invalid;
} server_config_t;

/* Signal flag to stop the server */
static int server_done = 0;

static int server_is_done(void) {
  return __atomic_load_n(&server_done, __ATOMIC_ACQUIRE);
}

static void mark_server_done(void) {
  __atomic_store_n(&server_done, 1, __ATOMIC_RELEASE);
}

static int worker_is_done(worker_ctx_t *worker) {
  return __atomic_load_n(&worker->done, __ATOMIC_ACQUIRE);
}

static void mark_worker_done(worker_ctx_t *worker) {
  __atomic_store_n(&worker->done, 1, __ATOMIC_RELEASE);
}

static int setup_sock(int fd) {
  int flags = fcntl(fd, F_GETFL, 0);
  if (flags == -1 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) == -1) {
    return -1;
  }
  return 0;
}

static void close_conn(picoev_loop *loop, client_ctx_t *client) {
  picoev_del(loop, client->fd);

  if (client->in.alloc > 0) {
    free(client->in.buf);
  }
  if (client->stream) {
    fclose(client->stream);
  } else {
    close(client->fd);
  }
  free(client);
}

static float get_as_float(cmsgpack *item) {
  if (!item)
    return 0.0f;
  if (item->type == CMSGPACK_FLOAT) {
    return (float)item->valuedouble;
  } else if (item->type == CMSGPACK_INT) {
    return (float)item->valueint;
  }
  return 0.0f;
}

static int bounded_top_k(long long requested, int fallback) {
  if (requested <= 0) {
    return fallback;
  }
  if (requested > MAX_QUERY_RESULTS) {
    return MAX_QUERY_RESULTS;
  }
  return (int)requested;
}

static int parse_config_int(const char *value, int *out) {
  char *end = NULL;
  errno = 0;
  long parsed = strtol(value, &end, 10);
  if (!value[0] || !end || *end != '\0' || errno == ERANGE ||
      parsed < INT_MIN || parsed > INT_MAX) {
    return 0;
  }
  *out = (int)parsed;
  return 1;
}

/* Parse a float vector from a comma-separated text string */
static int parse_text_vector(const char *str, float *vector, int expected_dim) {
  if (!str || !vector || expected_dim <= 0) {
    return -1;
  }
  int count = 0;
  char *copy = strdup(str);
  if (!copy) {
    return -1;
  }
  char *token = strtok(copy, ",");
  while (token) {
    if (count >= expected_dim) {
      free(copy);
      return expected_dim + 1;
    }
    char *end = NULL;
    errno = 0;
    float value = strtof(token, &end);
    while (end && (*end == ' ' || *end == '\t')) {
      end++;
    }
    if (end == token || !end || *end != '\0' || errno == ERANGE ||
        !isfinite(value)) {
      free(copy);
      return -1;
    }
    vector[count++] = value;
    token = strtok(NULL, ",");
  }
  free(copy);
  return count;
}

/* Process a text-based request */
static void handle_text_command(client_ctx_t *client, char *cmd_line) {
  char *cmd = strtok(cmd_line, " \t\r\n");
  if (!cmd)
    return;

  if (strcmp(cmd, "status") == 0) {
    int count = vub_count(client->sdb);
    vub_metric_t metric = vub_metric(client->sdb);
    fprintf(client->stream, "status: ok\n");
    fprintf(client->stream, "dimension: %d\n", client->sdb->dimension);
    fprintf(client->stream, "count: %d\n", count);
    fprintf(client->stream, "max_entries: %d\n", client->sdb->max_entries);
    fprintf(
        client->stream, "metric: %s\n",
        metric == VUB_METRIC_COSINE
            ? "cosine"
            : (metric == VUB_METRIC_EUCLIDEAN ? "euclidean" : "dot_product"));
    fflush(client->stream);
  } else if (strcmp(cmd, "ping") == 0) {
    fprintf(client->stream, "pong\n");
    fflush(client->stream);
  } else if (strcmp(cmd, "insert") == 0) {
    char *id = strtok(NULL, " \t\r\n");
    char *vec_str = strtok(NULL, " \t\r\n");
    if (!id || !vec_str) {
      fprintf(client->stream, "error: missing id or vector\n");
      fflush(client->stream);
      return;
    }

    float *vec = malloc(client->sdb->dimension * sizeof(float));
    if (!vec) {
      fprintf(client->stream, "error: out of memory\n");
      fflush(client->stream);
      return;
    }

    int parsed = parse_text_vector(vec_str, vec, client->sdb->dimension);
    if (parsed != client->sdb->dimension) {
      fprintf(client->stream,
              "error: vector dimension mismatch (got %d, expected %d)\n",
              parsed, client->sdb->dimension);
      fflush(client->stream);
      free(vec);
      return;
    }

    vub_segment_t seg = {0};
    seg.vector = vec;
    int ret = vub_insert_segments(client->sdb, id, &seg, 1, NULL, 0);
    free(vec);

    if (ret >= 0) {
      fprintf(client->stream, "ok: %s\n", ret == 1 ? "updated" : "inserted");
    } else {
      fprintf(client->stream, "error: insert failed (%d)\n", ret);
    }
    fflush(client->stream);
  } else if (strcmp(cmd, "delete") == 0) {
    char *id = strtok(NULL, " \t\r\n");
    if (!id) {
      fprintf(client->stream, "error: missing id\n");
      fflush(client->stream);
      return;
    }

    int ret = vub_delete(client->sdb, id);
    if (ret == 0) {
      fprintf(client->stream, "ok: deleted\n");
    } else {
      fprintf(client->stream, "error: id not found\n");
    }
    fflush(client->stream);
  } else if (strcmp(cmd, "query") == 0) {
    char *vec_str = strtok(NULL, " \t\r\n");
    char *top_k_str = strtok(NULL, " \t\r\n");
    if (!vec_str) {
      fprintf(client->stream, "error: missing vector\n");
      fflush(client->stream);
      return;
    }

    int parsed_top_k = 5;
    if (top_k_str && !parse_config_int(top_k_str, &parsed_top_k)) {
      fprintf(client->stream, "error: invalid top_k\n");
      fflush(client->stream);
      return;
    }
    int top_k = bounded_top_k(parsed_top_k, 5);

    float *vec = malloc(client->sdb->dimension * sizeof(float));
    if (!vec) {
      fprintf(client->stream, "error: out of memory\n");
      fflush(client->stream);
      return;
    }

    int parsed = parse_text_vector(vec_str, vec, client->sdb->dimension);
    if (parsed != client->sdb->dimension) {
      fprintf(client->stream,
              "error: vector dimension mismatch (got %d, expected %d)\n",
              parsed, client->sdb->dimension);
      fflush(client->stream);
      free(vec);
      return;
    }

    vub_query_result_t *results = calloc(top_k, sizeof(vub_query_result_t));
    if (!results) {
      fprintf(client->stream, "error: out of memory\n");
      fflush(client->stream);
      free(vec);
      return;
    }

    int count = vub_query(client->sdb, vec, NULL, top_k, results);
    free(vec);

    if (count < 0) {
      fprintf(client->stream, "error: query failed\n");
    } else {
      fprintf(client->stream, "results: %d\n", count);
      int i;
      for (i = 0; i < count; i++) {
        fprintf(client->stream,
                "%s %.6f [time:%.2f-%.2f offset:%d-%d line:%d:%d-%d:%d]\n",
                results[i].id, results[i].score, results[i].start_time,
                results[i].end_time, results[i].start_offset,
                results[i].end_offset, results[i].start_line,
                results[i].start_col, results[i].end_line, results[i].end_col);
        vub_query_result_free(&results[i]);
      }
    }
    free(results);
    fflush(client->stream);
  } else if (strcmp(cmd, "save") == 0) {
    urcu_read_lock(&client->sdb->rcu);
    char *path = client->sdb->storage_file;
    urcu_read_unlock(&client->sdb->rcu);

    if (!path) {
      fprintf(client->stream, "error: no storage file configured\n");
    } else {
      int ret = vub_save(client->sdb, path);
      if (ret == 0) {
        fprintf(client->stream, "ok: saved to %s\n", path);
      } else {
        fprintf(client->stream, "error: save failed (%d)\n", ret);
      }
    }
    fflush(client->stream);
  } else if (strcmp(cmd, "compact") == 0) {
    int ret = vub_compact_index(client->sdb);
    if (ret == 0) {
      fprintf(client->stream, "ok: index compacted\n");
    } else {
      fprintf(client->stream, "error: compaction failed (%d)\n", ret);
    }
    fflush(client->stream);
  } else if (strcmp(cmd, "begin_bulk") == 0) {
    int ret = vub_begin_bulk_load(client->sdb);
    fprintf(client->stream, ret == 0 ? "ok: bulk load started\n"
                                     : "error: bulk load already active\n");
    fflush(client->stream);
  } else if (strcmp(cmd, "end_bulk") == 0) {
    int ret = vub_end_bulk_load(client->sdb);
    fprintf(client->stream, ret == 0 ? "ok: bulk load published\n"
                                     : "error: bulk publication failed\n");
    fflush(client->stream);
  } else if (strcmp(cmd, "analyze_scoring_range") == 0) {
    char *low_str = strtok(NULL, " \t\r\n");
    char *high_str = strtok(NULL, " \t\r\n");
    if (!low_str || !high_str) {
      fprintf(client->stream, "error: missing index parameters\n");
    } else {
      int low_idx = atoi(low_str);
      int high_idx = atoi(high_str);
      vub_scoring_stats_t stats;
      int ret =
          vub_analyze_scoring_range(client->sdb, low_idx, high_idx, &stats);
      if (ret == 0) {
        fprintf(client->stream, "ok: sum=%.6f average=%.6f min=%.6f\n",
                stats.sum, stats.average, stats.min);
      } else {
        fprintf(client->stream, "error: analyze failed (%d)\n", ret);
      }
    }
    fflush(client->stream);
  } else if (strcmp(cmd, "get_tags_common_prefix") == 0) {
    char prefix[256];
    size_t len =
        vub_get_tags_common_prefix(client->sdb, prefix, sizeof(prefix));
    fprintf(client->stream, "ok: prefix=%s len=%zu\n", prefix, len);
    fflush(client->stream);
  } else if (strcmp(cmd, "query_max_subarray") == 0) {
    char *low_str = strtok(NULL, " \t\r\n");
    char *high_str = strtok(NULL, " \t\r\n");
    if (!low_str || !high_str) {
      fprintf(client->stream, "error: missing index parameters\n");
    } else {
      int low_idx = atoi(low_str);
      int high_idx = atoi(high_str);
      double val = vub_query_max_subarray(client->sdb, low_idx, high_idx);
      fprintf(client->stream, "ok: max_sum=%.6f\n", val);
    }
    fflush(client->stream);
  } else if (strcmp(cmd, "get_tags_sequence_hash") == 0) {
    uint64_t hash = vub_get_tags_sequence_hash(client->sdb);
    fprintf(client->stream, "ok: hash=%llu\n", (unsigned long long)hash);
    fflush(client->stream);
  } else if (strcmp(cmd, "get_popular_tags") == 0) {
    char *max_k_str = strtok(NULL, " \t\r\n");
    int max_k = max_k_str ? atoi(max_k_str) : 10;
    if (max_k <= 0) {
      max_k = 10;
    }
    char tags[32][160];
    uint32_t counts[32];
    if (max_k > 32) {
      max_k = 32;
    }
    int pop_count = vub_get_popular_tags(client->sdb, tags, counts, max_k);
    fprintf(client->stream, "ok: count=%d\n", pop_count);
    int i;
    for (i = 0; i < pop_count; i++) {
      fprintf(client->stream, "tag: %s count: %u\n", tags[i], counts[i]);
    }
    fflush(client->stream);
  } else if (strcmp(cmd, "shutdown") == 0) {
    fprintf(client->stream, "ok: shutting down server\n");
    fflush(client->stream);
    kill(getpid(), SIGTERM);
  } else {
    fprintf(client->stream, "error: unknown command '%s'\n", cmd);
    fflush(client->stream);
  }
}

/* Process a MsgPack-based request */
static void handle_msgpack_command(client_ctx_t *client, cmsgpack *req) {
  cmsgpack *cmd_item = cmsgpack_get_map_item(req, "cmd");
  if (!cmd_item || cmd_item->type != CMSGPACK_STRING) {
    cmsgpack *resp = cmsgpack_create_map();
    cmsgpack_add_string_to_map(resp, "status", "error");
    cmsgpack_add_string_to_map(resp, "message", "missing or invalid cmd key");
    cmsgpack_encode(resp, client->stream);
    fflush(client->stream);
    cmsgpack_delete(resp);
    return;
  }

  const char *cmd = cmd_item->valuestring;
  cmsgpack *resp = cmsgpack_create_map();

  if (strcmp(cmd, "status") == 0) {
    int count = vub_count(client->sdb);
    vub_metric_t metric = vub_metric(client->sdb);
    cmsgpack_add_string_to_map(resp, "status", "ok");
    cmsgpack_add_number_to_map(resp, "dimension", client->sdb->dimension);
    cmsgpack_add_number_to_map(resp, "count", count);
    cmsgpack_add_number_to_map(resp, "max_entries", client->sdb->max_entries);
    cmsgpack_add_string_to_map(
        resp, "metric",
        metric == VUB_METRIC_COSINE
            ? "cosine"
            : (metric == VUB_METRIC_EUCLIDEAN ? "euclidean" : "dot_product"));
  } else if (strcmp(cmd, "insert") == 0) {
    cmsgpack *id_item = cmsgpack_get_map_item(req, "id");
    cmsgpack *vec_item = cmsgpack_get_map_item(req, "vector");
    cmsgpack *segs_item = cmsgpack_get_map_item(req, "segments");
    cmsgpack *events_item = cmsgpack_get_map_item(req, "events");
    cmsgpack *meta_item = cmsgpack_get_map_item(req, "metadata");

    uint8_t *metadata_bytes = NULL;
    int metadata_bytes_size = 0;
    if (meta_item) {
      char *buf = NULL;
      size_t size = 0;
      FILE *mem_file = open_memstream(&buf, &size);
      if (mem_file) {
        cmsgpack_encode(meta_item, mem_file);
        fclose(mem_file);
        metadata_bytes = (uint8_t *)buf;
        metadata_bytes_size = (int)size;
      }
    }

    if (!id_item || id_item->type != CMSGPACK_STRING) {
      cmsgpack_add_string_to_map(resp, "status", "error");
      cmsgpack_add_string_to_map(resp, "message", "missing id");
    } else if (events_item && events_item->type == CMSGPACK_ARRAY) {
      int event_count = cmsgpack_get_array_size(events_item);
      vub_seq_event_t *events = calloc(event_count, sizeof(vub_seq_event_t));
      int success = event_count > 0 && events != NULL;
      int e;
      for (e = 0; e < event_count; e++) {
        cmsgpack *ev_map = cmsgpack_get_array_item(events_item, e);
        cmsgpack *h_item = cmsgpack_get_map_item(ev_map, "feature_hash");
        cmsgpack *t_item = cmsgpack_get_map_item(ev_map, "timestamp");
        if (!h_item || h_item->type != CMSGPACK_INT || !t_item) {
          success = 0;
          break;
        }
        events[e].feature_hash = (uint32_t)h_item->valueint;
        events[e].timestamp = get_as_float(t_item);
      }

      if (!success) {
        cmsgpack_add_string_to_map(resp, "status", "error");
        cmsgpack_add_string_to_map(resp, "message", "invalid events array");
        free(events);
      } else {
        int ret = vub_insert_sequence(client->sdb, id_item->valuestring, events,
                                      event_count);
        free(events);

        if (ret >= 0) {
          cmsgpack_add_string_to_map(resp, "status", "ok");
          cmsgpack_add_string_to_map(resp, "action",
                                     ret == 1 ? "updated_sequence"
                                              : "inserted_sequence");
        } else {
          cmsgpack_add_string_to_map(resp, "status", "error");
          cmsgpack_add_string_to_map(resp, "message", "insert sequence failed");
        }
      }
    } else if (segs_item && segs_item->type == CMSGPACK_ARRAY) {
      int seg_count = cmsgpack_get_array_size(segs_item);
      vub_segment_t *segs = calloc(seg_count, sizeof(vub_segment_t));
      int success = seg_count > 0 && segs != NULL;
      int s;
      for (s = 0; s < seg_count; s++) {
        cmsgpack *seg_map = cmsgpack_get_array_item(segs_item, s);
        cmsgpack *v_item = cmsgpack_get_map_item(seg_map, "vector");
        if (!v_item || v_item->type != CMSGPACK_ARRAY ||
            cmsgpack_get_array_size(v_item) != client->sdb->dimension) {
          success = 0;
          break;
        }
        int vec_size = client->sdb->dimension;
        segs[s].vector = malloc(vec_size * sizeof(float));
        if (!segs[s].vector) {
          success = 0;
          break;
        }
        cmsgpack *el = v_item->child;
        int i = 0;
        while (el && i < vec_size) {
          segs[s].vector[i++] = get_as_float(el);
          el = el->next;
        }

        cmsgpack *item;
        if ((item = cmsgpack_get_map_item(seg_map, "start_time")))
          segs[s].start_time = get_as_float(item);
        if ((item = cmsgpack_get_map_item(seg_map, "end_time")))
          segs[s].end_time = get_as_float(item);
        if ((item = cmsgpack_get_map_item(seg_map, "start_offset")) &&
            item->type == CMSGPACK_INT)
          segs[s].start_offset = (int)item->valueint;
        if ((item = cmsgpack_get_map_item(seg_map, "end_offset")) &&
            item->type == CMSGPACK_INT)
          segs[s].end_offset = (int)item->valueint;
        if ((item = cmsgpack_get_map_item(seg_map, "start_line")) &&
            item->type == CMSGPACK_INT)
          segs[s].start_line = (int)item->valueint;
        if ((item = cmsgpack_get_map_item(seg_map, "start_col")) &&
            item->type == CMSGPACK_INT)
          segs[s].start_col = (int)item->valueint;
        if ((item = cmsgpack_get_map_item(seg_map, "end_line")) &&
            item->type == CMSGPACK_INT)
          segs[s].end_line = (int)item->valueint;
        if ((item = cmsgpack_get_map_item(seg_map, "end_col")) &&
            item->type == CMSGPACK_INT)
          segs[s].end_col = (int)item->valueint;

        segs[s].boost = 1.0f;
        segs[s].tag[0] = '\0';
        if ((item = cmsgpack_get_map_item(seg_map, "boost")))
          segs[s].boost = get_as_float(item);
        if ((item = cmsgpack_get_map_item(seg_map, "tag")) &&
            item->type == CMSGPACK_STRING) {
          strncpy(segs[s].tag, item->valuestring, sizeof(segs[s].tag) - 1);
          segs[s].tag[sizeof(segs[s].tag) - 1] = '\0';
        }
      }

      if (!success) {
        cmsgpack_add_string_to_map(resp, "status", "error");
        cmsgpack_add_string_to_map(
            resp, "message", "invalid segments array or dimension mismatch");
        for (s = 0; s < seg_count; s++) {
          if (segs[s].vector)
            free(segs[s].vector);
        }
        free(segs);
      } else {
        int ret =
            vub_insert_segments(client->sdb, id_item->valuestring, segs,
                                seg_count, metadata_bytes, metadata_bytes_size);
        for (s = 0; s < seg_count; s++) {
          free(segs[s].vector);
        }
        free(segs);

        if (ret >= 0) {
          cmsgpack_add_string_to_map(resp, "status", "ok");
          cmsgpack_add_string_to_map(resp, "action",
                                     ret == 1 ? "updated" : "inserted");
        } else {
          cmsgpack_add_string_to_map(resp, "status", "error");
          cmsgpack_add_string_to_map(resp, "message", "insert failed");
        }
      }
    } else if (vec_item && vec_item->type == CMSGPACK_ARRAY) {
      int vec_size = cmsgpack_get_array_size(vec_item);
      if (vec_size != client->sdb->dimension) {
        cmsgpack_add_string_to_map(resp, "status", "error");
        cmsgpack_add_string_to_map(resp, "message", "dimension mismatch");
      } else {
        float *vec = malloc(vec_size * sizeof(float));
        if (!vec) {
          cmsgpack_add_string_to_map(resp, "status", "error");
          cmsgpack_add_string_to_map(resp, "message", "out of memory");
        } else {
          cmsgpack *el = vec_item->child;
          int i = 0;
          while (el && i < vec_size) {
            vec[i++] = get_as_float(el);
            el = el->next;
          }

          vub_segment_t seg = {0};
          seg.vector = vec;
          int ret = vub_insert_segments(client->sdb, id_item->valuestring, &seg,
                                        1, metadata_bytes, metadata_bytes_size);
          free(vec);

          if (ret >= 0) {
            cmsgpack_add_string_to_map(resp, "status", "ok");
            cmsgpack_add_string_to_map(resp, "action",
                                       ret == 1 ? "updated" : "inserted");
          } else {
            cmsgpack_add_string_to_map(resp, "status", "error");
            cmsgpack_add_string_to_map(resp, "message", "insert/update failed");
          }
        }
      }
    } else {
      cmsgpack_add_string_to_map(resp, "status", "error");
      cmsgpack_add_string_to_map(resp, "message",
                                 "invalid id or vector/segments");
    }
    if (metadata_bytes) {
      free(metadata_bytes);
    }
  } else if (strcmp(cmd, "append") == 0) {
    cmsgpack *id_item = cmsgpack_get_map_item(req, "id");
    cmsgpack *seg_item = cmsgpack_get_map_item(req, "segment");

    if (!id_item || id_item->type != CMSGPACK_STRING || !seg_item ||
        seg_item->type != CMSGPACK_MAP) {
      cmsgpack_add_string_to_map(resp, "status", "error");
      cmsgpack_add_string_to_map(resp, "message", "missing id or segment map");
    } else {
      vub_segment_t seg;
      memset(&seg, 0, sizeof(vub_segment_t));

      cmsgpack *v_item = cmsgpack_get_map_item(seg_item, "vector");
      if (!v_item || v_item->type != CMSGPACK_ARRAY ||
          cmsgpack_get_array_size(v_item) != client->sdb->dimension) {
        cmsgpack_add_string_to_map(resp, "status", "error");
        cmsgpack_add_string_to_map(resp, "message",
                                   "invalid segment vector dimension");
      } else {
        int vec_size = client->sdb->dimension;
        seg.vector = malloc(vec_size * sizeof(float));
        if (!seg.vector) {
          cmsgpack_add_string_to_map(resp, "status", "error");
          cmsgpack_add_string_to_map(resp, "message", "out of memory");
          goto append_done;
        }
        cmsgpack *el = v_item->child;
        int i = 0;
        while (el && i < vec_size) {
          seg.vector[i++] = get_as_float(el);
          el = el->next;
        }

        cmsgpack *item;
        if ((item = cmsgpack_get_map_item(seg_item, "start_time")))
          seg.start_time = get_as_float(item);
        if ((item = cmsgpack_get_map_item(seg_item, "end_time")))
          seg.end_time = get_as_float(item);
        if ((item = cmsgpack_get_map_item(seg_item, "start_offset")) &&
            item->type == CMSGPACK_INT)
          seg.start_offset = (int)item->valueint;
        if ((item = cmsgpack_get_map_item(seg_item, "end_offset")) &&
            item->type == CMSGPACK_INT)
          seg.end_offset = (int)item->valueint;
        if ((item = cmsgpack_get_map_item(seg_item, "start_line")) &&
            item->type == CMSGPACK_INT)
          seg.start_line = (int)item->valueint;
        if ((item = cmsgpack_get_map_item(seg_item, "start_col")) &&
            item->type == CMSGPACK_INT)
          seg.start_col = (int)item->valueint;
        if ((item = cmsgpack_get_map_item(seg_item, "end_line")) &&
            item->type == CMSGPACK_INT)
          seg.end_line = (int)item->valueint;
        if ((item = cmsgpack_get_map_item(seg_item, "end_col")) &&
            item->type == CMSGPACK_INT)
          seg.end_col = (int)item->valueint;

        seg.boost = 1.0f;
        seg.tag[0] = '\0';
        if ((item = cmsgpack_get_map_item(seg_item, "boost")))
          seg.boost = get_as_float(item);
        if ((item = cmsgpack_get_map_item(seg_item, "tag")) &&
            item->type == CMSGPACK_STRING) {
          strncpy(seg.tag, item->valuestring, sizeof(seg.tag) - 1);
          seg.tag[sizeof(seg.tag) - 1] = '\0';
        }

        int ret = vub_append_segment(client->sdb, id_item->valuestring, &seg);
        free(seg.vector);

        if (ret == 0) {
          cmsgpack_add_string_to_map(resp, "status", "ok");
          cmsgpack_add_string_to_map(resp, "action", "appended");
        } else {
          cmsgpack_add_string_to_map(resp, "status", "error");
          cmsgpack_add_string_to_map(resp, "message", "append segment failed");
        }
      }
    append_done:;
    }
  } else if (strcmp(cmd, "delete") == 0) {
    cmsgpack *id_item = cmsgpack_get_map_item(req, "id");
    if (!id_item || id_item->type != CMSGPACK_STRING) {
      cmsgpack_add_string_to_map(resp, "status", "error");
      cmsgpack_add_string_to_map(resp, "message", "missing id");
    } else {
      int ret = vub_delete(client->sdb, id_item->valuestring);
      if (ret == 0) {
        cmsgpack_add_string_to_map(resp, "status", "ok");
      } else {
        cmsgpack_add_string_to_map(resp, "status", "error");
        cmsgpack_add_string_to_map(resp, "message", "not found");
      }
    }
  } else if (strcmp(cmd, "query") == 0) {
    cmsgpack *vec_item = cmsgpack_get_map_item(req, "vector");
    cmsgpack *events_item = cmsgpack_get_map_item(req, "events");
    cmsgpack *top_k_item = cmsgpack_get_map_item(req, "top_k");
    cmsgpack *bin_width_item = cmsgpack_get_map_item(req, "time_bin_width");

    if (events_item && events_item->type == CMSGPACK_ARRAY) {
      int event_count = cmsgpack_get_array_size(events_item);
      vub_seq_event_t *events = calloc(event_count, sizeof(vub_seq_event_t));
      int success = event_count > 0 && events != NULL;
      int e;
      for (e = 0; e < event_count; e++) {
        cmsgpack *ev_map = cmsgpack_get_array_item(events_item, e);
        cmsgpack *h_item = cmsgpack_get_map_item(ev_map, "feature_hash");
        cmsgpack *t_item = cmsgpack_get_map_item(ev_map, "timestamp");
        if (!h_item || h_item->type != CMSGPACK_INT || !t_item) {
          success = 0;
          break;
        }
        events[e].feature_hash = (uint32_t)h_item->valueint;
        events[e].timestamp = get_as_float(t_item);
      }

      if (!success) {
        cmsgpack_add_string_to_map(resp, "status", "error");
        cmsgpack_add_string_to_map(resp, "message", "invalid events array");
        free(events);
      } else {
        int top_k =
            bounded_top_k((top_k_item && top_k_item->type == CMSGPACK_INT)
                              ? top_k_item->valueint
                              : 5,
                          5);
        float time_bin_width =
            bin_width_item ? get_as_float(bin_width_item) : 0.05f;
        if (time_bin_width <= 0.0f)
          time_bin_width = 0.05f;

        vub_query_result_t *results = calloc(top_k, sizeof(vub_query_result_t));
        if (!results) {
          cmsgpack_add_string_to_map(resp, "status", "error");
          cmsgpack_add_string_to_map(resp, "message", "out of memory");
          free(events);
        } else {
          int count = vub_match_sequence(client->sdb, events, event_count,
                                         time_bin_width, top_k, results);
          free(events);

          if (count < 0) {
            cmsgpack_add_string_to_map(resp, "status", "error");
            cmsgpack_add_string_to_map(resp, "message",
                                       "query execution failed");
          } else {
            cmsgpack_add_string_to_map(resp, "status", "ok");
            cmsgpack *results_arr = cmsgpack_create_array();
            int i;
            for (i = 0; i < count; i++) {
              cmsgpack *match = cmsgpack_create_map();
              cmsgpack_add_string_to_map(match, "id", results[i].id);
              cmsgpack_add_number_to_map(match, "score", results[i].score);
              cmsgpack_add_number_to_map(match, "start_time",
                                         results[i].start_time);
              cmsgpack_add_number_to_map(match, "end_time",
                                         results[i].end_time);
              cmsgpack_add_number_to_map(match, "start_offset",
                                         results[i].start_offset);
              cmsgpack_add_number_to_map(match, "end_offset",
                                         results[i].end_offset);
              cmsgpack_add_number_to_map(match, "start_line",
                                         results[i].start_line);
              cmsgpack_add_number_to_map(match, "start_col",
                                         results[i].start_col);
              cmsgpack_add_number_to_map(match, "end_line",
                                         results[i].end_line);
              cmsgpack_add_number_to_map(match, "end_col", results[i].end_col);
              if (results[i].metadata && results[i].metadata_size > 0) {
                cmsgpack *meta_obj = cmsgpack_parse(results[i].metadata,
                                                    results[i].metadata_size);
                if (meta_obj) {
                  cmsgpack_add_item_to_map(match, "metadata", meta_obj);
                }
              }
              cmsgpack_add_item_to_array(results_arr, match);
              vub_query_result_free(&results[i]);
            }
            cmsgpack_add_item_to_map(resp, "results", results_arr);
          }
          free(results);
        }
      }
    } else if (!vec_item || vec_item->type != CMSGPACK_ARRAY) {
      cmsgpack_add_string_to_map(resp, "status", "error");
      cmsgpack_add_string_to_map(resp, "message",
                                 "missing vector or events array");
    } else {
      int vec_size = cmsgpack_get_array_size(vec_item);
      if (vec_size != client->sdb->dimension) {
        cmsgpack_add_string_to_map(resp, "status", "error");
        cmsgpack_add_string_to_map(resp, "message", "dimension mismatch");
      } else {
        int top_k =
            bounded_top_k((top_k_item && top_k_item->type == CMSGPACK_INT)
                              ? top_k_item->valueint
                              : 5,
                          5);

        float *vec = malloc(vec_size * sizeof(float));
        vub_query_result_t *results = calloc(top_k, sizeof(vub_query_result_t));

        if (!vec || !results) {
          free(vec);
          free(results);
          cmsgpack_add_string_to_map(resp, "status", "error");
          cmsgpack_add_string_to_map(resp, "message", "out of memory");
        } else {
          cmsgpack *el = vec_item->child;
          int i = 0;
          while (el && i < vec_size) {
            vec[i++] = get_as_float(el);
            el = el->next;
          }

          cmsgpack *filter_tag_item = cmsgpack_get_map_item(req, "filter_tag");
          const char *filter_tag =
              (filter_tag_item && filter_tag_item->type == CMSGPACK_STRING)
                  ? filter_tag_item->valuestring
                  : NULL;

          cmsgpack *strategy_item = cmsgpack_get_map_item(req, "strategy");
          const char *strategy =
              (strategy_item && strategy_item->type == CMSGPACK_STRING)
                  ? strategy_item->valuestring
                  : NULL;

          int count = 0;
          if (strategy && strcmp(strategy, "exact") == 0) {
            count =
                vub_query_exact(client->sdb, vec, filter_tag, top_k, results);
          } else if (strategy && (strcmp(strategy, "lsh") == 0 ||
                                  strcmp(strategy, "approx") == 0)) {
            cmsgpack *candidate_item =
                cmsgpack_get_map_item(req, "candidate_limit");
            int candidate_limit =
                candidate_item && candidate_item->type == CMSGPACK_INT
                    ? bounded_top_k(candidate_item->valueint, 100)
                    : 100;
            count = vub_query_approx(client->sdb, vec, filter_tag, top_k,
                                     candidate_limit, results);
          } else if (strategy && strcmp(strategy, "sliced_lsh") == 0) {
            cmsgpack *slices_item =
                cmsgpack_get_map_item(req, "min_matching_slices");
            int min_matching_slices =
                (slices_item && slices_item->type == CMSGPACK_INT)
                    ? (int)slices_item->valueint
                    : 2;
            count = vub_query_sliced_lsh(client->sdb, vec, filter_tag, top_k,
                                         min_matching_slices, results);
          } else if (strategy && strcmp(strategy, "pooled_coarse") == 0) {
            cmsgpack *pool_item = cmsgpack_get_map_item(req, "pool_factor");
            int pool_factor = (pool_item && pool_item->type == CMSGPACK_INT)
                                  ? (int)pool_item->valueint
                                  : 4;
            count = vub_query_pooled_coarse(client->sdb, vec, filter_tag, top_k,
                                            pool_factor, results);
          } else if (strategy && strcmp(strategy, "hnsw") == 0) {
            cmsgpack *ef_item = cmsgpack_get_map_item(req, "ef_search");
            if (ef_item && ef_item->type == CMSGPACK_INT) {
              int ef_search = bounded_top_k(ef_item->valueint, 64);
              count = vub_query_hnsw_ef(client->sdb, vec, filter_tag, top_k,
                                        ef_search, results);
            } else {
              count =
                  vub_query_hnsw(client->sdb, vec, filter_tag, top_k, results);
            }
          } else if (strategy && strcmp(strategy, "sq8") == 0) {
            count = vub_query_sq8(client->sdb, vec, filter_tag, top_k, results);
          } else if (strategy && strcmp(strategy, "hybrid") == 0) {
            count = vub_query_hybrid_rrf(client->sdb, vec, filter_tag, top_k,
                                         results);
          } else if (strategy && strcmp(strategy, "range") == 0) {
            cmsgpack *start_item = cmsgpack_get_map_item(req, "start_time");
            cmsgpack *end_item = cmsgpack_get_map_item(req, "end_time");
            float start_val = start_item ? get_as_float(start_item) : 0.0f;
            float end_val = end_item ? get_as_float(end_item) : 0.0f;
            count = vub_query_range(client->sdb, vec, start_val, end_val,
                                    filter_tag, top_k, results);
          } else {
            cmsgpack *recent_item = cmsgpack_get_map_item(req, "recent_first");
            cmsgpack *threshold_item =
                cmsgpack_get_map_item(req, "early_term_threshold");

            if (recent_item && recent_item->type == CMSGPACK_BOOL &&
                recent_item->valueint) {
              float threshold =
                  threshold_item ? get_as_float(threshold_item) : 0.0f;
              count = vub_query_recent(client->sdb, vec, filter_tag, top_k,
                                       threshold, results);
            } else {
              count = vub_query(client->sdb, vec, filter_tag, top_k, results);
            }
          }
          free(vec);

          if (count < 0) {
            cmsgpack_add_string_to_map(resp, "status", "error");
            cmsgpack_add_string_to_map(resp, "message",
                                       "query execution failed");
          } else {
            cmsgpack_add_string_to_map(resp, "status", "ok");
            cmsgpack *results_arr = cmsgpack_create_array();
            for (i = 0; i < count; i++) {
              cmsgpack *match = cmsgpack_create_map();
              cmsgpack_add_string_to_map(match, "id", results[i].id);
              cmsgpack_add_number_to_map(match, "score", results[i].score);
              cmsgpack_add_number_to_map(match, "start_time",
                                         results[i].start_time);
              cmsgpack_add_number_to_map(match, "end_time",
                                         results[i].end_time);
              cmsgpack_add_number_to_map(match, "start_offset",
                                         results[i].start_offset);
              cmsgpack_add_number_to_map(match, "end_offset",
                                         results[i].end_offset);
              cmsgpack_add_number_to_map(match, "start_line",
                                         results[i].start_line);
              cmsgpack_add_number_to_map(match, "start_col",
                                         results[i].start_col);
              cmsgpack_add_number_to_map(match, "end_line",
                                         results[i].end_line);
              cmsgpack_add_number_to_map(match, "end_col", results[i].end_col);
              if (results[i].metadata && results[i].metadata_size > 0) {
                cmsgpack *meta_obj = cmsgpack_parse(results[i].metadata,
                                                    results[i].metadata_size);
                if (meta_obj) {
                  cmsgpack_add_item_to_map(match, "metadata", meta_obj);
                }
              }
              cmsgpack_add_item_to_array(results_arr, match);
              vub_query_result_free(&results[i]);
            }
            cmsgpack_add_item_to_map(resp, "results", results_arr);
          }
          free(results);
        }
      }
    }
  } else if (strcmp(cmd, "save") == 0) {
    urcu_read_lock(&client->sdb->rcu);
    char *path = client->sdb->storage_file;
    urcu_read_unlock(&client->sdb->rcu);

    if (!path) {
      cmsgpack_add_string_to_map(resp, "status", "error");
      cmsgpack_add_string_to_map(resp, "message", "no storage file configured");
    } else {
      int ret = vub_save(client->sdb, path);
      if (ret == 0) {
        cmsgpack_add_string_to_map(resp, "status", "ok");
      } else {
        cmsgpack_add_string_to_map(resp, "status", "error");
        cmsgpack_add_string_to_map(resp, "message", "save failed");
      }
    }
  } else if (strcmp(cmd, "compact") == 0) {
    int ret = vub_compact_index(client->sdb);
    cmsgpack_add_string_to_map(resp, "status", ret == 0 ? "ok" : "error");
    if (ret != 0) {
      cmsgpack_add_string_to_map(resp, "message", "compaction failed");
    }
  } else if (strcmp(cmd, "begin_bulk") == 0) {
    int ret = vub_begin_bulk_load(client->sdb);
    cmsgpack_add_string_to_map(resp, "status", ret == 0 ? "ok" : "error");
    if (ret != 0) {
      cmsgpack_add_string_to_map(resp, "message", "bulk load already active");
    }
  } else if (strcmp(cmd, "end_bulk") == 0) {
    int ret = vub_end_bulk_load(client->sdb);
    cmsgpack_add_string_to_map(resp, "status", ret == 0 ? "ok" : "error");
    if (ret != 0) {
      cmsgpack_add_string_to_map(resp, "message", "bulk publication failed");
    }
  } else if (strcmp(cmd, "analyze_scoring_range") == 0) {
    cmsgpack *low_item = cmsgpack_get_map_item(req, "low_idx");
    cmsgpack *high_item = cmsgpack_get_map_item(req, "high_idx");
    if (!low_item || !high_item) {
      cmsgpack_add_string_to_map(resp, "status", "error");
      cmsgpack_add_string_to_map(resp, "message",
                                 "missing low_idx or high_idx");
    } else {
      int low_idx = (int)low_item->valueint;
      int high_idx = (int)high_item->valueint;
      vub_scoring_stats_t stats;
      int ret =
          vub_analyze_scoring_range(client->sdb, low_idx, high_idx, &stats);
      if (ret == 0) {
        cmsgpack_add_string_to_map(resp, "status", "ok");
        cmsgpack_add_number_to_map(resp, "sum", stats.sum);
        cmsgpack_add_number_to_map(resp, "average", stats.average);
        cmsgpack_add_number_to_map(resp, "min", stats.min);
      } else {
        cmsgpack_add_string_to_map(resp, "status", "error");
        cmsgpack_add_string_to_map(resp, "message", "analyze failed");
      }
    }
  } else if (strcmp(cmd, "get_tags_common_prefix") == 0) {
    char prefix[256];
    size_t len =
        vub_get_tags_common_prefix(client->sdb, prefix, sizeof(prefix));
    cmsgpack_add_string_to_map(resp, "status", "ok");
    cmsgpack_add_string_to_map(resp, "prefix", prefix);
    cmsgpack_add_number_to_map(resp, "len", len);
  } else if (strcmp(cmd, "query_max_subarray") == 0) {
    cmsgpack *low_item = cmsgpack_get_map_item(req, "low_idx");
    cmsgpack *high_item = cmsgpack_get_map_item(req, "high_idx");
    if (!low_item || !high_item) {
      cmsgpack_add_string_to_map(resp, "status", "error");
      cmsgpack_add_string_to_map(resp, "message",
                                 "missing low_idx or high_idx");
    } else {
      int low_idx = (int)low_item->valueint;
      int high_idx = (int)high_item->valueint;
      double val = vub_query_max_subarray(client->sdb, low_idx, high_idx);
      cmsgpack_add_string_to_map(resp, "status", "ok");
      cmsgpack_add_number_to_map(resp, "max_sum", val);
    }
  } else if (strcmp(cmd, "get_tags_sequence_hash") == 0) {
    uint64_t hash = vub_get_tags_sequence_hash(client->sdb);
    char hash_str[32];
    snprintf(hash_str, sizeof(hash_str), "%llu", (unsigned long long)hash);
    cmsgpack_add_string_to_map(resp, "status", "ok");
    cmsgpack_add_number_to_map(resp, "hash", (double)hash);
    cmsgpack_add_string_to_map(resp, "hash_str", hash_str);
  } else if (strcmp(cmd, "get_popular_tags") == 0) {
    cmsgpack *max_k_item = cmsgpack_get_map_item(req, "max_k");
    int max_k = max_k_item ? (int)max_k_item->valueint : 10;
    if (max_k <= 0) {
      max_k = 10;
    }
    char tags[32][160];
    uint32_t counts[32];
    if (max_k > 32) {
      max_k = 32;
    }
    int pop_count = vub_get_popular_tags(client->sdb, tags, counts, max_k);
    cmsgpack_add_string_to_map(resp, "status", "ok");
    cmsgpack *tags_arr = cmsgpack_create_array();
    int i;
    for (i = 0; i < pop_count; i++) {
      cmsgpack *item_map = cmsgpack_create_map();
      cmsgpack_add_string_to_map(item_map, "tag", tags[i]);
      cmsgpack_add_number_to_map(item_map, "count", counts[i]);
      cmsgpack_add_item_to_array(tags_arr, item_map);
    }
    cmsgpack_add_item_to_map(resp, "tags", tags_arr);
  } else if (strcmp(cmd, "shutdown") == 0) {
    cmsgpack_add_string_to_map(resp, "status", "ok");
    cmsgpack_encode(resp, client->stream);
    fflush(client->stream);
    cmsgpack_delete(resp);
    kill(getpid(), SIGTERM);
    return;
  } else {
    cmsgpack_add_string_to_map(resp, "status", "error");
    cmsgpack_add_string_to_map(resp, "message", "unknown command");
  }

  cmsgpack_encode(resp, client->stream);
  fflush(client->stream);
  cmsgpack_delete(resp);
}

/* picoev read/write callback */
static void rw_callback(picoev_loop *loop, int fd, int events, void *cb_arg) {
  client_ctx_t *client = (client_ctx_t *)cb_arg;

  if ((events & PICOEV_TIMEOUT) != 0) {
    close_conn(loop, client);
  } else if ((events & PICOEV_READ) != 0) {
    char read_buf[4096];
    picoev_set_timeout(loop, fd, TIMEOUT_SECS);

    ssize_t bytes_read = read(fd, read_buf, sizeof(read_buf));
    switch (bytes_read) {
    case 0:
      /* Connection closed by peer */
      close_conn(loop, client);
      break;
    case -1:
      if (errno == EAGAIN || errno == EWOULDBLOCK) {
        break;
      } else {
        close_conn(loop, client);
      }
      break;
    default:
      /* Expand input buffer if necessary */
      if (bytes_read > MAX_REQUEST_BYTES - client->in.used) {
        close_conn(loop, client);
        return;
      }
      while (client->in.used + bytes_read >= client->in.alloc) {
        if (client->in.alloc >= MAX_REQUEST_BYTES) {
          close_conn(loop, client);
          return;
        }
        int new_alloc = client->in.alloc * 2;
        if (new_alloc > MAX_REQUEST_BYTES) {
          new_alloc = MAX_REQUEST_BYTES;
        }
        char *new_buf = realloc(client->in.buf, (size_t)new_alloc);
        if (!new_buf) {
          close_conn(loop, client);
          return;
        }
        client->in.buf = new_buf;
        client->in.alloc = new_alloc;
      }
      memcpy(client->in.buf + client->in.used, read_buf, bytes_read);
      client->in.used += bytes_read;

      /* Loop to process multiple fully received requests in pipeline */
      while (client->in.used > 0) {
        unsigned char first_byte = (unsigned char)client->in.buf[0];

        /* Check if the message is MsgPack (map prefix range, or map16/32) */
        if ((first_byte >= 0x80 && first_byte <= 0x8f) || first_byte == 0xde ||
            first_byte == 0xdf) {
          const unsigned char *endptr = NULL;
          cmsgpack *req = cmsgpack_parse2((const unsigned char *)client->in.buf,
                                          client->in.used, &endptr);
          if (req) {
            handle_msgpack_command(client, req);
            cmsgpack_delete(req);

            size_t consumed = endptr - (const unsigned char *)client->in.buf;
            memmove(client->in.buf, client->in.buf + consumed,
                    client->in.used - consumed);
            client->in.used -= consumed;
          } else {
            /* Incomplete message, wait for more data */
            break;
          }
        } else {
          /* Treat as plain text line protocol */
          char *newline = memchr(client->in.buf, '\n', client->in.used);
          if (newline) {
            *newline = '\0';
            size_t line_len = (newline - client->in.buf) + 1;

            /* Process text command */
            handle_text_command(client, client->in.buf);

            memmove(client->in.buf, client->in.buf + line_len,
                    client->in.used - line_len);
            client->in.used -= line_len;
          } else {
            /* Incomplete line, check for buffer overflow */
            if (client->in.used >= MAX_REQUEST_BYTES) {
              close_conn(loop, client);
              return;
            }
            break;
          }
        }
      }
      break;
    }
  }
}

/* picoev accept callback */
static void accept_callback(picoev_loop *loop, int fd, int events,
                            void *cb_arg) {
  (void)events;
  int client_fd = accept(fd, NULL, NULL);
  if (client_fd != -1) {
    if (setup_sock(client_fd) != 0) {
      close(client_fd);
      return;
    }

    client_ctx_t *client = calloc(1, sizeof(client_ctx_t));
    if (!client) {
      close(client_fd);
      return;
    }
    client->fd = client_fd;
    client->in.alloc = 8192;
    client->in.buf = malloc(client->in.alloc);
    client->in.used = 0;
    client->sdb = (vub_ctx_t *)cb_arg;
    client->stream = fdopen(client_fd, "wb");

    if (!client->in.buf || !client->stream) {
      if (client->in.buf)
        free(client->in.buf);
      if (client->stream)
        fclose(client->stream);
      else
        close(client_fd);
      free(client);
      return;
    }

    picoev_add(loop, client_fd, PICOEV_READ, TIMEOUT_SECS, rw_callback, client);
  }
}

/* Worker pipe wakeup callback to gracefully stop the thread loop */
static void worker_wakeup_callback(picoev_loop *loop, int fd, int events,
                                   void *cb_arg) {
  (void)loop;
  worker_ctx_t *worker = (worker_ctx_t *)cb_arg;
  if ((events & PICOEV_READ) != 0) {
    char buf[8];
    ssize_t r = read(fd, buf, sizeof(buf));
    (void)r;
    mark_worker_done(worker);
  }
}

/* Worker thread entry function */
static void *worker_thread(void *arg) {
  worker_ctx_t *worker = (worker_ctx_t *)arg;
  printf("[Worker %d] Thread started, socket_fd=%d, pipe_read_fd=%d\n",
         worker->id, worker->socket_fd, worker->r_pipefd[0]);
  fflush(stdout);

  worker->loop = picoev_create_loop(60);
  picoev_add(worker->loop, worker->socket_fd, PICOEV_READ, 0, accept_callback,
             worker->sdb);
  picoev_add(worker->loop, worker->r_pipefd[0], PICOEV_READ, 0,
             worker_wakeup_callback, worker);

  while (!worker_is_done(worker) && !server_is_done()) {
    picoev_loop_once(worker->loop, 10);
  }

  printf("[Worker %d] Thread exiting loop (done=%d, server_done=%d)...\n",
         worker->id, worker_is_done(worker), server_is_done());
  fflush(stdout);
  picoev_destroy_loop(worker->loop);
  close(worker->r_pipefd[0]);
  pthread_exit(NULL);
  return NULL;
}

/* Global signal callback */
static void signal_callback(picoev_loop *loop, int fd, int events,
                            void *cb_arg) {
  (void)loop;
  (void)events;
  (void)cb_arg;
  struct signalfd_siginfo fdsi;
  ssize_t s = read(fd, &fdsi, sizeof(struct signalfd_siginfo));
  if (s == sizeof(struct signalfd_siginfo)) {
    if (fdsi.ssi_signo == SIGINT || fdsi.ssi_signo == SIGTERM ||
        fdsi.ssi_signo == SIGQUIT) {
      mark_server_done();
    }
  }
}

/* INI Config loader */
static int load_server_config(void *user, const char *section, const char *name,
                              const char *value) {
  (void)section;
  server_config_t *config = (server_config_t *)user;

  if (strcmp(name, "dimension") == 0) {
    config->invalid |= !parse_config_int(value, &config->dimension);
  } else if (strcmp(name, "max-entries") == 0) {
    config->invalid |= !parse_config_int(value, &config->max_entries);
  } else if (strcmp(name, "metric") == 0) {
    if (strcmp(value, "cosine") == 0) {
      config->metric = VUB_METRIC_COSINE;
    } else if (strcmp(value, "euclidean") == 0) {
      config->metric = VUB_METRIC_EUCLIDEAN;
    } else if (strcmp(value, "dot_product") == 0) {
      config->metric = VUB_METRIC_DOT_PRODUCT;
    } else {
      config->invalid = 1;
    }
  } else if (strcmp(name, "storage-file") == 0) {
    if (config->storage_file)
      free(config->storage_file);
    config->storage_file = strdup(value);
  } else if (strcmp(name, "bind-address") == 0) {
    if (config->bind_address)
      free(config->bind_address);
    config->bind_address = strdup(value);
  } else if (strcmp(name, "port") == 0) {
    config->invalid |= !parse_config_int(value, &config->port);
  } else if (strcmp(name, "socket-file") == 0) {
    if (config->socket_file)
      free(config->socket_file);
    config->socket_file = strdup(value);
  } else if (strcmp(name, "thread-count") == 0) {
    config->invalid |= !parse_config_int(value, &config->thread_count);
  } else if (strcmp(name, "hnsw-m") == 0) {
    config->invalid |= !parse_config_int(value, &config->hnsw_m);
  } else if (strcmp(name, "hnsw-ef-construction") == 0) {
    config->invalid |= !parse_config_int(value, &config->hnsw_ef_construction);
  } else if (strcmp(name, "hnsw-ef-search") == 0) {
    config->invalid |= !parse_config_int(value, &config->hnsw_ef_search);
  } else if (strcmp(name, "hnsw-delta-limit") == 0) {
    config->invalid |= !parse_config_int(value, &config->hnsw_delta_limit);
  }
  return 1;
}

/* Initialize TCP listening socket with SO_REUSEPORT option */
static int init_listen_socket(const char *bind_addr_str, int port,
                              int backlog) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd == -1) {
    return -1;
  }

  int flag = 1;
  if (setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &flag, sizeof(flag)) != 0) {
    close(fd);
    return -1;
  }

  /* Enable SO_REUSEPORT so multiple threads can bind to the same port */
  if (setsockopt(fd, SOL_SOCKET, SO_REUSEPORT, &flag, sizeof(flag)) != 0) {
    close(fd);
    return -1;
  }

  struct sockaddr_in addr = {0};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (inet_pton(AF_INET, bind_addr_str, &addr.sin_addr) != 1) {
    errno = EINVAL;
    close(fd);
    return -1;
  }

  if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0 ||
      listen(fd, backlog) != 0) {
    close(fd);
    return -1;
  }

  return fd;
}

int main(int argc, char **argv) {
  const char *config_path = "../conf/vub.ini";
  if (argc > 1) {
    config_path = argv[1];
  }

  server_config_t config = {0};
  config.dimension = 128;
  config.max_entries = 10000;
  config.metric = VUB_METRIC_COSINE;
  config.storage_file = strdup("vub_data.bin");
  config.bind_address = strdup("127.0.0.1");
  config.port = 8000;
  config.socket_file = strdup("sockets/vub.sock");
  config.thread_count = 4;
  config.hnsw_m = 16;
  config.hnsw_ef_construction = 100;
  config.hnsw_ef_search = 64;
  config.hnsw_delta_limit = 4096;

  /* Parse configuration file */
  if (ini_parse(config_path, load_server_config, &config) != 0) {
    fprintf(stderr, "warning: could not load config from %s, using defaults\n",
            config_path);
  }

  if (config.invalid || !config.storage_file || !config.bind_address ||
      !config.socket_file || config.dimension <= 0 || config.max_entries <= 0 ||
      config.port <= 0 || config.port > 65535 || config.thread_count <= 0 ||
      config.thread_count > 256 || config.hnsw_m < 2 || config.hnsw_m > 64 ||
      config.hnsw_ef_construction < config.hnsw_m ||
      config.hnsw_ef_construction > 4096 || config.hnsw_ef_search <= 0 ||
      config.hnsw_ef_search > 4096 || config.hnsw_delta_limit <= 0 ||
      config.hnsw_delta_limit > 1048576) {
    fprintf(stderr, "error: invalid server configuration\n");
    free(config.storage_file);
    free(config.bind_address);
    free(config.socket_file);
    return 1;
  }

  printf("Starting Vector Database Server...\n");
  printf(
      "Dimension: %d | Max Entries: %d | Metric: %s | Port: %d | Workers: %d\n",
      config.dimension, config.max_entries,
      config.metric == VUB_METRIC_COSINE
          ? "cosine"
          : (config.metric == VUB_METRIC_EUCLIDEAN ? "euclidean"
                                                   : "dot_product"),
      config.port, config.thread_count);

  /* Initialize database engine */
  vub_config_t engine_cfg = {.dimension = config.dimension,
                             .max_entries = config.max_entries,
                             .metric = config.metric,
                             .storage_file = config.storage_file,
                             .hnsw_m = config.hnsw_m,
                             .hnsw_ef_construction =
                                 config.hnsw_ef_construction,
                             .hnsw_ef_search = config.hnsw_ef_search,
                             .hnsw_delta_limit = config.hnsw_delta_limit};
  vub_ctx_t *sdb = vub_init(&engine_cfg);
  if (!sdb) {
    fprintf(stderr, "error: failed to initialize vub engine\n");
    return 1;
  }

  /* Try to load pre-existing database storage */
  if (vub_load(sdb, config.storage_file) == 0) {
    printf("Successfully loaded existing database with %d vectors\n",
           sdb->current_count);
  } else {
    printf("Starting with empty database\n");
  }

  /* Setup Signal Handling via signalfd */
  sigset_t mask;
  sigemptyset(&mask);
  sigaddset(&mask, SIGINT);
  sigaddset(&mask, SIGTERM);
  sigaddset(&mask, SIGQUIT);

  if (sigprocmask(SIG_BLOCK, &mask, NULL) == -1) {
    fprintf(stderr, "error: sigprocmask failed\n");
    vub_destroy(sdb);
    free(config.storage_file);
    free(config.bind_address);
    free(config.socket_file);
    return 1;
  }
  int sig_fd = signalfd(-1, &mask, 0);
  if (sig_fd == -1) {
    fprintf(stderr, "error: signalfd failed: %s\n", strerror(errno));
    vub_destroy(sdb);
    free(config.storage_file);
    free(config.bind_address);
    free(config.socket_file);
    return 1;
  }

  picoev_init(MAX_FDS);

  /* Start worker threads */
  worker_ctx_t **workers = calloc(config.thread_count, sizeof(worker_ctx_t *));
  if (!workers) {
    fprintf(stderr, "error: worker allocation failed\n");
    close(sig_fd);
    vub_destroy(sdb);
    free(config.storage_file);
    free(config.bind_address);
    free(config.socket_file);
    return 1;
  }
  int i;
  for (i = 0; i < config.thread_count; i++) {
    workers[i] = calloc(1, sizeof(worker_ctx_t));
    if (!workers[i]) {
      fprintf(stderr, "error: worker allocation failed\n");
      goto worker_start_failed;
    }
    workers[i]->socket_fd = -1;
    workers[i]->r_pipefd[0] = -1;
    workers[i]->r_pipefd[1] = -1;
    workers[i]->id = i;
    workers[i]->sdb = sdb;
    /* Each worker binds to the same port using SO_REUSEPORT */
    workers[i]->socket_fd =
        init_listen_socket(config.bind_address, config.port, BACKLOG);
    if (workers[i]->socket_fd < 0 || setup_sock(workers[i]->socket_fd) != 0) {
      fprintf(stderr, "error: could not listen on %s:%d: %s\n",
              config.bind_address, config.port, strerror(errno));
      goto worker_start_failed;
    }

    if (pipe2(workers[i]->r_pipefd, O_NONBLOCK) != 0) {
      fprintf(stderr, "error: worker pipe creation failed\n");
      goto worker_start_failed;
    }

    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) {
      fprintf(stderr, "error: worker thread attribute initialization failed\n");
      goto worker_start_failed;
    }
    if (pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_JOINABLE) != 0) {
      pthread_attr_destroy(&attr);
      fprintf(stderr, "error: worker thread attribute initialization failed\n");
      goto worker_start_failed;
    }
    if (pthread_create(&workers[i]->thread_id, &attr, worker_thread,
                       workers[i]) != 0) {
      pthread_attr_destroy(&attr);
      fprintf(stderr, "error: worker thread creation failed\n");
      goto worker_start_failed;
    }
    pthread_attr_destroy(&attr);
    printf("Spawned worker %d (thread_id=%lu)\n", i,
           (unsigned long)workers[i]->thread_id);
    fflush(stdout);
  }

  /* Set up main process event loop for signals */
  picoev_loop *loop = picoev_create_loop(60);
  picoev_add(loop, sig_fd, PICOEV_READ, 0, signal_callback, NULL);

  printf("Server is ready. Listening on %s:%d\n", config.bind_address,
         config.port);

  while (!server_is_done()) {
    picoev_loop_once(loop, 10);
  }

  printf("Shutting down workers...\n");
  fflush(stdout);
  /* Wake up and join worker threads */
  for (i = 0; i < config.thread_count; i++) {
    printf("Waking up worker %d...\n", i);
    fflush(stdout);
    ssize_t w = write(workers[i]->r_pipefd[1], "1", 1);
    (void)w;
    close(workers[i]->r_pipefd[1]);
    printf("Joining worker %d...\n", i);
    fflush(stdout);
    pthread_join(workers[i]->thread_id, NULL);
    printf("Joined worker %d successfully\n", i);
    fflush(stdout);
    close(workers[i]->socket_fd);
    free(workers[i]);
  }
  free(workers);

  /* Save database state on shutdown */
  if (config.storage_file) {
    printf("Saving database state to %s...\n", config.storage_file);
    vub_save(sdb, config.storage_file);
  }

  /* Cleanup */
  vub_destroy(sdb);
  picoev_destroy_loop(loop);
  picoev_deinit();
  close(sig_fd);

  free(config.storage_file);
  free(config.bind_address);
  free(config.socket_file);

  printf("Server stopped.\n");
  return 0;

worker_start_failed:
  if (workers[i]) {
    if (workers[i]->socket_fd >= 0)
      close(workers[i]->socket_fd);
    if (workers[i]->r_pipefd[0] >= 0)
      close(workers[i]->r_pipefd[0]);
    if (workers[i]->r_pipefd[1] >= 0)
      close(workers[i]->r_pipefd[1]);
    free(workers[i]);
  }
  while (i-- > 0) {
    mark_worker_done(workers[i]);
    (void)write(workers[i]->r_pipefd[1], "1", 1);
    close(workers[i]->r_pipefd[1]);
    pthread_join(workers[i]->thread_id, NULL);
    close(workers[i]->socket_fd);
    free(workers[i]);
  }
  free(workers);
  picoev_deinit();
  close(sig_fd);
  vub_destroy(sdb);
  free(config.storage_file);
  free(config.bind_address);
  free(config.socket_file);
  return 1;
}
