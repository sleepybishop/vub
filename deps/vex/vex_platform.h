#ifndef VEX_PLATFORM_H
#define VEX_PLATFORM_H

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <sys/stat.h>
#include <unistd.h>

static inline int64_t vex_mtime_ns(const struct stat *st) {
#ifdef __APPLE__
  const struct timespec mt = st->st_mtimespec;
#else
  const struct timespec mt = st->st_mtim;
#endif
  return (int64_t)mt.tv_sec * 1000000000LL + mt.tv_nsec;
}

static inline int vex_cloexec_pipe(int p[2]) {
#if (defined(__linux__) && defined(_GNU_SOURCE)) ||                            \
    ((defined(__FreeBSD__) || defined(__OpenBSD__) ||                          \
      defined(__DragonFly__)) &&                                               \
     defined(__BSD_VISIBLE) && __BSD_VISIBLE) ||                               \
    (defined(__NetBSD__) && defined(_NETBSD_SOURCE))
  return pipe2(p, O_CLOEXEC);
#else
  if (pipe(p) < 0) {
    return -1;
  }
  if (fcntl(p[0], F_SETFD, FD_CLOEXEC) < 0 ||
      fcntl(p[1], F_SETFD, FD_CLOEXEC) < 0) {
    int saved = errno;
    close(p[0]);
    close(p[1]);
    errno = saved;
    return -1;
  }
  return 0;
#endif
}

#endif /* VEX_PLATFORM_H */
