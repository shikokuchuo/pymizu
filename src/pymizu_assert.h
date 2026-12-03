#ifndef PYMIZU_ASSERT_H
#define PYMIZU_ASSERT_H

#ifdef MIZU_DEBUG
#include <stdio.h>
#include <stdlib.h>

#if defined(__GNUC__) || defined(__clang__)
__attribute__((cold, noinline, unused))
#endif
static void pymizu_assert_fail(const char *expr, const char *file, int line) {
  (void) fprintf(stderr, "%s:%d: assertion failed: %s\n", file, line, expr);
  abort();
}

#define PYMIZU_ASSERT(cond) \
  do { \
    if (!(cond)) pymizu_assert_fail(#cond, __FILE__, __LINE__); \
  } while (0)
#else
#define PYMIZU_ASSERT(cond) ((void) 0)
#endif

#endif
