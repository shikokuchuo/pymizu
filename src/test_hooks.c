/* Deterministic fault injection, compiled only into MIZU_TEST_HOOKS builds. */

#include "test_hooks.h"

#include <stdatomic.h>
#include <string.h>

static const char *const sites[] = {
  "task-wrapper", "result-tuple", "frame-cols", "short-rewrite",
  "codec-walk-decline", "codec-short-fill", "channel-abandon", "pool-abandon",
  "stage-bytes-spill", "stage-alignment", "frame-i32-limit",
  "frame-i32-cumulative", "pv-stage-gate",
  "pv-unregister-defer", "pv-last-hit-destroy", "pv-match-cols",
  "pv-hits-release", "recv-avail", "view-protect", "region-write"
};
extern int mizu_stage_bytes_test_fail;
extern int (*mizu_view_protect_test_hook)(void *, size_t);
static int armed = -1;
static unsigned hits[sizeof(sites) / sizeof(sites[0])];
static int codec_fill_active;
static atomic_int pv_gate;
static int observe_r_attrs;
static int frame_i32_remaining;
static PyObject *observed_r_attrs;

#ifdef MIZU_DEBUG
static unsigned assert_evaluations;
static int assert_probe(void) {
  assert_evaluations++;
  return 1;
}
#endif

static int site_id(PyObject *arg) {
  const char *site = PyUnicode_AsUTF8(arg);
  if (site == NULL) return -2;
  for (size_t i = 0; i < sizeof(sites) / sizeof(sites[0]); i++)
    if (strcmp(site, sites[i]) == 0) return (int) i;
  PyErr_SetString(PyExc_ValueError, "unknown pymizu test failure site");
  return -2;
}

static int site_id_c(const char *site) {
  for (size_t i = 0; i < sizeof(sites) / sizeof(sites[0]); i++)
    if (strcmp(site, sites[i]) == 0) return (int) i;
  return -1;
}

void pymizu_test_arm(const char *site) {
  armed = site_id_c(site);
  frame_i32_remaining = 2;
  if (armed == site_id_c("stage-bytes-spill")) mizu_stage_bytes_test_fail = 1;
}

int pymizu_test_alloc_fail(const char *site) {
  const int id = site_id_c(site);
  if (id < 0 || armed != id) return 0;
  armed = -1;
  hits[id]++;
  PyErr_NoMemory();
  return 1;
}

void pymizu_test_record(const char *site) {
  const int id = site_id_c(site);
  if (id >= 0) hits[id]++;
}

void pymizu_test_codec_fill_begin(void) {
  codec_fill_active = 1;
}

int pymizu_test_codec_walk_decline(void) {
  const int id = site_id_c("codec-walk-decline");
  if (!codec_fill_active || armed != id) return 0;
  armed = -1;
  hits[id]++;
  return 1;
}

void pymizu_test_codec_fill_end(uint8_t *dst, uint64_t *n) {
  codec_fill_active = 0;
  const int id = site_id_c("codec-short-fill");
  if (armed != id) return;
  armed = -1;
  hits[id]++;
  if (*n > 0) {
    dst[*n - 1] = 0xA5;
    (*n)--;
  }
}

void pymizu_test_short_rewrite(size_t *total) {
  const int id = site_id_c("short-rewrite");
  if (armed != id) return;
  armed = -1;
  hits[id]++;
  if (*total > 0) (*total)--;
}

void pymizu_test_stage_bytes_size(size_t *n) {
  const int id = site_id_c("stage-alignment");
  if (armed != id) return;
  armed = -1;
  hits[id]++;
  *n = SIZE_MAX;
}

void pymizu_test_frame_i32_limit(size_t *limit) {
  const int id = site_id_c("frame-i32-limit");
  if (armed == id) {
    armed = -1;
    hits[id]++;
    *limit = 3;
    return;
  }
  const int cumulative = site_id_c("frame-i32-cumulative");
  if (armed != cumulative) return;
  if (frame_i32_remaining == 2) hits[cumulative]++;
  *limit = 3;
  if (--frame_i32_remaining == 0) armed = -1;
}

void pymizu_test_stage_bytes_done(int failed) {
  if (!mizu_stage_bytes_test_fail) return;
  mizu_stage_bytes_test_fail = 0;
  const int id = site_id_c("stage-bytes-spill");
  if (armed != id) return;
  armed = -1;
  if (failed) hits[id]++;
}

static int view_protect_fail(void *addr, size_t size) {
  (void) addr;
  (void) size;
  mizu_view_protect_test_hook = NULL;
  return -1;
}

void pymizu_test_view_protect_begin(void) {
  const int id = site_id_c("view-protect");
  if (armed != id) return;
  armed = -1;
  hits[id]++;
  mizu_view_protect_test_hook = view_protect_fail;
}

void pymizu_test_view_protect_end(void) {
  mizu_view_protect_test_hook = NULL;
}

void pymizu_test_pv_gate(void) {
  const int id = site_id_c("pv-stage-gate");
  if (armed != id) return;
  armed = -1;
  hits[id]++;
  atomic_store_explicit(&pv_gate, 1, memory_order_release);
  PyThreadState *save = PyEval_SaveThread();
  while (atomic_load_explicit(&pv_gate, memory_order_acquire)) {}
  PyEval_RestoreThread(save);
}

void pymizu_test_recv_gate(void) {
  const int id = site_id_c("recv-avail");
  if (armed != id) return;
  armed = -1;
  hits[id]++;
  atomic_store_explicit(&pv_gate, 1, memory_order_release);
  PyThreadState *save = PyEval_SaveThread();
  while (atomic_load_explicit(&pv_gate, memory_order_acquire)) {}
  PyEval_RestoreThread(save);
}

PyObject *pymizu_test_pv_release(PyObject *Py_UNUSED(module),
                                 PyObject *Py_UNUSED(arg)) {
  atomic_store_explicit(&pv_gate, 0, memory_order_release);
  Py_RETURN_NONE;
}

void pymizu_test_r_attrs_arm(void) {
  Py_XDECREF(observed_r_attrs);
  observed_r_attrs = NULL;
  observe_r_attrs = 1;
}

void pymizu_test_r_attrs_observe(PyObject *obj) {
  if (!observe_r_attrs || obj == NULL) return;
  observe_r_attrs = 0;
  Py_INCREF(obj);
  observed_r_attrs = obj;
}

PyObject *pymizu_test_r_attrs_finish(void) {
  if (observed_r_attrs == NULL) Py_RETURN_NONE;
  const Py_ssize_t refs = Py_REFCNT(observed_r_attrs);
  Py_DECREF(observed_r_attrs);
  observed_r_attrs = NULL;
  observe_r_attrs = 0;
  return PyLong_FromSsize_t(refs);
}

PyObject *pymizu_test_fail(PyObject *Py_UNUSED(module), PyObject *arg) {
  const int id = site_id(arg);
  if (id < 0) return NULL;
  pymizu_test_arm(sites[id]);
  Py_RETURN_NONE;
}

PyObject *pymizu_test_fail_hits(PyObject *Py_UNUSED(module), PyObject *arg) {
  const int id = site_id(arg);
  if (id < 0) return NULL;
  return PyLong_FromUnsignedLong(hits[id]);
}

PyObject *pymizu_test_assert_no_eval(PyObject *Py_UNUSED(module),
                                     PyObject *Py_UNUSED(arg)) {
#ifdef MIZU_DEBUG
  assert_evaluations = 0;
  PYMIZU_ASSERT(assert_probe());
  return PyLong_FromUnsignedLong(assert_evaluations);
#else
  PYMIZU_ASSERT(assert_probe());
  return PyLong_FromUnsignedLong(0);
#endif
}

PyObject *pymizu_test_assert_fail(PyObject *Py_UNUSED(module),
                                  PyObject *Py_UNUSED(arg)) {
  PYMIZU_ASSERT(0 && "debug assertion coverage");
  Py_RETURN_NONE;
}
