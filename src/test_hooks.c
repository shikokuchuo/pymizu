/* Deterministic fault injection, compiled only into MIZU_TEST_HOOKS builds. */

#include "test_hooks.h"

#include <string.h>

static const char *const sites[] = {
  "task-wrapper", "result-tuple", "frame-cols", "short-rewrite"
};
static int armed = -1;
static unsigned hits[sizeof(sites) / sizeof(sites[0])];
static int observe_r_attrs;
static PyObject *observed_r_attrs;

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
}

int pymizu_test_alloc_fail(const char *site) {
  const int id = site_id_c(site);
  if (id < 0 || armed != id) return 0;
  armed = -1;
  hits[id]++;
  PyErr_NoMemory();
  return 1;
}

void pymizu_test_short_rewrite(size_t *total) {
  const int id = site_id_c("short-rewrite");
  if (armed != id) return;
  armed = -1;
  hits[id]++;
  if (*total > 0) (*total)--;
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
