#ifndef PYMIZU_TEST_HOOKS_H
#define PYMIZU_TEST_HOOKS_H

#ifdef MIZU_TEST_HOOKS

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include "pymizu_assert.h"

void pymizu_test_arm(const char *site);
int pymizu_test_alloc_fail(const char *site);
void pymizu_test_record(const char *site);
void pymizu_test_short_rewrite(size_t *total);
void pymizu_test_stage_bytes_size(size_t *n);
void pymizu_test_stage_bytes_done(int failed);
void pymizu_test_frame_i32_limit(size_t *limit);
void pymizu_test_view_protect_begin(void);
void pymizu_test_view_protect_end(void);
void pymizu_test_pv_gate(void);
void pymizu_test_recv_gate(void);
void pymizu_test_codec_fill_begin(void);
int pymizu_test_codec_walk_decline(void);
void pymizu_test_codec_fill_end(uint8_t *dst, uint64_t *n);
void pymizu_test_r_attrs_arm(void);
void pymizu_test_r_attrs_observe(PyObject *obj);
PyObject *pymizu_test_r_attrs_finish(void);

PyObject *pymizu_test_fail(PyObject *module, PyObject *arg);
PyObject *pymizu_test_fail_hits(PyObject *module, PyObject *arg);
PyObject *pymizu_test_pv_release(PyObject *module, PyObject *arg);
PyObject *pymizu_test_r_attrs_early(PyObject *module, PyObject *arg);
PyObject *pymizu_test_assert_no_eval(PyObject *module, PyObject *arg);
PyObject *pymizu_test_assert_fail(PyObject *module, PyObject *arg);

#endif
#endif
