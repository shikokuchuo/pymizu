/* pymizu Pool.map staging and worker-side context. Runner tasks are
   ordinary pool tasks and this file touches
   no pool internals: the signal words arrive as an opaque capsule the
   caller created in-process. */

#include "pymap.h"

#include <limits.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#include "pyinterop.h"
#include "mizu.h"
#include "mizu_ext.h"

static PyObject *MizuErr;   /* pymizu.MizuError (incref'd at registration) */
static PyObject *MizuShmErr;

/* The map region's protocol half — the 128-byte header, the morsel-state
   words, the claim CAS, the AIMD batch sizing, reset/trim, and the lost-set
   scan — is the core's morsel module (vendor/libmizu/morsel.c, mizu_morsel_*):
   the struct is the layout. This file keeps the language-coupled half: the
   pickled descriptor, the x-section view, the batch loop's value writes,
   and the gather. */

// Map handle -------------------------------------------------------------------

/* The header is validated exactly once per mapping — at open, or authored
   at stage — and cached process-local behind the capsule, so the per-call
   primitives pay a bounds check instead of a full re-validation. The local
   copy is immune to concurrent scribbling over shm that per-call re-reads
   would re-trust. The capsule pins the context, and every buffer handed
   out over it owns the capsule independently of the Python caches. */
typedef struct mizu_pymap_s {
  mizu_shm *shm;
  mizu_morsel_hdr h;
  int owner;             /* stage side: the destructor unlinks */
  bool view_owned;
  /* Batch sizing state (map_next), process-private and never wire state,
     reset at each run's first-call CLAIM CAS. */
  mizu_morsel_sizer sizer;
} mizu_pymap;

static void pymap_free(mizu_pymap *mh) {
  if (mh->shm != NULL)
    mizu_shm_close(mh->shm, mh->owner);   /* owner: unlink + unmap + free */
  free(mh);
}

/* _map_close's tombstone: PyCapsule_SetPointer rejects NULL, so a closed
   context is marked with a sentinel address the accessors refuse. */
static int pymap_closed_marker;
#define MIZU_PYMAP_CLOSED ((void *) &pymap_closed_marker)

static void pymap_capsule_free(PyObject *caps) {
  void *p = PyCapsule_GetPointer(caps, MIZU_PY_MAP_CAPSULE);
  if (p == NULL) {
    PyErr_Clear();   /* a NULL payload is not produced, but tolerate it */
    return;
  }
  if (p != MIZU_PYMAP_CLOSED) pymap_free((mizu_pymap *) p);
}

static mizu_pymap *pymap_get(PyObject *caps) {
  mizu_pymap *mh = (mizu_pymap *) PyCapsule_GetPointer(caps, MIZU_PY_MAP_CAPSULE);
  if (mh == NULL || mh == (mizu_pymap *) MIZU_PYMAP_CLOSED) {
    /* a foreign capsule or a closed context land alike */
    PyErr_SetString(MizuErr, "pymizu: not a map context (or it is closed)");
    return NULL;
  }
  return mh;
}

/* PyArg's "K" type error, without replacing errors from a real __index__. */
static unsigned long long pymap_K(PyObject *arg, const char *fname, int pos) {
  unsigned long long out = PyLong_AsUnsignedLongLongMask(arg);
  if (out == (unsigned long long) (long long) -1 &&
      PyErr_ExceptionMatches(PyExc_TypeError) && !PyIndex_Check(arg)) {
    PyErr_Clear();
    PyErr_Format(PyExc_TypeError, "%.200s() argument %d must be int, not %.50s",
                 fname, pos, Py_TYPE(arg)->tp_name);
  }
  return out;
}

static int pymap_ordinal_check(mizu_pymap *mh, uint32_t r) {
  if (r >= mh->h.claim_n) {
    PyErr_SetString(MizuErr, "pymizu: runner ordinal out of range");
    return -1;
  }
  return 0;
}

static int pymap_ordinal(mizu_pymap *mh, PyObject *ord, uint32_t *out) {
  long r = PyLong_AsLong(ord);
  if (r == -1 && PyErr_Occurred()) return -1;
  /* a negative r wraps past claim_n and fails the same check */
  if (pymap_ordinal_check(mh, (uint32_t) r) < 0) return -1;
  *out = (uint32_t) r;
  return 0;
}

// Staging (submitter side) -------------------------------------------------------

/* The raw-x gate shared by _map_stage / _map_swap_x / _map_probe_x: an
   unstrided buffer of a supported dtype (the channel's dtype map) passes by
   identity (*row NULL); with `convert` (a spec map on R workers), a 1-D
   unstrided non-identity buffer passes as its conversion row. Returns 1
   eligible (*tag the wire tag either way), 0 not. */
static int pymap_raw_x_gate(Py_buffer *b, int convert, int *tag,
                            const cvt_row **row) {
  const cvt_row *r = b->strides == NULL && b->ndim <= 1 ?
    mizu_py_cvt_for_buffer(b->format, b->itemsize) : NULL;
  const int t = mizu_py_wire_type_of_row(r);
  if (t != 0 && mizu_type_elt_size(t) != 0) {
    *tag = t;
    *row = NULL;
    return 1;
  }
  if (convert && r != NULL) {
    *tag = r->wire;
    *row = r;
    return 1;
  }
  return 0;
}

/* The fused convert + warn both raw-x writers (stage, swap) run: returns
   0 clean, -1 with the conversion warning raised as an error. The write
   half cannot fail, so a warn-as-error never leaves a half-written
   section. */
static int pymap_convert_x(void *dst, const Py_buffer *src, uint64_t n,
                           const cvt_row *row, uint32_t lang) {
  cvt_warn warn = { 0, 0, 0 };
  mizu_cvt_convert(dst, (const uint8_t *) src->buf, NULL, 0, (size_t) n,
                   row, &warn);
  return mizu_py_cvt_warn(&warn, lang) ? -1 : 0;
}



PyDoc_STRVAR(map_stage_doc,
"_map_stage(desc_bytes, x, n, morsel_size, template, convert, lang) -> \\\n\
(region_name, capsule)\n\n\
Stage one map call into a fresh region. `desc_bytes` is the pickled\n\
descriptor stream; `x` a C-contiguous buffer of a supported dtype for the\n\
bare-bytes x section, or None when x rides the descriptor. With `convert`\n\
(a spec map on R workers) a 1-D non-identity buffer converts once into\n\
the section through the channel's conversion table, `lang` the worker\n\
language byte for the conversion warnings. `template` is\n\
None or a C-contiguous buffer of a supported dtype whose element count is\n\
the per-element result length m: the region then carries an n x m output\n\
area the runners write in place. The returned\n\
capsule pins the region: its destructor unlinks (the GC backstop);\n\
_map_close unlinks explicitly. The capsule must outlive all runner\n\
completion — workers attach by name.");

static PyObject *py_map_stage(PyObject *Py_UNUSED(module),
                              PyObject *const *args, Py_ssize_t nargs) {
  Py_buffer desc, xbuf, tbuf;
  unsigned long long n_ll, ms_ll;
  PyObject *x_obj, *t_obj;
  int have_x, have_t, convert;
  unsigned int lang;
  if (nargs != 7) {
    PyErr_Format(PyExc_TypeError,
                 "_map_stage() takes exactly 7 arguments (%zd given)", nargs);
    return NULL;
  }
  /* y*OKKOiI by hand: PyArg's getters and K type error, so its conversion
     errors match. */
  if (PyObject_GetBuffer(args[0], &desc, PyBUF_SIMPLE) < 0) return NULL;
  x_obj = args[1];
  n_ll = pymap_K(args[2], "_map_stage", 3);
  if (n_ll == (unsigned long long) (long long) -1 && PyErr_Occurred())
    goto fail_desc_only;
  ms_ll = pymap_K(args[3], "_map_stage", 4);
  if (ms_ll == (unsigned long long) (long long) -1 && PyErr_Occurred())
    goto fail_desc_only;
  t_obj = args[4];
  {
    long c = PyLong_AsLong(args[5]);
    if (c == -1 && PyErr_Occurred()) goto fail_desc_only;
    if (c > INT_MAX) {
      PyErr_SetString(PyExc_OverflowError,
                      "signed integer is greater than maximum");
      goto fail_desc_only;
    }
    if (c < INT_MIN) {
      PyErr_SetString(PyExc_OverflowError,
                      "signed integer is less than minimum");
      goto fail_desc_only;
    }
    convert = (int) c;
  }
  lang = (unsigned int) PyLong_AsUnsignedLongMask(args[6]);
  if (PyErr_Occurred()) goto fail_desc_only;
  goto desc_ok;
fail_desc_only:
  PyBuffer_Release(&desc);
  return NULL;
desc_ok:;
  if (n_ll < 1 || n_ll > ((uint64_t) 1 << 48)) {
    PyBuffer_Release(&desc);
    PyErr_SetString(MizuErr, "pymizu: invalid map length");
    return NULL;
  }
  if (ms_ll < 1 || ms_ll > n_ll) {
    PyBuffer_Release(&desc);
    PyErr_SetString(MizuErr, "pymizu: invalid map morsel size");
    return NULL;
  }
  if (desc.len < 1) {
    PyBuffer_Release(&desc);
    PyErr_SetString(MizuErr, "pymizu: invalid map descriptor size");
    return NULL;
  }
  have_x = x_obj != Py_None;
  int x_tag = 0;
  const cvt_row *x_row = NULL;
  if (have_x) {
    /* PyBUF_ND, not C_CONTIGUOUS (which implies WRITABLE): a read-only
       x (a zero-copy view) is eligible; strides != NULL is not */
    if (PyObject_GetBuffer(x_obj, &xbuf, PyBUF_ND | PyBUF_FORMAT) < 0)
      goto fail_desc;
    if (!pymap_raw_x_gate(&xbuf, convert, &x_tag, &x_row) ||
        (uint64_t) xbuf.len !=
          n_ll * (uint64_t) (x_row != NULL ?
                             x_row->w_in : mizu_type_elt_size(x_tag))) {
      PyBuffer_Release(&xbuf);
      PyBuffer_Release(&desc);
      PyErr_SetString(MizuErr,
                      "pymizu: x is not eligible for the map raw section");
      return NULL;
    }
  }
  have_t = t_obj != Py_None;
  int t_tag = 0;
  uint64_t t_m = 0;
  if (have_t) {
    if (PyObject_GetBuffer(t_obj, &tbuf,
                           PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0)
      goto fail_bufs;
    t_tag = mizu_py_wire_type_of(&tbuf);
    size_t elt = mizu_type_elt_size(t_tag);
    if (t_tag == 0 || elt == 0 ||
        tbuf.len < (Py_ssize_t) elt ||
        (size_t) tbuf.len % elt != 0) {
      PyBuffer_Release(&tbuf);
      PyErr_SetString(MizuErr, "pymizu: invalid map template");
      goto fail_bufs;
    }
    t_m = (uint64_t) tbuf.len / elt;
    PyBuffer_Release(&tbuf);   /* the exemplar carries shape only */
  }

  /* the binding-side checks above pre-validate the geometry, so a layout
     refusal is always a size overflow */
  mizu_morsel_hdr h;
  uint64_t size = mizu_morsel_layout(&h, (uint64_t) n_ll,
                                    (uint64_t) ms_ll, (uint64_t) desc.len,
                                    have_x ? (uint32_t) x_tag : 0,
                                    have_x ? (x_row != NULL ?
                                      n_ll * (uint64_t) x_row->w_out :
                                      (uint64_t) xbuf.len) : 0,
                                    have_t ? (uint32_t) t_tag : 0, t_m,
                                    MIZU_MAX_WORKERS);
  if (size == 0) {
    PyErr_SetString(MizuShmErr, "pymizu: map region too large");
    goto fail_bufs;
  }

  mizu_shm *shm;
  if (mizu_shm_create(&shm, (size_t) size) != MIZU_OK) {
    const char *summary, *hint;
    mizu_err_describe(mizu_last_error_category(), &summary, &hint);
    PyObject *text = PyUnicode_FromFormat(
      "pymizu: cannot create map region (%llu bytes): %s%s%s",
      (unsigned long long) size, summary, hint[0] != '\0' ? ". " : "",
      hint);
    PyObject *exc =
      text != NULL ? PyObject_CallFunction(MizuShmErr, "N", text) : NULL;
    if (exc != NULL) {
      /* ShmError's 'bytes': the requested size of the uncreated region */
      PyObject *bytes = PyLong_FromUnsignedLongLong(size);
      if (bytes == NULL ||
          PyObject_SetAttrString(exc, "bytes", bytes) < 0)
        Py_CLEAR(exc);
      Py_XDECREF(bytes);
    }
    if (exc != NULL) {
      PyErr_SetObject(MizuShmErr, exc);
      Py_DECREF(exc);
    }
    goto fail_bufs;
  }
  unsigned char *b = (unsigned char *) shm->addr;
  memcpy(b, &h, sizeof(h));
  memcpy(b + h.desc_off, desc.buf, (size_t) h.desc_len);
  if (have_x) {
    if (x_row != NULL) {
      /* the conversion stage: one fused convert straight into the region
         (the channel's no-temp discipline) — the fresh region must not
         leak on a warn-as-error */
      if (pymap_convert_x(b + h.x_off, &xbuf, n_ll, x_row, (uint32_t) lang)) {
        PyBuffer_Release(&desc);
        PyBuffer_Release(&xbuf);
        mizu_shm_close(shm, 1);
        return NULL;
      }
    } else {
      memcpy(b + h.x_off, xbuf.buf, (size_t) h.x_len);
    }
  }
  PyBuffer_Release(&desc);
  if (have_x) PyBuffer_Release(&xbuf);

  mizu_pymap *mh = calloc(1, sizeof(*mh));
  if (mh == NULL) {
    mizu_shm_close(shm, 1);
    return PyErr_NoMemory();
  }
  mh->shm = shm;
  mh->h = h;
  mh->owner = 1;
  mizu_morsel_sizer_init(&mh->sizer);
  PyObject *caps = PyCapsule_New(mh, MIZU_PY_MAP_CAPSULE, pymap_capsule_free);
  if (caps == NULL) {
    pymap_free(mh);
    return NULL;
  }
  PyObject *name = PyUnicode_FromStringAndSize(shm->name, shm->name_len);
  if (name == NULL) {
    Py_DECREF(caps);
    return NULL;
  }
  PyObject *out = PyTuple_New(2);
  if (out == NULL) {
    Py_DECREF(caps);
    Py_DECREF(name);
    return NULL;
  }
  PyTuple_SET_ITEM(out, 0, name);
  PyTuple_SET_ITEM(out, 1, caps);
  return out;

fail_bufs:
  if (have_x) PyBuffer_Release(&xbuf);
fail_desc:
  PyBuffer_Release(&desc);
  return NULL;
}

PyDoc_STRVAR(map_close_doc,
"_map_close(capsule) -> None\n\n\
Explicitly release a map context: the stage side unlinks the region (the\n\
clean-collect / timeout path; the capsule destructor is only the GC\n\
backstop), the worker side drops its mapping. After an x or output view\n\
export this is a no-op: ownership has transferred to the view. Idempotent.");

static PyObject *py_map_close(PyObject *Py_UNUSED(module), PyObject *caps) {
  if (!PyCapsule_CheckExact(caps)) {
    PyErr_SetString(MizuErr, "pymizu: not a map context");
    return NULL;
  }
  void *p = PyCapsule_GetPointer(caps, MIZU_PY_MAP_CAPSULE);
  if (p == NULL) {
    PyErr_Clear();
    Py_RETURN_NONE;
  }
  if (p == MIZU_PYMAP_CLOSED) Py_RETURN_NONE;
  mizu_pymap *mh = (mizu_pymap *) p;
  if (mh->view_owned) Py_RETURN_NONE;
  if (PyCapsule_SetPointer(caps, MIZU_PYMAP_CLOSED) < 0) return NULL;
  pymap_free(mh);
  Py_RETURN_NONE;
}

// Worker-side context -------------------------------------------------------------

PyDoc_STRVAR(map_open_doc,
"_map_open(region_name) -> capsule\n\n\
Attach a map region (worker side): writable always — every runner CASes\n\
the shared morsel state — and no-populate, so a large raw x demand-pages\n\
per worker. The header is validated once here. Failure raises an ordinary\n\
error: it happens inside the task eval, so it publishes as the runner's\n\
ERR result (or the cancel drop absorbs it on the timeout path).");

static PyObject *py_map_open(PyObject *Py_UNUSED(module), PyObject *arg) {
  const char *name = PyUnicode_AsUTF8(arg);
  if (name == NULL) return NULL;
  mizu_shm *shm;
  if (mizu_shm_open_rw(&shm, name, 0) != MIZU_OK) {
    PyErr_Format(MizuShmErr, "pymizu: cannot open map region '%s' -- its "
                 "submitter died or the map ended", name);
    return NULL;
  }
  mizu_morsel_hdr h;
  const char *err = mizu_morsel_hdr_check(shm->addr, shm->size, &h);
  if (err != NULL) {
    mizu_shm_close(shm, 0);
    PyErr_Format(MizuErr, "pymizu: invalid map region: %s", err);
    return NULL;
  }
  mizu_pymap *mh = calloc(1, sizeof(*mh));
  if (mh == NULL) {
    mizu_shm_close(shm, 0);
    return PyErr_NoMemory();
  }
  mh->shm = shm;
  mh->h = h;
  mizu_morsel_sizer_init(&mh->sizer);
  return PyCapsule_New(mh, MIZU_PY_MAP_CAPSULE, pymap_capsule_free);
}

PyDoc_STRVAR(map_header_doc,
"_map_header(capsule) -> dict\n\n\
The validated stage-time constants: n, x_kind, x_tag, morsel_size,\n\
n_morsels, claim_n, out_tag, out_m, out_elt.");

static PyObject *py_map_header(PyObject *Py_UNUSED(module), PyObject *caps) {
  mizu_pymap *mh = pymap_get(caps);
  if (mh == NULL) return NULL;
  return Py_BuildValue("{s:K,s:I,s:I,s:K,s:K,s:I,s:I,s:K,s:I}",
                       "n", (unsigned long long) mh->h.n,
                       "x_kind", mh->h.x_kind,
                       "x_tag", mh->h.x_type,
                       "morsel_size", (unsigned long long) mh->h.morsel_size,
                       "n_morsels", (unsigned long long) mh->h.n_morsels,
                       "claim_n", mh->h.claim_n,
                       "out_tag", mh->h.out_type,
                       "out_m", (unsigned long long) mh->h.out_m,
                       "out_elt", mh->h.out_elt);
}

PyDoc_STRVAR(map_desc_doc,
"_map_desc(capsule) -> bytes\n\n\
The one descriptor stream, copied out of the mapping (the Python side\n\
unpickles it once per worker and caches).");

static PyObject *py_map_desc(PyObject *Py_UNUSED(module), PyObject *caps) {
  mizu_pymap *mh = pymap_get(caps);
  if (mh == NULL) return NULL;
  return PyBytes_FromStringAndSize(
    (const char *) mh->shm->addr + mh->h.desc_off, (Py_ssize_t) mh->h.desc_len);
}

PyDoc_STRVAR(map_x_view_doc,
"_map_x_view(capsule) -> memoryview\n\n\
A read-only view over the raw x section. Its exporter owns the context\n\
capsule, so the mapping outlives the Python context and its cache entry.");

typedef struct {
  PyObject_HEAD
  PyObject *capsule;
  uint8_t *data;
  Py_ssize_t len;
} MizuMapXView;

static int mapxview_getbuffer(PyObject *obj, Py_buffer *view, int flags) {
  MizuMapXView *v = (MizuMapXView *) obj;
  return PyBuffer_FillInfo(view, obj, v->data, v->len, 1, flags);
}

static PyTypeObject MizuMapXViewType;

static void mapxview_dealloc(MizuMapXView *self) {
  Py_XDECREF(self->capsule);
  MizuMapXViewType.tp_free((PyObject *) self);
}

static PyBufferProcs mapxview_as_buffer = {
  .bf_getbuffer = mapxview_getbuffer,
  .bf_releasebuffer = NULL,
};

static PyTypeObject MizuMapXViewType = {
  PyVarObject_HEAD_INIT(NULL, 0)
  .tp_name = "_pymizu._MapXView",
  .tp_basicsize = sizeof(MizuMapXView),
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_doc = "A map x-section exporter owning its context capsule.",
  .tp_dealloc = (destructor) mapxview_dealloc,
  .tp_as_buffer = &mapxview_as_buffer,
};

static PyObject *py_map_x_view(PyObject *Py_UNUSED(module), PyObject *caps) {
  mizu_pymap *mh = pymap_get(caps);
  if (mh == NULL) return NULL;
  if (mh->h.x_kind != MIZU_MORSEL_X_RAW) {
    PyErr_SetString(MizuErr, "pymizu: map region has no x section");
    return NULL;
  }
  MizuMapXView *v = (MizuMapXView *) MizuMapXViewType.tp_alloc(
    &MizuMapXViewType, 0);
  if (v == NULL) return NULL;
  Py_INCREF(caps);
  v->capsule = caps;
  v->data = (uint8_t *) mh->shm->addr + mh->h.x_off;
  v->len = (Py_ssize_t) mh->h.x_len;
  PyObject *out = PyMemoryView_FromObject((PyObject *) v);
  Py_DECREF(v);
  if (out != NULL) mh->view_owned = true;
  return out;
}

// Template output area ------------------------------------------------------------

/* Annotate the in-flight exception with the element index — the "first by
   element index" contract rides the `_pymizu_map_index` attribute the
   worker's error envelope reads. */
static void pymap_annotate_index(uint64_t index) {
  PyObject *exc = PyErr_GetRaisedException();
  PyObject *i = PyLong_FromUnsignedLongLong((unsigned long long) index);
  if (i != NULL) {
    if (PyObject_SetAttrString(exc, "_pymizu_map_index", i) < 0)
      PyErr_Clear();
    Py_DECREF(i);
  } else {
    PyErr_Clear();
  }
  PyErr_SetRaisedException(exc);
}

static void pymap_raise_value(mizu_pymap *mh, uint64_t index) {
  PyErr_Format(MizuErr,
               "pymizu: map values must match the template (format '%s', "
               "length %llu)", mizu_py_tag_format((int) mh->h.out_type),
               (unsigned long long) mh->h.out_m);
  pymap_annotate_index(index);
}

/* Element e's value into its disjoint output-area slice: a buffer of the
   template's wire type and length m memcpys; for m == 1 a Python scalar
   (float/int/bool/complex) converts. Scalars first: the numpy scalar
   subclasses (np.float64 is a float subclass, np.complex128 a complex
   one) are buffers, so buffer-first ordering pays a GetBuffer/Release
   pair per element. Returns 0 written, -1 raised. */
static int pymap_write_value(mizu_pymap *mh, uint64_t e, PyObject *v) {
  unsigned char *dst = (unsigned char *) mh->shm->addr + mh->h.out_off +
    e * (mh->h.out_m * mh->h.out_elt);
  size_t nbytes = (size_t) (mh->h.out_m * mh->h.out_elt);
  if (mh->h.out_m == 1) {
    switch (mh->h.out_type) {
    case MIZU_TYPE_REAL:
      if (PyFloat_Check(v)) {
        double d = PyFloat_AS_DOUBLE(v);
        memcpy(dst, &d, 8);
        return 0;
      }
      if (PyLong_Check(v)) {
        double d = PyLong_AsDouble(v);
        if (d == -1.0 && PyErr_Occurred()) return -1;
        memcpy(dst, &d, 8);
        return 0;
      }
      break;
    case MIZU_TYPE_INT:
    case MIZU_TYPE_LGL:
      if (PyLong_Check(v)) {
        long w = PyLong_AsLong(v);
        if (w == -1 && PyErr_Occurred()) return -1;
        if (w < -(long) 0x80000000 || w > (long) 0x7FFFFFFF) break;
        int32_t i32 = (int32_t) w;
        memcpy(dst, &i32, 4);
        return 0;
      }
      break;
    case MIZU_TYPE_INT64:
      if (PyLong_Check(v)) {
        long long w = PyLong_AsLongLong(v);
        if (w == -1 && PyErr_Occurred()) {
          /* out of range takes the template-mismatch error below */
          if (!PyErr_ExceptionMatches(PyExc_OverflowError)) return -1;
          PyErr_Clear();
          break;
        }
        memcpy(dst, &w, 8);
        return 0;
      }
      break;
    case MIZU_TYPE_RAW:
      if (PyLong_Check(v)) {
        long w = PyLong_AsLong(v);
        if (w == -1 && PyErr_Occurred()) return -1;
        if (w < 0 || w > 255) break;
        *dst = (unsigned char) w;
        return 0;
      }
      break;
    case MIZU_TYPE_CPLX:
      if (PyComplex_Check(v) || PyFloat_Check(v) || PyLong_Check(v)) {
        Py_complex c = PyComplex_AsCComplex(v);
        if (c.real == -1.0 && PyErr_Occurred()) return -1;
        memcpy(dst, &c.real, 8);
        memcpy(dst + 8, &c.imag, 8);
        return 0;
      }
      break;
    default: break;
    }
  }
  if (PyObject_CheckBuffer(v)) {
    Py_buffer b;
    if (PyObject_GetBuffer(v, &b, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) == 0) {
      int ok = mizu_py_wire_type_of(&b) == (int) mh->h.out_type &&
               (uint64_t) b.len == (uint64_t) nbytes;
      if (ok) memcpy(dst, b.buf, (size_t) b.len);
      PyBuffer_Release(&b);
      if (ok) return 0;
    } else {
      PyErr_Clear();
    }
  }
  pymap_raise_value(mh, e);
  return -1;
}

PyDoc_STRVAR(map_write_doc,
"_map_write(capsule, lo, values) -> None\n\n\
Template-path batch write: values[j] lands at element lo + j's disjoint\n\
output-area slice. The C batch loop's counterpart for the Python (seeded)\n\
fallback. A mismatched value raises with the element index attached.");

static PyObject *py_map_write(PyObject *Py_UNUSED(module),
                              PyObject *const *args, Py_ssize_t nargs) {
  PyObject *caps, *vals;
  unsigned long long lo_ll;
  if (nargs != 3) {
    PyErr_Format(PyExc_TypeError,
                 "_map_write() takes exactly 3 arguments (%zd given)", nargs);
    return NULL;
  }
  caps = args[0];
  lo_ll = pymap_K(args[1], "_map_write", 2);
  if (lo_ll == (unsigned long long) (long long) -1 && PyErr_Occurred())
    return NULL;
  vals = args[2];
  mizu_pymap *mh = pymap_get(caps);
  if (mh == NULL) return NULL;
  if (mh->h.out_type == 0) {
    PyErr_SetString(MizuErr, "pymizu: map region has no output area");
    return NULL;
  }
  PyObject *seq = PySequence_Fast(vals, "pymizu: values must be a sequence");
  if (seq == NULL) return NULL;
  Py_ssize_t len = PySequence_Fast_GET_SIZE(seq);
  /* subtraction form: lo_ll + len could wrap past the bound */
  if (lo_ll >= mh->h.n || (uint64_t) len > mh->h.n - lo_ll) {
    Py_DECREF(seq);
    PyErr_SetString(MizuErr, "pymizu: map write range out of bounds");
    return NULL;
  }
  for (Py_ssize_t j = 0; j < len; j++) {
    if (pymap_write_value(mh, (uint64_t) lo_ll + (uint64_t) j,
                          PySequence_Fast_GET_ITEM(seq, j)) < 0) {
      Py_DECREF(seq);
      return NULL;
    }
  }
  Py_DECREF(seq);
  Py_RETURN_NONE;
}

PyDoc_STRVAR(map_gather_doc,
"_map_gather(capsule) -> bytearray\n\n\
The output area copied out, n * m elements of the template's wire type —\n\
the whole cross-process gather is this one memcpy.");

static PyObject *py_map_gather(PyObject *Py_UNUSED(module), PyObject *caps) {
  mizu_pymap *mh = pymap_get(caps);
  if (mh == NULL) return NULL;
  if (mh->h.out_type == 0) {
    PyErr_SetString(MizuErr, "pymizu: map region has no output area");
    return NULL;
  }
  uint64_t nbytes = mh->h.n * mh->h.out_m * mh->h.out_elt;
  return PyByteArray_FromStringAndSize(
    (const char *) mh->shm->addr + mh->h.out_off, (Py_ssize_t) nbytes);
}

/* byte_offset is a flat offset in bytes — mizu's mizu_map_gather_into takes
   the same offset in elements. */
PyDoc_STRVAR(map_gather_into_doc,
"_map_gather_into(capsule, out, byte_offset) -> None\n\n\
Copy the whole output area into a writable C-contiguous buffer at byte_offset,\n\
validating the destination size. The spec stream's one-memcpy chunk gather.");

static PyObject *py_map_gather_into(PyObject *Py_UNUSED(module),
                                    PyObject *const *args, Py_ssize_t nargs) {
  if (nargs != 3) {
    PyErr_Format(PyExc_TypeError,
                 "_map_gather_into() takes exactly 3 arguments (%zd given)",
                 nargs);
    return NULL;
  }
  mizu_pymap *mh = pymap_get(args[0]);
  if (mh == NULL) return NULL;
  if (mh->h.out_type == 0) {
    PyErr_SetString(MizuErr, "pymizu: map region has no output area");
    return NULL;
  }
  unsigned long long offset = pymap_K(args[2], "_map_gather_into", 3);
  if (offset == (unsigned long long) (long long) -1 && PyErr_Occurred())
    return NULL;
  Py_buffer dst;
  if (PyObject_GetBuffer(args[1], &dst,
                         PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE) < 0)
    return NULL;
  uint64_t nbytes = mh->h.n * mh->h.out_m * mh->h.out_elt;
  if (offset > (uint64_t) dst.len ||
      nbytes > (uint64_t) dst.len - (uint64_t) offset) {
    PyBuffer_Release(&dst);
    PyErr_SetString(MizuErr, "pymizu: map gather range out of bounds");
    return NULL;
  }
  memcpy((char *) dst.buf + offset, (const char *) mh->shm->addr + mh->h.out_off,
         (size_t) nbytes);
  PyBuffer_Release(&dst);
  Py_RETURN_NONE;
}

/* collect="view": the output area exported read-only, the map context
   capsule held as the owner — the region's unlink defers to the view's
   teardown (the capsule destructor), exactly the _ShmView discipline. A
   successful gather sets view_owned: _map_close is then a no-op, and the
   stage side drops its own capsule reference without unlinking. */
typedef struct {
  PyObject_HEAD
  PyObject *capsule;        /* owns the mapping */
  uint8_t *data;
  Py_ssize_t len;           /* bytes */
  uint32_t tag;
  bool na_free_known;       /* the Arrow export's cached clean verdict */
  Py_ssize_t shape[1];
  Py_ssize_t strides[1];
} MizuMapView;

static int mapview_getbuffer(PyObject *obj, Py_buffer *view, int flags) {
  MizuMapView *v = (MizuMapView *) obj;
  if (flags & PyBUF_WRITABLE) {
    PyErr_SetString(PyExc_BufferError,
                    "pymizu: shared-memory views are read-only");
    return -1;
  }
  Py_ssize_t elt = (Py_ssize_t) mizu_type_elt_size((int) v->tag);
  v->shape[0] = v->len / elt;
  v->strides[0] = elt;
  view->buf = v->data;
  view->obj = obj;
  Py_INCREF(obj);
  view->len = v->len;
  view->readonly = 1;
  view->itemsize = elt;
  view->format = (flags & PyBUF_FORMAT) ?
    (char *) mizu_py_tag_format((int) v->tag) : NULL;
  view->ndim = 1;
  view->shape = (flags & PyBUF_ND) ? v->shape : NULL;
  view->strides = (flags & PyBUF_STRIDES) ? v->strides : NULL;
  view->suboffsets = NULL;
  view->internal = NULL;
  return 0;
}

static PyTypeObject MizuMapViewType;

static void mapview_dealloc(MizuMapView *self) {
  Py_XDECREF(self->capsule);
  MizuMapViewType.tp_free((PyObject *) self);
}

static PyBufferProcs mapview_as_buffer = {
  .bf_getbuffer = mapview_getbuffer,
  .bf_releasebuffer = NULL,
};

PyDoc_STRVAR(mapview_arrow_c_array_doc,
"__arrow_c_array__(requested_schema=None) -> (schema capsule, array capsule)\n\n\
Export the output area through the Arrow C Data Interface: any Arrow\n\
consumer (pyarrow, polars, duckdb) wraps the shared pages zero-copy —\n\
flat, n * m elements in element-major order (reshape on the consumer\n\
side), matching the buffer protocol view. The export holds its own\n\
mapping of the region — the map context's pin is untouched — released\n\
by the consumer's release callback. An int32 or int64 area exports\n\
with a validity bitmap when the NA sentinel is present; a complex128\n\
area has no standard Arrow type.");

static PyObject *mapview_arrow_c_array(PyObject *obj, PyObject *args,
                                       PyObject *kw) {
  static char *kwlist[] = {"requested_schema", NULL};
  PyObject *requested = Py_None;
  if (!PyArg_ParseTupleAndKeywords(args, kw, "|O:__arrow_c_array__",
                                   kwlist, &requested))
    return NULL;
  /* requested_schema is ignored: the area has exactly one Arrow
     representation per wire type, so the spec's sanctioned fallback for
     an unsupported-but-compatible request — the default export — is the
     only answer (the _ShmView export's rule). The capsule is borrowed;
     never released here. */
  MizuMapView *v = (MizuMapView *) obj;
  /* CPLX fails ahead of the open and the allocations — the helper's
     TypeError would fire after them (the view export's switch order) */
  if (v->tag == MIZU_TYPE_CPLX) {
    PyErr_SetString(PyExc_TypeError,
                    "pymizu: complex vectors have no standard Arrow type");
    return NULL;
  }
  mizu_pymap *mh = pymap_get(v->capsule);
  if (mh == NULL) return NULL;   /* defensive: the view owns the capsule */
  /* a fresh mapping of the map region (pages shared) without the counted
     add: a map region carries no zc refcount — the word at the refcount
     offset is the morsel header's out_elt. The mapping alone keeps the
     pages alive after the owner's unlink. */
  mizu_shm *shm;
  const char *name = mizu_shm_name(mh->shm);
  if (mizu_shm_open_view_flags(&shm, name, MIZU_OPEN_VIEW_NOCOUNT) !=
      MIZU_OK) {
    PyErr_Format(MizuShmErr, "pymizu: cannot open map region '%s' -- its "
                 "submitter died or the map ended", name);
    return NULL;
  }
  /* capsule-wrap each struct immediately, then attach at once: the
     destructors clean up through release on any error — the structs,
     the buffers array, the loan, and the mapping are never freed by
     hand once wrapped (the view export's discipline) */
  ArrowSchema *schema;
  ArrowArray *array;
  const void **buffers;
  mizu_py_arrow_loan *loan;
  PyObject *scap, *acap;
  if (mizu_py_arrow_export_alloc(2, shm, &schema, &array, &buffers,
                                 &loan, &scap, &acap) < 0) {
    mizu_shm_close(shm, 0);
    return NULL;
  }
  array->private_data = loan;
  array->buffers = buffers;
  array->release = mizu_py_arrow_array_release;
  const uint8_t *data =
    (const uint8_t *) mizu_shm_addr(shm) + mh->h.out_off;
  const int64_t n =
    (int64_t) (v->len / (Py_ssize_t) mizu_type_elt_size((int) v->tag));
  const char *fmt;
  const void *values;
  int64_t null_count = 0;
  /* the clean verdict memoizes: the output area is final at collect (one
     collection per handle), so a re-export skips the sentinel scan — the
     full saving is INT/INT64/REAL; LGL's scan fuses with the mandatory
     bit-pack, RAW never scans */
  const int build_valid = !v->na_free_known;
  if (mizu_py_arrow_fill((int) v->tag, data, n, build_valid, loan,
                         &fmt, &values, &null_count) < 0) {
    Py_DECREF(scap);
    Py_DECREF(acap);
    return NULL;
  }
  if (build_valid && null_count == 0) v->na_free_known = true;
  buffers[0] = loan->valid;   /* the built bitmap, or NULL when clean */
  buffers[1] = values;
  schema->format = fmt;
  schema->release = mizu_py_arrow_schema_release;
  array->length = n;
  array->null_count = null_count;
  array->n_buffers = 2;
  PyObject *out = PyTuple_New(2);
  if (out == NULL) {
    Py_DECREF(scap);
    Py_DECREF(acap);
    return NULL;
  }
  PyTuple_SET_ITEM(out, 0, scap);
  PyTuple_SET_ITEM(out, 1, acap);
  return out;
}

PyDoc_STRVAR(mapview_to_arrow_doc,
"to_arrow() -> (schema capsule, array capsule)\n\n\
The Arrow C Data Interface export, re-exposed as a named method —\n\
identical to __arrow_c_array__().");

static PyMethodDef mapview_methods[] = {
  {"__arrow_c_array__", (PyCFunction)(void (*)(void)) mapview_arrow_c_array,
   METH_VARARGS | METH_KEYWORDS, mapview_arrow_c_array_doc},
  {"to_arrow", (PyCFunction)(void (*)(void)) mapview_arrow_c_array,
   METH_VARARGS | METH_KEYWORDS, mapview_to_arrow_doc},
  {NULL, NULL, 0, NULL}
};

static PyTypeObject MizuMapViewType = {
  PyVarObject_HEAD_INIT(NULL, 0)
  .tp_name = "_pymizu._MapOutView",
  .tp_basicsize = sizeof(MizuMapView),
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_doc = "A zero-copy view over a map region's output area.",
  .tp_dealloc = (destructor) mapview_dealloc,
  .tp_as_buffer = &mapview_as_buffer,
  .tp_methods = mapview_methods,
};

PyDoc_STRVAR(map_gather_view_doc,
"_map_gather_view(capsule) -> _MapOutView\n\n\
The output area wrapped as a read-only buffer exporter owning the map\n\
context capsule: no gather copy, and the region lives until the view (and\n\
every memoryview / numpy array exported from it) is gone.");

static PyObject *py_map_gather_view(PyObject *Py_UNUSED(module),
                                    PyObject *caps) {
  mizu_pymap *mh = pymap_get(caps);
  if (mh == NULL) return NULL;
  if (mh->h.out_type == 0) {
    PyErr_SetString(MizuErr, "pymizu: map region has no output area");
    return NULL;
  }
  MizuMapView *v = (MizuMapView *) MizuMapViewType.tp_alloc(&MizuMapViewType, 0);
  if (v == NULL) return NULL;
  Py_INCREF(caps);
  v->capsule = caps;
  v->data = (uint8_t *) mh->shm->addr + mh->h.out_off;
  v->len = (Py_ssize_t) (mh->h.n * mh->h.out_m * mh->h.out_elt);
  v->tag = mh->h.out_type;
  mh->view_owned = true;
  return (PyObject *) v;
}

// Morsel protocol -----------------------------------------------------------------

PyDoc_STRVAR(map_next_doc,
"_map_next(capsule, signals, ordinal, generation) -> \\\n\
(lo, hi, help) | None\n\n\
One whole batch transition: generation-fenced lane claim, cancel and\n\
pool-signal checks, adaptive sizing, cursor issue. None\n\
means stop: the lane was lost to the trim, the cancel word fired, the\n\
pool is stopping, the owner died, or the cursor is exhausted. [lo, hi) is\n\
the 0-based element range; `help` flags the doorbell. `signals` is a\n\
worker-local pool-signal capsule (never one received from a submitter),\n\
or None to skip the loads. `generation` is the run's generation (0 for a\n\
fresh region; _map_reset's return afterwards) — a stale straggler's\n\
first-call CAS fails against the re-armed word. Atomics only, no park:\n\
the GIL is held throughout.");

static PyObject *py_map_next(PyObject *Py_UNUSED(module),
                             PyObject *const *args, Py_ssize_t nargs) {
  PyObject *caps, *sig_caps;
  uint32_t r, gen;
  if (nargs != 4) {
    PyErr_Format(PyExc_TypeError,
                 "_map_next() takes exactly 4 arguments (%zd given)", nargs);
    return NULL;
  }
  caps = args[0];
  sig_caps = args[1];
  r = (uint32_t) PyLong_AsUnsignedLongMask(args[2]);
  if (PyErr_Occurred()) return NULL;
  gen = (uint32_t) PyLong_AsUnsignedLongMask(args[3]);
  if (PyErr_Occurred()) return NULL;
  mizu_pymap *mh = pymap_get(caps);
  if (mh == NULL) return NULL;
  if (r >= mh->h.claim_n) {
    PyErr_SetString(MizuErr, "pymizu: runner ordinal out of range");
    return NULL;
  }
  mizu_pool_sig *s = NULL;
  if (sig_caps != Py_None) {
    s = (mizu_pool_sig *) PyCapsule_GetPointer(sig_caps, MIZU_PY_SIG_CAPSULE);
    if (s == NULL) {
      PyErr_SetString(MizuErr, "pymizu: not a pool-signal handle");
      return NULL;
    }
  }
  uint64_t m, k;
  int help;
  if (!mizu_morsel_next(mh->shm->addr, &mh->h, &mh->sizer, r, gen, s, 0,
                       mizu_now(), &m, &k, &help))
    Py_RETURN_NONE;

  uint64_t lo, hi;
  mizu_morsel_span_of(&mh->h, m, k, &lo, &hi);
  return Py_BuildValue("(KKi)", (unsigned long long) lo,
                       (unsigned long long) hi, help);
}

PyDoc_STRVAR(map_abandon_doc,
"_map_abandon(capsule, ordinal, generation) -> int\n\n\
The exhausted-runner trim's CAS, folding its own trigger: a no-op unless\n\
the cursor is exhausted or the cancel word is set. Returns the morsel-\n\
state verdict: 2 abandoned (never started, never will — cancel and drop),\n\
1 running (collect it), 0 idle (trigger unarmed: defer). `generation` is\n\
the run's generation, the fence against a prior run's stragglers.");

static PyObject *py_map_abandon(PyObject *Py_UNUSED(module), PyObject *args) {
  PyObject *caps, *ord;
  uint32_t gen;
  if (!PyArg_ParseTuple(args, "OOI:_map_abandon", &caps, &ord, &gen))
    return NULL;
  mizu_pymap *mh = pymap_get(caps);
  if (mh == NULL) return NULL;
  uint32_t r;
  if (pymap_ordinal(mh, ord, &r) < 0) return NULL;
  return PyLong_FromLong(
    mizu_morsel_abandon(mh->shm->addr, &mh->h, r, gen));
}

PyDoc_STRVAR(map_cancel_set_doc,
"_map_cancel_set(capsule) -> None\n\n\
Set the cancel word: the submitter on timeout / interrupt / death, or an\n\
erroring runner itself before its ERR publish — the fail-fast store that\n\
stops every peer within ~a batch. Idempotent.");

static PyObject *py_map_cancel_set(PyObject *Py_UNUSED(module),
                                   PyObject *caps) {
  void *p = PyCapsule_GetPointer(caps, MIZU_PY_MAP_CAPSULE);
  if (p == NULL) PyErr_Clear();
  if (p == NULL || p == MIZU_PYMAP_CLOSED)
    Py_RETURN_NONE;   /* closed or foreign: no-op (runs from unwind paths) */
  mizu_pymap *mh = (mizu_pymap *) p;
  mizu_morsel_cancel_set(mh->shm->addr, &mh->h);
  Py_RETURN_NONE;
}

PyDoc_STRVAR(map_cancel_get_doc,
"_map_cancel_get(capsule) -> bool");

static PyObject *py_map_cancel_get(PyObject *Py_UNUSED(module),
                                   PyObject *caps) {
  mizu_pymap *mh = pymap_get(caps);
  if (mh == NULL) return NULL;
  return PyBool_FromLong(mizu_morsel_cancel_get(mh->shm->addr, &mh->h));
}

/* Prepared-run re-arm, O(1) in n (no per-morsel state exists to clear):
   bump the generation, stamp (new_gen << 2) | IDLE over the CLAIM array,
   zero the cursor, clear the cancel word. The stamped generation is the
   fence against a stale trimmed runner from the prior run: its first-call
   CAS expects the old generation and fails against the re-armed word
   however the reset interleaves. Returns the new generation — the value
   the next run's runner payloads must carry. */
PyDoc_STRVAR(map_reset_doc,
"_map_reset(capsule) -> int\n\n\
Re-arm a staged map region for another run (prepared maps): bump the\n\
generation, re-arm the CLAIM array, zero the cursor, clear the cancel\n\
word. Returns the new generation for the run's runner payloads.");

static PyObject *py_map_reset(PyObject *Py_UNUSED(module), PyObject *caps) {
  mizu_pymap *mh = pymap_get(caps);
  if (mh == NULL) return NULL;
  return PyLong_FromUnsignedLong(
    (unsigned long) mizu_morsel_reset(mh->shm->addr, &mh->h));
}

PyDoc_STRVAR(map_swap_x_doc,
"_map_swap_x(capsule, x, convert, lang) -> None\n\n\
Prepared-map in-place x swap: memcpy a raw-buffer replacement of the\n\
staged wire type and byte length over the region's x section (the owner\n\
mapping is writable). With `convert` (a spec map on R workers), a 1-D\n\
non-identity replacement whose conversion row lands on the staged wire\n\
type and length converts in place instead. Safe because a raw-buffer x\n\
is sliced from the mapping per batch and never cached worker-side. Errors\n\
on any mismatch — the Python side restages instead of swapping.");

static int pymap_swap_x(mizu_pymap *mh, PyObject *x_obj, int convert,
                        unsigned int lang) {
  if (mh->h.x_kind != MIZU_MORSEL_X_RAW) {
    PyErr_SetString(MizuErr, "pymizu: map region has no x section");
    return -1;
  }
  Py_buffer xbuf;
  if (PyObject_GetBuffer(x_obj, &xbuf,
                         PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0)
    return -1;
  /* C_CONTIGUOUS certifies the layout and forces the strides report —
     normalize to the gate's unstrided form */
  xbuf.strides = NULL;
  int tag = 0;
  const cvt_row *row = NULL;
  pymap_raw_x_gate(&xbuf, convert, &tag, &row);
  if (row == NULL && (uint32_t) tag == mh->h.x_type &&
      (uint64_t) xbuf.len == mh->h.x_len) {
    memcpy((unsigned char *) mh->shm->addr + mh->h.x_off, xbuf.buf,
           (size_t) mh->h.x_len);
    PyBuffer_Release(&xbuf);
    return 0;
  }
  if (row != NULL && (uint32_t) row->wire == mh->h.x_type &&
      (uint64_t) xbuf.len == mh->h.n * (uint64_t) row->w_in) {
    /* as the stage: a warn-as-error leaves the new x fully written (the
       Python side drops the staged state and restages) */
    int rc = pymap_convert_x((uint8_t *) mh->shm->addr + mh->h.x_off, &xbuf,
                             mh->h.n, row, (uint32_t) lang);
    PyBuffer_Release(&xbuf);
    return rc;
  }
  PyBuffer_Release(&xbuf);
  PyErr_SetString(MizuErr,
                  "pymizu: replacement x must match the staged type and "
                  "length");
  return -1;
}

PyDoc_STRVAR(map_reset_swap_x_doc,
"_map_reset_swap_x(capsule, x, convert, lang) -> int\n\n\
Re-arm a prepared map region and replace its raw x section in one call.\n\
Returns the new generation for the runner payloads.");

static PyObject *pymap_swap_impl(PyObject *const *args, Py_ssize_t nargs,
                                 bool reset, const char *fname) {
  if (nargs != 4) {
    PyErr_Format(PyExc_TypeError, "%s() takes exactly 4 arguments (%zd given)",
                 fname, nargs);
    return NULL;
  }
  long c = PyLong_AsLong(args[2]);
  if (c == -1 && PyErr_Occurred()) return NULL;
  if (c > INT_MAX) {
    PyErr_SetString(PyExc_OverflowError,
                    "signed integer is greater than maximum");
    return NULL;
  }
  if (c < INT_MIN) {
    PyErr_SetString(PyExc_OverflowError,
                    "signed integer is less than minimum");
    return NULL;
  }
  unsigned int lang = (unsigned int) PyLong_AsUnsignedLongMask(args[3]);
  if (PyErr_Occurred()) return NULL;
  mizu_pymap *mh = pymap_get(args[0]);
  if (mh == NULL) return NULL;
  PyObject *out = NULL;
  if (reset) {
    unsigned long generation =
      (unsigned long) mizu_morsel_reset(mh->shm->addr, &mh->h);
    out = PyLong_FromUnsignedLong(generation);
    if (out == NULL) return NULL;
  }
  if (pymap_swap_x(mh, args[1], (int) c, lang)) {
    Py_XDECREF(out);
    return NULL;
  }
  if (reset) return out;
  Py_RETURN_NONE;
}

static PyObject *py_map_swap_x(PyObject *Py_UNUSED(module),
                               PyObject *const *args, Py_ssize_t nargs) {
  return pymap_swap_impl(args, nargs, false, "_map_swap_x");
}

static PyObject *py_map_reset_swap_x(PyObject *Py_UNUSED(module),
                                     PyObject *const *args,
                                     Py_ssize_t nargs) {
  return pymap_swap_impl(args, nargs, true, "_map_reset_swap_x");
}

typedef mizu_morsel_span mizu_pyrange;

PyDoc_STRVAR(map_lost_doc,
"_map_lost(capsule, histories) -> list of (lo, hi)\n\n\
The worker-death lost set: the element ranges issued off the cursor but\n\
covered by no collected batch history.");

static PyObject *py_map_lost(PyObject *Py_UNUSED(module), PyObject *args) {
  PyObject *caps, *runs;
  if (!PyArg_ParseTuple(args, "OO:_map_lost", &caps, &runs)) return NULL;
  mizu_pymap *mh = pymap_get(caps);
  if (mh == NULL) return NULL;
  PyObject *seq = PySequence_Fast(
    runs, "pymizu: histories must be a list of range lists");
  if (seq == NULL) return NULL;
  Py_ssize_t nh = PySequence_Fast_GET_SIZE(seq);
  /* materialize every history up front: a second PySequence_Fast on the
     same object could yield a different length (a one-shot iterable) and
     desync the allocation from the fill */
  PyObject **hists =
    PyMem_Calloc((size_t) (nh != 0 ? nh : 1), sizeof(*hists));
  if (hists == NULL) {
    PyErr_NoMemory();
    goto fail_seq;
  }
  size_t total = 0;
  for (Py_ssize_t i = 0; i < nh; i++) {
    hists[i] = PySequence_Fast(PySequence_Fast_GET_ITEM(seq, i),
                               "pymizu: invalid map batch history");
    if (hists[i] == NULL) goto fail_hists;
    const size_t nb = (size_t) PySequence_Fast_GET_SIZE(hists[i]);
    if (total > SIZE_MAX - nb) {
      PyErr_SetString(PyExc_OverflowError, "pymizu: map history size overflow");
      goto fail_hists;
    }
    total += nb;
  }
  if (total == SIZE_MAX || total + 1 > SIZE_MAX / sizeof(mizu_pyrange)) {
    PyErr_SetString(PyExc_OverflowError, "pymizu: map history size overflow");
    goto fail_hists;
  }
  mizu_pyrange *b = PyMem_Malloc((total > 0 ? total : 1) * sizeof(*b));
  if (b == NULL) {
    PyErr_NoMemory();
    goto fail_hists;
  }
  size_t at = 0;
  for (Py_ssize_t i = 0; i < nh; i++) {
    Py_ssize_t nb = PySequence_Fast_GET_SIZE(hists[i]);
    for (Py_ssize_t j = 0; j < nb; j++, at++) {
      unsigned long long lo, hi;
      if (!PyArg_ParseTuple(PySequence_Fast_GET_ITEM(hists[i], j), "KK",
                            &lo, &hi) || hi < lo || hi > mh->h.n) {
        PyErr_SetString(MizuErr, "pymizu: invalid map batch history");
        goto fail_b;
      }
      b[at].lo = (uint64_t) lo;
      b[at].hi = (uint64_t) hi;
    }
  }
  uint64_t issued = mizu_morsel_cursor(mh->shm->addr, &mh->h) *
    mh->h.morsel_size;
  if (issued > mh->h.n) issued = mh->h.n;

  /* at most one gap per span plus the tail */
  mizu_pyrange *gaps = PyMem_Malloc((total + 1) * sizeof(*gaps));
  if (gaps == NULL) {
    PyErr_NoMemory();
    goto fail_b;
  }
  size_t ngaps = mizu_morsel_lost(b, total, issued, gaps, total + 1);
  PyObject *out = PyList_New(0);
  if (out == NULL) {
    PyMem_Free(gaps);
    goto fail_b;
  }
  for (size_t i = 0; i < ngaps; i++) {
    PyObject *r = Py_BuildValue("(KK)", (unsigned long long) gaps[i].lo,
                                (unsigned long long) gaps[i].hi);
    if (r == NULL || PyList_Append(out, r) < 0) {
      Py_XDECREF(r);
      Py_DECREF(out);
      PyMem_Free(gaps);
      goto fail_b;
    }
    Py_DECREF(r);
  }
  PyMem_Free(gaps);
  PyMem_Free(b);
  for (Py_ssize_t i = 0; i < nh; i++) Py_XDECREF(hists[i]);
  PyMem_Free(hists);
  Py_DECREF(seq);
  return out;

fail_b:
  PyMem_Free(b);
fail_hists:
  for (Py_ssize_t i = 0; i < nh; i++) Py_XDECREF(hists[i]);
  PyMem_Free(hists);
fail_seq:
  Py_DECREF(seq);
  return NULL;
}

PyDoc_STRVAR(map_probe_x_doc,
"_map_probe_x(x, convert) -> (tag, n_elts, n_bytes) | None\n\n\
The raw-x gate: a C-contiguous buffer of a supported dtype (the channel's\n\
dtype map) rides the region as bare bytes; with `convert` (a spec map on\n\
R workers) a 1-D non-identity buffer probes as its conversion row — the\n\
converted wire tag, n_elts the source element count, n_bytes the\n\
converted size. Anything else returns None and x rides the descriptor.");

static PyObject *py_map_probe_x(PyObject *Py_UNUSED(module), PyObject *args) {
  PyObject *arg;
  int convert;
  if (!PyArg_ParseTuple(args, "Oi:_map_probe_x", &arg, &convert)) return NULL;
  if (!PyObject_CheckBuffer(arg)) Py_RETURN_NONE;
  Py_buffer v;
  if (PyObject_GetBuffer(arg, &v, PyBUF_ND | PyBUF_FORMAT) < 0) {
    PyErr_Clear();
    Py_RETURN_NONE;
  }
  int type = 0;
  const cvt_row *row = NULL;
  if (!pymap_raw_x_gate(&v, convert, &type, &row)) {
    PyBuffer_Release(&v);
    Py_RETURN_NONE;
  }
  unsigned long long n_elts, n_bytes;
  if (row == NULL) {
    n_elts = (unsigned long long) ((size_t) v.len / mizu_type_elt_size(type));
    n_bytes = (unsigned long long) v.len;
  } else {
    n_elts = (unsigned long long) ((size_t) v.len / row->w_in);
    n_bytes = (unsigned long long) n_elts * row->w_out;
  }
  PyObject *out = Py_BuildValue("(iKK)", type, n_elts, n_bytes);
  PyBuffer_Release(&v);
  return out;
}

// Registration -----------------------------------------------------------------

static PyMethodDef pymap_methods[] = {
  {"_map_stage", (PyCFunction)(void (*)(void)) py_map_stage, METH_FASTCALL,
   map_stage_doc},
  {"_map_close", (PyCFunction) py_map_close, METH_O, map_close_doc},
  {"_map_open", (PyCFunction) py_map_open, METH_O, map_open_doc},
  {"_map_header", (PyCFunction) py_map_header, METH_O, map_header_doc},
  {"_map_desc", (PyCFunction) py_map_desc, METH_O, map_desc_doc},
  {"_map_x_view", (PyCFunction) py_map_x_view, METH_O, map_x_view_doc},
  {"_map_next", (PyCFunction)(void (*)(void)) py_map_next, METH_FASTCALL,
   map_next_doc},
  {"_map_abandon", (PyCFunction) py_map_abandon, METH_VARARGS,
   map_abandon_doc},
  {"_map_cancel_set", (PyCFunction) py_map_cancel_set, METH_O,
   map_cancel_set_doc},
  {"_map_cancel_get", (PyCFunction) py_map_cancel_get, METH_O,
   map_cancel_get_doc},
  {"_map_reset", (PyCFunction) py_map_reset, METH_O, map_reset_doc},
  {"_map_swap_x", (PyCFunction)(void (*)(void)) py_map_swap_x, METH_FASTCALL,
   map_swap_x_doc},
  {"_map_reset_swap_x", (PyCFunction)(void (*)(void)) py_map_reset_swap_x,
   METH_FASTCALL, map_reset_swap_x_doc},
  {"_map_lost", (PyCFunction) py_map_lost, METH_VARARGS, map_lost_doc},
  {"_map_probe_x", (PyCFunction) py_map_probe_x, METH_VARARGS,
   map_probe_x_doc},
  {"_map_write", (PyCFunction)(void (*)(void)) py_map_write, METH_FASTCALL,
   map_write_doc},
  {"_map_gather", (PyCFunction) py_map_gather, METH_O, map_gather_doc},
  {"_map_gather_into", (PyCFunction)(void (*)(void)) py_map_gather_into,
   METH_FASTCALL, map_gather_into_doc},
  {"_map_gather_view", (PyCFunction) py_map_gather_view, METH_O,
   map_gather_view_doc},
  {NULL, NULL, 0, NULL}
};

int mizu_py_map_register(PyObject *m, PyObject *mizu_error,
                        PyObject *shm_error) {
  MizuErr = mizu_error;
  MizuShmErr = shm_error;
  Py_INCREF(MizuErr);
  Py_INCREF(MizuShmErr);
  if (PyType_Ready(&MizuMapXViewType) < 0) return -1;
  if (PyType_Ready(&MizuMapViewType) < 0) return -1;
  Py_INCREF(&MizuMapViewType);
  if (PyModule_AddObject(m, "_MapOutView", (PyObject *) &MizuMapViewType) < 0) {
    Py_DECREF(&MizuMapViewType);
    return -1;
  }
  return PyModule_AddFunctions(m, pymap_methods);
}
