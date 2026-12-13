/* interop_frame.c — the pymizu.Frame object: the Python-facing half of
 * the 'I' codec's columnar home (the type object, methods, the
 * __arrow_c_stream__ export, the pickle form) plus the frame_cols
 * lifecycle shared with interop.c's wire side (pyframe.h carries the
 * structs). */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <stdatomic.h>
#include <string.h>

#include "pyframe.h"
#include "pyshmframe.h"

#ifdef MIZU_TEST_HOOKS
#include "test_hooks.h"
#endif

static PyObject *MizuError;
static PyObject *frame_rebuild_fn;

/* defined with the stage cache below; Frame_dealloc frees it */
struct frame_stage;
static void frame_stage_free(struct frame_stage *se);

// The column block's lifecycle (pyframe.h's) -------------------------------------

void fcol_free(fcol *c) {
  PYMIZU_ASSERT(!(c->ahold && (c->borrowed || c->valid_owned || c->bits ||
                               c->codes0)));
  PYMIZU_ASSERT(!(c->valid_owned && c->valid == NULL));
  free(c->offs64);
  if (c->ahold != NULL) {
    /* an adopted column is wholly borrowed — values, validity, bytes and
       lev_off ride the hold's batch release, and the other lazy owned
       buffers (bits / codes0 / valid_owned) belong to LGL and region
       kinds an adopted column never takes: nothing more to free, just
       the decref */
    ahold_decref(c->ahold);
    return;
  }
  if (!c->borrowed) {
    free(c->values);
    free(c->valid);
  } else if (c->valid_owned) {
    free(c->valid);   /* a borrowed column's lazily built bitmap */
  }
  free(c->bytes);
  free(c->lev_off);
  free(c->bits);
  free(c->codes0);
  /* c->hold borrows the block's deduped holds — released below, once per
     distinct region */
}

void frame_cols_decref(frame_cols *fc) {
  if (atomic_fetch_sub_explicit(&fc->refs, 1, memory_order_acq_rel) != 1)
    return;
  for (int i = 0; i < fc->ncols; i++) fcol_free(&fc->cols[i]);
  for (size_t i = 0; i < fc->nholds; i++) {
    if (fc->holds_pid == mizu_self_pid()) {
      zc_loan loan;
      zc_loan_init(&loan, fc->holds[i]);
      zc_loan_drop(&loan);
    }
    mizu_shm_close(fc->holds[i], 0);
  }
  free(fc->holds);
  free(fc->hold_names);
  free(fc->cnames);
  free(fc->cname_ptrs);
  free(fc->cols);
  free(fc->names);
  free(fc->name_off);
  free(fc);
}

frame_cols *frame_cols_new(int ncols, int64_t nrow) {
  frame_cols *fc = calloc(1, sizeof(*fc));
  if (fc == NULL) return NULL;
  atomic_init(&fc->refs, 1);
  fc->ncols = ncols;
  fc->nrow = nrow;
  fc->cols = calloc((size_t) ncols, sizeof(fcol));
  fc->name_off = calloc((size_t) ncols + 1, sizeof(int32_t));
  if (fc->cols == NULL || fc->name_off == NULL) {
    free(fc->cols);
    free(fc->name_off);
    free(fc);
    return NULL;
  }
  return fc;
}

/* Narrow frames probe a stack table; wide ones an open-addressed heap table
   of twice the column count, comparing bytes on a hash hit only. */
int frame_names_dup(const frame_cols *fc) {
  enum { NARROW = 8, STACK_CAP = 16 };
  int32_t local_slots[STACK_CAP] = { 0 };
  uint64_t local_hash[NARROW];
  const size_t ncols = (size_t) fc->ncols;
  size_t cap = STACK_CAP;
  while (cap < ncols * 2) cap *= 2;
  const int heap = ncols > NARROW;
  int32_t *slots = local_slots;   /* a name's index + 1; 0 is empty */
  uint64_t *hash = local_hash;
  if (heap) {
    slots = calloc(cap, sizeof(*slots));
    hash = malloc(ncols * sizeof(*hash));
    if (slots == NULL || hash == NULL) {
      free(slots);
      free(hash);
      PyErr_NoMemory();
      return FRAME_PACK_NOMEM;
    }
  }
  int rc = FRAME_PACK_OK;
  for (size_t i = 0; i < ncols && rc == FRAME_PACK_OK; i++) {
    const char *s = fc->names + fc->name_off[i];
    const size_t len = (size_t) (fc->name_off[i + 1] - fc->name_off[i]);
    uint64_t h = 1469598103934665603ULL;   /* FNV-1a */
    for (size_t k = 0; k < len; k++) {
      h ^= (uint8_t) s[k];
      h *= 1099511628211ULL;
    }
    hash[i] = h;
    for (size_t at = (size_t) h & (cap - 1);; at = (at + 1) & (cap - 1)) {
      if (slots[at] == 0) {
        slots[at] = (int32_t) i + 1;
        break;
      }
      const size_t j = (size_t) slots[at] - 1;
      if (hash[j] == h &&
          (size_t) (fc->name_off[j + 1] - fc->name_off[j]) == len &&
          memcmp(fc->names + fc->name_off[j], s, len) == 0) {
        rc = FRAME_PACK_DUP;
        break;
      }
    }
  }
  if (heap) {
    free(slots);
    free(hash);
  }
  return rc;
}

int fcol_fixed_size(fcol_kind kind) {
  switch (kind) {
  case FCOL_F64: case FCOL_I64: case FCOL_TS: case FCOL_TD:
  case FCOL_U64: case FCOL_DATE64: return 8;
  case FCOL_I32: case FCOL_LGL: case FCOL_DATE: case FCOL_DICT: return 4;
  case FCOL_C128: return 16;
  case FCOL_U8: return 1;
  case FCOL_STR: case FCOL_STR64: return 0;
  }
  PYMIZU_ASSERT(!"unknown frame column kind");
  return 0;
}

/* The column-body byte total: the FRAMEREF gate's cheap data-size lower
   bound (directory, blobs and validity tails excluded — the MIZL write
   prices those itself). */
uint64_t frame_data_size(const frame_cols *fc) {
  uint64_t total = 0;
  for (int i = 0; i < fc->ncols; i++) {
    const fcol *c = &fc->cols[i];
    switch (c->kind) {
    case FCOL_STR:
      total += 4 * (uint64_t) (c->n + 1) + (uint64_t) c->bytes_len;
      break;
    case FCOL_DICT:
      total += 4 * (uint64_t) c->n + 4 * (uint64_t) (c->nlev + 1) +
        (uint64_t) c->bytes_len;
      break;
    case FCOL_STR64:
      total += (uint64_t) c->bytes_len;
      break;
    case FCOL_F64: case FCOL_I32: case FCOL_I64: case FCOL_U8:
    case FCOL_C128: case FCOL_LGL: case FCOL_DATE: case FCOL_TS:
    case FCOL_TD: case FCOL_U64: case FCOL_DATE64:
      total += (uint64_t) c->n * (uint64_t) fcol_fixed_size(c->kind);
      break;
    }
  }
  return total;
}

// Frame methods ---------------------------------------------------------------------

static Py_ssize_t frame_creators_live;

void mizu_py_frame_creator_begin(mizu_shm *creator) {
  PYMIZU_ASSERT(mizu_zc_refcount(creator) == 0 &&
                mizu_zc_flags(creator) == 0);
  mizu_zc_ref(creator);
  frame_creators_live++;
}

void mizu_py_frame_creator_end(mizu_shm *creator) {
  PYMIZU_ASSERT(frame_creators_live > 0);
  mizu_zc_unref(creator);
  mizu_shm_close(creator, 1);
  frame_creators_live--;
}

void mizu_py_frame_creator_adopt(PyObject *frame, mizu_shm *creator) {
  MizuFrame *f = (MizuFrame *) frame;
  PYMIZU_ASSERT(Py_TYPE(frame) == &MizuFrameType && f->creator == NULL &&
                f->loan != NULL && f->loan_root);
  f->creator = creator;
  f->creator_pid = mizu_self_pid();
}

static void Frame_dealloc(MizuFrame *self) {
  if (self->stage_exp != NULL) frame_stage_free(self->stage_exp);
  Py_CLEAR(self->row_names);
  Py_CLEAR(self->loan);
  if (self->creator != NULL && self->creator_pid == mizu_self_pid())
    mizu_py_frame_creator_end(self->creator);
  Py_CLEAR(self->r_attrs);
  if (self->fc != NULL) frame_cols_decref(self->fc);
  MizuFrameType.tp_free((PyObject *) self);
}

static PyObject *Frame_repr(MizuFrame *self) {
  return PyUnicode_FromFormat("pymizu.Frame(%lld rows x %d cols)",
                              (long long) self->fc->nrow, self->fc->ncols);
}

static Py_ssize_t Frame_len(MizuFrame *self) {
  return (Py_ssize_t) self->fc->nrow;
}

static PyObject *Frame_names(MizuFrame *self, void *Py_UNUSED(closure)) {
  frame_cols *fc = self->fc;
  PyObject *out = PyTuple_New(fc->ncols);
  if (out == NULL) return NULL;
  for (int i = 0; i < fc->ncols; i++) {
    PyObject *s = PyUnicode_DecodeUTF8(fc->names + fc->name_off[i],
                                       fc->name_off[i + 1] - fc->name_off[i],
                                       NULL);
    if (s == NULL) {
      Py_DECREF(out);
      return NULL;
    }
    PyTuple_SET_ITEM(out, i, s);
  }
  return out;
}

static PyObject *Frame_row_names_get(MizuFrame *self,
                                     void *Py_UNUSED(closure)) {
  Py_INCREF(self->row_names);
  return self->row_names;
}

static PyObject *Frame_r_attrs_get(MizuFrame *self,
                                   void *Py_UNUSED(closure)) {
  if (self->r_attrs == NULL) Py_RETURN_NONE;
  Py_INCREF(self->r_attrs);
  return self->r_attrs;
}

/* Arrow unit -> numpy datetime64/timedelta64 unit code (u/n widen). */
static const char *np_tunit(fcol_unit unit) {
  switch (unit) {
  case FCOL_UNIT_SEC: return "s";
  case FCOL_UNIT_MS: return "ms";
  case FCOL_UNIT_US: return "us";
  case FCOL_UNIT_NS: return "ns";
  }
  PYMIZU_ASSERT(!"unknown Arrow temporal unit");
  return "us";
}

static PyObject *fcol_unit_obj(fcol_unit unit) {
  const char c = (char) unit;
  return PyUnicode_FromStringAndSize(&c, 1);
}

static PyObject *fcol_to_list(const fcol *c) {
  PyObject *out = PyList_New((Py_ssize_t) c->n);
  if (out == NULL) return NULL;
  if (c->kind == FCOL_STR64) {
    mizu_mizs_geom g = mizu_mizs_geometry(c->n);
    const uint8_t *block = c->values;
    const uint8_t *validity = block + g.validity;
    const int64_t *offs = (const int64_t *) (block + g.offsets);
    const uint8_t *data = block + g.data;
    for (int64_t i = 0; i < c->n; i++) {
      PyObject *s;
      if (!(validity[i / 8] & (1u << (i % 8)))) {
        Py_INCREF(Py_None);
        s = Py_None;
      } else {
        int64_t lo = offs[i], hi = offs[i + 1];
        if (lo < 0 || hi < lo || hi > c->bytes_len) {
          Py_DECREF(out);
          PyErr_SetString(MizuError, "pymizu: invalid string data in "
                          "shared region");
          return NULL;
        }
        s = PyUnicode_DecodeUTF8((const char *) data + lo,
                                 (Py_ssize_t) (hi - lo), NULL);
        if (s == NULL) {
          Py_DECREF(out);
          return NULL;
        }
      }
      PyList_SET_ITEM(out, (Py_ssize_t) i, s);
    }
    return out;
  }
  if (c->kind == FCOL_STR) {
    const int32_t *offs = (const int32_t *) c->values;
    for (int64_t i = 0; i < c->n; i++) {
      PyObject *s;
      if (c->valid != NULL && !bitmap_at(c->valid, i)) {
        Py_INCREF(Py_None);
        s = Py_None;
      } else {
        s = PyUnicode_DecodeUTF8((const char *) c->bytes + offs[i],
                                 offs[i + 1] - offs[i], NULL);
        if (s == NULL) {
          Py_DECREF(out);
          return NULL;
        }
      }
      PyList_SET_ITEM(out, (Py_ssize_t) i, s);
    }
    return out;
  }
  /* FCOL_DICT */
  const int32_t *codes = (const int32_t *) c->values;
  for (int64_t i = 0; i < c->n; i++) {
    PyObject *s;
    /* the bitmap is authoritative (an adopted column's codes at null
       slots are unspecified); the sentinel is the owned invariant */
    if ((c->valid != NULL && !bitmap_at(c->valid, i)) ||
        codes[i] == MIZU_NA_INT32) {
      Py_INCREF(Py_None);
      s = Py_None;
    } else {
      int32_t k = c->codes1 ? codes[i] - 1 : codes[i];
      if (k < 0 || k >= c->nlev) {
        Py_DECREF(out);
        PyErr_SetString(MizuError, "pymizu: corrupt or newer region "
                        "(a factor code outside the levels)");
        return NULL;
      }
      s = PyUnicode_DecodeUTF8((const char *) c->bytes + c->lev_off[k],
                               c->lev_off[k + 1] - c->lev_off[k], NULL);
      if (s == NULL) {
        Py_DECREF(out);
        return NULL;
      }
    }
    PyList_SET_ITEM(out, (Py_ssize_t) i, s);
  }
  return out;
}

/* An owned (lazily built) bitmap is not the region's — the view re-scans. */
static mizu_py_validity fcol_view_valid(const fcol *c) {
  if (c->valid != NULL && !c->valid_owned)
    return mizu_py_validity_section(c->valid, c->vnulls);
  if (c->known_free) return mizu_py_validity_known_free();
  return mizu_py_validity_lazy();
}

/* to_dict's column object: a borrowed fixed-width column wraps as a view
   over the region (owner/loan the frame's anchor); the rest copy. A
   remote column borrows a region the frame's anchor does not cover: the
   wrap rides a fresh open of the referenced region (the copy tiers the
   fallback on a gone one). */
static PyObject *fcol_to_obj(const fcol *c, PyObject *owner,
                             PyObject *loan) {
  uint64_t n = (uint64_t) c->n;
  const int type = c->borrowed ? fcol_type_of(c->kind) : 0;
  if (type != 0) {
    const mizu_py_validity validity = fcol_view_valid(c);
    const Py_ssize_t nbytes =
      (Py_ssize_t) c->n * (Py_ssize_t) mizu_type_elt_size(type);
    if (c->hold != NULL) {
      PyObject *v = mizu_py_view_borrow_remote(c->hold, c->values, validity,
                                               nbytes, type);
      if (v != NULL) return v;
      PyErr_Clear();   /* a gone referenced region: the copy forms below */
    } else {
      return mizu_py_view_borrow(owner, loan, c->values, nbytes, type,
                                 validity);
    }
  }
  switch (c->kind) {
  case FCOL_F64:
    return ixr_masked_f64(c->values, c->valid, n);
  case FCOL_I32:
    return ixr_masked_i32(c->values, c->valid, n);
  case FCOL_I64:
    return ixr_masked_i64(c->values, c->valid, n);
  case FCOL_U64:
    return ixr_masked_u64(c->values, c->valid, n);
  case FCOL_U8:
    return ixr_vec_raw(IXR_DT_U8, c->values, n, 1);
  case FCOL_C128:
    return ixr_vec_raw(IXR_DT_C128, c->values, n, 16);
  case FCOL_LGL: {
    PyObject *np = mizu_py_numpy_module();
    if (np == NULL) return ixr_memoryview(c->values, (size_t) c->n * 4);
    if (span_has_na32(c->values, (size_t) c->n))
      return ixr_vec_conv(IXR_DT_I32, c->values, n, 4, NULL, NULL);
    i32_span s = { c->values, n };
    return ixr_vec_conv(IXR_DT_BOOL, c->values, n, 1, conv_lgl_bool, &s);
  }
  case FCOL_STR:
  case FCOL_STR64:
  case FCOL_DICT:
    return fcol_to_list(c);
  case FCOL_DATE: {
    PyObject *np = mizu_py_numpy_module();
    if (np == NULL) {
      PyErr_SetString(MizuError, "pymizu: a Date column needs numpy for "
                      "to_dict() (install it)");
      return NULL;
    }
    return ixr_masked_days(c->values, c->valid, n);
  }
  case FCOL_DATE64: {
    PyObject *np = mizu_py_numpy_module();
    if (np == NULL) {
      PyErr_SetString(MizuError, "pymizu: a Date column needs numpy for "
                      "to_dict() (install it)");
      return NULL;
    }
    return ixr_masked_date64(c->values, c->valid, n);
  }
  case FCOL_TS: {
    PyObject *np = mizu_py_numpy_module();
    if (np == NULL) {
      PyErr_SetString(MizuError, "pymizu: a POSIXct column needs numpy "
                      "for to_dict() (install it)");
      return NULL;
    }
    char dt[24];
    snprintf(dt, sizeof dt, "datetime64[%s]", np_tunit(c->unit));
    return ixr_masked_us(dt, c->values, c->valid, n);
  }
  case FCOL_TD: {
    PyObject *np = mizu_py_numpy_module();
    if (np == NULL) {
      PyErr_SetString(MizuError, "pymizu: a difftime column needs numpy "
                      "for to_dict() (install it)");
      return NULL;
    }
    char dt[24];
    snprintf(dt, sizeof dt, "timedelta64[%s]", np_tunit(c->unit));
    return ixr_masked_us(dt, c->values, c->valid, n);
  }
  }
  PyErr_SetString(MizuError, "pymizu: unknown frame column kind");
  return NULL;
}

PyDoc_STRVAR(frame_to_dict_doc,
"to_dict() -> dict\n\n\
The frame as a dict of columns: numpy arrays for numeric columns (or\n\
memoryviews without numpy), datetime64 for Date / POSIXct, and\n\
list[str | None] for string and factor columns. Complex columns carry\n\
complex128 here (the Arrow export has no complex type).");

static PyObject *Frame_to_dict(MizuFrame *self, PyObject *Py_UNUSED(a)) {
  frame_cols *fc = self->fc;
  PyObject *owner = self->loan != NULL ? mizu_py_loan_owner_borrowed(self->loan) :
    NULL;
  PyObject *out = PyDict_New();
  if (out == NULL) return NULL;
  for (int i = 0; i < fc->ncols; i++) {
    PyObject *v = fcol_to_obj(&fc->cols[i], owner, self->loan);
    if (v == NULL) {
      Py_DECREF(out);
      return NULL;
    }
    PyObject *k = PyUnicode_DecodeUTF8(fc->names + fc->name_off[i],
                                       fc->name_off[i + 1] - fc->name_off[i],
                                       NULL);
    if (k == NULL || PyDict_SetItem(out, k, v) < 0) {
      Py_XDECREF(k);
      Py_DECREF(v);
      Py_DECREF(out);
      return NULL;
    }
    Py_DECREF(k);
    Py_DECREF(v);
  }
  return out;
}

PyDoc_STRVAR(frame_column_doc,
"_column(i) -> object\n\n\
Column i in its to_dict() form, built on this call alone: the map's\n\
per-element accessor (facade use only).");

static PyObject *Frame_column(MizuFrame *self, PyObject *arg) {
  const Py_ssize_t i = PyNumber_AsSsize_t(arg, PyExc_IndexError);
  if (i == -1 && PyErr_Occurred()) return NULL;
  const frame_cols *fc = self->fc;
  if (i < 0 || i >= fc->ncols) {
    PyErr_SetString(PyExc_IndexError,
                    "pymizu: frame column index out of range");
    return NULL;
  }
  PyObject *owner = self->loan != NULL ?
    mizu_py_loan_owner_borrowed(self->loan) : NULL;
  return fcol_to_obj(&fc->cols[i], owner, self->loan);
}

/* The STR64 column's one pre-export pass: span bounds and the encoding
   bytes (a latin1/bytes element declines, naming its index; CE_NATIVE
   spans UTF-8-validate — the sender's MIZS filter keeps one off this
   path, a defense), fused with the null count. */
static int64_t fcol_str64_check(fcol *c) {
  mizu_mizs_geom g = mizu_mizs_geometry(c->n);
  const uint8_t *block = c->values;
  const uint8_t *validity = block + g.validity;
  const int64_t *offs = (const int64_t *) (block + g.offsets);
  const uint8_t *enc = block + g.encoding;
  const uint8_t *data = block + g.data;
  const int64_t str_bytes = c->bytes_len;
  int64_t nulls = 0;
  for (int64_t i = 0; i < c->n; i++) {
    if (!(validity[i / 8] & (1u << (i % 8)))) {
      nulls++;
      continue;
    }
    int64_t lo = offs[i], hi = offs[i + 1];
    if (lo < 0 || hi < lo || hi > str_bytes) {
      PyErr_SetString(MizuError,
                      "pymizu: invalid string data in shared region");
      return -1;
    }
    if (enc[i] == MIZU_CE_LATIN1 || enc[i] == MIZU_CE_BYTES) {
      PyErr_Format(MizuError,
                   "pymizu: string %lld has an encoding that does not "
                   "cross to Arrow (latin1/bytes)", (long long) i);
      return -1;
    }
    if (enc[i] == MIZU_CE_NATIVE &&
        !mizu_ix_utf8_valid(data + lo, (size_t) (hi - lo))) {
      PyErr_Format(MizuError,
                   "pymizu: string %lld is not valid UTF-8",
                   (long long) i);
      return -1;
    }
  }
  c->enc_ok = 1;
  return nulls;
}

/* The validity bitmap + (for LGL) the bit-packed values + (for a
   region-borrowed DICT) the 0-based codes, built lazily at the export.
   Null counts are never re-walked: a recorded vnulls serves (every bitmap
   producer stores it — the region read, the adoption, the copy builds,
   the first STR64 check and the scan below), and the scan's clean verdict
   memoizes as known_free. wide (the public export's form) also widens a
   copy-backed string column's offsets to i64, once: every Frame string
   column then leaves as large_utf8, whether it borrows a region's MIZS
   block (STR64) or holds its own copy. Runs under the GIL. Returns the
   null count, -1 on OOM. */
static int64_t fcol_ensure_export(fcol *c, int wide) {
  int64_t n = c->n, nulls = 0;
  if (c->kind == FCOL_U8) return 0;
  if (c->kind == FCOL_STR64) {
    if (!c->enc_ok) {
      int64_t nn = fcol_str64_check(c);
      if (nn < 0) return -1;
      fcol_set_valid(c, c->valid, nn);
    }
    return c->vnulls;
  }
  if (c->valid != NULL) {
    nulls = c->vnulls;
  } else if (!c->known_free) {
    uint8_t *valid = calloc(((size_t) n + 7) / 8, 1);
    if (valid == NULL) return -1;
    int any = 0;
    for (int64_t i = 0; i < n; i++) {
      int na;
      switch (c->kind) {
      case FCOL_F64: {
        uint64_t b;
        memcpy(&b, c->values + 8 * i, 8);
        na = mizu_ext_na_real_bits(b);
        break;
      }
      case FCOL_I64: case FCOL_TS: case FCOL_TD: case FCOL_DATE64: {
        int64_t v;
        memcpy(&v, c->values + 8 * i, 8);
        na = v == MIZU_NA_INT64;
        break;
      }
      case FCOL_U64:
        na = 0;   /* verbatim uint64: INT64_MIN-pattern lanes are values */
        break;
      case FCOL_U8: case FCOL_C128: case FCOL_STR64:
        PYMIZU_ASSERT(!"column kind has no scalar NA scan");
        na = 0;
        break;
      case FCOL_I32: case FCOL_LGL: case FCOL_STR: case FCOL_DICT:
      case FCOL_DATE: {
        int32_t v;
        memcpy(&v, c->values + 4 * i, 4);
        na = v == MIZU_NA_INT32;
        break;
      }
      }
      if (na) {
        nulls++;
        any = 1;
      } else {
        valid[i >> 3] |= 1 << (i & 7);
      }
    }
    if (!any) {
      free(valid);
      valid = NULL;
      /* a clean scan's verdict memoizes like the region's {0, -1}: every
         later export (each send re-exports) skips the per-element walk */
      c->known_free = 1;
    } else {
      fcol_set_valid(c, valid, nulls);
      c->valid_owned = 1;
    }
  }
  /* the bit-packed values build at export, nulls or not */
  if (c->kind == FCOL_LGL && c->bits == NULL) {
    c->bits = calloc(((size_t) n + 7) / 8, 1);
    if (c->bits == NULL) return -1;
    const int32_t *v = (const int32_t *) c->values;
    for (int64_t i = 0; i < n; i++)
      if ((c->valid == NULL || bitmap_at(c->valid, i)) && v[i] != 0)
        c->bits[i >> 3] |= 1 << (i & 7);
  }
  if (c->kind == FCOL_DICT && c->codes1 && c->codes0 == NULL) {
    c->codes0 = malloc((size_t) (n != 0 ? n : 1) * 4);
    if (c->codes0 == NULL) return -1;
    const int32_t *v = (const int32_t *) c->values;
    for (int64_t i = 0; i < n; i++) {
      if (v[i] == MIZU_NA_INT32 && !c->known_free) {
        c->codes0[i] = MIZU_NA_INT32;
      } else if (v[i] < 1 || (int64_t) v[i] > c->nlev) {
        /* an NA code under a known-NA-free stamp is a torn writer's: the
           bitmap that would carry it was never written */
        PyErr_SetString(MizuError, "pymizu: corrupt or newer region "
                        "(a factor code outside the levels)");
        return -1;
      } else {
        c->codes0[i] = v[i] - 1;
      }
    }
  }
  if (wide && c->kind == FCOL_STR && c->offs64 == NULL) {
    int64_t *w = malloc(((size_t) n + 1) * sizeof(int64_t));
    if (w == NULL) return -1;
    const int32_t *o = (const int32_t *) c->values;
    for (int64_t i = 0; i <= n; i++) w[i] = o[i];
    c->offs64 = w;
  }
  return nulls;
}

// The Frame's Arrow export ------------------------------------------------------------

enum { FRAME_FMT_MAX = 64 };
MIZU_STATIC_ASSERT(sizeof(((fcol *) 0)->tz) + sizeof("ts?:") <= FRAME_FMT_MAX,
                   "a timestamp format fits its carved storage");

/* The carve shared by the public export and the stage cache: one block
   holds every per-column Arrow struct (col_s anchors it). */
typedef struct {
  ArrowSchema *col_s;       /* [ncols] — the carved block's anchor */
  ArrowSchema **col_s_ptr;  /* [ncols] */
  ArrowSchema *dict_s;      /* [ncols], DICT columns only */
  ArrowArray *col_a;        /* [ncols] */
  ArrowArray **col_a_ptr;   /* [ncols] */
  ArrowArray *dict_a;       /* [ncols], DICT columns only */
  const void **bufs;        /* [3 * ncols] */
  const void **dict_bufs;   /* [3 * ncols] */
  char (*fmts)[FRAME_FMT_MAX]; /* [ncols] */
} frame_arrow_carve;

static size_t frame_arrow_carve_size(int ncols) {
  return (size_t) ncols *
    (2 * sizeof(ArrowSchema) + sizeof(ArrowSchema *) +
     2 * sizeof(ArrowArray) + sizeof(ArrowArray *) + 6 * sizeof(void *) +
     FRAME_FMT_MAX);
}

static void frame_arrow_carve_init(frame_arrow_carve *cv, uint8_t *blk,
                                   int ncols) {
  const size_t nn = (size_t) ncols;
  cv->col_s = (ArrowSchema *) blk;
  cv->col_s_ptr = (ArrowSchema **) (cv->col_s + nn);
  cv->dict_s = (ArrowSchema *) (cv->col_s_ptr + nn);
  cv->col_a = (ArrowArray *) (cv->dict_s + nn);
  cv->col_a_ptr = (ArrowArray **) (cv->col_a + nn);
  cv->dict_a = (ArrowArray *) (cv->col_a_ptr + nn);
  cv->bufs = (const void **) (cv->dict_a + nn);
  cv->dict_bufs = (const void **) (cv->bufs + 3 * nn);
  cv->fmts = (char (*)[FRAME_FMT_MAX]) (cv->dict_bufs + 3 * nn);
}

/* The root + per-column fill shared by the public export and the stage
   cache: nulls the fcol_ensure_export counts, delta the rebase for a
   borrowed column's region pointers (0 reads the frame's own mapping).
   wide is the public export's form: a copy-backed string column leaves as
   large_utf8 off its widened offsets (fcol_ensure_export built offs64),
   the type a region-backed one has; the stage cache keeps the i32 offsets
   it writes from. Releases stay NULL — the serving layer stamps them per
   handout. */
static void frame_arrow_fill(const frame_cols *fc, const int64_t *nulls,
                             ptrdiff_t delta, const frame_arrow_carve *cv,
                             ArrowSchema *root_s, ArrowArray *root_a,
                             const void **root_buf, int wide) {
  const int ncols = fc->ncols;
  root_s->format = "+s";
  root_s->name = "";
  root_s->flags = 0;
  root_s->n_children = ncols;
  root_s->children = cv->col_s_ptr;
  root_s->release = NULL;
  root_buf[0] = NULL;
  root_a->length = fc->nrow;
  root_a->null_count = 0;
  root_a->offset = 0;
  root_a->n_buffers = 1;
  root_a->buffers = root_buf;
  root_a->n_children = ncols;
  root_a->children = cv->col_a_ptr;
  root_a->release = NULL;
  for (int i = 0; i < ncols; i++) {
    fcol *c = &fc->cols[i];
    ArrowSchema *s = &cv->col_s[i];
    ArrowArray *a = &cv->col_a[i];
    cv->col_s_ptr[i] = s;
    cv->col_a_ptr[i] = a;
    const void **bufs = &cv->bufs[3 * i];
    const char *fmt;
    switch (c->kind) {
    case FCOL_F64: fmt = "g"; break;
    case FCOL_I32: fmt = "i"; break;
    case FCOL_I64: fmt = "l"; break;
    case FCOL_U64: fmt = "L"; break;
    case FCOL_U8: fmt = "C"; break;
    case FCOL_LGL: fmt = "b"; break;
    case FCOL_STR: fmt = wide ? "U" : "u"; break;
    case FCOL_STR64: fmt = "U"; break;
    case FCOL_DICT: fmt = "i"; break;
    case FCOL_DATE: fmt = "tdD"; break;
    case FCOL_DATE64: fmt = "tdm"; break;
    case FCOL_TD:
      fmt = cv->fmts[i];
      snprintf(cv->fmts[i], FRAME_FMT_MAX, "tD%c", c->unit);
      break;
    case FCOL_TS:
      fmt = cv->fmts[i];
      snprintf(cv->fmts[i], FRAME_FMT_MAX, "ts%c:%s", c->unit, c->tz);
      break;
    case FCOL_C128:
      PYMIZU_ASSERT(!"complex columns have no Arrow export");
      fmt = "g";
      break;
    }
    s->format = fmt;
    s->name = fc->cname_ptrs[i];
    s->flags = MIZU_ARROW_FLAG_NULLABLE |
      (c->kind == FCOL_DICT && c->ordered ?
       MIZU_ARROW_FLAG_DICTIONARY_ORDERED : 0);
    s->n_children = 0;
    s->release = NULL;
    a->length = c->n;
    a->null_count = nulls[i];   /* 0 pairs with a NULL bitmap */
    a->offset = 0;
    a->buffers = bufs;
    a->n_children = 0;
    a->release = NULL;
    /* a borrowed column's region pointers rebase onto the serving
       mapping (an owned product — the lazy bitmap, the codes shift, the
       bit-pack — does not). A remote column borrows its hold's region,
       not the frame's: no rebase — the fc reference pins the hold
       through the serving layer's release chain. */
    const uint8_t *vals = c->values;
    const uint8_t *vld = c->valid;
    if (c->borrowed && c->hold == NULL) {
      vals += delta;
      if (vld != NULL && !c->valid_owned) vld += delta;
    }
    bufs[0] = vld;
    switch (c->kind) {
    case FCOL_STR:
      a->n_buffers = 3;
      bufs[1] = wide ? (const void *) c->offs64 : (const void *) c->values;
      bufs[2] = c->bytes;
      break;
    case FCOL_STR64: {
      mizu_mizs_geom g = mizu_mizs_geometry(c->n);
      a->n_buffers = 3;
      bufs[0] = vals + g.validity;
      bufs[1] = vals + g.offsets;
      bufs[2] = vals + g.data;
      break;
    }
    case FCOL_LGL:
      a->n_buffers = 2;
      bufs[1] = c->bits;
      break;
    case FCOL_DICT: {
      a->n_buffers = 2;
      bufs[1] = c->codes1 ? (const void *) c->codes0 : (const void *) vals;
      ArrowSchema *ds = &cv->dict_s[i];
      ArrowArray *da = &cv->dict_a[i];
      ds->format = "u";
      ds->name = "";
      ds->flags = 0;
      ds->n_children = 0;
      ds->release = NULL;
      s->dictionary = ds;
      const void **dbufs = &cv->dict_bufs[3 * i];
      dbufs[0] = NULL;
      dbufs[1] = c->lev_off;
      dbufs[2] = c->bytes;
      da->length = c->nlev;
      da->null_count = 0;
      da->offset = 0;
      da->n_buffers = 3;
      da->buffers = dbufs;
      da->n_children = 0;
      da->release = NULL;
      a->dictionary = da;
      break;
    }
    default:
      a->n_buffers = 2;
      bufs[1] = vals;
      break;
    }
  }
}

/* The exported stream: one struct batch over the column buffers. The
   holder (frame_export) is refcounted between the stream and every
   exported schema/array struct (their release callbacks decref it — pure
   C, callable from any thread). */
typedef struct frame_export {
  _Atomic size_t refs;
  frame_cols *fc;
  int schema_taken;
  int served;
  int released;             /* the stream's own release obligation */
  char err[160];            /* get_last_error's text */
  mizu_shm *acq;            /* a region-backed frame's own acquisition
                               (one fresh mapping + counted loan per
                               export, as __arrow_c_array__'s) */
  long acq_pid;
  ptrdiff_t acq_delta;      /* its mapping minus the frame's (the rebase) */
  ArrowSchema root_s;
  ArrowArray root_a;
  const void *root_buf[1];
  frame_arrow_carve cv;
} frame_export;

/* The exported capsule holds a bare ArrowArrayStream whose private_data
   is the frame_export: every callback — the stream's own release
   included — works through the holder, never through a shell. The holder
   pins one reference to the capsule itself (dropped by fx_capsule_free),
   so it outlives every callback whatever the consumer's move/drop order;
   the stream struct is the capsule's and freed by the destructor alone. */


static void frame_export_destroy(const void *owner) {
  frame_export *ex = (frame_export *) owner;
  PYMIZU_ASSERT(atomic_load_explicit(&ex->refs, memory_order_acquire) == 0);
  if (ex->acq != NULL) {
    mizu_py_debug_span_remove(mizu_shm_addr(ex->acq));
    if (ex->acq_pid == mizu_self_pid()) {
      zc_loan loan;
      zc_loan_init(&loan, ex->acq);
      zc_loan_drop(&loan);
    }
    mizu_shm_close(ex->acq, 0);
  }
  frame_cols_decref(ex->fc);
  free(ex->cv.col_s);   /* the carved block's anchor (every per-column array) */
  free(ex);
}

static void frame_export_decref(frame_export *ex) {
  if (atomic_fetch_sub_explicit(&ex->refs, 1, memory_order_acq_rel) != 1)
    return;
  pymizu_shmframe_pv_unregister(ex, frame_export_destroy);
}

/* The C Data Interface's release discipline: the consumer releases the
   struct it received (the root); children and dictionaries ride the
   parent's release. Each struct's callback is still idempotent (a
   consumer that releases children itself finds release NULL). */
static void fx_schema_release(ArrowSchema *s) {
  frame_export *ex = (frame_export *) s->private_data;
  s->release = NULL;
  for (int64_t i = 0; i < s->n_children; i++)
    if (s->children[i]->release != NULL)
      s->children[i]->release(s->children[i]);
  if (s->dictionary != NULL && s->dictionary->release != NULL)
    s->dictionary->release(s->dictionary);
  frame_export_decref(ex);
}

static void fx_array_release(ArrowArray *a) {
  frame_export *ex = (frame_export *) a->private_data;
  a->release = NULL;
  for (int64_t i = 0; i < a->n_children; i++)
    if (a->children[i]->release != NULL)
      a->children[i]->release(a->children[i]);
  if (a->dictionary != NULL && a->dictionary->release != NULL)
    a->dictionary->release(a->dictionary);
  frame_export_decref(ex);
}

static int fx_get_schema(ArrowArrayStream *st, ArrowSchema *out) {
  frame_export *ex = (frame_export *) st->private_data;
  if (ex->schema_taken) {
    snprintf(ex->err, sizeof(ex->err), "the schema was already served");
    return -1;
  }
  ex->schema_taken = 1;
  int ncols = ex->fc->ncols;
  *out = ex->root_s;
  out->release = fx_schema_release;
  out->private_data = ex;
  atomic_fetch_add_explicit(&ex->refs, 1, memory_order_relaxed);
  for (int i = 0; i < ncols; i++) {
    out->children[i]->release = fx_schema_release;
    out->children[i]->private_data = ex;
    atomic_fetch_add_explicit(&ex->refs, 1, memory_order_relaxed);
    if (out->children[i]->dictionary != NULL) {
      out->children[i]->dictionary->release = fx_schema_release;
      out->children[i]->dictionary->private_data = ex;
      atomic_fetch_add_explicit(&ex->refs, 1, memory_order_relaxed);
    }
  }
  return 0;
}

static int fx_get_next(ArrowArrayStream *st, ArrowArray *out) {
  frame_export *ex = (frame_export *) st->private_data;
  if (ex->served) {
    memset(out, 0, sizeof(*out));
    return 0;
  }
  ex->served = 1;
  int ncols = ex->fc->ncols;
  *out = ex->root_a;
  out->release = fx_array_release;
  out->private_data = ex;
  atomic_fetch_add_explicit(&ex->refs, 1, memory_order_relaxed);
  for (int i = 0; i < ncols; i++) {
    out->children[i]->release = fx_array_release;
    out->children[i]->private_data = ex;
    atomic_fetch_add_explicit(&ex->refs, 1, memory_order_relaxed);
    if (out->children[i]->dictionary != NULL) {
      out->children[i]->dictionary->release = fx_array_release;
      out->children[i]->dictionary->private_data = ex;
      atomic_fetch_add_explicit(&ex->refs, 1, memory_order_relaxed);
    }
  }
  return 0;
}

static const char *fx_get_last_error(ArrowArrayStream *st) {
  return ((frame_export *) st->private_data)->err;
}

/* The stream's release: idempotent; nulls the release field (the
   consumer-side cleanup check) and drops both of the holder's initial
   references (the stream's and the capsule's) — after a proper move the
   capsule's destructor can no longer reach the holder through a
   zeroed private_data, so the release call is the one place that can. */
static void fx_stream_release(ArrowArrayStream *st) {
  frame_export *ex = (frame_export *) st->private_data;
  st->release = NULL;
  if (ex->released) return;
  ex->released = 1;
  frame_export_decref(ex);   /* the stream's own reference */
  frame_export_decref(ex);   /* the capsule's */
}

/* The backstop for an unconsumed stream: a moved stream has its release
   field zeroed by the consumer (and its private_data may be zeroed too),
   so a NULL release means the consumer owns the release obligation and
   the destructor frees only the struct. */
static void fx_capsule_free(PyObject *cap) {
  ArrowArrayStream *st = (ArrowArrayStream *) PyCapsule_GetPointer(
    cap, "arrow_array_stream");
  if (st == NULL) {
    PyErr_Clear();
    return;
  }
  if (st->release != NULL && st->private_data != NULL) {
    frame_export *ex = (frame_export *) st->private_data;
    if (!ex->released) fx_stream_release(st);
  }
  free(st);
}

PyDoc_STRVAR(frame_arrow_stream_doc,
"__arrow_c_stream__(requested_schema=None) -> capsule\n\n\
The Arrow C Stream Interface export: the frame as one struct batch.\n\
Consumers take it in one line: pl.from_arrow(f), pa.table(f), or\n\
pd.DataFrame.from_arrow(f). A complex column raises (no Arrow type).");

/* Runs under the GIL (the export entry), so the lazy check needs no lock. */
static int frame_cols_cnames(frame_cols *fc) {
  if (fc->cname_ptrs != NULL) return 0;
  const int ncols = fc->ncols;
  char *store = malloc((size_t) fc->name_off[ncols] + (size_t) ncols);
  char **ptrs = calloc((size_t) ncols, sizeof(char *));
  if (store == NULL || ptrs == NULL) {
    free(store);
    free(ptrs);
    return -1;
  }
  char *p = store;
  for (int i = 0; i < ncols; i++) {
    int32_t len = fc->name_off[i + 1] - fc->name_off[i];
    memcpy(p, fc->names + fc->name_off[i], (size_t) len);
    p[len] = '\0';
    ptrs[i] = p;
    p += len + 1;
  }
  fc->cnames = store;
  fc->cname_ptrs = ptrs;
  return 0;
}

PyObject *Frame_arrow_c_stream(MizuFrame *self, PyObject *args,
                                      PyObject *kw) {
  static char *kwlist[] = { "requested_schema", NULL };
  PyObject *req = Py_None;
  if (!PyArg_ParseTupleAndKeywords(args, kw, "|O:__arrow_c_stream__",
                                   kwlist, &req))
    return NULL;
  (void) req;   /* schema negotiation: the one schema is offered */
  frame_cols *fc = self->fc;
  int ncols = fc->ncols;
  int64_t *nulls = calloc((size_t) ncols, sizeof(int64_t));
  if (nulls == NULL) return PyErr_NoMemory();
  for (int i = 0; i < ncols; i++) {
    if (fc->cols[i].kind == FCOL_C128) {
      free(nulls);
      PyErr_Format(MizuError, "pymizu: a complex column has no Arrow "
                   "type (column '%.*s')",
                   (int) (fc->name_off[i + 1] - fc->name_off[i]),
                   fc->names + fc->name_off[i]);
      return NULL;
    }
    int64_t nn = fcol_ensure_export(&fc->cols[i], 1);
    if (nn < 0) {
      free(nulls);
      if (!PyErr_Occurred()) PyErr_NoMemory();
      return NULL;
    }
    nulls[i] = nn;
  }
  frame_export *ex = calloc(1, sizeof(*ex));
  ArrowArrayStream *st = calloc(1, sizeof(*st));
  if (ex == NULL || st == NULL) {
    free(ex);
    free(st);
    free(nulls);
    return PyErr_NoMemory();
  }
  atomic_init(&ex->refs, 2);   /* the capsule's + the stream's release */
  ex->fc = fc;
  atomic_fetch_add_explicit(&fc->refs, 1, memory_order_relaxed);
  if (self->loan != NULL) {
    /* the region-backed export's own mapping and counted loan, so the
       exported arrays stay valid past the frame's death (the release
       callbacks subs and unmap, pure C with no GIL) */
    mizu_shm *oshm = mizu_py_loan_shm(self->loan);
    mizu_shm *acq = NULL;
    if (oshm == NULL ||
        mizu_shm_open_view(&acq, mizu_shm_name(oshm)) != MIZU_OK) {
      PyErr_SetString(MizuError, oshm == NULL ?
                      "pymizu: the frame has no region" :
                      mizu_last_error_message());
      free(nulls);
      frame_export_decref(ex);
      frame_export_decref(ex);
      free(st);
      return NULL;
    }
    ex->acq = acq;
    ex->acq_pid = mizu_self_pid();
    ex->acq_delta = (const uint8_t *) mizu_shm_addr(acq) -
      (const uint8_t *) mizu_shm_addr(oshm);
    mizu_py_debug_span_add(mizu_shm_addr(acq), mizu_shm_size(acq));
  }
  uint8_t *blk = calloc(1, frame_arrow_carve_size(ncols));
  if (blk == NULL) {
    free(nulls);
    frame_export_decref(ex);
    frame_export_decref(ex);
    free(st);
    return PyErr_NoMemory();
  }
  frame_arrow_carve_init(&ex->cv, blk, ncols);
  if (frame_cols_cnames(fc) < 0) {
    free(nulls);
    frame_export_decref(ex);
    frame_export_decref(ex);
    free(st);
    return PyErr_NoMemory();
  }
  frame_arrow_fill(fc, nulls, ex->acq_delta, &ex->cv, &ex->root_s,
                   &ex->root_a, ex->root_buf, 1);
  free(nulls);
  st->get_schema = fx_get_schema;
  st->get_next = fx_get_next;
  st->get_last_error = fx_get_last_error;
  st->release = fx_stream_release;
  st->private_data = ex;
  /* a nested Frame's acquisition is the outer tree, not a frame region */
  if (ex->acq != NULL && self->loan_root)
    pymizu_shmframe_pv_register(ex->acq, ncols, fc->cname_ptrs, ex->cv.col_s,
                                ex->cv.col_a, ex);
  PyObject *cap = PyCapsule_New(st, "arrow_array_stream", fx_capsule_free);
  if (cap == NULL) {
    fx_stream_release(st);
    free(st);
  }
  return cap;
}

// The cached stage construction ---------------------------------------------------------

/* The same-language stage's pulled state: the root schema and one batch
   over the frame's own mapping — no fresh open, counted loan, or
   provenance record per send. The internal stage borrows the frame's
   mapping (the frame outlives the synchronous stage), and dropping the
   registry round-trip is behavior-preserving: same-language sends never
   consult it, and the foreign front-end registers at its own export. */
typedef struct frame_stage {
  frame_cols *fc;         /* pins the columns (and the remote holds) */
  ArrowSchema root_s;
  ArrowArray root_a;
  const void *root_buf[1];
  frame_arrow_carve cv;
} frame_stage;

static void frame_stage_free(frame_stage *se) {
  if (se->fc != NULL) frame_cols_decref(se->fc);
  free(se->cv.col_s);
  free(se);
}

static frame_stage *frame_stage_build(MizuFrame *f) {
  frame_cols *fc = f->fc;
  const int ncols = fc->ncols;
  int64_t *nulls = calloc((size_t) ncols, sizeof(int64_t));
  frame_stage *se = calloc(1, sizeof(*se));
  if (nulls == NULL || se == NULL) {
    free(nulls);
    free(se);
    PyErr_NoMemory();
    return NULL;
  }
  for (int i = 0; i < ncols; i++) {
    if (fc->cols[i].kind == FCOL_C128) {
      PyErr_Format(MizuError, "pymizu: a complex column has no Arrow "
                   "type (column '%.*s')",
                   (int) (fc->name_off[i + 1] - fc->name_off[i]),
                   fc->names + fc->name_off[i]);
      goto fail;
    }
    int64_t nn = fcol_ensure_export(&fc->cols[i], 0);
    if (nn < 0) {
      if (!PyErr_Occurred()) PyErr_NoMemory();
      goto fail;
    }
    nulls[i] = nn;
  }
  {
    uint8_t *blk = calloc(1, frame_arrow_carve_size(ncols));
    if (blk == NULL) {
      PyErr_NoMemory();
      goto fail;
    }
    frame_arrow_carve_init(&se->cv, blk, ncols);
  }
  if (frame_cols_cnames(fc) < 0) {
    PyErr_NoMemory();
    goto fail;
  }
  /* delta 0: the buffers read the frame's own mapping in place */
  frame_arrow_fill(fc, nulls, 0, &se->cv, &se->root_s, &se->root_a,
                   se->root_buf, 0);
  se->fc = fc;
  atomic_fetch_add_explicit(&fc->refs, 1, memory_order_relaxed);
  free(nulls);
  return se;
fail:
  free(nulls);
  frame_stage_free(se);
  return NULL;
}

int frame_stage_fill(MizuFrame *f, ArrowSchema *schema_out,
                     ArrowArray *batch_out) {
  if (f->stage_exp == NULL) {
    f->stage_exp = frame_stage_build(f);
    if (f->stage_exp == NULL) return -1;
  }
  *schema_out = f->stage_exp->root_s;
  *batch_out = f->stage_exp->root_a;
  return 0;
}

// The Frame's pickle form -------------------------------------------------------------

/* Lanes 64k onward of an n-lane bitmap, a set bit per null lane. */
static inline uint64_t bitmap_null_word(const uint8_t *bm, int64_t n,
                                        int64_t k) {
  const int64_t lanes = n - 64 * k, bytes = (lanes + 7) / 8;
  PYMIZU_ASSERT(k >= 0 && lanes > 0);
  uint64_t w = 0;
  memcpy(&w, bm + 8 * k, bytes >= 8 ? 8 : (size_t) bytes);
  w = ~w;
  return lanes >= 64 ? w : w & ((UINT64_C(1) << lanes) - 1);
}

static int64_t bitmap_nulls(const uint8_t *bm, int64_t n) {
  int64_t nulls = 0;
  for (int64_t k = 0; 64 * k < n; k++)
    nulls += __builtin_popcountll(bitmap_null_word(bm, n, k));
  return nulls;
}

/* Runs body with lane i at each null lane of an n-lane bitmap. */
#define BITMAP_EACH_NULL(bm, n, i, body)                                  \
  for (int64_t k_ = 0; 64 * k_ < (n); k_++)                               \
    for (uint64_t w_ = bitmap_null_word((bm), (n), k_); w_ != 0;          \
         w_ &= w_ - 1) {                                                  \
      const int64_t i = 64 * k_ + __builtin_ctzll(w_);                    \
      body;                                                               \
    }

static int frame_i32_add(size_t *total, size_t len, const char *what) {
  size_t limit = INT32_MAX;
#ifdef MIZU_TEST_HOOKS
  pymizu_test_frame_i32_limit(&limit);
#endif
  if (*total > limit || len > limit - *total) {
    PyErr_Format(PyExc_OverflowError,
                 "pymizu: Frame %s exceeds the int32 layout limit", what);
    return -1;
  }
  *total += len;
  return 0;
}

static PyObject *pk_alloc(int64_t n, size_t elt, uint8_t **dst) {
  if (n < 0 || (uint64_t) n > (uint64_t) PY_SSIZE_T_MAX / elt) {
    PyErr_SetString(PyExc_OverflowError,
                    "pymizu: a Frame column is too large to pickle");
    return NULL;
  }
  PyObject *out = PyBytes_FromStringAndSize(NULL,
                                            (Py_ssize_t) ((size_t) n * elt));
  if (out != NULL) *dst = (uint8_t *) PyBytes_AS_STRING(out);
  return out;
}

/* -1 when the bitmap is not (n + 7) / 8 bytes with clear padding, else its
   null count. */
static int64_t validity_nulls(const uint8_t *bm, Py_ssize_t len, int64_t n) {
  if ((int64_t) len != n / 8 + ((n & 7) != 0)) return -1;
  if ((n & 7) != 0 && (bm[len - 1] >> (n & 7)) != 0) return -1;
  return bitmap_nulls(bm, n);
}

static PyObject *pk_validity(const fcol *c, int64_t nulls) {
  PYMIZU_ASSERT(c->valid != NULL && nulls > 0);
  const int64_t n = c->n, nb = (n + 7) / 8;
  uint8_t *dst;
  PyObject *bm = pk_alloc(nb, 1, &dst);
  if (bm == NULL) return NULL;
  memcpy(dst, c->valid, (size_t) nb);
  /* an adopted bitmap's padding is unspecified */
  if ((n & 7) != 0) dst[nb - 1] &= (uint8_t) ((1u << (n & 7)) - 1);
  PYMIZU_ASSERT(validity_nulls(dst, (Py_ssize_t) nb, n) == nulls);
  return bm;
}

static void pk_null_fill(fcol_kind kind, uint8_t fill[16]) {
  const uint64_t na_real = MIZU_NA_REAL_R_BITS;
  const int32_t na32 = MIZU_NA_INT32;
  const int64_t na64 = MIZU_NA_INT64;
  switch (kind) {
  case FCOL_F64:
    memcpy(fill, &na_real, 8);
    return;
  case FCOL_C128:
    memcpy(fill, &na_real, 8);
    memcpy(fill + 8, &na_real, 8);
    return;
  case FCOL_I32: case FCOL_LGL: case FCOL_DATE: case FCOL_DICT:
    memcpy(fill, &na32, 4);
    return;
  case FCOL_I64: case FCOL_TS: case FCOL_TD: case FCOL_DATE64:
    memcpy(fill, &na64, 8);
    return;
  case FCOL_U64:   /* no sentinel: nulls are bitmap-only */
    memset(fill, 0, 8);
    return;
  case FCOL_U8: case FCOL_STR: case FCOL_STR64:
    break;
  }
  PYMIZU_ASSERT(!"column kind has no fixed-width null fill");
}

static PyObject *pk_fixed(const fcol *c) {
  const size_t elt = (size_t) fcol_fixed_size(c->kind);
  PYMIZU_ASSERT(elt != 0);
  const int64_t n = c->n;
  PYMIZU_ASSERT(c->valid == NULL ||
                bitmap_nulls(c->valid, n) == c->vnulls);
  if (c->kind == FCOL_U8 && c->valid != NULL &&
      bitmap_nulls(c->valid, n) != 0) {
    PyErr_SetString(MizuError, "pymizu: a raw (uint8) Frame column with "
                    "nulls has no pickle form");
    return NULL;
  }
  uint8_t *dst;
  PyObject *out = pk_alloc(n, elt, &dst);
  if (out == NULL) return NULL;
  if (n != 0) memcpy(dst, c->values, (size_t) n * elt);
  if (c->valid != NULL && c->vnulls != 0) {
    /* an adopted column's values at null slots are unspecified */
    uint8_t fill[16];
    pk_null_fill(c->kind, fill);
    BITMAP_EACH_NULL(c->valid, n, i, memcpy(dst + (size_t) i * elt, fill,
                                            elt));
  }
  if (c->kind == FCOL_LGL) {
    const int32_t one = 1;
    for (int64_t i = 0; i < n; i++) {
      const int32_t v = mizu_py_i32_at(dst, (uint64_t) i);
      if (v != 0 && v != 1 && v != MIZU_NA_INT32) memcpy(dst + 4 * i, &one, 4);
    }
  }
  return out;
}

static PyObject *pk_numeric(const fcol *c) {
  PyObject *vals = pk_fixed(c);
  if (vals == NULL || c->kind != FCOL_U64 || c->vnulls == 0) return vals;
  PyObject *validity = pk_validity(c, c->vnulls);
  if (validity == NULL) {
    Py_DECREF(vals);
    return NULL;
  }
  PyObject *pair = PyTuple_Pack(2, vals, validity);
  Py_DECREF(vals);
  Py_DECREF(validity);
  return pair;
}

typedef struct {
  const fcol *c;
  const uint8_t *base;
  const void *offsets;
} pk_str_source;

static int pk_str_span(const pk_str_source *s, int64_t i, const uint8_t **src,
                       size_t *len) {
  const fcol *c = s->c;
  int64_t lo, hi;
  if (c->kind == FCOL_STR64) {
    const int64_t *offs = s->offsets;
    lo = offs[i];
    hi = offs[i + 1];
  } else {
    PYMIZU_ASSERT(c->kind == FCOL_STR);
    const int32_t *offs = s->offsets;
    lo = offs[i];
    hi = offs[i + 1];
  }
  if (lo < 0 || hi < lo || hi > c->bytes_len) {
    PyErr_SetString(MizuError,
                    "pymizu: invalid string data in shared region");
    return -1;
  }
  const uint8_t *base = s->base;
  if (base == NULL) {
    PYMIZU_ASSERT(lo == 0 && hi == 0);
    base = (const uint8_t *) "";
  }
  *src = base + lo;
  *len = (size_t) (hi - lo);
  return 0;
}

static PyObject *pk_string(const fcol *c) {
  const int64_t n = c->n;
  if (n < 0 || (uint64_t) n >= (uint64_t) PY_SSIZE_T_MAX / 4) {
    PyErr_SetString(PyExc_OverflowError,
                    "pymizu: a Frame column is too large to pickle");
    return NULL;
  }
  pk_str_source source = {.c = c};
  if (n != 0 && c->kind == FCOL_STR64) {
    const mizu_mizs_geom g = mizu_mizs_geometry(n);
    source.base = c->values + g.data;
    source.offsets = c->values + g.offsets;
  } else {
    source.base = c->bytes;
    source.offsets = c->values;
  }
  const int64_t nulls = c->valid != NULL ? bitmap_nulls(c->valid, n) : 0;
  size_t total = 0;
  for (int64_t i = 0; i < n; i++) {
    if (c->valid != NULL && !bitmap_at(c->valid, i)) continue;
    const uint8_t *src;
    size_t len;
    if (pk_str_span(&source, i, &src, &len) != 0) return NULL;
    if (frame_i32_add(&total, len, "string data") != 0) return NULL;
  }
  uint8_t *offs, *data;
  PyObject *offsets = pk_alloc(n + 1, 4, &offs);
  if (offsets == NULL) return NULL;
  PyObject *bytes = pk_alloc((int64_t) total, 1, &data);
  if (bytes == NULL) {
    Py_DECREF(offsets);
    return NULL;
  }
  total = 0;
  for (int64_t i = 0; i < n; i++) {
    if (c->valid == NULL || bitmap_at(c->valid, i)) {
      const uint8_t *src;
      size_t len;
      if (pk_str_span(&source, i, &src, &len) != 0) goto fail;
      if (!mizu_ix_utf8_valid(src, len)) {
        PyObject *s = PyUnicode_DecodeUTF8((const char *) src,
                                           (Py_ssize_t) len, NULL);
        if (s == NULL) goto fail;
        Py_DECREF(s);
      }
      if (len != 0) memcpy(data + total, src, len);
      total += len;
    }
    const int32_t off = (int32_t) total;
    memcpy(offs + 4 * (i + 1), &off, 4);
  }
  {
    const int32_t zero = 0;
    memcpy(offs, &zero, 4);
  }
  PyObject *validity;
  if (nulls != 0) {
    validity = pk_validity(c, nulls);
    if (validity == NULL) goto fail;
  } else {
    Py_INCREF(Py_None);
    validity = Py_None;
  }
  PyObject *out = PyTuple_Pack(3, offsets, bytes, validity);
  Py_DECREF(validity);
  if (out == NULL) goto fail;
  Py_DECREF(offsets);
  Py_DECREF(bytes);
  return out;
fail:
  Py_DECREF(offsets);
  Py_DECREF(bytes);
  return NULL;
}

static PyObject *pk_factor(const fcol *c) {
  PYMIZU_ASSERT(c->valid == NULL ||
                bitmap_nulls(c->valid, c->n) == c->vnulls);
  uint8_t *dst;
  PyObject *out = pk_alloc(c->n, 4, &dst);
  if (out == NULL) return NULL;
  for (int64_t i = 0; i < c->n; i++) {
    int32_t normalized = MIZU_NA_INT32;
    if (c->valid == NULL || bitmap_at(c->valid, i)) {
      const int32_t code = mizu_py_i32_at(c->values, (uint64_t) i);
      if (code != MIZU_NA_INT32) {
        if (c->codes1) {
          if (code < 1 || (int64_t) code > c->nlev) goto corrupt;
          normalized = code - 1;
        } else {
          if (code < 0 || (int64_t) code >= c->nlev) goto corrupt;
          normalized = code;
        }
      }
    }
    memcpy(dst + 4 * i, &normalized, 4);
  }
  return out;
corrupt:
  Py_DECREF(out);
  PyErr_SetString(MizuError, "pymizu: corrupt or newer region "
                  "(a factor code outside the levels)");
  return NULL;
}

static PyObject *Frame_reduce(MizuFrame *self, PyObject *Py_UNUSED(a)) {
  frame_cols *fc = self->fc;
  PyObject *names = PyList_New(fc->ncols);
  PyObject *columns = PyList_New(fc->ncols);
  if (names == NULL || columns == NULL) {
    Py_XDECREF(names);
    Py_XDECREF(columns);
    return NULL;
  }
  for (int i = 0; i < fc->ncols; i++) {
    PyObject *s = PyUnicode_DecodeUTF8(
      fc->names + fc->name_off[i], fc->name_off[i + 1] - fc->name_off[i],
      NULL);
    if (s == NULL) goto fail;
    PyList_SET_ITEM(names, i, s);
  }
  for (int i = 0; i < fc->ncols; i++) {
    fcol *c = &fc->cols[i];
    PyObject *tuple = NULL;
    const char *kind = c->kind == FCOL_F64 ? "g" :
      c->kind == FCOL_I32 ? "i" :
      c->kind == FCOL_U64 ? "L" :
      c->kind == FCOL_I64 ? "l" :
      c->kind == FCOL_U8 ? "C" :
      c->kind == FCOL_C128 ? "Z" :
      c->kind == FCOL_LGL ? "b" :
      c->kind == FCOL_STR || c->kind == FCOL_STR64 ? "s" :
      c->kind == FCOL_DICT ? "d" :
      c->kind == FCOL_DATE ? "D" :
      c->kind == FCOL_DATE64 ? "M" :
      c->kind == FCOL_TD ? "T" : "t";
    PyObject *payload = c->kind == FCOL_STR || c->kind == FCOL_STR64 ?
      pk_string(c) : c->kind == FCOL_DICT ? pk_factor(c) : pk_numeric(c);
    if (payload == NULL) goto fail;
    /* PyTuple_Pack borrows its arguments: every fresh reference built for
       a pack must leave with the tuple */
    PyObject *kobj = PyUnicode_FromString(kind);
    if (kobj == NULL) {
      Py_DECREF(payload);
      goto fail;
    }
    if (c->kind == FCOL_DICT) {
      PyObject *levels = PyList_New((Py_ssize_t) c->nlev);
      if (levels == NULL) {
        Py_DECREF(kobj);
        Py_DECREF(payload);
        goto fail;
      }
      size_t level_bytes = 0;
      for (int64_t j = 0; j < c->nlev; j++) {
        const Py_ssize_t len = c->lev_off[j + 1] - c->lev_off[j];
        PyObject *s = PyUnicode_DecodeUTF8(
          (const char *) c->bytes + c->lev_off[j], len, NULL);
        if (s != NULL && frame_i32_add(&level_bytes, (size_t) len,
                                       "factor-level data") != 0) {
          Py_DECREF(s);
          s = NULL;
        }
        if (s == NULL) {
          Py_DECREF(levels);
          Py_DECREF(kobj);
          Py_DECREF(payload);
          goto fail;
        }
        PyList_SET_ITEM(levels, (Py_ssize_t) j, s);
      }
      if (c->ordered) {
        PyObject *oo = Py_True;
        tuple = PyTuple_Pack(4, kobj, payload, levels, oo);
      } else {
        tuple = PyTuple_Pack(3, kobj, payload, levels);
      }
      Py_DECREF(levels);
    } else if (c->kind == FCOL_TS) {
      PyObject *tzobj = PyUnicode_FromString(c->tz);
      PyObject *uobj = fcol_unit_obj(c->unit);
      tuple = tzobj != NULL && uobj != NULL ?
        PyTuple_Pack(4, kobj, payload, tzobj, uobj) : NULL;
      Py_XDECREF(tzobj);
      Py_XDECREF(uobj);
    } else if (c->kind == FCOL_TD) {
      PyObject *uobj = fcol_unit_obj(c->unit);
      tuple = uobj != NULL ? PyTuple_Pack(3, kobj, payload, uobj) : NULL;
      Py_XDECREF(uobj);
    } else {
      tuple = PyTuple_Pack(2, kobj, payload);
    }
    Py_DECREF(kobj);
    Py_DECREF(payload);
    if (tuple == NULL) goto fail;
    PyList_SET_ITEM(columns, i, tuple);
  }
  PyObject *row_names = self->row_names;
  const mizu_py_row_names_kind rn_kind =
    mizu_py_row_names_classify(row_names);
  PyObject *rn = NULL;
  if (rn_kind == ROW_NAMES_AUTO || rn_kind == ROW_NAMES_STRINGS) {
    rn = row_names;
    Py_INCREF(rn);
  } else {
    Py_buffer v;
    const int rc = mizu_py_row_names_i32(row_names, fc->nrow, 1, &v);
    if (rc < 0) goto fail;
    if (rc == 0) {
      PyErr_SetString(MizuError, "pymizu: a Frame's row_names are not "
                      "int32 or character of the row count");
      goto fail;
    }
    rn = PyBytes_FromStringAndSize((const char *) v.buf, v.len);
    PyBuffer_Release(&v);
    if (rn == NULL) goto fail;
  }
  PyObject *state = PyTuple_Pack(3, names, columns, rn);
  Py_DECREF(names);
  Py_DECREF(columns);
  Py_DECREF(rn);
  if (state == NULL) return NULL;
  Py_INCREF(frame_rebuild_fn);
  PyObject *out = PyTuple_Pack(2, frame_rebuild_fn, state);
  Py_DECREF(frame_rebuild_fn);
  Py_DECREF(state);
  return out;
fail:
  Py_DECREF(names);
  Py_DECREF(columns);
  return NULL;
}

enum { RB_OK = 0, RB_MALFORMED, RB_NOMEM, RB_OVERFLOW };

static int rb_levels(fcol *c, PyObject *levels) {
  if (!PyList_Check(levels)) return RB_MALFORMED;
  const Py_ssize_t nlev = PyList_GET_SIZE(levels);
  if ((uint64_t) nlev >= (uint64_t) PY_SSIZE_T_MAX / 4) {
    PyErr_SetString(PyExc_OverflowError,
                    "pymizu: Frame factor levels exceed the int32 layout limit");
    return RB_OVERFLOW;
  }
  size_t total = 0;
  for (Py_ssize_t j = 0; j < nlev; j++) {
    PyObject *s = PyList_GET_ITEM(levels, j);
    if (!PyUnicode_Check(s)) return RB_MALFORMED;
    Py_ssize_t len;
    if (PyUnicode_AsUTF8AndSize(s, &len) == NULL) return RB_MALFORMED;
    const int rc = frame_i32_add(&total, (size_t) len, "factor-level data");
    if (rc != 0) return RB_OVERFLOW;
  }
  c->lev_off = mizu_py_ix_alloc((uint64_t) nlev + 1, 4);
  if (c->lev_off == NULL) return RB_NOMEM;
  c->bytes = mizu_py_ix_alloc((uint64_t) total, 1);
  if (c->bytes == NULL) return RB_NOMEM;
  c->lev_off[0] = 0;
  size_t at = 0;
  for (Py_ssize_t j = 0; j < nlev; j++) {
    Py_ssize_t len;
    const char *src = PyUnicode_AsUTF8AndSize(PyList_GET_ITEM(levels, j), &len);
    PYMIZU_ASSERT(src != NULL);
    if (len != 0) memcpy(c->bytes + at, src, (size_t) len);
    at += (size_t) len;
    c->lev_off[j + 1] = (int32_t) at;
  }
  c->nlev = nlev;
  c->bytes_len = (int64_t) total;
  return RB_OK;
}

static int rb_string(fcol *c, PyObject *payload, int64_t nrow) {
  if (!PyTuple_Check(payload) || PyTuple_GET_SIZE(payload) != 3)
    return RB_MALFORMED;
  PyObject *offsets = PyTuple_GET_ITEM(payload, 0);
  PyObject *data = PyTuple_GET_ITEM(payload, 1);
  PyObject *validity = PyTuple_GET_ITEM(payload, 2);
  if (!PyBytes_Check(offsets) || !PyBytes_Check(data) ||
      (validity != Py_None && !PyBytes_Check(validity)))
    return RB_MALFORMED;
  const Py_ssize_t off_len = PyBytes_GET_SIZE(offsets);
  const Py_ssize_t data_len = PyBytes_GET_SIZE(data);
  if (off_len < 4 || off_len % 4 != 0 || data_len > INT32_MAX)
    return RB_MALFORMED;
  const int64_t n = (int64_t) (off_len / 4 - 1);
  if (nrow >= 0 && n != nrow) return RB_MALFORMED;
  const uint8_t *offs = (const uint8_t *) PyBytes_AS_STRING(offsets);
  const uint8_t *src = (const uint8_t *) PyBytes_AS_STRING(data);
  const uint8_t *bm = validity != Py_None ?
    (const uint8_t *) PyBytes_AS_STRING(validity) : NULL;
  const int64_t nulls = bm != NULL ?
    validity_nulls(bm, PyBytes_GET_SIZE(validity), n) : 0;
  if (nulls < 0 || mizu_py_i32_at(offs, 0) != 0) return RB_MALFORMED;
  int32_t prev = 0;
  for (int64_t i = 1; i <= n; i++) {
    const int32_t cur = mizu_py_i32_at(offs, (uint64_t) i);
    if (cur < prev || (int64_t) cur > data_len) return RB_MALFORMED;
    if (i < n && cur > 0 && cur < data_len && (src[cur] & 0xc0) == 0x80)
      return RB_MALFORMED;
    if (bm != NULL && !bitmap_at(bm, i - 1) && cur != prev)
      return RB_MALFORMED;
    prev = cur;
  }
  if ((int64_t) prev != data_len ||
      !mizu_ix_utf8_valid(src, (size_t) data_len))
    return RB_MALFORMED;
  c->values = mizu_py_ix_alloc((uint64_t) n + 1, 4);
  if (c->values == NULL) return RB_NOMEM;
  memcpy(c->values, offs, (size_t) off_len);
  c->bytes = mizu_py_ix_alloc((uint64_t) data_len, 1);
  if (c->bytes == NULL) return RB_NOMEM;
  if (data_len != 0) memcpy(c->bytes, src, (size_t) data_len);
  if (nulls != 0) {
    const size_t nb = (size_t) PyBytes_GET_SIZE(validity);
    uint8_t *valid = malloc(nb);
    if (valid == NULL) {
      PyErr_NoMemory();
      return RB_NOMEM;
    }
    memcpy(valid, bm, nb);
    fcol_set_valid(c, valid, nulls);
    c->valid_owned = 1;
  } else {
    c->known_free = 1;
  }
  c->n = n;
  c->bytes_len = data_len;
  return RB_OK;
}

static int rb_dict_packed(fcol *c, PyObject *payload, PyObject *levels,
                          int64_t nrow) {
  if (!PyBytes_Check(payload) || !PyList_Check(levels)) return RB_MALFORMED;
  const Py_ssize_t len = PyBytes_GET_SIZE(payload);
  if (len % 4 != 0) return RB_MALFORMED;
  const int64_t n = (int64_t) (len / 4);
  if (nrow >= 0 && n != nrow) return RB_MALFORMED;
  const Py_ssize_t nlev = PyList_GET_SIZE(levels);
  const uint8_t *src = (const uint8_t *) PyBytes_AS_STRING(payload);
  for (int64_t i = 0; i < n; i++) {
    const int32_t code = mizu_py_i32_at(src, (uint64_t) i);
    if (code != MIZU_NA_INT32 && (code < 0 || (int64_t) code >= nlev))
      return RB_MALFORMED;
  }
  int rc = rb_levels(c, levels);
  if (rc != RB_OK) return rc;
  c->values = mizu_py_ix_alloc((uint64_t) n, 4);
  if (c->values == NULL) return RB_NOMEM;
  if (len != 0) memcpy(c->values, src, (size_t) len);
  c->n = n;
  return RB_OK;
}

/* nrow: -1 for the first column. */
static int rb_packed(fcol *c, PyObject *payload, int64_t nrow) {
  PYMIZU_ASSERT(nrow >= -1 && c->values == NULL && c->valid == NULL);
  PyObject *vals = payload, *validity = NULL;
  if (c->kind == FCOL_U64 && PyTuple_Check(payload)) {
    if (PyTuple_GET_SIZE(payload) != 2) return RB_MALFORMED;
    vals = PyTuple_GET_ITEM(payload, 0);
    validity = PyTuple_GET_ITEM(payload, 1);
    if (!PyBytes_Check(validity)) return RB_MALFORMED;
  }
  if (!PyBytes_Check(vals)) return RB_MALFORMED;
  const size_t elt = (size_t) fcol_fixed_size(c->kind);
  if (elt == 0 || c->kind == FCOL_DICT) return RB_MALFORMED;
  const size_t len = (size_t) PyBytes_GET_SIZE(vals);
  if (len % elt != 0) return RB_MALFORMED;
  const int64_t n = (int64_t) (len / elt);
  if (nrow >= 0 && n != nrow) return RB_MALFORMED;
  const uint8_t *src = (const uint8_t *) PyBytes_AS_STRING(vals);
  if (c->kind == FCOL_LGL) {
    for (int64_t i = 0; i < n; i++) {
      const int32_t v = mizu_py_i32_at(src, (uint64_t) i);
      if (v != 0 && v != 1 && v != MIZU_NA_INT32) return RB_MALFORMED;
    }
  } else if (c->kind == FCOL_DATE64) {
    for (int64_t i = 0; i < n; i++) {
      const int64_t v = mizu_py_i64_at(src, (uint64_t) i);
      if (v != MIZU_NA_INT64 && v % PYMIZU_DATE64_DAY_MS != 0)
        return RB_MALFORMED;
    }
  }
  const uint8_t *bm = NULL;
  int64_t nulls = 0;
  if (validity != NULL) {
    bm = (const uint8_t *) PyBytes_AS_STRING(validity);
    nulls = validity_nulls(bm, PyBytes_GET_SIZE(validity), n);
    if (nulls < 0) return RB_MALFORMED;
  }
  uint8_t *values = mizu_py_ix_alloc((uint64_t) n, elt);
  if (values == NULL) return RB_NOMEM;
  if (n != 0) memcpy(values, src, len);
  uint8_t *valid = NULL;
  if (nulls != 0) {
    const size_t nb = (size_t) PyBytes_GET_SIZE(validity);
    valid = malloc(nb);
    if (valid == NULL) {
      free(values);
      PyErr_NoMemory();
      return RB_NOMEM;
    }
    memcpy(valid, bm, nb);
    BITMAP_EACH_NULL(bm, n, i, memset(values + 8 * i, 0, 8));
  }
  c->n = n;
  c->values = values;
  if (c->kind == FCOL_U64) {
    fcol_set_valid(c, valid, nulls);
    c->valid_owned = valid != NULL;
    if (valid == NULL) c->known_free = 1;
  }
  return RB_OK;
}

/* (kind, payload[, tz][, unit]): a pre-unit pickle restores as µs. */
static int rb_temporal_aux(fcol *c, PyObject *t) {
  const Py_ssize_t tn = PyTuple_GET_SIZE(t);
  const int ui = c->kind == FCOL_TS ? 3 : 2;
  c->unit = FCOL_UNIT_US;
  if (c->kind == FCOL_TS && tn >= 3) {
    PyObject *tz = PyTuple_GET_ITEM(t, 2);
    if (tz != NULL && PyUnicode_Check(tz)) {
      const char *tzs = PyUnicode_AsUTF8(tz);
      if (tzs == NULL) return -1;
      snprintf(c->tz, sizeof(c->tz), "%s", tzs);
    }
  }
  if (tn > ui) {
    PyObject *un = PyTuple_GET_ITEM(t, ui);
    const char *us = PyUnicode_Check(un) ? PyUnicode_AsUTF8(un) : NULL;
    if (us == NULL || us[1] != '\0' || !fcol_set_unit(c, us[0])) return -1;
  }
  return 0;
}

static PyObject *frame_rebuild(PyObject *Py_UNUSED(m), PyObject *args) {
  PyObject *names, *columns, *rn;
  if (!PyArg_ParseTuple(args, "OOO:_frame_rebuild", &names, &columns, &rn))
    return NULL;
  if (!PyList_Check(names) || !PyList_Check(columns) ||
      PyList_GET_SIZE(names) != PyList_GET_SIZE(columns) ||
      PyList_GET_SIZE(names) == 0) {
    PyErr_SetString(PyExc_ValueError,
                    "pymizu: malformed frame rebuild state");
    return NULL;
  }
  int ncols = (int) PyList_GET_SIZE(names);
  int64_t nrow = -1;
  frame_cols *fc = NULL;
  fcol *cols = calloc((size_t) ncols, sizeof(fcol));
  if (cols == NULL) return PyErr_NoMemory();
  for (int i = 0; i < ncols; i++) {
    PyObject *t = PyList_GET_ITEM(columns, i);
    if (!PyTuple_Check(t) || PyTuple_GET_SIZE(t) < 2) goto malformed;
    const char *kind = PyUnicode_AsUTF8(PyTuple_GET_ITEM(t, 0));
    PyObject *payload = PyTuple_GET_ITEM(t, 1);
    if (kind == NULL) goto malformed;
    fcol *c = &cols[i];
    switch (kind[0]) {
    case 'g': case 'Z': case 'C': case 'i': case 'l': case 'L': case 'b':
    case 'D': case 'M': case 't': case 'T': case 's': case 'd':
      break;
    default:
      goto malformed;
    }
    c->kind = kind[0] == 'g' ? FCOL_F64 :
      kind[0] == 'i' ? FCOL_I32 :
      kind[0] == 'L' ? FCOL_U64 :
      kind[0] == 'l' ? FCOL_I64 :
      kind[0] == 'C' ? FCOL_U8 :
      kind[0] == 'Z' ? FCOL_C128 :
      kind[0] == 'b' ? FCOL_LGL :
      kind[0] == 'D' ? FCOL_DATE :
      kind[0] == 'M' ? FCOL_DATE64 :
      kind[0] == 'T' ? FCOL_TD :
      kind[0] == 't' ? FCOL_TS :
      kind[0] == 's' ? FCOL_STR : FCOL_DICT;
    if (!PyList_Check(payload)) {
      if (c->kind == FCOL_DICT) {
        if (PyTuple_GET_SIZE(t) < 3 || PyTuple_GET_SIZE(t) > 4)
          goto malformed;
        const int rc = rb_dict_packed(c, payload, PyTuple_GET_ITEM(t, 2), nrow);
        if (rc == RB_NOMEM) goto nomem;
        if (rc == RB_OVERFLOW) goto overflow;
        if (rc != RB_OK) goto malformed;
        if (PyTuple_GET_SIZE(t) == 4) {
          const int ord = PyObject_IsTrue(PyTuple_GET_ITEM(t, 3));
          if (ord < 0) goto malformed;
          c->ordered = (uint8_t) ord;
        }
      } else {
        const Py_ssize_t max_arity = c->kind == FCOL_TS ? 4 :
          c->kind == FCOL_TD ? 3 : 2;
        if (PyTuple_GET_SIZE(t) > max_arity) goto malformed;
        const int rc = c->kind == FCOL_STR ? rb_string(c, payload, nrow) :
          rb_packed(c, payload, nrow);
        if (rc == RB_NOMEM) goto nomem;
        if (rc == RB_OVERFLOW) goto overflow;
        if (rc != RB_OK) goto malformed;
        if ((c->kind == FCOL_TS || c->kind == FCOL_TD) &&
            rb_temporal_aux(c, t) != 0)
          goto malformed;
      }
      if (nrow < 0) nrow = c->n;
      continue;
    }
    Py_ssize_t n = PyList_GET_SIZE(payload);
    if (nrow < 0) nrow = n;
    if (n != nrow) goto malformed;
    c->n = n;
    int elt = fcol_fixed_size(c->kind);
    if (c->kind == FCOL_STR) {
      int32_t *offs = malloc(((size_t) n + 1) * 4);
      uint8_t *bytes = NULL, *valid = NULL;
      size_t blen = 0, bcap = 0;
      int64_t nulls = 0;
      if (offs == NULL) goto nomem;
      offs[0] = 0;
      for (Py_ssize_t j = 0; j < n; j++) {
        PyObject *s = PyList_GET_ITEM(payload, j);
        if (s == Py_None) {
          nulls++;
          if (bitmap_mark_null(&valid, (uint64_t) n, (int64_t) j) != 0)
            goto str_nomem;
        } else {
          if (!PyUnicode_Check(s)) goto str_malformed;
          if (valid != NULL) valid[j >> 3] |= 1 << (j & 7);
          Py_ssize_t l;
          const char *u = PyUnicode_AsUTF8AndSize(s, &l);
          if (u == NULL) goto str_malformed;
          size_t next = blen;
          if (frame_i32_add(&next, (size_t) l, "string data") != 0)
            goto str_overflow;
          if (bytes_reserve(&bytes, &bcap, next + 1) != 0)
            goto str_nomem;
          memcpy(bytes + blen, u, (size_t) l);
          blen = next;
        }
        offs[j + 1] = (int32_t) blen;
      }
      bytes_shrink(&bytes, blen);
      c->values = (uint8_t *) offs;
      c->bytes = bytes;
      c->bytes_len = (int64_t) blen;
      fcol_set_valid(c, valid, nulls);
      goto next_col;
    str_overflow:
      free(offs);
      free(bytes);
      free(valid);
      goto overflow;
    str_nomem:
      free(offs);
      free(bytes);
      free(valid);
      goto nomem;
    str_malformed:
      free(offs);
      free(bytes);
      free(valid);
      goto malformed;
    }
    if (c->kind == FCOL_DICT) {
      PyObject *levels = PyTuple_GET_SIZE(t) >= 3 ? PyTuple_GET_ITEM(t, 2) :
        NULL;
      if (levels == NULL) goto malformed;
      const int rc = rb_levels(c, levels);
      if (rc == RB_NOMEM) goto nomem;
      if (rc == RB_OVERFLOW) goto overflow;
      if (rc != RB_OK) goto malformed;
      int32_t *codes = mizu_py_ix_alloc((uint64_t) n, 4);
      if (codes == NULL) goto nomem;
      c->values = (uint8_t *) codes;
      for (Py_ssize_t j = 0; j < n; j++) {
        PyObject *v = PyList_GET_ITEM(payload, j);
        if (v == Py_None) {
          codes[j] = MIZU_NA_INT32;
        } else {
          long x = PyLong_AsLong(v);
          if (x == -1 && PyErr_Occurred()) goto malformed;
          if (x < 0 || x >= c->nlev) goto malformed;
          codes[j] = (int32_t) x;
        }
      }
      /* the ordered mark rides a 4th element when set (a 3-tuple is the
         plain form — older pickles read identically) */
      if (PyTuple_GET_SIZE(t) >= 4) {
        const int ord = PyObject_IsTrue(PyTuple_GET_ITEM(t, 3));
        if (ord < 0) goto malformed;
        c->ordered = (uint8_t) ord;
      }
      goto next_col;
    }
    if (c->kind == FCOL_U64) {
      /* nulls bitmap-only: the pickle form's Nones, never a sentinel */
      uint64_t *vals = mizu_py_ix_alloc((uint64_t) n, 8);
      uint8_t *valid = NULL;
      int64_t nulls = 0;
      if (vals == NULL) goto nomem;
      for (Py_ssize_t j = 0; j < n; j++) {
        PyObject *v = PyList_GET_ITEM(payload, j);
        if (v == Py_None) {
          nulls++;
          if (bitmap_mark_null(&valid, (uint64_t) n, (int64_t) j) != 0) {
            free(vals);
            goto nomem;
          }
          vals[j] = 0;
        } else {
          unsigned long long x = PyLong_AsUnsignedLongLong(v);
          if (x == (unsigned long long) -1 && PyErr_Occurred()) {
            free(vals);
            free(valid);
            goto malformed;
          }
          if (valid != NULL) valid[j >> 3] |= 1 << (j & 7);
          vals[j] = (uint64_t) x;
        }
      }
      c->values = (uint8_t *) vals;
      fcol_set_valid(c, valid, nulls);
      c->valid_owned = valid != NULL;
      if (valid == NULL) c->known_free = 1;
      goto next_col;
    }
    c->values = mizu_py_ix_alloc((uint64_t) n, (size_t) elt);
    if (c->values == NULL) goto nomem;
    for (Py_ssize_t j = 0; j < n; j++) {
      PyObject *v = PyList_GET_ITEM(payload, j);
      switch (c->kind) {
      case FCOL_F64: {
        double x;
        if (v == Py_None) {
          /* an adopted column's pickle form carries None at nulls (the
             owned form's NaN float also reads here) */
          const uint64_t bits = MIZU_NA_REAL_R_BITS;
          memcpy(&x, &bits, 8);
        } else {
          x = PyFloat_AsDouble(v);
          if (x == -1.0 && PyErr_Occurred()) goto nomem_malformed;
        }
        memcpy(c->values + 8 * j, &x, 8);
        break;
      }
      case FCOL_C128: {
        double re, im;
        if (v == Py_None) {
          const uint64_t bits = MIZU_NA_REAL_R_BITS;
          memcpy(&re, &bits, 8);
          memcpy(&im, &bits, 8);
        } else {
          if (!PyComplex_Check(v)) goto nomem_malformed;
          re = PyComplex_RealAsDouble(v);
          im = PyComplex_ImagAsDouble(v);
        }
        memcpy(c->values + 16 * j, &re, 8);
        memcpy(c->values + 16 * j + 8, &im, 8);
        break;
      }
      case FCOL_U8: {
        long x = PyLong_AsLong(v);
        if ((x == -1 && PyErr_Occurred()) || x < 0 || x > 255)
          goto nomem_malformed;
        c->values[j] = (uint8_t) x;
        break;
      }
      case FCOL_LGL: {
        int32_t x;
        if (v == Py_None) {
          x = MIZU_NA_INT32;
        } else if (PyBool_Check(v)) {
          x = v == Py_True;
        } else {
          goto nomem_malformed;
        }
        memcpy(c->values + 4 * j, &x, 4);
        break;
      }
      case FCOL_I32: case FCOL_DATE: {
        int32_t x;
        if (v == Py_None) {
          x = MIZU_NA_INT32;
        } else {
          long xl = PyLong_AsLong(v);
          if ((xl == -1 && PyErr_Occurred()) || xl < INT32_MIN ||
              xl > INT32_MAX)
            goto nomem_malformed;
          x = (int32_t) xl;
        }
        memcpy(c->values + 4 * j, &x, 4);
        break;
      }
      case FCOL_I64: case FCOL_TS: case FCOL_TD: case FCOL_DATE64: {
        int64_t x;
        if (v == Py_None) {
          x = MIZU_NA_INT64;
        } else {
          long long xl = PyLong_AsLongLong(v);
          if (xl == -1 && PyErr_Occurred()) goto nomem_malformed;
          x = (int64_t) xl;
          if (c->kind == FCOL_DATE64 && x != MIZU_NA_INT64 &&
              x % PYMIZU_DATE64_DAY_MS != 0)
            goto nomem_malformed;
        }
        memcpy(c->values + 8 * j, &x, 8);
        break;
      }
      case FCOL_STR: case FCOL_STR64: case FCOL_DICT: case FCOL_U64:
        PYMIZU_ASSERT(!"non-fixed column reached the fixed-width rebuild");
        goto malformed;
      }
    }
    if ((c->kind == FCOL_TS || c->kind == FCOL_TD) &&
        rb_temporal_aux(c, t) != 0)
      goto malformed;
    goto next_col;
  nomem_malformed:
    goto malformed;
  next_col:
    continue;
  }
  fc = frame_cols_new(ncols, nrow);
  if (fc == NULL) goto nomem;
  free(fc->cols);
  fc->cols = cols;
  size_t name_total = 0, name_len = 0;
  for (int i = 0; i < ncols; i++) {
    PyObject *s = PyList_GET_ITEM(names, i);
    if (!PyUnicode_Check(s)) goto fc_malformed;
    Py_ssize_t len;
    if (PyUnicode_AsUTF8AndSize(s, &len) == NULL) goto fc_malformed;
    if (frame_names_total(&name_total, (size_t) len) != FRAME_PACK_OK)
      goto fc_malformed;
  }
  if (frame_names_reserve(fc, name_total) != FRAME_PACK_OK) goto fc_fail;
  for (int i = 0; i < ncols; i++) {
    Py_ssize_t len;
    /* the first pass cached the utf8 form */
    const char *u = PyUnicode_AsUTF8AndSize(PyList_GET_ITEM(names, i), &len);
    frame_name_pack(fc, i, &name_len, u, (size_t) len);
  }
  fc->name_off[ncols] = (int32_t) name_len;
  {
    const int drc = frame_names_dup(fc);
    if (drc == FRAME_PACK_NOMEM) goto fc_fail;   /* raised */
    if (drc != FRAME_PACK_OK) goto fc_malformed;
  }
  PyObject *rownames = NULL;
  if (rn == Py_None) {
    Py_INCREF(Py_None);
    rownames = Py_None;
  } else if (PyList_Check(rn) &&
             (PyList_GET_SIZE(rn) == 0 ||
              PyUnicode_Check(PyList_GET_ITEM(rn, 0)))) {
    if (PyList_GET_SIZE(rn) != nrow) goto fc_malformed;
    for (int64_t j = 0; j < nrow; j++)
      if (!PyUnicode_Check(PyList_GET_ITEM(rn, j)) ||
          PyUnicode_AsUTF8(PyList_GET_ITEM(rn, j)) == NULL)
        goto fc_malformed;
    rownames = rn;
    Py_INCREF(rownames);
  } else if (PyBytes_Check(rn)) {
    const Py_ssize_t len = PyBytes_GET_SIZE(rn);
    if (len % 4 != 0 || len / 4 != nrow) goto fc_malformed;
    rownames = ixr_vec_raw(IXR_DT_I32,
                           (const uint8_t *) PyBytes_AS_STRING(rn),
                           (uint64_t) nrow, 4);
    if (rownames == NULL) goto fc_fail;
  } else if (PyList_Check(rn) && PyList_GET_SIZE(rn) == nrow) {
    int32_t *buf = malloc((size_t) (nrow != 0 ? nrow : 1) * 4);
    if (buf == NULL) goto fc_nomem;
    for (int64_t j = 0; j < nrow; j++) {
      long x = PyLong_AsLong(PyList_GET_ITEM(rn, j));
      if ((x == -1 && PyErr_Occurred()) || x < INT32_MIN || x > INT32_MAX) {
        free(buf);
        goto fc_malformed;
      }
      buf[j] = (int32_t) x;
    }
    rownames = ixr_vec_raw(IXR_DT_I32, (const uint8_t *) buf, (uint64_t) nrow,
                           4);
    free(buf);
    if (rownames == NULL) goto fc_fail;
  } else {
    goto fc_malformed;
  }
  {
    MizuFrame *self = (MizuFrame *) MizuFrameType.tp_alloc(&MizuFrameType, 0);
    if (self == NULL) {
      Py_DECREF(rownames);
      goto fc_fail;
    }
    self->fc = fc;
    self->row_names = rownames;
    self->loan = NULL;
    return (PyObject *) self;
  }
fc_malformed:
  frame_cols_decref(fc);
  goto malformed2;
fc_nomem:
  /* past the fc->cols = cols transfer: the decref frees cols — the
     nomem tail would free it a second time */
  frame_cols_decref(fc);
  return PyErr_NoMemory();
fc_fail:
  frame_cols_decref(fc);
  return NULL;
overflow:
  for (int i = 0; i < ncols; i++) fcol_free(&cols[i]);
  free(cols);
  return NULL;
malformed:
  for (int i = 0; i < ncols; i++) fcol_free(&cols[i]);
  free(cols);
malformed2:
  PyErr_SetString(PyExc_ValueError,
                  "pymizu: malformed frame rebuild state");
  return NULL;
nomem:
  for (int i = 0; i < ncols; i++) fcol_free(&cols[i]);
  free(cols);
  return PyErr_NoMemory();
}

PyObject *mizu_py_frame_loan_borrowed(PyObject *obj) {
  if (!PyObject_TypeCheck(obj, &MizuFrameType)) return NULL;
  /* a frame nested in a list tree shares the tree's region: its name is
     the whole tree's, so it goes by value */
  return ((MizuFrame *) obj)->loan_root ? ((MizuFrame *) obj)->loan : NULL;
}

// The from_arrow constructor and the debug surface --------------------------------

PyDoc_STRVAR(frame_from_arrow_doc,
"from_arrow(obj) -> Frame\n\n\
Construct a frame from an Arrow producer, adopting its buffers\n\
wherever a column's frame layout is the Arrow layout (a single-batch\n\
producer on offset-0 boundaries), so construction copies only what it\n\
has to, nulls included.\n\n\
This is the opt-in zero-copy frame path for Python-to-Python\n\
channels: past the zero-copy floor the frame crosses as one\n\
shared-memory region and is read in place, where a plain Arrow\n\
object pickles (type-exact, but a full copy). The frame reads\n\
back with the same values but normalized types: a chunked or sliced\n\
producer's columns concatenate, uints widen, nanosecond timestamps\n\
rescale to microseconds, and the received value is a Frame, not the\n\
producer's type.\n\n\
Parameters\n\
----------\n\
obj\n\
    Any ``__arrow_c_stream__`` producer: a pyarrow ``Table`` or\n\
    ``RecordBatchReader``, a polars ``DataFrame``, a duckdb relation.\n\
    A chunked table adopts after ``Table.combine_chunks()``.\n\n\
Returns\n\
-------\n\
    The frame. An adopted column keeps the producer's buffers alive\n\
    for the frame's lifetime (numpy-view semantics: a frame from a\n\
    4 GB table pins it).\n\n\
Raises\n\
------\n\
MizuError\n\
    The Arrow type has no portable equivalent (the error names the\n\
    column), or the producer's export failed.\n\n\
Examples\n\
--------\n\
>>> import pyarrow as pa\n\
>>> import pymizu\n\
>>> with pymizu.Channel.create(\n\
...     \"\"\"\n\
... import pymizu\n\
... while True:\n\
...     x = ch.recv()\n\
...     if x is pymizu.CLOSED:\n\
...         break\n\
...     ch.send(x)\n\
... \"\"\"\n\
... ) as ch:\n\
...     f = pymizu.Frame.from_arrow(\n\
...         pa.table({\"x\": pa.array([1.5, None] * 100000)})\n\
...     )\n\
...     ch.send(f)\n\
...     echoed = pa.table(ch.recv(timeout=5))\n\
>>> echoed.column(\"x\").null_count\n\
100000");

static PyObject *Frame_from_arrow(PyObject *Py_UNUSED(cls),
                                  PyObject *const *args,
                                  Py_ssize_t nargs) {
  if (nargs != 1) {
    PyErr_Format(PyExc_TypeError,
                 "from_arrow() takes exactly one argument (%zd given)",
                 nargs);
    return NULL;
  }
  frame_cols *fc = ixs_frame_cols_build(args[0]);
  if (fc == NULL) return NULL;
  MizuFrame *self = (MizuFrame *) MizuFrameType.tp_alloc(&MizuFrameType, 0);
  if (self == NULL) {
    frame_cols_decref(fc);
    return NULL;
  }
  self->fc = fc;
  Py_INCREF(Py_None);
  self->row_names = Py_None;
  self->loan = NULL;
  return (PyObject *) self;
}

static PyObject *frame_debug(PyObject *Py_UNUSED(m), PyObject *arg) {
  if (!PyObject_TypeCheck(arg, &MizuFrameType)) {
    PyErr_SetString(PyExc_TypeError, "pymizu: _frame_debug needs a Frame");
    return NULL;
  }
  MizuFrame *f = (MizuFrame *) arg;
  frame_cols *fc = f->fc;
  PyObject *adopted = PyTuple_New(fc->ncols);
  PyObject *kfree = PyTuple_New(fc->ncols);
  PyObject *units = PyTuple_New(fc->ncols);
  if (adopted == NULL || kfree == NULL || units == NULL) {
    Py_XDECREF(adopted);
    Py_XDECREF(kfree);
    Py_XDECREF(units);
    return NULL;
  }
  Py_INCREF(Py_None);
  PyObject *refs = Py_None;
  for (int i = 0; i < fc->ncols; i++) {
    fcol *c = &fc->cols[i];
    PyObject *b = c->ahold != NULL ? Py_True : Py_False;
    Py_INCREF(b);
    PyTuple_SET_ITEM(adopted, i, b);
    b = c->known_free ? Py_True : Py_False;
    Py_INCREF(b);
    PyTuple_SET_ITEM(kfree, i, b);
    if (c->kind == FCOL_TS || c->kind == FCOL_TD) {
      PyObject *u = fcol_unit_obj(c->unit);
      if (u == NULL) {
        Py_DECREF(adopted);
        Py_DECREF(kfree);
        Py_DECREF(units);
        Py_DECREF(refs);
        return NULL;
      }
      PyTuple_SET_ITEM(units, i, u);
    } else {
      Py_INCREF(Py_None);
      PyTuple_SET_ITEM(units, i, Py_None);
    }
    if (c->ahold != NULL && refs == Py_None) {
      refs = PyLong_FromSize_t(
        atomic_load_explicit(&c->ahold->refs, memory_order_relaxed));
      if (refs == NULL) {
        Py_DECREF(adopted);
        Py_DECREF(kfree);
        Py_DECREF(units);
        return NULL;
      }
    }
  }
  PyObject *cached = PyBool_FromLong(f->stage_exp != NULL);
  mizu_shm *shm = f->loan != NULL && f->loan_root ?
    mizu_py_loan_shm(f->loan) : NULL;
  PyObject *region = shm != NULL ?
    Py_BuildValue("(skk)", mizu_shm_name(shm),
                  (unsigned long) mizu_zc_refcount(shm),
                  (unsigned long) mizu_zc_flags(shm)) :
    Py_NewRef(Py_None);
  PyObject *creator = PyBool_FromLong(f->creator != NULL);
  PyObject *nholds = PyLong_FromSize_t(fc->nholds);
  PyObject *out = PyDict_New();
  if (cached == NULL || region == NULL || creator == NULL ||
      nholds == NULL || out == NULL ||
      PyDict_SetItemString(out, "adopted", adopted) < 0 ||
      PyDict_SetItemString(out, "known_free", kfree) < 0 ||
      PyDict_SetItemString(out, "units", units) < 0 ||
      PyDict_SetItemString(out, "hold_refs", refs) < 0 ||
      PyDict_SetItemString(out, "stage_cached", cached) < 0 ||
      PyDict_SetItemString(out, "region", region) < 0 ||
      PyDict_SetItemString(out, "creator", creator) < 0 ||
      PyDict_SetItemString(out, "nholds", nholds) < 0)
    Py_CLEAR(out);
  Py_DECREF(adopted);
  Py_DECREF(kfree);
  Py_DECREF(units);
  Py_DECREF(refs);
  Py_XDECREF(cached);
  Py_XDECREF(region);
  Py_XDECREF(creator);
  Py_XDECREF(nholds);
  return out;
}

static PyObject *frame_inputs_live(PyObject *Py_UNUSED(m),
                                   PyObject *Py_UNUSED(arg)) {
  return PyLong_FromSsize_t(frame_creators_live);
}

// The Frame type object --------------------------------------------------------------

static PyMethodDef Frame_methods[] = {
  { "to_dict", (PyCFunction) Frame_to_dict, METH_NOARGS,
    frame_to_dict_doc },
  { "from_arrow", (PyCFunction)(void (*)(void)) Frame_from_arrow,
    METH_CLASS | METH_FASTCALL, frame_from_arrow_doc },
  { "__arrow_c_stream__", (PyCFunction)(void (*)(void))
    Frame_arrow_c_stream, METH_VARARGS | METH_KEYWORDS,
    frame_arrow_stream_doc },
  { "__reduce__", (PyCFunction) Frame_reduce, METH_NOARGS, NULL },
  { "_column", (PyCFunction) Frame_column, METH_O, frame_column_doc },
  { NULL, NULL, 0, NULL }
};

static PyGetSetDef Frame_getset[] = {
  { "names", (getter) Frame_names, NULL,
    "The column names (a tuple of str).", NULL },
  { "row_names", (getter) Frame_row_names_get, NULL,
    "The row names metadata: None for automatic, else a list of str or\n"
    "an int32 array. Not carried by to_dict() or the Arrow export.", NULL },
  { "_r_attrs", (getter) Frame_r_attrs_get, NULL,
    "The extended frame's stash: None, or (class_tuple, extras) with\n"
    "extras a list of (key, bytes) — R frame metadata carried verbatim\n"
    "for a pristine echo, never decoded.", NULL },
  { NULL, NULL, NULL, NULL, NULL }
};

static PySequenceMethods Frame_as_sequence = {
  .sq_length = (lenfunc) Frame_len,
};

PyTypeObject MizuFrameType = {
  PyVarObject_HEAD_INIT(NULL, 0)
  .tp_name = "pymizu.Frame",
  .tp_basicsize = sizeof(MizuFrame),
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_doc = "A data.frame's Python home: named columns with a row count.\n\n"
            "to_dict() returns the columns as a dict without an Arrow\n"
            "library, and __arrow_c_stream__ exports to polars, pyarrow, or\n"
            "pandas. from_arrow() constructs one from an Arrow producer, the\n"
            "opt-in zero-copy path for Python-to-Python channels. R frame\n"
            "metadata (classes, extra attributes) survives an unmodified\n"
            "round trip, while a rebuilt frame arrives in R as a plain\n"
            "data.frame.",
  .tp_dealloc = (destructor) Frame_dealloc,
  .tp_repr = (reprfunc) Frame_repr,
  .tp_as_sequence = &Frame_as_sequence,
  .tp_methods = Frame_methods,
  .tp_getset = Frame_getset,
  /* NULL blocks Frame() (a static type on base object never inherits
     tp_new — type_call raises): instances come from a channel receive,
     from_arrow(), or _frame_rebuild */
  .tp_new = NULL,
};

int mizu_py_frame_register(PyObject *m, PyObject *mizu_error) {
  MizuError = mizu_error;
  static PyMethodDef rebuild_def = {
    "_frame_rebuild", frame_rebuild, METH_VARARGS,
    "Rebuild a Frame from its pickle state (facade use only)."
  };
  static PyMethodDef debug_def = {
    "_frame_debug", frame_debug, METH_O,
    "Per-column adopted / known-free flags, the temporal columns' units, "
    "the hold refcount, and a root Frame's region name, zc words, creator "
    "ownership and remote-hold count (test-only)."
  };
  static PyMethodDef live_def = {
    "_frame_inputs_live", frame_inputs_live, METH_NOARGS,
    "The standalone map input regions this process still owns (test-only)."
  };
  PyObject *fn = PyCFunction_New(&live_def, NULL);
  if (fn == NULL) return -1;
  if (PyModule_AddObject(m, "_frame_inputs_live", fn) < 0) {
    Py_DECREF(fn);
    return -1;
  }
  /* Pickle requires the rebuild function's module. */
  PyObject *modname = PyModule_GetNameObject(m);
  if (modname == NULL) return -1;
  fn = PyCFunction_NewEx(&rebuild_def, NULL, modname);
  Py_DECREF(modname);
  if (fn == NULL) return -1;
  if (PyModule_AddObject(m, "_frame_rebuild", fn) < 0) {
    Py_DECREF(fn);
    return -1;
  }
  frame_rebuild_fn = fn;   /* borrowed stash: __reduce__ returns it */
  fn = PyCFunction_New(&debug_def, NULL);
  if (fn == NULL) return -1;
  if (PyModule_AddObject(m, "_frame_debug", fn) < 0) {
    Py_DECREF(fn);
    return -1;
  }
  if (PyType_Ready(&MizuFrameType) < 0) return -1;
  Py_INCREF(&MizuFrameType);
  return PyModule_AddObject(m, "Frame", (PyObject *) &MizuFrameType);
}
