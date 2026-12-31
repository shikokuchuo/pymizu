/* layout.c — the pymizu -> R layout writers: the shared leaf emitters
 * (an MIZH body plus an optional 'I' attrs blob, or an MIZS four-section
 * block, at a destination pointer) and the top-level SHM_VEC roots built
 * on them. The byte shapes mirror mizu's view.c writers; DESIGN.md's
 * staging policy keeps the string and list-tree layouts binding-side.
 *
 * Value-exactness (the stage_mizh_dim doctrine): a zero-copy tier must
 * be value-identical to what the 'I' writer emits for the same value, so
 * tier choice by size never changes semantics. Anything outside the
 * whitelist declines to the 'I' writer.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <stdatomic.h>
#include <string.h>

#include "pyinterop.h"
#include "pytensor.h"
#ifdef MIZU_TEST_HOOKS
#include "test_hooks.h"
#endif

static PyObject *MizuErr;   /* pymizu.MizuError (incref'd at registration) */

static int layout_fail(void) {
  if (!PyErr_Occurred())
    PyErr_SetString(MizuErr, "pymizu: layout writer size/capacity mismatch");
  return 1;
}

static int layout_add(uint64_t a, uint64_t b, uint64_t *out) {
  if (a > (uint64_t) INT64_MAX || b > (uint64_t) INT64_MAX - a) return 0;
  *out = a + b;
  return 1;
}

static int layout_mul(uint64_t a, uint64_t b, uint64_t *out) {
  if (a != 0 && b > (uint64_t) INT64_MAX / a) return 0;
  *out = a * b;
  return 1;
}

static int layout_align(uint64_t n, uint64_t *out) {
  if (!layout_add(n, 63, &n)) return 0;
  *out = n & ~UINT64_C(63);
  return 1;
}

static int layout_span(size_t cap, size_t off, size_t n) {
  return off <= cap && n <= cap - off;
}

static int layout_memcpy(uint8_t *dst, size_t cap, size_t off,
                         const void *src, size_t n) {
  if (!layout_span(cap, off, n)) return 0;
  memcpy(dst + off, src, n);
  return 1;
}

static int layout_memset(uint8_t *dst, size_t cap, size_t off, int c,
                         size_t n) {
  if (!layout_span(cap, off, n)) return 0;
  memset(dst + off, c, n);
  return 1;
}

/* The SHM_VEC commit shared by the three roots: the slot header over
   the staged region (the region name the payload), the producer loan
   retained. */
static int layout_shm_vec_commit(mizu_handle *h, mizu_shm *shm,
                                 mizu_slot_hdr *hdr, uint8_t *payload,
                                 uint32_t payload_cap, int type,
                                 uint64_t total) {
  if (shm->name_len <= 0 || (size_t) shm->name_len > (size_t) payload_cap ||
      total > (UINT64_MAX >> MIZU_AUX_HI_SHIFT))
    return layout_fail();
  hdr->kind = MIZU_KIND_SHM_VEC;
  hdr->len = (uint32_t) shm->name_len;
  hdr->aux = mizu_aux_shm_vec(type, total);
  memcpy(payload, shm->name, shm->name_len);
  mizu_stage_retain_zc(h, shm);
  return 0;
}

// The MIZS leaf ------------------------------------------------------------------

static int mizs_geometry(Py_ssize_t n, mizu_mizs_geom *g) {
  if (n < 0) return 0;
  uint64_t valid, offs, enc, data, bytes;
  if (!layout_add((uint64_t) n, 7, &bytes)) return 0;
  valid = bytes / 8;
  if (!layout_align(valid, &offs) ||
      !layout_add((uint64_t) n, 1, &bytes) ||
      !layout_mul(bytes, 8, &bytes) || !layout_align(bytes, &bytes) ||
      !layout_add(offs, bytes, &enc) || !layout_align((uint64_t) n, &bytes) ||
      !layout_add(enc, bytes, &data))
    return 0;
  g->validity = 0;
  g->offsets = (int64_t) offs;
  g->encoding = (int64_t) enc;
  g->data = (int64_t) data;
  return 1;
}

/* The probe's byte sum plus the block geometry: the whole block gates
   the tier, not str_bytes alone (1M empty strings are a ~9 MB block of
   offsets). 1 the probe hit, 0 decline. */
static int mizs_leaf_size(PyObject *obj, ix_string_labels *lb,
                          uint64_t *size, uint64_t *blob) {
  memset(lb, 0, sizeof(*lb));
  *blob = 0;
  int64_t str_bytes = 0;
  mizu_mizs_geom g;
  if (!mizu_py_strlist_probe(obj, &str_bytes) || str_bytes < 0 ||
      !mizs_geometry(PyList_GET_SIZE(obj), &g) ||
      !layout_add((uint64_t) g.data, (uint64_t) str_bytes, size))
    return 0;
  if (mizu_py_string_labels_of(obj, (uint64_t) PyList_GET_SIZE(obj), lb) < 0) {
    PyErr_Clear();
    return 0;
  }
  if (lb->names != NULL || lb->dim != NULL) {
    const size_t n = mizu_py_ix_string_blob(NULL, 0, lb);
    if (n == 0) {
      mizu_py_string_labels_clear(lb);
      return 0;
    }
    *blob = (uint64_t) n;
  }
  return 1;
}

static int mizs_blob_write(uint8_t *dst, size_t cap,
                           const ix_string_labels *lb, uint64_t expected) {
  if (expected == 0) return 0;
  if (expected > (uint64_t) SIZE_MAX) return layout_fail();
  const size_t wrote = mizu_py_ix_string_blob(dst, cap, lb);
  return wrote == (size_t) expected ? 0 : layout_fail();
}

/* The four-section fill at dst (validity, offsets, encoding, data). The
   exact probe-sized block is both the write bound and the publication
   extent. 0 written, 1 with MizuError set. */
static int mizs_leaf_write(uint8_t *dst, size_t cap, PyObject *obj,
                           uint64_t block, size_t *used) {
  const Py_ssize_t n = PyList_GET_SIZE(obj);
  mizu_mizs_geom g;
  if (block > (uint64_t) INT64_MAX || block > (uint64_t) SIZE_MAX ||
      !mizs_geometry(n, &g) || !layout_span(cap, 0, (size_t) block) ||
      block < (uint64_t) g.data)
    return layout_fail();
  uint64_t bytes;
  if (!layout_add((uint64_t) n, 7, &bytes)) return layout_fail();
  const size_t validity_bytes = (size_t) (bytes / 8);
  if (!layout_mul((uint64_t) n + 1, 8, &bytes) ||
      !layout_memset(dst, cap, (size_t) g.validity, 0xFF, validity_bytes) ||
      !layout_memset(dst, cap, (size_t) g.encoding, MIZU_CE_UTF8,
                     (size_t) n) ||
      !layout_span(cap, (size_t) g.offsets, (size_t) bytes))
    return layout_fail();
  uint8_t *validity = dst + g.validity;
  int64_t *offs = (int64_t *) (dst + g.offsets);
  uint8_t *enc = dst + g.encoding;
  uint8_t *data = dst + g.data;
  uint8_t *const end = dst + block;
  offs[0] = 0;
  int64_t run = 0;
  for (Py_ssize_t i = 0; i < n; i++) {
    PyObject *elt = PyList_GET_ITEM(obj, i);
    if (elt == Py_None) {
      validity[i >> 3] &= (uint8_t) ~(1u << (i & 7));
      enc[i] = 0;
    } else {
      Py_ssize_t len;
      const char *s = PyUnicode_AsUTF8AndSize(elt, &len);
      if (s == NULL) {
        PyErr_SetString(MizuErr, "pymizu: string staging failed");
        return 1;
      }
      if ((size_t) len > (size_t) (end - data)) return layout_fail();
      memcpy(data, s, (size_t) len);
      data += len;
      run += (int64_t) len;
    }
    offs[i + 1] = run;
  }
  if (data != end) return layout_fail();
  *used = (size_t) block;
  return 0;
}

/* A top-level list[str | None] staged as SHM_VEC: one MIZS layout write
   into a spill region, the region name as the payload. -1 declines to
   the 'I' writer's 0x0b copy; 0 staged; 1 the defensive raise past the
   checkout (the abandoned checkout rolls back at the next verb entry). */
static mizu_py_stage_rc mizs_root(PyObject *obj, uint64_t block, uint64_t blob,
                                  const ix_string_labels *lb,
                                  mizu_slot_hdr *hdr, uint8_t *payload,
                                  uint32_t inline_max, mizu_handle *h) {
  const Py_ssize_t n = PyList_GET_SIZE(obj);
  const uint64_t zc_gate = mizu_py_zc_gate(inline_max);
  uint64_t extent, total;
  if (!layout_add(block, blob, &extent) ||
      !layout_add(MIZU_HEADER_SIZE, extent, &total))
    return PY_STAGE_DECLINE;
  /* the churn read behind the size gate (the single-read discipline) */
  if (extent < zc_gate || mizu_handle_churn(h)) return PY_STAGE_DECLINE;
  mizu_shm *shm;
  if (mizu_stage_spill_get_zc(h, (size_t) total, &shm) != MIZU_OK)
    return PY_STAGE_DECLINE;
  uint8_t *base = (uint8_t *) shm->addr;
  size_t used = 0;
  if (mizs_leaf_write(base + MIZU_HEADER_SIZE, (size_t) block, obj, block,
                      &used) != 0 ||
      mizs_blob_write(base + MIZU_HEADER_SIZE + block, (size_t) blob, lb,
                      blob) != 0) {
    mizu_stage_rollback(h);
    return PY_STAGE_RAISED;
  }
#ifdef MIZU_TEST_HOOKS
  pymizu_test_short_rewrite(&used);
#endif
  if (used != (size_t) block) {
    mizu_stage_rollback(h);
    (void) layout_fail();
    return PY_STAGE_RAISED;
  }
  /* the header last, mizs_write's discipline: the prefix zeroed first,
     the fields over it; spill_get_zc cleared [24, 64), then retain_zc
     stores the producer loan over the zeroed refcount word */
  const uint32_t magic = MIZU_MAGIC_STR;
  const int64_t n64 = (int64_t) n;
  const int64_t sd = (int64_t) block;
  const int32_t asz = (int32_t) blob;
  if (!layout_memset(base, MIZU_HEADER_SIZE, 0, 0, MIZU_ZC_REFCOUNT_OFF) ||
      !layout_memcpy(base, MIZU_HEADER_SIZE, 0, &magic, 4) ||
      !layout_memcpy(base, MIZU_HEADER_SIZE, MIZU_MIZS_ATTRS_OFF, &asz, 4) ||
      !layout_memcpy(base, MIZU_HEADER_SIZE, MIZU_MIZS_COUNT_OFF, &n64, 8) ||
      !layout_memcpy(base, MIZU_HEADER_SIZE, MIZU_MIZS_STR_SIZE_OFF, &sd, 8)) {
    mizu_stage_rollback(h);
    (void) layout_fail();
    return PY_STAGE_RAISED;
  }
  const int rc = layout_shm_vec_commit(h, shm, hdr, payload, inline_max,
                                       MIZU_TYPE_STR, total);
  if (rc != 0) mizu_stage_rollback(h);
  return rc == 0 ? PY_STAGE_OK : PY_STAGE_RAISED;
}

// The MIZH leaf ------------------------------------------------------------------

/* The leaf classification: what one mizh_leaf_* call serves — an
   exact-buffer identity dtype array (any strides, 1..32 dims, an
   int32-bounded shape, an overflow-checked total) or a datetime64 /
   timedelta64 array or scalar (the 'I' writer's unit whitelist, at most
   1-D). The temporal probe runs ahead of any buffer acquisition —
   numpy refuses the buffer protocol for temporal dtypes. */
enum { PYMIZU_LEAF_ND_MAX = 32 };
MIZU_STATIC_ASSERT(PYMIZU_LEAF_ND_MAX == IX_NDIM_MAX,
                   "layout and interop readers share the axis bound");

typedef struct {
  Py_buffer v;          /* identity: the acquired view (held) */
  const cvt_row *row;   /* identity: the dtype's identity row */
  int type;             /* identity: the wire type */
  mizu_py_np_temporal_kind temporal;
  mizu_py_tunit unit;
  int nd;
  int32_t dims[PYMIZU_LEAF_ND_MAX];     /* the {dim} blob's intv form */
  int64_t shape[PYMIZU_LEAF_ND_MAX];
  int64_t strides[PYMIZU_LEAF_ND_MAX];  /* bytes */
  uint64_t total;
  int f_contig;         /* the F-order verdict (length-1 axes exempt) */
  /* the label stash (MIZU_CAP_LABELED): a DimArray's, validated */
  int labeled;
  ix_labels lb;
  size_t labels_size;
  size_t dimnames_size;
  /* temporal: the held int64 counts (the .view form) */
  PyObject *tview;
  Py_buffer tbv;
  int tgot;
  const int64_t *counts;
  uint64_t nat;         /* the write's NA count (roots' validity stamp) */
  /* factor: the held parts, type the INT of its codes */
  int factor;
  mizu_py_factor_parts fp;
  size_t factor_blob_size;
} pymizu_leaf;

static void leaf_release(pymizu_leaf *lf) {
  if (lf->factor) {
    mizu_py_factor_parts_clear(&lf->fp);
    lf->factor = 0;
  } else if (lf->temporal) {
    if (lf->tgot) PyBuffer_Release(&lf->tbv);
    Py_XDECREF(lf->tview);
  } else if (lf->type != 0) {
    PyBuffer_Release(&lf->v);
  }
  if (lf->labeled) {
    mizu_py_labels_clear(&lf->lb);
    lf->labeled = 0;
  }
  lf->type = 0;
  lf->temporal = NP_TEMPORAL_NONE;
}

/* The int64 counts behind a temporal array or scalar (the shared probe).
   0 ok (the view and buffer held;
   leaf_release), -1 a value that cannot cross (nd > 1 included — the
   'I' writer's decline set). */
static int temporal_counts(PyObject *obj, pymizu_leaf *lf) {
  if (mizu_py_temporal_counts(obj, &lf->tview, &lf->tbv) != 0) return -1;
  lf->tgot = 1;
  if (lf->tbv.len < 0 || lf->tbv.len % 8 != 0) return -1;
  lf->counts = (const int64_t *) lf->tbv.buf;
  lf->total = (uint64_t) (lf->tbv.len / 8);
  return 0;
}

/* 1 classified (the buffer / the counts view is held; leaf_release),
   0 not layout material (no error). */
static int leaf_classify(PyObject *obj, pymizu_leaf *lf) {
  memset(lf, 0, sizeof *lf);
  if (mizu_py_factor_check(obj)) {
    if (mizu_py_factor_parts_get(obj, &lf->fp) < 0) {
      PyErr_Clear();
      return 0;
    }
    if (!mizu_py_factor_codes_ok(&lf->fp)) {
      mizu_py_factor_parts_clear(&lf->fp);
      return 0;
    }
    lf->factor = 1;
    lf->type = MIZU_TYPE_INT;
    lf->nd = 1;
    lf->total = (uint64_t) lf->fp.n;
    return 1;
  }
  mizu_py_tunit unit = TU_NONE;
  lf->temporal = mizu_py_np_temporal_unit(obj, &unit);
  if (lf->temporal) {
    if (unit == TU_CAL || unit == TU_SUB || unit == TU_NONE) return 0;
    /* a labeled temporal has no labeled shape (a named Date / POSIXct
       stays declined): the 'I' writer names the rule */
    if (mizu_py_dimarray_labeled(obj)) return 0;
    lf->unit = unit;
    lf->nd = 1;
    if (temporal_counts(obj, lf) < 0) {
      leaf_release(lf);
      return 0;
    }
    return 1;
  }
  if (mizu_py_buffer_subclass_reject(obj)) return 0;
  /* FULL_RO fills strides always (the ixw_buffer precedent) */
  if (PyObject_GetBuffer(obj, &lf->v, PyBUF_FULL_RO) < 0) {
    PyErr_Clear();
    return 0;
  }
  const int nd = lf->v.ndim;
  const cvt_row *row = mizu_py_cvt_for_buffer(lf->v.format, lf->v.itemsize);
  const int type = mizu_py_wire_type_of_row(row);
  if (lf->v.suboffsets != NULL || nd < 1 || nd > PYMIZU_LEAF_ND_MAX ||
      type == 0 || lf->v.len < 0)
    goto fail;
  const uint64_t elt = (uint64_t) mizu_type_elt_size(type);
  if ((uint64_t) lf->v.len % elt != 0) goto fail;  /* exporter padding */
  uint64_t total = 1;
  for (int i = 0; i < nd; i++) {
    if (lf->v.shape[i] < 0 || lf->v.shape[i] > INT32_MAX) goto fail;
    const uint64_t d = (uint64_t) lf->v.shape[i];
    if (d != 0 && total > UINT64_MAX / d) goto fail;
    total *= d;
    lf->dims[i] = (int32_t) lf->v.shape[i];
    lf->shape[i] = (int64_t) lf->v.shape[i];
  }
  if (total != (uint64_t) lf->v.len / elt) goto fail;
  if (lf->v.strides != NULL) {
    for (int i = 0; i < nd; i++)
      lf->strides[i] = (int64_t) lf->v.strides[i];
  } else {
    /* defence against a non-conforming exporter: C-order */
    int64_t acc = (int64_t) lf->v.itemsize;
    for (int i = nd - 1; i >= 0; i--) {
      lf->strides[i] = acc;
      acc *= lf->shape[i];
    }
  }
  /* the F-order verdict: an explicit walk, never a contiguity flag (a
     wire gate must not trust a third-party exporter); axes of length
     <= 1 exempt their stride, numpy's own rule */
  int f_contig = 1;
  int64_t expect = (int64_t) lf->v.itemsize;
  for (int i = 0; i < nd; i++) {
    if (lf->shape[i] > 1 && lf->strides[i] != expect) {
      f_contig = 0;
      break;
    }
    expect *= lf->shape[i];
  }
  lf->type = type;
  lf->row = row;
  lf->nd = nd;
  lf->total = total;
  lf->f_contig = f_contig;
  /* the label stash (MIZU_CAP_LABELED): an invalid one declines the
     leaf — the 'I' writer re-validates and names the rule */
  if (mizu_py_labels_of(obj, nd, lf->shape, &lf->lb) < 0) {
    PyErr_Clear();
    leaf_release(lf);
    return 0;
  }
  lf->labeled = lf->lb.names != NULL || lf->lb.dimnames != NULL ||
    lf->lb.axis_names != NULL || lf->lb.table;
  return 1;
fail:
  PyBuffer_Release(&lf->v);
  lf->type = 0;
  return 0;
}

// The attribute blobs (complete 'I' streams, the corpus-pinned shapes) -----------

/* A NULL destination sizes without applying cap; a real destination
   checks every put before its write and requires the write to equal the
   independently sized put. */
typedef struct {
  uint8_t *dst;
  size_t cap;
  size_t used;
  int failed;
} layout_blob;

static uint8_t *blob_at(uint8_t *dst, size_t sz) {
  return dst != NULL ? dst + sz : NULL;
}

static void blob_advance(layout_blob *w, size_t n) {
  if (n > (size_t) INT64_MAX - w->used) {
    w->failed = 1;
    return;
  }
  w->used += n;
}

#define LAYOUT_BLOB_PUT(w, call) do { \
    if (!(w)->failed) { \
      if ((w)->dst == NULL) { \
        size_t n_ = (call); \
        if (n_ == 0) (w)->failed = 1; \
        else blob_advance((w), n_); \
        break; \
      } \
      uint8_t *save_ = (w)->dst; \
      (w)->dst = NULL; \
      size_t n_ = (call); \
      (w)->dst = save_; \
      if (n_ == 0 || !layout_span((w)->cap, (w)->used, n_)) { \
        (w)->failed = 1; \
        break; \
      } \
      size_t wrote_ = (call); \
      if (wrote_ != n_) (w)->failed = 1; \
      else blob_advance((w), n_); \
    } \
  } while (0)

static void blob_labels(layout_blob *w, pymizu_leaf *lf) {
  if (w->failed) return;
  size_t n = lf->labels_size;
  if (n == 0) {
    n = mizu_py_ix_labels_strv(NULL, 0, lf->lb.names,
                               PySequence_Size(lf->lb.names));
    if (n == 0) {
      w->failed = 1;
      return;
    }
    lf->labels_size = n;
  }
  if (w->dst == NULL) {
    blob_advance(w, n);
    return;
  }
  if (!layout_span(w->cap, w->used, n)) {
    w->failed = 1;
    return;
  }
  const size_t wrote = mizu_py_ix_labels_strv(
    w->dst + w->used, n, lf->lb.names, PySequence_Size(lf->lb.names));
  if (wrote != n) w->failed = 1;
  else blob_advance(w, n);
}

static void blob_dimnames(layout_blob *w, pymizu_leaf *lf) {
  if (w->failed) return;
  size_t n = lf->dimnames_size;
  if (n == 0) {
    n = mizu_py_ix_dimnames(NULL, 0, lf->lb.dimnames, lf->lb.axis_names,
                            lf->nd);
    if (n == 0) {
      w->failed = 1;
      return;
    }
    lf->dimnames_size = n;
  }
  if (w->dst == NULL) {
    blob_advance(w, n);
    return;
  }
  if (!layout_span(w->cap, w->used, n)) {
    w->failed = 1;
    return;
  }
  const size_t wrote = mizu_py_ix_dimnames(
    w->dst + w->used, n, lf->lb.dimnames, lf->lb.axis_names, lf->nd);
  if (wrote != n) w->failed = 1;
  else blob_advance(w, n);
}

/* The class value's strv form: the 0x04 scalar at length 1
   (ixe_class's shape). */
static void blob_class(layout_blob *w, const char *const *names, int n) {
  if (n == 1) {
    LAYOUT_BLOB_PUT(w, mizu_ix_put_str(blob_at(w->dst, w->used), names[0],
                                      (int32_t) strlen(names[0])));
    return;
  }
  LAYOUT_BLOB_PUT(w, mizu_ix_put_strv_begin(blob_at(w->dst, w->used),
                                            (uint64_t) n));
  for (int i = 0; i < n; i++)
    LAYOUT_BLOB_PUT(w, mizu_ix_put_strelt(blob_at(w->dst, w->used), names[i],
                                         (int32_t) strlen(names[i])));
}

/* The {dim} blob of an attributed MIZH root: byte-identical to
   the 'I' writer's dict portion (the corpus's mat-2x3 form) by
   construction — sized and written through the same put helpers. */
static void blob_dim(layout_blob *w, const int32_t *dims, int nd) {
  LAYOUT_BLOB_PUT(w, mizu_ix_put_header(blob_at(w->dst, w->used)));
  LAYOUT_BLOB_PUT(w, mizu_ix_put_dict_begin(blob_at(w->dst, w->used), 1));
  LAYOUT_BLOB_PUT(w, mizu_ix_put_key(blob_at(w->dst, w->used),
                                     MIZU_IX_ATTR_DIM,
                                     IX_KEYLEN(MIZU_IX_ATTR_DIM)));
  LAYOUT_BLOB_PUT(w, mizu_ix_put_vec(blob_at(w->dst, w->used), MIZU_TYPE_INT,
                                     dims, (uint64_t) nd));
}

/* The temporal blob: {class} for Date, {class, tzone = "UTC"} for
   POSIXct, {class, units = "secs"} for difftime — the ixe_date /
   ixe_posixct / ixe_difftime dicts. */
static void blob_temporal(layout_blob *w, const pymizu_leaf *lf) {
  static const char *date[1] = { MIZU_IX_CLASS_DATE };
  static const char *posix[2] = { MIZU_IX_CLASS_POSIXCT,
                                  MIZU_IX_CLASS_POSIXT };
  static const char *diff[1] = { MIZU_IX_CLASS_DIFFTIME };
  LAYOUT_BLOB_PUT(w, mizu_ix_put_header(blob_at(w->dst, w->used)));
  if (lf->temporal == NP_TEMPORAL_TIMEDELTA) {
    LAYOUT_BLOB_PUT(w, mizu_ix_put_dict_begin(blob_at(w->dst, w->used), 2));
    LAYOUT_BLOB_PUT(w, mizu_ix_put_key(blob_at(w->dst, w->used),
                                       MIZU_IX_ATTR_CLASS,
                                       IX_KEYLEN(MIZU_IX_ATTR_CLASS)));
    blob_class(w, diff, 1);
    LAYOUT_BLOB_PUT(w, mizu_ix_put_key(blob_at(w->dst, w->used),
                                       MIZU_IX_ATTR_UNITS,
                                       IX_KEYLEN(MIZU_IX_ATTR_UNITS)));
    LAYOUT_BLOB_PUT(w, mizu_ix_put_str(blob_at(w->dst, w->used),
                                       MIZU_IX_UNIT_SECS,
                                       (int32_t) IX_KEYLEN(MIZU_IX_UNIT_SECS)));
    return;
  }
  if (lf->unit == TU_DAY || lf->unit == TU_WEEK) {
    LAYOUT_BLOB_PUT(w, mizu_ix_put_dict_begin(blob_at(w->dst, w->used), 1));
    LAYOUT_BLOB_PUT(w, mizu_ix_put_key(blob_at(w->dst, w->used),
                                       MIZU_IX_ATTR_CLASS,
                                       IX_KEYLEN(MIZU_IX_ATTR_CLASS)));
    blob_class(w, date, 1);
    return;
  }
  LAYOUT_BLOB_PUT(w, mizu_ix_put_dict_begin(blob_at(w->dst, w->used), 2));
  LAYOUT_BLOB_PUT(w, mizu_ix_put_key(blob_at(w->dst, w->used),
                                     MIZU_IX_ATTR_CLASS,
                                     IX_KEYLEN(MIZU_IX_ATTR_CLASS)));
  blob_class(w, posix, 2);
  LAYOUT_BLOB_PUT(w, mizu_ix_put_key(blob_at(w->dst, w->used),
                                     MIZU_IX_ATTR_TZONE,
                                     IX_KEYLEN(MIZU_IX_ATTR_TZONE)));
  LAYOUT_BLOB_PUT(w, mizu_ix_put_str(blob_at(w->dst, w->used), "UTC", 3));
}

/* The leaf sizes: body the MIZH element bytes, blob the attrs stream
   (0 when none — a 1-D identity leaf). */
static uint64_t mizh_leaf_body_size(const pymizu_leaf *lf) {
  return (uint64_t) (lf->factor ? lf->fp.buf.len :
                     lf->temporal ? lf->tbv.len : lf->v.len);
}

/* The capability bits a leaf's blob asks of the peer. */
static uint32_t mizh_leaf_caps(const pymizu_leaf *lf, uint64_t blob) {
  if (lf->factor) return mizu_py_factor_caps(&lf->fp);
  return (blob != 0 ? MIZU_CAP_ATTRS : 0u) |
    (lf->labeled ? MIZU_CAP_LABELED : 0u);
}

static void blob_factor(layout_blob *w, pymizu_leaf *lf) {
  if (w->failed) return;
  size_t n = lf->factor_blob_size;
  if (n == 0) {
    n = mizu_py_ix_factor_blob(NULL, 0, &lf->fp);
    if (n == 0) {
      w->failed = 1;
      return;
    }
    lf->factor_blob_size = n;
  }
  if (w->dst == NULL) {
    blob_advance(w, n);
    return;
  }
  if (!layout_span(w->cap, w->used, n)) {
    w->failed = 1;
    return;
  }
  const size_t wrote = mizu_py_ix_factor_blob(w->dst + w->used, n, &lf->fp);
  if (wrote != n) w->failed = 1;
  else blob_advance(w, n);
}

/* The labeled blob (MIZU_CAP_LABELED): {names} for a 1-D array, or
   {dim, dimnames[, class = "table"]} — the corpus-pinned wire forms,
   sized and written through the shared put helpers (the 'I' writer's
   ixe_named_vec / ixe_dim_labeled dicts byte-for-byte). */
static void blob_labeled(layout_blob *w, pymizu_leaf *lf) {
  LAYOUT_BLOB_PUT(w, mizu_ix_put_header(blob_at(w->dst, w->used)));
  if (lf->lb.names != NULL) {
    LAYOUT_BLOB_PUT(w, mizu_ix_put_dict_begin(blob_at(w->dst, w->used), 1));
    LAYOUT_BLOB_PUT(w, mizu_ix_put_key(blob_at(w->dst, w->used),
                                       MIZU_IX_ATTR_NAMES,
                                       IX_KEYLEN(MIZU_IX_ATTR_NAMES)));
    blob_labels(w, lf);
    return;
  }
  LAYOUT_BLOB_PUT(w, mizu_ix_put_dict_begin(
    blob_at(w->dst, w->used), (uint64_t) (lf->lb.table ? 3 : 2)));
  LAYOUT_BLOB_PUT(w, mizu_ix_put_key(blob_at(w->dst, w->used),
                                     MIZU_IX_ATTR_DIM,
                                     IX_KEYLEN(MIZU_IX_ATTR_DIM)));
  if (lf->nd == 1) {
    LAYOUT_BLOB_PUT(w, mizu_ix_put_int(blob_at(w->dst, w->used), lf->dims[0]));
  } else {
    LAYOUT_BLOB_PUT(w, mizu_ix_put_vec(blob_at(w->dst, w->used), MIZU_TYPE_INT,
                                       lf->dims, (uint64_t) lf->nd));
  }
  LAYOUT_BLOB_PUT(w, mizu_ix_put_key(blob_at(w->dst, w->used),
                                     MIZU_IX_ATTR_DIMNAMES,
                                     IX_KEYLEN(MIZU_IX_ATTR_DIMNAMES)));
  blob_dimnames(w, lf);
  if (lf->lb.table) {
    LAYOUT_BLOB_PUT(w, mizu_ix_put_key(blob_at(w->dst, w->used),
                                       MIZU_IX_ATTR_CLASS,
                                       IX_KEYLEN(MIZU_IX_ATTR_CLASS)));
    LAYOUT_BLOB_PUT(w, mizu_ix_put_str(
      blob_at(w->dst, w->used), MIZU_IX_CLASS_TABLE,
      (int32_t) IX_KEYLEN(MIZU_IX_CLASS_TABLE)));
  }
}

static void mizh_leaf_blob_march(layout_blob *w, pymizu_leaf *lf) {
  if (lf->factor) blob_factor(w, lf);
  else if (lf->temporal) blob_temporal(w, lf);
  else if (lf->labeled) blob_labeled(w, lf);
  else if (lf->nd >= 2) blob_dim(w, lf->dims, lf->nd);
}

static int mizh_leaf_blob_size(pymizu_leaf *lf, uint64_t *size) {
  layout_blob w = { NULL, 0, 0, 0 };
  mizh_leaf_blob_march(&w, lf);
  if (w.failed) return 0;
  *size = (uint64_t) w.used;
  return 1;
}

/* The body: the identity buffer's F-order flat (the contiguous memcpy
   when the verdict holds, the shared gather otherwise) or the temporal
   counts scaled to double seconds/days — value-identical to the 'I'
   writer's vector body for the same value. NaT (INT64_MIN) becomes the
   NA payload, counted for the root's validity stamp, as a factor's NA
   codes are. */
static int mizh_leaf_body_write(uint8_t *dst, size_t cap, pymizu_leaf *lf) {
  const size_t body = (size_t) mizh_leaf_body_size(lf);
  if (!layout_span(cap, 0, body)) return layout_fail();
  if (lf->factor) {
    lf->nat = mizu_py_factor_body(dst, &lf->fp);
    return 0;
  }
  if (lf->temporal) {
    double scale;
    if (lf->temporal == NP_TEMPORAL_TIMEDELTA)
      scale = mizu_py_difftime_scale(lf->unit);
    else if (lf->unit == TU_DAY || lf->unit == TU_WEEK)
      scale = lf->unit == TU_WEEK ? 7.0 : 1.0;   /* Date days */
    else
      scale = mizu_py_temporal_scale(lf->unit);   /* POSIXct seconds */
    lf->nat = 0;
    for (uint64_t i = 0; i < lf->total; i++) {
      if (lf->counts[i] == INT64_MIN) {
        const uint64_t bits = MIZU_NA_REAL_R_BITS;
        memcpy(dst + 8 * i, &bits, 8);
        lf->nat++;
      } else {
        double v = (double) lf->counts[i] * scale;
        memcpy(dst + 8 * i, &v, 8);
      }
    }
    return 0;
  }
  if (lf->f_contig) {
    memcpy(dst, lf->v.buf, body);
    return 0;
  }
  cvt_warn warn;
  memset(&warn, 0, sizeof warn);
  mizu_py_nd_gather(dst, (const uint8_t *) lf->v.buf, lf->nd, lf->shape,
                    lf->strides, lf->row, &warn);
  return 0;
}

static int mizh_leaf_blob_write(uint8_t *dst, size_t cap,
                                pymizu_leaf *lf, uint64_t expected) {
  layout_blob w = { dst, cap, 0, 0 };
  mizh_leaf_blob_march(&w, lf);
#ifdef MIZU_TEST_HOOKS
  pymizu_test_short_rewrite(&w.used);
#endif
  if (w.failed || (uint64_t) w.used != expected) return layout_fail();
  return 0;
}

static int mizh_leaf_write(uint8_t *dst, size_t cap, pymizu_leaf *lf,
                           uint64_t body, uint64_t blob) {
  uint64_t total;
  if (!layout_add(body, blob, &total) || total > (uint64_t) SIZE_MAX ||
      !layout_span(cap, 0, (size_t) total) ||
      mizh_leaf_body_write(dst, (size_t) body, lf) != 0 ||
      mizh_leaf_blob_write(dst + body, (size_t) blob, lf, blob) != 0)
    return PyErr_Occurred() ? 1 : layout_fail();
  return 0;
}

/* A top-level buffer or temporal array staged as SHM_VEC: one MIZH
   layout write plus the attrs blob tail — the peer wraps a matrix view
   (no copy, no transpose) or a POSIXct / Date / difftime view. -1
   declines to the 'I' writer's value-exact copy; 0 staged. */
static mizu_py_stage_rc mizh_root(pymizu_leaf *lf, uint64_t body,
                                  uint64_t blob, mizu_slot_hdr *hdr,
                                  uint8_t *payload, uint32_t inline_max,
                                  mizu_handle *h) {
  uint64_t extent, total;
  if (!layout_add(body, blob, &extent) ||
      !layout_add(MIZU_HEADER_SIZE, extent, &total)) {
    PyErr_Clear();
    return PY_STAGE_DECLINE;
  }
  const uint64_t zc_gate = mizu_py_zc_gate(inline_max);
  if (extent < zc_gate || mizu_handle_churn(h)) return PY_STAGE_DECLINE;
  mizu_shm *shm;
  if (mizu_stage_spill_get_zc(h, (size_t) total, &shm) != MIZU_OK)
    return PY_STAGE_DECLINE;
  uint8_t *base = (uint8_t *) shm->addr;
  const int type = lf->temporal ? MIZU_TYPE_REAL : lf->type;
  if (!layout_span((size_t) total, 0, MIZU_HEADER_SIZE)) {
    mizu_stage_rollback(h);
    (void) layout_fail();
    return PY_STAGE_RAISED;
  }
  mizu_py_mizh_write_staged(base, type, (int64_t) lf->total);
  if (mizh_leaf_write(base + MIZU_HEADER_SIZE, (size_t) extent, lf, body,
                      blob) != 0) {
    mizu_stage_rollback(h);
    return PY_STAGE_RAISED;
  }
  /* the validity stamp (roots only): an identity buffer carries no NAs
     (stage_raw's stamp, mizu's type != RAWSXP exclusion); a temporal
     array or a factor claims known-NA-free only when its body write saw
     no NA — otherwise the pair stays absent and R reads the in-band NA
     payload */
  if (lf->temporal || lf->factor ? lf->nat == 0 : type != MIZU_TYPE_RAW)
    mizu_mizh_validity_set(base, 0, -1);
  const int64_t asz = (int64_t) blob;
  if (!layout_memcpy(base, (size_t) total, MIZU_MIZH_ATTRS_OFF, &asz, 8)) {
    mizu_stage_rollback(h);
    (void) layout_fail();
    return PY_STAGE_RAISED;
  }
  const int rc = layout_shm_vec_commit(h, shm, hdr, payload, inline_max, type,
                                       total);
  if (rc != 0) mizu_stage_rollback(h);
  return rc == 0 ? PY_STAGE_OK : PY_STAGE_RAISED;
}

// The MIZL tree ------------------------------------------------------------------

/* The 32-byte directory entry (mizu.h's map; the reader's
   mizu_mizl_entry carries the validity pair separately). */
typedef struct {
  int64_t data_offset;
  int64_t data_size;
  int32_t sexptype;
  int32_t attrs_size;
  int64_t length;
} pymizu_mizl_ent;

MIZU_STATIC_ASSERT(sizeof(pymizu_mizl_ent) == MIZU_MIZL_ENTRY_SIZE &&
                   offsetof(pymizu_mizl_ent, data_offset) ==
                     MIZU_MIZL_DATA_OFFSET_OFF &&
                   offsetof(pymizu_mizl_ent, data_size) ==
                     MIZU_MIZL_DATA_SIZE_OFF &&
                   offsetof(pymizu_mizl_ent, sexptype) ==
                     MIZU_MIZL_SEXPTYPE_OFF &&
                   offsetof(pymizu_mizl_ent, attrs_size) ==
                     MIZU_MIZL_ENTRY_ATTRS_SIZE_OFF &&
                   offsetof(pymizu_mizl_ent, length) == MIZU_MIZL_LENGTH_OFF,
                   "pymizu_mizl_ent is the MIZL wire directory prefix");

/* The remote-validity tail's row: a {reserved, claim} int64 pair per
   element. */
#define MIZL_VALID_ROW (2 * sizeof(int64_t))

/* A dict node's names blob: a complete 'I' stream whose value is the
   one-key dict, the strv form scalar at length 1 (ixe_names' shape).
   The keys were UTF-8-validated by the size pass. */
static int names_blob(uint8_t *dst, size_t cap, PyObject *obj, size_t *used) {
  layout_blob w = { dst, cap, 0, 0 };
  const Py_ssize_t n = PyDict_Size(obj);
  LAYOUT_BLOB_PUT(&w, mizu_ix_put_header(blob_at(w.dst, w.used)));
  LAYOUT_BLOB_PUT(&w, mizu_ix_put_dict_begin(blob_at(w.dst, w.used), 1));
  LAYOUT_BLOB_PUT(&w, mizu_ix_put_key(blob_at(w.dst, w.used),
                                      MIZU_IX_ATTR_NAMES,
                                      IX_KEYLEN(MIZU_IX_ATTR_NAMES)));
  PyObject *k, *v;
  Py_ssize_t pos = 0;
  if (n == 1) {
    if (!PyDict_Next(obj, &pos, &k, &v)) w.failed = 1;
    if (!w.failed) {
      Py_ssize_t len;
      const char *s = PyUnicode_AsUTF8AndSize(k, &len);
      if (s == NULL || len > INT32_MAX) w.failed = 1;
      else
        LAYOUT_BLOB_PUT(&w, mizu_ix_put_str(blob_at(w.dst, w.used), s,
                                           (int32_t) len));
    }
  } else {
    LAYOUT_BLOB_PUT(&w, mizu_ix_put_strv_begin(blob_at(w.dst, w.used),
                                               (uint64_t) n));
    Py_ssize_t i = 0;
    while (!w.failed && PyDict_Next(obj, &pos, &k, &v)) {
      if (i >= n) {
        w.failed = 1;
        break;
      }
      Py_ssize_t len;
      const char *s = PyUnicode_AsUTF8AndSize(k, &len);
      if (s == NULL || len > INT32_MAX) {
        w.failed = 1;
        break;
      }
      LAYOUT_BLOB_PUT(&w, mizu_ix_put_strelt(blob_at(w.dst, w.used), s,
                                            (int32_t) len));
      i++;
    }
    if (i != n) w.failed = 1;
  }
  if (w.failed || PyDict_Size(obj) != n) return 0;
  *used = w.used;
  return 1;
}

/* A dict's keys are tree material: every key an exact str, UTF-8
   encodable (a lone surrogate vetoes). */
static int tree_dict_keys_ok(PyObject *obj) {
  PyObject *k, *v;
  Py_ssize_t pos = 0;
  while (PyDict_Next(obj, &pos, &k, &v)) {
    if (!PyUnicode_CheckExact(k)) return 0;
    Py_ssize_t len;
    if (PyUnicode_AsUTF8AndSize(k, &len) == NULL || len > INT32_MAX) {
      PyErr_Clear();
      return 0;
    }
  }
  return 1;
}

/* A tensor element, by the 'I' writer's dispatch, or NULL. */
static const mizu_py_tensor_src *leaf_tensor(PyObject *elt,
                                             mizu_py_tensor_walk *tensors) {
  const mizu_py_tensor_src *src;
  const mizu_py_tensor_kind kind = mizu_py_tensor_walk_next(
    tensors, elt, PY_TENSOR_VIEW | PY_TENSOR_DLPACK, MIZU_CAP_MIZT, &src,
    NULL);
  if (kind == PY_TENSOR_KIND_RAISED)
    PyErr_Clear();   /* the 'I' writer names the refusal */
  return kind == PY_TENSOR_KIND_VALUE ? src : NULL;
}

/* The element veto/size walk: 1 tree material (size takes the exact
   data span, caps the capability conjunction, remote a direct remote
   leaf — the node's validity-table reserve keys on it), 0 the whole
   tree declines to the 'I' copy. Veto before sum — a decline costs the
   walk prefix, never a data pass. */
static int tree_node_size(PyObject *obj, unsigned depth, uint64_t *size,
                          uint32_t *caps, mizu_py_tensor_walk *tensors);

static int tree_elt_size(PyObject *elt, unsigned depth, uint64_t *size,
                         uint32_t *caps, int *remote,
                         mizu_py_tensor_walk *tensors) {
  if (PyBool_Check(elt)) {
    *size = 4;
    return 1;
  }
  if (PyLong_CheckExact(elt)) {
    long long v;
    if (mizu_py_long_as_long_long(elt, &v) < 0) {
      PyErr_Clear();
      return 0;   /* past int64: no portable home */
    }
    /* INT in the R-safe int32 range — INT32_MIN is NA_integer_, so a
       leaf carrying exactly -2^31 would read back NA — else INT64 (the
       'I' reader widens the same values to a class-only integer64;
       INT64_MIN mirrors its NA handling) */
    *size = v > INT32_MIN && v <= INT32_MAX ? 4 : 8;
    return 1;
  }
  if (PyFloat_CheckExact(elt)) {
    *size = 8;
    return 1;
  }
  if (PyComplex_CheckExact(elt)) {
    *size = 16;
    return 1;
  }
  if (PyUnicode_CheckExact(elt)) {
    Py_ssize_t len;
    mizu_mizs_geom g;
    if (PyUnicode_AsUTF8AndSize(elt, &len) == NULL || len > INT32_MAX) {
      PyErr_Clear();   /* a lone surrogate vetoes */
      return 0;
    }
    if (!mizs_geometry(1, &g) ||
        !layout_add((uint64_t) g.data, (uint64_t) len, size))
      return 0;
    *caps |= MIZU_CAP_MIZS;
    return 1;
  }
  if (PyBytes_CheckExact(elt)) {
    *size = (uint64_t) PyBytes_GET_SIZE(elt);
    return 1;
  }
  if (PyList_CheckExact(elt) || mizu_py_string_vector_check(elt)) {
    uint64_t block = 0, blob = 0;
    ix_string_labels lb;
    if (mizs_leaf_size(elt, &lb, &block, &blob)) {
      const int ok = blob <= INT32_MAX && layout_add(block, blob, size);
      *caps |= MIZU_CAP_MIZS;
      if (blob != 0) *caps |= MIZU_CAP_ATTRS | MIZU_CAP_LABELED_STR;
      mizu_py_string_labels_clear(&lb);
      return ok;
    }
    if (PyList_CheckExact(elt))
      return tree_node_size(elt, depth + 1, size, caps, tensors);
    return 0;
  }
  if (PyTuple_CheckExact(elt) || PyDict_CheckExact(elt))
    return tree_node_size(elt, depth + 1, size, caps, tensors);
  /* a re-sendable view crosses as a remote leaf (directory tag 33): the
     identifier span as the data, no local bytes — the referenced
     column's claims resolve at the write. The span's reader bound is
     255 bytes: a longer name vetoes to the by-value copy. */
  {
    mizu_shm *shm = NULL;
    PyObject *view = NULL;
    uint32_t need = 0;
    if (mizu_py_view_ref_probe(elt, &shm, &view, &need)) {
      Py_DECREF(view);
      if (shm->name_len < 1 || shm->name_len > MIZU_REF_ID_MAX) return 0;
      *size = (uint64_t) shm->name_len;
      *caps |= MIZU_CAP_MIZL_REF | need;
      *remote = 1;
      return 1;
    }
  }
  const mizu_py_tensor_src *src = leaf_tensor(elt, tensors);
  if (src != NULL) {
    *size = (uint64_t) src->total;
    *caps |= MIZU_CAP_MIZT;
    return 1;
  }
  pymizu_leaf lf;
  if (leaf_classify(elt, &lf)) {
    uint64_t blob = 0;
    const int ok = mizh_leaf_blob_size(&lf, &blob) &&
      layout_add(mizh_leaf_body_size(&lf), blob, size);
    if (!ok) PyErr_Clear();
    *caps |= mizh_leaf_caps(&lf, blob);
    leaf_release(&lf);
    return ok;
  }
  return 0;   /* None, non-exact types, conversion dtypes: veto */
}

static int tree_node_size(PyObject *obj, unsigned depth, uint64_t *size,
                          uint32_t *caps, mizu_py_tensor_walk *tensors) {
  if (depth > MIZU_IX_DEPTH_MAX) return 0;
  const int dict = PyDict_CheckExact(obj);
  if (dict && !tree_dict_keys_ok(obj)) return 0;
  const Py_ssize_t n = dict ? PyDict_Size(obj) :
    PyList_CheckExact(obj) ? PyList_GET_SIZE(obj) : PyTuple_GET_SIZE(obj);
  if (n < 0 || n > INT32_MAX) return 0;
  uint64_t total, bytes;
  if (!layout_mul((uint64_t) n, MIZU_MIZL_ENTRY_SIZE, &bytes) ||
      !layout_add(MIZU_HEADER_SIZE, bytes, &bytes) ||
      !layout_align(bytes, &total))
    return 0;
  uint32_t my_caps = 0;
  int any_remote = 0;
  if (dict) {
    PyObject *k, *v;
    Py_ssize_t pos = 0;
    while (PyDict_Next(obj, &pos, &k, &v)) {
      uint64_t elt_size = 0;
      int elt_remote = 0;
      if (!tree_elt_size(v, depth, &elt_size, &my_caps, &elt_remote,
                         tensors) ||
          !layout_align(elt_size, &bytes) ||
          !layout_add(total, bytes, &total))
        return 0;
      any_remote |= elt_remote;
    }
    size_t names = 0;
    if (!names_blob(NULL, 0, obj, &names)) {
      PyErr_Clear();
      return 0;
    }
    if (!layout_align((uint64_t) names, &bytes) ||
        !layout_add(total, bytes, &total))
      return 0;
    my_caps |= MIZU_CAP_ATTRS;
  } else {
    for (Py_ssize_t i = 0; i < n; i++) {
      if (PyList_CheckExact(obj) && PyList_GET_SIZE(obj) != n) return 0;
      PyObject *elt = PyList_CheckExact(obj) ? PyList_GET_ITEM(obj, i) :
        PyTuple_GET_ITEM(obj, i);
      uint64_t elt_size = 0;
      int elt_remote = 0;
      if (!tree_elt_size(elt, depth, &elt_size, &my_caps, &elt_remote,
                         tensors) ||
          !layout_align(elt_size, &bytes) ||
          !layout_add(total, bytes, &total))
        return 0;
      any_remote |= elt_remote;
    }
  }
  /* cur is aligned after every leaf and the names blob, so the remote
     validity tail needs no slack in the exact oracle. */
  if (any_remote &&
      (!layout_mul((uint64_t) n, MIZL_VALID_ROW, &bytes) ||
       !layout_add(total, bytes, &total)))
    return 0;
  *size = total;
  *caps |= my_caps;
  return 1;
}

/* A bare str as a 1-element MIZS block (the string list's fill
   specialized; the UTF-8 form is the size pass's cached one). */
static int mizs_str1_write(uint8_t *dst, size_t cap, const char *s,
                           Py_ssize_t len) {
  mizu_mizs_geom g;
  uint64_t extent;
  if (len < 0 || !mizs_geometry(1, &g) ||
      !layout_add((uint64_t) g.data, (uint64_t) len, &extent) ||
      extent > (uint64_t) SIZE_MAX ||
      !layout_span(cap, 0, (size_t) extent) ||
      !layout_memset(dst, cap, (size_t) g.validity, 0xFF, 1) ||
      !layout_memset(dst, cap, (size_t) g.encoding, MIZU_CE_UTF8, 1) ||
      !layout_span(cap, (size_t) g.offsets, 16) ||
      !layout_memcpy(dst, cap, (size_t) g.data, s, (size_t) len))
    return layout_fail();
  int64_t *offs = (int64_t *) (dst + g.offsets);
  offs[0] = 0;
  offs[1] = (int64_t) len;
  return 0;
}

static int tree_cur_add(uint64_t *cur, uint64_t n) {
  uint64_t aligned;
  return layout_align(n, &aligned) && layout_add(*cur, aligned, cur);
}

/* The element write at base + ent->data_offset, the directory entry
   filled and *claim carrying the element's validity-tail claim (-1 a
   remote leaf resolving known-NA-free, 0 anything else — the node's tail
   loop records it without a third walk). 0 written, 1 with MizuError
   set (the defensive re-encode check — the size pass validated, so a
   failure here is a caller bug). */
static int tree_elt_write(uint8_t *base, size_t cap, pymizu_mizl_ent *ent,
                          PyObject *elt, int8_t *claim,
                          mizu_py_tensor_walk *tensors);

/* returns the subtree's total bytes (never < 64), 0 with MizuError set;
   clear_band is off only for the staged root, whose checkout cleared it */
static uint64_t tree_node_write(uint8_t *base, size_t cap, PyObject *obj,
                                int clear_band, mizu_py_tensor_walk *tensors);

static int tree_elt_write(uint8_t *base, size_t cap, pymizu_mizl_ent *ent,
                          PyObject *elt, int8_t *claim,
                          mizu_py_tensor_walk *tensors) {
  *claim = 0;
  if (ent->data_offset < 0 || (uint64_t) ent->data_offset > (uint64_t) SIZE_MAX)
    return layout_fail();
  const size_t off = (size_t) ent->data_offset;
  if (!layout_span(cap, off, 0)) return layout_fail();
  uint8_t *dst = base + off;
  if (PyBool_Check(elt)) {
    const int32_t v = elt == Py_True;
    if (!layout_memcpy(base, cap, off, &v, 4)) return layout_fail();
    ent->sexptype = MIZU_TYPE_LGL;
    ent->attrs_size = 0;
    ent->length = 1;
    ent->data_size = 4;
    return 0;
  }
  if (PyLong_CheckExact(elt)) {
    long long v;
    if (mizu_py_long_as_long_long(elt, &v) < 0) return layout_fail();
    if (v > INT32_MIN && v <= INT32_MAX) {
      const int32_t v32 = (int32_t) v;
      if (!layout_memcpy(base, cap, off, &v32, 4)) return layout_fail();
      ent->sexptype = MIZU_TYPE_INT;
      ent->length = 1;
      ent->data_size = 4;
    } else {
      if (!layout_memcpy(base, cap, off, &v, 8)) return layout_fail();
      ent->sexptype = MIZU_TYPE_INT64;
      ent->length = 1;
      ent->data_size = 8;
    }
    ent->attrs_size = 0;
    return 0;
  }
  if (PyFloat_CheckExact(elt)) {
    const double v = PyFloat_AS_DOUBLE(elt);
    if (!layout_memcpy(base, cap, off, &v, 8)) return layout_fail();
    ent->sexptype = MIZU_TYPE_REAL;
    ent->attrs_size = 0;
    ent->length = 1;
    ent->data_size = 8;
    return 0;
  }
  if (PyComplex_CheckExact(elt)) {
    const double re = PyComplex_RealAsDouble(elt);
    const double im = PyComplex_ImagAsDouble(elt);
    if (!layout_memcpy(base, cap, off, &re, 8) ||
        !layout_memcpy(base, cap, off + 8, &im, 8))
      return layout_fail();
    ent->sexptype = MIZU_TYPE_CPLX;
    ent->attrs_size = 0;
    ent->length = 1;
    ent->data_size = 16;
    return 0;
  }
  if (PyUnicode_CheckExact(elt)) {
    Py_ssize_t len;
    const char *s = PyUnicode_AsUTF8AndSize(elt, &len);
    mizu_mizs_geom g;
    uint64_t extent;
    if (s == NULL || len > INT32_MAX || !mizs_geometry(1, &g) ||
        !layout_add((uint64_t) g.data, (uint64_t) len, &extent) ||
        extent > (uint64_t) cap - off ||
        mizs_str1_write(dst, (size_t) extent, s, len) != 0)
      return PyErr_Occurred() ? 1 : layout_fail();
    ent->sexptype = MIZU_TYPE_STR;
    ent->attrs_size = 0;
    ent->length = 1;
    ent->data_size = (int64_t) extent;
    return 0;
  }
  if (PyBytes_CheckExact(elt)) {
    const Py_ssize_t n = PyBytes_GET_SIZE(elt);
    if (!layout_memcpy(base, cap, off, PyBytes_AS_STRING(elt), (size_t) n))
      return layout_fail();
    ent->sexptype = MIZU_TYPE_RAW;
    ent->attrs_size = 0;
    ent->length = n;
    ent->data_size = (int64_t) n;
    return 0;
  }
  if (PyList_CheckExact(elt) || mizu_py_string_vector_check(elt)) {
    uint64_t block = 0, blob = 0, extent = 0;
    ix_string_labels lb;
    if (mizs_leaf_size(elt, &lb, &block, &blob)) {
      size_t used = 0;
      int rc = !layout_add(block, blob, &extent) ||
        extent > (uint64_t) cap - off || blob > INT32_MAX ||
        mizs_leaf_write(dst, (size_t) block, elt, block, &used) != 0;
      Py_ssize_t n = 0;
      if (rc == 0) {
        /* label callbacks may mutate the owner; keep the body's count */
        n = PyList_GET_SIZE(elt);
        rc = mizs_blob_write(dst + block, (size_t) blob, &lb, blob) != 0;
      }
      mizu_py_string_labels_clear(&lb);
      if (rc) return PyErr_Occurred() ? 1 : layout_fail();
      ent->sexptype = MIZU_TYPE_STR;
      ent->attrs_size = (int32_t) blob;
      ent->length = n;
      ent->data_size = (int64_t) extent;
      return 0;
    }
  }
  if (PyList_CheckExact(elt) || PyTuple_CheckExact(elt) ||
      PyDict_CheckExact(elt)) {
    const uint64_t written = tree_node_write(dst, cap - off, elt, 1, tensors);
    if (written == 0) return 1;
    if (written > (uint64_t) cap - off) return layout_fail();
    ent->sexptype = MIZU_TYPE_VEC;
    ent->attrs_size = 0;
    ent->length = PyDict_CheckExact(elt) ? PyDict_Size(elt) :
      PyList_CheckExact(elt) ? PyList_GET_SIZE(elt) : PyTuple_GET_SIZE(elt);
    ent->data_size = (int64_t) written;
    return 0;
  }
  /* the remote leaf (directory tag 33): the identifier span as the data,
     the referenced column's length / attrs_size resolved off the live
     region, REFHELD OR'd (the holder set widens beyond the direct peer);
     the NA claim lands in the node's validity tail. The size pass
     committed to the span when it counted the identifier, so a
     descriptor that no longer resolves is an error, never a silent
     downgrade to a copy (mizu's discipline). */
  {
    mizu_shm *shm = NULL;
    PyObject *view = NULL;
    uint32_t need = 0;
    if (mizu_py_view_ref_probe(elt, &shm, &view, &need)) {
      int64_t rlength = 0, rattrs = 0;
      int rfree = 0;
      if (mizu_py_root_descriptor(shm, &rlength, &rattrs, &rfree) != 0) {
        Py_DECREF(view);
        PyErr_SetString(MizuErr, "pymizu: a view's identifier no longer "
                        "resolves its region");
        return 1;
      }
      if (shm->name_len <= 0 || shm->name_len > MIZU_REF_ID_MAX ||
          !layout_span(cap, off, (size_t) shm->name_len)) {
        Py_DECREF(view);
        return layout_fail();
      }
      memcpy(dst, shm->name, (size_t) shm->name_len);
      atomic_fetch_or_explicit(mizu_zc_flags_(mizu_shm_addr(shm)),
                               MIZU_ZC_FLAG_REFHELD, memory_order_acq_rel);
      ent->sexptype = MIZU_MIZL_TAG_REMOTE;
      ent->attrs_size = (int32_t) rattrs;
      ent->length = rlength;
      ent->data_size = (int64_t) shm->name_len;
      *claim = rfree ? -1 : 0;
      Py_DECREF(view);
      return 0;
    }
  }
  const mizu_py_tensor_src *src = leaf_tensor(elt, tensors);
  if (src != NULL) {
    uint8_t *data = layout_span(cap, off, src->total) ?
      (uint8_t *) mizu_mizt_write(dst, &src->desc) : NULL;
    if (data == NULL) return layout_fail();
    mizu_py_tensor_src_fill(data, src);
    ent->sexptype = MIZU_TYPE_TENSOR;
    ent->attrs_size = 0;
    ent->length = src->numel;
    ent->data_size = (int64_t) src->total;
    return 0;
  }
  pymizu_leaf lf;
  /* the size pass classified it already — a mismatch is a caller bug */
  if (!leaf_classify(elt, &lf)) {
    PyErr_SetString(MizuErr,
                    "pymizu: the recorded layout leaf is no longer eligible");
    return 1;
  }
  const uint64_t body = mizh_leaf_body_size(&lf);
  uint64_t blob = 0, extent;
  const int sized = mizh_leaf_blob_size(&lf, &blob) &&
    layout_add(body, blob, &extent);
  if (!sized || blob > INT32_MAX || extent > (uint64_t) cap - off ||
      mizh_leaf_write(dst, (size_t) extent, &lf, body, blob) != 0) {
    leaf_release(&lf);
    return PyErr_Occurred() ? 1 : layout_fail();
  }
  ent->sexptype = lf.temporal ? MIZU_TYPE_REAL : lf.type;
  ent->attrs_size = (int32_t) blob;
  ent->length = (int64_t) lf.total;
  ent->data_size = (int64_t) extent;
  leaf_release(&lf);
  return 0;
}

static uint64_t tree_node_write(uint8_t *base, size_t cap, PyObject *obj,
                                int clear_band, mizu_py_tensor_walk *tensors) {
  const int dict = PyDict_CheckExact(obj);
  const Py_ssize_t n = dict ? PyDict_Size(obj) :
    PyList_CheckExact(obj) ? PyList_GET_SIZE(obj) : PyTuple_GET_SIZE(obj);
  int8_t *claims = NULL;
  int wrote_remote = 0;
  uint64_t cur, bytes;
  if (n < 0 || n > INT32_MAX ||
      !layout_mul((uint64_t) n, MIZU_MIZL_ENTRY_SIZE, &bytes) ||
      !layout_add(MIZU_HEADER_SIZE, bytes, &bytes) ||
      !layout_align(bytes, &cur) || cur > (uint64_t) cap)
    goto fail;
  /* Nested nodes own their reserved-band clear; a staged root's checkout
     already did it. flags (S4 never set) / the validity pair — {0, 0}
     absent, the tree's leaves carrying NA in-band — / reserved stay zero. */
  if (clear_band)
    memset(base + MIZU_ZC_REFCOUNT_OFF, 0,
           MIZU_HEADER_SIZE - MIZU_ZC_REFCOUNT_OFF);
  /* the per-element validity claims recorded by the element writes —
     allocated on the first nonzero claim (a remote leaf resolving
     known-NA-free), so a remote-free node never pays for it */
  Py_ssize_t i = 0;
  if (dict) {
    PyObject *k, *v;
    Py_ssize_t pos = 0;
    while (PyDict_Next(obj, &pos, &k, &v)) {
      if (i >= n) goto fail;
      pymizu_mizl_ent ent;
      int8_t claim;
      ent.data_offset = (int64_t) cur;
      if (tree_elt_write(base, cap, &ent, v, &claim, tensors) != 0) goto fail;
      wrote_remote |= ent.sexptype == MIZU_MIZL_TAG_REMOTE;
      if (claim != 0) {
        if (claims == NULL &&
            (claims = calloc((size_t) n, 1)) == NULL) {
          PyErr_NoMemory();
          goto fail;
        }
        claims[i] = claim;
      }
      memcpy(base + MIZU_MIZL_ENTRY_OFF(i), &ent, sizeof ent);
      if (!tree_cur_add(&cur, (uint64_t) ent.data_size)) goto fail;
      i++;
    }
    if (i != n || PyDict_Size(obj) != n) goto fail;
  } else {
    for (; i < n; i++) {
      if (PyList_CheckExact(obj) && PyList_GET_SIZE(obj) != n) goto fail;
      PyObject *elt = PyList_CheckExact(obj) ? PyList_GET_ITEM(obj, i) :
        PyTuple_GET_ITEM(obj, i);
      pymizu_mizl_ent ent;
      int8_t claim;
      ent.data_offset = (int64_t) cur;
      if (tree_elt_write(base, cap, &ent, elt, &claim, tensors) != 0) goto fail;
      wrote_remote |= ent.sexptype == MIZU_MIZL_TAG_REMOTE;
      if (claim != 0) {
        if (claims == NULL &&
            (claims = calloc((size_t) n, 1)) == NULL) {
          PyErr_NoMemory();
          goto fail;
        }
        claims[i] = claim;
      }
      memcpy(base + MIZU_MIZL_ENTRY_OFF(i), &ent, sizeof ent);
      if (!tree_cur_add(&cur, (uint64_t) ent.data_size)) goto fail;
    }
  }
  const int64_t attrs_off = (int64_t) cur;
  int64_t attrs_size = 0;
  if (dict) {
    size_t names = 0, written = 0;
    if (!names_blob(NULL, 0, obj, &names) || cur > (uint64_t) cap ||
        !names_blob(base + cur, cap - (size_t) cur, obj, &written) ||
        written != names) {
      PyErr_Clear();
      goto fail;
    }
    attrs_size = (int64_t) names;
    if (!tree_cur_add(&cur, (uint64_t) names)) goto fail;
  }
  if (wrote_remote) {
    /* the validity tail: every row the {0, 0} no-claim but a remote
       leaf's {0, -1} upgrade — the table always spent, the header pair
       never speaking for a remote column. The claims were recorded by
       the element writes (the probe and descriptor resolve already in
       hand there); the rows write straight into the reserved tail. */
    uint64_t tab_off, rows;
    if (!layout_align(cur, &tab_off) || tab_off != cur ||
        !layout_mul((uint64_t) n, MIZL_VALID_ROW, &rows) ||
        rows > (uint64_t) SIZE_MAX ||
        !layout_span(cap, (size_t) tab_off, (size_t) rows))
      goto fail;
    int64_t *tab = (int64_t *) (base + tab_off);
    for (i = 0; i < n; i++) {
      tab[2 * i] = 0;
      tab[2 * i + 1] = claims != NULL ? claims[i] : 0;
    }
    mizu_mizh_validity_set(base, (int64_t) tab_off, 0);
    if (!layout_add(tab_off, rows, &cur)) goto fail;
  }
  free(claims);
  uint32_t magic = MIZU_MAGIC_LIST;
  const int32_t n32 = (int32_t) n;
  if (cur > (uint64_t) cap) goto fail_no_claims;
  memcpy(base, &magic, 4);
  memcpy(base + MIZU_MIZL_COUNT_OFF, &n32, 4);
  memcpy(base + MIZU_MIZL_ATTRS_OFF, &attrs_off, 8);
  memcpy(base + MIZU_MIZL_ATTRS_SIZE_OFF, &attrs_size, 8);
  return cur;
fail:
  free(claims);
fail_no_claims:
  (void) layout_fail();
  return 0;
}

/* A top-level list / tuple / dict staged as SHM_VEC: one MIZL tree
   write into a spill region, the peer wrapping an ALTLIST view — a
   re-sendable view element crossing as a remote leaf (directory tag 33)
   under the peer's MIZU_CAP_MIZL_REF. -1 declines to the 'I' writer's
   value-exact copy (the whitelist veto, a below-floor tree, a short
   peer, churn, a region failure); 0 staged; 1 the defensive raise past
   the checkout. */
static mizu_py_stage_rc mizl_root(PyObject *obj, mizu_slot_hdr *hdr,
                                  uint8_t *payload, uint32_t inline_max,
                                  mizu_handle *h, uint32_t peer_caps,
                                  mizu_py_tensor_walk *tensors) {
  uint64_t total = 0;
  uint32_t caps = MIZU_CAP_MIZL;
  mizu_py_tensor_walk_rewind(tensors);
  if (!tree_node_size(obj, 0, &total, &caps, tensors)) return PY_STAGE_DECLINE;
  if ((peer_caps & caps) != caps) return PY_STAGE_DECLINE;
  const uint64_t zc_gate = mizu_py_zc_gate(inline_max);
  if (total < zc_gate || mizu_handle_churn(h)) return PY_STAGE_DECLINE;
  mizu_shm *shm;
  if (mizu_stage_spill_get_zc(h, (size_t) total, &shm) != MIZU_OK)
    return PY_STAGE_DECLINE;
  uint8_t *base = (uint8_t *) shm->addr;
  mizu_py_tensor_walk_rewind(tensors);
  const uint64_t used = tree_node_write(base, (size_t) total, obj, 0, tensors);
  if (used == 0) {
    mizu_stage_rollback(h);
    return PY_STAGE_RAISED;
  }
  size_t published = (size_t) used;
#ifdef MIZU_TEST_HOOKS
  pymizu_test_short_rewrite(&published);
#endif
  if (used != total || published != (size_t) used) {
    mizu_stage_rollback(h);
    (void) layout_fail();
    return PY_STAGE_RAISED;
  }
  const int rc = layout_shm_vec_commit(h, shm, hdr, payload, inline_max,
                                       MIZU_TYPE_VEC, total);
  if (rc != 0) mizu_stage_rollback(h);
  return rc == 0 ? PY_STAGE_OK : PY_STAGE_RAISED;
}

/* Every decline decision returns -1 ahead of the checkout (nothing to
   roll back); past the checkout the only exit is a raised MizuError. */
mizu_py_stage_rc pymizu_stage_layout(PyObject *obj, mizu_slot_hdr *hdr,
                                     uint8_t *payload, uint32_t inline_max,
                                     mizu_handle *h, uint32_t peer_caps,
                                     mizu_py_tensor_walk *tensors) {
  if (PyList_CheckExact(obj) || mizu_py_string_vector_check(obj)) {
    uint64_t block = 0, blob = 0;
    ix_string_labels lb;
    if (mizs_leaf_size(obj, &lb, &block, &blob)) {
      mizu_py_stage_rc rc = PY_STAGE_DECLINE;
      const uint32_t need = MIZU_CAP_MIZS |
        (blob != 0 ? MIZU_CAP_ATTRS | MIZU_CAP_LABELED_STR : 0u);
      if ((peer_caps & need) == need && blob <= INT32_MAX)
        rc = mizs_root(obj, block, blob, &lb, hdr, payload, inline_max, h);
      mizu_py_string_labels_clear(&lb);
      return rc;
    }
    if (PyList_CheckExact(obj))
      return mizl_root(obj, hdr, payload, inline_max, h, peer_caps, tensors);
    return PY_STAGE_DECLINE;
  }
  if (PyTuple_CheckExact(obj) || PyDict_CheckExact(obj))
    return mizl_root(obj, hdr, payload, inline_max, h, peer_caps, tensors);
  if (!PyObject_CheckBuffer(obj) && mizu_py_np_kind(obj) == NP_NONE &&
      !mizu_py_factor_check(obj))
    return PY_STAGE_DECLINE;
  pymizu_leaf lf;
  if (!leaf_classify(obj, &lf)) return PY_STAGE_DECLINE;
  mizu_py_stage_rc rc = PY_STAGE_DECLINE;
  /* the root shapes (a 1-D contiguous identity buffer is stage_raw's);
     a labeled array or a factor rides the tier at any contiguity — the
     peer's mask carrying its bits, else the 'I' writer's gate names the
     remedy */
  if (lf.factor || lf.temporal || lf.nd >= 2 || !lf.f_contig || lf.labeled) {
    const uint64_t body = mizh_leaf_body_size(&lf);
    uint64_t blob = 0;
    if (!mizh_leaf_blob_size(&lf, &blob)) {
      PyErr_Clear();
    } else {
      const uint32_t need = mizh_leaf_caps(&lf, blob);
      if ((peer_caps & need) == need)
        rc = mizh_root(&lf, body, blob, hdr, payload, inline_max, h);
    }
  }
  leaf_release(&lf);
  return rc;
}

// The test hook ------------------------------------------------------------------

PyDoc_STRVAR(layout_leaf_doc,
"_layout_leaf(obj) -> (bytes, bytes) | None\n\n\
Test-only: the leaf emitters' (body, blob) bytes for a value — an\n\
MIZS block and optional labeled blob for a list[str | None] or StringVector,\n\
an MIZH body plus attrs blob for a buffer, temporal array or Factor — None on\n\
a decline.");

static int layout_canary_failed(void) {
  PyErr_SetString(MizuErr, "pymizu: layout capacity canary failed");
  return 0;
}

static int layout_test_mizs_short(PyObject *obj, uint64_t block,
                                  const ix_string_labels *lb, uint64_t blob,
                                  size_t cap) {
  uint8_t *buf = (uint8_t *) malloc(cap + 1);
  if (buf == NULL) {
    PyErr_NoMemory();
    return 0;
  }
  buf[cap] = 0xA5;
  size_t used = 0;
  const int rc = mizs_leaf_write(buf, cap, obj, block, &used);
  const int ok = rc != 0 && buf[cap] == 0xA5;
  PyErr_Clear();
  free(buf);
  if (!ok) return layout_canary_failed();
  if (blob != 0) {
    const size_t bcap = (size_t) blob - 1;
    buf = (uint8_t *) malloc((size_t) blob);
    if (buf == NULL) {
      PyErr_NoMemory();
      return 0;
    }
    buf[bcap] = 0xA5;
    const int brc = mizs_blob_write(buf, bcap, lb, blob);
    const int bok = brc != 0 && buf[bcap] == 0xA5;
    PyErr_Clear();
    free(buf);
    if (!bok) return layout_canary_failed();
    uint8_t zero = 0xA5;
    const int zrc = mizs_blob_write(&zero, 0, lb, blob);
    const int zok = zrc != 0 && zero == 0xA5;
    PyErr_Clear();
    if (!zok) return layout_canary_failed();
  }
  return 1;
}

static int layout_test_mizh_short(pymizu_leaf *lf, uint64_t body,
                                  uint64_t blob) {
  if (body != 0) {
    const size_t cap = (size_t) body - 1;
    uint8_t *buf = (uint8_t *) malloc(body);
    if (buf == NULL) {
      PyErr_NoMemory();
      return 0;
    }
    buf[cap] = 0xA5;
    const int rc = mizh_leaf_body_write(buf, cap, lf);
    const int ok = rc != 0 && buf[cap] == 0xA5;
    PyErr_Clear();
    free(buf);
    if (!ok) return layout_canary_failed();
    uint8_t zero = 0xA5;
    const int zrc = mizh_leaf_body_write(&zero, 0, lf);
    const int zok = zrc != 0 && zero == 0xA5;
    PyErr_Clear();
    if (!zok) return layout_canary_failed();
  }
  if (blob != 0) {
    const size_t cap = (size_t) blob - 1;
    uint8_t *buf = (uint8_t *) malloc(blob);
    if (buf == NULL) {
      PyErr_NoMemory();
      return 0;
    }
    buf[cap] = 0xA5;
    const int rc = mizh_leaf_blob_write(buf, cap, lf, blob);
    const int ok = rc != 0 && buf[cap] == 0xA5;
    PyErr_Clear();
    free(buf);
    if (!ok) return layout_canary_failed();
    uint8_t zero = 0xA5;
    const int zrc = mizh_leaf_blob_write(&zero, 0, lf, blob);
    const int zok = zrc != 0 && zero == 0xA5;
    PyErr_Clear();
    if (!zok) return layout_canary_failed();
  }
  return 1;
}

static PyObject *pymizu_layout_leaf_meth(PyObject *Py_UNUSED(m),
                                         PyObject *obj) {
  uint64_t block = 0, blob = 0;
  ix_string_labels lb;
  if (mizs_leaf_size(obj, &lb, &block, &blob)) {
    PyObject *out = NULL;
    uint8_t *buf = NULL;
    if (!layout_test_mizs_short(obj, block, &lb, blob, (size_t) block - 1) ||
        !layout_test_mizs_short(obj, block, &lb, blob, 0))
      goto mizs_out;
    buf = (uint8_t *) malloc((size_t) (block + blob));
    if (buf == NULL) {
      PyErr_NoMemory();
      goto mizs_out;
    }
    size_t used = 0;
    if (mizs_leaf_write(buf, (size_t) block, obj, block, &used) != 0 ||
        used != (size_t) block ||
        mizs_blob_write(buf + block, (size_t) blob, &lb, blob) != 0) {
      if (!PyErr_Occurred()) (void) layout_fail();
      goto mizs_out;
    }
    PyObject *body = PyBytes_FromStringAndSize((const char *) buf,
                                               (Py_ssize_t) block);
    PyObject *attrs = PyBytes_FromStringAndSize((const char *) buf + block,
                                                (Py_ssize_t) blob);
    if (body != NULL && attrs != NULL) out = PyTuple_Pack(2, body, attrs);
    Py_XDECREF(body);
    Py_XDECREF(attrs);
mizs_out:
    free(buf);
    mizu_py_string_labels_clear(&lb);
    return out;
  }
  pymizu_leaf lf;
  if (!leaf_classify(obj, &lf)) Py_RETURN_NONE;
  const uint64_t body = mizh_leaf_body_size(&lf);
  uint64_t ablob = 0, total;
  PyObject *out = NULL;
  if (!mizh_leaf_blob_size(&lf, &ablob) || !layout_add(body, ablob, &total)) {
    (void) layout_fail();
    goto out;
  }
  if (!layout_test_mizh_short(&lf, body, ablob)) goto out;
  uint8_t *buf = (uint8_t *) malloc(total != 0 ? (size_t) total : 1);
  if (buf == NULL) {
    PyErr_NoMemory();
    goto out;
  }
  if (mizh_leaf_write(buf, (size_t) total, &lf, body, ablob) != 0) {
    free(buf);
    goto out;
  }
  {
    PyObject *b = PyBytes_FromStringAndSize((const char *) buf,
                                            (Py_ssize_t) body);
    PyObject *a = PyBytes_FromStringAndSize((const char *) buf + body,
                                            (Py_ssize_t) ablob);
    if (b != NULL && a != NULL) out = PyTuple_Pack(2, b, a);
    Py_XDECREF(b);
    Py_XDECREF(a);
  }
  free(buf);
out:
  leaf_release(&lf);
  return out;
}

#ifdef MIZU_TEST_HOOKS
static PyObject *pymizu_layout_tree_fill(PyObject *Py_UNUSED(m),
                                         PyObject *args) {
  PyObject *obj;
  unsigned long long capacity;
  if (!PyArg_ParseTuple(args, "OK:_test_layout_tree_fill", &obj, &capacity))
    return NULL;
  uint64_t total = 0;
  uint32_t caps = MIZU_CAP_MIZL;
  mizu_py_tensor_walk tensors;
  mizu_py_tensor_walk_init(&tensors);
  if (!tree_node_size(obj, 0, &total, &caps, &tensors) ||
      total > SIZE_MAX - 2) {
    mizu_py_tensor_walk_clear(&tensors);
    PyErr_Clear();
    PyErr_SetString(PyExc_ValueError,
                    "pymizu: tree canary object is outside the layout subset");
    return NULL;
  }
  if (capacity > total) {
    mizu_py_tensor_walk_clear(&tensors);
    PyErr_SetString(PyExc_ValueError,
                    "pymizu: tree canary capacity exceeds the layout size");
    return NULL;
  }
  const size_t n = (size_t) total;
  uint8_t *expected = (uint8_t *) malloc(n);
  uint8_t *buf = (uint8_t *) malloc(n + 2 * sizeof(uint64_t));
  if (expected == NULL || buf == NULL) {
    free(expected);
    free(buf);
    mizu_py_tensor_walk_clear(&tensors);
    return PyErr_NoMemory();
  }
  uint8_t *base = buf + sizeof(uint64_t);
  memset(expected, 0xA5, n);
  mizu_py_tensor_walk_rewind(&tensors);
  const uint64_t exact = tree_node_write(expected, n, obj, 1, &tensors);
  memset(buf, 0xA5, n + 2 * sizeof(uint64_t));
  mizu_py_tensor_walk_rewind(&tensors);
  const uint64_t used =
    tree_node_write(base, (size_t) capacity, obj, 1, &tensors);
  mizu_py_tensor_walk_clear(&tensors);
  int rc = exact == total && used == total ? 0 : -1;
  const int intact = base[-1] == 0xA5 && base[capacity] == 0xA5;
  if (rc == 0 && memcmp(base, expected, n) != 0) rc = -2;
  PyErr_Clear();
  free(expected);
  free(buf);
  if (!intact) {
    PyErr_SetString(MizuErr, "pymizu: tree canary overwrite");
    return NULL;
  }
  return Py_BuildValue("(iK)", rc, (unsigned long long) total);
}

static PyObject *pymizu_layout_check(PyObject *Py_UNUSED(m), PyObject *arg) {
  char *src;
  Py_ssize_t len;
  if (PyBytes_AsStringAndSize(arg, &src, &len) < 0) return NULL;
  const uint8_t *buf = (const uint8_t *) src;
  const size_t n = (size_t) len;
  uint32_t magic = 0;
  if (n >= 4) memcpy(&magic, buf, sizeof magic);
  if (magic == MIZU_MAGIC_VEC) {
    int type;
    int64_t count, valid[2];
    if (mizu_mizh_check(buf, n, &type, &count, valid) != 0) {
      PyErr_SetString(PyExc_ValueError, "invalid MIZH fixture");
      return NULL;
    }
    return Py_BuildValue("(iLLL)", type, (long long) count,
                         (long long) valid[0], (long long) valid[1]);
  }
  if (magic == MIZU_MAGIC_STR) {
    int64_t count, block, attrs;
    if (mizu_mizs_check(buf, n, &count, &block, &attrs) != 0) {
      PyErr_SetString(PyExc_ValueError, "invalid MIZS fixture");
      return NULL;
    }
    return Py_BuildValue("(LLL)", (long long) count, (long long) block,
                         (long long) attrs);
  }
  if (magic == MIZU_MAGIC_LIST) {
    int64_t count, attrs_off, attrs_size, valid[2];
    mizu_mizl_entry entry;
    if (mizu_mizl_check(buf, n, &count, &attrs_off, &attrs_size, valid) != 0 ||
        count < 1 || mizu_mizl_elem(buf, n, 0, &entry) != 0) {
      PyErr_SetString(PyExc_ValueError, "invalid MIZL fixture");
      return NULL;
    }
    return Py_BuildValue("(LiLLLi)", (long long) count,
                         (int) entry.sexptype, (long long) entry.data_offset,
                         (long long) entry.data_size, (long long) entry.length,
                         (int) entry.attrs_size);
  }
  PyErr_SetString(PyExc_ValueError, "unknown layout fixture");
  return NULL;
}
#endif

static PyMethodDef pymizu_layout_methods[] = {
  {"_layout_leaf", pymizu_layout_leaf_meth, METH_O, layout_leaf_doc},
#ifdef MIZU_TEST_HOOKS
  {"_test_layout_tree_fill", pymizu_layout_tree_fill, METH_VARARGS, NULL},
  {"_test_layout_check", pymizu_layout_check, METH_O, NULL},
#endif
  { NULL, NULL, 0, NULL }
};

int mizu_py_layout_register(PyObject *m, PyObject *mizu_error) {
  MizuErr = mizu_error;
  Py_INCREF(MizuErr);
  return PyModule_AddFunctions(m, pymizu_layout_methods);
}
