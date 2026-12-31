/* pyinterop.h — the 'I' interchange codec's interface to _pymizu.c, and the
 * shared declarations it needs from there (the Arrow export helpers, the
 * conversion table, and a handful of mizu_py_* wrappers over _pymizu.c's
 * static machinery). */

#ifndef PYMIZU_INTEROP_H
#define PYMIZU_INTEROP_H

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#ifdef Py_GIL_DISABLED
#  error "pymizu requires a GIL-enabled CPython build"
#endif

#include "mizu.h"
#include "mizu_ext.h"
#include "pymizu_assert.h"

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
MIZU_STATIC_ASSERT(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
                   "pymizu wire codecs require little-endian byte order");
#elif defined(_MSC_VER)
#  if !defined(_M_X64) && !defined(_M_IX86) && !defined(_M_ARM64) && \
      !defined(_M_ARM)
#    error "pymizu supports only little-endian MSVC targets"
#  endif
#else
#  error "pymizu requires a compiler with known byte-order macros"
#endif

static inline int mizu_py_u32_arg(PyObject *obj, const char *field,
                                  uint32_t *out) {
  if (!PyLong_CheckExact(obj)) {
    PyErr_Format(PyExc_TypeError, "pymizu: %s must be an int", field);
    return -1;
  }
  const unsigned long long value = PyLong_AsUnsignedLongLong(obj);
  if (value == (unsigned long long) -1 && PyErr_Occurred()) return -1;
  if (value > UINT32_MAX) {
    PyErr_Format(PyExc_OverflowError, "pymizu: %s out of uint32 range", field);
    return -1;
  }
  *out = (uint32_t) value;
  return 0;
}

static inline int mizu_py_long_as_long_long(PyObject *obj, long long *out) {
  const PyLongObject *lng = (const PyLongObject *) obj;
  PYMIZU_ASSERT(PyLong_CheckExact(obj));
  if (PyUnstable_Long_IsCompact(lng)) {
    *out = (long long) PyUnstable_Long_CompactValue(lng);
    return 0;
  }
  *out = PyLong_AsLongLong(obj);
  return *out == -1 && PyErr_Occurred() ? -1 : 0;
}

#define PYMIZU_IX_HEADER_SIZE ((size_t) 2)
#define PYMIZU_IX_TAG_SIZE ((size_t) 1)
#define PYMIZU_IX_ATTR_TAG_SIZE PYMIZU_IX_TAG_SIZE
#define PYMIZU_IX_VECTOR_HEADER_SIZE MIZU_IX_TAG8_SIZE
MIZU_STATIC_ASSERT(PYMIZU_IX_HEADER_SIZE == 2 &&
                   PYMIZU_IX_ATTR_TAG_SIZE == 1 &&
                   1 + sizeof(uint64_t) == 9,
                   "IX headers keep their wire sizes");

#define IX_NDIM_MAX 32

/* The attr vocabulary single-sources through the core's MIZU_IX_ATTR_* /
   MIZU_IX_CLASS_* / MIZU_IX_UNIT_* macros (the byte-shape helper
   registry); a key crosses with its length as sizeof - 1. */
#define IX_KEYLEN(s) ((uint32_t) (sizeof(s) - 1))

/* The layout/region tiers' size gate: the zero-copy forms engage at the
   larger of the inline budget and the core's floor (mizu_ext.h's
   MIZU_ZC_FLOOR doctrine). */
static inline size_t mizu_py_zc_gate(uint32_t inline_max) {
  return (size_t) inline_max > MIZU_ZC_FLOOR ?
    (size_t) inline_max : MIZU_ZC_FLOOR;
}

/* spill_get_zc owns the reserved-band clear on the staged path. */
static inline void mizu_py_mizh_write_staged(void *base, int wire_type,
                                             int64_t n_elems) {
  const uint32_t magic = MIZU_MAGIC_VEC;
  const int32_t t32 = wire_type;
  const int64_t zero64 = 0;
  memcpy(base, &magic, 4);
  memcpy((uint8_t *) base + MIZU_MIZH_TYPE_OFF, &t32, 4);
  memcpy((uint8_t *) base + MIZU_MIZH_COUNT_OFF, &n_elems, 8);
  memcpy((uint8_t *) base + MIZU_MIZH_ATTRS_OFF, &zero64, 8);
}

/* A counted acquisition's one-shot stack owner: disarm exactly when a
   longer-lived owner takes the loan, otherwise drop it without a GIL. */
typedef struct {
  mizu_shm *shm;
} zc_loan;

static inline void zc_loan_init(zc_loan *loan, mizu_shm *shm) {
  PYMIZU_ASSERT(shm != NULL);
  PYMIZU_ASSERT(mizu_zc_refcount(shm) > 0);
  loan->shm = shm;
}

static inline void zc_loan_disarm(zc_loan *loan) {
  PYMIZU_ASSERT(loan->shm != NULL);
  loan->shm = NULL;
}

static inline void zc_loan_drop(zc_loan *loan) {
  if (loan->shm == NULL) return;
  PYMIZU_ASSERT(mizu_zc_refcount(loan->shm) > 0);
  mizu_zc_unref(loan->shm);
  loan->shm = NULL;
}

/* The fallible allocation idioms of the interop readers and frame
   builders: a zero count still allocates (the buffer rides free()
   regardless), and a validity bitmap is (n + 7) / 8 zeroed bytes. NULL
   with MemoryError set. */
static inline void *mizu_py_ix_alloc(uint64_t n, size_t elt) {
  void *p = malloc((size_t) (n != 0 ? n : 1) * elt);
  if (p == NULL) PyErr_NoMemory();
  return p;
}

static inline uint8_t *mizu_py_bitmap_calloc(uint64_t n) {
  uint8_t *p = (uint8_t *) calloc(((size_t) n + 7) / 8, 1);
  if (p == NULL) PyErr_NoMemory();
  return p;
}

// Arrow C Data Interface ---------------------------------------------------------

/* The stable C ABI structs are the vendored core's (mizu_ext.h, under the
   spec's two include guards): the import front-ends (a producer's
   __arrow_c_array__ / __arrow_c_stream__) and the view's and Frame's
   export dunders use them. */

/* The exception-free attribute probe: PyObject_GetOptionalAttr is 3.13+,
   the private _PyObject_LookupAttr the same protocol on the supported
   floor (1 found, 0 absent without error, -1 with one set). The Arrow
   producer probes run per foreign send, so they take this over
   HasAttrString's per-call str construction and exception machinery. */
static inline int mizu_py_get_optional_attr(PyObject *obj, PyObject *name,
                                            PyObject **result) {
#if PY_VERSION_HEX >= 0x030d0000
  return PyObject_GetOptionalAttr(obj, name, result);
#else
  return _PyObject_LookupAttr(obj, name, result);
#endif
}

/* The two producer dunder names, interned at module init (_pymizu.c's
   PyInit; interop.c shares them). */
extern PyObject *mizu_py_str_arrow_c_array;
extern PyObject *mizu_py_str_arrow_c_stream;

/* More init-time names shared with interop.c / this header's inlines: the
   numpy probes ("dtype", "str", "view", "empty"), the Fortran-order value,
   and the hot dtype strs (temporal forms are built per call). */
extern PyObject *mizu_py_str_dtype;
extern PyObject *mizu_py_str_fortran;
extern PyObject *mizu_py_str_str;
extern PyObject *mizu_py_str_view;
extern PyObject *mizu_py_str_empty;
extern PyObject *mizu_py_dt_float64;
extern PyObject *mizu_py_dt_int32;
extern PyObject *mizu_py_dt_int64;
extern PyObject *mizu_py_dt_complex128;
extern PyObject *mizu_py_dt_uint8;
extern PyObject *mizu_py_dt_uint64;
extern PyObject *mizu_py_dt_bool;

// The Arrow export (shared by _pymizu.c's views and map.c's _MapOutView) -------

/* The export holds its own mapping and its own zc loan: mizu_shm_open_view
   at export (the counted add rides the open, exactly like a view-cache
   hit), mizu_zc_unref + mizu_shm_close at release. private_data carries no
   Python reference, so the release callback is pure C — callable from any
   thread at any time (a foreign consumer may release from a non-Python
   thread or after interpreter shutdown), with no GIL and no
   finalization edge. zc flags a counted loan: a map region carries no zc
   refcount (the word at the refcount offset is the morsel header's
   out_elt), so its export opens NOCOUNT, leaves zc = 0, and the release
   skips the unref. */
typedef struct {
  mizu_shm *shm;
  long pid;             /* the fork guard, mirroring view_dealloc */
  uint8_t *bits;        /* the LGL bit-pack, built at export (owned) */
  uint8_t *valid;       /* a lazily built validity bitmap (owned) */
  int zc;               /* a counted zc loan rides the mapping */
} mizu_py_arrow_loan;

/* The capsules own the struct memory; release (the consumer's call, or
   the destructor's for an unconsumed export) owns the buffers array and
   the loan. */
void mizu_py_arrow_schema_release(ArrowSchema *s);
void mizu_py_arrow_array_release(ArrowArray *a);
void mizu_py_arrow_schema_cap_free(PyObject *cap);
void mizu_py_arrow_array_cap_free(PyObject *cap);

/* The export's alloc-and-wrap half, shared by the _ShmView /
   _ShmStrView / _MapOutView exports (_pymizu.c's): the schema/array
   structs, the buffers array (nbufs), and the loan, each struct
   capsule-wrapped at once so a later failure cleans up through release.
   On success the loan's shm/pid are filled (zc stays 0 — a counted-loan
   caller sets it) and the debug span registered. -1 with an exception
   set: the allocations freed, the caller's shm cleanup still owed. */
int mizu_py_arrow_export_alloc(int nbufs, mizu_shm *shm,
                               ArrowSchema **schema_out,
                               ArrowArray **array_out,
                               const void ***buffers_out,
                               mizu_py_arrow_loan **loan_out,
                               PyObject **scap_out, PyObject **acap_out);

/* The wire-tag switch + value/validity buffer build shared by the
   _ShmView and _MapOutView exports. build_valid: no validity section
   exists — scan sentinels into an owned bitmap (loan->valid, freed when
   clean). The scan stays gated on the tag's want_valid, so build_valid=1
   on a RAW export builds nothing; REAL scans by payload bits
   (mizu_ext_na_real_bits: NA_real_ an Arrow null, a genuine NaN a value).
   null_count is in/out:
   a caller with a borrowed validity section pre-seeds it (the helper
   then leaves it alone); either way the caller wires buffers[0] itself —
   the borrowed section, or loan->valid when the scan found nulls. Fills
   fmt/values/null_count. 0 ok, -1 with TypeError (CPLX) or
   MemoryError set. */
int mizu_py_arrow_fill(int tag, const uint8_t *data, int64_t n,
                       int build_valid, mizu_py_arrow_loan *loan,
                       const char **fmt, const void **values,
                       int64_t *null_count);

// The conversion table (shared with _pymizu.c's conversion pass) ---------------

/* The rows, the kernels and the warning counts are the core's
   (mizu_ext.h's mizu_cvt_row / MIZU_CVT_* / mizu_arrow_warn and
   arrow.c's mizu_cvt_convert); these aliases keep the local spellings. */
typedef mizu_cvt_row cvt_row;
typedef mizu_arrow_warn cvt_warn;
#define CVT_COPY      MIZU_CVT_COPY
#define CVT_I8_INT    MIZU_CVT_I8_INT
#define CVT_I16_INT   MIZU_CVT_I16_INT
#define CVT_U16_INT   MIZU_CVT_U16_INT
#define CVT_U32_REAL  MIZU_CVT_U32_REAL
#define CVT_U64_INT64 MIZU_CVT_U64_INT64
#define CVT_F16_REAL  MIZU_CVT_F16_REAL
#define CVT_F32_REAL  MIZU_CVT_F32_REAL
#define CVT_BOOL8_LGL MIZU_CVT_BOOL8_LGL
#define CVT_BIT_LGL   MIZU_CVT_BIT_LGL
#define CVT_C64_CPLX  MIZU_CVT_C64_CPLX

// What interop.c calls in _pymizu.c -------------------------------------------

int mizu_py_stage_bytes(const uint8_t *src, size_t n, mizu_slot_hdr *hdr,
                        uint8_t *payload, uint32_t inline_max, mizu_handle *h);
uint8_t *mizu_py_stage_reserve(size_t n, mizu_slot_hdr *hdr,
                               uint8_t *payload, uint32_t inline_max,
                               mizu_handle *h);
/* The module, or NULL with no error set when numpy is absent. */
PyObject *mizu_py_numpy_module(void);
int mizu_py_numpy_loaded(void);
PyObject *mizu_py_numpy_empty(void);    /* cached np.empty, a new reference */
int mizu_py_buffer_subclass_reject(PyObject *obj);
static inline int mizu_py_wire_type_of_row(const cvt_row *row) {
  return row != NULL && row->cvt == CVT_COPY ? row->wire : 0;
}

enum mizu_py_np_kind {
  NP_NONE = 0,
  NP_ARRAY = 1,
  NP_SCALAR = 2
};

typedef enum {
  NP_TEMPORAL_NONE = 0,
  NP_TEMPORAL_DATETIME = 1,
  NP_TEMPORAL_TIMEDELTA = 2
} mizu_py_np_temporal_kind;

enum mizu_py_np_kind mizu_py_np_kind(PyObject *obj);
mizu_py_np_temporal_kind mizu_py_np_temporal(PyObject *obj);
int mizu_py_wire_type_of(const Py_buffer *v);
int mizu_py_wire_type_of_fmt(const char *f, Py_ssize_t itemsize);
const cvt_row *mizu_py_cvt_for_buffer(const char *f, Py_ssize_t itemsize);
/* The list[str | None] predicate (interop.c's, the one home of the rule):
   an exact list, every element an exact str or None with at least one
   str, every str UTF-8 encodable. 1 hit (str_bytes takes the UTF-8 byte
   sum), 0 not. */
int mizu_py_strlist_probe(PyObject *obj, int64_t *str_bytes);
/* The conversion warnings, raised after the write half completes (never
   mid-write). The R-semantics sentinel counts (n_intmin, n_int64) report
   only for an R peer — identity int columns are written identically to
   every peer, so "reads as NA in R" is noise on a Py->Py send; n_range
   is ungated (it fires exactly at the loss). peer_lang is the channel
   handshake word's language byte, or the pool worker-ident word's for
   pool writes. 0 ok, 1 a warning raised as an error. */
int mizu_py_cvt_warn(const cvt_warn *warn, uint32_t peer_lang);

// The temporal vocabulary (the 'I' writer's and layout.c's) ---------------------

typedef enum {
  TU_DAY = 0,
  TU_WEEK = 1,
  TU_HOUR = 2,
  TU_MIN = 3,
  TU_SEC = 4,
  TU_MS = 5,
  TU_US = 6,
  TU_NS = 7,
  TU_CAL = 8,
  TU_SUB = 9,
  TU_NONE = 10
} mizu_py_tunit;

/* The per-unit scale to seconds (a day/week unit is the caller's: the
   Date form wants days, the difftime form seconds). */
static inline double mizu_py_temporal_scale(mizu_py_tunit unit) {
  switch (unit) {
  case TU_HOUR: return 3600.0;
  case TU_MIN: return 60.0;
  case TU_SEC: return 1.0;
  case TU_MS: return 1e-3;
  case TU_US: return 1e-6;
  case TU_NS: return 1e-9;
  case TU_DAY:
  case TU_WEEK:
  case TU_CAL:
  case TU_SUB:
  case TU_NONE:
    PYMIZU_ASSERT(!"temporal unit has no generic seconds scale");
    return 1.0;
  }
  PYMIZU_ASSERT(!"unknown temporal unit");
  return 1.0;
}

/* A timedelta64 unit's counts-to-seconds scale: a day/week unit first,
   then the sub-day scales. */
static inline double mizu_py_difftime_scale(mizu_py_tunit unit) {
  return unit == TU_DAY ? 86400.0 : unit == TU_WEEK ? 604800.0 :
    mizu_py_temporal_scale(unit);
}

/* The int64 counts behind a classified temporal array or scalar:
   .view("int64") and the ND|FORMAT export cannot fail for a classified
   object (an exact ndarray or a numpy scalar views same-itemsize, and
   numpy scalars export the buffer protocol) — a failure would be a numpy
   change, not user input. 0 ok (*view owns the view, *bv its held
   buffer), 1 the view/export failed (the "cannot cross" decline), 2 the
   array is past 1-D (its own decline). */
static inline int mizu_py_temporal_counts(PyObject *obj, PyObject **view,
                                          Py_buffer *bv) {
  PyObject *vm = PyObject_GetAttr(obj, mizu_py_str_view);
  *view = NULL;
  if (vm != NULL) {
    PyObject *a[1] = {mizu_py_dt_int64};
    *view = PyObject_Vectorcall(vm, a, 1, NULL);
    Py_DECREF(vm);
  }
  if (*view == NULL ||
      PyObject_GetBuffer(*view, bv, PyBUF_ND | PyBUF_FORMAT) != 0) {
    PyErr_Clear();
    Py_XDECREF(*view);
    *view = NULL;
    return 1;
  }
  if (bv->ndim > 1) {
    PyBuffer_Release(bv);
    Py_CLEAR(*view);
    return 2;
  }
  return 0;
}

/* The temporal dtype probe off .dtype.str, ahead of any buffer
   acquisition (numpy refuses the buffer protocol for temporal dtypes). */
mizu_py_np_temporal_kind mizu_py_np_temporal_unit(PyObject *obj,
                                                  mizu_py_tunit *unit);

/* The F-order gather shared by the 'I' writer's dim bodies and the
   layout leaves: the contiguous convert (a memcpy for identity rows)
   when the F-order verdict holds — axes of length <= 1 exempt their
   stride, numpy's own rule — the 32x32 tiled transpose for 2-D, the
   div/mod walk past it (negative strides fall out of the signed walk).
   shape and strides are the buffer's (strides in bytes). */
void mizu_py_nd_gather(uint8_t *dst, const uint8_t *src, int nd,
                       const int64_t *shape, const int64_t *strides,
                       const cvt_row *row, cvt_warn *warn);

// What _pymizu.c calls in layout.c -------------------------------------------

typedef enum {
  PY_STAGE_OK = 0,
  PY_STAGE_RAISED = 1,
  PY_STAGE_DECLINE = -1
} mizu_py_stage_rc;

/* The tensor sources one stage shares between its walks (pytensor.h). */
typedef struct mizu_py_tensor_walk_s mizu_py_tensor_walk;

/* The top-level layout dispatch (stage_impl's foreign order, after the
   Arrow front-ends, before the 'I' writer): a list[str | None] or
   StringVector past the zc floor as one MIZS region (labels included), a
   buffer (any strides), temporal array or Factor
   past the zc floor as one MIZH region plus the attrs blob, any other
   list, a tuple or a dict past the zc floor as one MIZL tree region.
   0 staged, -1 decline to the 'I' writer (the copy tier is the
   fallback), 1 a raised MizuError past the checkout. */
mizu_py_stage_rc pymizu_stage_layout(PyObject *obj, mizu_slot_hdr *hdr,
                                     uint8_t *payload, uint32_t inline_max,
                                     mizu_handle *h, uint32_t peer_caps,
                                     mizu_py_tensor_walk *tensors);

/* Module init: stash the shared MizuError, add _layout_leaf. */
int mizu_py_layout_register(PyObject *m, PyObject *mizu_error);

// What _pymizu.c calls in interop.c -------------------------------------------

/* The 'I' writer onto the tiers (foreign handles only): sizes and validates
   in one pass, then writes and stages INLINE/ARENA/SHM_RAW. caps is the
   peer's word (the labeled shapes' send gate). 0 staged, 1 declined
   (DeclinedError set) or another exception. */
mizu_py_stage_rc pymizu_ix_stage(PyObject *obj, mizu_slot_hdr *hdr,
                                 uint8_t *payload, uint32_t inline_max,
                                 mizu_handle *h, uint32_t caps,
                                 mizu_py_tensor_walk *tensors);

/* This binding's capability mask and identity word, the one binding fill
   (channel and pool). */
#define MIZU_PY_CAPS \
  (MIZU_CAP_MIZS | MIZU_CAP_ATTRS | MIZU_CAP_MIZL | MIZU_CAP_TASKREF | \
   MIZU_CAP_MIZL_REF | MIZU_CAP_MIZL_TSN | MIZU_CAP_MIZL_U64V | \
   MIZU_CAP_LABELED | MIZU_CAP_ORDERED | MIZU_CAP_LABELED_STR | \
   MIZU_CAP_LABELED_FACTOR | MIZU_CAP_MIZT)
#define MIZU_PY_IDENT MIZU_IDENT(MIZU_LANG_PYTHON, MIZU_PY_CAPS)

/* The task stream (0x12) writer: the header fields then the
   code string, the positional list and the named dict emitted off the
   spec's components, elements through the generic writer; the target is
   the pool word's language byte. 0 staged, 1 error (DeclinedError for a
   non-portable argument — a foreign task with non-portable args can
   never run, so no fallback — MizuError otherwise). */
mizu_py_stage_rc pymizu_ix_stage_task(PyObject *spec, mizu_slot_hdr *hdr,
                                      uint8_t *payload, uint32_t inline_max,
                                      mizu_handle *h, uint64_t ident);

/* The exec-hook decode and run of a task stream: validates the
   header and the per-kind shape off the cursor — ident_out takes the
   submitter identity ahead of every field read — then executes: name
   kind by importlib resolution and vectorcall straight off the cursor,
   source kind by the ast split with the arguments bound in a fresh
   namespace. ctx (the exec hook's read ctx) homes the ref leaf's resolve
   through the handle's view cache. Returns the result, or NULL with an
   exception set (the exec hook publishes it — every path is catching). */
PyObject *pymizu_ix_task_run(const uint8_t *src, size_t n,
                             uint64_t *ident_out, mizu_read_ctx *ctx);

/* The test hooks' halves: the task writer as bytes, and the decode as
   components (target, kind, ident, code, positional list, named dict) —
   the golden corpus drives them. */
PyObject *pymizu_ix_write_task_stream(PyObject *code, long kind,
                                      PyObject *args, PyObject *kwargs,
                                      uint32_t target, uint64_t ident);
PyObject *pymizu_ix_read_task_components(const uint8_t *src, size_t n);

/* The spec map's 'I' forms: the descriptor — one stream,
   list[task, x | nil] — written as bytes (a decline raises
   DeclinedError), and read back as (kind, code, positional, kwargs,
   x|None). */
PyObject *pymizu_ix_write_map_desc(PyObject *code, long kind,
                                   PyObject *args, PyObject *kwargs,
                                   PyObject *x, uint32_t target);
PyObject *pymizu_ix_read_map_desc(const uint8_t *src, size_t n);

typedef enum {
  RUNNERFRAME_NAME = 0,
  RUNNERFRAME_ORDINAL = 1,
  RUNNERFRAME_GENERATION = 2,
  RUNNERFRAME_SEED = 3,
  RUNNERFRAME_ITEMS = 4
} runnerframe_index;

/* The kind-2 (runner) task stream: staged off a _RunnerFrame
   (the Pool.map path, the _CallFrame pattern), written as bytes (the test
   hook), and decoded + run by the worker's exec hook — the binding's own
   runner loop against the named region, the submitter identity stashed
   ahead of every field read. */
mizu_py_stage_rc pymizu_ix_stage_runner(PyObject *frame, mizu_slot_hdr *hdr,
                                        uint8_t *payload, uint32_t inline_max,
                                        mizu_handle *h, uint64_t ident);
PyObject *pymizu_ix_write_runner_stream(PyObject *name, uint32_t ordinal,
                                        uint32_t generation, PyObject *seed,
                                        uint32_t target, uint64_t ident);
PyObject *pymizu_ix_runner_run(const uint8_t *src, size_t n,
                               uint64_t *ident_out);

/* The Arrow front-end (foreign handles only): __arrow_c_array__ first
   (the pair as one batch), __arrow_c_stream__ for stream-only producers.
   Struct schemas write the frame shape, non-struct the
   bare-bytes tiers / 0x0b / the temporal and factor shapes; past the
   zero-copy floor a frame the peer's capability mask admits stages as one
   MIZL region (or REF on an unmodified round trip). peer_lang gates the
   conversion warnings' two R-semantics sentinel counts. 0 staged, 1 error
   (DeclinedError for a value without a portable home), -1 not a producer. */
mizu_py_stage_rc pymizu_ix_stage_arrow(PyObject *obj, mizu_slot_hdr *hdr,
                                       uint8_t *payload, uint32_t inline_max,
                                       mizu_handle *h, uint32_t peer_lang,
                                       uint32_t peer_caps);

/* The foreign exact-Frame branch: the cached Arrow export feeds the core
   frame writer (region past the zero-copy floor, the 'I' frame form below
   it, custom root metadata included). 0 staged, 1 error, -1 use the
   binding's by-value frame emitter (a complex column). */
mizu_py_stage_rc pymizu_frame_stage_foreign(
  PyObject *obj, mizu_slot_hdr *hdr, uint8_t *payload, uint32_t inline_max,
  mizu_handle *h, uint32_t peer_lang, uint32_t peer_caps);

/* The same-language MIZL branch (stage_impl's, ahead of pickle): an exact
   pymizu.Frame past the zero-copy floor stages as one MIZL region
   (container-exact). 0 staged, -1 fall back to pickle (never an error).
   peer_caps is the real capability word (the core stage's conjunction
   keys off it): the peer's on a channel, this build's on a pool. */
mizu_py_stage_rc pymizu_frame_stage_mizl(PyObject *obj, mizu_slot_hdr *hdr,
                                         uint8_t *payload, uint32_t inline_max,
                                         mizu_handle *h, uint32_t peer_caps);

/* A Frame opened once for a node of a region that holds more than it: sized,
   then written at a 64-byte-aligned offset. The Frame outlives the node.
   open returns NULL when the Frame has no list layout (a complex column),
   and write -1 on a decline; neither leaves an exception set. */
typedef struct mizu_py_frame_node mizu_py_frame_node;
mizu_py_frame_node *pymizu_frame_node_open(PyObject *obj, uint32_t caps);
size_t pymizu_frame_node_size(const mizu_py_frame_node *node);
int pymizu_frame_node_write(const mizu_py_frame_node *node, uint8_t *dst);
void pymizu_frame_node_close(mizu_py_frame_node *node);

/* The REF emit shared by the whole-view re-sends and the provenance
   match: REFHELD OR'd, the region name the payload. 0 staged, -1 the name
   cannot ride the payload. */
mizu_py_stage_rc mizu_py_ref_emit(mizu_shm *shm, mizu_slot_hdr *hdr,
                                  uint8_t *payload, uint32_t inline_max);

/* The 'I' ref gate's view probe (the stage_ref rules): the region
   behind a re-sendable view — an exact _ShmView / _ShmStrView, or a
   buffer whose .base chain ends in one over the view's exact bytes at
   its wire type. 1 with *out_shm and *out_view (a new reference to pin;
   the count rides it), *out_caps the layout's capability need; 0 not
   re-sendable (a tree-borrowed leaf included — it never names the whole
   region). */
int mizu_py_view_ref_probe(PyObject *obj, mizu_shm **out_shm,
                           PyObject **out_view, uint32_t *out_caps);

/* A string view's by-value form, NULL without error for any other type. */
PyObject *mizu_py_strview_materialize(PyObject *obj);

/* The DimArray type check alone (the buffer gates' exemption from the
   subclass reject — its buffer export is the plain ndarray one). */
int mizu_py_dimarray_check(PyObject *obj);

/* The fast gate for the stage order (skipping the raw tiers): 1 when obj is a DimArray
   carrying any label (names / dimnames / axis_names / r_class) — the
   raw tiers skip a labeled array (labels are data, never silently
   dropped); the 'I' writer and the layout tiers then own the shape. */
int mizu_py_dimarray_labeled(PyObject *obj);

/* The validated label stash off a DimArray (the 'I' writer and the
   layout leaf builds share it): NULL when a slot is unset, table the
   r_class verdict. The three sequences are owned references, cleared
   by mizu_py_labels_clear. */
typedef struct {
  PyObject *names;
  PyObject *dimnames;
  PyObject *axis_names;
  int table;
} ix_labels;

/* Read and validate the stash: 0 the object carries no labels, 1 a
   validated stash (owned references), -1 with DeclinedError set (names
   and dimnames mutually exclusive, axis_names requiring dimnames,
   lengths against (nd, shape), r_class "table" or absent). */
int mizu_py_labels_of(PyObject *obj, int nd, const int64_t *shape,
                      ix_labels *out);
void mizu_py_labels_clear(ix_labels *lb);

/* The 'I' emission halves of the labeled shapes (layout.c's blob
   writers): NULL dst sizes, a real dst writes behind the size pass's
   count (the put helpers' discipline). */
size_t mizu_py_ix_labels_strv(uint8_t *dst, size_t cap, PyObject *seq,
                              Py_ssize_t n);
size_t mizu_py_ix_dimnames(uint8_t *dst, size_t cap, PyObject *dimnames,
                           PyObject *axis_names, int nd);

/* The numpy-free string carrier's validated labels. The four objects are
   owned references; shape is the checked dim form's column-major geometry. */
typedef struct {
  PyObject *names;
  PyObject *dim;
  PyObject *dimnames;
  PyObject *axis_names;
  int nd;
  int64_t shape[IX_NDIM_MAX];
} ix_string_labels;

int mizu_py_string_vector_check(PyObject *obj);
PyObject *mizu_py_stringvector_attach(PyObject *values, PyObject *labels);

/* mizu_py_factor_region: 1 with a region-backed Factor's private view and
   the capability bits its blob needs, 0 an owned Factor, -1 raised. */
int mizu_py_factor_register(PyObject *type);
int mizu_py_factor_check(PyObject *obj);
int mizu_py_factor_region(PyObject *obj, PyObject **view_out,
                          uint32_t *caps_out);
PyObject *mizu_py_factor_codes(PyObject *src, Py_ssize_t nlev, int base);
PyObject *mizu_py_factor_arrow(PyObject *codes, PyObject *levels,
                               int ordered);

/* A validated Factor's fields, held: buf is the owned zero-based bytes or
   the region view's 1-based codes. names is None or a tuple. */
typedef struct {
  PyObject *levels;
  PyObject *names;
  PyObject *view;
  Py_buffer buf;
  int one_based;
  int ordered;
  Py_ssize_t n;
  Py_ssize_t nlev;
} mizu_py_factor_parts;

int mizu_py_factor_parts_get(PyObject *obj, mizu_py_factor_parts *fp);
void mizu_py_factor_parts_clear(mizu_py_factor_parts *fp);
int mizu_py_factor_codes_ok(const mizu_py_factor_parts *fp);
uint32_t mizu_py_factor_caps(const mizu_py_factor_parts *fp);
/* The 4 * n wire bytes: 1-based codes, NA in-band. Returns the NA count. */
uint64_t mizu_py_factor_body(uint8_t *dst, const mizu_py_factor_parts *fp);
/* The attrs blob, sized and written as mizu_py_ix_string_blob is. */
size_t mizu_py_ix_factor_blob(uint8_t *dst, size_t cap,
                              const mizu_py_factor_parts *fp);
int mizu_py_string_labels_of(PyObject *obj, uint64_t count,
                             ix_string_labels *out);
void mizu_py_string_labels_clear(ix_string_labels *lb);
size_t mizu_py_ix_string_blob(uint8_t *dst, size_t cap,
                              const ix_string_labels *lb);
PyObject *mizu_py_string_labels_read(const uint8_t *blob, size_t blob_size,
                                     uint64_t count);
int mizu_py_string_labels_validate(const uint8_t *blob, size_t blob_size,
                                   uint64_t count);

/* The REF gates' label compare: the MIZH root blob's labels against the
   candidate's stash — a by-reference send requires them equal, else the
   candidate crosses by value (mizu's mizu_view_attrs_match precedent; a
   relabeled or label-stripped array never resurrects the region's
   labels, a plain array over a labeled region copies: honest loss).
   blob NULL/0 the unlabeled region (the candidate must carry no
   labels). 1 equal, 0 differ or malformed (the by-value paths
   re-validate and decline there). */
int mizu_py_labels_match(const uint8_t *blob, size_t blob_size,
                         PyObject *obj, int nd, const int64_t *shape);

/* The referenced root's descriptor for a remote-leaf (tag 33) write:
   length / attrs_size / the known-NA-free claim off the live region's
   header (a pymizu view names a whole region, never a path — the
   bare-name half of the resolve-side descriptor). 0 ok, -1 corrupt. */
int mizu_py_root_descriptor(mizu_shm *shm, int64_t *length,
                            int64_t *attrs, int *na_free);

/* The 'I' ref leaf's resolve: the identifier (name, optionally
   name[i,j,...]) to a view — the counted add riding the open (the
   handle's view cache serves repeats when ctx is non-NULL). Returns the
   view, NULL with an exception on a malformed identifier or a gone
   region. */
PyObject *mizu_py_view_resolve(const char *id, size_t id_len,
                               mizu_read_ctx *ctx);

/* The remote-leaf (MIZL tag 33) resolve: mizu_py_view_resolve's wrap plus
   the referencing entry's claim validation — the terminal leaf's
   descriptor read off the opened region and compared against length /
   attrs_size / na_claim before the wrap. The depth carries the MIZL
   walk's chained references against MIZU_IX_DEPTH_MAX with the nested-
   list walk. NULL with an exception: a malformed identifier or gone
   region (the open's own error), a descriptor or claim mismatch (the
   corrupt-or-newer shape). */
PyObject *mizu_py_view_resolve_checked_depth(const char *id, size_t id_len,
                                             mizu_read_ctx *ctx,
                                             int64_t length,
                                             int64_t attrs_size, int na_claim,
                                             unsigned depth);

/* The 'I' builder: one stream -> one Python object. A 0x13 ref leaf
   resolves through ctx's view cache on a pool handle (the collect-side
   result reader); the channel value reader declines it informatively.
   NULL with an exception set (the cursor's informative text, the no-home
   decline, or MemoryError). */
PyObject *pymizu_ix_read(const uint8_t *src, size_t n, mizu_read_ctx *ctx);

/* The _write_stream test hook: the writer, as bytes (DeclinedError for a
   value outside the portable subset). */
PyObject *pymizu_ix_write_stream(PyObject *obj);

/* Module init: stash the shared exceptions, register shmframe.c and
   interop_frame.c (the Frame type and _frame_rebuild), add _IxRef. */
int mizu_py_interop_register(PyObject *m, PyObject *mizu_error,
                             PyObject *declined_error);

// What interop.c calls in _pymizu.c -------------------------------------------

/* The one TaskError builder: (type name, message, traceback, optional
   element index) -> the exception object, text "type: message", the
   fields as remote_type / detail / index. Borrowed references;
   NULL with an exception set on allocation failure. */
PyObject *mizu_py_task_error_build(PyObject *tn, PyObject *ms,
                                   PyObject *tbs, PyObject *eidx);

// The MIZL tree wrap ---------------------------------------------------------------

typedef struct {
  const uint8_t *bitmap;
  int64_t nulls;
} mizu_py_validity;

static inline mizu_py_validity mizu_py_validity_section(
  const uint8_t *bitmap, int64_t nulls) {
  const mizu_py_validity validity = { bitmap, nulls };
  return validity;
}

static inline mizu_py_validity mizu_py_validity_known_free(void) {
  const mizu_py_validity validity = { NULL, -1 };
  return validity;
}

static inline mizu_py_validity mizu_py_validity_lazy(void) {
  const mizu_py_validity validity = { NULL, 0 };
  return validity;
}

/* What interop.c calls in _pymizu.c: the tree-borrow constructors. owner
   is a _ShmOwner; the loan anchor holds the tree's one zc loan, referenced
   by every element view the walk builds, so the sub fires at the last
   view's release. A borrowed view never reads the region root's words. */
/* to_dict's remote-column wrap: a fresh view open of the referenced
   region (its own counted add, the loan's sub at the view's death), the
   column's pointers rebased off the hold's mapping. NULL with an
   exception on a gone region (the caller's fallback is the copy forms). */
PyObject *mizu_py_view_borrow_remote(mizu_shm *hold, uint8_t *values,
                                     mizu_py_validity validity,
                                     Py_ssize_t len, int type);

PyObject *mizu_py_view_borrow(PyObject *owner, PyObject *loan,
                              uint8_t *data, Py_ssize_t len, int type,
                              mizu_py_validity validity);
/* The bare _ShmView, without the numpy wrap. */
PyObject *mizu_py_view_borrow_raw(PyObject *owner, PyObject *loan,
                                  uint8_t *data, Py_ssize_t len, int type,
                                  mizu_py_validity validity);
PyObject *mizu_py_strview_borrow(PyObject *owner, PyObject *loan,
                                 const uint8_t *block, int64_t n,
                                 int64_t str_bytes, const uint8_t *attrs,
                                 size_t attrs_size);
mizu_shm *mizu_py_loan_shm(PyObject *loan);
PyObject *mizu_py_loan_owner_borrowed(PyObject *loan);   /* borrowed ref */

/* The live export acquisitions' mapping spans (test-only; _pymizu.c's). */
void mizu_py_debug_span_add(void *base, size_t size);
void mizu_py_debug_span_remove(void *base);

/* The attributed-atomic home shared by an MIZH root and an MIZL leaf:
   the blob's shape decision (factor / dim / Date / POSIXct / no-home). */
PyObject *mizu_py_atomic_home(PyObject *owner, PyObject *loan, int type,
                              uint8_t *data, int64_t n,
                              mizu_py_validity validity,
                              const uint8_t *blob, size_t blob_size);

/* The MIZL walk and shape decision: one counted zc-ref per root (the
   loan anchor), element views borrowed over the shared mapping. Returns
   the tree's home — a plain list (no attributes), a dict (names only),
   or a region-backed Frame (the data.frame shape) — NULL with an
   exception on a decline or a corrupt region. */
PyObject *pymizu_tree_wrap(PyObject *owner, PyObject *loan,
                           const uint8_t *base, size_t size, int64_t n,
                           int64_t attrs_off, int64_t attrs_size);
PyObject *pymizu_tree_wrap_depth(PyObject *owner, PyObject *loan,
                                 const uint8_t *base, size_t size, int64_t n,
                                 int64_t attrs_off, int64_t attrs_size,
                                 unsigned depth);

/* A path REF's resolution: "[i,j,...]" (1-based hops, the R identifier's
   form) walked to the element's wrap. */
/* The walk itself, describing rather than wrapping: the terminal entry
   handed out with the tree that holds it. 0 ok, -1 corrupt. */
int pymizu_tree_ref_path(const uint8_t *base, size_t size, const char *path,
                         const uint8_t **out_base, size_t *out_size,
                         int64_t *out_idx, mizu_mizl_entry *ent);
PyObject *pymizu_tree_walk_path_depth(PyObject *owner, PyObject *loan,
                                      const uint8_t *base, size_t size,
                                      const char *path, unsigned depth);

/* Entry i of a list layout, which must be a Frame's node: NULL with nothing
   set when it is a list of another shape. */
PyObject *pymizu_tree_frame_element(PyObject *owner, PyObject *loan,
                                    const uint8_t *base, size_t size,
                                    int64_t i);

/* The REF staging helper's Frame half: the region loan anchor of a
   Frame that is its region's root, NULL for anything else (a copy-backed
   Frame, and a frame nested in a received list tree). Borrowed
   reference. */
PyObject *mizu_py_frame_loan_borrowed(PyObject *obj);

void mizu_py_frame_creator_begin(mizu_shm *creator);
void mizu_py_frame_creator_end(mizu_shm *creator);
void mizu_py_frame_creator_adopt(PyObject *frame, mizu_shm *creator);

/* Returns the creator to adopt or end, or NULL with no error set. */
mizu_shm *pymizu_frame_write_standalone(PyObject *obj, uint32_t inline_max,
                                        uint64_t *aux);

#ifdef MIZU_TEST_HOOKS
PyObject *pymizu_test_ix_fill(PyObject *module, PyObject *args);
PyObject *pymizu_test_ix_runner_fill(PyObject *module, PyObject *args);
PyObject *pymizu_test_ix_attr_fill(PyObject *module, PyObject *args);
PyObject *pymizu_test_ix_geometry(PyObject *module, PyObject *args);
PyObject *pymizu_test_ix_nd_geometry(PyObject *module, PyObject *args);
PyObject *pymizu_test_ix_np_fill(PyObject *module, PyObject *args);
PyObject *pymizu_test_fc_err_reraise(PyObject *module, PyObject *args);
#endif

#endif
