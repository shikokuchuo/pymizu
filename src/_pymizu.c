/* pymizu — Python binding for libmizu (raw CPython C API).
 *
 * The extension compiles the vendored core sources directly, so the module
 * is self-contained: no system libmizu is required or consulted.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <methodobject.h>   /* PyCFunction_CheckExact */

/* The exact function-type check, without funcobject.h: it lives under
   cpython/, not a stable include path, and the symbol is all we need —
   a public export, redeclared as the header would. */
PyAPI_DATA(PyTypeObject) PyFunction_Type;
#define PyFunction_CheckExact(op) Py_IS_TYPE((op), &PyFunction_Type)

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#ifdef _WIN32
#  include <windows.h>   /* Sleep: the stop gate's yield */
#else
#  include <time.h>      /* nanosleep: the stop gate's yield */
#endif

#include "mizu.h"
#include "mizu_ext.h"
#include "pymap.h"
#include "pyinterop.h"
#include "pyframe.h"     /* the Frame type and column block (FRAMEREF) */
#include "pyshmframe.h"
#include "pytensor.h"

/* The vendored core's wire-name validator; binding TUs still include only
   the public and binding-author headers. */
int mizu_name_valid(const char *name);

#ifdef MIZU_TEST_HOOKS
#include "test_hooks.h"
#endif

#define MIZU_STR_(x) #x
#define MIZU_STR(x) MIZU_STR_(x)
#define MIZU_VERSION_STRING                                                \
  MIZU_STR(MIZU_VERSION_MAJOR) "." MIZU_STR(MIZU_VERSION_MINOR) "."           \
  MIZU_STR(MIZU_VERSION_PATCH)

#define PYMIZU_VIEW_IDENTIFIER_MAX 1024
#define PYMIZU_REF_HOPS 8
#define PYMIZU_PICKLE_PROTO 4
#define PYMIZU_BUNDLE_PROTO 5

typedef enum {
  PYMIZU_EXEC_FAIL_NONE = 0,
  PYMIZU_EXEC_FAIL_DECODE = 1,
  PYMIZU_EXEC_FAIL_GONE = 2
} mizu_py_exec_fail;
MIZU_STATIC_ASSERT(MIZU_REF_ID_MAX < PYMIZU_VIEW_IDENTIFIER_MAX,
                   "path-bearing REF identifiers admit remote-leaf spans");

static PyTypeObject MizuChannelType;
static PyTypeObject MizuPoolType;
static PyTypeObject MizuTaskType;
static PyTypeObject MizuCaughtType;
static PyTypeObject MizuShmViewType;
static PyTypeObject MizuShmStrViewType;
static PyTypeObject MizuShmOwnerType;
static PyTypeObject MizuTaskFrameType;
static PyTypeObject MizuBufferIterType;

static mizu_py_stage_rc stage_ref(PyObject *obj, const Py_buffer *v,
                                  mizu_slot_hdr *hdr, uint8_t *payload,
                                  uint32_t inline_max);
static mizu_py_stage_rc stage_ref_str(PyObject *obj, mizu_slot_hdr *hdr,
                                      uint8_t *payload, uint32_t inline_max,
                                      uint32_t peer_caps, int foreign);
static mizu_py_stage_rc stage_ref_factor(PyObject *obj, mizu_slot_hdr *hdr,
                                         uint8_t *payload,
                                         uint32_t inline_max,
                                         uint32_t peer_caps, int foreign);
static int buf_f_contig(const Py_buffer *v);
static PyObject *strview_to_list(PyObject *obj, PyObject *dummy);
static PyObject *view_to_object_steal(PyObject *view, int type);
static mizu_py_stage_rc ref_emit(mizu_shm *shm, mizu_slot_hdr *hdr,
                                 uint8_t *payload, uint32_t inline_max);

static PyObject *numpy_module(void);

PyObject *mizu_py_numpy_module(void) {
  return numpy_module();
}

// Module state -------------------------------------------------------------------

static PyObject *MizuError;           /* base */
static PyObject *MizuStartupError;    /* child failed to attach in time */
static PyObject *MizuShmError;        /* region create/open failure */
static PyObject *MizuSubmitTimeoutError;   /* ring full past the deadline */
static PyObject *MizuSlotsExhaustedError;
static PyObject *MizuStoppedError;
static PyObject *MizuCancelledError;
static PyObject *MizuWorkerDiedError;
static PyObject *MizuTaskLostError;   /* the claimant's own gone verdict */
static PyObject *MizuTaskError;       /* a task's own error, re-raised */
static PyObject *MizuDeclinedError;   /* a foreign-handle send-time decline */
static PyObject *MizuForeignPayloadError;  /* a received language-private or
                                              unrecognized payload */
static PyObject *MizuConcurrentUseError;  /* two verbs, one handle role */

/* traceback.format_exception, resolved lazily on the first task error (the
   error path is cold; importing it at module init is not). */
static PyObject *mizu_traceback_fmt;

/* Stock pickle loads; dumps resolve cloudpickle-first on first use (its
   output is a standard protocol stream). */
static PyObject *mizu_dumps, *mizu_loads;
static PyObject *mizu_pickle_proto, *mizu_pickle_proto5;
static PyObject *mizu_pickle_buffer_callback_kw, *mizu_pickle_buffers_kw;

/* The Arrow producer dunder names, interned at module init (pyinterop.h
   externs them for interop.c): the foreign send path's probes look the
   interned name up exception-free instead of building a str per call. */
PyObject *mizu_py_str_arrow_c_array;
PyObject *mizu_py_str_arrow_c_stream;

/* Attribute and verb keyword names, interned at module init (the shared
   half is externed through pyinterop.h). The keyword names serve the
   METH_FASTCALL verbs' hand-rolled parse (identity compare ahead of the
   Unicode one, the kwnames contract's interned-name fast case). */
static PyObject *mizu_py_str_module;      /* __module__ */
static PyObject *mizu_py_str_qualname;    /* __qualname__ */
static PyObject *mizu_py_str_cloudpickle;
static PyObject *mizu_py_str_base;
PyObject *mizu_py_str_dtype;
PyObject *mizu_py_str_fortran;            /* F */
PyObject *mizu_py_str_str;
PyObject *mizu_py_str_view;
PyObject *mizu_py_str_empty;
static PyObject *mizu_py_str_timeout;
static PyObject *mizu_py_str_payload;
static PyObject *mizu_py_str_payloads;
static PyObject *mizu_py_str_tasks;
static PyObject *mizu_py_str_slots;
static PyObject *mizu_py_str_n;
static PyObject *mizu_py_str_buffer_callback;
static PyObject *mizu_py_str_buffers;

/* The hot numpy dtype names as long-lived str objects: np.empty /
   np.frombuffer get them by vectorcall, no per-call str construction.
   The temporal forms ("datetime64[us]", ...) are built per call — those
   reads convert anyway. */
PyObject *mizu_py_dt_float64;
PyObject *mizu_py_dt_int32;
PyObject *mizu_py_dt_int64;
PyObject *mizu_py_dt_complex128;
PyObject *mizu_py_dt_uint8;
PyObject *mizu_py_dt_uint64;
PyObject *mizu_py_dt_bool;

/* numpy, probed lazily on the first raw-vector read: the module, or Py_None
   when absent. Never a build-time dependency. */
static PyObject *mizu_numpy;
static int mizu_numpy_probed;

/* dumps/loads by vectorcall: no args tuple and cached protocol/keyword
   objects. loads off a C buffer passes a memoryview, not a "y#" bytes
   copy — the slot outlives the call (consumer-done ordering). */
static PyObject *pickle_dumper(void) {
  if (mizu_dumps == NULL) {
    PyObject *pickler = PyImport_ImportModule("cloudpickle");
    if (pickler == NULL) {
      PyErr_Clear();
      pickler = PyImport_ImportModule("pickle");
      if (pickler == NULL) return NULL;
    }
    mizu_dumps = PyObject_GetAttrString(pickler, "dumps");
    Py_DECREF(pickler);
    if (mizu_dumps == NULL) return NULL;
  }
  return mizu_dumps;
}

/* Every dump the transport makes, for tests that assert a payload did not
   reach pickle. */
static unsigned long long mizu_dump_calls;

static PyObject *pickle_dumps(PyObject *obj) {
  PyObject *dumps = pickle_dumper();
  if (dumps == NULL) return NULL;
  mizu_dump_calls++;
  PyObject *a[2] = {obj, mizu_pickle_proto};
  return PyObject_Vectorcall(dumps, a, 2, NULL);
}

static PyObject *pickle_dumps5(PyObject *obj, PyObject *callback) {
  PyObject *dumps = pickle_dumper();
  if (dumps == NULL) return NULL;
  mizu_dump_calls++;
  PyObject *a[3] = {obj, mizu_pickle_proto5, callback};
  return PyObject_Vectorcall(dumps, a, 2, mizu_pickle_buffer_callback_kw);
}

static PyObject *pickle_loads(PyObject *buf) {
  PyObject *a[1] = {buf};
  return PyObject_Vectorcall(mizu_loads, a, 1, NULL);
}

static PyObject *pickle_loads_mv(const char *src, Py_ssize_t n) {
  PyObject *mv = PyMemoryView_FromMemory((char *) src, n, PyBUF_READ);
  if (mv == NULL) return NULL;
  PyObject *out = pickle_loads(mv);
  Py_DECREF(mv);
  return out;
}

// Sentinels ----------------------------------------------------------------------

/* The four terminal-state singletons. Identity is the contract
   (`x is pymizu.TIMEOUT`); they are falsy so a bare `if ch.recv():` loop
   exits on any terminal state. */
typedef struct {
  PyObject_HEAD
  const char *name;
} MizuSentinel;

static PyObject *SentFull, *SentTimeout, *SentClosed, *SentGone;

static PyObject *sent_repr(PyObject *self) {
  return PyUnicode_FromFormat("pymizu.%s", ((MizuSentinel *) self)->name);
}

static int sent_bool(PyObject *Py_UNUSED(self)) {
  return 0;
}

static PyNumberMethods sent_as_number = {
  .nb_bool = sent_bool,
};

static PyTypeObject MizuSentinelType = {
  PyVarObject_HEAD_INIT(NULL, 0)
  .tp_name = "pymizu.Sentinel",
  .tp_basicsize = sizeof(MizuSentinel),
  .tp_repr = sent_repr,
  .tp_as_number = &sent_as_number,
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_doc = "A terminal-state sentinel returned by pymizu verbs. "
            "Test by identity against pymizu.FULL / TIMEOUT / CLOSED / PEER_GONE.",
};

static PyObject *sentinel_new(const char *name) {
  MizuSentinel *s = (MizuSentinel *) MizuSentinelType.tp_alloc(&MizuSentinelType, 0);
  if (s == NULL) return NULL;
  s->name = name;
  return (PyObject *) s;
}

// Outcome boxes (the mizu_caught mirror) --------------------------------------

/* A collect's non-OK outcome comes back boxed: the exception instance rides
   inside, so a task value that is itself an exception object stays bare.
   The collect veneer unwraps the box and raises. */
typedef struct {
  PyObject_HEAD
  PyObject *exc;
} MizuCaught;

static void Caught_dealloc(MizuCaught *self) {
  Py_DECREF(self->exc);
  MizuCaughtType.tp_free((PyObject *) self);
}

static PyTypeObject MizuCaughtType = {
  PyVarObject_HEAD_INIT(NULL, 0)
  .tp_name = "_pymizu._Caught",
  .tp_basicsize = sizeof(MizuCaught),
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_doc = "A collected task outcome, boxed for the veneer to raise.",
  .tp_dealloc = (destructor) Caught_dealloc,
};

static PyObject *caught_new_steal(PyObject *exc) {   /* steals exc */
  if (exc == NULL) return NULL;
  MizuCaught *c = (MizuCaught *) MizuCaughtType.tp_alloc(&MizuCaughtType, 0);
  if (c == NULL) {
    Py_DECREF(exc);
    return NULL;
  }
  c->exc = exc;
  return (PyObject *) c;
}

static PyObject *caught_cancelled(void) {
  return caught_new_steal(PyObject_CallFunction(
    MizuCancelledError, "s", "pymizu: task cancelled or pool stopped"));
}

// Task frames (the Pool.submit payload marker) --------------------------------

/* A plain tuple subclass, items 0/1/2 = fn/args/kwargs, no extra fields.
   The subclass marks pool task payloads for the structured frame codec;
   a user sending a plain (fn, args, kwargs) tuple over a channel keeps
   pickle semantics. Not exported as a type — the facade builds frames
   through the _task_frame factory, so users cannot build frames that
   bypass pickle semantics on channels. GC/traverse/free inherit from
   tuple. */
/* tp_base is set in PyInit: &PyTuple_Type is not a compile-time constant
   on Windows (dllimport). */

static PyObject *frame_tuple_new(PyTypeObject *type, PyObject **items,
                                 Py_ssize_t n) {
  PyObject *f = type->tp_alloc(type, n);
  if (f == NULL) return NULL;
  for (Py_ssize_t i = 0; i < n; i++) {
    Py_INCREF(items[i]);
    PyTuple_SET_ITEM(f, i, items[i]);
  }
  return f;
}

typedef enum {
  TASKFRAME_FN = 0,
  TASKFRAME_ARGS = 1,
  TASKFRAME_KWARGS = 2,
  TASKFRAME_ITEMS = 3
} taskframe_index;

typedef enum {
  CALLFRAME_SPEC = 0,
  CALLFRAME_IDENT = 1,
  CALLFRAME_ITEMS = 2
} callframe_index;

typedef enum {
  MAPRESULT_FORM = 0,
  MAPRESULT_HIST_OR_BATCH = 1,
  MAPRESULT_VALS = 2,
  MAPRESULT_ITEMS = 3
} mapresult_index;

static PyTypeObject MizuTaskFrameType = {
  PyVarObject_HEAD_INIT(NULL, 0)
  .tp_name = "_pymizu._TaskFrame",
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_doc = "A pool task payload marked for the structured frame codec.",
};

static PyObject *task_frame_new(PyObject *fn, PyObject *args,
                                PyObject *kwargs) {
  PyObject *items[TASKFRAME_ITEMS] = {
    [TASKFRAME_FN] = fn,
    [TASKFRAME_ARGS] = args,
    [TASKFRAME_KWARGS] = kwargs
  };
  return frame_tuple_new(&MizuTaskFrameType, items, TASKFRAME_ITEMS);
}

/* The spec submit's payload marker: items 0/1 = spec/ident
   (ident None for this build's word — a test-only override otherwise).
   The stage hook recognizes the exact type ahead of the codec, the
   _TaskFrame pattern; a bare spec reaching stage_impl — a value, a
   result — is an ordinary object. */
static PyTypeObject MizuCallFrameType = {
  PyVarObject_HEAD_INIT(NULL, 0)
  .tp_name = "_pymizu._CallFrame",
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_doc = "A pool task payload marked for the interop task stream.",
};

static PyObject *call_frame_new(PyObject *spec, PyObject *ident) {
  PyObject *items[CALLFRAME_ITEMS] = {
    [CALLFRAME_SPEC] = spec,
    [CALLFRAME_IDENT] = ident
  };
  return frame_tuple_new(&MizuCallFrameType, items, CALLFRAME_ITEMS);
}

/* The spec map's runner payload marker: region name / ordinal / generation /
   seed pair-or-None. The stage hook recognizes the exact type ahead of the
   codec, the _CallFrame pattern, and frames the kind-2 task stream off it —
   a foreign worker cannot run a private runner frame, so a spec map never
   pickles one. */
static PyTypeObject MizuRunnerFrameType = {
  PyVarObject_HEAD_INIT(NULL, 0)
  .tp_name = "_pymizu._RunnerFrame",
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_doc = "A pool runner payload marked for the interop task stream.",
};

static PyObject *runner_frame_new(PyObject *name, PyObject *ordinal,
                                  PyObject *generation, PyObject *seed) {
  PyObject *items[RUNNERFRAME_ITEMS] = {
    [RUNNERFRAME_NAME] = name,
    [RUNNERFRAME_ORDINAL] = ordinal,
    [RUNNERFRAME_GENERATION] = generation,
    [RUNNERFRAME_SEED] = seed
  };
  return frame_tuple_new(&MizuRunnerFrameType, items, RUNNERFRAME_ITEMS);
}

/* The map runner result's payload marker: items 0/1/2 = form (True form
   1, False form 0) / hist-or-batch / vals (None form 0). _map_result
   (form 1, the morsel runner's publish) carries the (hist, vals) pair;
   _batch_result (form 0, the blob and streaming chunk tasks) one bare
   batch list. The stage hook recognizes the exact type ahead of the
   codec — the _TaskFrame pattern — and frames the typed 'm' stream off
   it; a foreign handle unwraps to the plain form for the 'I' writer. */
static PyTypeObject MizuMapResultType = {
  PyVarObject_HEAD_INIT(NULL, 0)
  .tp_name = "_pymizu._MapResult",
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_doc = "A map runner result marked for the typed result codec.",
};

static PyObject *map_result_new(PyObject *hist, PyObject *vals) {
  PyObject *items[MAPRESULT_ITEMS] = {
    [MAPRESULT_FORM] = Py_True,
    [MAPRESULT_HIST_OR_BATCH] = hist,
    [MAPRESULT_VALS] = vals
  };
  return frame_tuple_new(&MizuMapResultType, items, MAPRESULT_ITEMS);
}

static PyObject *batch_result_new(PyObject *batch) {
  PyObject *items[MAPRESULT_ITEMS] = {
    [MAPRESULT_FORM] = Py_False,
    [MAPRESULT_HIST_OR_BATCH] = batch,
    [MAPRESULT_VALS] = Py_None
  };
  return frame_tuple_new(&MizuMapResultType, items, MAPRESULT_ITEMS);
}

// Errors -------------------------------------------------------------------------

/* ShmError's 'bytes' field: the requested size of a region that was not
   created, parsed from the core's composed "cannot create ... (N bytes)"
   message; NULL (the class-level None stands) when absent — a region that
   was not opened carries no size. New reference on a parse. */
static PyObject *shm_bytes_parse(const char *msg) {
  const char *p = strchr(msg, '(');
  if (p == NULL) return NULL;
  char *end;
  unsigned long long v = strtoull(p + 1, &end, 10);
  /* no overflow guard: the core composed the digits from its own
     uint64_t size, and the "(N bytes)" shape is the validation — a
     clamped parse on a corrupt message is a harmless 'bytes' */
  if (end == p + 1 || strncmp(end, " bytes)", 7) != 0)
    return NULL;
  return PyLong_FromUnsignedLongLong(v);
}

/* Raise ShmError from a printf-style message, attaching the optional
   'bytes' (borrowed; NULL leaves the class-level None). NULL always. */
static PyObject *shm_raise(PyObject *bytes, const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  PyObject *text = PyUnicode_FromFormatV(fmt, ap);
  va_end(ap);
  if (text == NULL) return NULL;
  PyObject *exc = PyObject_CallFunction(MizuShmError, "N", text);
  if (exc != NULL && bytes != NULL &&
      PyObject_SetAttrString(exc, "bytes", bytes) < 0)
    Py_CLEAR(exc);
  if (exc != NULL) {
    PyErr_SetObject(MizuShmError, exc);
    Py_DECREF(exc);
  }
  return NULL;
}

/* Space/existence failures carry the shm class. */
static int raise_core(mizu_errcat cat, const char *msg) {
  if (cat == MIZU_ERRCAT_NOSPACE || cat == MIZU_ERRCAT_NOMEMORY ||
      cat == MIZU_ERRCAT_EXISTS) {
    PyObject *bytes = shm_bytes_parse(msg);
    shm_raise(bytes, "pymizu: %s", msg);
    Py_XDECREF(bytes);
    return -1;
  }
  PyErr_Format(MizuError, "pymizu: %s", msg);
  return -1;
}

static int raise_tls(void) {
  return raise_core(mizu_last_error_category(), mizu_last_error_message());
}

static int raise_stage_error(mizu_handle *h, size_t n) {
  const char *msg;
  if (mizu_handle_kind(h) == MIZU_HTYPE_CHANNEL)
    msg = mizu_channel_error((mizu_channel *) h);
  else
    msg = mizu_pool_error((mizu_pool *) h);
  PyObject *bytes = PyLong_FromSize_t(n);
  shm_raise(bytes, "pymizu: %s", msg);
  Py_XDECREF(bytes);
  return -1;
}

// Staging ------------------------------------------------------------------------

/* The core owns the INLINE / ARENA / SHM_RAW reservation and its exact
   carrier geometry. The binding keeps only overflow and error translation. */
uint8_t *mizu_py_stage_reserve(size_t n, mizu_slot_hdr *hdr,
                               uint8_t *payload, uint32_t inline_max,
                               mizu_handle *h) {
#ifdef MIZU_TEST_HOOKS
  pymizu_test_stage_bytes_size(&n);
#endif
  uint8_t *dst = mizu_stage_bytes(h, n, hdr, payload, inline_max);
#ifdef MIZU_TEST_HOOKS
  pymizu_test_stage_bytes_done(dst == NULL);
#endif
  if (dst == NULL) {
    if (n > SIZE_MAX - 63)
      PyErr_SetString(PyExc_OverflowError,
                      "pymizu: payload reservation alignment overflow");
    else
      raise_stage_error(h, n);
  }
  return dst;
}

/* NIL stays binding policy; the self-contained INLINE copy earns its
   keeperless claim only once complete. */
static mizu_py_stage_rc stage_bytes(const uint8_t *src, size_t n,
                                    mizu_slot_hdr *hdr, uint8_t *payload,
                                    uint32_t inline_max, mizu_handle *h) {
  if (n == 0) {
    hdr->kind = MIZU_KIND_NIL;
    hdr->len = 0;
    hdr->aux = 0;
    return PY_STAGE_OK;
  }
  if (n <= (size_t) inline_max) {
    memcpy(payload, src, n);
    hdr->kind = MIZU_KIND_INLINE;
    hdr->len = (uint32_t) n;
    hdr->aux = MIZU_AUX_F_KEEPERLESS;
    return PY_STAGE_OK;
  }
  uint8_t *dst = mizu_py_stage_reserve(n, hdr, payload, inline_max, h);
  if (dst == NULL) return PY_STAGE_RAISED;
  memcpy(dst, src, n);
  return PY_STAGE_OK;
}

int mizu_py_stage_bytes(const uint8_t *src, size_t n, mizu_slot_hdr *hdr,
                        uint8_t *payload, uint32_t inline_max,
                        mizu_handle *h) {
  return stage_bytes(src, n, hdr, payload, inline_max, h);
}

/* The dtype map behind the raw-tier gate: native byte order and a dtype
   that maps width-exactly onto a wire type. No bool: numpy bool is 1
   byte/elt where R logical is 4 — the mapping would misread at 4x
   stride. */
static const cvt_row *cvt_for_buffer(const char *f, Py_ssize_t itemsize);

static int wire_type_of_fmt(const char *f, Py_ssize_t itemsize) {
  return mizu_py_wire_type_of_row(cvt_for_buffer(f, itemsize));
}

/* The O(1) raw-tier gate (the mirror of R's attribute-free/non-ALTREP gate):
   C-contiguous, at most 1-D, and the width-exact dtype map. Everything else
   falls to pickle. */
static int wire_type_of(const Py_buffer *v) {
  if (v->ndim > 1) return 0;
  return wire_type_of_fmt(v->format, v->itemsize);
}

int mizu_py_wire_type_of(const Py_buffer *v) {
  return wire_type_of(v);
}

int mizu_py_wire_type_of_fmt(const char *f, Py_ssize_t itemsize) {
  return wire_type_of_fmt(f, itemsize);
}



/* The buffer gates' subclass rejection: an object whose type is a strict
   subclass of a known base type keeps its pickle semantics — the raw tier
   carries the base buffer only, so a MaskedArray would lose its mask, a
   units-carrying subclass its units, a bytes subclass its type. The exact
   base types (bytes, bytearray, memoryview, array.array, numpy.ndarray,
   numpy's own scalar types), and any exporter subclassing none of them (a
   pyarrow.Buffer), pass this gate. Same-language staging separately keeps
   exact bytearray on pickle to preserve its type. numpy and array are
   looked up in sys.modules
   through the module dict: neither can have produced an instance unless
   already imported, and staging must not import numpy for non-numpy
   users. The type objects are cached on first sight; the hot path pays
   one pointer compare. */
static PyTypeObject *mizu_array_type, *mizu_np_ndarray, *mizu_np_generic;
static PyObject *mizu_np_scalars;   /* frozenset of numpy's own scalar types */
static PyObject *mizu_mod_array, *mizu_mod_numpy;   /* interned probe keys */
static int mizu_buf_types_probed;

/* One attribute fetch for the probe: NULL leaves the gate without the
   type, never with a pending exception. */
static PyTypeObject *buffer_type_attr(PyObject *mod, const char *name) {
  PyObject *t = PyObject_GetAttrString(mod, name);
  if (t != NULL && PyType_Check(t)) return (PyTypeObject *) t;
  Py_XDECREF(t);
  PyErr_Clear();
  return NULL;
}

/* The verdicts cache per module, not per probe: a module missing at
   first sight leaves its verdict open and a later call re-probes —
   numpy arrives lazily (the reader's first vector), so a probe that
   ran on a pre-numpy scalar must not cache "no numpy" forever. */
static void buffer_types_probe(void) {
  if (mizu_buf_types_probed) return;
  if (mizu_mod_array == NULL) {
    /* interned keys + non-raising lookups: a miss costs no KeyError
       set/clear (numpy-free installs re-probe on every buffer send) */
    mizu_mod_array = PyUnicode_InternFromString("array");
    mizu_mod_numpy = PyUnicode_InternFromString("numpy");
    if (mizu_mod_array == NULL || mizu_mod_numpy == NULL) {
      Py_CLEAR(mizu_mod_array);
      Py_CLEAR(mizu_mod_numpy);
      PyErr_Clear();
      return;
    }
  }
  PyObject *mods = PyImport_GetModuleDict();
  if (mizu_array_type == NULL) {
    PyObject *ar = PyDict_GetItemWithError(mods, mizu_mod_array);
    if (ar != NULL) {
      Py_INCREF(ar);   /* owned across the attr fetch: a module
                          __getattr__ may run Python code */
      if (ar != Py_None)   /* sys.modules["array"] = None blocks imports */
        mizu_array_type = buffer_type_attr(ar, "array");
      Py_DECREF(ar);
    } else if (PyErr_Occurred()) {
      PyErr_Clear();
    }
  }
  if (mizu_np_ndarray == NULL) {
    PyObject *np = PyDict_GetItemWithError(mods, mizu_mod_numpy);
    if (np != NULL) {
      Py_INCREF(np);
      if (np != Py_None) {   /* sys.modules["numpy"] = None blocks imports */
        mizu_np_ndarray = buffer_type_attr(np, "ndarray");
        mizu_np_generic = buffer_type_attr(np, "generic");
        if (mizu_np_generic != NULL) {
          /* numpy's own scalar types: the np.generic subtypes in its
             namespace (the abstract intermediates are harmless members —
             never an object's type) */
          PyObject *set = PyFrozenSet_New(NULL);
          if (set != NULL) {
            PyObject *d = PyModule_GetDict(np);   /* borrowed */
            PyObject *k, *v;
            Py_ssize_t pos = 0;
            int rc = 0;
            while (rc == 0 && PyDict_Next(d, &pos, &k, &v))
              if (PyType_Check(v) &&
                  PyType_IsSubtype((PyTypeObject *) v, mizu_np_generic))
                rc = PySet_Add(set, v);
            if (rc != 0) Py_CLEAR(set);
          }
          if (set == NULL) PyErr_Clear();
          mizu_np_scalars = set;
        }
      }
      Py_DECREF(np);
    } else if (PyErr_Occurred()) {
      PyErr_Clear();
    }
  }
  mizu_buf_types_probed =
    mizu_array_type != NULL && mizu_np_ndarray != NULL;
}

static int buffer_subclass_reject(PyObject *obj) {
  PyTypeObject *tp = Py_TYPE(obj);
  buffer_types_probe();
  if (tp == &PyBytes_Type || tp == &PyByteArray_Type ||
      tp == &PyMemoryView_Type || tp == mizu_array_type ||
      tp == mizu_np_ndarray)
    return 0;
  if (PyType_IsSubtype(tp, &PyBytes_Type) ||
      PyType_IsSubtype(tp, &PyByteArray_Type) ||
      PyType_IsSubtype(tp, &PyMemoryView_Type))
    return 1;
  if (mizu_array_type != NULL && PyType_IsSubtype(tp, mizu_array_type))
    return 1;
  if (mizu_np_ndarray != NULL && PyType_IsSubtype(tp, mizu_np_ndarray))
    return !mizu_py_dimarray_check(obj);   /* our own subclass exports
                                              the plain ndarray buffer */
  if (mizu_np_generic != NULL && mizu_np_scalars != NULL &&
      PyType_IsSubtype(tp, mizu_np_generic)) {
    int known = PySet_Contains(mizu_np_scalars, (PyObject *) tp);
    if (known < 0) {
      PyErr_Clear();          /* unreachable: type objects hash */
      return 0;
    }
    return !known;
  }
  return 0;
}

int mizu_py_buffer_subclass_reject(PyObject *obj) {
  return buffer_subclass_reject(obj);
}

/* NP_ARRAY an exact ndarray (our own DimArray subclass included — it exports
   the plain ndarray buffer), NP_SCALAR a numpy scalar, NP_NONE neither. */
enum mizu_py_np_kind mizu_py_np_kind(PyObject *obj) {
  buffer_types_probe();
  PyTypeObject *tp = Py_TYPE(obj);
  if (tp == mizu_np_ndarray || mizu_py_dimarray_check(obj)) return NP_ARRAY;
  if (mizu_np_scalars != NULL &&
      PySet_Contains(mizu_np_scalars, (PyObject *) tp) == 1)
    return NP_SCALAR;
  return NP_NONE;
}

/* Identity staging: reserve, then one memcpy. Returns 0 staged, -1
   pickle. A flat SHM_VEC reserve leaves the validity words {0, 0}; a
   Python buffer carries no NAs, so stamp known-NA-free — the reader's NA
   verdict then needs no data scan, and a pymizu-staged INT_MIN stays a
   value. (The conversion stage is the exception: its masked writes can
   carry real NAs, so it leaves {0, 0} for the lazy scan.) */
static mizu_py_stage_rc stage_raw(const Py_buffer *v, int type,
                                  mizu_slot_hdr *hdr, uint8_t *payload,
                                  uint32_t inline_max, mizu_handle *h) {
  size_t n = (size_t) v->len;
  uint8_t *dst = mizu_stage_raw(h, (uint64_t) n, type, hdr, payload,
                               inline_max);
  if (dst == NULL) return PY_STAGE_DECLINE;
  if (hdr->kind == MIZU_KIND_SHM_VEC)
    mizu_mizh_validity_set(dst - MIZU_HEADER_SIZE, 0, -1);
  memcpy(dst, v->buf, n);
  return PY_STAGE_OK;
}

// Conversion staging -------------------------------------------------------------

/* Every fixed-width numeric dtype crosses to R, converted once at stage
   time, fused into the copy that staging always is. One converter table,
   two front-ends: PEP 3118 buffer format chars (numpy) and Arrow C Data
   Interface format strings (pyarrow, polars). Identity rows are a plain
   memcpy; the rest convert straight into the reservation — no temp
   buffer (a temp pays a second full memcpy plus a large malloc precisely
   on the spill tiers, where arrays are largest). Foreign readers only —
   the gate is at the call site (stage_impl's foreign flag: a foreign
   channel peer, or a pool worker's publish to a foreign submitter):
   same-language handles keep the lossless pickle path for non-identity
   dtypes. */

/* R's missing-value sentinels are the core's MIZU_NA_* wire constants
   (the R ABI fixes the bit patterns; pymizu cannot include R headers).
   Little-endian throughout (all supported platforms are; the codec
   relies on it). */

static const cvt_row CVT_ROW_U8 = { MIZU_TYPE_RAW, CVT_COPY, 1, 1 };
static const cvt_row CVT_ROW_I8 = { MIZU_TYPE_INT, CVT_I8_INT, 1, 4 };
static const cvt_row CVT_ROW_I16 = { MIZU_TYPE_INT, CVT_I16_INT, 2, 4 };
static const cvt_row CVT_ROW_U16 = { MIZU_TYPE_INT, CVT_U16_INT, 2, 4 };
static const cvt_row CVT_ROW_I32 = { MIZU_TYPE_INT, CVT_COPY, 4, 4 };
static const cvt_row CVT_ROW_U32 = { MIZU_TYPE_REAL, CVT_U32_REAL, 4, 8 };
static const cvt_row CVT_ROW_I64 = { MIZU_TYPE_INT64, CVT_COPY, 8, 8 };
static const cvt_row CVT_ROW_U64 = { MIZU_TYPE_INT64, CVT_U64_INT64, 8, 8 };
static const cvt_row CVT_ROW_F16 = { MIZU_TYPE_REAL, CVT_F16_REAL, 2, 8 };
static const cvt_row CVT_ROW_F32 = { MIZU_TYPE_REAL, CVT_F32_REAL, 4, 8 };
static const cvt_row CVT_ROW_F64 = { MIZU_TYPE_REAL, CVT_COPY, 8, 8 };
static const cvt_row CVT_ROW_BOOL8 = { MIZU_TYPE_LGL, CVT_BOOL8_LGL, 1, 4 };
static const cvt_row CVT_ROW_C64 = { MIZU_TYPE_CPLX, CVT_C64_CPLX, 8, 16 };
static const cvt_row CVT_ROW_C128 = { MIZU_TYPE_CPLX, CVT_COPY, 16, 16 };

/* Key the table by a PEP 3118 (char, itemsize) pair — as wire_type_of
   does (numpy exports int64 as 8-byte 'l' on LP64, 'q' on Windows;
   int32 as 4-byte 'l' on Windows). Byte-order prefixes: '=' and '<' are
   accepted (all supported platforms are little-endian, and ctypes
   buffers export '<i'); '>' and '!' reject — a big-endian array must
   never be misread as native. */
static const cvt_row *cvt_for_buffer(const char *f, Py_ssize_t itemsize) {
  if (f == NULL) return itemsize == 1 ? &CVT_ROW_U8 : NULL;
  if (f[0] == '=' || f[0] == '<') f++;
  if (f[0] == '\0') return NULL;
  if (f[1] == '\0') {
    switch (f[0]) {
    case 'B': return itemsize == 1 ? &CVT_ROW_U8 : NULL;
    case 'b': return itemsize == 1 ? &CVT_ROW_I8 : NULL;
    case 'h': return itemsize == 2 ? &CVT_ROW_I16 : NULL;
    case 'H': return itemsize == 2 ? &CVT_ROW_U16 : NULL;
    case 'i': return itemsize == 4 ? &CVT_ROW_I32 : NULL;
    case 'l': return itemsize == 4 ? &CVT_ROW_I32 :
      itemsize == 8 ? &CVT_ROW_I64 : NULL;
    case 'q': return itemsize == 8 ? &CVT_ROW_I64 : NULL;
    case 'I': return itemsize == 4 ? &CVT_ROW_U32 : NULL;
    case 'L': return itemsize == 4 ? &CVT_ROW_U32 :
      itemsize == 8 ? &CVT_ROW_U64 : NULL;
    case 'Q': return itemsize == 8 ? &CVT_ROW_U64 : NULL;
    case 'e': return itemsize == 2 ? &CVT_ROW_F16 : NULL;
    case 'f': return itemsize == 4 ? &CVT_ROW_F32 : NULL;
    case 'd': return itemsize == 8 ? &CVT_ROW_F64 : NULL;
    case '?': return itemsize == 1 ? &CVT_ROW_BOOL8 : NULL;
    }
    return NULL;
  }
  if (f[0] == 'Z' && f[2] == '\0') {
    if (f[1] == 'f') return itemsize == 8 ? &CVT_ROW_C64 : NULL;
    if (f[1] == 'd') return itemsize == 16 ? &CVT_ROW_C128 : NULL;
  }
  return NULL;
}

const cvt_row *mizu_py_cvt_for_buffer(const char *f, Py_ssize_t itemsize) {
  return cvt_for_buffer(f, itemsize);
}

PyDoc_STRVAR(buffer_type_probe_doc,
"_buffer_type_probe(format, itemsize) -> (wire, cvt_wire, cvt, w_in, w_out)\n\n\
Test-only: expose the identity verdict and its single conversion-table row.");

static PyObject *pymizu_buffer_type_probe(PyObject *Py_UNUSED(module),
                                          PyObject *args) {
  const char *f;
  Py_ssize_t itemsize;
  if (!PyArg_ParseTuple(args, "zn:_buffer_type_probe", &f, &itemsize))
    return NULL;
  const cvt_row *row = cvt_for_buffer(f, itemsize);
  return Py_BuildValue("(iiiii)", mizu_py_wire_type_of_row(row),
                       row != NULL ? row->wire : 0,
                       row != NULL ? row->cvt : -1,
                       row != NULL ? row->w_in : 0,
                       row != NULL ? row->w_out : 0);
}

/* The conversion warnings, raised after the write half completes (never
   mid-write: under warnings-as-errors a raise must not leave a claimed
   reservation half-written — the write finishes, the warning raises, and
   the core rolls the unpublished reservation back). */
int mizu_py_cvt_warn(const cvt_warn *warn, uint32_t peer_lang) {
  if (warn->n_range != 0 &&
      PyErr_WarnFormat(PyExc_RuntimeWarning, 1,
                       "pymizu: %llu uint64 value(s) beyond 2^63 - 1 "
                       "convert to NA",
                       (unsigned long long) warn->n_range) < 0)
    return 1;
  if (peer_lang != MIZU_LANG_R) return 0;
  if (warn->n_intmin != 0 &&
      PyErr_WarnFormat(PyExc_RuntimeWarning, 1,
                       "pymizu: %llu int32 value(s) of -2147483648 read as "
                       "NA_integer_ in R",
                       (unsigned long long) warn->n_intmin) < 0)
    return 1;
  if (warn->n_int64 != 0 &&
      PyErr_WarnFormat(PyExc_RuntimeWarning, 1,
                       "pymizu: %llu int64 value(s) of -9223372036854775808 "
                       "read as NA_integer64_ in R",
                       (unsigned long long) warn->n_int64) < 0)
    return 1;
  return 0;
}

/* The conversion stage: reserve n_out bytes on the raw tiers, then one
   fused convert straight into the destination. valid != NULL runs the
   masked variant (Arrow nulls); off is the element offset (the bit
   offset into the validity bitmap and, for CVT_BIT_LGL, the data).
   Returns 0 staged, 1 error (a warning raised as an error), -1
   reservation failure (fall to pickle). */
static mizu_py_stage_rc stage_convert(const uint8_t *src, size_t nelts,
                                      const cvt_row *row, const uint8_t *valid,
                                      uint64_t off, mizu_slot_hdr *hdr,
                                      uint8_t *payload, uint32_t inline_max,
                                      mizu_handle *h, uint32_t peer_lang) {
  if (row->w_out != 0 && nelts > SIZE_MAX / row->w_out) {
    PyErr_SetString(PyExc_OverflowError,
                    "pymizu: converted payload size overflow");
    return PY_STAGE_RAISED;
  }
  uint8_t *dst = mizu_stage_raw(h, (uint64_t) (nelts * row->w_out),
                               row->wire, hdr, payload, inline_max);
  if (dst == NULL) return PY_STAGE_DECLINE;
  cvt_warn warn = { 0, 0, 0 };
  mizu_cvt_convert(dst, src, valid, off, nelts, row, &warn);
  return mizu_py_cvt_warn(&warn, peer_lang) ? PY_STAGE_RAISED : PY_STAGE_OK;
}

// Fast-path codec --------------------------------------------------------------

/* The compact codec: the hot subset (bool, int, float, str, bytes, None,
   and list/tuple/dict trees of those, capped per container) framed as a
   tiny binary stream — the analogue of R's compact codec. Anything outside
   the subset falls back to pickle, the same discipline as R's codec
   rejecting ALTREP. Streams carry a magic first byte so readers dispatch
   on it; the first-byte namespace is shared (pickle protocol 4 is 0x80,
   R's codec is 'R', R native streams 'B'/'X'/'A') and owned by the
   vendored mizu_ext.h (MIZU_PYMIZU_CODEC_MAGIC is this codec's 'P').
   Integers are int64, little-endian; all supported platforms are
   little-endian. Container tags in element position are the format's one
   evolution: a nested stream from a new build fails loud on an old build
   (a container tag where a scalar was expected is its corrupt-slot error),
   never a silent misread. */
#define PYMIZU_CODEC_CAP 64       /* container element cap: staging stays bounded */
/* Recursion bound on the writer and reader, container nesting only. Past
   it the writer falls back to pickle and the reader errors (a valid
   stream never approaches it). A cyclic graph never reaches it: the
   alias guard below declines at the first revisit. */
#define PYMIZU_CODEC_MAXDEPTH 500
/* The writer's alias guard. Nothing is memoized, so a container written
   once per reference would arrive as independent copies (and an aliased
   tree's stream would grow superlinearly in its live objects): the walk
   instead declines to pickle, whose memo keeps the sharing, on the second
   sight of a container. Only a container with more than one reference can
   be aliased, so the set holds those alone — a freshly built tree's inner
   containers never touch it. A shared tuple of scalars is exempt: a value
   through and through, it is written per occurrence like the scalars
   themselves (a constant tuple in a comprehension is one object across
   every row). The reader needs no guard: a stream is a tree. */
#define PYMIZU_CODEC_SEEN_INLINE 16
MIZU_STATIC_ASSERT(PYMIZU_CODEC_SEEN_INLINE > 0 &&
                   (PYMIZU_CODEC_SEEN_INLINE &
                    (PYMIZU_CODEC_SEEN_INLINE - 1)) == 0,
                   "codec seen-table capacity must be a nonzero power of two");

enum {
  PYMIZU_TAG_BOOL = 'b', PYMIZU_TAG_INT = 'i', PYMIZU_TAG_FLOAT = 'f',
  PYMIZU_TAG_STR = 's', PYMIZU_TAG_BYTES = 'y',
  PYMIZU_TAG_LIST = 'l', PYMIZU_TAG_TUPLE = 't', PYMIZU_TAG_DICT = 'd',
  PYMIZU_TAG_NONE = 'n',      /* None inside frames/containers */
  PYMIZU_TAG_TASK = 'k',      /* the (fn, args, kwargs) task frame */
  PYMIZU_TAG_BUFFER = 'Y',    /* a buffer-protocol leaf, inline bytes */
  PYMIZU_TAG_BUFREF = 'r',    /* a buffer leaf by reference (SHM_VEC name) */
  PYMIZU_TAG_FRAMEREF = 'F',  /* a Frame by reference (a MIZL region name;
                                 aux 0 names a region already in shm) */
  PYMIZU_TAG_NUMPY = 'a',     /* a numpy scalar / 0-d array: wire type,
                                 form (0 scalar, 1 array), element bytes */
  PYMIZU_TAG_MAPRES = 'm',    /* a map runner result: form, the hist pairs,
                                 typed or pickled batch leaves */
  PYMIZU_TAG_TENSOR = 'T',    /* a tensor leaf: one MIZT layout, inline */
  PYMIZU_TAG_TENSORREF = 'R', /* a tensor leaf by identifier: the sender's
                                 home, then a MIZT region's name or
                                 name[i,j] */
  PYMIZU_TAG_REGION = 'S',    /* ahead of a stream's own tag: its shared
                                 region by name. No bytes behind the name
                                 means entry 0 holds the rest */
  PYMIZU_TAG_ENTRY = 'N'      /* a leaf: the shared region's next entry */
};

/* Exact-type checks throughout: a subclass (IntEnum, a str subclass) keeps
   its semantics on the pickle path. */
static int codec_tag_of(PyObject *o) {
  if (PyBool_Check(o)) return PYMIZU_TAG_BOOL;
  if (PyLong_CheckExact(o)) return PYMIZU_TAG_INT;
  if (PyFloat_CheckExact(o)) return PYMIZU_TAG_FLOAT;
  if (PyUnicode_CheckExact(o)) return PYMIZU_TAG_STR;
  if (PyBytes_CheckExact(o)) return PYMIZU_TAG_BYTES;
  return 0;
}

/* Scalar size pass, 0 ok / -1 reject (not a codec scalar, an int past
   int64, a lone-surrogate str). Never sets an error. */
static int codec_scalar_size(PyObject *o, uint64_t *sz) {
  if (o == Py_None) {
    *sz += 1;
    return 0;
  }
  switch (codec_tag_of(o)) {
  case PYMIZU_TAG_BOOL: *sz += 2; return 0;
  case PYMIZU_TAG_INT: {
    long long v;
    if (mizu_py_long_as_long_long(o, &v) < 0) {
      PyErr_Clear();   /* OverflowError: an exotic int rides pickle */
      return -1;
    }
    *sz += 9;
    return 0;
  }
  case PYMIZU_TAG_FLOAT: *sz += 9; return 0;
  case PYMIZU_TAG_STR: {
    Py_ssize_t n;
    if (PyUnicode_AsUTF8AndSize(o, &n) == NULL) {
      PyErr_Clear();   /* lone surrogates ride pickle */
      return -1;
    }
    *sz += 5 + (uint64_t) n;
    return 0;
  }
  case PYMIZU_TAG_BYTES:
    *sz += 5 + (uint64_t) PyBytes_GET_SIZE(o);
    return 0;
  }
  return -1;
}

static void codec_put32(uint8_t **p, uint32_t v) {
  (*p)[0] = (uint8_t) v;
  (*p)[1] = (uint8_t) (v >> 8);
  (*p)[2] = (uint8_t) (v >> 16);
  (*p)[3] = (uint8_t) (v >> 24);
  *p += 4;
}

static void codec_put64(uint8_t **p, uint64_t v) {
  for (int i = 0; i < 8; i++) (*p)[i] = (uint8_t) (v >> (8 * i));
  *p += 8;
}

#define PYMIZU_CODEC_SCALAR_HEADER_LEN ((uint32_t) 2)
#define PYMIZU_CODEC_SCALAR_BOOL_LEN \
  (PYMIZU_CODEC_SCALAR_HEADER_LEN + (uint32_t) sizeof(uint8_t))
#define PYMIZU_CODEC_SCALAR_I64_LEN \
  (PYMIZU_CODEC_SCALAR_HEADER_LEN + (uint32_t) sizeof(uint64_t))
#define PYMIZU_IX_LGL_LEN ((uint32_t) (1 + sizeof(uint8_t)))
#define PYMIZU_IX_CPLX_LEN ((uint32_t) (1 + 2 * sizeof(double)))
#define PYMIZU_IX_BOOL_LEN (PYMIZU_IX_HEADER_SIZE + PYMIZU_IX_LGL_LEN)
#define PYMIZU_IX_I64_LEN (PYMIZU_IX_HEADER_SIZE + MIZU_IX_TAG8_SIZE)
#define PYMIZU_IX_COMPLEX_LEN (PYMIZU_IX_HEADER_SIZE + PYMIZU_IX_CPLX_LEN)

static int codec_write_fits(const uint8_t *p, const uint8_t *end,
                            uint64_t n) {
  return p <= end && n <= (uint64_t) (end - p);
}

static int codec_put_scalar(uint8_t **p, const uint8_t *end, PyObject *o) {
  if (o == Py_None) {
    if (!codec_write_fits(*p, end, 1)) return -1;
    *(*p)++ = PYMIZU_TAG_NONE;
    return 0;
  }
  switch (codec_tag_of(o)) {
  case PYMIZU_TAG_BOOL:
    if (!codec_write_fits(*p, end, 2)) return -1;
    *(*p)++ = PYMIZU_TAG_BOOL;
    *(*p)++ = (uint8_t) (o == Py_True);
    return 0;
  case PYMIZU_TAG_INT: {
    long long v;
    if (mizu_py_long_as_long_long(o, &v) < 0) {
      PyErr_Clear();
      return -1;
    }
    if (!codec_write_fits(*p, end, 9)) return -1;
    *(*p)++ = PYMIZU_TAG_INT;
    codec_put64(p, (uint64_t) v);
    return 0;
  }
  case PYMIZU_TAG_FLOAT: {
    if (!codec_write_fits(*p, end, 9)) return -1;
    *(*p)++ = PYMIZU_TAG_FLOAT;
    double d = PyFloat_AS_DOUBLE(o);
    uint64_t u;
    memcpy(&u, &d, 8);
    codec_put64(p, u);
    return 0;
  }
  case PYMIZU_TAG_STR: {
    Py_ssize_t n;
    const char *s = PyUnicode_AsUTF8AndSize(o, &n);
    if (s == NULL) {
      PyErr_Clear();
      return -1;
    }
    if (!codec_write_fits(*p, end, 5 + (uint64_t) n)) return -1;
    *(*p)++ = PYMIZU_TAG_STR;
    codec_put32(p, (uint32_t) n);
    memcpy(*p, s, (size_t) n);
    *p += n;
    return 0;
  }
  case PYMIZU_TAG_BYTES: {
    Py_ssize_t n = PyBytes_GET_SIZE(o);
    if (!codec_write_fits(*p, end, 5 + (uint64_t) n)) return -1;
    *(*p)++ = PYMIZU_TAG_BYTES;
    codec_put32(p, (uint32_t) n);
    memcpy(*p, PyBytes_AS_STRING(o), (size_t) n);
    *p += n;
    return 0;
  }
  }
  return -1;
}

// The fused size/write walk (stage_codec's) ------------------------------------

/* Reserve n stream bytes: the write cursor while it fits the inline
   budget, NULL past it — the walk flips to count-only and the spill path
   re-walks write-only into the reservation (mizu's bounded.c discipline:
   one pass for payloads that fit, an exact total for the spill
   allocation). *sz accumulates the total either way. */
static uint8_t *codec_emit(uint8_t **pp, const uint8_t *end, uint64_t *sz,
                           uint64_t n) {
  uint8_t *p = *pp;
  *sz += n;
  if (p == NULL) return NULL;
  if ((uint64_t) (end - p) < n) {
    *pp = NULL;
    return NULL;
  }
  *pp = p + n;
  return p;
}

/* The fused leaf walk, validating as it writes: 0 ok, -1 decline (not in
   the subset, an int past int64, a lone-surrogate str) with the error
   cleared at the decline point. */
static int codec_walk_scalar(PyObject *o, uint8_t **pp, const uint8_t *end,
                             uint64_t *sz) {
#ifdef MIZU_TEST_HOOKS
  if (pymizu_test_codec_walk_decline()) return -1;
#endif
  if (o == Py_None) {
    uint8_t *p = codec_emit(pp, end, sz, 1);
    if (p != NULL) p[0] = PYMIZU_TAG_NONE;
    return 0;
  }
  switch (codec_tag_of(o)) {
  case PYMIZU_TAG_BOOL: {
    uint8_t *p = codec_emit(pp, end, sz, 2);
    if (p != NULL) {
      p[0] = PYMIZU_TAG_BOOL;
      p[1] = (uint8_t) (o == Py_True);
    }
    return 0;
  }
  case PYMIZU_TAG_INT: {
    long long v;
    if (mizu_py_long_as_long_long(o, &v) < 0) {
      PyErr_Clear();
      return -1;
    }
    uint8_t *p = codec_emit(pp, end, sz, 9);
    if (p != NULL) {
      p[0] = PYMIZU_TAG_INT;
      p++;
      codec_put64(&p, (uint64_t) v);
    }
    return 0;
  }
  case PYMIZU_TAG_FLOAT: {
    uint8_t *p = codec_emit(pp, end, sz, 9);
    if (p != NULL) {
      p[0] = PYMIZU_TAG_FLOAT;
      p++;
      double d = PyFloat_AS_DOUBLE(o);
      uint64_t u;
      memcpy(&u, &d, 8);
      codec_put64(&p, u);
    }
    return 0;
  }
  case PYMIZU_TAG_STR: {
    Py_ssize_t n;
    const char *s = PyUnicode_AsUTF8AndSize(o, &n);
    if (s == NULL) {
      PyErr_Clear();
      return -1;
    }
    if ((uint64_t) n > UINT32_MAX) return -1;   /* the u32 length's range */
    uint8_t *p = codec_emit(pp, end, sz, 5 + (uint64_t) n);
    if (p != NULL) {
      p[0] = PYMIZU_TAG_STR;
      p++;
      codec_put32(&p, (uint32_t) n);
      memcpy(p, s, (size_t) n);
    }
    return 0;
  }
  case PYMIZU_TAG_BYTES: {
    Py_ssize_t n = PyBytes_GET_SIZE(o);
    if ((uint64_t) n > UINT32_MAX) return -1;
    uint8_t *p = codec_emit(pp, end, sz, 5 + (uint64_t) n);
    if (p != NULL) {
      p[0] = PYMIZU_TAG_BYTES;
      p++;
      codec_put32(&p, (uint32_t) n);
      memcpy(p, PyBytes_AS_STRING(o), (size_t) n);
    }
    return 0;
  }
  }
  return -1;
}

typedef struct {
  PyObject **tab;   /* open addressing, NULL-empty; NULL until the first add */
  size_t cap;       /* a power of two */
  size_t n;
  PyObject *inl[PYMIZU_CODEC_SEEN_INLINE];
} codec_seen;

static size_t codec_seen_slot(PyObject *o, size_t cap) {
  return (size_t) (((uint64_t) (uintptr_t) o >> 4) * 0x9E3779B97F4A7C15ull
                   >> 32) & (cap - 1);
}

/* 0 a first sight (recorded), -1 a repeat or a failed growth: a decline
   either way. Never sets an error. */
static int codec_seen_add(codec_seen *s, PyObject *o) {
  if (s->tab == NULL) {
    memset(s->inl, 0, sizeof s->inl);
    s->tab = s->inl;
    s->cap = PYMIZU_CODEC_SEEN_INLINE;
  } else if (s->n * 2 >= s->cap) {
    const size_t cap = s->cap * 2;
    PyObject **tab = PyMem_RawCalloc(cap, sizeof *tab);
    if (tab == NULL) return -1;
    for (size_t j = 0; j < s->cap; j++) {
      PyObject *e = s->tab[j];
      if (e == NULL) continue;
      size_t i = codec_seen_slot(e, cap);
      while (tab[i] != NULL) i = (i + 1) & (cap - 1);
      tab[i] = e;
    }
    if (s->tab != s->inl) PyMem_RawFree(s->tab);
    s->tab = tab;
    s->cap = cap;
  }
  size_t i = codec_seen_slot(o, s->cap);
  while (s->tab[i] != NULL) {
    if (s->tab[i] == o) return -1;
    i = (i + 1) & (s->cap - 1);
  }
  s->tab[i] = o;
  s->n++;
  return 0;
}

/* A tuple holding scalars only: the alias guard's exemption. */
static int codec_tuple_flat(PyObject *o, Py_ssize_t n) {
  for (Py_ssize_t i = 0; i < n; i++) {
    PyObject *it = PyTuple_GET_ITEM(o, i);
    if (it != Py_None && codec_tag_of(it) == 0) return 0;
  }
  return 1;
}

/* The container walk recurses into list/tuple/dict trees, validating as it
   writes; -1 for anything else (every caller tries the scalar first, which
   keeps the flat hot path at one probe). Dict keys stay scalar. A NULL
   seen skips the alias guard: the spill re-walk's, over a tree the guarded
   walk already passed. */
static int codec_walk_container(PyObject *o, uint8_t **pp,
                                const uint8_t *end, uint64_t *sz,
                                unsigned depth, codec_seen *seen) {
  if (depth >= PYMIZU_CODEC_MAXDEPTH) return -1;
  if (PyList_CheckExact(o) || PyTuple_CheckExact(o)) {
    int is_list = PyList_CheckExact(o) != 0;
    Py_ssize_t n = is_list ? PyList_GET_SIZE(o) : PyTuple_GET_SIZE(o);
    if (n > PYMIZU_CODEC_CAP) return -1;
    if (seen != NULL && Py_REFCNT(o) > 1 &&
        (is_list || !codec_tuple_flat(o, n)) && codec_seen_add(seen, o) < 0)
      return -1;
    uint8_t *p = codec_emit(pp, end, sz, 5);
    if (p != NULL) {
      p[0] = (uint8_t) (is_list ? PYMIZU_TAG_LIST : PYMIZU_TAG_TUPLE);
      p++;
      codec_put32(&p, (uint32_t) n);
    }
    for (Py_ssize_t i = 0; i < n; i++) {
      PyObject *it = is_list ? PyList_GET_ITEM(o, i) :
        PyTuple_GET_ITEM(o, i);
      if (codec_walk_scalar(it, pp, end, sz) < 0 &&
          codec_walk_container(it, pp, end, sz, depth + 1, seen) < 0)
        return -1;
    }
    return 0;
  }
  if (PyDict_CheckExact(o)) {
    const Py_ssize_t n = PyDict_Size(o);
    if (n > PYMIZU_CODEC_CAP) return -1;
    if (seen != NULL && Py_REFCNT(o) > 1 && codec_seen_add(seen, o) < 0)
      return -1;
    uint8_t *p = codec_emit(pp, end, sz, 5);
    if (p != NULL) {
      p[0] = PYMIZU_TAG_DICT;
      p++;
      codec_put32(&p, (uint32_t) n);
    }
    PyObject *k, *v;
    Py_ssize_t pos = 0;
    while (PyDict_Next(o, &pos, &k, &v)) {
      if (codec_walk_scalar(k, pp, end, sz) < 0) return -1;
      if (codec_walk_scalar(v, pp, end, sz) < 0 &&
          codec_walk_container(v, pp, end, sz, depth + 1, seen) < 0)
        return -1;
    }
    return 0;
  }
  return -1;
}

/* The codec's driver: the fused walk against the inline budget. 0 the
   stream fits (dst holds it, *sz its length), 1 it spills (*sz the exact
   total — the caller reserves and codec_stream_fill re-walks), -1 decline.
   Partial bytes on a decline are uncommitted scratch. */
static int codec_stream_write(PyObject *obj, uint8_t *dst,
                              uint32_t inline_max, uint64_t *sz) {
  *sz = 1;   /* the magic byte */
  dst[0] = MIZU_PYMIZU_CODEC_MAGIC;
  uint8_t *p = dst + 1;
  const uint8_t *end = dst + inline_max;
  codec_seen seen;
  seen.tab = NULL;
  seen.cap = seen.n = 0;
  /* container first, the common root; it declines a scalar untouched (a
     declined container fails the scalar probe too) */
  int rc = codec_walk_container(obj, &p, end, sz, 0, &seen);
  if (seen.tab != NULL && seen.tab != seen.inl) PyMem_RawFree(seen.tab);
  if (rc < 0) rc = codec_walk_scalar(obj, &p, end, sz);
  return rc < 0 ? -1 : p == NULL;
}

/* The spill fill: the same walk into a reservation of the exact total
   codec_stream_write returned. A decline or count mismatch rejects the
   unpublished reservation. */
static int codec_stream_fill(PyObject *obj, uint8_t *dst, uint64_t sz) {
  if (sz == 0) return -1;
  uint64_t n = 1;
  dst[0] = MIZU_PYMIZU_CODEC_MAGIC;
  uint8_t *p = dst + 1;
#ifdef MIZU_TEST_HOOKS
  pymizu_test_codec_fill_begin();
#endif
  int rc = codec_walk_container(obj, &p, dst + sz, &n, 0, NULL);
  if (rc < 0) rc = codec_walk_scalar(obj, &p, dst + sz, &n);
#ifdef MIZU_TEST_HOOKS
  pymizu_test_codec_fill_end(dst, &n);
#endif
  return rc < 0 || n != sz ? -1 : 0;
}

/* Try the codec; returns 0 staged, 1 error, -1 fall back to pickle. The
   inline path encodes straight into the slot payload in the one fused
   walk; past the budget the walk's exact total sizes the reservation and
   codec_stream_fill's re-walk fills it. The pickle fallback overwrites a declined walk's partial
   bytes from byte 0. */
static mizu_py_stage_rc stage_codec(PyObject *obj, mizu_slot_hdr *hdr,
                                    uint8_t *payload, uint32_t inline_max,
                                    mizu_handle *h) {
  uint64_t sz;
  int rc = codec_stream_write(obj, payload, inline_max, &sz);
  if (rc < 0) return PY_STAGE_DECLINE;
  if (rc == 0) {
    hdr->kind = MIZU_KIND_INLINE;
    hdr->len = (uint32_t) sz;
    hdr->aux = MIZU_AUX_F_KEEPERLESS;   /* a codec tree references nothing */
    return PY_STAGE_OK;
  }
  uint8_t *dst = mizu_py_stage_reserve((size_t) sz, hdr, payload, inline_max, h);
  if (dst == NULL) return PY_STAGE_RAISED;
  if (codec_stream_fill(obj, dst, sz) < 0) {
    mizu_stage_rollback(h);
    PyErr_SetString(MizuError, "pymizu: codec write mismatch");
    return PY_STAGE_RAISED;
  }
  return PY_STAGE_OK;
}

/* Exact-type scalars written directly, ahead of the REF probes, the
   buffer probe and the container-capable walks: same-language the
   codec's bool/int/float rows, a foreign peer the 'I' header + scalar
   tag — ixw_stream's byte forms through the same put helpers, worst
   case 19 bytes, always INLINE (the pymizu_ix_stage INLINE stamps; no
   conversion, so no cvt warn). Only types without the buffer protocol
   dispatch here — bytes and numpy keep the raw tiers (the wire keeps
   RAWVEC); a str past the STR1 budget still reaches the codec's spill;
   a same-language complex keeps its pickle path. 0 staged, -1 the
   general path decides (a non-scalar, an int past int64, a degenerate
   inline budget — the codec's malloc spill / the 'I' spill tiers cover
   it). Never sets an error. */
static mizu_py_stage_rc stage_scalar_fast(PyObject *obj, mizu_slot_hdr *hdr,
                                          uint8_t *payload,
                                          uint32_t inline_max, int foreign) {
  if (PyBool_Check(obj)) {
    if (foreign) {
      if (inline_max < PYMIZU_IX_BOOL_LEN) return PY_STAGE_DECLINE;
      uint8_t *p = payload + mizu_ix_put_header(payload);
      p += mizu_ix_put_lgl(p, obj == Py_True);
      hdr->len = (uint32_t) (p - payload);
    } else {
      if (inline_max < PYMIZU_CODEC_SCALAR_BOOL_LEN) return PY_STAGE_DECLINE;
      payload[0] = MIZU_PYMIZU_CODEC_MAGIC;
      payload[1] = PYMIZU_TAG_BOOL;
      payload[2] = (uint8_t) (obj == Py_True);
      hdr->len = PYMIZU_CODEC_SCALAR_BOOL_LEN;
    }
  } else if (PyLong_CheckExact(obj)) {
    long long v;
    if (mizu_py_long_as_long_long(obj, &v) < 0) {
      PyErr_Clear();   /* OverflowError: pickle / the 'I' decline decides */
      return PY_STAGE_DECLINE;
    }
    if (foreign) {
      if (inline_max < PYMIZU_IX_I64_LEN) return PY_STAGE_DECLINE;
      uint8_t *p = payload + mizu_ix_put_header(payload);
      p += mizu_ix_put_int(p, (int64_t) v);
      hdr->len = (uint32_t) (p - payload);
    } else {
      if (inline_max < PYMIZU_CODEC_SCALAR_I64_LEN) return PY_STAGE_DECLINE;
      payload[0] = MIZU_PYMIZU_CODEC_MAGIC;
      payload[1] = PYMIZU_TAG_INT;
      uint8_t *p = payload + 2;
      codec_put64(&p, (uint64_t) v);
      hdr->len = PYMIZU_CODEC_SCALAR_I64_LEN;
    }
  } else if (PyFloat_CheckExact(obj)) {
    double d = PyFloat_AS_DOUBLE(obj);
    if (foreign) {
      if (inline_max < PYMIZU_IX_I64_LEN) return PY_STAGE_DECLINE;
      uint8_t *p = payload + mizu_ix_put_header(payload);
      p += mizu_ix_put_real(p, d);
      hdr->len = (uint32_t) (p - payload);
    } else {
      if (inline_max < PYMIZU_CODEC_SCALAR_I64_LEN) return PY_STAGE_DECLINE;
      uint64_t u;
      memcpy(&u, &d, 8);
      payload[0] = MIZU_PYMIZU_CODEC_MAGIC;
      payload[1] = PYMIZU_TAG_FLOAT;
      uint8_t *p = payload + 2;
      codec_put64(&p, u);
      hdr->len = PYMIZU_CODEC_SCALAR_I64_LEN;
    }
  } else if (foreign && PyComplex_CheckExact(obj)) {
    if (inline_max < PYMIZU_IX_COMPLEX_LEN) return PY_STAGE_DECLINE;
    uint8_t *p = payload + mizu_ix_put_header(payload);
    p += mizu_ix_put_cplx(p, PyComplex_RealAsDouble(obj),
                          PyComplex_ImagAsDouble(obj));
    hdr->len = (uint32_t) (p - payload);
  } else {
    return PY_STAGE_DECLINE;
  }
  hdr->kind = MIZU_KIND_INLINE;
  hdr->aux = MIZU_AUX_F_KEEPERLESS;   /* a flat scalar stream references nothing */
  return PY_STAGE_OK;
}

// Task frames ------------------------------------------------------------------

static PyObject *fn_resolve(PyObject *mod, PyObject *qual);

/* cloudpickle's public registry query, consulted only when it is already
   loaded. Parent-module registrations cover their descendants. */
static int fn_by_value_registered(PyObject *mod) {
  PyObject *mods = PyImport_GetModuleDict();
  PyObject *cp = PyDict_GetItemWithError(mods, mizu_py_str_cloudpickle);
  if (cp == NULL || cp == Py_None) {
    PyErr_Clear();
    return 0;
  }
  Py_INCREF(cp);   /* the registry call may run a module __getattr__ */
  PyObject *registry =
    PyObject_CallMethod(cp, "list_registry_pickle_by_value", NULL);
  Py_DECREF(cp);
  if (registry == NULL) {
    PyErr_Clear();
    return 0;
  }
  PyObject *name = Py_NewRef(mod);
  int rc = 0;
  for (;;) {
    rc = PySet_Contains(registry, name);
    if (rc != 0) break;
    Py_ssize_t i = PyUnicode_GetLength(name);
    if (i < 0) {
      rc = -1;
      break;
    }
    while (i > 0 && PyUnicode_ReadChar(name, i - 1) != '.') i--;
    if (i == 0) break;
    PyObject *parent = PyUnicode_Substring(name, 0, i - 1);
    Py_DECREF(name);
    if (parent == NULL) {
      rc = -1;
      name = NULL;
      break;
    }
    name = parent;
  }
  Py_XDECREF(name);
  Py_DECREF(registry);
  if (rc < 0) {
    PyErr_Clear();
    return 0;
  }
  return rc;
}

/* The by-reference gate: an exact function or builtin whose qualname is a
   plain attribute path (no '<locals>', no '<lambda>') in a module that is
   not '__main__', and whose fresh resolution is the submitted object.
   cloudpickle-registered modules always use its by-value encoding. Returns
   0 with owned references, -1 not referenceable (no error set). */
static int fn_ref_parts(PyObject *fn, PyObject **mod_out, PyObject **qual_out) {
  if (!PyFunction_CheckExact(fn) && !PyCFunction_CheckExact(fn)) return -1;
  PyObject *mod = NULL, *qual = NULL;
  int mrc = mizu_py_get_optional_attr(fn, mizu_py_str_module, &mod);
  int qrc = mizu_py_get_optional_attr(fn, mizu_py_str_qualname, &qual);
  if (mrc <= 0 || qrc <= 0) {
    Py_XDECREF(mod);
    Py_XDECREF(qual);
    PyErr_Clear();   /* an absent attr or a probe error declines alike */
    return -1;
  }
  /* the fetches cannot fail on the exact types: the getsets always supply
     both (the type's own name is __module__'s fallback, and __qualname__
     rejects deletion and non-string assignment) — a failure would be a
     CPython change, not user input; decline */
  int ok = PyUnicode_CheckExact(mod) && PyUnicode_CheckExact(qual);
  if (ok) {
    const char *m = PyUnicode_AsUTF8(mod);
    const char *q = PyUnicode_AsUTF8(qual);
    ok = m != NULL && q != NULL && strcmp(m, "__main__") != 0 &&
         strchr(q, '<') == NULL;
    if (m == NULL || q == NULL) PyErr_Clear();
  }
  if (ok && fn_by_value_registered(mod)) ok = 0;
  if (ok) {
    PyObject *resolved = fn_resolve(mod, qual);
    if (resolved == NULL) {
      PyErr_Clear();
      ok = 0;
    } else {
      ok = resolved == fn;
      Py_DECREF(resolved);
    }
  }
  if (!ok) {
    Py_DECREF(mod);
    Py_DECREF(qual);
    return -1;
  }
  *mod_out = mod;
  *qual_out = qual;
  return 0;
}

#define PYMIZU_TF_LEAVES_SEED 4
/* A container's levels of nesting, its own included. */
#define PYMIZU_FRAME_LEVELS 4

typedef enum {
  PYMIZU_FN_REF = 0,
  PYMIZU_FN_PICKLED = 1
} mizu_py_fn_kind;

/* The numpy row's form byte: 1 a 0-d ndarray, 0 a scalar (numpy scalars
   and exotic 0-d exporters alike). The buffer probe's cached ndarray
   type serves the check — one pointer compare, no import. */
static int np0_form(PyObject *obj) {
  buffer_types_probe();
  return mizu_np_ndarray != NULL &&
         PyObject_TypeCheck(obj, mizu_np_ndarray) != 0;
}

/* A temporal numpy scalar exports its bytes as uint8: the byte view is not
   the value. */
static int buf_is_temporal(PyObject *obj, const Py_buffer *v) {
  return v->format != NULL && v->format[0] == 'B' &&
    mizu_py_np_temporal(obj) != 0;
}

static void np0_put(uint8_t **p, PyObject *obj, const Py_buffer *v, int type) {
  *(*p)++ = PYMIZU_TAG_NUMPY;
  *(*p)++ = (uint8_t) type;
  *(*p)++ = (uint8_t) np0_form(obj);
  memcpy(*p, v->buf, (size_t) v->len);
  *p += v->len;
}

enum {
  PYMIZU_BUFREF_HDR = 11,
  PYMIZU_BUFFER_HDR = 10,
  PYMIZU_NUMPY_HDR = 3,
  PYMIZU_FRAMEREF_HDR = 10,
  PYMIZU_TENSORREF_HDR = 3,
  PYMIZU_REGION_HDR = 3   /* the magic, the tag and the name length */
};

typedef enum {
  FRAME_LEAF_BUFFER,   /* the open view, held from the size pass on */
  FRAME_LEAF_NUMPY,    /* a numpy scalar or 0-d array: its open view */
  FRAME_LEAF_TENSOR,   /* a tensor's bytes */
  FRAME_LEAF_FRAME,    /* a Frame's columns */
  FRAME_LEAF_RELAY,    /* a live view's identifier */
  FRAME_LEAF_NAMED     /* a region-backed Frame's region name */
} frame_leaf_kind;

typedef struct {
  frame_leaf_kind kind;
  PyObject *obj;       /* owned: the write pass takes the plan's leaf only
                          for the object the size pass saw */
  union {              /* owned */
    Py_buffer view;
    mizu_py_tensor_src *src;
    mizu_py_tensor_ref *ref;
    mizu_py_frame_node *node;   /* NULL until the shared verdict opens it */
  } u;
} frame_leaf;

typedef enum {
  FRAME_FORM_INLINE,   /* every leaf's bytes ride the stream */
  FRAME_FORM_SOLO,     /* one leaf has its own region, named by a BUFREF or
                          FRAMEREF leaf */
  FRAME_FORM_SHARED    /* the region leaves are the entries of one
                          list-layout region */
} frame_form;

typedef struct {
  uint64_t sz;
  uint32_t inline_max;
  uint32_t caps;          /* the reader's capability word */
  int churn;              /* snapshot at stage start: the passes agree */
  int task;               /* a task frame, else a container */
  codec_seen *seen;       /* a container's alias guard; NULL for a task */
  frame_form form;
  Py_ssize_t solo;        /* FRAME_FORM_SOLO: the leaf */
  Py_ssize_t nentries;    /* FRAME_FORM_SHARED: the region leaves */
  int body_entry;         /* FRAME_FORM_SHARED: entry 0 holds the stream */
  size_t slack;           /* by-name budget the write did not spend */
  Py_ssize_t nnamed;      /* by-name leaves: the stage pins their objects */
  int raised;             /* a leaf's own exception is set: an error, not
                             a decline */
  mizu_py_fn_kind fn_kind;
  PyObject *fn_mod;       /* PYMIZU_FN_REF (owned) */
  PyObject *fn_qual;      /* PYMIZU_FN_REF (owned) */
  PyObject *fn_pickled;   /* PYMIZU_FN_PICKLED (owned) */
  frame_leaf *leaves;     /* every leaf but the scalars, in leaf order */
  Py_ssize_t nleaves;
  Py_ssize_t leaf_next;   /* the write pass's cursor */
  Py_ssize_t leaves_cap;
  frame_leaf sleaves[PYMIZU_TF_LEAVES_SEED];   /* the common small task
                                                  stays malloc-free */
} frame_plan;

static void frame_plan_init(frame_plan *fp, uint32_t inline_max,
                            uint32_t caps, mizu_handle *h) {
  memset(fp, 0, sizeof(*fp));
  fp->leaves = fp->sleaves;
  fp->leaves_cap = PYMIZU_TF_LEAVES_SEED;
  fp->inline_max = inline_max;
  fp->caps = caps;
  fp->churn = mizu_handle_churn(h);
}

/* A tensor export's exception that no pickle fallback may swallow. */
static int tensor_raise_is_fatal(void) {
  return !PyErr_ExceptionMatches(PyExc_Exception) ||
    PyErr_ExceptionMatches(PyExc_MemoryError);
}

static void frame_src_free(mizu_py_tensor_src *src) {
  mizu_py_tensor_src_clear(src);
  PyMem_Free(src);
}

static void frame_plan_clear(frame_plan *fp) {
  Py_XDECREF(fp->fn_mod);
  Py_XDECREF(fp->fn_qual);
  Py_XDECREF(fp->fn_pickled);
  for (Py_ssize_t i = 0; i < fp->nleaves; i++) {
    frame_leaf *leaf = &fp->leaves[i];
    switch (leaf->kind) {
    case FRAME_LEAF_BUFFER:
    case FRAME_LEAF_NUMPY:
      PyBuffer_Release(&leaf->u.view);
      break;
    case FRAME_LEAF_TENSOR:
      frame_src_free(leaf->u.src);
      break;
    case FRAME_LEAF_FRAME:
      pymizu_frame_node_close(leaf->u.node);
      break;
    case FRAME_LEAF_RELAY:
      PyMem_Free(leaf->u.ref);
      break;
    case FRAME_LEAF_NAMED:
      break;
    }
    Py_DECREF(leaf->obj);
  }
  if (fp->leaves != fp->sleaves) PyMem_Free(fp->leaves);
}

/* The caller fills the payload: frame_plan_clear releases it by kind. */
static frame_leaf *frame_leaf_add(frame_plan *fp, PyObject *obj,
                                  frame_leaf_kind kind) {
  if (fp->nleaves == fp->leaves_cap) {
    const Py_ssize_t cap = fp->leaves_cap * 2;
    const int seeded = fp->leaves == fp->sleaves;
    frame_leaf *grown = PyMem_Realloc(seeded ? NULL : fp->leaves,
                                      (size_t) cap * sizeof *grown);
    if (grown == NULL) return NULL;
    if (seeded) memcpy(grown, fp->sleaves, sizeof fp->sleaves);
    fp->leaves = grown;
    fp->leaves_cap = cap;
  }
  frame_leaf *leaf = &fp->leaves[fp->nleaves++];
  leaf->kind = kind;
  leaf->obj = Py_NewRef(obj);
  return leaf;
}

/* Takes over src, NULL a failed allocation. 0 ok, -1 reject. */
static int frame_tensor_fresh(frame_plan *fp, PyObject *o,
                              mizu_py_tensor_src *src) {
  if (src == NULL) return -1;
  frame_leaf *leaf = src->total <= (SIZE_MAX >> 9) ?
    frame_leaf_add(fp, o, FRAME_LEAF_TENSOR) : NULL;
  if (leaf == NULL) {
    frame_src_free(src);
    return -1;
  }
  leaf->u.src = src;
  return 0;
}

/* Tensor leaf, size pass: an exact _TensorView or torch.Tensor, and any
   buffer over a live view's exact bytes. A live view's bytes go by
   identifier and join no region. One that does not export (requires_grad, a
   device, a dtype outside the table) leaves the whole tuple to pickle.
   1 planned, 0 not a tensor leaf, -1 reject. */
static int frame_tensor_size(PyObject *o, frame_plan *fp) {
  mizu_py_tensor_src src;
  mizu_py_tensor_ref ref;
  switch (mizu_py_tensor_classify(
    o, PY_TENSOR_VIEW | PY_TENSOR_TORCH | PY_TENSOR_BUFFER, fp->caps, &src,
    &ref)) {
  case PY_TENSOR_KIND_NONE:
    return 0;
  case PY_TENSOR_KIND_DECLINED:
    return -1;
  case PY_TENSOR_KIND_RAISED:
    if (tensor_raise_is_fatal())
      fp->raised = 1;
    else
      PyErr_Clear();
    return -1;
  case PY_TENSOR_KIND_VALUE:
    return frame_tensor_fresh(fp, o, mizu_py_tensor_src_own(&src)) < 0 ? -1 : 1;
  case PY_TENSOR_KIND_REF:
    break;
  }
  mizu_py_tensor_src_clear(&src);
  mizu_py_tensor_ref *held = PyMem_Malloc(sizeof *held);
  frame_leaf *leaf = held != NULL ?
    frame_leaf_add(fp, o, FRAME_LEAF_RELAY) : NULL;
  if (leaf == NULL) {
    PyMem_Free(held);
    return -1;
  }
  *held = ref;
  leaf->u.ref = held;
  fp->nnamed++;
  fp->sz += PYMIZU_TENSORREF_HDR + (uint64_t) ref.len;
  return 1;
}

/* Buffer leaf, size pass: the same gate as stage_raw (wire_type_of), and
   the same subclass rejection — a MaskedArray argument keeps its mask, and
   an exact bytearray its type, on the plain-tuple pickle fallback. The open
   view is carried into the write pass (one buffer negotiation per leaf, and
   the write reads the very bytes this pass counted — the buffer protocol
   permits a different buffer per GetBuffer call). A task takes any buffer
   as an array; a container keeps every other type through pickle.
   0 ok, -1 reject. */
static int frame_buf_size(PyObject *o, frame_plan *fp) {
  if (!PyObject_CheckBuffer(o) || PyByteArray_CheckExact(o) ||
      buffer_subclass_reject(o))
    return -1;
  const int array = Py_TYPE(o) == mizu_np_ndarray;
  if (!fp->task && !array) return -1;
  Py_buffer v;
  if (PyObject_GetBuffer(o, &v, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
    PyErr_Clear();
    return -1;
  }
  const int type = fp->task || v.ndim == 1 ? wire_type_of(&v) : 0;
  if (type == 0 && array && (fp->caps & MIZU_CAP_MIZT) != 0) {
    /* an exact array the raw tier declines is a tensor leaf with the
       numpy home */
    mizu_py_tensor_src *src = PyMem_Malloc(sizeof *src);
    if (src != NULL && mizu_py_tensor_src_buffer(&v, src) == 0) {
      mizu_py_tensor_src_adopt(src, &v);
      return frame_tensor_fresh(fp, o, src);
    }
    PyMem_Free(src);
  }
  /* a failed add is a decline, not the task's error: the pickle fallback
     restages */
  const int np0 = v.ndim == 0;
  frame_leaf *leaf = type == 0 || buf_is_temporal(o, &v) ||
      (size_t) v.len > (SIZE_MAX >> 9) ? NULL :
    frame_leaf_add(fp, o, np0 ? FRAME_LEAF_NUMPY : FRAME_LEAF_BUFFER);
  if (leaf == NULL) {
    PyBuffer_Release(&v);
    return -1;
  }
  leaf->u.view = v;
  if (np0) fp->sz += PYMIZU_NUMPY_HDR + (uint64_t) v.len;
  return 0;
}

/* The region a Frame leaf crosses by name: a region-backed Frame's own
   (the top-level REF rule), NULL for a copy-backed one. A pure function of
   the object, so the size and write passes agree. */
static mizu_shm *frame_named_shm(PyObject *o) {
  PyObject *flo = mizu_py_frame_loan_borrowed(o);
  mizu_shm *shm = flo != NULL ? mizu_py_loan_shm(flo) : NULL;
  return shm != NULL && shm->name_len > 0 &&
    shm->name_len < MIZU_NAME_MAX ? shm : NULL;
}

/* Frame leaf, size pass: a region-backed Frame that is its region's root
   goes by name and joins no region. Any other has no inline form, so the
   verdict settles it. 0 ok, -1 reject. */
static int frame_ref_size(PyObject *o, frame_plan *fp) {
  const mizu_shm *named = frame_named_shm(o);
  if (named != NULL) {
    if (frame_leaf_add(fp, o, FRAME_LEAF_NAMED) == NULL) return -1;
    fp->nnamed++;
    fp->sz += PYMIZU_FRAMEREF_HDR + (uint64_t) named->name_len;
    return 0;
  }
  frame_leaf *leaf = frame_leaf_add(fp, o, FRAME_LEAF_FRAME);
  if (leaf == NULL) return -1;
  leaf->u.node = NULL;
  return 0;
}

static int frame_flat_size(PyObject *o, frame_plan *fp) {
  if (codec_scalar_size(o, &fp->sz) == 0) return 0;
  if (Py_TYPE(o) == &MizuFrameType) return frame_ref_size(o, fp);
  /* a tensor's export runs Python code, which may drop o's last reference */
  Py_INCREF(o);
  int rc = frame_tensor_size(o, fp);
  rc = rc != 0 ? (rc < 0 ? -1 : 0) : frame_buf_size(o, fp);
  Py_DECREF(o);
  return rc;
}

/* The wire tag of an exact list, tuple or dict; 0 for a leaf. */
static inline int frame_container_tag(PyObject *o) {
  return PyList_CheckExact(o) ? PYMIZU_TAG_LIST :
    PyDict_CheckExact(o) ? PYMIZU_TAG_DICT :
    PyTuple_CheckExact(o) ? PYMIZU_TAG_TUPLE : 0;
}

static int frame_node_size(PyObject *o, frame_plan *fp, unsigned levels);

/* A container of nodes, by its tag. A leaf's export runs Python code, so
   the container is held and its size checked again at every step. Forced
   inline: every submit sizes its own args and kwargs here. */
static inline Py_ALWAYS_INLINE int frame_entries_size(
    PyObject *o, frame_plan *fp, unsigned levels, int tag) {
  const int is_dict = tag == PYMIZU_TAG_DICT;
  const int is_list = tag == PYMIZU_TAG_LIST;
  const Py_ssize_t n = is_dict ? PyDict_GET_SIZE(o) : Py_SIZE(o);
  if (levels == 0 || n > PYMIZU_CODEC_CAP) return -1;
  if (fp->seen != NULL && Py_REFCNT(o) > 1 &&
      (is_list || is_dict || !codec_tuple_flat(o, n)) &&
      codec_seen_add(fp->seen, o) < 0)
    return -1;
  fp->sz += 5;
  if (n == 0) return 0;
  int rc = 0;
  Py_INCREF(o);
  if (is_dict) {
    PyObject *k, *v;
    Py_ssize_t pos = 0;
    while (rc == 0 && PyDict_Next(o, &pos, &k, &v)) {
      if ((fp->task && !PyUnicode_CheckExact(k)) ||
          codec_scalar_size(k, &fp->sz) < 0 ||
          frame_node_size(v, fp, levels - 1) < 0 || PyDict_GET_SIZE(o) != n)
        rc = -1;
    }
  } else {
    for (Py_ssize_t i = 0; rc == 0 && i < n; i++)
      if (frame_node_size(is_list ? PyList_GET_ITEM(o, i) :
                          PyTuple_GET_ITEM(o, i), fp, levels - 1) < 0 ||
          Py_SIZE(o) != n)
        rc = -1;
  }
  Py_DECREF(o);
  return rc;
}

/* A leaf, or a container of nodes up to levels deep. */
static int frame_node_size(PyObject *o, frame_plan *fp, unsigned levels) {
  const int tag = frame_container_tag(o);
  return tag == 0 ? frame_flat_size(o, fp) :
    frame_entries_size(o, fp, levels, tag);
}

/* The verdict, once every leaf is seen. The stage holds one checkout, so a
   leaf past the zc gate either has it alone or shares one region with every
   other fresh leaf, and with the stream when that does not fit the slot. The
   solo form keeps its region re-sendable by name; an array in a shared
   region is a tensor entry and arrives writable, as a container's always
   does. 0 ok, -1 reject. */
static int frame_settle(frame_plan *fp) {
  const uint64_t gate = (uint64_t) mizu_py_zc_gate(fp->inline_max);
  uint64_t in_line = 0, last_cost = 0;
  Py_ssize_t nbig = 0, nframes = 0, last = 0;
  for (Py_ssize_t i = 0; i < fp->nleaves; i++) {
    const frame_leaf *leaf = &fp->leaves[i];
    uint64_t cost = 0, span = 0;
    switch (leaf->kind) {
    case FRAME_LEAF_BUFFER:
      span = (uint64_t) leaf->u.view.len;
      cost = PYMIZU_BUFFER_HDR + span;
      break;
    case FRAME_LEAF_TENSOR:
      span = (uint64_t) leaf->u.src->span;
      cost = 1 + (uint64_t) leaf->u.src->total;
      break;
    case FRAME_LEAF_FRAME:
      span = frame_data_size(((MizuFrame *) leaf->obj)->fc);
      nframes++;
      break;
    case FRAME_LEAF_NUMPY:
    case FRAME_LEAF_RELAY:
    case FRAME_LEAF_NAMED:
      continue;
    }
    in_line += cost;
    if (span >= gate) {
      nbig++;
      last = i;
      last_cost = cost;
    }
  }
  if (fp->churn || nbig == 0) {
    fp->sz += in_line;
    return nframes == 0 ? 0 : -1;
  }
  const frame_leaf_kind kind = fp->leaves[last].kind;
  if (nbig == 1 && ((kind == FRAME_LEAF_BUFFER && fp->task && nframes == 0) ||
                    (kind == FRAME_LEAF_FRAME && nframes == 1))) {
    const uint64_t sz = fp->sz + in_line - last_cost + MIZU_NAME_MAX +
      (kind == FRAME_LEAF_BUFFER ? PYMIZU_BUFREF_HDR : PYMIZU_FRAMEREF_HDR);
    if (sz <= (uint64_t) fp->inline_max) {
      fp->form = FRAME_FORM_SOLO;
      fp->solo = last;
      fp->sz = sz;
      return 0;
    }
  }
  if ((fp->caps & MIZU_CAP_MIZT) == 0 ||
      fp->inline_max < PYMIZU_REGION_HDR + MIZU_NAME_MAX)
    return -1;
  fp->form = FRAME_FORM_SHARED;
  for (Py_ssize_t i = 0; i < fp->nleaves; i++) {
    frame_leaf *leaf = &fp->leaves[i];
    if (leaf->kind == FRAME_LEAF_BUFFER) {
      if ((uint64_t) leaf->u.view.len < gate) {
        fp->sz += PYMIZU_BUFFER_HDR + (uint64_t) leaf->u.view.len;
        continue;
      }
      if (Py_TYPE(leaf->obj) != mizu_np_ndarray) return -1;
      mizu_py_tensor_src *src = PyMem_Malloc(sizeof *src);
      if (src == NULL || mizu_py_tensor_src_buffer(&leaf->u.view, src) != 0) {
        PyMem_Free(src);
        return -1;
      }
      mizu_py_tensor_src_adopt(src, &leaf->u.view);
      leaf->kind = FRAME_LEAF_TENSOR;
      leaf->u.src = src;
    } else if (leaf->kind == FRAME_LEAF_FRAME) {
      leaf->u.node = pymizu_frame_node_open(leaf->obj, fp->caps);
      if (leaf->u.node == NULL) return -1;
    } else if (leaf->kind != FRAME_LEAF_TENSOR) {
      continue;
    }
    fp->nentries++;
    fp->sz += 1;
  }
  fp->body_entry = PYMIZU_REGION_HDR + MIZU_NAME_MAX + (fp->sz - 1) >
    (uint64_t) fp->inline_max;
  return 0;
}

/* The word whose reader decodes a task frame: the pool's worker identity
   once a worker has joined, this build's until then (a pool runs one
   build). */
static uint32_t frame_reader_caps(mizu_handle *h) {
  if (mizu_handle_kind(h) == MIZU_HTYPE_POOL) {
    const uint64_t word = mizu_pool_worker_ident((mizu_pool *) h);
    if (word != 0) return MIZU_IDENT_CAPS(word);
  }
  return MIZU_PY_CAPS;
}

/* The size pass: validate everything, decide fn's encoding, count the
   bytes, settle the form. 0 ok, -1 reject (fall back to pickle, never an
   error), 1 error (an unpicklable fn — the whole-tuple pickle failure
   surfaced at submit). A failure leaves the plan cleared. */
static int frame_size(PyObject *frame, frame_plan *fp, uint32_t inline_max,
                      mizu_handle *h) {
  frame_plan_init(fp, inline_max, frame_reader_caps(h), h);
  fp->task = 1;
  fp->sz = 2;   /* magic + task tag */
  PyObject *fn = PyTuple_GET_ITEM(frame, TASKFRAME_FN);
  PyObject *args = PyTuple_GET_ITEM(frame, TASKFRAME_ARGS);
  PyObject *kwargs = PyTuple_GET_ITEM(frame, TASKFRAME_KWARGS);
  if (!PyTuple_CheckExact(args) || !PyDict_CheckExact(kwargs)) return -1;
  if (fn_ref_parts(fn, &fp->fn_mod, &fp->fn_qual) == 0) {
    fp->fn_kind = PYMIZU_FN_REF;
    fp->sz += 1;
    codec_scalar_size(fp->fn_mod, &fp->sz);    /* validated UTF-8 already */
    codec_scalar_size(fp->fn_qual, &fp->sz);
  } else {
    fp->fn_kind = PYMIZU_FN_PICKLED;
    fp->fn_pickled = pickle_dumps(fn);
    if (fp->fn_pickled == NULL) return 1;
    fp->sz += 6 + (uint64_t) PyBytes_GET_SIZE(fp->fn_pickled);
  }
  if (frame_entries_size(args, fp, 2, PYMIZU_TAG_TUPLE) == 0 &&
      frame_entries_size(kwargs, fp, 2, PYMIZU_TAG_DICT) == 0 &&
      frame_settle(fp) == 0)
    return 0;
  const int raised = fp->raised;
  frame_plan_clear(fp);
  return raised ? 1 : -1;
}

/* The solo leaf, write pass: its own region in the stage's one checkout,
   retained ZC (the producer loan releases at the consumer-done point; the
   region recycles when the cross-process refcount hits zero). -1 abandons
   the stage: the caller rolls it back and pickles. */
static int frame_bufref_write(uint8_t **p, const uint8_t *end,
                              const Py_buffer *v, frame_plan *fp,
                              mizu_handle *h) {
  const int type = wire_type_of(v);
  const size_t n = (size_t) v->len;
  if (!codec_write_fits(*p, end, PYMIZU_BUFREF_HDR + MIZU_NAME_MAX))
    return -1;
  mizu_shm *shm;
  if (mizu_stage_spill_get_zc(h, MIZU_HEADER_SIZE + n, &shm) != MIZU_OK)
    return -1;
  uint8_t *base = (uint8_t *) shm->addr;
  mizu_py_mizh_write_staged(base, type,
                            (int64_t) (n / mizu_type_elt_size(type)));
  /* a Python buffer carries no NAs: known-NA-free (stage_raw's stamp) */
  mizu_mizh_validity_set(base, 0, -1);
  memcpy(base + MIZU_HEADER_SIZE, v->buf, n);
  mizu_stage_retain_zc(h, shm);
  fp->slack += MIZU_NAME_MAX - (size_t) shm->name_len;
  *(*p)++ = PYMIZU_TAG_BUFREF;
  *(*p)++ = (uint8_t) type;
  codec_put64(p, (uint64_t) n);
  *(*p)++ = (uint8_t) shm->name_len;
  memcpy(*p, shm->name, shm->name_len);
  *p += shm->name_len;
  return 0;
}

static int frame_buf_write(uint8_t **p, const uint8_t *end,
                           const Py_buffer *v) {
  const size_t n = (size_t) v->len;
  if (!codec_write_fits(*p, end, PYMIZU_BUFFER_HDR + (uint64_t) n)) return -1;
  *(*p)++ = PYMIZU_TAG_BUFFER;
  *(*p)++ = (uint8_t) wire_type_of(v);
  codec_put64(p, (uint64_t) n);
  memcpy(*p, v->buf, n);
  *p += n;
  return 0;
}

static int frame_np0_write(uint8_t **p, const uint8_t *end, PyObject *o,
                           const Py_buffer *v) {
  if (!codec_write_fits(*p, end, PYMIZU_NUMPY_HDR + (uint64_t) v->len))
    return -1;
  np0_put(p, o, v, wire_type_of(v));
  return 0;
}

static void frameref_put(uint8_t **p, uint64_t aux, const void *name,
                         uint32_t name_len) {
  *(*p)++ = PYMIZU_TAG_FRAMEREF;
  codec_put64(p, aux);
  *(*p)++ = (uint8_t) name_len;
  memcpy(*p, name, name_len);
  *p += name_len;
}

/* The solo Frame: the slot path's own MIZL stage does everything. The leaf
   carries the region's SHM_VEC aux verbatim: the decode's tree wrap
   cross-check rides it. */
static int frame_solo_write(uint8_t **p, const uint8_t *end, PyObject *o,
                            frame_plan *fp, mizu_handle *h) {
  if (!codec_write_fits(*p, end, PYMIZU_FRAMEREF_HDR + MIZU_NAME_MAX))
    return -1;
  mizu_slot_hdr lhdr;
  uint8_t lname[MIZU_NAME_MAX];
  if (pymizu_frame_stage_mizl(o, &lhdr, lname, fp->inline_max, h,
                              fp->caps) != 0)
    return -1;
  fp->slack += MIZU_NAME_MAX - (size_t) lhdr.len;
  frameref_put(p, lhdr.aux, lname, lhdr.len);
  return 0;
}

/* A root Frame by name: the REF emit's mark (the identifier escapes by
   reference), aux 0 the REF read's wrap — no cross-check, no checkout. */
static int frame_named_write(uint8_t **p, const uint8_t *end, PyObject *o) {
  mizu_shm *named = frame_named_shm(o);
  if (named == NULL ||
      !codec_write_fits(*p, end,
                        PYMIZU_FRAMEREF_HDR + (uint64_t) named->name_len))
    return -1;
  atomic_fetch_or_explicit(mizu_zc_flags_(mizu_shm_addr(named)),
                           MIZU_ZC_FLAG_REFHELD, memory_order_acq_rel);
  frameref_put(p, 0, named->name, (uint32_t) named->name_len);
  return 0;
}

static int frame_relay_write(uint8_t **p, const uint8_t *end,
                             const mizu_py_tensor_ref *ref) {
  if (!codec_write_fits(*p, end, PYMIZU_TENSORREF_HDR + (uint64_t) ref->len))
    return -1;
  atomic_fetch_or_explicit(mizu_zc_flags_(mizu_shm_addr(ref->shm)),
                           MIZU_ZC_FLAG_REFHELD, memory_order_acq_rel);
  *(*p)++ = PYMIZU_TAG_TENSORREF;
  *(*p)++ = ref->home;
  *(*p)++ = ref->len;
  memcpy(*p, ref->id, ref->len);
  *p += ref->len;
  return 0;
}

static size_t region_align(size_t n) {
  return (n + 63) & ~(size_t) 63;
}

static size_t frame_entry_size(const frame_leaf *leaf) {
  switch (leaf->kind) {
  case FRAME_LEAF_TENSOR: return leaf->u.src->total;
  case FRAME_LEAF_FRAME: return pymizu_frame_node_size(leaf->u.node);
  default: return 0;
  }
}

static void region_entry_put(uint8_t *base, size_t i, size_t off, size_t size,
                             int32_t type, int64_t length) {
  const int64_t span[2] = { (int64_t) off, (int64_t) size };
  const int32_t tag[2] = { type, 0 };
  uint8_t *e = base + MIZU_MIZL_ENTRY_OFF(i);
  memcpy(e + MIZU_MIZL_DATA_OFFSET_OFF, span, sizeof span);
  memcpy(e + MIZU_MIZL_SEXPTYPE_OFF, tag, sizeof tag);
  memcpy(e + MIZU_MIZL_LENGTH_OFF, &length, 8);
}

/* The shared region in the stage's one checkout, retained: a flat list
   layout whose entries are the stream when it goes there (raw bytes, left
   for the caller to fill at *body) and then the region leaves in leaf order:
   a tensor's MIZT layout, or a Frame's own complete list-layout node. NULL
   on a decline. */
static mizu_shm *frame_region_write(const frame_plan *fp, mizu_handle *h,
                                    uint8_t **body) {
  const size_t body_size = fp->body_entry ? (size_t) fp->sz - 1 : 0;
  const size_t n = (size_t) fp->nentries + (size_t) (fp->body_entry != 0);
  size_t total = region_align(MIZU_MIZL_ENTRY_OFF(n));
  if (body_size > (SIZE_MAX >> 9)) return NULL;
  total += region_align(body_size);
  for (Py_ssize_t i = 0; i < fp->nleaves; i++) {
    const size_t size = frame_entry_size(&fp->leaves[i]);
    if (size > (SIZE_MAX >> 9) || total > (SIZE_MAX >> 1)) return NULL;
    total += region_align(size);
  }
  mizu_shm *shm = NULL;
  if (mizu_stage_spill_get_zc(h, total, &shm) != MIZU_OK) return NULL;
  uint8_t *base = (uint8_t *) shm->addr;
  size_t at = 0, cur = region_align(MIZU_MIZL_ENTRY_OFF(n));
  if (fp->body_entry) {
    region_entry_put(base, at++, cur, body_size, MIZU_TYPE_RAW,
                     (int64_t) body_size);
    *body = base + cur;
    cur += region_align(body_size);
  }
  for (Py_ssize_t i = 0; i < fp->nleaves; i++) {
    const frame_leaf *leaf = &fp->leaves[i];
    const size_t size = frame_entry_size(leaf);
    if (leaf->kind == FRAME_LEAF_TENSOR) {
      const mizu_py_tensor_src *src = leaf->u.src;
      uint8_t *data = (uint8_t *) mizu_mizt_write(base + cur, &src->desc);
      if (data == NULL) return NULL;
      mizu_py_tensor_src_fill(data, src);
      region_entry_put(base, at++, cur, size, MIZU_TYPE_TENSOR, src->numel);
    } else if (leaf->kind == FRAME_LEAF_FRAME) {
      if (pymizu_frame_node_write(leaf->u.node, base + cur) != 0) return NULL;
      region_entry_put(base, at++, cur, size, MIZU_TYPE_VEC,
                       ((MizuFrame *) leaf->obj)->fc->ncols);
    }
    cur += region_align(size);
  }
  PYMIZU_ASSERT(at == n && cur == total);
#ifdef MIZU_TEST_HOOKS
  if (pymizu_test_alloc_fail("region-write")) {
    PyErr_Clear();
    return NULL;
  }
#endif
  const uint32_t magic = MIZU_MAGIC_LIST;
  const int32_t n32 = (int32_t) n;
  const int64_t attrs[2] = { (int64_t) cur, 0 };
  memcpy(base, &magic, 4);
  memcpy(base + MIZU_MIZL_COUNT_OFF, &n32, 4);
  memcpy(base + MIZU_MIZL_ATTRS_OFF, attrs, sizeof attrs);
  return mizu_stage_retain_zc(h, shm) == MIZU_OK ? shm : NULL;
}

static int frame_tensor_write(uint8_t **p, const uint8_t *end,
                              const mizu_py_tensor_src *src) {
  if (!codec_write_fits(*p, end, 1 + (uint64_t) src->total)) return -1;
  *(*p)++ = PYMIZU_TAG_TENSOR;
  uint8_t *data = mizu_mizt_write(*p, &src->desc);
  if (data == NULL) return -1;
  mizu_py_tensor_src_fill(data, src);
  *p += src->total;
  return 0;
}

static int frame_entry_write(uint8_t **p, const uint8_t *end) {
  if (!codec_write_fits(*p, end, 1)) return -1;
  *(*p)++ = PYMIZU_TAG_ENTRY;
  return 0;
}

static int frame_flat_write(uint8_t **p, const uint8_t *end, PyObject *o,
                            frame_plan *fp, mizu_handle *h) {
  if (o == Py_None || codec_tag_of(o) != 0)
    return codec_put_scalar(p, end, o);
  /* the plan is the size pass's: a container mutated since has no record */
  if (fp->leaf_next >= fp->nleaves) return -1;
  const Py_ssize_t at = fp->leaf_next++;
  const frame_leaf *leaf = &fp->leaves[at];
  if (leaf->obj != o) return -1;
  const int solo = fp->form == FRAME_FORM_SOLO && at == fp->solo;
  const int shared = fp->form == FRAME_FORM_SHARED;
  switch (leaf->kind) {
  case FRAME_LEAF_BUFFER:
    return solo ? frame_bufref_write(p, end, &leaf->u.view, fp, h) :
      frame_buf_write(p, end, &leaf->u.view);
  case FRAME_LEAF_NUMPY:
    return frame_np0_write(p, end, o, &leaf->u.view);
  case FRAME_LEAF_TENSOR:
    return shared ? frame_entry_write(p, end) :
      frame_tensor_write(p, end, leaf->u.src);
  case FRAME_LEAF_FRAME:
    return shared ? frame_entry_write(p, end) :
      frame_solo_write(p, end, o, fp, h);
  case FRAME_LEAF_RELAY:
    return frame_relay_write(p, end, leaf->u.ref);
  case FRAME_LEAF_NAMED:
    return frame_named_write(p, end, o);
  }
  return -1;
}

static int frame_node_write(uint8_t **p, const uint8_t *end, PyObject *o,
                            frame_plan *fp, mizu_handle *h, unsigned levels);

static inline Py_ALWAYS_INLINE int frame_entries_write(
    uint8_t **p, const uint8_t *end, PyObject *o, frame_plan *fp,
    mizu_handle *h, unsigned levels, int tag) {
  if (levels == 0 || !codec_write_fits(*p, end, 5)) return -1;
  const int is_dict = tag == PYMIZU_TAG_DICT;
  const Py_ssize_t n = is_dict ? PyDict_GET_SIZE(o) : Py_SIZE(o);
  *(*p)++ = (uint8_t) tag;
  codec_put32(p, (uint32_t) n);
  if (n == 0) return 0;
  if (is_dict) {
    PyObject *k, *v;
    Py_ssize_t pos = 0;
    while (PyDict_Next(o, &pos, &k, &v)) {
      if (codec_put_scalar(p, end, k) < 0 ||
          frame_node_write(p, end, v, fp, h, levels - 1) < 0)
        return -1;
    }
    return 0;
  }
  for (Py_ssize_t i = 0; i < n; i++)
    if (frame_node_write(p, end, tag == PYMIZU_TAG_LIST ?
                         PyList_GET_ITEM(o, i) : PyTuple_GET_ITEM(o, i), fp,
                         h, levels - 1) < 0)
      return -1;
  return 0;
}

static int frame_node_write(uint8_t **p, const uint8_t *end, PyObject *o,
                            frame_plan *fp, mizu_handle *h,
                            unsigned levels) {
  const int tag = frame_container_tag(o);
  return tag == 0 ? frame_flat_write(p, end, o, fp, h) :
    frame_entries_write(p, end, o, fp, h, levels, tag);
}

/* The stream behind the magic byte: pure byte emission but for a solo
   leaf's region. */
static int frame_body_write(PyObject *obj, frame_plan *fp, mizu_handle *h,
                            uint8_t *buf, const uint8_t *end, size_t *used) {
  uint8_t *p = buf;
  if (!fp->task) {
    if (frame_node_write(&p, end, obj, fp, h, PYMIZU_FRAME_LEVELS) < 0)
      return -1;
    *used = (size_t) (p - buf);
    return 0;
  }
  if (!codec_write_fits(p, end, 2)) return -1;
  *p++ = PYMIZU_TAG_TASK;
  *p++ = (uint8_t) fp->fn_kind;
  if (fp->fn_kind == PYMIZU_FN_REF) {
    if (codec_put_scalar(&p, end, fp->fn_mod) < 0 ||
        codec_put_scalar(&p, end, fp->fn_qual) < 0)
      return -1;
  } else if (codec_put_scalar(&p, end, fp->fn_pickled) < 0) {
    return -1;
  }
  PyObject *args = PyTuple_GET_ITEM(obj, TASKFRAME_ARGS);
  PyObject *kwargs = PyTuple_GET_ITEM(obj, TASKFRAME_KWARGS);
  PYMIZU_ASSERT(PyTuple_CheckExact(args) && PyDict_CheckExact(kwargs));
  if (frame_entries_write(&p, end, args, fp, h, 2, PYMIZU_TAG_TUPLE) < 0 ||
      frame_entries_write(&p, end, kwargs, fp, h, 2, PYMIZU_TAG_DICT) < 0)
    return -1;
  *used = (size_t) (p - buf);
  return 0;
}

/* What the by-name leaves' counts ride until consumer-done: the leaf objects
   themselves, since a container can lose them after the send. New
   reference. */
static PyObject *frame_pins(const frame_plan *fp) {
  PyObject *pins = PyTuple_New(fp->nnamed);
  if (pins == NULL) return NULL;
  Py_ssize_t at = 0;
  for (Py_ssize_t i = 0; i < fp->nleaves; i++) {
    const frame_leaf *leaf = &fp->leaves[i];
    if (leaf->kind == FRAME_LEAF_RELAY || leaf->kind == FRAME_LEAF_NAMED)
      PyTuple_SET_ITEM(pins, at++, Py_NewRef(leaf->obj));
  }
  PYMIZU_ASSERT(at == fp->nnamed);
  return pins;
}

/* Write a settled plan and clear it. 0 staged, 1 error, -1 fall back to
   pickle with the stage rolled back. */
static mizu_py_stage_rc frame_stage(PyObject *obj, frame_plan *fp,
                                    mizu_slot_hdr *hdr, uint8_t *payload,
                                    mizu_handle *h) {
  const uint32_t inline_max = fp->inline_max;
  const size_t body = (size_t) fp->sz - 1;
  mizu_py_stage_rc rc = PY_STAGE_DECLINE;
  PyObject *pins = NULL;
  uint8_t *dst = payload + 1;
  size_t head = 1;
  int spilled = 0;
  if (fp->nnamed != 0 && (pins = frame_pins(fp)) == NULL) {
    rc = PY_STAGE_RAISED;
    goto out;
  }
  if (fp->form == FRAME_FORM_SHARED) {
    const mizu_shm *shm = frame_region_write(fp, h, &dst);
    if (shm == NULL) goto out;
    payload[0] = MIZU_PYMIZU_CODEC_MAGIC;
    payload[1] = PYMIZU_TAG_REGION;
    payload[2] = (uint8_t) shm->name_len;
    memcpy(payload + PYMIZU_REGION_HDR, shm->name, (size_t) shm->name_len);
    head = PYMIZU_REGION_HDR + (size_t) shm->name_len;
    if (!fp->body_entry) dst = payload + head;
  } else {
    spilled = fp->sz > (uint64_t) inline_max;
    PYMIZU_ASSERT(!(fp->form == FRAME_FORM_SOLO && spilled));
    if (spilled) {
      dst = mizu_py_stage_reserve((size_t) fp->sz, hdr, payload, inline_max,
                                  h);
      if (dst == NULL) {
        rc = PY_STAGE_RAISED;
        goto out;
      }
      dst++;
    }
    dst[-1] = MIZU_PYMIZU_CODEC_MAGIC;
  }
  {
    size_t used = 0;
    if (frame_body_write(obj, fp, h, dst, dst + body, &used) != 0) goto out;
#ifdef MIZU_TEST_HOOKS
    pymizu_test_short_rewrite(&used);
#endif
    if (used != body - fp->slack || fp->leaf_next != fp->nleaves) {
      /* a count disagreement leaves a truncated or stale stream: abandon,
         never publish */
      PyErr_Format(MizuError, "pymizu: %s write mismatch",
                   fp->task ? "task frame" : "container");
      rc = PY_STAGE_RAISED;
      goto out;
    }
    if (!fp->body_entry) head += used;
  }
  rc = PY_STAGE_OK;
  if (!spilled) {
    hdr->kind = MIZU_KIND_INLINE;
    hdr->len = (uint32_t) head;
    /* keeperless even with a checkout: its zc loan rides the consumer-done
       release, not the keeper-drop reap. A pin is a retain-table entry: no
       claim */
    hdr->aux = pins != NULL ? 0 : MIZU_AUX_F_KEEPERLESS;
  }
  if (pins != NULL) {
    /* the reader's counted add lands before consumer-done, so no region
       recycles under a name in flight */
    mizu_stage_pin(h, (void *) Py_NewRef(pins));
  }
out:
  if (rc != PY_STAGE_OK) mizu_stage_rollback(h);
  Py_XDECREF(pins);
  frame_plan_clear(fp);
  return rc;
}

/* Try the frame codec; returns 0 staged, 1 error, -1 fall back to
   pickle. */
static mizu_py_stage_rc stage_task_frame(PyObject *frame, mizu_slot_hdr *hdr,
                                         uint8_t *payload,
                                         uint32_t inline_max, mizu_handle *h) {
  frame_plan fp;
  const int rc = frame_size(frame, &fp, inline_max, h);
  return rc != 0 ? (mizu_py_stage_rc) rc :
    frame_stage(frame, &fp, hdr, payload, h);
}

/* 1 when an exact torch.Tensor sits in o within the grammar's levels and
   element cap. A shared container is scanned once: the size pass declines
   it. */
static int container_has_tensor(PyObject *o, codec_seen *seen,
                                unsigned levels) {
  const int is_list = PyList_CheckExact(o) != 0;
  const int is_dict = PyDict_CheckExact(o) != 0;
  if (!is_list && !is_dict && !PyTuple_CheckExact(o))
    return mizu_py_torch_exact(o);
  const Py_ssize_t n = is_dict ? PyDict_Size(o) : Py_SIZE(o);
  if (levels == 0 || n > PYMIZU_CODEC_CAP ||
      (Py_REFCNT(o) > 1 && codec_seen_add(seen, o) < 0))
    return 0;
  if (is_dict) {
    PyObject *k, *v;
    Py_ssize_t pos = 0;
    while (PyDict_Next(o, &pos, &k, &v))
      if (container_has_tensor(v, seen, levels - 1)) return 1;
    return 0;
  }
  for (Py_ssize_t i = 0; i < n; i++)
    if (container_has_tensor(is_list ? PyList_GET_ITEM(o, i) :
                             PyTuple_GET_ITEM(o, i), seen, levels - 1))
      return 1;
  return 0;
}

static void codec_seen_clear(codec_seen *seen) {
  if (seen->tab != seen->inl) PyMem_RawFree(seen->tab);
  seen->tab = NULL;
  seen->cap = seen->n = 0;
}

/* A list, tuple or dict that holds an exact torch.Tensor, as a frame of
   leaves; any other container keeps the codec and pickle. 0 staged, 1 error,
   -1 fall back. */
static mizu_py_stage_rc stage_container(PyObject *obj, mizu_slot_hdr *hdr,
                                        uint8_t *payload,
                                        uint32_t inline_max, mizu_handle *h,
                                        uint32_t caps) {
  if ((!PyTuple_CheckExact(obj) && !PyList_CheckExact(obj) &&
       !PyDict_CheckExact(obj)) ||
      !mizu_py_torch_present() || (caps & MIZU_CAP_MIZT) == 0)
    return PY_STAGE_DECLINE;
  codec_seen seen;
  seen.tab = NULL;
  seen.cap = seen.n = 0;
  const int holds = container_has_tensor(obj, &seen, PYMIZU_FRAME_LEVELS);
  codec_seen_clear(&seen);
  if (!holds) return PY_STAGE_DECLINE;
  frame_plan fp;
  frame_plan_init(&fp, inline_max, caps, h);
  fp.sz = 1;   /* the magic byte */
  fp.seen = &seen;
  const int sized = frame_node_size(obj, &fp, PYMIZU_FRAME_LEVELS) == 0 &&
    frame_settle(&fp) == 0;
  codec_seen_clear(&seen);
  if (sized) return frame_stage(obj, &fp, hdr, payload, h);
  const int raised = fp.raised;
  frame_plan_clear(&fp);
  return raised ? PY_STAGE_RAISED : PY_STAGE_DECLINE;
}

// Map results ----------------------------------------------------------------

/* The map runner's publish codec (the 'P' 'm' tag): a map runner returns
   (hist, vals) — hist the list of (lo, hi) batch ranges, vals the
   parallel list of per-batch value lists (None on the template path) —
   and the blob / streaming chunk tasks return one bare batch list. Each
   batch is one leaf:
     kind 0 typed:   type np shape m(u32) count(u64), count * m elements
     kind 1 pickled: len(u64), a protocol-4 pickle of the batch list
   Element 0 decides a leaf's class; every other element must match it by
   type pointer (a tuple/list element additionally by length and per-item
   type pointer). np 0 rebuilds Python scalars, np 1 the wire type's
   canonical numpy scalar (the numpy row's discipline). A batch is small
   (the morsel geometry), so a leaf never splits: any mismatch, an int
   past int64, an empty batch, a bool, a str, None, an array, or a numpy
   scalar whose buffer format has no wire type sends the whole batch to
   the pickled leaf. An old build's reader errors loudly on the tag, the
   numpy row's discipline — pools are homogeneous builds by requirement. */

typedef enum {
  MAPRES_TYPED = 0,
  MAPRES_PICKLED = 1
} mapres_kind;

typedef enum {
  MAPRES_PY = 0,
  MAPRES_NP = 1
} mapres_np;

typedef enum {
  MAPRES_SCALAR = 0,
  MAPRES_TUPLE = 1,
  MAPRES_LIST = 2
} mapres_shape;

typedef struct {
  mapres_kind kind;
  int type;          /* the wire type (MAPRES_TYPED) */
  mapres_np np;
  mapres_shape shape;
  uint32_t m;        /* items per element (MAPRES_TUPLE / MAPRES_LIST) */
  PyObject *pickled; /* MAPRES_PICKLED (owned) */
} mapres_leaf;

/* The leaf class off one representative item. 0 typed, -1 pickled.
   Never sets an error. */
static int mapres_item_class(PyObject *it, int *type, mapres_np *np) {
  if (PyFloat_CheckExact(it)) {
    *type = MIZU_TYPE_REAL;
    *np = MAPRES_PY;
    return 0;
  }
  if (PyLong_CheckExact(it)) {
    *type = MIZU_TYPE_INT64;
    *np = MAPRES_PY;
    return 0;
  }
  if (PyComplex_CheckExact(it)) {
    *type = MIZU_TYPE_CPLX;
    *np = MAPRES_PY;
    return 0;
  }
  if (mizu_py_np_kind(it) == NP_SCALAR) {
    Py_buffer v;
    if (PyObject_GetBuffer(it, &v, PyBUF_ND | PyBUF_FORMAT) < 0) {
      PyErr_Clear();
      return -1;
    }
    int t = wire_type_of_fmt(v.format, v.itemsize);
    PyBuffer_Release(&v);
    if (t == 0) return -1;
    *type = t;
    *np = MAPRES_NP;
    return 0;
  }
  return -1;
}

/* An exact-int range check, folded into classification: an int outside
   int64 declines the leaf to the pickled form. Never sets an error. */
static int mapres_int_ok(PyObject *it) {
  long long v;
  if (mizu_py_long_as_long_long(it, &v) < 0) {
    PyErr_Clear();
    return 0;
  }
  return 1;
}

/* Classify one batch list into lp. 0 typed, -1 pickled. Never sets an
   error. */
static int mapres_classify(PyObject *batch, mapres_leaf *lp) {
  if (!PyList_CheckExact(batch)) return -1;
  Py_ssize_t n = PyList_GET_SIZE(batch);
  if (n == 0) return -1;
  PyObject *e0 = PyList_GET_ITEM(batch, 0);
  lp->shape = MAPRES_SCALAR;
  lp->m = 1;
  PyObject *rep = e0;
  PyTypeObject *tp0;
  if (PyTuple_CheckExact(e0) || PyList_CheckExact(e0)) {
    const int is_t = PyTuple_CheckExact(e0) != 0;
    Py_ssize_t m = is_t ? PyTuple_GET_SIZE(e0) : PyList_GET_SIZE(e0);
    if (m == 0) return -1;
    lp->shape = is_t ? MAPRES_TUPLE : MAPRES_LIST;
    lp->m = (uint32_t) m;
    rep = is_t ? PyTuple_GET_ITEM(e0, 0) : PyList_GET_ITEM(e0, 0);
  }
  tp0 = Py_TYPE(rep);
  if (mapres_item_class(rep, &lp->type, &lp->np) < 0) return -1;
  for (Py_ssize_t i = 0; i < n; i++) {
    PyObject *e = PyList_GET_ITEM(batch, i);
    if (lp->shape == MAPRES_SCALAR) {
      if (Py_TYPE(e) != tp0) return -1;
      if (lp->type == MIZU_TYPE_INT64 && lp->np == MAPRES_PY &&
          !mapres_int_ok(e))
        return -1;
      continue;
    }
    if (Py_TYPE(e) != Py_TYPE(e0)) return -1;
    Py_ssize_t m = lp->shape == MAPRES_TUPLE ?
      PyTuple_GET_SIZE(e) : PyList_GET_SIZE(e);
    if (m != (Py_ssize_t) lp->m) return -1;
    for (Py_ssize_t j = 0; j < m; j++) {
      PyObject *it = lp->shape == MAPRES_TUPLE ? PyTuple_GET_ITEM(e, j) :
        PyList_GET_ITEM(e, j);
      if (Py_TYPE(it) != tp0) return -1;
      if (lp->type == MIZU_TYPE_INT64 && lp->np == MAPRES_PY &&
          !mapres_int_ok(it))
        return -1;
    }
  }
  lp->kind = MAPRES_TYPED;
  lp->pickled = NULL;
  return 0;
}

static int mapres_leaf_size(PyObject *batch, const mapres_leaf *lp,
                            uint64_t *size) {
  if (lp->kind == MAPRES_PICKLED) {
    *size = 9 + (uint64_t) PyBytes_GET_SIZE(lp->pickled);
    return 0;
  }
  const uint64_t count = (uint64_t) PyList_GET_SIZE(batch);
  const uint64_t elt = mizu_type_elt_size(lp->type);
  if (count != 0 && lp->m > UINT64_MAX / count) return -1;
  const uint64_t items = count * lp->m;
  if (elt == 0 || items > (UINT64_MAX - 16) / elt) return -1;
  *size = 16 + items * elt;
  return 0;
}

/* Extract one item's wire bytes. -1 with no error set abandons the stage
   (a type/range surprise past classification — the pickle fallback
   restages clean). */
static int mapres_put_item(uint8_t **p, PyObject *it,
                           const mapres_leaf *lp) {
  switch (lp->type) {
  case MIZU_TYPE_REAL: {
    /* np.float64 subclasses float: the fast macro serves both */
    double d = PyFloat_AS_DOUBLE(it);
    memcpy(*p, &d, 8);
    *p += 8;
    return 0;
  }
  case MIZU_TYPE_CPLX: {
    /* np.complex128 subclasses complex */
    Py_complex c = PyComplex_AsCComplex(it);
    if (c.real == -1.0 && PyErr_Occurred()) {
      PyErr_Clear();
      return -1;
    }
    memcpy(*p, &c.real, 8);
    memcpy(*p + 8, &c.imag, 8);
    *p += 16;
    return 0;
  }
  default: {   /* INT64 / INT / RAW */
    PyObject *ix;
    if (lp->np == MAPRES_NP) {
      ix = PyNumber_Index(it);
      if (ix == NULL) {
        PyErr_Clear();
        return -1;
      }
    } else {
      ix = it;   /* an exact int already */
    }
    long long v;
    int rc = mizu_py_long_as_long_long(ix, &v);
    if (lp->np == MAPRES_NP) Py_DECREF(ix);
    if (rc < 0) {
      PyErr_Clear();
      return -1;
    }
    if (lp->type == MIZU_TYPE_INT64) {
      memcpy(*p, &v, 8);
      *p += 8;
    } else if (lp->type == MIZU_TYPE_INT) {
      if (v < INT32_MIN || v > INT32_MAX) return -1;
      int32_t x = (int32_t) v;
      memcpy(*p, &x, 4);
      *p += 4;
    } else {
      if (v < 0 || v > 255) return -1;
      *(*p)++ = (uint8_t) v;
    }
    return 0;
  }
  }
}

/* A later pickle or history __index__ can grow an earlier batch, so the
   whole-plan extent cannot replace this leaf's current-size check. */
static int mapres_write_leaf(uint8_t **p, const uint8_t *end,
                             PyObject *batch, const mapres_leaf *lp) {
  uint64_t size;
  if (mapres_leaf_size(batch, lp, &size) < 0 ||
      !codec_write_fits(*p, end, size))
    return -1;
  if (lp->kind == MAPRES_PICKLED) {
    *(*p)++ = MAPRES_PICKLED;
    Py_ssize_t n = PyBytes_GET_SIZE(lp->pickled);
    codec_put64(p, (uint64_t) n);
    memcpy(*p, PyBytes_AS_STRING(lp->pickled), (size_t) n);
    *p += n;
    return 0;
  }
  *(*p)++ = MAPRES_TYPED;
  *(*p)++ = (uint8_t) lp->type;
  *(*p)++ = (uint8_t) lp->np;
  *(*p)++ = (uint8_t) lp->shape;
  codec_put32(p, lp->m);
  Py_ssize_t n = PyList_GET_SIZE(batch);
  codec_put64(p, (uint64_t) n);
  for (Py_ssize_t i = 0; i < n; i++) {
    PyObject *e = PyList_GET_ITEM(batch, i);
    if (lp->shape == MAPRES_SCALAR) {
      if (mapres_put_item(p, e, lp) < 0) return -1;
      continue;
    }
    for (uint32_t j = 0; j < lp->m; j++) {
      PyObject *it = lp->shape == MAPRES_TUPLE ?
        PyTuple_GET_ITEM(e, (Py_ssize_t) j) :
        PyList_GET_ITEM(e, (Py_ssize_t) j);
      if (mapres_put_item(p, it, lp) < 0) return -1;
    }
  }
  return 0;
}

/* One hist pair's range validation (the size pass proves every pair, so
   the write pass cannot fail). 0 ok, -1 decline to pickle. */
static int mapres_hist_ok(PyObject *pair) {
  if (!PyTuple_CheckExact(pair) || PyTuple_GET_SIZE(pair) != 2) return -1;
  unsigned long long lo =
    PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(pair, 0));
  unsigned long long hi =
    PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(pair, 1));
  if ((lo == (unsigned long long) -1 ||
       hi == (unsigned long long) -1) &&
      PyErr_Occurred()) {
    PyErr_Clear();
    return -1;
  }
  return 0;
}

#define PYMIZU_MAP_STACK_PLAN_MAX 8

typedef struct {
  PyObject *a1;
  PyObject *a2;
  Py_ssize_t nb;
  Py_ssize_t nl;
  Py_ssize_t ndone;
  int has_vals;
  uint64_t sz;
  mapres_leaf *plans;
  mapres_leaf splans[PYMIZU_MAP_STACK_PLAN_MAX];
} mapres_plan;

static int mapres_size_add(mapres_plan *mp, uint64_t n) {
  if (n > UINT64_MAX - mp->sz) return -1;
  mp->sz += n;
  return 0;
}

static void mapres_plan_clear(mapres_plan *mp) {
  for (Py_ssize_t i = 0; i < mp->ndone; i++)
    if (mp->plans[i].kind == MAPRES_PICKLED)
      Py_XDECREF(mp->plans[i].pickled);
  if (mp->plans != mp->splans) PyMem_Free(mp->plans);
}

static int mapres_plan_size(PyObject *frame, int form1, mapres_plan *mp) {
  memset(mp, 0, sizeof(*mp));
  mp->plans = mp->splans;
  mp->a1 = PyTuple_GET_ITEM(frame, MAPRESULT_HIST_OR_BATCH);
  mp->a2 = PyTuple_GET_ITEM(frame, MAPRESULT_VALS);
  mp->nb = 1;
  mp->sz = 3;   /* magic, tag, form */
  if (form1) {
    if (!PyList_CheckExact(mp->a1)) return -1;
    mp->nb = PyList_GET_SIZE(mp->a1);
    mp->has_vals = mp->a2 != Py_None;
    if (mp->has_vals &&
        (!PyList_CheckExact(mp->a2) || PyList_GET_SIZE(mp->a2) != mp->nb))
      return -1;
    for (Py_ssize_t i = 0; i < mp->nb; i++)
      if (mapres_hist_ok(PyList_GET_ITEM(mp->a1, i)) < 0) return -1;
    if ((uint64_t) mp->nb > (UINT64_MAX - 5) / 16 ||
        mapres_size_add(mp, 5 + (uint64_t) mp->nb * 16) < 0)
      return -1;
  }
  mp->nl = form1 ? (mp->has_vals ? mp->nb : 0) : 1;
  if (mp->nl > (Py_ssize_t) (sizeof mp->splans / sizeof *mp->splans)) {
    mp->plans = PyMem_Malloc((size_t) mp->nl * sizeof(mapres_leaf));
    if (mp->plans == NULL) {
      PyErr_NoMemory();
      return 1;
    }
  }
  int rc = 0;
  for (Py_ssize_t i = 0; rc == 0 && i < mp->nl; i++) {
    PyObject *batch = form1 ? PyList_GET_ITEM(mp->a2, i) : mp->a1;
    uint64_t leaf_size;
    mp->ndone = i + 1;
    if (mapres_classify(batch, &mp->plans[i]) == 0) {
      if (mapres_leaf_size(batch, &mp->plans[i], &leaf_size) < 0 ||
          mapres_size_add(mp, leaf_size) < 0)
        rc = -1;
      continue;
    }
    mp->plans[i].kind = MAPRES_PICKLED;
    mp->plans[i].pickled = pickle_dumps(batch);
    if (mp->plans[i].pickled == NULL) {
      rc = 1;
    } else if (mapres_leaf_size(batch, &mp->plans[i], &leaf_size) < 0 ||
               mapres_size_add(mp, leaf_size) < 0) {
      rc = -1;
    }
  }
  return rc;
}

static int mapres_write(int form1, mapres_plan *mp, uint8_t *buf,
                        const uint8_t *end, size_t *used) {
  uint8_t *p = buf;
  if (!codec_write_fits(p, end, 3)) return -1;
  *p++ = MIZU_PYMIZU_CODEC_MAGIC;
  *p++ = PYMIZU_TAG_MAPRES;
  *p++ = (uint8_t) form1;
  if (form1) {
    if (!codec_write_fits(p, end, 5 + (uint64_t) mp->nb * 16)) return -1;
    codec_put32(&p, (uint32_t) mp->nb);
    for (Py_ssize_t i = 0; i < mp->nb; i++) {
      PyObject *pair = PyList_GET_ITEM(mp->a1, i);
      unsigned long long lo =
        PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(pair, 0));
      unsigned long long hi =
        PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(pair, 1));
      codec_put64(&p, (uint64_t) lo);
      codec_put64(&p, (uint64_t) hi);
    }
    *p++ = (uint8_t) mp->has_vals;
  }
  for (Py_ssize_t i = 0; i < mp->nl; i++)
    if (mapres_write_leaf(&p, end,
                          form1 ? PyList_GET_ITEM(mp->a2, i) : mp->a1,
                          &mp->plans[i]) < 0)
      return -1;
  *used = (size_t) (p - buf);
  return 0;
}

/* Try the map-result codec; returns 0 staged, 1 error, -1 fall back to
   pickle. The task frame's size-then-write discipline: pass 1 classifies
   every leaf and pickles the fallback ones, pass 2 emits inline or
   straight into the reservation. */
static mizu_py_stage_rc stage_map_result(PyObject *frame, int form1,
                                         mizu_slot_hdr *hdr, uint8_t *payload,
                                         uint32_t inline_max, mizu_handle *h) {
  mapres_plan mp;
  mizu_py_stage_rc rc =
    (mizu_py_stage_rc) mapres_plan_size(frame, form1, &mp);
  if (rc == PY_STAGE_OK) {
    uint8_t *buf = payload;
    const int spilled = mp.sz > (uint64_t) inline_max;
    if (spilled) {
      buf = mizu_py_stage_reserve((size_t) mp.sz, hdr, payload, inline_max, h);
      if (buf == NULL) rc = PY_STAGE_RAISED;
    }
    if (rc == PY_STAGE_OK) {
      size_t used = 0;
      int wrc = mapres_write(form1, &mp, buf, buf + mp.sz, &used);
#ifdef MIZU_TEST_HOOKS
      pymizu_test_short_rewrite(&used);
#endif
      if (wrc == 0 && used != (size_t) mp.sz) {
        mizu_stage_rollback(h);
        PyErr_SetString(MizuError, "pymizu: map result write mismatch");
        rc = PY_STAGE_RAISED;
      } else if (wrc == 0 && !spilled) {
        hdr->kind = MIZU_KIND_INLINE;
        hdr->len = (uint32_t) used;
        /* a result stream references nothing of its own */
        hdr->aux = MIZU_AUX_F_KEEPERLESS;
      } else if (wrc != 0) {
        /* a write-pass surprise: roll the reservation back so the
           caller's pickle fallback restages clean */
        mizu_stage_rollback(h);
        rc = PY_STAGE_DECLINE;
      }
    }
  }
  mapres_plan_clear(&mp);
  return rc;
}

/* An exact builtin can carry neither Arrow dunder (no instance dict, an
   immutable type): the foreign path's producer probes are provably wasted
   on it — the same exact-type discipline the codec applies. */
static int arrow_probe_skip(PyObject *obj) {
  PyTypeObject *tp = Py_TYPE(obj);
  return tp == &PyList_Type || tp == &PyTuple_Type || tp == &PyDict_Type ||
         tp == &PyUnicode_Type || tp == &PyLong_Type || tp == &PyFloat_Type ||
         tp == &PyBool_Type || tp == &PyBytes_Type || tp == &PyComplex_Type;
}

/* A 0-d buffer of an identity dtype (a numpy scalar or 0-d array): the
   codec's numpy row — magic, tag, wire type, form, the element bytes — so
   the value crosses exactly, not as the RAWVEC read's 1-D length-1
   array. Same-language only (a foreign peer's 0-d keeps the raw tier's R
   vector). -1 hands the object back to the general path. */
static mizu_py_stage_rc stage_np0(PyObject *obj, const Py_buffer *v, int type,
                                  mizu_slot_hdr *hdr, uint8_t *payload,
                                  uint32_t inline_max, mizu_handle *h) {
  size_t elt = mizu_type_elt_size(type);
  if (elt == 0 || (size_t) v->len != elt) return PY_STAGE_DECLINE;
  uint8_t row[1 + PYMIZU_NUMPY_HDR + 16];
  uint8_t *p = row;
  *p++ = MIZU_PYMIZU_CODEC_MAGIC;
  np0_put(&p, obj, v, type);
  return stage_bytes(row, (size_t) (p - row), hdr, payload, inline_max, h);
}

#define PYMIZU_BUNDLE_FORM_SELF_CONTAINED 0
#define PYMIZU_BUNDLE_IN_BAND_MAX 1024
#define PYMIZU_BUNDLE_FIXED_SIZE 18

static PyObject *bundle_export(PyObject *exports, PyObject *buf) {
  PyObject *raw = PyObject_CallMethod(buf, "raw", NULL);
  if (raw == NULL) {
    if (PyErr_ExceptionMatches(PyExc_BufferError)) {
      PyErr_Clear();
      Py_RETURN_TRUE;
    }
    return NULL;
  }
  if (!PyMemoryView_Check(raw)) {
    Py_DECREF(raw);
    PyErr_SetString(MizuError,
                    "pymizu: PickleBuffer.raw() returned a non-view");
    return NULL;
  }
  if (PyMemoryView_GET_BUFFER(raw)->len < PYMIZU_BUNDLE_IN_BAND_MAX) {
    Py_DECREF(raw);
    Py_RETURN_TRUE;
  }
  int rc = PyList_Append(exports, raw);
  Py_DECREF(raw);
  if (rc < 0) return NULL;
  Py_RETURN_FALSE;
}

static PyMethodDef bundle_export_def = {
  "pymizu_bundle_export", bundle_export, METH_O, NULL
};

static mizu_py_stage_rc stage_pickle_bundle(PyObject *obj, mizu_slot_hdr *hdr,
                                            uint8_t *payload,
                                            uint32_t inline_max, mizu_handle *h) {
  PyObject *exports = PyList_New(0);
  if (exports == NULL) return PY_STAGE_RAISED;
  PyObject *callback = PyCFunction_New(&bundle_export_def, exports);
  if (callback == NULL) {
    Py_DECREF(exports);
    return PY_STAGE_RAISED;
  }
  PyObject *stream = pickle_dumps5(obj, callback);
  Py_DECREF(callback);
  if (stream == NULL) {
    Py_DECREF(exports);
    return PY_STAGE_RAISED;
  }
  const size_t stream_n = (size_t) PyBytes_GET_SIZE(stream);
  const size_t nbuf = (size_t) PyList_GET_SIZE(exports);
  if (nbuf == 0) {
    mizu_py_stage_rc rc = stage_bytes(
      (const uint8_t *) PyBytes_AS_STRING(stream), stream_n,
      hdr, payload, inline_max, h);
    Py_DECREF(stream);
    Py_DECREF(exports);
    return rc;
  }
  size_t total = PYMIZU_BUNDLE_FIXED_SIZE;
  if (nbuf > (SIZE_MAX - total) / 8) goto overflow;
  total += nbuf * 8;
  if (stream_n > SIZE_MAX - total) goto overflow;
  total += stream_n;
  for (size_t i = 0; i < nbuf; i++) {
    PyObject *raw = PyList_GET_ITEM(exports, (Py_ssize_t) i);
    size_t n = (size_t) PyMemoryView_GET_BUFFER(raw)->len;
    if (n > SIZE_MAX - total) goto overflow;
    total += n;
  }
  const int in_line = total <= (size_t) inline_max;
  uint8_t *dst = in_line ? payload :
    mizu_py_stage_reserve(total, hdr, payload, inline_max, h);
  if (dst == NULL) goto raised;
  uint8_t *p = dst;
  *p++ = MIZU_PYMIZU_BUNDLE_MAGIC;
  *p++ = PYMIZU_BUNDLE_FORM_SELF_CONTAINED;
  codec_put64(&p, (uint64_t) stream_n);
  memcpy(p, PyBytes_AS_STRING(stream), stream_n);
  p += stream_n;
  codec_put64(&p, (uint64_t) nbuf);
  uint8_t *lengths = p;
  p += nbuf * 8;
  for (size_t i = 0; i < nbuf; i++) {
    PyObject *raw = PyList_GET_ITEM(exports, (Py_ssize_t) i);
    const Py_buffer *v = PyMemoryView_GET_BUFFER(raw);
    size_t n = (size_t) v->len;
    codec_put64(&lengths, (uint64_t) n);
    memcpy(p, v->buf, n);
    p += n;
  }
  PYMIZU_ASSERT(lengths ==
                dst + PYMIZU_BUNDLE_FIXED_SIZE + stream_n + nbuf * 8);
  PYMIZU_ASSERT(p == dst + total);
  if (in_line) {
    hdr->kind = MIZU_KIND_INLINE;
    hdr->len = (uint32_t) total;
    hdr->aux = MIZU_AUX_F_KEEPERLESS;
  }
  Py_DECREF(stream);
  Py_DECREF(exports);
  return PY_STAGE_OK;
overflow:
  PyErr_SetString(PyExc_OverflowError, "pymizu: pickle bundle size overflow");
raised:
  Py_DECREF(stream);
  Py_DECREF(exports);
  return PY_STAGE_RAISED;
}

/* A top-level tensor: by reference when it is a live view's exact bytes,
   else one copy onto the region or stream carrier. PY_STAGE_DECLINE leaves
   the object to the caller's later tiers. A same-language tensor that does
   not export keeps pickle; a foreign one raises, since no other tier can
   carry it. */
static mizu_py_stage_rc stage_tensor(PyObject *obj, unsigned accept,
                                     mizu_slot_hdr *hdr, uint8_t *payload,
                                     uint32_t inline_max, mizu_handle *h,
                                     uint32_t caps, int foreign) {
  mizu_py_tensor_src src;
  mizu_py_tensor_ref ref;
  mizu_py_stage_rc rc = PY_STAGE_DECLINE;
  switch (mizu_py_tensor_classify(obj, accept, caps, &src, &ref)) {
  case PY_TENSOR_KIND_NONE:
    return PY_STAGE_DECLINE;
  case PY_TENSOR_KIND_DECLINED:
    if (!foreign) return PY_STAGE_DECLINE;
    mizu_py_decline_value(src.why);
    return PY_STAGE_RAISED;
  case PY_TENSOR_KIND_RAISED:
    if (foreign || tensor_raise_is_fatal()) return PY_STAGE_RAISED;
    PyErr_Clear();
    return PY_STAGE_DECLINE;
  case PY_TENSOR_KIND_REF:
    rc = mizu_py_tensor_stage_ref(&ref, obj, hdr, payload, inline_max, h);
    /* a buffer has its own by-value tiers */
    if (rc != PY_STAGE_DECLINE || src.has_view) break;
    /* fall through */
  case PY_TENSOR_KIND_VALUE:
    rc = mizu_py_tensor_stage(&src, hdr, payload, inline_max, h, caps);
    break;
  }
  mizu_py_tensor_src_clear(&src);
  return rc;
}

/* The layout tiers, then the 'I' writer. Every walk of the value shares its
   tensors, so each exports once however many tiers it takes. */
static mizu_py_stage_rc stage_interchange(PyObject *obj, mizu_slot_hdr *hdr,
                                          uint8_t *payload,
                                          uint32_t inline_max, mizu_handle *h,
                                          uint32_t peer_caps) {
  mizu_py_tensor_walk tensors;
  mizu_py_tensor_walk_init(&tensors);
  mizu_py_stage_rc rc = pymizu_stage_layout(obj, hdr, payload, inline_max, h,
                                            peer_caps, &tensors);
  if (rc == PY_STAGE_DECLINE)
    rc = pymizu_ix_stage(obj, hdr, payload, inline_max, h, peer_caps,
                         &tensors);
  mizu_py_tensor_walk_clear(&tensors);
  return rc;
}

static mizu_py_stage_rc stage_impl(PyObject *obj, mizu_slot_hdr *hdr,
                                   uint8_t *payload, uint32_t inline_max,
                                   mizu_handle *h, uint32_t peer_lang,
                                   uint32_t peer_caps) {
  /* the reader-language policy (DESIGN.md's): same-language handles keep
     the private path ('P' codec, pickle, identity raw tiers); a foreign
     peer gets the interchange order — the conversion pass and the Arrow
     front-ends live on the foreign path only, and a decline there
     raises (DeclinedError) instead of falling to pickle */
  const int foreign = peer_lang != 0 && peer_lang != MIZU_LANG_PYTHON;
  /* the real capability word: same-language and 0 (a pool worker, whose
     ctx carries none, or a channel not yet ready) means this build */
  const uint32_t caps = foreign || peer_caps != 0 ? peer_caps : MIZU_PY_CAPS;
  if (obj == Py_None) {
    hdr->kind = MIZU_KIND_NIL;
    hdr->len = 0;
    hdr->aux = 0;
    return 0;
  }
  if (PyUnicode_CheckExact(obj)) {
    /* STR1, the mirror of R's length-1 string tier: UTF-8 bytes in the
       payload, aux the cetype mark (Python str has no encoding of its own;
       UTF-8 is the canonical crossing). Inline-budget gate, matching mizu's
       cap. Exact-type check: a str subclass keeps its pickle semantics. */
    Py_ssize_t n;
    const char *s = PyUnicode_AsUTF8AndSize(obj, &n);
    if (s == NULL)
      PyErr_Clear();   /* lone surrogates fall through to codec/pickle */
    else if (n <= (Py_ssize_t) inline_max) {
      memcpy(payload, s, (size_t) n);
      hdr->kind = MIZU_KIND_STR1;
      hdr->len = (uint32_t) n;
      hdr->aux = MIZU_CE_UTF8;
      return 0;
    }
  }
  if (stage_scalar_fast(obj, hdr, payload, inline_max, foreign) == 0)
    return 0;
  if (Py_TYPE(obj) == &MizuShmStrViewType) {
    /* a region-backed string view re-sent whole: its region name (REF,
       zero payload bytes — the string view admits no buffer, so whole is
       the only case); the name-fits gate's fallback is the by-value list.
       Foreign: only when the peer wraps MIZS */
    const mizu_py_stage_rc src = stage_ref_str(
      obj, hdr, payload, inline_max, peer_caps, foreign);
    if (src == 0) return 0;
    if (src > 0) return 1;
    PyObject *list = strview_to_list(obj, NULL);
    if (list == NULL) return 1;
    int rc = stage_impl(list, hdr, payload, inline_max, h, peer_lang,
                        peer_caps);
    Py_DECREF(list);
    return rc;
  }
  if (mizu_py_factor_check(obj)) {
    /* ahead of the Arrow front-end: a Factor's own Arrow export carries
       no names and no region */
    const mizu_py_stage_rc frc = stage_ref_factor(
      obj, hdr, payload, inline_max, peer_caps, foreign);
    if (frc == 0) return 0;
    if (frc > 0) return 1;
    if (foreign)
      return stage_interchange(obj, hdr, payload, inline_max, h, peer_caps);
  }
  {
    /* a region-backed Frame re-sent whole: the region name (REF, the
       whole-view rule extended to the frame home); anything else takes the
       by-value paths below. Foreign: the frame layouts need ATTRS|MIZL */
    PyObject *flo = mizu_py_frame_loan_borrowed(obj);
    if (flo != NULL &&
        (!foreign ||
         (peer_caps & (MIZU_CAP_ATTRS | MIZU_CAP_MIZL)) ==
           (MIZU_CAP_ATTRS | MIZU_CAP_MIZL)) &&
        ref_emit(mizu_py_loan_shm(flo), hdr, payload, inline_max) == 0)
      return 0;
  }
  if (mizu_py_tensor_view_check(obj)) {
    /* a bare tensor view keeps its rank and dtype: its region's identifier
       when it is region-backed, its bytes as MIZT otherwise, never the
       buffer tier */
    const mizu_py_stage_rc trc = stage_tensor(
      obj, PY_TENSOR_VIEW, hdr, payload, inline_max, h, caps, foreign);
    if (trc != PY_STAGE_DECLINE) return trc;
    return stage_pickle_bundle(obj, hdr, payload, inline_max, h);
  }
  if (PyBytes_CheckExact(obj)) {
    /* the common buffer payload, straight into the raw-tier reservation:
       skips the buffer negotiation, the subclass/dimarray/temporal probes
       and the REF .base walk — an exact bytes owns its storage, so it can
       never be a received view echoing back. A declined reservation falls
       through to the codec/pickle, as the buffer path's does */
    Py_buffer v;
    memset(&v, 0, sizeof(v));
    v.buf = PyBytes_AS_STRING(obj);
    v.len = PyBytes_GET_SIZE(obj);
    if (stage_raw(&v, MIZU_TYPE_RAW, hdr, payload, inline_max, h) == 0)
      return 0;
  }
  if (PyObject_CheckBuffer(obj) && !buffer_subclass_reject(obj) &&
      (foreign || !PyByteArray_CheckExact(obj))) {
    if (mizu_py_tensor_live() != 0) {
      /* an array over a live tensor view's exact bytes crosses as the
         view's identifier, at any strides */
      const mizu_py_stage_rc trc =
        stage_tensor(obj, PY_TENSOR_BUFFER, hdr, payload, inline_max, h, caps,
                     foreign);
      if (trc != PY_STAGE_DECLINE) return trc;
    }
    Py_buffer v;
    /* not PyBUF_CONTIG (it implies WRITABLE): a read-only buffer — a
       zero-copy view echoing back — stages fine; contiguity is verified
       as strides == NULL instead. A labeled array takes the strided
       export too (its F-order whole-region echo REFs) */
    int got = PyObject_GetBuffer(obj, &v, PyBUF_ND | PyBUF_FORMAT);
    /* the labeled verdict once per send (a DimArray's four attr
       fetches): the strided retry, the F-contiguity REF entry and the
       raw-tier gate below all key on it */
    const int labeled = mizu_py_dimarray_labeled(obj);
    if (got < 0 && labeled) {
      PyErr_Clear();
      got = PyObject_GetBuffer(obj, &v, PyBUF_FULL_RO);
    }
    if (got == 0) {
      int rc = -1;
      /* a labeled array enters on F-contiguity too: its whole-region
         echo REFs (the label compare inside) instead of paying the
         layout copy — an unlabeled strided array does not */
      if (v.strides == NULL || (labeled && buf_f_contig(&v))) {
        /* a read-only buffer may be a received view echoing back: whole,
           it crosses as its region name (REF, zero payload bytes);
           writable buffers — every ordinary send — skip the .base walk */
        if (v.readonly)
          rc = stage_ref(obj, &v, hdr, payload, inline_max);
        /* a labeled array (a DimArray) never takes the raw tiers on a
           foreign handle — bare bytes cannot carry the labels (honest
           loss is the same-language doctrine, never the foreign one) */
        if (rc < 0 && !(foreign && labeled)) {
          const cvt_row *row = v.ndim <= 1 ?
            cvt_for_buffer(v.format, v.itemsize) : NULL;
          const int type = mizu_py_wire_type_of_row(row);
          /* leave the buffer tiers entirely, so the 'I' writer (foreign) or
             pickle (same-language) sees the value */
          const int temporal = type != 0 && buf_is_temporal(obj, &v);
          if (type != 0 && !temporal) {
            if (v.ndim == 0 && !foreign)
              rc = stage_np0(obj, &v, type, hdr, payload, inline_max, h);
            else
              rc = stage_raw(&v, type, hdr, payload, inline_max, h);
          } else if (type == 0 && foreign && row != NULL) {
            /* the conversion pass is foreign-only: same-language
               handles keep identity dtypes and pickle the rest */
            rc = stage_convert((const uint8_t *) v.buf,
                               (size_t) v.len / row->w_in, row, NULL, 0,
                               hdr, payload, inline_max, h, peer_lang);
          } else if (type == 0 && !foreign && v.strides == NULL &&
                     Py_TYPE(obj) == mizu_np_ndarray) {
            /* an exact array the raw tier declines (n-D, a narrow dtype)
               crosses as MIZT and returns an ndarray */
            mizu_py_tensor_src src;
            if (mizu_py_tensor_src_buffer(&v, &src) == 0)
              rc = mizu_py_tensor_stage(&src, hdr, payload, inline_max, h,
                                        caps);
          }
        }
      }
      PyBuffer_Release(&v);
      if (rc >= 0) return rc;
    } else {
      PyErr_Clear();
    }
  }
  if (Py_TYPE(obj) == &MizuMapResultType) {
    /* a map runner's result marker: the typed 'm' stream same-language,
       ahead of the frame checks below. On a foreign handle the marker
       unwraps to its plain form for the 'I' writer — a foreign submitter
       (an R host driving Python workers through a spec map) must receive
       the plain objects; leaving the subclass on that path would make the
       'I' writer decline it and the task recover as an error stream */
    const int form1 = PyTuple_GET_ITEM(obj, MAPRESULT_FORM) == Py_True;
    int owned = 0;
    PyObject *plain;
    if (form1) {
      plain = PyTuple_Pack(2,
                           PyTuple_GET_ITEM(obj, MAPRESULT_HIST_OR_BATCH),
                           PyTuple_GET_ITEM(obj, MAPRESULT_VALS));
      if (plain == NULL) return 1;
      owned = 1;
    } else {
      plain = PyTuple_GET_ITEM(obj, MAPRESULT_HIST_OR_BATCH);
    }
    if (foreign) {
      int frc = stage_impl(plain, hdr, payload, inline_max, h, peer_lang,
                           peer_caps);
      if (owned) Py_DECREF(plain);
      return frc;
    }
    int mrc = stage_map_result(obj, form1, hdr, payload, inline_max, h);
    if (mrc < 0) {
      /* the fallback pickles the plain form: a pickled _MapResult would
         not reconstruct on the submitter (the type is not importable
         there) */
      PyObject *stream = pickle_dumps(plain);
      if (owned) Py_DECREF(plain);
      if (stream == NULL) return 1;
      int brc = stage_bytes((const uint8_t *) PyBytes_AS_STRING(stream),
                            (size_t) PyBytes_GET_SIZE(stream),
                            hdr, payload, inline_max, h);
      Py_DECREF(stream);
      return brc;
    }
    if (owned) Py_DECREF(plain);
    return mrc;
  }
  if (foreign) {
    /* the pinned foreign order: the Arrow front-end (__arrow_c_array__,
       then __arrow_c_stream__), then the 'I' writer — whose decline is
       the send-time DeclinedError. An exact builtin provably carries
       neither dunder, so its probes are skipped. A top-level scalar
       staged at the fast gate above; nested ones still reach the 'I'
       writer through ixw_value */
    if (Py_TYPE(obj) == &MizuFrameType) {
      /* an exact Frame's cached Arrow export feeds the same core writer as
         a pa.Table: region past the floor, the core's 'I' form below it.
         A complex column falls through to the binding's by-value frame
         emitter. */
      int frc = pymizu_frame_stage_foreign(obj, hdr, payload, inline_max, h,
                                           peer_lang, peer_caps);
      if (frc >= 0) return frc;
    } else if (!arrow_probe_skip(obj)) {
      int src = pymizu_ix_stage_arrow(obj, hdr, payload, inline_max, h,
                                      peer_lang, peer_caps);
      if (src >= 0) return src;
      /* below the Arrow front-ends, so an Arrow producer that also has
         __dlpack__ keeps its Arrow form and its nulls */
      const mizu_py_stage_rc drc = stage_tensor(
        obj, PY_TENSOR_DLPACK, hdr, payload, inline_max, h, caps, foreign);
      if (drc != PY_STAGE_DECLINE) return drc;
    }
    /* the layout tiers past the zc floor: one layout write into a spill
       region, the peer wrapping a view — a list[str | None] as MIZS, a
       buffer (any strides) or temporal array as MIZH plus the attrs
       blob, a list / tuple / dict tree as MIZL (a re-sendable view
       element a remote leaf under the peer's MIZU_CAP_MIZL_REF) — ahead
       of the 'I' writer, whose value-exact copy stays the decline form
       (a no-cap peer, a below-floor value, churn, a non-exact dtype, a
       region failure). The subclass guard rides the leaf classification:
       a masked array's maskless buffer export never reaches the tier */
    return stage_interchange(obj, hdr, payload, inline_max, h, peer_caps);
  }
  if (Py_TYPE(obj) == &MizuCallFrameType) {
    /* the spec submit (Pool.submit of a pymizu.call): the task stream
       off the spec's components — the exact-type match ahead of the
       codec, the _TaskFrame pattern */
    PyObject *ident = PyTuple_GET_ITEM(obj, CALLFRAME_IDENT);
    uint64_t word = MIZU_PY_IDENT;
    if (ident != Py_None) {
      /* test-only identity override, the _ident= pattern: a (lang, caps)
         pair stands in for this build's word */
      if (!PyTuple_Check(ident) || PyTuple_GET_SIZE(ident) != 2) {
        PyErr_SetString(PyExc_TypeError,
                        "pymizu: expected an identity pair (lang, caps)");
        return 1;
      }
      long lang = PyLong_AsLong(PyTuple_GET_ITEM(ident, 0));
      long caps = PyLong_AsLong(PyTuple_GET_ITEM(ident, 1));
      if ((lang == -1 || caps == -1) && PyErr_Occurred()) return 1;
      word = MIZU_IDENT((uint32_t) lang, (uint32_t) caps);
    }
    return pymizu_ix_stage_task(PyTuple_GET_ITEM(obj, CALLFRAME_SPEC),
                                hdr, payload, inline_max, h, word);
  }
  if (Py_TYPE(obj) == &MizuRunnerFrameType) {
    /* the spec map's runner submit (Pool.map of a pymizu.call): the
       kind-2 task stream off the frame's fields — the exact-type match
       ahead of the codec, the _CallFrame pattern. The identity is always
       this build's word: a spec map is only ever submitted by its own
       language's driver */
    return pymizu_ix_stage_runner(obj, hdr, payload, inline_max, h,
                                  MIZU_PY_IDENT);
  }
  if (Py_TYPE(obj) == &MizuTaskFrameType) {
    /* before the codec: the codec's exact-type tuple check would reject
       the subclass anyway, and the direct order skips a wasted pass */
    int frc = stage_task_frame(obj, hdr, payload, inline_max, h);
    if (frc >= 0) return frc;
    /* the fallback pickles a plain tuple: a pickled _TaskFrame would not
       reconstruct on the worker (the type is not importable there) */
    PyObject *plain = PyTuple_Pack(
      TASKFRAME_ITEMS, PyTuple_GET_ITEM(obj, TASKFRAME_FN),
      PyTuple_GET_ITEM(obj, TASKFRAME_ARGS),
      PyTuple_GET_ITEM(obj, TASKFRAME_KWARGS));
    if (plain == NULL) return 1;
    int rc = stage_pickle_bundle(plain, hdr, payload, inline_max, h);
    Py_DECREF(plain);
    return rc;
  }
  {
    /* the exact type alone: a subclass and every other DLPack producer
       keep their type through pickle */
    const mizu_py_stage_rc drc = stage_tensor(
      obj, PY_TENSOR_TORCH, hdr, payload, inline_max, h, caps, foreign);
    if (drc != PY_STAGE_DECLINE) return drc;
  }
  /* a Frame past the zc floor stages MIZL on same-language handles too
     (container-exact: it reads back as a region-backed Frame); below the
     floor or on a decline it pickles */
  if (pymizu_frame_stage_mizl(obj, hdr, payload, inline_max, h, caps) == 0)
    return 0;
  int crc = stage_codec(obj, hdr, payload, inline_max, h);
  if (crc >= 0) return crc;
  /* behind the codec: it takes no tensor, and a container it takes skips the
     scan for one */
  const mizu_py_stage_rc krc =
    stage_container(obj, hdr, payload, inline_max, h, caps);
  if (krc != PY_STAGE_DECLINE) return krc;
  return stage_pickle_bundle(obj, hdr, payload, inline_max, h);
}

/* The per-handle name -> owner cache's home (its functions live with the
   view types below): defined ahead of the stage hook, which reads the
   peer word through MizuHandleCtx. */
typedef struct MizuShmOwner MizuShmOwner;

typedef struct {
  MizuShmOwner *owners[MIZU_OPEN_CACHE_MAX];
  char names[MIZU_OPEN_CACHE_MAX][MIZU_NAME_MAX];
  uint64_t stamp[MIZU_OPEN_CACHE_MAX];
  uint64_t tick;
} MizuViewCache;

/* The binding.ctx container: the view cache first (every existing
   MizuViewCache * use keeps working — same address), then the peer's
   identity word (the language registry byte and the capability mask,
   the identity exchange). peer_lang 0 is "not yet read" and
   behaves as same-language; the host reads it when ready_wait returns,
   the peer at attach. On a pool worker the pair carries the foreign
   result policy — set from the task stream's submitter identity around
   one publish, 0 otherwise — and pool_ident caches the pool word (0
   until a worker joins, re-read while 0).
   err_exc is the peer shim's err-send exception (_send_error); the stage
   hook pointer-matches it and frames the err stream. NULL when idle; set
   and cleared within the _send_error veneer, whose argument roots it. */
typedef struct {
  MizuViewCache vc;
  uint32_t peer_lang;
  uint32_t peer_caps;
  uint64_t pool_ident;     /* pool: the cached pool word (0 until a worker
                              joins; re-read while 0, never reset after) */
  PyObject *err_exc;
  PyObject *raw_payload;   /* the test-only raw send (_channel_send_raw):
                              the stage hook pointer-matches it and frames
                              the bytes verbatim. Same set/clear bracket
                              discipline as err_exc */
  mizu_py_exec_fail exec_fail; /* pool worker, test-only _exec_fail seam */
} MizuHandleCtx;

MIZU_STATIC_ASSERT(offsetof(MizuHandleCtx, vc) == 0,
                   "the binding view-cache pointer prefixes its handle context");

static int frame_err_exc(PyObject *exc, uint8_t *payload,
                         uint32_t inline_max, mizu_slot_hdr *hdr);

/* The raw send's frame: a stream's bytes, or an (identifier, aux) pair as a
   REF slot. */
static int stage_raw_payload(PyObject *obj, mizu_slot_hdr *hdr,
                             uint8_t *payload, uint32_t inline_max,
                             mizu_handle *h) {
  if (PyBytes_Check(obj))
    return stage_bytes((const uint8_t *) PyBytes_AS_STRING(obj),
                       (size_t) PyBytes_GET_SIZE(obj), hdr, payload,
                       inline_max, h);
  const char *id;
  Py_ssize_t n;
  unsigned long long aux;
  if (!PyArg_ParseTuple(obj, "s#K", &id, &n, &aux)) return -1;
  if ((size_t) n > inline_max) {
    PyErr_SetString(PyExc_ValueError, "pymizu: the identifier exceeds the "
                    "slot");
    return -1;
  }
  hdr->kind = MIZU_KIND_REF;
  hdr->len = (uint32_t) n;
  hdr->aux = (uint64_t) aux;
  memcpy(payload, id, (size_t) n);
  return 0;
}

/* The binding's stage_fn, registered on every channel and pool handle.
   The veneer released the GIL around the verb; reacquire. */
static int py_stage(void *obj, mizu_slot_hdr *hdr, uint8_t *payload,
                    uint32_t inline_max, mizu_handle *h, void *ctx) {
  PyGILState_STATE gil = PyGILState_Ensure();
  MizuHandleCtx *hctx = (MizuHandleCtx *) ctx;
  if (hctx != NULL && obj == hctx->err_exc) {
    /* the peer shim's err send (_send_error): frame the exception as an
       'I' err stream INLINE, whatever the peer's language — the pointer
       match (one compare, cleared as it matches) bypasses the value
       codec choice below. */
    hctx->err_exc = NULL;
    int rc = frame_err_exc(obj, payload, inline_max, hdr);
    PyGILState_Release(gil);
    return rc;
  }
  if (hctx != NULL && obj == hctx->raw_payload) {
    /* the test-only raw send (_channel_send_raw): frame the caller's
       bytes verbatim — the receive-side decline path has no natural
       trigger (a known foreign peer is gated at send) */
    hctx->raw_payload = NULL;
    int rc = stage_raw_payload((PyObject *) obj, hdr, payload, inline_max, h);
    PyGILState_Release(gil);
    return rc;
  }
  uint32_t peer_lang = hctx != NULL ? hctx->peer_lang : 0;
  uint32_t peer_caps = hctx != NULL ? hctx->peer_caps : 0;
  int rc = stage_impl((PyObject *) obj, hdr, payload, inline_max, h,
                      peer_lang, peer_caps);
  PyGILState_Release(gil);
  return rc;
}

// Reading ------------------------------------------------------------------------

PyObject *mizu_py_numpy_empty(void) {
  static PyObject *empty_fn;   /* np.empty, resolved on first read */
  if (empty_fn == NULL) {
    PyObject *np = numpy_module();
    if (np == NULL) return NULL;
    empty_fn = PyObject_GetAttr(np, mizu_py_str_empty);
    if (empty_fn == NULL) return NULL;
  }
  return Py_NewRef(empty_fn);
}

/* np.empty(n, dt) with its writable buffer in hand (the dtype positional,
   an init-cached str); the caller fills, releases, and keeps the array.
   NULL with an exception. */
static PyObject *numpy_sink(PyObject *dt, size_t n, Py_buffer *out) {
  PyObject *empty = mizu_py_numpy_empty();
  if (empty == NULL) return NULL;
  PyObject *len = PyLong_FromSize_t(n);
  if (len == NULL) {
    Py_DECREF(empty);
    return NULL;
  }
  PyObject *a[2] = {len, dt};
  PyObject *arr = PyObject_Vectorcall(empty, a, 2, NULL);
  Py_DECREF(len);
  Py_DECREF(empty);
  if (arr == NULL) return NULL;
  if (PyObject_GetBuffer(arr, out, PyBUF_ND | PyBUF_WRITABLE) < 0) {
    Py_DECREF(arr);
    return NULL;
  }
  return arr;
}

/* RAWVEC/RAWSPILL materialize into a fresh numpy array (or a memoryview
   copy) before consumer-done — ring slots are reused and arena chunks
   FIFO-reclaim, so a view over them dangles. LGL and INT take the
   copied-read rule: no INT_MIN present reads numpy bool_ / int32, else
   int32 (LGL — the sentinel documented, no width room for an out-of-band
   NA numpy respects) / float64 with R's NA_real_ payload (every int32
   exact). The INT/INT64 scans are gated on a foreign writer (foreign at
   the call site): Python stages identity int32/int64 on the same tiers,
   so a same-language read stays an unscanned identity and a genuine
   -2^31/-2^63 survives Python<->Python. LGL needs no gate — R is the only
   NA-writing stager of it a Python reader meets. int64 keeps its dtype
   and warns on a detected INT64_MIN (warn-only, .to_arrow() the NA-honest
   accessor). Each scan fuses into the element copy the read already makes
   — the one deliberate exception to the raw tiers' no-per-element-scan
   rule. */
static PyObject *read_raw(const uint8_t *src, uint32_t len, int type,
                          int foreign) {
  size_t elt = mizu_type_elt_size(type);
  if (elt == 0 || len % elt != 0) {
    PyErr_SetString(MizuError, "pymizu: corrupt payload slot");
    return NULL;
  }
  size_t nelts = len / elt;
  if (numpy_module() != NULL) {
    enum { CONV_IDENTITY, CONV_LGL_BOOL, CONV_INT_F64 } conv = CONV_IDENTITY;
    if (type == MIZU_TYPE_LGL) conv = CONV_LGL_BOOL;
    else if (type == MIZU_TYPE_INT && foreign) conv = CONV_INT_F64;
    PyObject *dt;
    switch (type) {
    case MIZU_TYPE_REAL: dt = mizu_py_dt_float64; break;
    case MIZU_TYPE_INT:
    case MIZU_TYPE_LGL:
      dt = conv == CONV_LGL_BOOL ? mizu_py_dt_bool : mizu_py_dt_int32; break;
    case MIZU_TYPE_INT64: dt = mizu_py_dt_int64; break;
    case MIZU_TYPE_CPLX: dt = mizu_py_dt_complex128; break;
    case MIZU_TYPE_RAW: dt = mizu_py_dt_uint8; break;
    default:
      PyErr_Format(MizuError, "pymizu: unknown wire type %d", type);
      return NULL;
    }
    Py_buffer v;
    PyObject *arr = numpy_sink(dt, nelts, &v);
    if (arr == NULL) return NULL;
    if (conv == CONV_LGL_BOOL) {
      /* bool_ copy with the INT_MIN scan fused: a detected NA discards
         the bool array and re-reads as int32 (the sentinel documented) */
      const int32_t *s32 = (const int32_t *) src;
      uint8_t *d = (uint8_t *) v.buf;
      int na = 0;
      for (size_t i = 0; i < nelts; i++) {
        na |= s32[i] == MIZU_NA_INT32;
        d[i] = s32[i] != 0;
      }
      PyBuffer_Release(&v);
      if (!na) return arr;
      Py_DECREF(arr);
      return read_raw(src, len, MIZU_TYPE_INT, 0);
    }
    if (conv == CONV_INT_F64) {
      /* int32 copy with the scan fused; a detected NA converts the copy
         in place to float64 (NA_real_ payloads; every int32 exact) */
      const int32_t *s32 = (const int32_t *) src;
      int32_t *d32 = (int32_t *) v.buf;
      int na = 0;
      for (size_t i = 0; i < nelts; i++) {
        na |= s32[i] == MIZU_NA_INT32;
        d32[i] = s32[i];
      }
      PyBuffer_Release(&v);
      if (!na) return arr;
      Py_buffer fv;
      PyObject *f64 = numpy_sink(mizu_py_dt_float64, nelts, &fv);
      if (f64 == NULL) {
        Py_DECREF(arr);
        return NULL;
      }
      double *fd = (double *) fv.buf;
      const uint64_t na_bits = MIZU_NA_REAL_R_BITS;
      for (size_t i = 0; i < nelts; i++) {
        if (d32[i] == MIZU_NA_INT32)
          memcpy(fd + i, &na_bits, 8);
        else
          fd[i] = (double) d32[i];
      }
      PyBuffer_Release(&fv);
      Py_DECREF(arr);
      return f64;
    }
    if (type == MIZU_TYPE_INT64 && foreign) {
      /* warn-only: the dtype never changes, so the scan joins the copy */
      const int64_t *s64 = (const int64_t *) src;
      int64_t *d64 = (int64_t *) v.buf;
      int na = 0;
      for (size_t i = 0; i < nelts; i++) {
        na |= s64[i] == MIZU_NA_INT64;
        d64[i] = s64[i];
      }
      PyBuffer_Release(&v);
      if (na &&
          PyErr_WarnEx(PyExc_UserWarning,
                       "pymizu: an int64 vector from R carries NA values, "
                       "which numpy int64 cannot represent: they read as "
                       "-2^63 (use .to_arrow() for the NA-honest form)",
                       1) < 0) {
        /* warnings-as-errors: the ordinary consumed content failure —
           the slot is consumed, never wedged */
        Py_DECREF(arr);
        return NULL;
      }
      return arr;
    }
    memcpy(v.buf, src, len);
    PyBuffer_Release(&v);
    return arr;
  }
  PyObject *ba = PyByteArray_FromStringAndSize((const char *) src,
                                               (Py_ssize_t) len);
  if (ba == NULL) return NULL;
  PyObject *mv = PyMemoryView_FromObject(ba);
  Py_DECREF(ba);
  return mv;
}

// Zero-copy views (SHM_VEC / REF) -------------------------------------------

/* The shared mapping owner behind the consumer-side view cache: one per
   mapped region (page 0 RW for the refcount word, the tail read-only —
   mizu_shm_open_view's split), referenced by the cache and by every live
   view onto it, so an evicted entry's mapping closes only when its last
   view is gone (Python refcounting gives the ordering, as with buffer
   exports). pid is the fork guard: a child-side dealloc must not close a
   mapping whose loans it never added. */
typedef struct MizuShmOwner {
  PyObject_HEAD
  mizu_shm *shm;
  long pid;
} MizuShmOwner;

static void owner_dealloc(MizuShmOwner *self) {
  if (self->pid == mizu_self_pid())
    mizu_shm_close(self->shm, 0);
  MizuShmOwnerType.tp_free((PyObject *) self);
}

static PyTypeObject MizuShmOwnerType = {
  PyVarObject_HEAD_INIT(NULL, 0)
  .tp_name = "_pymizu._ShmOwner",
  .tp_basicsize = sizeof(MizuShmOwner),
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_doc = "The shared owner of a view-tier region mapping.",
  .tp_dealloc = (destructor) owner_dealloc,
};

static MizuShmOwner *owner_new(mizu_shm *shm) {
  MizuShmOwner *o = (MizuShmOwner *) MizuShmOwnerType.tp_alloc(&MizuShmOwnerType, 0);
  if (o == NULL) return NULL;
  o->shm = shm;
  o->pid = mizu_self_pid();
  return o;
}

/* Only the mapping is cached — names never alias and a region's size is
   fixed for its lifetime, so the mapping cannot go stale; the MIZH header
   validation in view_wrap_region still runs per read. No locking: verbs
   are single-threaded per handle role and the GIL serializes the read
   callbacks. */


static MizuShmOwner *view_cache_lookup(MizuViewCache *vc, const char *name) {
  for (int i = 0; i < MIZU_OPEN_CACHE_MAX; i++)
    if (vc->owners[i] != NULL && strcmp(vc->names[i], name) == 0) {
      vc->stamp[i] = ++vc->tick;
      return vc->owners[i];
    }
  return NULL;
}

/* The cache takes its own reference; an evicted owner's mapping closes
   when its last view is gone. */
static void view_cache_insert(MizuViewCache *vc, const char *name,
                              MizuShmOwner *owner) {
  int slot = -1;
  for (int i = 0; i < MIZU_OPEN_CACHE_MAX; i++)
    if (vc->owners[i] == NULL) {
      slot = i;
      break;
    }
  if (slot < 0) {
    slot = 0;
    for (int i = 1; i < MIZU_OPEN_CACHE_MAX; i++)
      if (vc->stamp[i] < vc->stamp[slot]) slot = i;
    Py_DECREF(vc->owners[slot]);
  }
  Py_INCREF(owner);
  vc->owners[slot] = owner;
  snprintf(vc->names[slot], MIZU_NAME_MAX, "%s", name);
  vc->stamp[slot] = ++vc->tick;
}

static void view_cache_free(MizuViewCache *vc) {
  if (vc == NULL) return;
  for (int i = 0; i < MIZU_OPEN_CACHE_MAX; i++)
    Py_XDECREF(vc->owners[i]);
  PyMem_Free(vc);
}

/* One exporter per wrapped view: holds the region's mapping owner and
   releases the consumer's refcount loan at tp_dealloc. The view crosses
   as a buffer: a memoryview — or a numpy array from np.frombuffer — holds
   a reference that keeps the mapping alive (buffer exports pin via
   view->obj, so dealloc ordering is the buffer protocol's, not GC
   timing's). pid is the fork guard: a child-side dealloc must not sub a
   count it never added. */
typedef enum {
  NA_PRESENT = -1,
  NA_UNKNOWN = 0,
  NA_FREE = 1
} mizu_py_na_verdict;

typedef struct {
  PyObject_HEAD
  MizuShmOwner *owner;
  uint8_t *data;          /* the region base + MIZU_HEADER_SIZE */
  Py_ssize_t len;         /* data bytes */
  int type;               /* the wire type tag */
  PyObject *loan;         /* NULL: the dealloc subs the loan itself (a
                             top-level view). Set: a _ShmLoan anchor, for
                             a view borrowed from a tree wrap — the tree
                             holds one loan, subbed at the last view's
                             release, and this reference keeps it alive */
  mizu_py_validity validity; /* a tree leaf's borrowed bitmap and verdict;
                                consulted only when loan != NULL */
  mizu_py_na_verdict na_state; /* the cached lazy-scan verdict, shared by
                                  to_numpy and the Arrow export */
  long pid;
  Py_ssize_t shape[1];
  Py_ssize_t strides[1];
} MizuShmView;

/* A region-backed string view (MIZS): the same owner and loan machinery as
   the MIZH view, no buffer export — to_list() is the one string copy, an
   explicit one, and __arrow_c_array__ hands Arrow the string block's
   large_utf8 buffers in place. The wrap checks the two end offsets in
   O(1); every span is bounds-checked as read (the R reader's
   discipline). */
typedef struct {
  PyObject_HEAD
  MizuShmOwner *owner;
  const uint8_t *validity;   /* ceil(n / 8) bytes, LSB-first, 1 = present */
  const int64_t *offsets;    /* (n + 1) i64 offsets */
  const uint8_t *encoding;   /* n encoding bytes (MIZU_CE_*) */
  const uint8_t *data;       /* the packed string bytes */
  int64_t n;
  int64_t str_bytes;         /* the packed area's size; bounds each span */
  const uint8_t *attrs;      /* the lazy labeled-string blob, or NULL */
  size_t attrs_size;
  PyObject *labels;          /* (names, dim, dimnames, axis_names), cached */
  int labels_valid;          /* the blob passed the allocation-free scan */
  PyObject *loan;            /* the tree-borrow anchor, as MizuShmView */
  long pid;
} MizuShmStrView;

/* The tree wrap's one zc loan: every element view of the tree holds a
   reference (their `loan`), so the sub fires at the last view's release
   — the mirror of the R list view's keeper chain (one count per root,
   element views riding it). */
typedef struct {
  PyObject_HEAD
  MizuShmOwner *owner;
  long pid;
} MizuShmLoan;

static PyTypeObject MizuShmLoanType;

static void loan_dealloc(MizuShmLoan *self) {
  if (self->owner != NULL) {
    if (self->pid == mizu_self_pid()) {
      zc_loan loan;
      zc_loan_init(&loan, self->owner->shm);   /* the tree's one loan */
      zc_loan_drop(&loan);
    }
    Py_DECREF(self->owner);
  }
  MizuShmLoanType.tp_free((PyObject *) self);
}

static PyTypeObject MizuShmLoanType = {
  PyVarObject_HEAD_INIT(NULL, 0)
  .tp_name = "_pymizu._ShmLoan",
  .tp_basicsize = sizeof(MizuShmLoan),
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_doc = "The one zc loan anchoring a tree wrap's element views.",
  .tp_dealloc = (destructor) loan_dealloc,
};

/* The anchor behind a tree wrap. Takes over the counted add the open
   already made (subs at dealloc); NULL with an exception. */
static PyObject *loan_new(MizuShmOwner *owner) {
  PYMIZU_ASSERT(mizu_zc_refcount(owner->shm) >= 1);
  MizuShmLoan *l = (MizuShmLoan *) MizuShmLoanType.tp_alloc(&MizuShmLoanType, 0);
  if (l == NULL) return NULL;
  Py_INCREF(owner);
  l->owner = owner;
  l->pid = mizu_self_pid();
  return (PyObject *) l;
}

const char *mizu_py_tag_format(int type) {
  switch (type) {
  case MIZU_TYPE_REAL: return "d";
  case MIZU_TYPE_INT:
  case MIZU_TYPE_LGL: return "i";
  case MIZU_TYPE_INT64: return "q";
  case MIZU_TYPE_CPLX: return "Zd";
  default: return "B";
  }
}

static int view_getbuffer(PyObject *obj, Py_buffer *view, int flags) {
  MizuShmView *v = (MizuShmView *) obj;
  if (flags & PyBUF_WRITABLE) {
    PyErr_SetString(PyExc_BufferError,
                    "pymizu: shared-memory views are read-only");
    return -1;
  }
  Py_ssize_t elt = (Py_ssize_t) mizu_type_elt_size(v->type);
  v->shape[0] = v->len / elt;
  v->strides[0] = elt;
  view->buf = v->data;
  view->obj = obj;
  Py_INCREF(obj);
  view->len = v->len;
  view->readonly = 1;
  view->itemsize = elt;
  view->format =
    (flags & PyBUF_FORMAT) ? (char *) mizu_py_tag_format(v->type) : NULL;
  view->ndim = 1;
  view->shape = (flags & PyBUF_ND) ? v->shape : NULL;
  /* PyBUF_STRIDES contains the PyBUF_ND bit: an ND-only request (the
     stage gate's) must get NULL strides, the protocol's C-contiguous
     form, or the view fails the gate's strides == NULL contiguity check */
  view->strides = ((flags & PyBUF_STRIDES) == PyBUF_STRIDES) ?
    v->strides : NULL;
  view->suboffsets = NULL;
  view->internal = NULL;
  return 0;
}

/* The owner release shared by the view and string-view deallocs: a
   tree-borrowed view's anchor subs (the loan), else the consumer's
   once-only region loan. */
static void view_owner_release(MizuShmOwner *owner, PyObject *loan,
                               long pid) {
  if (owner == NULL) return;
  if (loan != NULL) {
    Py_DECREF(loan);
  } else if (pid == mizu_self_pid()) {
    zc_loan loan;
    zc_loan_init(&loan, owner->shm);
    zc_loan_drop(&loan);
  }
  Py_DECREF(owner);
}

mizu_shm *mizu_py_owner_shm(PyObject *owner) {
  return ((MizuShmOwner *) owner)->shm;
}

void mizu_py_view_owner_release(PyObject *owner, PyObject *loan, long pid) {
  view_owner_release((MizuShmOwner *) owner, loan, pid);
}

static PyObject *view_zc_refcount(MizuShmOwner *owner) {
  if (owner == NULL) Py_RETURN_NONE;
  return PyLong_FromUnsignedLong(mizu_zc_refcount(owner->shm));
}

static PyObject *view_zc_flags(MizuShmOwner *owner) {
  if (owner == NULL) Py_RETURN_NONE;
  return PyLong_FromUnsignedLong(mizu_zc_flags(owner->shm));
}

static void view_dealloc(MizuShmView *self) {
  view_owner_release(self->owner, self->loan, self->pid);
  MizuShmViewType.tp_free((PyObject *) self);
}

static PyObject *view_refcount(PyObject *obj, void *Py_UNUSED(closure)) {
  return view_zc_refcount(((MizuShmView *) obj)->owner);
}

static PyObject *view_flags(PyObject *obj, void *Py_UNUSED(closure)) {
  return view_zc_flags(((MizuShmView *) obj)->owner);
}

static PyGetSetDef view_getset[] = {
  {"refcount", view_refcount, NULL,
   "The region's cross-process view refcount (introspection).", NULL},
  {"flags", view_flags, NULL,
   "The region's zero-copy flags word (bit 0: REFHELD; introspection).",
   NULL},
  {NULL, NULL, NULL, NULL, NULL}
};

// REF stage (a received view re-sent whole) ---------------------------------------

/* The view behind a read-only buffer: the object itself when it is a
   _ShmView (the numpy-less home), else the end of its .base chain —
   np.frombuffer(view).base is the view, and a slice's base is its parent
   array. Bounded hops; NULL with no exception set when the chain ends
   anywhere else. Returns a new reference. */
static MizuShmView *view_behind(PyObject *obj) {
  PyObject *cur = Py_NewRef(obj);
  for (int hop = 0; hop < PYMIZU_REF_HOPS; hop++) {
    if (Py_TYPE(cur) == &MizuShmViewType) return (MizuShmView *) cur;
    PyObject *base = NULL;
    int brc = mizu_py_get_optional_attr(cur, mizu_py_str_base, &base);
    Py_DECREF(cur);
    if (brc <= 0) {
      PyErr_Clear();   /* an absent .base or a probe error ends the walk */
      return NULL;
    }
    if (base == Py_None) {
      Py_DECREF(base);
      return NULL;
    }
    cur = base;
  }
  Py_DECREF(cur);
  return NULL;
}

/* The REF emit shared by every whole-view re-send: the region name and
   zero payload bytes — the mirror of mizu's mizu_zc_ref_stage. Before the
   name goes out the region is marked REFHELD: its holder set widens beyond
   the direct peer, so the producer's death verdict must leak + unlink
   rather than force-reclaim (mizu.h). Every consumer mapping has page 0
   read-write for the counted add, so the flag store goes through the
   owner's mapping. 0 staged, -1 the name cannot ride the payload (the
   caller falls through to a by-value stage). */
static mizu_py_stage_rc ref_emit(mizu_shm *shm, mizu_slot_hdr *hdr,
                                 uint8_t *payload, uint32_t inline_max) {
  if (shm == NULL || shm->name_len <= 0 ||
      (size_t) shm->name_len > (size_t) inline_max)
    return PY_STAGE_DECLINE;
  atomic_fetch_or_explicit(mizu_zc_flags_(mizu_shm_addr(shm)),
                           MIZU_ZC_FLAG_REFHELD, memory_order_acq_rel);
  hdr->kind = MIZU_KIND_REF;
  hdr->len = (uint32_t) shm->name_len;
  hdr->aux = 0;
  memcpy(payload, shm->name, shm->name_len);
  return PY_STAGE_OK;
}

/* The F-order contiguity verdict (the region's byte layout): an
   explicit walk, never a contiguity flag — length-1 axes exempt their
   stride (numpy's own rule). A C-contiguous buffer (strides NULL, the
   0-d / 1-D forms) qualifies. */
static int buf_f_contig(const Py_buffer *v) {
  if (v->strides == NULL) return 1;
  int64_t expect = (int64_t) v->itemsize;
  for (int i = 0; i < v->ndim; i++) {
    if (v->shape[i] > 1 && (int64_t) v->strides[i] != expect) return 0;
    expect *= v->shape[i] > 0 ? v->shape[i] : 1;
  }
  return 1;
}

/* The whole-view REF verdict shared by stage_ref and the probe: the
   buffer is the view's exact bytes at its wire type (an LGL view read
   as int32 included, so a logical relayed whole returns to R as a
   logical; the dtype map, not the raw-tier gate's 1-D cap, so an
   F-order matrix echo identifies by its element type). A bare region
   (no loan) REFs outright; a tree-borrowed view (a leaf) never names
   the whole region and goes by value; an attributed root's home (loan
   set, data the region's start) REFs only when the candidate's labels
   equal the region blob's — a relabeled or label-stripped send crosses
   by value with its own labels, never resurrecting the region's. */
static int ref_whole_view_ok(PyObject *obj, MizuShmView *view,
                             mizu_shm *shm, const Py_buffer *v) {
  const int type = wire_type_of_fmt(v->format, v->itemsize);
  if (shm == NULL ||
      v->buf != (void *) view->data || v->len != view->len ||
      (type != view->type &&
       !(type == MIZU_TYPE_INT && view->type == MIZU_TYPE_LGL)))
    return 0;
  if (view->loan == NULL) return 1;
  const uint8_t *base = (const uint8_t *) mizu_shm_addr(shm);
  if (view->data != base + MIZU_HEADER_SIZE) return 0;
  int64_t attrs;
  memcpy(&attrs, base + 16, 8);
  int64_t shape64[32];
  for (int i = 0; i < v->ndim && i < 32; i++)
    shape64[i] = (int64_t) v->shape[i];
  return mizu_py_labels_match(view->data + view->len, (size_t) attrs,
                              obj, v->ndim, shape64);
}

/* REF: a received view re-sent whole crosses as its region's name and zero
   payload bytes. The buffer must be the view's exact bytes (a slice, a
   reshape or a dtype reinterpretation goes by value) at the view's wire
   type — an LGL view read as int32 included, so a logical relayed whole
   returns to R as a logical. There is no COW-materialized case to exclude
   (R's data2 rule): a view refuses writable buffers, so its bytes are
   never private. 0 staged, -1 not a whole view (the caller falls
   through). */
static mizu_py_stage_rc stage_ref(PyObject *obj, const Py_buffer *v,
                                  mizu_slot_hdr *hdr, uint8_t *payload,
                                  uint32_t inline_max) {
  MizuShmView *view = view_behind(obj);
  if (view == NULL) return PY_STAGE_DECLINE;
  mizu_shm *shm = view->owner != NULL ? view->owner->shm : NULL;
  mizu_py_stage_rc rc = PY_STAGE_DECLINE;
  if (buf_f_contig(v) && ref_whole_view_ok(obj, view, shm, v))
    rc = ref_emit(shm, hdr, payload, inline_max);
  Py_DECREF(view);
  return rc;
}

mizu_py_stage_rc mizu_py_ref_emit(mizu_shm *shm, mizu_slot_hdr *hdr,
                                  uint8_t *payload, uint32_t inline_max) {
  return ref_emit(shm, hdr, payload, inline_max);
}

static PyObject *strview_get_labels(MizuShmStrView *sv);

/* The string view's REF half: an exact _ShmStrView re-sent whole. The view
   admits no buffer, so whole is the only case — the fallback (the name
   does not fit) is the caller's by-value list. 0 staged, -1 not
   stageable. */
static mizu_py_stage_rc stage_ref_str(PyObject *obj, mizu_slot_hdr *hdr,
                                      uint8_t *payload, uint32_t inline_max,
                                      uint32_t peer_caps, int foreign) {
  MizuShmStrView *sv = (MizuShmStrView *) obj;
  if (sv->loan != NULL) return PY_STAGE_DECLINE; /* a tree leaf goes by value */
  const uint32_t need = MIZU_CAP_MIZS |
    (sv->attrs_size != 0 ? MIZU_CAP_ATTRS | MIZU_CAP_LABELED_STR : 0u);
  if (foreign && (peer_caps & need) != need) return PY_STAGE_DECLINE;
  if (sv->attrs_size != 0 && sv->labels == NULL && !sv->labels_valid) {
    if (!mizu_py_string_labels_validate(sv->attrs, sv->attrs_size,
                                        (uint64_t) sv->n)) {
      if (strview_get_labels(sv) == NULL) return PY_STAGE_RAISED;
    } else {
      sv->labels_valid = 1;
    }
  }
  return ref_emit(sv->owner != NULL ? sv->owner->shm : NULL, hdr, payload,
                  inline_max);
}

/* A Factor is immutable, so a region-backed root's fields are its blob's:
   it REFs whole. A tree-borrowed leaf never names the whole region. */
static mizu_py_stage_rc stage_ref_factor(PyObject *obj, mizu_slot_hdr *hdr,
                                         uint8_t *payload,
                                         uint32_t inline_max,
                                         uint32_t peer_caps, int foreign) {
  PyObject *vo = NULL;
  uint32_t need = 0;
  const int region = mizu_py_factor_region(obj, &vo, &need);
  if (region < 0) return PY_STAGE_RAISED;
  if (region == 0) return PY_STAGE_DECLINE;
  mizu_py_stage_rc rc = PY_STAGE_DECLINE;
  if (Py_TYPE(vo) == &MizuShmViewType) {
    MizuShmView *v = (MizuShmView *) vo;
    mizu_shm *shm = v->owner != NULL ? v->owner->shm : NULL;
    uint32_t magic = 0;
    if (shm != NULL && mizu_shm_size(shm) >= MIZU_HEADER_SIZE)
      memcpy(&magic, mizu_shm_addr(shm), 4);
    if (magic == MIZU_MAGIC_VEC && v->loan != NULL &&
        v->data == (uint8_t *) mizu_shm_addr(shm) + MIZU_HEADER_SIZE &&
        (!foreign || (peer_caps & need) == need))
      rc = ref_emit(shm, hdr, payload, inline_max);
  }
  Py_DECREF(vo);
  return rc;
}

PyDoc_STRVAR(factor_register_doc,
"_factor_register(cls)\n\n\
Register the Factor class the codec builds and recognizes.");

static PyObject *pymizu_factor_register(PyObject *Py_UNUSED(m),
                                        PyObject *type) {
  if (mizu_py_factor_register(type) < 0) return NULL;
  Py_RETURN_NONE;
}

PyDoc_STRVAR(factor_codes_doc,
"_factor_codes(codes, nlev, base) -> bytes\n\n\
Range-check an int32 buffer of factor codes against nlev levels and return\n\
them zero-based with -1 for NA. base 0 reads -1 as NA; base 1 reads the\n\
wire's 1-based codes with INT32_MIN as NA.");

static PyObject *pymizu_factor_codes(PyObject *Py_UNUSED(m), PyObject *args) {
  PyObject *src;
  Py_ssize_t nlev;
  int base;
  if (!PyArg_ParseTuple(args, "Oni:_factor_codes", &src, &nlev, &base))
    return NULL;
  if (base != 0 && base != 1) {
    PyErr_SetString(PyExc_ValueError, "base must be 0 or 1");
    return NULL;
  }
  return mizu_py_factor_codes(src, nlev, base);
}

PyDoc_STRVAR(factor_arrow_doc,
"_factor_arrow(codes, levels, ordered) -> (schema capsule, array capsule)\n\n\
Export zero-based code bytes and a tuple of levels through the Arrow C\n\
Data Interface as dictionary<int32, utf8>, -1 a null. The export owns\n\
copies of both.");

static PyObject *pymizu_factor_arrow(PyObject *Py_UNUSED(m), PyObject *args) {
  PyObject *codes, *levels;
  int ordered;
  if (!PyArg_ParseTuple(args, "OOp:_factor_arrow", &codes, &levels,
                        &ordered))
    return NULL;
  return mizu_py_factor_arrow(codes, levels, ordered);
}

// The live export acquisitions' mapping spans (test-only) -------------------------

/* The aliasing assertions read a consumer's data pointer against the
   live acquisitions' own mappings. Releases may run on any thread with
   no GIL, so a spinlock guards the table. */
#define MIZU_DEBUG_SPAN_MAX 64
static struct { void *base; size_t size; } mizu_debug_spans[MIZU_DEBUG_SPAN_MAX];
static _Atomic int mizu_debug_span_n;
static atomic_flag mizu_debug_span_lock = ATOMIC_FLAG_INIT;

void mizu_py_debug_span_add(void *base, size_t size) {
  while (atomic_flag_test_and_set_explicit(&mizu_debug_span_lock,
                                           memory_order_acquire)) {}
  int n = atomic_load_explicit(&mizu_debug_span_n, memory_order_relaxed);
  if (n < MIZU_DEBUG_SPAN_MAX) {
    mizu_debug_spans[n].base = base;
    mizu_debug_spans[n].size = size;
    atomic_store_explicit(&mizu_debug_span_n, n + 1, memory_order_relaxed);
  }
  atomic_flag_clear_explicit(&mizu_debug_span_lock, memory_order_release);
}

void mizu_py_debug_span_remove(void *base) {
  while (atomic_flag_test_and_set_explicit(&mizu_debug_span_lock,
                                           memory_order_acquire)) {}
  int n = atomic_load_explicit(&mizu_debug_span_n, memory_order_relaxed);
  for (int i = 0; i < n; i++)
    if (mizu_debug_spans[i].base == base) {
      mizu_debug_spans[i] = mizu_debug_spans[n - 1];
      atomic_store_explicit(&mizu_debug_span_n, n - 1,
                            memory_order_relaxed);
      break;
    }
  atomic_flag_clear_explicit(&mizu_debug_span_lock, memory_order_release);
}

PyDoc_STRVAR(view_check_doc,
"_view_check(obj) -> bool\n\n\
Is obj re-sendable by reference? An exact _ShmView / _ShmStrView, or a\n\
buffer whose .base chain ends in one over the view's exact bytes at its\n\
wire type (the stage_ref rules).");

static PyObject *pymizu_view_check(PyObject *Py_UNUSED(m), PyObject *obj) {
  mizu_shm *shm = NULL;
  PyObject *view = NULL;
  uint32_t caps = 0;
  const int ok = mizu_py_view_ref_probe(obj, &shm, &view, &caps);
  Py_XDECREF(view);
  return PyBool_FromLong(ok);
}

PyDoc_STRVAR(debug_export_spans_doc,
"_debug_export_spans() -> list[(int, int)]\n\n\
Test-only: the (address, size) spans of the live Arrow export\n\
acquisitions' own mappings, for zero-copy aliasing assertions.");

static PyObject *pymizu_debug_export_spans(PyObject *Py_UNUSED(m),
                                           PyObject *Py_UNUSED(a)) {
  PyObject *out = PyList_New(0);
  if (out == NULL) return NULL;
  while (atomic_flag_test_and_set_explicit(&mizu_debug_span_lock,
                                           memory_order_acquire)) {}
  int n = atomic_load_explicit(&mizu_debug_span_n, memory_order_relaxed);
  for (int i = 0; i < n; i++) {
    PyObject *t = Py_BuildValue("(nn)",
                                (Py_ssize_t) mizu_debug_spans[i].base,
                                (Py_ssize_t) mizu_debug_spans[i].size);
    if (t == NULL || PyList_Append(out, t) < 0) {
      Py_XDECREF(t);
      Py_DECREF(out);
      out = NULL;
      break;
    }
    Py_DECREF(t);
  }
  atomic_flag_clear_explicit(&mizu_debug_span_lock, memory_order_release);
  return out;
}

// Arrow export (the view's __arrow_c_array__) ------------------------------------

void mizu_py_arrow_schema_release(ArrowSchema *s) {
  s->release = NULL;   /* the format is a string literal; nothing to free */
}

void mizu_py_arrow_array_release(ArrowArray *a) {
  mizu_py_arrow_loan *loan = (mizu_py_arrow_loan *) a->private_data;
  if (loan != NULL) {
    mizu_py_debug_span_remove(mizu_shm_addr(loan->shm));
    if (loan->zc && loan->pid == mizu_self_pid()) {
      zc_loan counted;
      zc_loan_init(&counted, loan->shm);
      zc_loan_drop(&counted);
    }
    mizu_shm_close(loan->shm, 0);
    free(loan->bits);
    free(loan->valid);
    free(loan);
  }
  free((void *) a->buffers);
  a->buffers = NULL;
  a->private_data = NULL;
  a->release = NULL;
}

void mizu_py_arrow_schema_cap_free(PyObject *cap) {
  ArrowSchema *s = (ArrowSchema *) PyCapsule_GetPointer(cap, "arrow_schema");
  if (s == NULL) {
    PyErr_Clear();
    return;
  }
  if (s->release != NULL) s->release(s);
  free(s);
}

void mizu_py_arrow_array_cap_free(PyObject *cap) {
  ArrowArray *a = (ArrowArray *) PyCapsule_GetPointer(cap, "arrow_array");
  if (a == NULL) {
    PyErr_Clear();
    return;
  }
  if (a->release != NULL) a->release(a);
  free(a);
}

int mizu_py_arrow_export_alloc(int nbufs, mizu_shm *shm,
                               ArrowSchema **schema_out,
                               ArrowArray **array_out,
                               const void ***buffers_out,
                               mizu_py_arrow_loan **loan_out,
                               PyObject **scap_out, PyObject **acap_out) {
  ArrowSchema *schema = (ArrowSchema *) calloc(1, sizeof(ArrowSchema));
  ArrowArray *array = (ArrowArray *) calloc(1, sizeof(ArrowArray));
  const void **buffers =
    (const void **) calloc((size_t) nbufs, sizeof(void *));
  mizu_py_arrow_loan *loan =
    (mizu_py_arrow_loan *) calloc(1, sizeof(mizu_py_arrow_loan));
  PyObject *scap = schema != NULL ?
    PyCapsule_New(schema, "arrow_schema", mizu_py_arrow_schema_cap_free) :
    NULL;
  PyObject *acap = array != NULL ?
    PyCapsule_New(array, "arrow_array", mizu_py_arrow_array_cap_free) :
    NULL;
  if (scap == NULL || acap == NULL || buffers == NULL || loan == NULL) {
    if (scap == NULL) free(schema);
    if (acap == NULL) free(array);
    Py_XDECREF(scap);
    Py_XDECREF(acap);
    free(buffers);
    free(loan);
    if (!PyErr_Occurred()) PyErr_NoMemory();
    return -1;
  }
  loan->shm = shm;
  loan->pid = mizu_self_pid();
  mizu_py_debug_span_add(mizu_shm_addr(shm), mizu_shm_size(shm));
  *schema_out = schema;
  *array_out = array;
  *buffers_out = buffers;
  *loan_out = loan;
  *scap_out = scap;
  *acap_out = acap;
  return 0;
}

int mizu_py_arrow_fill(int tag, const uint8_t *data, int64_t n,
                       int build_valid, mizu_py_arrow_loan *loan,
                       const char **fmt, const void **values,
                       int64_t *null_count) {
  int pack_lgl = 0, want_valid = 0;
  switch (tag) {
  case MIZU_TYPE_LGL:
    *fmt = "b";   /* every Arrow export of LGL is Arrow bool */
    pack_lgl = 1;
    want_valid = 1;
    break;
  case MIZU_TYPE_INT: *fmt = "i"; want_valid = 1; break;
  case MIZU_TYPE_REAL: *fmt = "g"; want_valid = 1; break;
  case MIZU_TYPE_INT64: *fmt = "l"; want_valid = 1; break;
  case MIZU_TYPE_RAW: *fmt = "C"; break;
  default:
    PyErr_SetString(PyExc_TypeError,
                    "pymizu: complex vectors have no standard Arrow type");
    return -1;
  }
  const size_t nb = ((size_t) n + 7) / 8;
  if (pack_lgl) {
    /* the bit-packed values build at export, nulls or not; the lazy
       validity build fuses into the same pass */
    loan->bits = (uint8_t *) calloc(nb != 0 ? nb : 1, 1);
    if (loan->bits == NULL) goto nomem;
    const int32_t *d32 = (const int32_t *) data;
    if (build_valid) {
      loan->valid = (uint8_t *) malloc(nb != 0 ? nb : 1);
      if (loan->valid == NULL) goto nomem;
      memset(loan->valid, 0xFF, nb);
      if (n % 8 != 0)
        loan->valid[nb - 1] &= (uint8_t) ((1u << (n % 8)) - 1);
      int64_t nulls = 0;
      for (int64_t i = 0; i < n; i++) {
        if (d32[i] == MIZU_NA_INT32) {
          nulls++;
          loan->valid[i / 8] &= (uint8_t) ~(1u << (i % 8));
        } else if (d32[i] != 0) {
          loan->bits[i / 8] |= (uint8_t) (1u << (i % 8));
        }
      }
      if (nulls == 0) {
        free(loan->valid);   /* clean: no bitmap */
        loan->valid = NULL;
      } else {
        *null_count = nulls;
      }
    } else {
      /* the section (or known-NA-free) defines the nulls; the pack is
         values only (a null lane's bit is don't-care, Arrow masks it) */
      for (int64_t i = 0; i < n; i++)
        if (d32[i] != 0) loan->bits[i / 8] |= (uint8_t) (1u << (i % 8));
    }
    *values = loan->bits;
  } else {
    *values = data;
    if (want_valid && build_valid) {
      /* scan-only for INT/INT64/REAL: the values stay the region's pages;
         the optimistically allocated bitmap is freed when clean. */
      loan->valid = (uint8_t *) malloc(nb != 0 ? nb : 1);
      if (loan->valid == NULL) goto nomem;
      memset(loan->valid, 0xFF, nb);
      if (n % 8 != 0)
        loan->valid[nb - 1] &= (uint8_t) ((1u << (n % 8)) - 1);
      int64_t nulls =
        (int64_t) mizu_na_build(tag, loan->valid, data, (uint64_t) n, 0);
      if (nulls == 0) {
        free(loan->valid);
        loan->valid = NULL;
      } else {
        *null_count = nulls;
      }
    }
  }
  return 0;
nomem:
  PyErr_NoMemory();
  return -1;
}

PyDoc_STRVAR(arrow_c_array_doc,
"__arrow_c_array__(requested_schema=None) -> (schema capsule, array capsule)\n\n\
Export the view through the Arrow C Data Interface: any Arrow consumer\n\
(pyarrow, polars, duckdb) wraps the shared pages zero-copy. The export\n\
holds its own mapping and refcount loan, released by the consumer's\n\
release callback. A logical exports as Arrow bool with a validity bitmap\n\
(the bit-packed values built at export); an integer, int64 or double\n\
exports with a validity bitmap when NAs are present — R's sentinels\n\
become Arrow nulls: NA_real_ exports as an Arrow null, NaN stays a\n\
value; np.asarray keeps the NaN payload.");

static PyObject *view_arrow_c_array(PyObject *obj, PyObject *args,
                                    PyObject *kw) {
  static char *kwlist[] = {"requested_schema", NULL};
  PyObject *requested = Py_None;
  if (!PyArg_ParseTupleAndKeywords(args, kw, "|O:__arrow_c_array__",
                                   kwlist, &requested))
    return NULL;
  /* requested_schema is ignored: the view has exactly one Arrow
     representation per wire type, so the spec's sanctioned fallback for
     an unsupported-but-compatible request — the default export — is the
     only answer. The capsule is borrowed; never released here. */
  MizuShmView *v = (MizuShmView *) obj;
  if (v->owner == NULL) {
    PyErr_SetString(MizuError, "pymizu: the view has no region");
    return NULL;
  }
  /* a fresh mapping of the same region (pages shared); the counted add
     rides the open. Cannot fail while the view lives — its own loan
     keeps the region lent and its name resolvable — unless a dead
     producer's force-reclaim unlinked the name: then a clean MizuError
     (the view itself keeps working; its mapping survives unlink). */
  mizu_shm *shm;
  if (mizu_shm_open_view(&shm, mizu_shm_name(v->owner->shm)) != MIZU_OK) {
    raise_tls();
    return NULL;
  }
  zc_loan open_loan;
  zc_loan_init(&open_loan, shm);
  /* capsule-wrap each struct immediately, then attach at once: on any
     error the destructors clean up through release — the structs, the
     buffers array, the loan, the mapping, and the zc count are never
     freed by hand once wrapped */
  ArrowSchema *schema;
  ArrowArray *array;
  const void **buffers;
  mizu_py_arrow_loan *loan;
  PyObject *scap, *acap;
  if (mizu_py_arrow_export_alloc(2, shm, &schema, &array, &buffers,
                                 &loan, &scap, &acap) < 0) {
    zc_loan_drop(&open_loan);
    mizu_shm_close(shm, 0);
    return NULL;
  }
  loan->zc = 1;
  zc_loan_disarm(&open_loan);
  array->private_data = loan;
  array->buffers = buffers;
  array->release = mizu_py_arrow_array_release;
  const uint8_t *base = (const uint8_t *) mizu_shm_addr(shm);
  /* a tree-borrowed view's data lives mid-region: rebase the leaf span
     onto this mapping (a top-level view's is the MIZH body) */
  const uint8_t *data = base + MIZU_HEADER_SIZE;
  if (v->loan != NULL)
    data = base + (v->data -
                   (const uint8_t *) mizu_shm_addr(v->owner->shm));
  const int64_t n =
    (int64_t) (v->len / (Py_ssize_t) mizu_type_elt_size(v->type));
  /* the validity source: the region's section when present, the lazy
     sentinel build when absent ({0, 0}), none when known-NA-free
     ({0, -1}). A tree leaf reads its own verdict, never the root's. The
     tag gate is the helper's want_valid set. */
  const uint8_t *validity = NULL;
  int64_t null_count = 0;
  int build_valid = 0;
  if (v->type == MIZU_TYPE_LGL || v->type == MIZU_TYPE_INT ||
      v->type == MIZU_TYPE_INT64 || v->type == MIZU_TYPE_REAL) {
    if (v->loan != NULL) {
      if (v->validity.bitmap != NULL) {
        validity = base + (v->validity.bitmap -
                           (const uint8_t *) mizu_shm_addr(v->owner->shm));
        null_count = v->validity.nulls;
      } else if (v->validity.nulls == 0) {
        /* the memoized clean verdict skips the sentinel scan on
           re-exports (the region is final while the view lives) */
        build_valid = v->na_state != NA_FREE;
      }
    } else {
      int64_t voff, vcount;
      memcpy(&voff, base + MIZU_HDR_VALID_OFF, 8);
      memcpy(&vcount, base + MIZU_HDR_VALID_COUNT, 8);
      if (voff > 0) {
        validity = base + voff;
        null_count = vcount;
      } else if (vcount == 0) {
        build_valid = v->na_state != NA_FREE;
      }
    }
  }
  const char *fmt;
  const void *values;
  if (mizu_py_arrow_fill(v->type, data, n, build_valid, loan,
                         &fmt, &values, &null_count) < 0) {
    Py_DECREF(scap);
    Py_DECREF(acap);
    return NULL;
  }
  if (build_valid && null_count == 0) v->na_state = NA_FREE;
  buffers[0] = validity != NULL ? validity : loan->valid;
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

/* The validity section's verdict, no data read: NA_FREE known-NA-free,
   NA_PRESENT with *bitmap the section, NA_UNKNOWN absent — the fallback-scan
   state (to_numpy's rule, read off the region before any scan). A
   tree-borrowed view reads its leaf's own verdict: the region root's
   words belong to a different layout (an MIZL table, not this leaf's
   bitmap). */
static mizu_py_na_verdict view_valid_section(const MizuShmView *v,
                                             const uint8_t **bitmap) {
  if (v->loan != NULL) {
    if (v->validity.bitmap != NULL) {
      if (bitmap != NULL) *bitmap = v->validity.bitmap;
      return v->validity.nulls == 0 ? NA_FREE : NA_PRESENT;
    }
    return v->validity.nulls == -1 ? NA_FREE : NA_UNKNOWN;
  }
  const uint8_t *base = (const uint8_t *) mizu_shm_addr(v->owner->shm);
  int64_t voff, vcount;
  memcpy(&voff, base + MIZU_HDR_VALID_OFF, 8);
  memcpy(&vcount, base + MIZU_HDR_VALID_COUNT, 8);
  if (voff > 0) {
    if (bitmap != NULL) *bitmap = base + voff;
    return vcount == 0 ? NA_FREE : NA_PRESENT;
  }
  return vcount == -1 ? NA_FREE : NA_UNKNOWN;
}

/* LGL: a bool_ copy when NA-free — on {0, 0} the scan fuses into the
   conversion copy, and a detected INT_MIN discards it and reverts to the
   int32 view (the cached verdict settles repeat calls). */
static PyObject *view_lgl_to_numpy(MizuShmView *v, int64_t n) {
  const uint8_t *bitmap = NULL;
  mizu_py_na_verdict sec = view_valid_section(v, &bitmap);
  if (sec == NA_PRESENT || v->na_state == NA_PRESENT) {
    Py_INCREF(v);
    return view_to_object_steal((PyObject *) v, v->type);
  }
  Py_buffer bv;
  PyObject *arr = numpy_sink(mizu_py_dt_bool, (size_t) n, &bv);
  if (arr == NULL) return NULL;
  const int32_t *s32 = (const int32_t *) v->data;
  uint8_t *d = (uint8_t *) bv.buf;
  int na = 0;
  if (sec == NA_UNKNOWN && v->na_state == NA_UNKNOWN) {
    for (int64_t i = 0; i < n; i++) {
      na |= s32[i] == MIZU_NA_INT32;
      d[i] = s32[i] != 0;
    }
    v->na_state = na ? NA_PRESENT : NA_FREE;
  } else {
    for (int64_t i = 0; i < n; i++) d[i] = s32[i] != 0;
  }
  PyBuffer_Release(&bv);
  if (!na) return arr;
  Py_DECREF(arr);
  Py_INCREF(v);
  return view_to_object_steal((PyObject *) v, v->type);
}

/* INT: the int32 view itself when NA-free, else a float64 copy with
   NA_real_ payloads — positions off the section bitmap when present (no
   element scan), the sentinel test otherwise; every int32 exact in
   float64. */
static PyObject *view_int_to_numpy(MizuShmView *v, int64_t n) {
  const uint8_t *bitmap = NULL;
  mizu_py_na_verdict sec = view_valid_section(v, &bitmap);
  if (sec == NA_FREE || v->na_state == NA_FREE) {
    Py_INCREF(v);
    return view_to_object_steal((PyObject *) v, v->type);
  }
  if (sec == NA_UNKNOWN && v->na_state == NA_UNKNOWN) {
    const int32_t *s32 = (const int32_t *) v->data;
    int na = 0;
    for (int64_t i = 0; i < n; i++)
      if (s32[i] == MIZU_NA_INT32) {
        na = 1;
        break;
      }
    v->na_state = na ? NA_PRESENT : NA_FREE;
    if (!na) {
      Py_INCREF(v);
      return view_to_object_steal((PyObject *) v, v->type);
    }
  }
  Py_buffer fv;
  PyObject *arr = numpy_sink(mizu_py_dt_float64, (size_t) n, &fv);
  if (arr == NULL) return NULL;
  const int32_t *s32 = (const int32_t *) v->data;
  double *fd = (double *) fv.buf;
  const uint64_t na_bits = MIZU_NA_REAL_R_BITS;
  for (int64_t i = 0; i < n; i++) {
    int na = bitmap != NULL ? !(bitmap[i / 8] & (1u << (i % 8)))
                            : s32[i] == MIZU_NA_INT32;
    if (na)
      memcpy(fd + i, &na_bits, 8);
    else
      fd[i] = (double) s32[i];
  }
  PyBuffer_Release(&fv);
  return arr;
}

PyDoc_STRVAR(view_to_numpy_doc,
"to_numpy() -> numpy.ndarray\n\n\
The view as a numpy array under the copied-read NA rules: a logical\n\
reads as bool_ when NA-free (the int32 view otherwise), an integer as\n\
float64 with R's NA_real_ payload when NAs are present (the int32 view\n\
otherwise), an int64 is always the int64 view, warning on an NA verdict\n\
(.to_arrow() is the NA-honest accessor). NA-freeness rides the region's\n\
validity section before any data scan; the {0, 0} fallback scan's\n\
verdict is cached on the view. Every other wire type is the zero-copy\n\
view itself.");

static PyObject *view_to_numpy(PyObject *obj, PyObject *Py_UNUSED(dummy)) {
  MizuShmView *v = (MizuShmView *) obj;
  if (numpy_module() == NULL) {
    PyErr_SetString(PyExc_ImportError, "pymizu: to_numpy() requires numpy");
    return NULL;
  }
  const int64_t n =
    (int64_t) (v->len / (Py_ssize_t) mizu_type_elt_size(v->type));
  if (v->type == MIZU_TYPE_LGL) return view_lgl_to_numpy(v, n);
  if (v->type == MIZU_TYPE_INT) return view_int_to_numpy(v, n);
  if (v->type == MIZU_TYPE_INT64) {
    mizu_py_na_verdict sec = view_valid_section(v, NULL);
    int has_na;
    if (sec != NA_UNKNOWN) {
      has_na = sec == NA_PRESENT;
    } else {
      if (v->na_state == NA_UNKNOWN) {
        const int64_t *s64 = (const int64_t *) v->data;
        int na = 0;
        for (int64_t i = 0; i < n; i++)
          if (s64[i] == MIZU_NA_INT64) {
            na = 1;
            break;
          }
        v->na_state = na ? NA_PRESENT : NA_FREE;
      }
      has_na = v->na_state == NA_PRESENT;
    }
    if (has_na &&
        PyErr_WarnEx(PyExc_UserWarning,
                     "pymizu: an int64 view carries NA values, which numpy "
                     "int64 cannot represent: they read as -2^63 (use "
                     ".to_arrow() for the NA-honest form)", 1) < 0)
      return NULL;
  }
  Py_INCREF(v);
  return view_to_object_steal((PyObject *) v, v->type);
}

PyDoc_STRVAR(view_to_arrow_doc,
"to_arrow() -> (schema capsule, array capsule)\n\n\
The Arrow C Data Interface export, re-exposed as a named method —\n\
identical to __arrow_c_array__().");

static PyMethodDef view_methods[] = {
  {"__arrow_c_array__", (PyCFunction)(void (*)(void)) view_arrow_c_array,
   METH_VARARGS | METH_KEYWORDS, arrow_c_array_doc},
  {"to_arrow", (PyCFunction)(void (*)(void)) view_arrow_c_array,
   METH_VARARGS | METH_KEYWORDS, view_to_arrow_doc},
  {"to_numpy", (PyCFunction)(void (*)(void)) view_to_numpy, METH_NOARGS,
   view_to_numpy_doc},
  {NULL, NULL, 0, NULL}
};

static Py_ssize_t view_length(PyObject *self) {
  MizuShmView *v = (MizuShmView *) self;
  return (Py_ssize_t) ((size_t) v->len / mizu_type_elt_size(v->type));
}

static PySequenceMethods view_as_sequence = {
  .sq_length = view_length,
};

static PyBufferProcs view_as_buffer = {
  .bf_getbuffer = view_getbuffer,
  .bf_releasebuffer = NULL,
};

static PyTypeObject MizuShmViewType = {
  PyVarObject_HEAD_INIT(NULL, 0)
  .tp_name = "_pymizu._ShmView",
  .tp_basicsize = sizeof(MizuShmView),
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_doc = "A zero-copy view over a shared-memory region (buffer exporter).",
  .tp_dealloc = (destructor) view_dealloc,
  .tp_as_buffer = &view_as_buffer,
  .tp_as_sequence = &view_as_sequence,
  .tp_getset = view_getset,
  .tp_methods = view_methods,
};

// Region-backed string views (MIZS) ----------------------------------------------

static void strview_dealloc(MizuShmStrView *self) {
  Py_XDECREF(self->labels);
  view_owner_release(self->owner, self->loan, self->pid);
  MizuShmStrViewType.tp_free((PyObject *) self);
}

static PyObject *strview_get_labels(MizuShmStrView *sv) {
  if (sv->labels == NULL) {
    sv->labels = mizu_py_string_labels_read(sv->attrs, sv->attrs_size,
                                            (uint64_t) sv->n);
    if (sv->labels == NULL) return NULL;
    sv->labels_valid = 1;
  }
  return sv->labels;
}

static PyObject *strview_label(PyObject *obj, int index) {
  MizuShmStrView *sv = (MizuShmStrView *) obj;
  PyObject *labels = strview_get_labels(sv);
  if (labels == NULL) return NULL;
  return Py_NewRef(PyTuple_GET_ITEM(labels, index));
}

static PyObject *strview_names(PyObject *obj, void *Py_UNUSED(closure)) {
  return strview_label(obj, 0);
}

static PyObject *strview_dim(PyObject *obj, void *Py_UNUSED(closure)) {
  return strview_label(obj, 1);
}

static PyObject *strview_dimnames(PyObject *obj, void *Py_UNUSED(closure)) {
  return strview_label(obj, 2);
}

static PyObject *strview_axis_names(PyObject *obj, void *Py_UNUSED(closure)) {
  return strview_label(obj, 3);
}

/* The per-element span check, fused into every read loop. */
static int strview_span(const MizuShmStrView *sv, int64_t i, int64_t *lo,
                        int64_t *hi) {
  *lo = sv->offsets[i];
  *hi = sv->offsets[i + 1];
  return *lo >= 0 && *hi >= *lo && *hi <= sv->str_bytes;
}

PyDoc_STRVAR(strview_to_list_doc,
"to_list() -> list[str | None]\n\n\
Materialize the strings: the one copy the view makes, an explicit one.\n\
Labeled views return a StringVector carrying every label; other views return\n\
a plain list. NA elements read as None. A latin1/bytes-marked element declines (the\n\
sender's MIZS filter keeps one off this path — a defense), as does an\n\
element that is not valid UTF-8.");

static PyObject *strview_to_list(PyObject *obj, PyObject *Py_UNUSED(dummy)) {
  MizuShmStrView *sv = (MizuShmStrView *) obj;
  PyObject *labels = NULL;
  if (sv->attrs_size != 0) {
    labels = strview_get_labels(sv);
    if (labels == NULL) return NULL;
  }
  PyObject *out = PyList_New((Py_ssize_t) sv->n);
  if (out == NULL) return NULL;
  for (int64_t i = 0; i < sv->n; i++) {
    PyObject *s = NULL;
    if (sv->validity[i / 8] & (1u << (i % 8))) {
      int64_t lo, hi;
      unsigned enc = sv->encoding[i];
      if (!strview_span(sv, i, &lo, &hi)) {
        PyErr_SetString(MizuError,
                        "pymizu: invalid string data in shared region");
      } else if (enc == MIZU_CE_LATIN1 || enc == MIZU_CE_BYTES) {
        PyErr_Format(MizuError,
                     "pymizu: string %lld has an encoding that does not "
                     "cross (latin1/bytes)", (long long) i);
      } else {
        /* CE_UTF8 and CE_NATIVE both decode as UTF-8 (a native-marked
           element the sender admitted is UTF-8-validated there; the strict
           decode below is the defense) */
        s = PyUnicode_FromStringAndSize((const char *) sv->data + lo,
                                        (Py_ssize_t) (hi - lo));
      }
      if (s == NULL) {
        Py_DECREF(out);
        return NULL;
      }
    } else {
      s = Py_None;
      Py_INCREF(s);
    }
    PyList_SET_ITEM(out, (Py_ssize_t) i, s);
  }
  if (labels == NULL) return out;
  PyObject *wrapped = mizu_py_stringvector_attach(out, labels);
  Py_DECREF(out);
  return wrapped;
}

PyObject *mizu_py_strview_materialize(PyObject *obj) {
  if (Py_TYPE(obj) != &MizuShmStrViewType) return NULL;
  return strview_to_list(obj, NULL);
}

PyDoc_STRVAR(strview_arrow_c_array_doc,
"__arrow_c_array__(requested_schema=None) -> (schema capsule, array capsule)\n\n\
Export the strings through the Arrow C Data Interface as large_utf8:\n\
the validity bitmap, the i64 offsets and the packed bytes are Arrow's\n\
three buffers, handed over in place (zero-copy) on the export's own\n\
mapping and refcount loan. Every element must be UTF-8-marked; a\n\
latin1/bytes element declines the export, naming its index.");

static PyObject *strview_arrow_c_array(PyObject *obj, PyObject *args,
                                       PyObject *kw) {
  static char *kwlist[] = {"requested_schema", NULL};
  PyObject *requested = Py_None;
  if (!PyArg_ParseTupleAndKeywords(args, kw, "|O:__arrow_c_array__",
                                   kwlist, &requested))
    return NULL;
  /* requested_schema ignored — the one Arrow representation, as for the
     MIZH view's export */
  MizuShmStrView *sv = (MizuShmStrView *) obj;
  if (sv->owner == NULL) {
    PyErr_SetString(MizuError, "pymizu: the view has no region");
    return NULL;
  }
  /* one fused pass ahead of the export: span bounds and encoding bytes
     (the consumer reads the buffers unguarded), UTF-8-validating
     CE_NATIVE spans, the null count */
  int64_t null_count = 0;
  for (int64_t i = 0; i < sv->n; i++) {
    if (!(sv->validity[i / 8] & (1u << (i % 8)))) {
      null_count++;
      continue;
    }
    int64_t lo, hi;
    unsigned enc = sv->encoding[i];
    if (!strview_span(sv, i, &lo, &hi)) {
      PyErr_SetString(MizuError,
                      "pymizu: invalid string data in shared region");
      return NULL;
    }
    if (enc == MIZU_CE_LATIN1 || enc == MIZU_CE_BYTES) {
      PyErr_Format(MizuError,
                   "pymizu: string %lld has an encoding that does not cross "
                   "to Arrow (latin1/bytes)", (long long) i);
      return NULL;
    }
    if (enc == MIZU_CE_NATIVE &&
        !mizu_ix_utf8_valid(sv->data + lo, (size_t) (hi - lo))) {
      PyErr_Format(MizuError,
                   "pymizu: string %lld is not valid UTF-8", (long long) i);
      return NULL;
    }
  }
  mizu_shm *shm;
  if (mizu_shm_open_view(&shm, mizu_shm_name(sv->owner->shm)) != MIZU_OK) {
    raise_tls();
    return NULL;
  }
  zc_loan open_loan;
  zc_loan_init(&open_loan, shm);
  ArrowSchema *schema;
  ArrowArray *array;
  const void **buffers;
  mizu_py_arrow_loan *loan;
  PyObject *scap, *acap;
  if (mizu_py_arrow_export_alloc(3, shm, &schema, &array, &buffers,
                                 &loan, &scap, &acap) < 0) {
    zc_loan_drop(&open_loan);
    mizu_shm_close(shm, 0);
    return NULL;
  }
  loan->zc = 1;
  zc_loan_disarm(&open_loan);
  mizu_mizs_geom g = mizu_mizs_geometry(sv->n);
  const uint8_t *block =
    (const uint8_t *) mizu_shm_addr(shm) + MIZU_HEADER_SIZE;
  if (sv->loan != NULL)   /* a tree leaf's block lives mid-region */
    block = (const uint8_t *) mizu_shm_addr(shm) +
      (sv->validity - g.validity -
       (const uint8_t *) mizu_shm_addr(sv->owner->shm));
  schema->format = "U";   /* large_utf8 */
  schema->release = mizu_py_arrow_schema_release;
  array->length = sv->n;
  array->null_count = null_count;
  array->n_buffers = 3;
  array->buffers = buffers;
  buffers[0] = block + g.validity;
  buffers[1] = block + g.offsets;
  buffers[2] = block + g.data;
  array->private_data = loan;
  array->release = mizu_py_arrow_array_release;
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

PyDoc_STRVAR(strview_to_arrow_doc,
"to_arrow() -> (schema capsule, array capsule)\n\n\
The Arrow C Data Interface export, re-exposed as a named method —\n\
identical to __arrow_c_array__().");

static Py_ssize_t strview_length(PyObject *self) {
  return (Py_ssize_t) ((MizuShmStrView *) self)->n;
}

static PySequenceMethods strview_as_sequence = {
  .sq_length = strview_length,
};

static PyMethodDef strview_methods[] = {
  {"to_list", (PyCFunction)(void (*)(void)) strview_to_list, METH_NOARGS,
   strview_to_list_doc},
  {"__arrow_c_array__", (PyCFunction)(void (*)(void)) strview_arrow_c_array,
   METH_VARARGS | METH_KEYWORDS, strview_arrow_c_array_doc},
  {"to_arrow", (PyCFunction)(void (*)(void)) strview_arrow_c_array,
   METH_VARARGS | METH_KEYWORDS, strview_to_arrow_doc},
  {NULL, NULL, 0, NULL}
};

static PyObject *strview_refcount(PyObject *obj, void *Py_UNUSED(closure)) {
  return view_zc_refcount(((MizuShmStrView *) obj)->owner);
}

static PyObject *strview_flags(PyObject *obj, void *Py_UNUSED(closure)) {
  return view_zc_flags(((MizuShmStrView *) obj)->owner);
}

static PyGetSetDef strview_getset[] = {
  {"refcount", strview_refcount, NULL,
   "The region's cross-process view refcount (introspection).", NULL},
  {"flags", strview_flags, NULL,
   "The region's zero-copy flags word (bit 0: REFHELD; introspection).",
   NULL},
  {"names", strview_names, NULL, "Element names, or None.", NULL},
  {"dim", strview_dim, NULL, "Column-major dimensions, or None.", NULL},
  {"dimnames", strview_dimnames, NULL, "Axis labels, or None.", NULL},
  {"axis_names", strview_axis_names, NULL, "Dimnames names, or None.", NULL},
  {NULL, NULL, NULL, NULL, NULL}
};

static PyTypeObject MizuShmStrViewType = {
  PyVarObject_HEAD_INIT(NULL, 0)
  .tp_name = "_pymizu._ShmStrView",
  .tp_basicsize = sizeof(MizuShmStrView),
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_doc = "A zero-copy string view over a shared-memory region (MIZS).",
  .tp_dealloc = (destructor) strview_dealloc,
  .tp_as_sequence = &strview_as_sequence,
  .tp_methods = strview_methods,
  .tp_getset = strview_getset,
};

/* The string view constructor over a string block (a region's or an
   MIZL leaf's): the O(1) end-offset check, then the wrap. loan is the
   tree-borrow anchor (NULL for a top-level view — its dealloc then subs
   the region loan itself). NULL with an exception set. */
static PyObject *strview_new(MizuShmOwner *owner, PyObject *loan,
                             const uint8_t *block, int64_t n,
                             int64_t str_bytes, const uint8_t *attrs,
                             size_t attrs_size) {
  mizu_mizs_geom g = mizu_mizs_geometry(n);
  const uint8_t *offs = block + g.offsets;
  int64_t first, last;
  memcpy(&first, offs, 8);
  memcpy(&last, offs + 8 * n, 8);
  if (n < 0 || str_bytes < 0 || first != 0 || last < 0 ||
      last > str_bytes) {
    PyErr_SetString(MizuError, "pymizu: corrupt payload slot");
    return NULL;
  }
  MizuShmStrView *sv =
    (MizuShmStrView *) MizuShmStrViewType.tp_alloc(&MizuShmStrViewType, 0);
  if (sv == NULL) return NULL;
  Py_INCREF(owner);
  sv->owner = owner;
  sv->validity = block + g.validity;
  sv->offsets = (const int64_t *) (block + g.offsets);
  sv->encoding = block + g.encoding;
  sv->data = block + g.data;
  sv->n = n;
  sv->str_bytes = str_bytes;
  sv->attrs = attrs_size != 0 ? attrs : NULL;
  sv->attrs_size = attrs_size;
  sv->labels = NULL;
  sv->labels_valid = 0;
  sv->loan = NULL;
  if (loan != NULL) {
    Py_INCREF(loan);
    sv->loan = loan;
  }
  sv->pid = mizu_self_pid();
  return (PyObject *) sv;
}

/* Validate the MIZS header at the region base and wrap it as a string
   view. aux != 0 (the SHM_VEC wire form) cross-checks the staged type and
   exact byte count against the header. The attribute blob stays borrowed
   for lazy label validation and decode. On failure the exception is set
   here and the caller subs the loan. */
static PyObject *strview_wrap(MizuShmOwner *owner, uint64_t aux) {
  mizu_shm *shm = owner->shm;
  const uint8_t *base = (const uint8_t *) mizu_shm_addr(shm);
  size_t size = mizu_shm_size(shm);
  int64_t n = 0, block = 0, attrs = 0;
  if (mizu_mizs_check(base, size, &n, &block, &attrs) != 0)
    goto corrupt;
  if (aux != 0 &&
      ((uint32_t) mizu_aux_type(aux) != (uint32_t) MIZU_TYPE_STR ||
       mizu_aux_hi(aux) !=
         (uint64_t) ((int64_t) MIZU_HEADER_SIZE + block + attrs)))
    goto corrupt;
  return strview_new(owner, NULL, base + MIZU_HEADER_SIZE, n,
                     block - mizu_mizs_geometry(n).data,
                     base + MIZU_HEADER_SIZE + block, (size_t) attrs);
corrupt:
  PyErr_SetString(MizuError, "pymizu: corrupt payload slot");
  return NULL;
}

// Tree-borrow constructors (the MIZL walk's, via pyinterop.h) ---------------------

/* A borrowed atomic view (an MIZL leaf or a path-REF target): the anchor
   holds the tree's one loan. The user object is the numpy frombuffer
   wrap, as for a top-level view. */
PyObject *mizu_py_view_borrow_raw(PyObject *owner_obj, PyObject *loan,
                                  uint8_t *data, Py_ssize_t len, int type,
                                  mizu_py_validity validity) {
  MizuShmOwner *owner = (MizuShmOwner *) owner_obj;
  MizuShmView *v = (MizuShmView *) MizuShmViewType.tp_alloc(&MizuShmViewType, 0);
  if (v == NULL) return NULL;
  Py_INCREF(owner);
  v->owner = owner;
  v->data = data;
  v->len = len;
  v->type = type;
  v->validity = validity;
  v->loan = NULL;
  Py_INCREF(loan);
  v->loan = loan;
  v->pid = mizu_self_pid();
  return (PyObject *) v;
}

PyObject *mizu_py_view_borrow(PyObject *owner_obj, PyObject *loan,
                              uint8_t *data, Py_ssize_t len, int type,
                              mizu_py_validity validity) {
  PyObject *v = mizu_py_view_borrow_raw(owner_obj, loan, data, len, type,
                                        validity);
  return v == NULL ? NULL : view_to_object_steal(v, type);
}

PyObject *mizu_py_strview_borrow(PyObject *owner_obj, PyObject *loan,
                                 const uint8_t *block, int64_t n,
                                 int64_t str_bytes, const uint8_t *attrs,
                                 size_t attrs_size) {
  return strview_new((MizuShmOwner *) owner_obj, loan, block, n, str_bytes,
                     attrs, attrs_size);
}

/* A remote column's to_dict wrap (pyinterop.h): the frame's anchor covers
   another region, so the view rides a fresh open of the referenced one —
   its own counted add, the loan subbing at the view's death — with the
   column's pointers rebased off the hold's mapping. */
PyObject *mizu_py_view_borrow_remote(mizu_shm *hold, uint8_t *values,
                                     mizu_py_validity validity,
                                     Py_ssize_t len, int type) {
  mizu_shm *shm;
  if (mizu_shm_open_view(&shm, hold->name) != MIZU_OK) {
    PyErr_Format(MizuError, "pymizu: shared memory region not found: '%s'",
                 hold->name);
    return NULL;
  }
  zc_loan open_loan;
  zc_loan_init(&open_loan, shm);
  PyObject *owner = (PyObject *) owner_new(shm);
  if (owner == NULL) {
    zc_loan_drop(&open_loan);
    mizu_shm_close(shm, 0);
    return NULL;
  }
  PyObject *loan = loan_new((MizuShmOwner *) owner);
  if (loan == NULL) {
    zc_loan_drop(&open_loan);
    Py_DECREF(owner);
    return NULL;
  }
  zc_loan_disarm(&open_loan);
  uint8_t *rbase = (uint8_t *) mizu_shm_addr(shm);
  const uint8_t *hbase = (const uint8_t *) mizu_shm_addr(hold);
  const uint8_t *rvalid = validity.bitmap != NULL ?
    rbase + (validity.bitmap - hbase) : NULL;
  PyObject *out = mizu_py_view_borrow(
    owner, loan, rbase + (values - (uint8_t *) hbase), len, type,
    mizu_py_validity_section(rvalid, validity.nulls));
  Py_DECREF(loan);
  Py_DECREF(owner);
  return out;
}

mizu_shm *mizu_py_loan_shm(PyObject *loan) {
  MizuShmLoan *l = (MizuShmLoan *) loan;
  return l->owner != NULL ? l->owner->shm : NULL;
}

PyObject *mizu_py_loan_owner_borrowed(PyObject *loan) {
  MizuShmLoan *l = (MizuShmLoan *) loan;
  return (PyObject *) l->owner;   /* borrowed */
}

static PyObject *numpy_module(void) {
  if (!mizu_numpy_probed) {
    mizu_numpy_probed = 1;
    PyObject *np = PyImport_ImportModule("numpy");
    if (np == NULL) {
      PyErr_Clear();
      np = Py_None;
      Py_INCREF(Py_None);
    }
    mizu_numpy = np;
  }
  return mizu_numpy == Py_None ? NULL : mizu_numpy;
}

int mizu_py_numpy_loaded(void) {
  return mizu_numpy_probed && mizu_numpy != NULL && mizu_numpy != Py_None;
}

/* The user-facing object over the exporter: a numpy array from
   np.frombuffer when numpy is present (zero-copy; the array's base pins
   the exporter), else the view itself — a read-only buffer exporter
   (memoryview() and np.frombuffer() accept it) that also carries the
   __arrow_c_array__ dunder. Steals the view reference. */
static PyObject *view_to_object_steal(PyObject *view, int type) {
  static PyObject *frombuffer_fn;   /* np.frombuffer, resolved on first wrap */
  PyObject *np = numpy_module();
  if (np != NULL) {
    PyObject *dt;
    switch (type) {
    case MIZU_TYPE_REAL: dt = mizu_py_dt_float64; break;
    case MIZU_TYPE_INT:
    case MIZU_TYPE_LGL: dt = mizu_py_dt_int32; break;
    case MIZU_TYPE_INT64: dt = mizu_py_dt_int64; break;
    case MIZU_TYPE_CPLX: dt = mizu_py_dt_complex128; break;
    case MIZU_TYPE_RAW: dt = mizu_py_dt_uint8; break;
    default:
      PyErr_Format(MizuError, "pymizu: unknown wire type %d", type);
      Py_DECREF(view);
      return NULL;
    }
    if (frombuffer_fn == NULL) {
      frombuffer_fn = PyObject_GetAttrString(np, "frombuffer");
      if (frombuffer_fn == NULL) PyErr_Clear();   /* fall back to the view */
    }
    if (frombuffer_fn != NULL) {
      /* the dtype positional: no tuple/kwargs temporaries */
      PyObject *a[2] = {view, dt};
      PyObject *arr = PyObject_Vectorcall(frombuffer_fn, a, 2, NULL);
      if (arr != NULL) {
        Py_DECREF(view);
        return arr;
      }
      PyErr_Clear();   /* fall back to the view itself */
    }
  }
  return view;
}

/* The MIZL branch: the generic tree wrap (the region-backed homes —
   plain list / dict / Frame). The walk and the shape decision live in
   interop.c (the attr machinery and the Frame are there); the one zc
   loan rides a _ShmLoan anchor the tree's element views keep alive.
   aux != 0 cross-checks the staged type (VECSXP) and bounds the used
   byte count. On failure the loan anchor's dealloc subs the open's
   counted add; NULL with an exception. */
static PyObject *tree_wrap_region(MizuShmOwner *owner, uint64_t aux,
                                  zc_loan *open_loan) {
  mizu_shm *shm = owner->shm;
  const uint8_t *base = (const uint8_t *) mizu_shm_addr(shm);
  size_t size = mizu_shm_size(shm);
  int64_t n = 0, attrs_off = 0, attrs_size = 0, valid[2];
  if (mizu_mizl_check(base, size, &n, &attrs_off, &attrs_size, valid) != 0)
    goto corrupt;
  if (aux != 0 &&
      ((uint32_t) mizu_aux_type(aux) != (uint32_t) MIZU_TYPE_VEC ||
       mizu_aux_hi(aux) > (uint64_t) size))
    goto corrupt;
  uint32_t flags;
  memcpy(&flags, base + MIZU_HDR_FLAGS_OFF, 4);
  if (flags & MIZU_HDR_FLAG_S4) {
    zc_loan_drop(open_loan);
    PyErr_SetString(MizuError,
                    "pymizu: R S4 list trees do not cross the view tier");
    return NULL;
  }
  /* the loan takes over the open's counted add either way: its dealloc
     subs on a wrap failure, the tree's anchor carries it on success —
     view_wrap_region must not sub again for this branch */
  PyObject *loan = loan_new(owner);
  if (loan == NULL) {
    zc_loan_drop(open_loan);
    return NULL;
  }
  zc_loan_disarm(open_loan);
  PyObject *out =
    pymizu_tree_wrap((PyObject *) owner, loan, base, size, n,
                     attrs_off, attrs_size);
  Py_DECREF(loan);
  return out;
corrupt:
  zc_loan_drop(open_loan);
  PyErr_SetString(MizuError, "pymizu: corrupt payload slot");
  return NULL;
}

/* Validate the layout at the region base and wrap its Python home. aux
   != 0 (the SHM_VEC wire form) cross-checks the staged type and exact byte
   count against the header. Attribute-free MIZH roots wrap as buffers;
   supported attributes take their Python homes, while unsupported shapes
   error rather than drop metadata. Takes over the zc loan on owner's
   mapping (subbed on failure); the owner reference stays the caller's
   throughout. */
static PyObject *view_wrap_region(MizuShmOwner *owner, uint64_t aux) {
  mizu_shm *shm = owner->shm;
  zc_loan open_loan;
  zc_loan_init(&open_loan, shm);
  uint8_t *base = (uint8_t *) mizu_shm_addr(shm);
  int64_t size = (int64_t) mizu_shm_size(shm);
  int type = 0;
  int64_t length = 0;
  const char *err = NULL;
  if (size >= (int64_t) MIZU_HEADER_SIZE) {
    uint32_t magic;
    memcpy(&magic, base, 4);
    if (magic == MIZU_MAGIC_STR) {
      PyObject *sv = strview_wrap(owner, aux);
      if (sv != NULL)
        zc_loan_disarm(&open_loan);
      else
        zc_loan_drop(&open_loan);
      return sv;
    }
    if (magic == MIZU_MAGIC_LIST)
      return tree_wrap_region(owner, aux, &open_loan);
    if (magic == MIZU_MAGIC_TENSOR) {
      mizu_mizt_geom g;
      if (mizu_mizt_check(base, (size_t) size, &g) != 0 ||
          (aux != 0 &&
           ((uint32_t) mizu_aux_type(aux) != (uint32_t) MIZU_TYPE_TENSOR ||
            mizu_aux_hi(aux) != (uint64_t) g.total)))
        goto corrupt;
      PyObject *tv =
        mizu_py_tensor_view_region((PyObject *) owner, NULL, base, &g);
      if (tv == NULL) {
        zc_loan_drop(&open_loan);
        return NULL;
      }
      zc_loan_disarm(&open_loan);
      return mizu_py_tensor_home_steal(tv);
    }
    if (magic != MIZU_MAGIC_VEC) {
      err = "pymizu: unsupported shared-payload layout";
      goto fail;
    }
  }
  /* size, magic, wire type, the extents, the flags word and the validity
     section ride the core's MIZH check; attribute policy stays here */
  int64_t valid[2];
  if (mizu_mizh_check(base, (size_t) size, &type, &length, valid) != 0)
    goto corrupt;
  size_t elt = mizu_type_elt_size(type);
  {
    int64_t attrs;
    memcpy(&attrs, base + 16, 8);
    /* the used-byte total: the validity tail (aligned bitmap) rides the
       aux on a foreign write whose NAs materialized a section */
    size_t used = (size_t) MIZU_HEADER_SIZE + (size_t) length * elt +
      (size_t) attrs;
    if (valid[0] > 0)
      used = MIZU_ALIGN64(used) + ((size_t) length + 7) / 8;
    if (aux != 0 &&
        ((uint32_t) mizu_aux_type(aux) != (uint32_t) type ||
         mizu_aux_hi(aux) != (uint64_t) used))
      goto corrupt;
    if (attrs != 0) {
      /* the attributed root: the blob's shape decision (factor /
         dim / Date / POSIXct, else the no-home error) — a view rides a
         fresh loan anchor whose dealloc subs the open's counted add, a
         copy lets the anchor lapse */
      PyObject *loan = loan_new(owner);
      if (loan == NULL) {
        zc_loan_drop(&open_loan);
        return NULL;
      }
      zc_loan_disarm(&open_loan);
      PyObject *out = mizu_py_atomic_home(
        (PyObject *) owner, loan, type, base + MIZU_HEADER_SIZE, length,
        mizu_py_validity_section(valid[0] > 0 ? base + valid[0] : NULL,
                                 valid[1]),
        base + MIZU_HEADER_SIZE + length * (int64_t) elt,
        (size_t) attrs);
      Py_DECREF(loan);
      return out;
    }
  }
  {
    MizuShmView *v = (MizuShmView *) MizuShmViewType.tp_alloc(&MizuShmViewType, 0);
    if (v == NULL) goto fail;
    Py_INCREF(owner);
    v->owner = owner;
    v->data = base + MIZU_HEADER_SIZE;
    v->len = (Py_ssize_t) length * (Py_ssize_t) elt;
    v->type = type;
    v->validity = mizu_py_validity_lazy();
    v->pid = mizu_self_pid();
    zc_loan_disarm(&open_loan);
    return view_to_object_steal((PyObject *) v, type);
  }
corrupt:
  err = "pymizu: corrupt payload slot";
fail:
  zc_loan_drop(&open_loan);
  if (err == NULL) return PyErr_NoMemory();  /* the tp_alloc failure path */
  PyErr_SetString(MizuError, err);
  return NULL;
}

/* SHM_VEC: the region name in the payload, the staged type and exact byte
   count in aux. The handle's view cache serves repeat opens of a live
   mapping (a hit's counted add mirrors mizu_shm_open_view's); a miss opens
   fresh and inserts. A vanished region is the realistic open failure — the
   consumer-done protocol guarantees the name outlives the frame, so a miss
   means the producer died; propagate via ctx->gone. */
static MizuShmOwner *open_region_owner(const uint8_t *name, uint32_t name_len,
                                       mizu_read_ctx *ctx) {
  if (name_len == 0 || name_len >= MIZU_NAME_MAX ||
      memchr(name, '\0', name_len) != NULL) {
    PyErr_SetString(MizuError, "pymizu: corrupt payload slot");
    return NULL;
  }
  char buf[MIZU_NAME_MAX];
  memcpy(buf, name, name_len);
  buf[name_len] = '\0';
  if (!mizu_name_valid(buf)) {
    PyErr_SetString(MizuError, "pymizu: corrupt payload slot");
    return NULL;
  }
  /* ctx is NULL on the map descriptor's resolve: no cache, no gone signal —
     the open is the counted add either way */
  MizuViewCache *vc = ctx != NULL ? (MizuViewCache *) ctx->binding_ctx : NULL;
  MizuShmOwner *owner = vc != NULL ? view_cache_lookup(vc, buf) : NULL;
  if (owner != NULL) {
    mizu_zc_ref(owner->shm);
    Py_INCREF(owner);
  } else {
    mizu_shm *shm;
    if (mizu_shm_open_view(&shm, buf) != MIZU_OK) {
      if (ctx != NULL) {
        ctx->gone = 1;
      } else {
        PyErr_Format(MizuError,
                     "pymizu: shared memory region not found: '%s'", buf);
      }
      return NULL;
    }
    zc_loan open_loan;
    zc_loan_init(&open_loan, shm);
    owner = owner_new(shm);
    if (owner == NULL) {
      zc_loan_drop(&open_loan);
      mizu_shm_close(shm, 0);
      return NULL;
    }
    if (vc != NULL) view_cache_insert(vc, buf, owner);
    zc_loan_disarm(&open_loan);
  }
  return owner;
}

static PyObject *read_shm_vec(const uint8_t *name, uint32_t name_len,
                              uint64_t aux, mizu_read_ctx *ctx) {
  MizuShmOwner *owner = open_region_owner(name, name_len, ctx);
  if (owner == NULL) return NULL;
  PyObject *r = view_wrap_region(owner, aux);
  Py_DECREF(owner);
  return r;
}

int mizu_py_view_ref_probe(PyObject *obj, mizu_shm **out_shm,
                           PyObject **out_view, uint32_t *out_caps) {
  if (Py_TYPE(obj) == &MizuShmStrViewType) {
    MizuShmStrView *sv = (MizuShmStrView *) obj;
    if (sv->loan == NULL && sv->owner != NULL) {
      if (sv->attrs_size != 0 && sv->labels == NULL && !sv->labels_valid) {
        if (!mizu_py_string_labels_validate(sv->attrs, sv->attrs_size,
                                            (uint64_t) sv->n)) {
          PyErr_Clear();
          return 0;
        }
        sv->labels_valid = 1;
      }
      *out_shm = sv->owner->shm;
      *out_view = obj;
      Py_INCREF(obj);
      *out_caps = MIZU_CAP_MIZS |
        (sv->attrs_size != 0 ? MIZU_CAP_ATTRS | MIZU_CAP_LABELED_STR : 0u);
      return 1;
    }
    return 0;
  }
  if (Py_TYPE(obj) == &MizuShmViewType) {
    MizuShmView *v = (MizuShmView *) obj;
    if (v->loan == NULL && v->owner != NULL) {
      *out_shm = v->owner->shm;
      *out_view = obj;
      Py_INCREF(obj);
      *out_caps = 0;
      return 1;
    }
    return 0;
  }
  if (!PyObject_CheckBuffer(obj)) return 0;
  Py_buffer v;
  if (PyObject_GetBuffer(obj, &v, PyBUF_ND | PyBUF_FORMAT) < 0) {
    PyErr_Clear();
    /* a non-C-contiguous candidate (an F-order echo) rides the strided
       export; the readonly check below still gates */
    if (PyObject_GetBuffer(obj, &v, PyBUF_FULL_RO) < 0) {
      PyErr_Clear();
      return 0;
    }
  }
  int rc = 0;
  if (v.readonly && buf_f_contig(&v)) {
    MizuShmView *view = view_behind(obj);
    if (view != NULL) {
      mizu_shm *shm = view->owner != NULL ? view->owner->shm : NULL;
      if (ref_whole_view_ok(obj, view, shm, &v)) {
        *out_shm = shm;
        *out_view = (PyObject *) view;
        *out_caps = 0;
        rc = 1;
      }
      if (!rc) Py_DECREF(view);
    }
  }
  PyBuffer_Release(&v);
  return rc;
}

/* The terminal leaf's descriptor for a remote-leaf (tag 33) validation:
   a bare name off the root header, a path off the walked directory entry
   (pymizu_tree_ref_path's walk). 0 ok, -1 corrupt. */
typedef struct {
  int64_t length;
  int64_t attrs_size;
  int na_free;
} leaf_desc;

/* A bare-name reference's descriptor off the region's root header (the
   terminus of a whole-region reference): the layout's own length / attrs
   size, and whether the form records known-NA-free — an MIZH header pair
   does; a bare MIZS root and an MIZL root do not. 0 ok, -1 corrupt. */
static int root_descriptor(const uint8_t *base, size_t size, leaf_desc *d) {
  if (size < MIZU_HEADER_SIZE) return -1;
  uint32_t magic;
  memcpy(&magic, base, 4);
  if (magic == MIZU_MAGIC_VEC) {
    int type;
    int64_t n, valid[2], attrs;
    if (mizu_mizh_check(base, size, &type, &n, valid) != 0) return -1;
    memcpy(&attrs, base + 16, 8);
    d->length = n;
    d->attrs_size = attrs;
    d->na_free = mizu_valid_kind(valid) == MIZU_VALIDITY_NA_FREE;
    return 0;
  }
  if (magic == MIZU_MAGIC_STR) {
    int64_t n, block, attrs;
    if (mizu_mizs_check(base, size, &n, &block, &attrs) != 0) return -1;
    d->length = n;
    d->attrs_size = attrs;
    d->na_free = 0;
    return 0;
  }
  if (magic == MIZU_MAGIC_LIST) {
    int64_t n, aoff, attrs, valid[2];
    if (mizu_mizl_check(base, size, &n, &aoff, &attrs, valid) != 0)
      return -1;
    d->length = n;
    d->attrs_size = attrs;
    d->na_free = 0;
    return 0;
  }
  if (magic == MIZU_MAGIC_TENSOR) {
    mizu_mizt_geom g;
    if (mizu_mizt_check(base, size, &g) != 0) return -1;
    d->length = g.numel;
    d->attrs_size = 0;
    d->na_free = 0;
    return 0;
  }
  return -1;
}

static int leaf_descriptor(MizuShmOwner *owner, const char *path,
                           leaf_desc *d) {
  const uint8_t *base = (const uint8_t *) mizu_shm_addr(owner->shm);
  const size_t size = mizu_shm_size(owner->shm);
  if (path == NULL) return root_descriptor(base, size, d);
  if (size < MIZU_HEADER_SIZE) return -1;
  const uint8_t *cur;
  size_t cursz;
  int64_t idx;
  mizu_mizl_entry e;
  if (pymizu_tree_ref_path(base, size, path, &cur, &cursz, &idx, &e) != 0)
    return -1;
  const int32_t tag = e.sexptype & ~(int32_t) MIZU_MIZL_S4;
  d->length = e.length;
  d->attrs_size = e.attrs_size;
  d->na_free = mizu_valid_kind(e.valid) == MIZU_VALIDITY_NA_FREE &&
    (mizu_ext_atomic_tag_ok(tag) || tag == MIZU_MIZL_TAG_REMOTE);
  return 0;
}

int mizu_py_root_descriptor(mizu_shm *shm, int64_t *length,
                            int64_t *attrs, int *na_free) {
  leaf_desc d;
  if (root_descriptor((const uint8_t *) mizu_shm_addr(shm),
                      mizu_shm_size(shm), &d) != 0)
    return -1;
  *length = d.length;
  *attrs = d.attrs_size;
  *na_free = d.na_free;
  return 0;
}

/* The two resolves' shared open: the identifier's name/[i,j,...] split,
   the prefix validation, the owner open (the counted add riding it), and
   a path copied to a NUL-terminated local (*pp NULL for a bare name).
   NULL with an exception. */
static MizuShmOwner *resolve_open(const char *id, size_t id_len,
                                  mizu_read_ctx *ctx, char path[PYMIZU_REF_PATH_MAX],
                                  const char **pp) {
  size_t name_len = 0;
  while (name_len < id_len && id[name_len] != '[') name_len++;
  if (name_len < sizeof(MIZU_PREFIX_LITERAL) - 1 || name_len >= MIZU_NAME_MAX ||
      memcmp(id, MIZU_PREFIX_LITERAL,
             sizeof(MIZU_PREFIX_LITERAL) - 1) != 0) {
    PyErr_SetString(MizuError, "pymizu: corrupt payload slot");
    return NULL;
  }
  MizuShmOwner *owner =
    open_region_owner((const uint8_t *) id, (uint32_t) name_len, ctx);
  if (owner == NULL) return NULL;
  zc_loan open_loan;
  zc_loan_init(&open_loan, owner->shm);
  *pp = NULL;
  if (name_len < id_len) {
    if (id_len - name_len >= PYMIZU_REF_PATH_MAX) {
      zc_loan_drop(&open_loan);
      Py_DECREF(owner);
      PyErr_SetString(MizuError, "pymizu: corrupt payload slot");
      return NULL;
    }
    memcpy(path, id + name_len, id_len - name_len);
    path[id_len - name_len] = '\0';
    *pp = path;
  }
  zc_loan_disarm(&open_loan);
  return owner;
}

/* The two resolves' shared tail: a bare name wraps the region root (the
   same wrap as SHM_VEC), a path resolves through the tree walk to the
   element's wrap (the tree's one loan on its anchor). Consumes the owner
   reference either way. */
static PyObject *resolve_wrap_steal(MizuShmOwner *owner, const char *pp,
                              unsigned depth) {
  zc_loan open_loan;
  zc_loan_init(&open_loan, owner->shm);
  if (pp == NULL) {
    zc_loan_disarm(&open_loan);
    PyObject *out = view_wrap_region(owner, 0);
    Py_DECREF(owner);
    return out;
  }
  PyObject *loan = loan_new(owner);
  if (loan == NULL) {
    zc_loan_drop(&open_loan);
    Py_DECREF(owner);
    return NULL;
  }
  zc_loan_disarm(&open_loan);
  PyObject *out = pymizu_tree_walk_path_depth(
    (PyObject *) owner, loan, (const uint8_t *) mizu_shm_addr(owner->shm),
    mizu_shm_size(owner->shm), pp, depth);
  Py_DECREF(loan);
  Py_DECREF(owner);
  return out;
}

PyObject *mizu_py_view_resolve(const char *id, size_t id_len,
                               mizu_read_ctx *ctx) {
  char path[PYMIZU_REF_PATH_MAX];
  const char *pp;
  MizuShmOwner *owner = resolve_open(id, id_len, ctx, path, &pp);
  if (owner == NULL) return NULL;
  return resolve_wrap_steal(owner, pp, 0);
}

PyObject *mizu_py_view_resolve_tensor(const char *id, size_t id_len,
                                      uint8_t home, mizu_read_ctx *ctx) {
  char path[PYMIZU_REF_PATH_MAX];
  const char *pp;
  MizuShmOwner *owner = resolve_open(id, id_len, ctx, path, &pp);
  if (owner == NULL) return NULL;
  zc_loan open_loan;
  zc_loan_init(&open_loan, owner->shm);
  const uint8_t *base = (const uint8_t *) mizu_shm_addr(owner->shm);
  size_t size = mizu_shm_size(owner->shm);
  mizu_mizt_geom g;
  int tensor = 0;
  if (home <= MIZU_TENSOR_HOME_NUMPY) {
    if (pp == NULL) {
      uint32_t magic = 0;
      if (size >= MIZU_HEADER_SIZE) memcpy(&magic, base, 4);
      tensor = magic == MIZU_MAGIC_TENSOR &&
        mizu_mizt_check(base, size, &g) == 0;
    } else {
      const uint8_t *node;
      int64_t idx;
      mizu_mizl_entry e;
      if (size >= MIZU_HEADER_SIZE &&
          pymizu_tree_ref_path(base, size, pp, &node, &size, &idx, &e) == 0 &&
          e.sexptype == MIZU_TYPE_TENSOR) {
        tensor = mizu_mizl_tensor(node, size, &e, &g) == 0;
        base = node + e.data_offset;
      }
    }
  }
  if (!tensor) PyErr_SetString(MizuError, "pymizu: corrupt payload slot");
  PyObject *loan = tensor ? loan_new(owner) : NULL;
  if (loan == NULL) {
    zc_loan_drop(&open_loan);
    Py_DECREF(owner);
    return NULL;
  }
  zc_loan_disarm(&open_loan);
  if (home != MIZU_TENSOR_HOME_NONE) g.home = home;
  PyObject *view =
    mizu_py_tensor_view_region((PyObject *) owner, loan, base, &g);
  Py_DECREF(loan);
  Py_DECREF(owner);
  return view != NULL ? mizu_py_tensor_home_steal(view) : NULL;
}

/* The remote-leaf (MIZL tag 33) resolve: mizu_py_view_resolve's open and
   wrap, with the referencing entry's claims validated against the
   terminal leaf's descriptor between them — a mismatch declines as a
   corrupt or newer region, the count released before the error (never a
   transient loan on a decline). */
PyObject *mizu_py_view_resolve_checked_depth(const char *id, size_t id_len,
                                             mizu_read_ctx *ctx,
                                             int64_t length,
                                             int64_t attrs_size, int na_claim,
                                             unsigned depth) {
  char path[PYMIZU_REF_PATH_MAX];
  const char *pp;
  MizuShmOwner *owner = resolve_open(id, id_len, ctx, path, &pp);
  if (owner == NULL) return NULL;
  zc_loan open_loan;
  zc_loan_init(&open_loan, owner->shm);
  leaf_desc d;
  if (leaf_descriptor(owner, pp, &d) != 0 || d.length != length ||
      d.attrs_size != attrs_size || (na_claim && !d.na_free)) {
    zc_loan_drop(&open_loan);
    Py_DECREF(owner);
    PyErr_SetString(MizuError, "pymizu: corrupt or newer region (a remote "
                    "leaf's claims do not match the referenced region)");
    return NULL;
  }
  zc_loan_disarm(&open_loan);
  return resolve_wrap_steal(owner, pp, depth);
}

/* Codec read side: strict bounds throughout; anything torn or trailing is
   a corrupt slot. */
static uint32_t codec_get32(const uint8_t **p) {
  uint32_t v = (uint32_t) (*p)[0] | ((uint32_t) (*p)[1] << 8) |
    ((uint32_t) (*p)[2] << 16) | ((uint32_t) (*p)[3] << 24);
  *p += 4;
  return v;
}

static uint64_t codec_get64(const uint8_t **p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; i++) v |= (uint64_t) (*p)[i] << (8 * i);
  *p += 8;
  return v;
}

/* The numpy row's dtype classes and np.array, resolved once and cached
   (the module probe holds numpy for the process lifetime). */
static struct { int type; const char *name; PyObject *cls; }
  np_scalar_types[] = {
    {MIZU_TYPE_RAW, "uint8", NULL},
    {MIZU_TYPE_INT, "int32", NULL},
    {MIZU_TYPE_INT64, "int64", NULL},
    {MIZU_TYPE_REAL, "float64", NULL},
    {MIZU_TYPE_CPLX, "complex128", NULL},
  };

static PyObject *np_scalar_cls(PyObject *np, int type) {
  for (size_t i = 0; i < sizeof(np_scalar_types) / sizeof(np_scalar_types[0]);
       i++) {
    if (np_scalar_types[i].type != type) continue;
    if (np_scalar_types[i].cls == NULL) {
      np_scalar_types[i].cls =
        PyObject_GetAttrString(np, np_scalar_types[i].name);
      if (np_scalar_types[i].cls == NULL) return NULL;
    }
    return Py_NewRef(np_scalar_types[i].cls);
  }
  PYMIZU_ASSERT(!"np_scalar_cls: unmapped wire type");
  return NULL;
}

/* The numpy row's value: the exact-dtype scalar off the payload bytes,
   form 1 the 0-d array of it. Without numpy the Python scalar stands in
   (the documented degradation). NULL with no error is a corrupt type
   byte; NULL with one propagates (the codec reader's discipline). */
static PyObject *numpy_scalar_read(int type, int form, const uint8_t *data) {
  static PyObject *array_fn;   /* np.array, resolved on first 0-d read */
  PyObject *v;
  switch (type) {
  case MIZU_TYPE_RAW:
    v = PyLong_FromLong(data[0]);
    break;
  case MIZU_TYPE_INT: {
    int32_t x;
    memcpy(&x, data, 4);
    v = PyLong_FromLong(x);
    break;
  }
  case MIZU_TYPE_INT64: {
    int64_t x;
    memcpy(&x, data, 8);
    v = PyLong_FromLongLong(x);
    break;
  }
  case MIZU_TYPE_REAL: {
    double x;
    memcpy(&x, data, 8);
    v = PyFloat_FromDouble(x);
    break;
  }
  case MIZU_TYPE_CPLX: {
    double re, im;
    memcpy(&re, data, 8);
    memcpy(&im, data + 8, 8);
    v = PyComplex_FromDoubles(re, im);
    break;
  }
  default:
    return NULL;
  }
  if (v == NULL) return NULL;
  PyObject *np = numpy_module();
  if (np == NULL) return v;
  PyObject *cls = np_scalar_cls(np, type);
  if (cls == NULL) {
    Py_DECREF(v);
    return NULL;
  }
  PyObject *s = PyObject_CallFunctionObjArgs(cls, v, NULL);
  Py_DECREF(cls);
  Py_DECREF(v);
  if (s == NULL || form == 0) return s;
  if (array_fn == NULL) {
    array_fn = PyObject_GetAttrString(np, "array");
    if (array_fn == NULL) {
      Py_DECREF(s);
      return NULL;
    }
  }
  PyObject *arr = PyObject_CallFunctionObjArgs(array_fn, s, NULL);
  Py_DECREF(s);
  return arr;
}

static PyObject *codec_read_scalar(const uint8_t **p, const uint8_t *end) {
  if (*p >= end) return NULL;
  switch (*(*p)++) {
  case PYMIZU_TAG_NONE:
    Py_RETURN_NONE;
  case PYMIZU_TAG_BOOL: {
    if ((size_t) (end - *p) < 1) return NULL;
    int v = *(*p)++;
    if (v > 1) return NULL;
    return PyBool_FromLong(v);
  }
  case PYMIZU_TAG_INT: {
    if ((size_t) (end - *p) < 8) return NULL;
    int64_t v = (int64_t) codec_get64(p);
    return PyLong_FromLongLong(v);
  }
  case PYMIZU_TAG_FLOAT: {
    if ((size_t) (end - *p) < 8) return NULL;
    uint64_t u = codec_get64(p);
    double d;
    memcpy(&d, &u, 8);
    return PyFloat_FromDouble(d);
  }
  case PYMIZU_TAG_STR: {
    if ((size_t) (end - *p) < 4) return NULL;
    uint32_t n = codec_get32(p);
    if ((size_t) (end - *p) < n) return NULL;
    PyObject *s = PyUnicode_DecodeUTF8((const char *) *p, (Py_ssize_t) n,
                                       NULL);
    if (s == NULL) return NULL;
    *p += n;
    return s;
  }
  case PYMIZU_TAG_BYTES: {
    if ((size_t) (end - *p) < 4) return NULL;
    uint32_t n = codec_get32(p);
    if ((size_t) (end - *p) < n) return NULL;
    PyObject *b = PyBytes_FromStringAndSize((const char *) *p,
                                            (Py_ssize_t) n);
    if (b == NULL) return NULL;
    *p += n;
    return b;
  }
  case PYMIZU_TAG_NUMPY: {
    if ((size_t) (end - *p) < 2) return NULL;
    int type = *(*p)++;
    int form = *(*p)++;
    if (form > 1) return NULL;
    size_t elt = mizu_type_elt_size(type);
    if (elt == 0 || (size_t) (end - *p) < elt) return NULL;
    PyObject *s = numpy_scalar_read(type, form, *p);
    if (s != NULL) *p += elt;
    return s;
  }
  }
  return NULL;
}

/* One stream's read state. Its REGION prefix opens the shared region, whose
   entries are then read in order, all under one loan. */
typedef struct {
  mizu_read_ctx *ctx;
  MizuShmOwner *region;
  PyObject *loan;
  int64_t nentries;
  int64_t next;
} codec_reader;

static void codec_reader_clear(codec_reader *rd) {
  Py_CLEAR(rd->loan);
  Py_CLEAR(rd->region);
}

/* 0 with nothing set is a corrupt stream, the frame readers' discipline. */
static int region_open(codec_reader *rd, const uint8_t *name,
                       uint32_t name_len) {
  MizuShmOwner *owner = open_region_owner(name, name_len, rd->ctx);
  if (owner == NULL) return 0;
  zc_loan open_loan;
  zc_loan_init(&open_loan, owner->shm);
  rd->loan = loan_new(owner);
  if (rd->loan == NULL) {
    zc_loan_drop(&open_loan);
    Py_DECREF(owner);
    return 0;
  }
  zc_loan_disarm(&open_loan);
  rd->region = owner;
  int64_t attrs_off, attrs_size, valid[2];
  return mizu_mizl_check(mizu_shm_addr(owner->shm), mizu_shm_size(owner->shm),
                         &rd->nentries, &attrs_off, &attrs_size, valid) == 0;
}

/* The REGION prefix behind the magic byte: the region opened and p moved to
   the stream, which is entry 0's bytes when none follow the name. */
static int region_prefix_read(codec_reader *rd, const uint8_t **p,
                              const uint8_t **end) {
  (*p)++;
  if (*p >= *end) return 0;
  const uint32_t name_len = *(*p)++;
  if ((size_t) (*end - *p) < name_len || !region_open(rd, *p, name_len))
    return 0;
  *p += name_len;
  if (*p < *end) return 1;
  const uint8_t *base = (const uint8_t *) mizu_shm_addr(rd->region->shm);
  mizu_mizl_entry e;
  if (mizu_mizl_elem(base, mizu_shm_size(rd->region->shm), rd->next++,
                     &e) != 0 ||
      e.sexptype != MIZU_TYPE_RAW || e.attrs_size != 0 ||
      e.length != e.data_size || e.length == 0)
    return 0;
  *p = base + e.data_offset;
  *end = *p + e.data_size;
  return 1;
}

static PyObject *region_next(codec_reader *rd) {
  if (rd->next >= rd->nentries) return NULL;
  const uint8_t *base = (const uint8_t *) mizu_shm_addr(rd->region->shm);
  const size_t size = mizu_shm_size(rd->region->shm);
  const int64_t i = rd->next++;
  mizu_mizl_entry e;
  mizu_mizt_geom g;
  if (mizu_mizl_elem(base, size, i, &e) != 0) return NULL;
  if (e.sexptype == MIZU_TYPE_VEC)
    return pymizu_tree_frame_element((PyObject *) rd->region, rd->loan, base,
                                     size, i);
  if (mizu_mizl_tensor(base, size, &e, &g) != 0) return NULL;
  PyObject *view = mizu_py_tensor_view_region(
    (PyObject *) rd->region, rd->loan, base + e.data_offset, &g);
  return view != NULL ? mizu_py_tensor_home_steal(view) : NULL;
}

/* Frame leaf readers (the task-frame wire tags). NULL with no error set
   is a corrupt stream; NULL with ctx->gone is a vanished BUFREF region —
   both propagate unchanged through the frame readers. */
static PyObject *frame_read_flat(const uint8_t **p, const uint8_t *end,
                                 codec_reader *rd,
                                 unsigned Py_UNUSED(depth)) {
  if (*p >= end) return NULL;
  switch (**p) {
  case PYMIZU_TAG_BUFFER: {
    if ((size_t) (end - *p) < PYMIZU_BUFFER_HDR) return NULL;
    (*p)++;
    int type = *(*p)++;
    uint64_t n = codec_get64(p);
    if (n > UINT32_MAX || (uint64_t) (end - *p) < n) return NULL;
    /* the private codec is same-language only: the identity read, no
       scan gate (foreign = 0) */
    PyObject *r = read_raw(*p, (uint32_t) n, type, 0);
    if (r != NULL) *p += n;
    return r;
  }
  case PYMIZU_TAG_BUFREF: {
    if ((size_t) (end - *p) < PYMIZU_BUFREF_HDR) return NULL;
    (*p)++;
    uint64_t type = *(*p)++;
    uint64_t n = codec_get64(p);
    uint32_t name_len = *(*p)++;
    if (name_len == 0 || name_len >= MIZU_NAME_MAX ||
        (size_t) (end - *p) < name_len || n > (UINT64_MAX >> MIZU_AUX_HI_SHIFT))
      return NULL;
    /* the SHM_VEC aux shape: the staged type and the exact byte count */
    uint64_t aux = mizu_aux_shm_vec((int) type, MIZU_HEADER_SIZE + n);
    PyObject *r = read_shm_vec(*p, name_len, aux, rd->ctx);
    if (r != NULL) *p += name_len;
    return r;
  }
  case PYMIZU_TAG_FRAMEREF: {
    if ((size_t) (end - *p) < PYMIZU_FRAMEREF_HDR) return NULL;
    (*p)++;
    uint64_t aux = codec_get64(p);
    uint32_t name_len = *(*p)++;
    if (name_len == 0 || name_len >= MIZU_NAME_MAX ||
        (size_t) (end - *p) < name_len)
      return NULL;
    /* a MIZL frame region (the aux carried verbatim from the write, 0
       for a by-name leaf: the REF read's wrap, no cross-check): the
       SHM_VEC dispatch wraps it as a region-backed Frame, the vanished-
       region case riding ctx->gone — both the BUFREF discipline */
    PyObject *r = read_shm_vec(*p, name_len, aux, rd->ctx);
    if (r != NULL) *p += name_len;
    return r;
  }
  case PYMIZU_TAG_TENSOR: {
    (*p)++;
    size_t used = 0;
    PyObject *view =
      mizu_py_tensor_view_stream(*p, (size_t) (end - *p), &used);
    if (view == NULL) return NULL;
    *p += used;
    return mizu_py_tensor_home_steal(view);
  }
  case PYMIZU_TAG_TENSORREF: {
    if ((size_t) (end - *p) < PYMIZU_TENSORREF_HDR) return NULL;
    (*p)++;
    const uint8_t home = *(*p)++;
    const uint32_t id_len = *(*p)++;
    if (id_len == 0 || (size_t) (end - *p) < id_len) return NULL;
    PyObject *r = mizu_py_view_resolve_tensor((const char *) *p, id_len, home,
                                              rd->ctx);
    if (r != NULL) *p += id_len;
    return r;
  }
  case PYMIZU_TAG_ENTRY:
    (*p)++;
    return region_next(rd);
  default:
    return codec_read_scalar(p, end);
  }
}

/* The codec's container read, shared by the three readers: a LIST / TUPLE /
   DICT body behind its tag (want != 0 pins the tag), the depth bound the
   corrupt discipline's. read_elt reads an element (a dict's value; keys
   are always scalars, str_keys the unicode enforcement the frame readers
   keep and codec_read drops) at the container's depth: codec_read's node
   reader recurses into nested containers at depth + 1, the frame readers
   ignore it (their wire stays one flat level). NULL with nothing set is a
   malformed body — the caller's error discipline (silent for the frame
   readers, codec_read's corrupt); a reader's own error propagates. */
typedef PyObject *(*codec_leaf_fn)(const uint8_t **, const uint8_t *,
                                   codec_reader *, unsigned);

static PyObject *codec_read_seq(const uint8_t **p, const uint8_t *end,
                                codec_reader *rd, int want,
                                codec_leaf_fn read_elt, int str_keys,
                                unsigned depth) {
  if (depth >= PYMIZU_CODEC_MAXDEPTH || (size_t) (end - *p) < 5)
    return NULL;
  const int tag = *(*p)++;
  if ((want != 0 && tag != want) ||
      (tag != PYMIZU_TAG_LIST && tag != PYMIZU_TAG_TUPLE &&
       tag != PYMIZU_TAG_DICT))
    return NULL;
  uint32_t count = codec_get32(p);
  if (count > PYMIZU_CODEC_CAP) return NULL;
  if (tag == PYMIZU_TAG_DICT) {
    PyObject *out = PyDict_New();
    if (out == NULL) return NULL;
    for (uint32_t i = 0; i < count; i++) {
      PyObject *k = codec_read_scalar(p, end);
      if (str_keys && k != NULL && !PyUnicode_Check(k)) {
        Py_DECREF(k);
        k = NULL;
      }
      PyObject *v = k != NULL ? read_elt(p, end, rd, depth) : NULL;
      if (k == NULL || v == NULL) {
        Py_XDECREF(k);
        Py_XDECREF(v);
        Py_DECREF(out);
        return NULL;
      }
      int rc = PyDict_SetItem(out, k, v);
      Py_DECREF(k);
      Py_DECREF(v);
      if (rc < 0) {
        Py_DECREF(out);
        return NULL;
      }
    }
    return out;
  }
  PyObject *out = tag == PYMIZU_TAG_LIST ? PyList_New((Py_ssize_t) count) :
    PyTuple_New((Py_ssize_t) count);
  if (out == NULL) return NULL;
  for (uint32_t i = 0; i < count; i++) {
    PyObject *it = read_elt(p, end, rd, depth);
    if (it == NULL) {
      Py_DECREF(out);
      return NULL;
    }
    if (tag == PYMIZU_TAG_LIST)
      PyList_SET_ITEM(out, (Py_ssize_t) i, it);
    else
      PyTuple_SET_ITEM(out, (Py_ssize_t) i, it);
  }
  return out;
}

/* codec_read's element reader: a container tag recurses, anything else is
   a leaf (the depth bound is codec_read_seq's entry check — NULL with
   nothing set, the corrupt discipline). */
static PyObject *codec_read_node_leaf(const uint8_t **p, const uint8_t *end,
                                      codec_reader *rd, unsigned depth) {
  if (*p >= end) return NULL;
  switch (**p) {
  case PYMIZU_TAG_LIST:
  case PYMIZU_TAG_TUPLE:
  case PYMIZU_TAG_DICT:
    return codec_read_seq(p, end, rd, 0, codec_read_node_leaf, 0,
                          depth + 1);
  case PYMIZU_TAG_NONE:
  case PYMIZU_TAG_BOOL:
  case PYMIZU_TAG_INT:
  case PYMIZU_TAG_FLOAT:
  case PYMIZU_TAG_STR:
  case PYMIZU_TAG_BYTES:
    return codec_read_scalar(p, end);
  }
  return frame_read_flat(p, end, rd, 0);
}

static PyObject *frame_read_leaf(const uint8_t **p, const uint8_t *end,
                                 codec_reader *rd,
                                 unsigned Py_UNUSED(depth)) {
  if (*p >= end) return NULL;
  int tag = **p;
  if (tag == PYMIZU_TAG_LIST || tag == PYMIZU_TAG_TUPLE ||
      tag == PYMIZU_TAG_DICT)
    return codec_read_seq(p, end, rd, 0, frame_read_flat, 1, 0);
  return frame_read_flat(p, end, rd, 0);
}

/* A by-reference fn: resolve the module through sys.modules first, the
   import machinery only on a first-ever import, then walk the qualname
   attribute path. Resolution is fresh per task, so a callable replaced in
   an already-imported module is picked up on the next submission. A
   resolution failure (a missing module on the worker) raises normally —
   inside py_exec's read_impl call it becomes the task's ERR envelope via
   the publish_exc discipline. */
/* Consumes the owned module reference and returns the owned path leaf. */
static PyObject *fn_qual_walk(PyObject *obj, PyObject *qual) {
  Py_ssize_t qi = 0, qn = PyUnicode_GetLength(qual);
  if (qn < 0) {
    Py_DECREF(obj);
    return NULL;
  }
  if (qn > 0 && PyModule_CheckExact(obj) && PyUnicode_CheckExact(qual)) {
    Py_ssize_t dot = PyUnicode_FindChar(qual, '.', 0, qn, 1);
    if (dot == -2) {
      Py_DECREF(obj);
      return NULL;
    }
    if (dot < 0) {
      PyObject *dict = PyModule_GetDict(obj);   /* borrowed */
      PyObject *next = PyDict_GetItemWithError(dict, qual);
      if (next != NULL) {
        Py_INCREF(next);
        Py_DECREF(obj);
        return next;
      }
      if (PyErr_Occurred()) {
        Py_DECREF(obj);
        return NULL;
      }
    }
  }
  while (qi < qn) {
    Py_ssize_t dot = qi;
    while (dot < qn && PyUnicode_ReadChar(qual, dot) != '.') dot++;
    if (dot < 0) break;
    PyObject *part = PyUnicode_Substring(qual, qi, dot);
    if (part == NULL) {
      Py_DECREF(obj);
      return NULL;
    }
    PyObject *next = PyObject_GetAttr(obj, part);
    Py_DECREF(part);
    Py_DECREF(obj);
    if (next == NULL) return NULL;
    obj = next;
    qi = dot + 1;
  }
  return obj;
}

static PyObject *fn_resolve(PyObject *mod, PyObject *qual) {
  PyObject *obj;
  if (PyUnicode_CheckExact(mod)) {
    PyObject *mods = PyImport_GetModuleDict();
    obj = PyDict_GetItemWithError(mods, mod);   /* borrowed */
    Py_XINCREF(obj);
  } else {
    obj = PyImport_GetModule(mod);   /* new ref; NULL, no error, on miss */
  }
  if (obj == Py_None) {                     /* None sentinel: a miss — the */
    Py_DECREF(obj);                         /* machinery raises its proper */
    obj = NULL;                             /* "import halted" ImportError */
  }
  if (obj == NULL) {
    if (PyErr_Occurred()) return NULL;
    const char *name = PyUnicode_AsUTF8(mod);
    if (name == NULL) return NULL;
    obj = PyImport_ImportModule(name);      /* first-ever import: full machinery */
    if (obj == NULL) return NULL;
  }
  return fn_qual_walk(obj, qual);
}

/* The task frame: fn kind byte (0 by reference, 1 pickled), the args
   tuple, the kwargs dict. Decodes to a plain exact-type
   (fn, args, kwargs) tuple, so py_exec's shape validation is unchanged. */
static PyObject *frame_read_task(const uint8_t **p, const uint8_t *end,
                                 codec_reader *rd) {
  if ((size_t) (end - *p) < 1) return NULL;
  mizu_py_fn_kind kind = (mizu_py_fn_kind) *(*p)++;
  PyObject *fn = NULL;
  if (kind == PYMIZU_FN_REF) {
    PyObject *mod = codec_read_scalar(p, end);
    PyObject *qual = mod != NULL ? codec_read_scalar(p, end) : NULL;
    if (qual == NULL) {
      Py_XDECREF(mod);
      return NULL;
    }
    if (PyUnicode_Check(mod) && PyUnicode_Check(qual))
      fn = fn_resolve(mod, qual);
    Py_DECREF(mod);
    Py_DECREF(qual);
  } else if (kind == PYMIZU_FN_PICKLED) {
    PyObject *b = codec_read_scalar(p, end);
    if (b == NULL) return NULL;
    if (!PyBytes_Check(b)) {
      Py_DECREF(b);
      return NULL;
    }
    fn = pickle_loads(b);   /* already a bytes: no "y#" copy */
    Py_DECREF(b);
  } else {
    return NULL;
  }
  if (fn == NULL) return NULL;
  /* args: a tuple of leaves (elements may be one container level);
     kwargs: a dict of str keys to leaves */
  PyObject *args = codec_read_seq(p, end, rd, PYMIZU_TAG_TUPLE,
                                  frame_read_leaf, 0, 0);
  if (args == NULL) {
    Py_DECREF(fn);
    return NULL;
  }
  PyObject *kwargs = codec_read_seq(p, end, rd, PYMIZU_TAG_DICT,
                                    frame_read_leaf, 1, 0);
  if (kwargs == NULL) {
    Py_DECREF(fn);
    Py_DECREF(args);
    return NULL;
  }
  PyObject *out = PyTuple_New(3);
  if (out == NULL) {
    Py_DECREF(fn);
    Py_DECREF(args);
    Py_DECREF(kwargs);
    return NULL;
  }
  PyTuple_SET_ITEM(out, TASKFRAME_FN, fn);
  PyTuple_SET_ITEM(out, TASKFRAME_ARGS, args);
  PyTuple_SET_ITEM(out, TASKFRAME_KWARGS, kwargs);
  return out;
}

/* The map-result readers (the 'P' 'm' tag). NULL with no error set is a
   corrupt stream — codec_read's discipline; a reader's own error (the
   no-numpy MizuError, a failed unpickle) propagates. */

static PyObject *mapres_scalar_py(const uint8_t **q, int type) {
  switch (type) {
  case MIZU_TYPE_RAW: {
    uint8_t v;
    memcpy(&v, *q, 1);
    *q += 1;
    return PyLong_FromLong(v);
  }
  case MIZU_TYPE_INT: {
    int32_t v;
    memcpy(&v, *q, 4);
    *q += 4;
    return PyLong_FromLong(v);
  }
  case MIZU_TYPE_INT64: {
    int64_t v;
    memcpy(&v, *q, 8);
    *q += 8;
    return PyLong_FromLongLong(v);
  }
  case MIZU_TYPE_REAL: {
    double v;
    memcpy(&v, *q, 8);
    *q += 8;
    return PyFloat_FromDouble(v);
  }
  default: {   /* MIZU_TYPE_CPLX */
    double re, im;
    memcpy(&re, *q, 8);
    memcpy(&im, *q + 8, 8);
    *q += 16;
    return PyComplex_FromDoubles(re, im);
  }
  }
}

/* np 0: the batch rebuilt in a C loop straight off the bytes — no numpy
   needed (the pickle of Python scalars already reads without it). */
static PyObject *mapres_build_py(const uint8_t *data, int type,
                                 mapres_shape shape, uint32_t m,
                                 uint64_t count) {
  PyObject *out = PyList_New((Py_ssize_t) count);
  if (out == NULL) return NULL;
  const uint8_t *q = data;
  for (uint64_t i = 0; i < count; i++) {
    PyObject *elt;
    if (shape == MAPRES_SCALAR) {
      elt = mapres_scalar_py(&q, type);
    } else {
      elt = shape == MAPRES_TUPLE ? PyTuple_New((Py_ssize_t) m) :
        PyList_New((Py_ssize_t) m);
      if (elt != NULL) {
        for (uint32_t j = 0; j < m; j++) {
          PyObject *it = mapres_scalar_py(&q, type);
          if (it == NULL) Py_CLEAR(elt);
          else if (shape == MAPRES_TUPLE)
            PyTuple_SET_ITEM(elt, (Py_ssize_t) j, it);
          else PyList_SET_ITEM(elt, (Py_ssize_t) j, it);
        }
      }
    }
    if (elt == NULL) {
      Py_DECREF(out);
      return NULL;
    }
    PyList_SET_ITEM(out, (Py_ssize_t) i, elt);
  }
  return out;
}

/* np 1: one frombuffer array of the wire dtype (the scalar class is the
   dtype positional), then the exact scalars off it — list(arr) for
   scalars; the shapes pack its runs of m. numpy is required: pickled, the
   same publish fails inside unpickle (ModuleNotFoundError) — parity with
   the better message. */
static PyObject *mapres_build_np(const uint8_t *data, int type,
                                 mapres_shape shape, uint32_t m,
                                 uint64_t count) {
  static PyObject *frombuffer;   /* np.frombuffer, resolved on first read */
  PyObject *np = numpy_module();
  if (np == NULL) {
    PyErr_SetString(MizuError,
                    "pymizu: reading a map result of numpy scalars requires "
                    "numpy");
    return NULL;
  }
  if (frombuffer == NULL) {
    frombuffer = PyObject_GetAttrString(np, "frombuffer");
    if (frombuffer == NULL) return NULL;
  }
  PyObject *cls = np_scalar_cls(np, type);
  if (cls == NULL) return NULL;
  uint64_t n = (uint64_t) count * m * mizu_type_elt_size(type);
  PyObject *bytes =
    PyBytes_FromStringAndSize((const char *) data, (Py_ssize_t) n);
  if (bytes == NULL) {
    Py_DECREF(cls);
    return NULL;
  }
  PyObject *arr = PyObject_CallFunction(frombuffer, "NO", bytes, cls);
  Py_DECREF(cls);
  if (arr == NULL) return NULL;
  PyObject *flat = PySequence_List(arr);
  Py_DECREF(arr);
  if (flat == NULL) return NULL;
  if (shape == MAPRES_SCALAR) return flat;
  PyObject *out = PyList_New((Py_ssize_t) count);
  if (out == NULL) {
    Py_DECREF(flat);
    return NULL;
  }
  for (uint64_t i = 0; i < count; i++) {
    PyObject *elt = shape == MAPRES_TUPLE ? PyTuple_New((Py_ssize_t) m) :
      PyList_New((Py_ssize_t) m);
    if (elt == NULL) {
      Py_DECREF(flat);
      Py_DECREF(out);
      return NULL;
    }
    for (uint32_t j = 0; j < m; j++) {
      PyObject *it = PyList_GET_ITEM(flat, (Py_ssize_t) (i * m + j));
      Py_INCREF(it);
      if (shape == MAPRES_TUPLE) PyTuple_SET_ITEM(elt, (Py_ssize_t) j, it);
      else PyList_SET_ITEM(elt, (Py_ssize_t) j, it);
    }
    PyList_SET_ITEM(out, (Py_ssize_t) i, elt);
  }
  Py_DECREF(flat);
  return out;
}

static PyObject *mapres_read_leaf(const uint8_t **p, const uint8_t *end) {
  if ((size_t) (end - *p) < 1) return NULL;
  mapres_kind kind = (mapres_kind) *(*p)++;
  if (kind == MAPRES_PICKLED) {
    if ((size_t) (end - *p) < 8) return NULL;
    uint64_t n = codec_get64(p);
    if (n > (uint64_t) (end - *p)) return NULL;
    PyObject *r = pickle_loads_mv((const char *) *p, (Py_ssize_t) n);
    if (r != NULL) *p += n;
    return r;
  }
  if (kind != MAPRES_TYPED) return NULL;
  if ((size_t) (end - *p) < 15) return NULL;
  int type = *(*p)++;
  mapres_np np = (mapres_np) *(*p)++;
  mapres_shape shape = (mapres_shape) *(*p)++;
  uint32_t m = codec_get32(p);
  uint64_t count = codec_get64(p);
  size_t elt = mizu_type_elt_size(type);
  if (elt == 0 || (np != MAPRES_PY && np != MAPRES_NP) ||
      (shape != MAPRES_SCALAR && shape != MAPRES_TUPLE &&
       shape != MAPRES_LIST) || m == 0)
    return NULL;
  uint64_t stride = (uint64_t) elt * m;
  if (count > (uint64_t) (end - *p) / stride) return NULL;
  const uint8_t *data = *p;
  *p += count * stride;
  if (np == MAPRES_PY) return mapres_build_py(data, type, shape, m, count);
  return mapres_build_np(data, type, shape, m, count);
}

static PyObject *map_result_read(const uint8_t **p, const uint8_t *end) {
  if ((size_t) (end - *p) < 1) return NULL;
  int form = *(*p)++;
  if (form == 0) return mapres_read_leaf(p, end);
  if (form != 1) return NULL;
  if ((size_t) (end - *p) < 5) return NULL;
  uint32_t nb = codec_get32(p);
  /* the hist pairs plus the has_vals byte */
  if ((uint64_t) (end - *p) < (uint64_t) nb * 16 + 1) return NULL;
  PyObject *hist = PyList_New((Py_ssize_t) nb);
  if (hist == NULL) return NULL;
  for (uint32_t i = 0; i < nb; i++) {
    uint64_t lo = codec_get64(p);
    uint64_t hi = codec_get64(p);
    PyObject *pair =
      Py_BuildValue("(KK)", (unsigned long long) lo,
                    (unsigned long long) hi);
    if (pair == NULL) {
      Py_DECREF(hist);
      return NULL;
    }
    PyList_SET_ITEM(hist, (Py_ssize_t) i, pair);
  }
  int has_vals = *(*p)++;
  if (has_vals > 1) {
    Py_DECREF(hist);
    return NULL;
  }
  PyObject *vals;
  if (!has_vals) {
    Py_INCREF(vals = Py_None);
  } else {
    vals = PyList_New((Py_ssize_t) nb);
    if (vals == NULL) {
      Py_DECREF(hist);
      return NULL;
    }
    for (uint32_t i = 0; i < nb; i++) {
      PyObject *leaf = mapres_read_leaf(p, end);
      if (leaf == NULL) {
        Py_DECREF(hist);
        Py_DECREF(vals);
        return NULL;
      }
      PyList_SET_ITEM(vals, (Py_ssize_t) i, leaf);
    }
  }
  PyObject *out = PyTuple_New(2);
  if (out == NULL) {
    Py_DECREF(hist);
    Py_DECREF(vals);
    return NULL;
  }
  PyTuple_SET_ITEM(out, 0, hist);
  PyTuple_SET_ITEM(out, 1, vals);
  return out;
}

static PyObject *codec_read(const uint8_t *src, size_t n, mizu_read_ctx *ctx) {
  const uint8_t *p = src + 1, *end = src + n;
  codec_reader rd = { .ctx = ctx };
  PyObject *out = NULL;
  if (p >= end) goto done;
  if (*p == PYMIZU_TAG_REGION && !region_prefix_read(&rd, &p, &end))
    goto done;
  switch (*p) {
  case PYMIZU_TAG_TASK:
    p++;
    out = frame_read_task(&p, end, &rd);
    break;
  case PYMIZU_TAG_LIST:
  case PYMIZU_TAG_TUPLE:
  case PYMIZU_TAG_DICT:
    out = codec_read_seq(&p, end, &rd, 0, codec_read_node_leaf, 0, 0);
    break;
  case PYMIZU_TAG_BOOL:
  case PYMIZU_TAG_INT:
  case PYMIZU_TAG_FLOAT:
  case PYMIZU_TAG_STR:
  case PYMIZU_TAG_BYTES:
  case PYMIZU_TAG_NUMPY:
    out = codec_read_scalar(&p, end);
    break;
  case PYMIZU_TAG_MAPRES:
    p++;
    out = map_result_read(&p, end);
    break;
  }
  if (out != NULL && (p != end || rd.next != rd.nentries)) Py_CLEAR(out);
done:
  codec_reader_clear(&rd);
  /* a vanished region is the caller's gone verdict, not a corrupt stream */
  if (out == NULL && !PyErr_Occurred() && (ctx == NULL || !ctx->gone))
    PyErr_SetString(MizuError, "pymizu: corrupt payload slot");
  return out;
}

typedef struct {
  PyObject_HEAD
  PyObject *buffers;
  Py_ssize_t pos;
} MizuBufferIter;

static void buffer_iter_dealloc(MizuBufferIter *self) {
  Py_DECREF(self->buffers);
  PyObject_Free(self);
}

static PyObject *buffer_iter_next(MizuBufferIter *self) {
  if (self->pos < PyList_GET_SIZE(self->buffers))
    return Py_NewRef(PyList_GET_ITEM(self->buffers, self->pos++));
  PyErr_SetString(MizuError, "pymizu: corrupt payload slot");
  return NULL;
}

static PyTypeObject MizuBufferIterType = {
  PyVarObject_HEAD_INIT(NULL, 0)
  .tp_name = "pymizu.BufferIter",
  .tp_basicsize = sizeof(MizuBufferIter),
  .tp_dealloc = (destructor) buffer_iter_dealloc,
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_iter = PyObject_SelfIter,
  .tp_iternext = (iternextfunc) buffer_iter_next,
};

static PyObject *bundle_read(const uint8_t *src, size_t n) {
  if (n < PYMIZU_BUNDLE_FIXED_SIZE ||
      src[1] != PYMIZU_BUNDLE_FORM_SELF_CONTAINED)
    goto corrupt;
  const uint8_t *p = src + 2, *end = src + n;
  uint64_t stream_n64 = codec_get64(&p);
  if (stream_n64 > (uint64_t) (end - p) ||
      (size_t) (end - p) - (size_t) stream_n64 < 8 ||
      stream_n64 > (uint64_t) PY_SSIZE_T_MAX)
    goto corrupt;
  const uint8_t *stream = p;
  const size_t stream_n = (size_t) stream_n64;
  p += stream_n;
  uint64_t nbuf64 = codec_get64(&p);
  if (nbuf64 == 0 || nbuf64 > (uint64_t) PY_SSIZE_T_MAX ||
      nbuf64 > (uint64_t) (end - p) / 8)
    goto corrupt;
  const size_t nbuf = (size_t) nbuf64;
  const uint8_t *lengths = p;
  const uint8_t *spans = p + nbuf * 8;
  size_t remaining = (size_t) (end - spans);
  const uint8_t *q = lengths;
  for (size_t i = 0; i < nbuf; i++) {
    uint64_t len = codec_get64(&q);
    if (len > (uint64_t) remaining || len > (uint64_t) PY_SSIZE_T_MAX)
      goto corrupt;
    remaining -= (size_t) len;
  }
  if (remaining != 0) goto corrupt;

  PyObject *buffers = PyList_New((Py_ssize_t) nbuf);
  if (buffers == NULL) return NULL;
  q = lengths;
  for (size_t i = 0; i < nbuf; i++) {
    size_t len = (size_t) codec_get64(&q);
    PyObject *buf = PyByteArray_FromStringAndSize(
      (const char *) spans, (Py_ssize_t) len);
    if (buf == NULL) {
      Py_DECREF(buffers);
      return NULL;
    }
    PyList_SET_ITEM(buffers, (Py_ssize_t) i, buf);
    spans += len;
  }
  PyObject *mv = PyMemoryView_FromMemory(
    (char *) stream, (Py_ssize_t) stream_n, PyBUF_READ);
  if (mv == NULL) {
    Py_DECREF(buffers);
    return NULL;
  }
  MizuBufferIter *it = PyObject_New(MizuBufferIter, &MizuBufferIterType);
  if (it == NULL) {
    Py_DECREF(mv);
    Py_DECREF(buffers);
    return NULL;
  }
  it->buffers = buffers;
  it->pos = 0;
  PyObject *a[2] = {mv, (PyObject *) it};
  PyObject *out = PyObject_Vectorcall(mizu_loads, a, 1, mizu_pickle_buffers_kw);
  Py_ssize_t consumed = it->pos;
  Py_DECREF(it);
  Py_DECREF(mv);
  if (out != NULL && consumed != (Py_ssize_t) nbuf) {
    Py_DECREF(out);
    goto corrupt;
  }
  return out;
corrupt:
  PyErr_SetString(MizuError, "pymizu: corrupt payload slot");
  return NULL;
}

/* Serialized streams start with pickle's PROTO opcode, a registered compact
   codec, or the self-contained bundle magic. The interchange stream is every
   binding's cross-language form; R's private streams get an informative
   foreign-payload decline. */
static PyObject *read_stream(const uint8_t *src, size_t n,
                             mizu_read_ctx *ctx) {
  if (n == 0) {
    PyErr_SetString(MizuError, "pymizu: corrupt payload slot");
    return NULL;
  }
  if (src[0] == MIZU_CODEC_MAGIC || mizu_stream_is_r_private(src[0])) {
    /* foreign stream: consume the slot (a plain failure would wedge the
       ring behind it); the verb surfaces MIZU_ERR with this message. The
       classed error is recoverable: the async drain rejects only the
       head waiter and keeps flowing (mizu's handler discipline) */
    ctx->flags |= MIZU_READ_CONSUME;
    PyErr_SetString(MizuForeignPayloadError,
                    "pymizu: R payload (a language-private "
                    "stream) - send values from the portable interchange "
                    "subset");
    return NULL;
  }
  switch (src[0]) {
  case MIZU_PYMIZU_PICKLE_MAGIC:
    return pickle_loads_mv((const char *) src, (Py_ssize_t) n);
  case MIZU_PYMIZU_CODEC_MAGIC:
    return codec_read(src, n, ctx);
  case MIZU_PYMIZU_BUNDLE_MAGIC:
    return bundle_read(src, n);
  case MIZU_INTEROP_MAGIC:
    return pymizu_ix_read(src, n, ctx);
  default:
    /* as the foreign-stream arm: any unrecognized first byte is the same
       recoverable decline (future-proof against a third binding's codec) */
    ctx->flags |= MIZU_READ_CONSUME;
    PyErr_SetString(MizuForeignPayloadError, "pymizu: unrecognized payload");
    return NULL;
  }
}

/* The copied-read scan gate: is the frame's writer a foreign
   language? A channel reads its peer's identity word off the handshake; a
   pool result's writer is the pool's worker word (re-read through the
   mapping — 0 until the first join reads as same-language, matching the
   ctx's peer_lang 0 convention). */
static int read_foreign(const mizu_read_ctx *ctx) {
  mizu_handle *h = ctx->handle;
  if (h != NULL && mizu_handle_kind(h) == MIZU_HTYPE_POOL) {
    uint32_t lang =
      MIZU_IDENT_LANG(mizu_pool_worker_ident((mizu_pool *) h));
    return lang != 0 && lang != MIZU_LANG_PYTHON;
  }
  MizuHandleCtx *hctx = (MizuHandleCtx *) ctx->binding_ctx;
  return hctx != NULL && hctx->peer_lang != 0 &&
         hctx->peer_lang != MIZU_LANG_PYTHON;
}

static PyObject *read_frame(const mizu_slot_hdr *hdr, const uint8_t *payload,
                            size_t limit, mizu_read_ctx *ctx) {
  /* The header words live in the shared slot: read them once into locals,
     so a misbehaving peer cannot change the answer between a bound check
     and its use (mizu's read-hook discipline) */
  const uint32_t kind = hdr->kind;
  const uint32_t len = hdr->len;
  const uint64_t aux = hdr->aux;
  switch (kind) {
  case MIZU_KIND_NIL:
    Py_RETURN_NONE;
  case MIZU_KIND_RAWVEC:
    if (len > limit) break;
    return read_raw(payload, len, (int) aux, read_foreign(ctx));
  case MIZU_KIND_RAWSPILL:
    if (mizu_aux_hi(aux)) {
      /* pool framing: the region name in the payload, its length and the
         wire type packed in aux (the channel's arena framing of this kind
         is resolved by the transport, never reaching here) */
      uint32_t name_len = (uint32_t) mizu_aux_hi(aux);
      int type = mizu_aux_type(aux);
      if (name_len == 0 || name_len >= MIZU_NAME_MAX) break;
      mizu_shm *shm = mizu_read_region(ctx, payload, name_len);
      if (shm == NULL) return NULL;          /* ctx->gone set */
      if ((uint64_t) len > (uint64_t) shm->size) break;
      return read_raw((const uint8_t *) shm->addr, len, type,
                      read_foreign(ctx));
    }
    /* the channel's arena framing is resolved to its byte range by the
       transport before the call */
    if (len > limit) break;
    return read_raw(payload, len, (int) aux, read_foreign(ctx));
  case MIZU_KIND_STR1: {
    if (aux == MIZU_STR1_NA) {
      if (len != 0) break;
      Py_RETURN_NONE;   /* R's missing string reads as None */
    }
    if (len > limit || aux > MIZU_CE_BYTES) break;
    switch ((int) aux) {
    case MIZU_CE_NATIVE:
    case MIZU_CE_UTF8: {
      PyObject *s = PyUnicode_DecodeUTF8((const char *) payload,
                                         (Py_ssize_t) len, NULL);
      if (s == NULL) {
        PyErr_Clear();
        PyErr_SetString(MizuError, "pymizu: R string payload is not valid "
                        "UTF-8 (native encoding does not cross)");
      }
      return s;
    }
    case MIZU_CE_LATIN1:
      return PyUnicode_DecodeLatin1((const char *) payload,
                                    (Py_ssize_t) len, NULL);
    default:   /* MIZU_CE_BYTES */
      return PyBytes_FromStringAndSize((const char *) payload,
                                       (Py_ssize_t) len);
    }
  }
  case MIZU_KIND_INLINE:
    if (len > limit) break;
    return read_stream(payload, len, ctx);
  case MIZU_KIND_ARENA:
    /* resolved stream bytes; limit is the arena-validated length */
    return read_stream(payload, limit, ctx);
  case MIZU_KIND_SHM_RAW: {
    if (len == 0 || len >= MIZU_NAME_MAX) break;
    mizu_shm *shm = mizu_read_region(ctx, payload, len);
    if (shm == NULL) return NULL;
    /* aux is the exact stream length: a recycled region is larger than the
       stream it carries, and the slack bytes are a previous payload's */
    size_t n = aux != 0 && aux <= (uint64_t) shm->size ?
      (size_t) aux : shm->size;
    return read_stream((const uint8_t *) shm->addr, n, ctx);
  }
  case MIZU_KIND_SHM_VEC:
    if (len == 0 || len >= MIZU_NAME_MAX) break;
    return read_shm_vec(payload, len, aux, ctx);
  case MIZU_KIND_REF:
    /* the identifier cap, but never past the slot's own span */
    if (len == 0 || len > limit || len > PYMIZU_VIEW_IDENTIFIER_MAX) break;
    if (MIZU_AUX_REF_HOME(aux) != MIZU_TENSOR_HOME_NONE)
      return mizu_py_view_resolve_tensor((const char *) payload, len,
                                         MIZU_AUX_REF_HOME(aux), ctx);
    return mizu_py_view_resolve((const char *) payload, len, ctx);
  }
  PyErr_SetString(MizuError, "pymizu: corrupt payload slot");
  return NULL;
}

static PyObject *task_error_build(PyObject *tn, PyObject *ms, PyObject *tbs,
                                  PyObject *eidx) {
  PyObject *exc = NULL;
  PyObject *text = PyUnicode_FromFormat("%U: %U", tn, ms);
  if (text != NULL)
    exc = PyObject_CallFunction(MizuTaskError, "N", text);
  if (exc != NULL &&
      (PyObject_SetAttrString(exc, "remote_type", tn) < 0 ||
       PyObject_SetAttrString(exc, "detail", tbs) < 0 ||
       (eidx != NULL && PyObject_SetAttrString(exc, "index", eidx) < 0)))
    Py_CLEAR(exc);
  return exc;
}

PyObject *mizu_py_task_error_build(PyObject *tn, PyObject *ms,
                                   PyObject *tbs, PyObject *eidx) {
  return task_error_build(tn, ms, tbs, eidx);
}

/* The ERR outcome's payload is the worker's constructed envelope: a pickled
   (type name, message, traceback) tuple — never a pickled exception
   instance — plus, for a map runner's annotated error, a fourth element
   carrying the in-flight element index. Rebuild it as a TaskError carrying
   the remote type name and traceback text (and `index` when present). An
   'I' err stream has already been read to its TaskError home (the channel
   value discipline), so it passes through. */
static PyObject *task_error_of(PyObject *env) {
  if (PyObject_TypeCheck(env, (PyTypeObject *) MizuError)) {
    Py_INCREF(env);
    return env;
  }
  PyObject *tn = NULL, *ms = NULL, *tbs = NULL, *eidx = NULL;
  Py_ssize_t arity = PyTuple_Check(env) ? PyTuple_GET_SIZE(env) : 0;
  if ((arity == 3 || arity == 4) &&
      PyUnicode_Check(PyTuple_GET_ITEM(env, 0)) &&
      PyUnicode_Check(PyTuple_GET_ITEM(env, 1)) &&
      PyUnicode_Check(PyTuple_GET_ITEM(env, 2))) {
    tn = PyTuple_GET_ITEM(env, 0);
    ms = PyTuple_GET_ITEM(env, 1);
    tbs = PyTuple_GET_ITEM(env, 2);
    if (arity == 4) {
      PyObject *i = PyTuple_GET_ITEM(env, 3);
      if (PyLong_Check(i)) eidx = i;
    }
  } else {
    tn = PyUnicode_FromString("Exception");
    ms = PyUnicode_FromString("pymizu: task failed (unreadable error envelope)");
    tbs = PyUnicode_FromString("");
    if (tn == NULL || ms == NULL || tbs == NULL) {
      Py_XDECREF(tn);
      Py_XDECREF(ms);
      Py_XDECREF(tbs);
      return NULL;
    }
    PyObject *exc = task_error_build(tn, ms, tbs, NULL);
    Py_DECREF(tn);
    Py_DECREF(ms);
    Py_DECREF(tbs);
    return exc;
  }
  return task_error_build(tn, ms, tbs, eidx);
}

/* The DIED outcome carries no payload (a reap cannot write payload bytes
   without racing a live worker's publish): build the error off the claimant
   record. */
static PyObject *worker_died_of(const mizu_read_ctx *ctx) {
  PyObject *exc = PyObject_CallFunction(
    MizuWorkerDiedError, "s", "pymizu: worker died while executing this task");
  if (exc == NULL) return NULL;
  PyObject *slot = ctx->died_slot >= 0 ?
    PyLong_FromLong((long) ctx->died_slot) : (Py_INCREF(Py_None), Py_None);
  PyObject *pid = ctx->died_pid > 0 ?
    PyLong_FromLongLong((long long) ctx->died_pid) :
    (Py_INCREF(Py_None), Py_None);
  int ok = slot != NULL && pid != NULL &&
           PyObject_SetAttrString(exc, "slot", slot) == 0 &&
           PyObject_SetAttrString(exc, "pid", pid) == 0;
  Py_XDECREF(slot);
  Py_XDECREF(pid);
  if (!ok) {
    Py_DECREF(exc);
    return NULL;
  }
  return exc;
}

static PyObject *read_impl(const mizu_slot_hdr *hdr, const uint8_t *payload,
                           size_t limit, mizu_read_ctx *ctx) {
  switch (ctx->outcome) {
  case MIZU_RS_OK:
    return read_frame(hdr, payload, limit, ctx);
  case MIZU_RS_ERR: {
    PyObject *env = read_frame(hdr, payload, limit, ctx);
    if (env == NULL) return NULL;      /* ctx->gone, or a read failure */
    PyObject *exc = task_error_of(env);
    Py_DECREF(env);
    return caught_new_steal(exc);
  }
  case MIZU_RS_CANCEL:
    return caught_cancelled();
  case MIZU_RS_DIED:
    return caught_new_steal(worker_died_of(ctx));
  case MIZU_RS_LOST:
    /* the claimant published LOST itself (no death verdict), so ctx
       carries no claimant record */
    return caught_new_steal(PyObject_CallFunction(
      MizuTaskLostError, "s", "pymizu: task lost: payload region vanished"));
  }
  PyErr_SetString(MizuError, "pymizu: corrupt payload slot");
  return NULL;
}

/* The binding's read_fn. NULL with a Python error set fails the verb as
   MIZU_ERR ("payload read failed"); NULL via ctx->gone propagates the
   vanished-region verdict. */
static void *py_read(const mizu_slot_hdr *hdr, const uint8_t *payload,
                     size_t limit, mizu_read_ctx *ctx) {
  PyGILState_STATE gil = PyGILState_Ensure();
  PyObject *obj = read_impl(hdr, payload, limit, ctx);
  PyGILState_Release(gil);
  return (void *) obj;
}

/* The channel's read_fn: py_read plus the consume rule, one site for every
   current and future decline — an unreadable slot must not wedge the ring
   behind it. Consume exactly the content failures: any Exception except
   MemoryError (environmental, a retry can succeed, so no message is lost
   to a transient). Matching on Exception excludes the whole BaseException
   control-flow tier — KeyboardInterrupt, SystemExit, GeneratorExit — which
   describes the process, never the message bytes, and can be caught
   up-stack, after which the channel must not have lost the message. The
   ctx->gone guard keeps a vanished region on the core's verdict path; the
   PyErr_Occurred guard never exempts a real decline (every read_impl
   failure sets an exception) — it only keeps a NULL without one (an
   internal bug) retryable rather than silently consumed. Pools keep
   py_read: a freed result slot is a separate decision. */
static void *py_chan_read(const mizu_slot_hdr *hdr, const uint8_t *payload,
                          size_t limit, mizu_read_ctx *ctx) {
  PyGILState_STATE gil = PyGILState_Ensure();
  PyObject *obj = read_impl(hdr, payload, limit, ctx);
  if (obj == NULL && !ctx->gone && PyErr_Occurred() &&
      PyErr_ExceptionMatches(PyExc_Exception) &&
      !PyErr_ExceptionMatches(PyExc_MemoryError))
    ctx->flags |= MIZU_READ_CONSUME;
  PyGILState_Release(gil);
  return (void *) obj;
}

/* The batch-verb sink (recv_batch_fn / collect_all_fn): each read product
   lands in the pre-built list as it is produced, so the partial prefix is
   owned by the list on every exit path. The verb runs with the GIL
   released — reacquire per item, as py_read does. */
static void list_sink(void *ctx, size_t i, void *obj) {
  PyGILState_STATE gil = PyGILState_Ensure();
  PyList_SET_ITEM((PyObject *) ctx, (Py_ssize_t) i, (PyObject *) obj);
  PyGILState_Release(gil);
}

/* The check hook: Ctrl-C becomes KeyboardInterrupt. Runs on the verb-calling
   thread only (the core's contract), which released the GIL around the verb —
   reacquire for PyErr_CheckSignals. A pending signal sets the exception on
   this thread state; the veneer propagates it after the verb unwinds. The
   round-trip is throttled to 1 ms per thread: every call site is a wait-loop
   site (post-park or per spin-budget), so a park-bounded handle already
   fires at most once per bounded park and the throttle binds only the spin
   channel's µs-budget loop — worst-case added Ctrl-C latency inside a
   spinning verb. mizu_now() is the core's monotonic clock (no wall-clock
   step); the zero-init makes the first call check. */
#define PYMIZU_CHECK_INTERVAL_S 0.001

static int py_check(void *Py_UNUSED(ctx)) {
  static _Thread_local double last_check;
  const double now = mizu_now();
  if (now - last_check < PYMIZU_CHECK_INTERVAL_S) return 0;
  last_check = now;
  PyGILState_STATE gil = PyGILState_Ensure();
  int rc = PyErr_CheckSignals();
  PyGILState_Release(gil);
  return rc != 0;
}

/* A worker checks once per task, empty spin and park, and nothing repeats a
   skipped check before an unbounded park: never throttle this one. */
static int py_worker_check(void *Py_UNUSED(ctx)) {
  PyGILState_STATE gil = PyGILState_Ensure();
  int rc = PyErr_CheckSignals();
  PyGILState_Release(gil);
  return rc != 0;
}

/* The worker handle's around-park hook: the worker thread holds the GIL
   through run and collect, so each bounded sleep drops it for the worker
   process's other threads. The hook brackets one sleep at a time on the
   verb-calling thread, so a thread-local carries the state. */
static _Thread_local PyThreadState *mizu_park_tstate;

static void py_park(void *Py_UNUSED(ctx), int entering) {
  if (entering) {
    mizu_park_tstate = PyEval_SaveThread();
  } else {
    PyThreadState *tstate = mizu_park_tstate;
    mizu_park_tstate = NULL;
    PyEval_RestoreThread(tstate);
  }
}

/* The worker's idle cache drop: clear the Python-side map context cache
   (each cached _Ctx pins a map-region mapping, and a view-x's counted zc
   loan). Runs at the core's idle/departure points on the worker thread;
   an error is unraisable, never into the core. The module is looked up in
   sys.modules, never imported: a worker that has run no map has no cache,
   and the import (numpy with it) would land on its first park and stall
   its first task. */
static PyObject *mizu_map_sweep = NULL;

static void py_sweep(void *Py_UNUSED(ctx)) {
  PyGILState_STATE gs = PyGILState_Ensure();
  if (mizu_map_sweep == NULL) {
    /* borrowed; NULL with no error set on a miss */
    PyObject *mod = PyDict_GetItemString(PyImport_GetModuleDict(),
                                         "pymizu._map");
    if (mod != NULL) {
      mizu_map_sweep = PyObject_GetAttrString(mod, "_sweep_ctx_cache");
      if (mizu_map_sweep == NULL) PyErr_Clear();
    }
  }
  if (mizu_map_sweep != NULL) {
    PyObject *r = PyObject_CallNoArgs(mizu_map_sweep);
    if (r == NULL)
      PyErr_WriteUnraisable(mizu_map_sweep);
    else
      Py_DECREF(r);
  }
  PyGILState_Release(gs);
}

// Task execution (the worker's exec_fn) ----------------------------------------

/* UTF-8-boundary truncation: decoding with "ignore" drops the partial
   sequence at the cut. */
static PyObject *utf8_truncate(PyObject *s, size_t n) {
  PyObject *b = PyUnicode_AsUTF8String(s);
  if (b == NULL) {
    PyErr_Clear();
    return PyUnicode_FromString("");
  }
  Py_ssize_t len = PyBytes_GET_SIZE(b);
  if ((size_t) len <= n) {
    Py_DECREF(b);
    Py_INCREF(s);
    return s;
  }
  PyObject *out = PyUnicode_DecodeUTF8(PyBytes_AS_STRING(b), (Py_ssize_t) n,
                                       "ignore");
  Py_DECREF(b);
  if (out == NULL) {
    PyErr_Clear();
    out = PyUnicode_FromString("");
  }
  return out;
}

static PyObject *traceback_text(PyObject *exc) {
  if (mizu_traceback_fmt == NULL) {
    PyObject *mod = PyImport_ImportModule("traceback");
    if (mod == NULL) {
      PyErr_Clear();
      return PyUnicode_FromString("");
    }
    mizu_traceback_fmt = PyObject_GetAttrString(mod, "format_exception");
    Py_DECREF(mod);
    if (mizu_traceback_fmt == NULL) {
      PyErr_Clear();
      return PyUnicode_FromString("");
    }
  }
  PyObject *parts = PyObject_CallFunction(mizu_traceback_fmt, "O", exc);
  if (parts == NULL) {
    PyErr_Clear();
    return PyUnicode_FromString("");
  }
  PyObject *sep = PyUnicode_FromString("");
  PyObject *text = sep != NULL ? PyUnicode_Join(sep, parts) : NULL;
  Py_XDECREF(sep);
  Py_DECREF(parts);
  if (text == NULL) {
    PyErr_Clear();
    text = PyUnicode_FromString("");
  }
  return text;
}

/* UTF-8 bytes for the err envelope: a lone surrogate (an OSError's
   surrogateescape'd path) must not blank the span — backslash-escape it
   instead. *keep holds the encoded bytes when the fast path failed. */
static const char *utf8_or_escape(PyObject *s, PyObject **keep,
                                  Py_ssize_t *n) {
  const char *p = PyUnicode_AsUTF8AndSize(s, n);
  if (p != NULL) return p;
  PyErr_Clear();
  *keep = PyUnicode_AsEncodedString(s, "utf-8", "backslashreplace");
  if (*keep == NULL) {
    PyErr_Clear();
    *n = 0;
    return "";
  }
  *n = PyBytes_GET_SIZE(*keep);
  return PyBytes_AS_STRING(*keep);
}

/* The err envelope's encode half: the three texts through utf8_or_escape
   into mizu_ix_write_err (bounded by truncation, so the frame fits the
   budget by construction), the keeps released. The framed byte count. */
static size_t write_err_envelope(uint8_t *dst, uint32_t budget,
                                 PyObject *tname, PyObject *msg,
                                 PyObject *tbs, int has_idx, uint64_t idx) {
  Py_ssize_t tn_n = 0, ms_n = 0, tb_n = 0;
  PyObject *k1 = NULL, *k2 = NULL, *k3 = NULL;
  const char *tn_s = utf8_or_escape(tname, &k1, &tn_n);
  const char *ms_s = utf8_or_escape(msg, &k2, &ms_n);
  const char *tb_s = utf8_or_escape(tbs, &k3, &tb_n);
  size_t n = mizu_ix_write_err(dst, budget, tn_s, (size_t) tn_n,
                               ms_s, (size_t) ms_n, tb_s, (size_t) tb_n,
                               has_idx, idx);
  Py_XDECREF(k1);
  Py_XDECREF(k2);
  Py_XDECREF(k3);
  return n;
}

/* Frame an exception as an 'I' err stream INLINE (the _send_error shim
   path): type name, str(), traceback text — mizu_ix_write_err truncates
   to the slot by construction, so the publish cannot fail. */
static int frame_err_exc(PyObject *exc, uint8_t *payload,
                         uint32_t inline_max, mizu_slot_hdr *hdr) {
  const char *tn = PyExceptionClass_Name((PyObject *) Py_TYPE(exc));
  PyObject *tname = PyUnicode_FromString(tn != NULL ? tn : "Exception");
  PyObject *msg = PyObject_Str(exc);
  if (msg == NULL) {
    PyErr_Clear();
    msg = PyUnicode_FromString("<unprintable exception>");
  }
  PyObject *tbs = traceback_text(exc);
  if (tname == NULL || msg == NULL || tbs == NULL) {
    Py_XDECREF(tname);
    Py_XDECREF(msg);
    Py_XDECREF(tbs);
    return 1;
  }
  size_t n = write_err_envelope(payload, inline_max, tname, msg, tbs, 0, 0);
  hdr->kind = MIZU_KIND_INLINE;
  hdr->len = (uint32_t) n;
  hdr->aux = MIZU_AUX_F_KEEPERLESS;
  Py_DECREF(tname);
  Py_DECREF(msg);
  Py_DECREF(tbs);
  return 0;
}

/* Publish the currently-held exception as the task's ERR result: the
   constructed, bounded (type name, message, traceback) envelope — never a
   pickled exception instance, whose unpicklable attributes or __traceback__
   would fail the publish (fail the task, never the worker). The traceback,
   then the message, truncate at a UTF-8 boundary to fit the slot's inline
   budget; framed INLINE in the sink's buffer wherever the envelope fits, so
   the publish itself cannot fail. Returns 0 on publish (or a cancel beat),
   nonzero on infrastructure failure. */
static int publish_exc(mizu_result_sink *sink, uint64_t sub_ident) {
  PyObject *exc = PyErr_GetRaisedException();
  const char *tn = PyExceptionClass_Name((PyObject *) Py_TYPE(exc));
  PyObject *tname = PyUnicode_FromString(tn != NULL ? tn : "Exception");
  PyObject *msg = PyObject_Str(exc);
  if (msg == NULL) {
    PyErr_Clear();
    msg = PyUnicode_FromString("<unprintable exception>");
  }
  PyObject *tbs = traceback_text(exc);
  /* a map runner annotates its error with the in-flight element index: it
     travels as the envelope's fourth element (ordinary task errors stay
     3-tuples); the truncation ladder below never touches it */
  PyObject *eidx = PyObject_GetAttrString(exc, "_pymizu_map_index");
  if (eidx == NULL) {
    PyErr_Clear();
  } else if (!PyLong_Check(eidx)) {
    Py_DECREF(eidx);
    eidx = NULL;
  }
  Py_DECREF(exc);
  if (tname == NULL || msg == NULL || tbs == NULL) {
    Py_XDECREF(tname);
    Py_XDECREF(msg);
    Py_XDECREF(tbs);
    Py_XDECREF(eidx);
    return 1;                    /* allocation failure: the worker goes down */
  }
  uint32_t budget = sink->inline_max;
  /* the ERR format keys on the task stream's submitter identity:
     a foreign submitter gets the neutral err stream every binding reads —
     the private pickle envelope would be unreadable there. Bounded by
     construction, INLINE, cannot fail */
  if (sub_ident != 0 && MIZU_IDENT_LANG(sub_ident) != MIZU_LANG_PYTHON) {
    uint64_t widx = 0;
    if (eidx != NULL) {
      unsigned long long v = PyLong_AsUnsignedLongLong(eidx);
      if (v == (unsigned long long) -1 && PyErr_Occurred())
        PyErr_Clear();
      else
        widx = (uint64_t) v;
    }
    size_t n = write_err_envelope(sink->payload, budget, tname, msg, tbs,
                                  eidx != NULL, widx);
    int rc = mizu_result_publish_err(sink, NULL, (uint32_t) n);
    Py_DECREF(tname);
    Py_DECREF(msg);
    Py_DECREF(tbs);
    Py_XDECREF(eidx);
    return rc < 0;
  }
  PyObject *env = NULL, *stream = NULL;
  for (int attempt = 0; attempt < 5; attempt++) {
    PyObject *cand = eidx != NULL ? PyTuple_Pack(4, tname, msg, tbs, eidx)
                                  : PyTuple_Pack(3, tname, msg, tbs);
    if (cand == NULL) goto infra;
    PyObject *s = pickle_dumps(cand);
    if (s == NULL) {
      Py_DECREF(cand);
      goto infra;
    }
    if ((uint64_t) PyBytes_GET_SIZE(s) <= (uint64_t) budget) {
      env = cand;
      stream = s;
      break;
    }
    Py_DECREF(s);
    Py_DECREF(cand);
    PyObject *shrunk;
    switch (attempt) {
    case 0:
      shrunk = utf8_truncate(tbs, budget / 2);
      Py_DECREF(tbs);
      tbs = shrunk;
      break;
    case 1:
      shrunk = PyUnicode_FromString("");
      Py_DECREF(tbs);
      tbs = shrunk;
      break;
    case 2:
      shrunk = utf8_truncate(msg, budget / 2);
      Py_DECREF(msg);
      msg = shrunk;
      break;
    default:
      shrunk = PyUnicode_FromString(
        "pymizu: task error (untransportable condition)");
      Py_DECREF(msg);
      msg = shrunk;
      break;
    }
    if (shrunk == NULL) goto infra;
  }
  int rc;
  if (stream != NULL) {
    memcpy(sink->payload, PyBytes_AS_STRING(stream),
           (size_t) PyBytes_GET_SIZE(stream));
    rc = mizu_result_publish_err(sink, NULL,
                                (uint32_t) PyBytes_GET_SIZE(stream));
  } else {
    /* below the inline guarantee (a tiny slot): the tiered stage carries
       the smallest envelope out of line */
    env = eidx != NULL ? PyTuple_Pack(4, tname, msg, tbs, eidx)
                       : PyTuple_Pack(3, tname, msg, tbs);
    if (env == NULL) goto infra;
    rc = mizu_result_publish_err(sink, (void *) env, 0);
  }
  Py_DECREF(env);
  Py_XDECREF(stream);
  Py_DECREF(tname);
  Py_DECREF(msg);
  Py_DECREF(tbs);
  Py_XDECREF(eidx);
  return rc < 0;
infra:
  Py_XDECREF(tname);
  Py_XDECREF(msg);
  Py_XDECREF(tbs);
  Py_XDECREF(eidx);
  return 1;
}

/* The entry's byte span for the task-magic dispatch: INLINE,
   RAWVEC and STR1 in place; a SHM_RAW entry opened first through the
   read ctx's open cache (a spilled task stream's offsets are stream
   offsets, not entry-payload offsets). Private frames are codec streams
   on INLINE / SHM_RAW, so the inline byte tiers carry only crafted
   entries; RAWSPILL is skipped (its bytes are vector data, not a
   stream). NULL for every other kind, and for a vanished region
   (ctx->gone set). */
static const uint8_t *pool_entry_bytes(const mizu_slot_hdr *hdr,
                                       const uint8_t *payload, size_t limit,
                                       mizu_read_ctx *ctx, size_t *out_len) {
  /* the same one-read discipline as read_frame */
  const uint32_t kind = hdr->kind;
  const uint32_t len = hdr->len;
  const uint64_t aux = hdr->aux;
  switch (kind) {
  case MIZU_KIND_INLINE:
  case MIZU_KIND_RAWVEC:
  case MIZU_KIND_STR1:
    /* every inline tier is bounded to the slot — the dispatch reads
       stream offsets off this span */
    if (len > limit) return NULL;
    *out_len = len;
    return payload;
  case MIZU_KIND_SHM_RAW: {
    if (len == 0 || len >= MIZU_NAME_MAX) return NULL;
    mizu_shm *shm = mizu_read_region(ctx, payload, len);
    if (shm == NULL) return NULL;
    *out_len = aux != 0 && aux <= (uint64_t) shm->size ?
      (size_t) aux : (size_t) shm->size;
    return (const uint8_t *) shm->addr;
  }
  default:
    return NULL;
  }
}

/* The task-stream path: decode and run (pymizu_ix_task_run stashes the
   submitter identity ahead of every field read), then publish under the
   foreign result policy — a foreign submitter's result stages through the
   handle's policy fields (the capability mask rides the stash), a
   decline there recovered as the task's error stream. */
static int py_exec_task(mizu_result_sink *sink, const uint8_t *bytes,
                        size_t blen, MizuHandleCtx *hctx,
                        mizu_read_ctx *rctx) {
  uint64_t sub_ident = MIZU_IDENT(MIZU_LANG_BYTES, 0);
  /* the kind byte at stream offset 4: kind 2 is the map runner — decoded
     and run against the named region by the binding's own runner loop */
  PyObject *value = blen > MIZU_IX_TASK_OFF_KIND &&
      bytes[MIZU_IX_TASK_OFF_KIND] == MIZU_IX_TASK_RUNNER ?
    pymizu_ix_runner_run(bytes, blen, &sub_ident) :
    pymizu_ix_task_run(bytes, blen, &sub_ident, rctx);
  if (value == NULL) {
    if (!PyErr_ExceptionMatches(PyExc_Exception))
      return 1;      /* BaseException: the worker goes down */
    return publish_exc(sink, sub_ident);
  }
  const int foreign = MIZU_IDENT_LANG(sub_ident) != 0 &&
    MIZU_IDENT_LANG(sub_ident) != MIZU_LANG_PYTHON;
  if (foreign && hctx != NULL) {
    hctx->peer_lang = MIZU_IDENT_LANG(sub_ident);
    hctx->peer_caps = MIZU_IDENT_CAPS(sub_ident);
  }
  int rc = mizu_result_publish(sink, (void *) value);
  Py_DECREF(value);
  if (foreign && hctx != NULL) {
    hctx->peer_lang = 0;
    hctx->peer_caps = 0;
  }
  if (rc < 0 && PyErr_Occurred()) {
    /* staging the result failed (a value without a portable home):
       recover as the task's error stream */
    rc = publish_exc(sink, sub_ident) != 0 ? -1 : 0;
  }
  return rc < 0;
}

/* The worker's task: decode the (callable, args, kwargs) frame, call, and
   publish through the sink. Two error disciplines, both honored without a
   longjmp: a task's own error (any Exception) is caught into the
   constructed envelope at every reentry depth — `catching` needs no
   distinction — and KeyboardInterrupt / SystemExit escape as infrastructure
   failure (the hard-crash semantics: the worker goes down and the reaper's
   DIED verdict fails the task). Runs with the GIL held: the worker veneer
   never releases it. The dispatch ahead of the private read: a task stream
   (an 'I' frame with the task tag at stream offset 2) runs the task-stream path;
   a foreign private frame ('R' or an R_Serialize 'B'/'X'/'A' at a Python
   worker — the registry test the channel read hook runs) fails with the
   neutral err stream; the target-byte check is one byte compare between a
   torn or mis-stamped stream and executing another language's code. */
static int py_exec(const mizu_slot_hdr *hdr, const uint8_t *payload,
                   size_t limit, mizu_result_sink *sink, int catching,
                   mizu_read_ctx *ctx) {
  (void) catching;
  MizuHandleCtx *hctx = (MizuHandleCtx *) ctx->binding_ctx;
  if (hctx != NULL) {
    /* the per-task reset: a raised foreign-result publish leaves the
       handle's policy fields set — a later task must not inherit them */
    hctx->peer_lang = 0;
    hctx->peer_caps = 0;
  }
  if (hctx != NULL && hctx->exec_fail == PYMIZU_EXEC_FAIL_DECODE) {
    /* test-only seam (_exec_fail): the decode-failure arm */
    PyErr_SetString(MizuError, "pymizu: corrupt task payload");
    return publish_exc(sink, 0);
  }
  if (hctx != NULL && hctx->exec_fail == PYMIZU_EXEC_FAIL_GONE) {
    /* test-only: the vanished-payload arm (a gone task-entry read) */
    mizu_result_publish_lost(sink);
    return 0;
  }
  size_t blen = 0;
  const uint8_t *bytes = pool_entry_bytes(hdr, payload, limit, ctx, &blen);
  if (bytes == NULL && ctx->gone) {
    /* the enqueuer died and its region went along: the task can never
       run anywhere — it fails as LOST (no death verdict on the worker),
       and the drain continues */
    mizu_result_publish_lost(sink);
    return 0;
  }
  if (bytes != NULL) {
    if (blen > MIZU_IX_TASK_OFF_TAG && bytes[0] == MIZU_INTEROP_MAGIC &&
        bytes[MIZU_IX_TASK_OFF_TAG] == MIZU_IX_TAG_TASK) {
      if (blen > MIZU_IX_TASK_OFF_TARGET &&
          bytes[MIZU_IX_TASK_OFF_TARGET] != MIZU_LANG_PYTHON) {
        PyErr_Format(MizuError,
                     "pymizu: task language mismatch (the task targets "
                     "language %u, this worker is Python)",
                     (unsigned) bytes[MIZU_IX_TASK_OFF_TARGET]);
        return publish_exc(sink, MIZU_IDENT(MIZU_LANG_BYTES, 0));
      }
      return py_exec_task(sink, bytes, blen, hctx, ctx);
    }
    if (bytes[0] == MIZU_CODEC_MAGIC || mizu_stream_is_r_private(bytes[0])) {
      PyErr_SetString(MizuError, "pymizu: task in a foreign private codec");
      return publish_exc(sink, MIZU_IDENT(MIZU_LANG_BYTES, 0));
    }
  }
  /* a spilled private frame reads from the bytes the dispatch already
     resolved — a second open would be a cache probe at best */
  PyObject *task = hdr->kind == MIZU_KIND_SHM_RAW && bytes != NULL ?
    read_stream(bytes, blen, ctx) : read_impl(hdr, payload, limit, ctx);
  if (task == NULL) {
    if (ctx->gone) {
      mizu_result_publish_lost(sink);
      return 0;
    }
    return publish_exc(sink, 0);   /* the decode failure is the task's error */
  }
  PyObject *fn = NULL, *args = NULL, *kwargs = NULL;
  int shape_ok = PyTuple_Check(task) && PyTuple_GET_SIZE(task) == 3;
  if (shape_ok) {
    fn = PyTuple_GET_ITEM(task, TASKFRAME_FN);
    args = PyTuple_GET_ITEM(task, TASKFRAME_ARGS);
    kwargs = PyTuple_GET_ITEM(task, TASKFRAME_KWARGS);
    shape_ok = PyCallable_Check(fn) && PyTuple_Check(args) &&
               (kwargs == Py_None || PyDict_Check(kwargs));
  }
  if (!shape_ok) {
    Py_DECREF(task);
    PyErr_SetString(MizuError, "pymizu: corrupt task payload");
    return publish_exc(sink, 0);
  }
  PyObject *value =
    PyObject_Call(fn, args, kwargs == Py_None ? NULL : kwargs);
  Py_DECREF(task);
  if (value == NULL) {
    if (!PyErr_ExceptionMatches(PyExc_Exception))
      return 1;      /* BaseException: the worker goes down; the exception
                        stays set for the worker entry to report */
    return publish_exc(sink, 0);
  }
  int rc = mizu_result_publish(sink, (void *) value);
  Py_DECREF(value);
  if (rc < 0 && PyErr_Occurred()) {
    /* staging the result failed (an unpicklable object): recover as the
       task's ERR result. The handle's recorded stage error is stale-only —
       nothing reads it while exec keeps returning 0. */
    rc = publish_exc(sink, 0) != 0 ? -1 : 0;
  }
  return rc < 0;
}

// The channel handle ---------------------------------------------------------------

// Notify records (the asyncio / concurrent.futures bridge over the core's watch) ----

/* Per armed handle one MizuNotify record bridges the core's persistent
   pure-C watch and a Python-level wake: an asyncio loop's
   call_soon_threadsafe (loop set), or a direct call under the GIL (loop
   NULL — the PoolExecutor's stdlib futures, whose set_result is
   thread-safe by design). The watch callback runs on the core's listener
   thread: a coalescing CAS, then — under PyGILState — the wake. The
   scheduled trampoline clears the flag first, so a signal landing
   mid-drain schedules afresh; spurious and stale signals are absorbed by
   the drain's re-check, as the core's arm protocol intends.
   Refs: 1 from create to handle teardown, +1 while armed, +1 per
   scheduled trampoline. Every decrement holds the GIL (teardown and the
   trampoline run with it; the callback takes it before any Python call),
   so the count never races — the listener thread only increments.
   Teardown unwatches first (the stop synchronizes with an in-flight
   callback), so no callback ever runs against a freed record; a queued
   trampoline sees dead set and no-ops. */
typedef struct MizuNotify {
  struct MizuNotify *next; /* the live-record registry (the AtExit fini) */
  PyObject *loop;          /* the captured asyncio loop; NULL in direct mode */
  PyObject *drain_cb;
  PyObject *call_soon;     /* cached loop.call_soon_threadsafe (NULL in
                              direct mode or on a lookup failure, which
                              falls back to the by-name call per wake) */
  PyObject *capsule;       /* this record as the trampoline's argument */
  void *core;              /* the mizu_channel/mizu_pool while watching */
  _Atomic int scheduled;   /* the coalescing flag: one wake per burst */
  _Atomic int refs;        /* create + armed + scheduled trampolines */
  int is_pool;
  int watching;
  int armed;               /* the core arm and the armed ref are held */
  _Atomic int dead;        /* torn down: a queued trampoline no-ops (also
                              read lock-free by the watch callback) */
  unsigned long arm_thread; /* the arming thread (the drain's loop thread) */
} MizuNotify;

static MizuNotify *notify_registry;
static PyObject *notify_trampoline;

/* The direct-mode drain runs ON the core's listener thread (the
   executor's loop-free arm): a handle teardown landing here — a destroy
   racing in from another thread, completed by the drain's last in-flight
   verb — would run the core's watch stop from inside the watched
   callback, and the stop's queue-drain sync deadlocks. The teardown
   hands off to a detached thread instead (the guard is at the teardown
   sites); its unwatch then parks on the handler's completion exactly as
   designed. The marker is set around the drain only (loop-mode wakes
   run on the loop's thread, never here). */
static _Thread_local MizuNotify *notify_cb_active;

static int deferred_teardown(MizuNotify **notify_slot,
                             MizuViewCache **vcache_slot, void *core,
                             int is_pool);

static void notify_unref(MizuNotify *rec) {
  if (atomic_fetch_sub_explicit(&rec->refs, 1, memory_order_acq_rel) == 1) {
    Py_DECREF(rec->capsule);
    PyMem_Free(rec);
  }
}

/* The registry and every Python-ref mutation run with the GIL (create and
   teardown on handle-owning threads, the fini at interpreter exit). */
static void notify_registry_drop(MizuNotify *rec) {
  if (notify_registry == rec) {
    notify_registry = rec->next;
    return;
  }
  for (MizuNotify *r = notify_registry; r != NULL; r = r->next)
    if (r->next == rec) {
      r->next = rec->next;
      return;
    }
}

static void notify_core_unwatch(MizuNotify *rec) {
  if (rec->is_pool)
    (void) mizu_pool_notify_unwatch((mizu_pool *) rec->core);
  else
    (void) mizu_channel_notify_unwatch((mizu_channel *) rec->core);
}

/* The core's watch stop waits out an in-flight callback, and that
   callback may be blocked acquiring the GIL its stopper holds — held
   throughout, the two park on each other. Drop the GIL around the stop
   (dead is stored before the unwatch, so the callback no-ops once it
   runs). notify_fini fires with the interpreter half-down: only release
   a GIL we actually hold. */
static void notify_unwatch_sync(MizuNotify *rec) {
  if (PyGILState_Check()) {
    PyThreadState *save = PyEval_SaveThread();
    notify_core_unwatch(rec);
    PyEval_RestoreThread(save);
  } else {
    notify_core_unwatch(rec);
  }
}

static void notify_core_disarm(MizuNotify *rec) {
  if (rec->is_pool)
    (void) mizu_pool_notify_arm((mizu_pool *) rec->core, 0);
  else
    (void) mizu_channel_notify_arm((mizu_channel *) rec->core, 0, NULL);
}

/* Handle teardown (the destroy veneers' teardown and the deallocs):
   tombstone the record so a queued trampoline no-ops, stop the watch
   (synchronizes with an in-flight callback), disarm, drop the Python
   refs, release the held refs. core_ok is 0 on a forked child's abandon
   path: the heap record and its Python refs release, but no core verb
   runs (the listener machinery is the parent's). Runs with the GIL,
   ahead of the core handle's destroy. */
static void notify_teardown(MizuNotify **slot, int core_ok) {
  MizuNotify *rec = *slot;
  if (rec == NULL) return;
  *slot = NULL;
  notify_registry_drop(rec);
  rec->dead = 1;
  if (core_ok && rec->watching) {
    rec->watching = 0;
    notify_unwatch_sync(rec);
  }
  if (rec->armed) {
    rec->armed = 0;
    if (core_ok) notify_core_disarm(rec);
    notify_unref(rec);         /* the armed ref */
  }
  Py_CLEAR(rec->loop);
  Py_CLEAR(rec->drain_cb);
  Py_CLEAR(rec->call_soon);
  notify_unref(rec);           /* the create ref (the capsule rides it) */
}

/* Stop every live watch before the interpreter goes down (the core's
   listener thread may outlive it); the records stay — their handles'
   teardown unrefs as usual. Registered with Py_AtExit at module init. */
static void notify_fini(void) {
  for (MizuNotify *rec = notify_registry; rec != NULL; rec = rec->next)
    if (rec->watching) {
      rec->watching = 0;
      notify_unwatch_sync(rec);
    }
}

static MizuNotify *notify_alloc(MizuNotify **slot, void *core, int is_pool) {
  MizuNotify *rec = PyMem_Calloc(1, sizeof(*rec));
  if (rec == NULL) return NULL;
  rec->capsule = PyCapsule_New(rec, "pymizu._notify", NULL);
  if (rec->capsule == NULL) {
    PyMem_Free(rec);
    return NULL;
  }
  atomic_init(&rec->scheduled, 0);
  atomic_init(&rec->refs, 1);   /* the create ref */
  rec->core = core;
  rec->is_pool = is_pool;
  rec->next = notify_registry;
  notify_registry = rec;
  *slot = rec;
  return rec;
}

/* The core's watch callback (any thread; the GIL is entered, never
   assumed): coalesce the burst to one wake. Loop mode schedules the
   trampoline; direct mode resolves in place and clears the flag only
   after — a signal landing mid-drain coalesces into the drain's own
   re-check instead of running a second drain concurrently. A
   RuntimeError from call_soon_threadsafe is a closed loop: disarm (the
   loop's own pending-future warnings are the user's signal); a later arm
   captures a fresh loop. */
static void notify_cb(void *ctx) {
  MizuNotify *rec = (MizuNotify *) ctx;
  int expected = 0;
  if (!atomic_compare_exchange_strong_explicit(&rec->scheduled, &expected, 1,
                                               memory_order_acq_rel,
                                               memory_order_acquire))
    return;
  /* a torn-down record needs no wake: return without the GIL — the
     teardown's stop sync may be parked on this very callback, so the time
     spent blocked on the GIL here is the deadlock window */
  if (atomic_load_explicit(&rec->dead, memory_order_acquire)) {
    atomic_store_explicit(&rec->scheduled, 0, memory_order_release);
    return;
  }
  PyGILState_STATE gil = PyGILState_Ensure();
  if (rec->loop == NULL) {
    notify_cb_active = rec;
    if (!rec->dead && rec->drain_cb != NULL) {
      PyObject *r = PyObject_CallNoArgs(rec->drain_cb);
      if (r == NULL) PyErr_WriteUnraisable(rec->drain_cb);
      else Py_DECREF(r);
    }
    notify_cb_active = NULL;
    atomic_store_explicit(&rec->scheduled, 0, memory_order_release);
    PyGILState_Release(gil);
    return;
  }
  atomic_fetch_add_explicit(&rec->refs, 1, memory_order_relaxed);
  PyObject *r;
  if (rec->call_soon != NULL) {
    PyObject *cargs[2] = {notify_trampoline, rec->capsule};
    r = PyObject_Vectorcall(rec->call_soon, cargs, 2, NULL);
  } else {
    r = PyObject_CallMethod(rec->loop, "call_soon_threadsafe", "OO",
                            notify_trampoline, rec->capsule);
  }
  if (r == NULL) {
    if (PyErr_ExceptionMatches(PyExc_RuntimeError)) {
      PyErr_Clear();
      if (rec->armed) {
        rec->armed = 0;
        notify_core_disarm(rec);
        Py_CLEAR(rec->loop);
        Py_CLEAR(rec->drain_cb);
        Py_CLEAR(rec->call_soon);
        notify_unref(rec);     /* the armed ref */
      }
    } else {
      PyErr_WriteUnraisable(rec->drain_cb);
    }
    /* no trampoline will run: release the coalesce flag with the ref —
       left set, every later signal is absorbed as already-scheduled */
    atomic_store_explicit(&rec->scheduled, 0, memory_order_release);
    notify_unref(rec);         /* the scheduled ref: no trampoline will run */
  } else {
    Py_DECREF(r);
  }
  PyGILState_Release(gil);
}

/* The scheduled wake (the asyncio loop's thread): clear the coalescing
   flag first — a signal landing mid-drain schedules a fresh trampoline,
   which the drain's re-check absorbs. An escaping drain error propagates
   to the loop's exception handler, the asyncio idiom; the scheduled ref
   releases either way. */
static PyObject *notify_trampoline_call(PyObject *Py_UNUSED(self),
                                        PyObject *cap) {
  MizuNotify *rec =
    (MizuNotify *) PyCapsule_GetPointer(cap, "pymizu._notify");
  if (rec == NULL) return NULL;
  atomic_store_explicit(&rec->scheduled, 0, memory_order_release);
  PyObject *r = NULL;
  if (!rec->dead && rec->drain_cb != NULL)
    r = PyObject_CallNoArgs(rec->drain_cb);
  notify_unref(rec);           /* the scheduled ref */
  if (r == NULL && !PyErr_Occurred())
    Py_RETURN_NONE;            /* a skipped drain (torn down or disarmed) */
  return r;
}

static PyMethodDef notify_trampoline_def = {
  "_notify_trampoline", (PyCFunction) notify_trampoline_call, METH_O, NULL};

/* The arm's Python half, after the core arm succeeds: store the loop and
   drain refs (replacing any previous) and take the armed ref once per arm
   cycle. The callable check ran at the veneer. */
static void notify_store(MizuNotify *rec, PyObject *loop, PyObject *cb) {
  if (loop == Py_None) loop = NULL;
  Py_INCREF(cb);
  Py_XINCREF(loop);
  PyObject *call_soon = NULL;
  if (loop != NULL) {
    call_soon = PyObject_GetAttrString(loop, "call_soon_threadsafe");
    if (call_soon == NULL) PyErr_Clear();   /* the by-name call retries */
  }
  Py_XDECREF(rec->loop);
  Py_XDECREF(rec->drain_cb);
  Py_XDECREF(rec->call_soon);
  rec->loop = loop;
  rec->drain_cb = cb;
  rec->call_soon = call_soon;
  /* a trampoline queued on a replaced loop never runs (asyncio discards
     pending callbacks at close): clear the coalesce flag or it absorbs
     every later signal. On the same live loop the reset is benign — a
     genuinely queued trampoline re-arms it, and a double-schedule costs
     one idempotent drain. */
  atomic_store_explicit(&rec->scheduled, 0, memory_order_release);
  /* the arming thread moves with every store: a loop change re-arms from
     the new loop's thread without a C disarm */
  rec->arm_thread = PyThread_get_thread_ident();
  if (!rec->armed) {
    rec->armed = 1;
    atomic_fetch_add_explicit(&rec->refs, 1, memory_order_relaxed);
  }
}

/* Lenient on a closed handle (the drain's defensive disarm), a no-op when
   never armed. */
static void notify_disarm(void *core, MizuNotify *rec, int is_pool) {
  if (rec == NULL || !rec->armed) return;
  rec->armed = 0;
  if (core != NULL) {
    if (is_pool)
      (void) mizu_pool_notify_arm((mizu_pool *) core, 0);
    else
      (void) mizu_channel_notify_arm((mizu_channel *) core, 0, NULL);
  }
  Py_CLEAR(rec->loop);
  Py_CLEAR(rec->drain_cb);
  Py_CLEAR(rec->call_soon);
  notify_unref(rec);           /* the armed ref */
}

static int notify_drain_check(PyObject *cb) {
  if (PyCallable_Check(cb)) return 0;
  PyErr_SetString(PyExc_TypeError, "pymizu: drain_cb must be callable");
  return -1;
}

/* The `aio` getset pair shared by both handle kinds: the Python-side
   async state object, owned by the handle (the cycle handle -> state ->
   facade -> handle rides the type's GC). */
static PyObject *aio_get(PyObject *state) {
  if (state == NULL) Py_RETURN_NONE;
  Py_INCREF(state);
  return state;
}

static int aio_set(PyObject **slot, PyObject *v) {
  if (v == NULL) {
    PyErr_SetString(PyExc_TypeError, "pymizu: cannot delete _aio");
    return -1;
  }
  Py_INCREF(v);
  Py_XDECREF(*slot);
  *slot = v;
  return 0;
}

typedef struct {
  PyObject_HEAD
  mizu_channel *core;
  mizu_channel *zombie;  /* a destroy deferred to the last in-flight verb */
  long self_pid;
  unsigned in_flight;    /* active core calls (GIL-guarded — a free-threaded
                            build needs a real lock here) */
  MizuViewCache *vcache; /* the binding.ctx view cache, for teardown */
  MizuNotify *notify;    /* the notify record, lazily from the first arm */
  PyObject *aio_state;   /* the Python async state (pymizu._aio), owned */
  MIZU_ATOMIC(unsigned) verb_active;  /* the one-thread-per-side guard */
} MizuChannel;

/* The threading-contract guards (libmizu "Handle threading" — the contract
   comment rides the vendored mizu.h): one thread per handle role at a
   time. Non-blocking — a second concurrent verb in the same role raises
   ConcurrentUseError instead of racing the core's single-writer words
   (ring tails, the staging checkout, the result-slot scan), whose failure
   modes are silent. A plain acquire/release pair on the handle object:
   correct with or without the GIL, two atomics per verb. The verbs the
   roles leave unguarded (zero-timeout polls, GIL-held reads) are fenced
   from a pool stop's release by the stop gate (pool_stop_gate). */
static int role_enter(MIZU_ATOMIC(unsigned) *slot, const char *msg) {
  if (atomic_exchange_explicit(slot, 1u, memory_order_acquire)) {
    PyErr_SetString(MizuConcurrentUseError, msg);
    return -1;
  }
  return 0;
}
static void role_leave(MIZU_ATOMIC(unsigned) *slot) {
  atomic_store_explicit(slot, 0u, memory_order_release);
}

static const char chan_concurrent_msg[] =
  "pymizu: concurrent verbs on one channel side — a channel side is "
  "confined to one thread at a time; serialize its send/recv calls "
  "(libmizu 'Handle threading')";
static const char pool_producer_msg[] =
  "pymizu: concurrent submits on one pool handle — a pool handle is "
  "single-producer; serialize its submit family on one thread, attach() "
  "one submitter handle per thread, or use PoolExecutor (libmizu 'Handle "
  "threading')";
static const char pool_waiter_msg[] =
  "pymizu: concurrent waits on one pool handle — a pool handle's waiting "
  "half (collect, collect_any, collect_all, ready_wait, stop) is confined "
  "to one thread at a time; it may differ from the producer's thread "
  "(libmizu 'Handle threading')";
static const char chan_async_msg[] =
  "pymizu: a blocking receive on a side with an armed async consumer is "
  "confined to the consumer's event-loop thread";

/* The pin release: a ref-carrying task stream pins the spec
   object at stage — one INCREF there, this DECREF at the entry's
   claim-side release, so a region can never recycle under an identifier
   in flight. Fires only on the handle-owning thread; submitter handles
   release the GIL around the verb, so reacquire. */
static void py_drop(void *Py_UNUSED(ctx), void *pin) {
  PyGILState_STATE gil = PyGILState_Ensure();
  Py_DECREF((PyObject *) pin);
  PyGILState_Release(gil);
}

static void chan_binding(mizu_binding *b) {
  mizu_binding_init(b);
  b->stage = py_stage;
  b->read = py_chan_read;   /* the consume-on-decline read_fn; pools keep
                               py_read */
  b->check = py_check;
  b->ident = MIZU_PY_IDENT;
  b->drop = py_drop;
  /* exec/park/sweep NULL: a channel never evals; submitter handles
     release the GIL around the whole verb, so no park hook. */
}

static mizu_channel *chan_get(MizuChannel *self) {
  mizu_channel *c = self->core;
  if (c == NULL) {
    PyErr_SetString(PyExc_ValueError, "pymizu: channel handle is closed");
    return NULL;
  }
  if (self->self_pid != mizu_self_pid()) {
    PyErr_SetString(MizuError, "pymizu: channel handles do not survive fork()");
    return NULL;
  }
  return c;
}

/* The errcat -> exception mapping shared by the channel and pool
   raisers; the pool's two extra categories are pool_raise's ahead of
   the fallback. */
static PyObject *raise_errcat(mizu_errcat cat, const char *msg) {
  switch (cat) {
  case MIZU_ERRCAT_INTERRUPTED:
    PyErr_SetNone(PyExc_KeyboardInterrupt);
    break;
  case MIZU_ERRCAT_NOSPACE:
  case MIZU_ERRCAT_NOMEMORY:
  case MIZU_ERRCAT_EXISTS: {
    PyObject *bytes = shm_bytes_parse(msg);
    shm_raise(bytes, "pymizu: %s", msg);
    Py_XDECREF(bytes);
    break;
  }
  default:
    PyErr_Format(MizuError, "pymizu: %s", msg);
    break;
  }
  return NULL;
}

/* Raise a MIZU_ERR from a handle verb. A callback that already set a Python
   error (the check hook's KeyboardInterrupt, a stage/read failure) wins. */
static PyObject *raise_handle(mizu_channel *c) {
  if (PyErr_Occurred()) return NULL;
  return raise_errcat(mizu_channel_errcat(c), mizu_channel_error(c));
}

/* Resolve a finished verb's status. Callers run chan_call_done first, so
   MIZU_ERR is already raised — and a deferred teardown may already have
   run, freeing the core handle: never take it here. */
static PyObject *status_or_sentinel(mizu_status st, PyObject *on_ok) {
  switch (st) {
  case MIZU_OK:        Py_INCREF(on_ok); return on_ok;
  case MIZU_FULL:      Py_INCREF(SentFull); return SentFull;
  case MIZU_TIMEOUT:   Py_INCREF(SentTimeout); return SentTimeout;
  case MIZU_CLOSED:    Py_INCREF(SentClosed); return SentClosed;
  case MIZU_PEER_GONE: Py_INCREF(SentGone); return SentGone;
  default:
    PyErr_SetString(MizuError, "pymizu: unexpected channel status");
    return NULL;
  }
}

/* The destroy half of the in-flight fence: the core handle and the
   binding ctx its callbacks consult release together (destroy first —
   the core's teardown read paths may consult the binding). Runs only
   with the count at zero — no core call can be inside, and chan_get
   fails every later one. */
static void chan_teardown(MizuChannel *self, mizu_channel *c) {
  PYMIZU_ASSERT(c != NULL);
  PYMIZU_ASSERT(self->in_flight == 0);
  if (notify_cb_active != NULL && self->notify != NULL &&
      self->notify == notify_cb_active &&
      deferred_teardown(&self->notify, &self->vcache, c, 0))
    return;
  notify_teardown(&self->notify, 1);
  mizu_channel_destroy(c);
  view_cache_free(self->vcache);
  self->vcache = NULL;
}

static void chan_abandon(MizuChannel *self, mizu_channel *c) {
  notify_teardown(&self->notify, 0);
  mizu_channel_abandon(c);
#ifdef MIZU_TEST_HOOKS
  pymizu_test_record("channel-abandon");
#endif
  view_cache_free(self->vcache);
  self->vcache = NULL;
}

/* The matching decrement of a verb's in-flight count: the last verb out
   runs a deferred teardown (Channel_destroy's, or Channel_close's
   completed rendezvous). */
static void chan_in_flight_done(MizuChannel *self) {
  PYMIZU_ASSERT(self->in_flight > 0);
  if (--self->in_flight == 0 && self->zombie != NULL) {
    mizu_channel *z = self->zombie;
    self->zombie = NULL;
    chan_teardown(self, z);
  }
}

/* Close out a GIL-released core call: read the handle's error record
   while the in-flight count still pins it, then drop the count (a
   deferred teardown may run here). True on MIZU_ERR, with the exception
   set. */
static int chan_call_done(MizuChannel *self, mizu_channel *c,
                          mizu_status st) {
  PYMIZU_ASSERT(PyGILState_Check());
  if (st == MIZU_ERR) raise_handle(c);
  chan_in_flight_done(self);
  return st == MIZU_ERR;
}

/* Indefinite veneer waits slice into bounded core calls of this length: a
   destroy on another thread is observed between slices (so the deferred
   teardown runs promptly) instead of parking forever. */
#define MIZU_PY_WAIT_SLICE_MS 100.0

/* Waiting channel verbs drop the GIL around core calls; single send keeps
   it. The in-flight count pins every call against Channel_destroy on another
   thread (a reducer can drop the GIL even on the held path): an unmap under
   an in-flight call is a segv. The GIL itself serializes the count, and the
   matching chan_call_done must run once the GIL is back. */
#define CHAN_ALLOW_THREADS(self) \
  PYMIZU_ASSERT(PyGILState_Check()); \
  PYMIZU_ASSERT((self)->in_flight < UINT_MAX); \
  (self)->in_flight++; \
  PyThreadState *_save = PyEval_SaveThread()
#define CHAN_RESUME() \
  do { \
    PyEval_RestoreThread(_save); \
    PYMIZU_ASSERT(PyGILState_Check()); \
  } while (0)
#define CHAN_CALL(self, c, st, expr, err) \
  do { \
    CHAN_ALLOW_THREADS(self); \
    (st) = (expr); \
    CHAN_RESUME(); \
    (err) = chan_call_done((self), (c), (st)); \
  } while (0)
#define CHAN_CALL_GIL(self, c, st, expr, err) \
  do { \
    PYMIZU_ASSERT(PyGILState_Check()); \
    PYMIZU_ASSERT((self)->in_flight < UINT_MAX); \
    (self)->in_flight++; \
    (st) = (expr); \
    (err) = chan_call_done((self), (c), (st)); \
  } while (0)

/* seconds (None waits indefinitely) to the core's timeout_ms; the
   double conversion itself is the core's mizu_timeout_ms. */
static int timeout_ms_of(PyObject *arg, double *out) {
  if (arg == Py_None) {
    *out = -1;
    return 0;
  }
  double t = PyFloat_AsDouble(arg);
  if (t == -1 && PyErr_Occurred()) return -1;
  /* the core maps non-finite input to an indefinite wait: a NaN would
     park forever where a 0 or a negative returns at once */
  if (isnan(t)) {
    PyErr_SetString(PyExc_ValueError,
                    "pymizu: timeout must be a number of seconds, not NaN");
    return -1;
  }
  *out = mizu_timeout_ms(t);
  return 0;
}

/* The keyword-bearing half: the running CPython's own tuple parser owns
   binding and version-specific errors, including 3.13+'s suggestions. */
static int fast_kw_native(PyObject *const *args, Py_ssize_t nargs,
                          PyObject *kwnames, const char *fname,
                          PyObject *const *kw, Py_ssize_t min,
                          Py_ssize_t max, PyObject **slots) {
  PyObject *tuple = PyTuple_New(nargs);
  PyObject *kwargs = PyDict_New();
  int rc = 0;
  if (tuple == NULL || kwargs == NULL) goto done;
  for (Py_ssize_t i = 0; i < nargs; i++) {
    Py_INCREF(args[i]);
    PyTuple_SET_ITEM(tuple, i, args[i]);
  }
  PyObject *const *kwstack = args + nargs;
  const Py_ssize_t nkwargs = PyTuple_GET_SIZE(kwnames);
  for (Py_ssize_t j = 0; j < nkwargs; j++) {
    PyObject *name = PyTuple_GET_ITEM(kwnames, j);
    /* an exact str copy keeps a subclass's __hash__/__eq__ out of the fallback */
    PyObject *key = PyUnicode_FromObject(name);
    if (key == NULL || PyDict_SetItem(kwargs, key, kwstack[j]) < 0) {
      Py_XDECREF(key);
      goto done;
    }
    Py_DECREF(key);
  }
  char fmt[224];
  if (min == 0)
    snprintf(fmt, sizeof fmt, "|%s:%.200s", max == 2 ? "OO" : "O", fname);
  else if (min == max)
    snprintf(fmt, sizeof fmt, "%s:%.200s", max == 2 ? "OO" : "O", fname);
  else
    snprintf(fmt, sizeof fmt, "O|O:%.200s", fname);
  char *kwlist[3] = {NULL, NULL, NULL};
  for (Py_ssize_t i = 0; i < max; i++) {
    const char *name = PyUnicode_AsUTF8(kw[i]);
    if (name == NULL) goto done;
    kwlist[i] = (char *) name;
    slots[i] = NULL;
  }
  rc = max == 1 ?
    PyArg_ParseTupleAndKeywords(tuple, kwargs, fmt, kwlist, &slots[0]) :
    PyArg_ParseTupleAndKeywords(tuple, kwargs, fmt, kwlist, &slots[0], &slots[1]);
done:
  Py_XDECREF(kwargs);
  Py_XDECREF(tuple);
  return rc;
}

/* The METH_FASTCALL|METH_KEYWORDS parse for the hot verbs' formats (1-2
   plain "O" slots, keyword names interned at init). Calls without keywords
   bind directly; keyword calls delegate to CPython's native parser. `kw`
   holds the interned name per slot, `min` the required count, `max` the slot
   count. On success slots hold borrowed references (unfilled optionals
   NULL). 1 ok, 0 with an exception set. */
static int fast_kw_parse(PyObject *const *args, Py_ssize_t nargs,
                         PyObject *kwnames, const char *fname,
                         PyObject *const *kw, Py_ssize_t min,
                         Py_ssize_t max, PyObject **slots) {
  const Py_ssize_t nkwargs = kwnames != NULL ? PyTuple_GET_SIZE(kwnames) : 0;
  if (nkwargs != 0)
    return fast_kw_native(args, nargs, kwnames, fname, kw, min, max, slots);
  if (nargs > max) {
    PyErr_Format(PyExc_TypeError,
                 "%.200s() takes at most %zd argument%s (%zd given)",
                 fname, max, max == 1 ? "" : "s", nargs);
    return 0;
  }
  if (nargs < min) {
    PyErr_Format(PyExc_TypeError,
                 "%.200s() missing required argument '%U' (pos %zd)",
                 fname, kw[nargs], nargs + 1);
    return 0;
  }
  for (Py_ssize_t i = 0; i < max; i++)
    slots[i] = i < nargs ? args[i] : NULL;
  return 1;
}

static MizuChannel *chan_wrap(mizu_channel *c, MizuViewCache *vc) {
  MizuChannel *self = (MizuChannel *) MizuChannelType.tp_alloc(&MizuChannelType, 0);
  if (self == NULL) return NULL;
  self->core = c;
  self->self_pid = mizu_self_pid();
  self->vcache = vc;
  return self;
}

// Verbs ----------------------------------------------------------------------------

PyDoc_STRVAR(send_doc,
"send(x) -> None | sentinel\n\n\
Publish a message to the peer. Never blocks for ring space: returns\n\
pymizu.FULL when the ring is full, pymizu.CLOSED / pymizu.PEER_GONE on a\n\
closed or dead peer; None on a successful publish.");

static PyObject *Channel_send(MizuChannel *self, PyObject *arg) {
  mizu_channel *c = chan_get(self);
  if (c == NULL) return NULL;
  if (role_enter(&self->verb_active, chan_concurrent_msg)) return NULL;
  mizu_status st;
  int err;
  CHAN_CALL_GIL(self, c, st, mizu_channel_send(c, (void *) arg), err);
  role_leave(&self->verb_active);
  if (err) return NULL;
  return status_or_sentinel(st, Py_None);
}

PyDoc_STRVAR(send_error_doc,
"_send_error(exc) -> bool\n\n\
The peer shim's uncaught-error send: point the handle's err field at the\n\
exception and send it — the stage hook pointer-matches and frames the 'I'\n\
err stream INLINE in place of a value, whatever the peer's language.\n\
Bounded: the ordinary send never blocks for ring space, so a full ring\n\
drops the stream (the stderr traceback stands either way). True on\n\
publish, False on a full ring or an already-closed channel.");

/* The pinned-payload send bracket shared by _send_error and
   _channel_send_raw: the hctx field set inside the role guard (two pinned
   sends cannot interleave set/clear across the GIL drop). Both
   clears are load-bearing: the stage hook clears on the pointer-match,
   and the clear here is unconditional — the core can return FULL without
   ever staging. as_bool selects the return mapping. */
static PyObject *chan_send_pinned(MizuChannel *self, PyObject *arg,
                                  PyObject **field, int as_bool) {
  mizu_channel *c = chan_get(self);
  if (c == NULL) return NULL;
  if (role_enter(&self->verb_active, chan_concurrent_msg)) return NULL;
  *field = arg;
  mizu_status st;
  CHAN_ALLOW_THREADS(self);
  st = mizu_channel_send(c, (void *) arg);
  CHAN_RESUME();
  *field = NULL;
  int err = chan_call_done(self, c, st);
  role_leave(&self->verb_active);
  if (err) return NULL;
  return as_bool ? PyBool_FromLong(st == MIZU_OK) :
    status_or_sentinel(st, Py_None);
}

static PyObject *Channel_send_error(MizuChannel *self, PyObject *arg) {
  if (!PyExceptionInstance_Check(arg)) {
    PyErr_SetString(PyExc_TypeError,
                    "pymizu: expected an exception instance");
    return NULL;
  }
  MizuHandleCtx *hctx = (MizuHandleCtx *) self->vcache;
  return chan_send_pinned(self, arg, &hctx->err_exc, 1);
}

/* A tuple snapshot for the batch verbs: the GIL drops for the batch, so
   the borrowed items of a caller-shared list could be freed mid-call by
   another thread. The owned tuple pins the items, so its item array
   serves directly — *seq_out the tuple, *n_out the count; NULL with an
   exception set. */
static void **batch_snapshot(PyObject *arg, PyObject **seq_out,
                             Py_ssize_t *n_out) {
  PyObject *seq = PySequence_Tuple(arg);
  if (seq == NULL) return NULL;
  *seq_out = seq;
  *n_out = PySequence_Fast_GET_SIZE(seq);
  return (void **) PySequence_Fast_ITEMS(seq);
}

PyDoc_STRVAR(send_batch_doc,
"send_batch(xs) -> int\n\n\
Publish a sequence of messages in one batched tail store. Returns the\n\
count accepted — short of len(xs) when the ring filled or the channel\n\
closed midway; send the next element singly to learn which.");

static PyObject *Channel_send_batch(MizuChannel *self, PyObject *arg) {
  mizu_channel *c = chan_get(self);
  if (c == NULL) return NULL;
  if (role_enter(&self->verb_active, chan_concurrent_msg)) return NULL;
  PyObject *seq;
  Py_ssize_t n;
  void **objs = batch_snapshot(arg, &seq, &n);
  if (objs == NULL) {
    role_leave(&self->verb_active);
    return NULL;
  }
  size_t accepted = 0;
  mizu_status st;
  CHAN_ALLOW_THREADS(self);
  st = mizu_channel_send_batch(c, objs, (size_t) n, &accepted);
  CHAN_RESUME();
  Py_DECREF(seq);
  int err = chan_call_done(self, c, st);
  role_leave(&self->verb_active);
  if (err) return NULL;
  return PyLong_FromSize_t(accepted);
}

PyDoc_STRVAR(recv_doc,
"recv(timeout=None) -> object | sentinel\n\n\
Return the next message, waiting up to `timeout` seconds (None waits\n\
indefinitely, 0 polls). A terminal state is reported only once the ring\n\
is drained. Ctrl-C stays responsive during the wait.");

static PyObject *Channel_recv(MizuChannel *self, PyObject *const *args,
                              Py_ssize_t nargs, PyObject *kwnames) {
  PyObject *kw[1] = {mizu_py_str_timeout};
  PyObject *slots[1];
  if (!fast_kw_parse(args, nargs, kwnames, "recv", kw, 0, 1, slots))
    return NULL;
  PyObject *tmo = slots[0] != NULL ? slots[0] : Py_None;
  mizu_channel *c = chan_get(self);
  if (c == NULL) return NULL;
  double ms;
  if (timeout_ms_of(tmo, &ms) < 0) return NULL;
  /* an armed consumer's drain runs on its own loop thread: a blocking
     receive there can never race it; from any other thread it fails at
     the call site */
  if (self->notify != NULL && self->notify->armed &&
      self->notify->arm_thread != PyThread_get_thread_ident()) {
    PyErr_SetString(MizuConcurrentUseError, chan_async_msg);
    return NULL;
  }
  if (role_enter(&self->verb_active, chan_concurrent_msg)) return NULL;
  void *obj = NULL;
  mizu_status st = MIZU_OK;
  int err = 0;
  /* An indefinite wait slices into bounded core calls: a destroy on
     another thread nulls self->core between slices, breaking the wait out
     so the deferred teardown (and its peer-visible signaling) runs
     promptly. chan_call_done may run the teardown, freeing c — after it,
     only st and self may be consulted. */
  double slice = ms < 0 ? MIZU_PY_WAIT_SLICE_MS : ms;
  for (;;) {
    CHAN_CALL(self, c, st, mizu_channel_recv(c, &obj, slice), err);
    if (err) break;
    if (st != MIZU_TIMEOUT || ms >= 0 || self->core == NULL) break;
  }
  role_leave(&self->verb_active);
  if (err) return NULL;
  if (st == MIZU_TIMEOUT && ms < 0)
    st = MIZU_CLOSED;   /* destroyed mid-wait */
  if (st == MIZU_OK) return (PyObject *) obj;
  return status_or_sentinel(st, Py_None);
}

PyDoc_STRVAR(recv_burst_doc,
"_recv_burst(n) -> list\n\n\
The async drain's burst receive: up to n messages in one GIL-held call\n\
over the core's batch verb with a zero wait — a burst never blocks,\n\
skipping the per-call GIL drop recv() pays for its indefinite wait. A\n\
drained ring ends the list early; a terminal state is the list's only\n\
element: the core reports terminals only through an empty ring, never\n\
behind data. recv_batch's decline semantics exactly: a declined message\n\
(ForeignPayloadError) past the first ends the burst early and the slot\n\
stays, so the next burst raises it as its first message (consuming it).");

/* The batch reads' decline-clear policy: a decline past the first message
   ended the read early, the prefix is real and the slot stays for the
   next receive to reproduce the failure — so a pending Exception clears
   (MemoryError included: the retry reproduces it, and clearing loses
   nothing). A BaseException-only one — an interrupt out of the unpickle —
   propagates instead, the prefix lost; swallowing a Ctrl-C would be a
   regression. 0 cleared (or none pending), -1 propagating. */
static int batch_decline_clear(void) {
  if (!PyErr_Occurred()) return 0;
  if (PyErr_ExceptionMatches(PyExc_Exception)) {
    PyErr_Clear();
    return 0;
  }
  return -1;
}

static size_t chan_nonblocking_cap(mizu_channel *c, size_t cap) {
  const size_t avail = mizu_channel_avail(c);
#ifdef MIZU_TEST_HOOKS
  pymizu_test_recv_gate();
#endif
  return avail != 0 && avail < cap ? avail : cap;
}

static PyObject *Channel_recv_burst(MizuChannel *self, PyObject *arg) {
  Py_ssize_t cap = PyLong_AsSsize_t(arg);
  if (cap == -1 && PyErr_Occurred()) return NULL;
  if (cap < 1) {
    PyErr_SetString(PyExc_ValueError, "pymizu: expected n >= 1");
    return NULL;
  }
  mizu_channel *c = chan_get(self);
  if (c == NULL) return NULL;
  if (role_enter(&self->verb_active, chan_concurrent_msg)) return NULL;
  const size_t recv_cap = chan_nonblocking_cap(c, (size_t) cap);
  PyObject *out = PyList_New((Py_ssize_t) recv_cap);
  if (out == NULL) {
    role_leave(&self->verb_active);
    return NULL;
  }
  size_t count = 0;
  PYMIZU_ASSERT(PyGILState_Check());
  PYMIZU_ASSERT(self->in_flight < UINT_MAX);
  self->in_flight++;   /* the destroy pin, as recv_batch (GIL held) */
  mizu_status st = mizu_channel_recv_batch_fn(c, recv_cap, &count,
                                              list_sink, out, 0);
  int err = chan_call_done(self, c, st);
  role_leave(&self->verb_active);
  if (err) {
    Py_DECREF(out);
    return NULL;   /* a first-message decline raises here, slot consumed */
  }
  if (st == MIZU_OK && batch_decline_clear() != 0) {
    Py_DECREF(out);
    return NULL;   /* a BaseException-only decline (an interrupt) */
  }
  if (count < recv_cap &&
      PyList_SetSlice(out, (Py_ssize_t) count, (Py_ssize_t) recv_cap,
                      NULL) < 0) {
    Py_DECREF(out);
    return NULL;
  }
  if (st == MIZU_CLOSED || st == MIZU_PEER_GONE) {
    PyObject *sent = status_or_sentinel(st, Py_None);
    if (sent == NULL || PyList_Append(out, sent) < 0) {
      Py_XDECREF(sent);
      Py_DECREF(out);
      return NULL;
    }
    Py_DECREF(sent);
  }
  return out;
}

PyDoc_STRVAR(recv_batch_doc,
"recv_batch(n=256, timeout=None) -> list | sentinel\n\n\
Wait for the first message exactly like recv(), then drain up to `n`\n\
already-published messages without waiting further. A batch that reaches\n\
a message it cannot read returns what it has; the failure surfaces on\n\
the next receive.");

static PyObject *Channel_recv_batch(MizuChannel *self, PyObject *const *args,
                                    Py_ssize_t nargs, PyObject *kwnames) {
  PyObject *kw[2] = {mizu_py_str_n, mizu_py_str_timeout};
  PyObject *slots[2];
  if (!fast_kw_parse(args, nargs, kwnames, "recv_batch", kw, 0, 2, slots))
    return NULL;
  int n = 256;
  if (slots[0] != NULL) {
    /* PyArg's "i" unit: the same overflow text */
    long ln = PyLong_AsLong(slots[0]);
    if (ln == -1 && PyErr_Occurred()) return NULL;
    if (ln > INT_MAX) {
      PyErr_SetString(PyExc_OverflowError,
                      "signed integer is greater than maximum");
      return NULL;
    }
    if (ln < INT_MIN) {
      PyErr_SetString(PyExc_OverflowError,
                      "signed integer is less than minimum");
      return NULL;
    }
    n = (int) ln;
  }
  PyObject *tmo = slots[1] != NULL ? slots[1] : Py_None;
  if (n < 1) {
    PyErr_SetString(PyExc_ValueError, "pymizu: n must be at least 1");
    return NULL;
  }
  mizu_channel *c = chan_get(self);
  if (c == NULL) return NULL;
  double ms;
  if (timeout_ms_of(tmo, &ms) < 0) return NULL;
  if (self->notify != NULL && self->notify->armed &&
      self->notify->arm_thread != PyThread_get_thread_ident()) {
    PyErr_SetString(MizuConcurrentUseError, chan_async_msg);
    return NULL;
  }
  if (role_enter(&self->verb_active, chan_concurrent_msg)) return NULL;
  size_t recv_cap = (size_t) n;
  if (ms == 0) recv_cap = chan_nonblocking_cap(c, recv_cap);
  PyObject *out = PyList_New((Py_ssize_t) recv_cap);
  if (out == NULL) {
    role_leave(&self->verb_active);
    return NULL;
  }
  size_t count = 0;
  mizu_status st = MIZU_OK;
  int err = 0;
  /* Sliced like recv(): the wait covers only the first message, so a
     timed-out slice consumed nothing and re-entry is clean. */
  double slice = ms < 0 ? MIZU_PY_WAIT_SLICE_MS : ms;
  for (;;) {
    CHAN_CALL(self, c, st,
              mizu_channel_recv_batch_fn(c, recv_cap, &count, list_sink, out,
                                         slice), err);
    if (err) break;
    if (st != MIZU_TIMEOUT || ms >= 0 || self->core == NULL) break;
  }
  role_leave(&self->verb_active);
  if (err) {
    Py_DECREF(out);
    return NULL;
  }
  if (st == MIZU_TIMEOUT && ms < 0)
    st = MIZU_CLOSED;
  if (st == MIZU_OK) {
    /* the batch ended early at a declining read: the policy is
       batch_decline_clear's. This runs before SetSlice, so a genuine
       SetSlice failure is never masked, and no return carries a stale
       exception. */
    if (batch_decline_clear() != 0) {
      Py_DECREF(out);
      return NULL;
    }
    if (count < recv_cap &&
        PyList_SetSlice(out, (Py_ssize_t) count, (Py_ssize_t) recv_cap, NULL) < 0) {
      Py_DECREF(out);
      return NULL;
    }
    return out;
  }
  Py_DECREF(out);
  return status_or_sentinel(st, Py_None);
}

PyDoc_STRVAR(close_doc,
"close(timeout=5.0) -> bool\n\n\
Orderly shutdown: signal close, then wait up to `timeout` seconds for the\n\
peer's close or its death. On rendezvous all resources are released and\n\
the handle is dead (closing again is a no-op). On timeout the handle\n\
stays usable and the rendezvous is retried at destroy.");

static PyObject *Channel_close(MizuChannel *self, PyObject *const *args,
                               Py_ssize_t nargs, PyObject *kwnames) {
  PyObject *kw[1] = {mizu_py_str_timeout};
  PyObject *slots[1];
  if (!fast_kw_parse(args, nargs, kwnames, "close", kw, 0, 1, slots))
    return NULL;
  PyObject *tmo = slots[0];
  if (self->core == NULL) Py_RETURN_TRUE;
  if (self->self_pid != mizu_self_pid()) {
    mizu_channel *c = self->core;
    self->core = NULL;
    chan_abandon(self, c);
    Py_RETURN_TRUE;
  }
  double ms;
  if (tmo == NULL) {
    ms = 5000.0;
  } else if (timeout_ms_of(tmo, &ms) < 0) {
    return NULL;
  }
  mizu_channel *c = self->core;
  /* the rendezvous release unmaps the region inside the core call: the
     side's guard must exclude every other verb for the whole wait, not
     just pin — a recv parked on the mapping could never return */
  if (role_enter(&self->verb_active, chan_concurrent_msg)) return NULL;
  mizu_status st;
  /* Sliced like recv(): a mid-rendezvous destroy breaks the wait out. A
     timed-out slice re-enters close: re-signal is an idempotent OR. */
  double slice = ms < 0 ? MIZU_PY_WAIT_SLICE_MS : ms;
  for (;;) {
    CHAN_ALLOW_THREADS(self);
    st = mizu_channel_close(c, slice);
    CHAN_RESUME();
    if (st == MIZU_OK) {
      /* the rendezvous released the handle: claim its teardown through the
         same deferral as destroy() (a destroy's claim is the same
         pointer) */
      self->core = NULL;
      self->zombie = c;
    }
    if (chan_call_done(self, c, st)) {
      role_leave(&self->verb_active);
      return NULL;
    }
    if (st != MIZU_TIMEOUT || ms >= 0 || self->core == NULL) break;
  }
  role_leave(&self->verb_active);
  if (st == MIZU_OK) Py_RETURN_TRUE;
  /* MIZU_TIMEOUT (incl. a mid-wait destroy): destroy retries the
     rendezvous */
  Py_RETURN_FALSE;
}

PyDoc_STRVAR(close_signal_doc,
"close_signal() -> None\n\n\
The peer half of the close protocol: set this side's close bit and wake\n\
the host, with no rendezvous. No-op on a released handle.");

static PyObject *Channel_close_signal(MizuChannel *self,
                                      PyObject *Py_UNUSED(args)) {
  if (self->core != NULL && self->self_pid == mizu_self_pid())
    mizu_channel_close_signal(self->core);
  Py_RETURN_NONE;
}

PyDoc_STRVAR(destroy_doc,
"destroy() -> None\n\n\
Idempotent, never blocks: signals close and releases what the\n\
non-blocking rendezvous check completes. The finalizer target.");

static PyObject *Channel_destroy(MizuChannel *self,
                                 PyObject *Py_UNUSED(args)) {
  mizu_channel *c = self->core;
  self->core = NULL;
  if (c != NULL && self->self_pid != mizu_self_pid()) {
    chan_abandon(self, c);
  } else if (c != NULL) {
    /* a verb mid-call on another thread pins the handle: the last one
       out runs the teardown (the count is GIL-guarded) */
    if (self->in_flight == 0)
      chan_teardown(self, c);
    else
      self->zombie = c;
  }
  Py_RETURN_NONE;
}

PyDoc_STRVAR(alive_doc,
"alive() -> bool\n\n\
Peer-process liveness (the lock probe, not a listener flag): a peer that\n\
closed but still runs reads as alive.");

static PyObject *Channel_alive(MizuChannel *self, PyObject *Py_UNUSED(args)) {
  if (self->core == NULL || self->self_pid != mizu_self_pid())
    Py_RETURN_FALSE;
  return PyBool_FromLong(mizu_channel_alive(self->core));
}

PyDoc_STRVAR(ready_set_doc,
"ready_set() -> None\n\n\
The peer's startup signal, sent after it has consumed the drop.");

static PyObject *Channel_ready_set(MizuChannel *self,
                                   PyObject *Py_UNUSED(args)) {
  mizu_channel *c = chan_get(self);
  if (c == NULL) return NULL;
  if (mizu_channel_ready_set(c) != MIZU_OK) return raise_handle(c);
  Py_RETURN_NONE;
}

PyDoc_STRVAR(ready_wait_doc,
"ready_wait(timeout) -> bool\n\n\
The host's startup rendezvous: wait up to `timeout` seconds for the\n\
peer's ready signal. False on expiry.");

static PyObject *Channel_ready_wait(MizuChannel *self, PyObject *tmo) {
  mizu_channel *c = chan_get(self);
  if (c == NULL) return NULL;
  double ms;
  if (timeout_ms_of(tmo, &ms) < 0) return NULL;
  if (role_enter(&self->verb_active, chan_concurrent_msg)) return NULL;
  mizu_status st = MIZU_OK;
  int err = 0;
  /* Sliced like recv(): a mid-wait destroy breaks out as False. */
  double slice = ms < 0 ? MIZU_PY_WAIT_SLICE_MS : ms;
  for (;;) {
    CHAN_ALLOW_THREADS(self);
    st = mizu_channel_ready_wait(c, slice);
    CHAN_RESUME();
    if (st == MIZU_OK) {
      /* the peer's identity word is on the region once it attached: the
         reader-language policy's input, cached on the handle (read while
         the in-flight count still pins c and vcache) */
      uint64_t ident = mizu_channel_peer_ident(c);
      MizuHandleCtx *hc = (MizuHandleCtx *) self->vcache;
      hc->peer_lang = MIZU_IDENT_LANG(ident);
      hc->peer_caps = MIZU_IDENT_CAPS(ident);
    }
    if (chan_call_done(self, c, st)) {
      err = 1;
      break;
    }
    if (st != MIZU_TIMEOUT || ms >= 0 || self->core == NULL) break;
  }
  role_leave(&self->verb_active);
  if (err) return NULL;
  return PyBool_FromLong(st == MIZU_OK);
}

PyDoc_STRVAR(peer_ident_doc,
"_peer_ident() -> (int, int)\n\n\
The peer's identity word as a (language, capabilities) pair (0, 0 until\n\
the word is read: the host fills it at ready_wait, the peer at attach).");

static PyObject *Channel_peer_ident(MizuChannel *self,
                                    PyObject *Py_UNUSED(args)) {
  if (self->vcache == NULL) {
    PyErr_SetString(MizuError, "pymizu: channel handle is closed");
    return NULL;
  }
  const MizuHandleCtx *hc = (const MizuHandleCtx *) self->vcache;
  return Py_BuildValue("(II)", (unsigned int) hc->peer_lang,
                       (unsigned int) hc->peer_caps);
}

PyDoc_STRVAR(info_doc,
"info() -> dict\n\n\
Handle-local and wire-state snapshot (counters are process-local where\n\
noted).");

static int dict_set(PyObject *d, const char *key, unsigned long long v) {
  PyObject *o = PyLong_FromUnsignedLongLong(v);
  if (o == NULL) return -1;
  int rc = PyDict_SetItemString(d, key, o);
  Py_DECREF(o);
  return rc;
}

static PyObject *Channel_info(MizuChannel *self, PyObject *Py_UNUSED(args)) {
  mizu_channel *c = chan_get(self);
  if (c == NULL) return NULL;
  mizu_channel_info info = { .size = sizeof(mizu_channel_info) };
  if (mizu_channel_info_get(c, &info) != MIZU_OK) return raise_handle(c);
  PyObject *name = PyUnicode_FromString(info.name);
  PyObject *side = PyUnicode_FromString(info.side == MIZU_ENTITY_HOST ?
                                        "host" : "peer");
  PyObject *d = PyDict_New();
  if (name == NULL || side == NULL || d == NULL)
    goto fail;
  if (PyDict_SetItemString(d, "name", name) < 0 ||
      PyDict_SetItemString(d, "side", side) < 0 ||
      dict_set(d, "capacity", info.capacity) < 0 ||
      dict_set(d, "slot_size", info.slot_size) < 0 ||
      dict_set(d, "arena_size", info.arena_size) < 0 ||
      dict_set(d, "inline_max", info.inline_max) < 0 ||
      dict_set(d, "spin", (unsigned long long) info.spin) < 0 ||
      dict_set(d, "ready", (unsigned long long) info.ready) < 0 ||
      dict_set(d, "closed", (unsigned long long) info.closed) < 0 ||
      dict_set(d, "peer_pid", (unsigned long long) info.peer_pid) < 0 ||
      dict_set(d, "tx_sent", info.tx_sent) < 0 ||
      dict_set(d, "tx_published", info.tx_published) < 0 ||
      dict_set(d, "tx_consumed", info.tx_consumed) < 0 ||
      dict_set(d, "rx_consumed", info.rx_consumed) < 0 ||
      dict_set(d, "rx_published", info.rx_published) < 0 ||
      dict_set(d, "fl_entries", info.fl_entries) < 0 ||
      dict_set(d, "fl_hits", info.fl_hits) < 0 ||
      dict_set(d, "open_hits", info.open_hits) < 0 ||
      dict_set(d, "open_misses", info.open_misses) < 0 ||
      dict_set(d, "ledger_entries", info.ledger_entries) < 0 ||
      dict_set(d, "notify_sends", info.notify_sends) < 0)
    goto fail;
  Py_DECREF(name);
  Py_DECREF(side);
  return d;
fail:
  Py_XDECREF(name);
  Py_XDECREF(side);
  Py_XDECREF(d);
  return NULL;
}

static PyObject *Channel_token_get(MizuChannel *self,
                                   void *Py_UNUSED(closure)) {
  mizu_channel *c = chan_get(self);
  if (c == NULL) return NULL;
  char buf[64];
  if (mizu_channel_token(c, buf, sizeof(buf)) != MIZU_OK)
    return raise_handle(c);
  return PyUnicode_FromString(buf);
}

static PyObject *Channel_repr(MizuChannel *self) {
  if (self->core == NULL)
    return PyUnicode_FromString("<pymizu.Channel (closed)>");
  char buf[64];
  if (mizu_channel_token(self->core, buf, sizeof(buf)) != MIZU_OK)
    buf[0] = '\0';
  return PyUnicode_FromFormat("<pymizu.Channel %s>", buf);
}

static int Channel_traverse(MizuChannel *self, visitproc visit, void *arg) {
  Py_VISIT(self->aio_state);
  return 0;
}

static int Channel_clear(MizuChannel *self) {
  Py_CLEAR(self->aio_state);
  return 0;
}

static void Channel_dealloc(MizuChannel *self) {
  PyObject_GC_UnTrack(self);
  int own = self->self_pid == mizu_self_pid();
  /* collected inside this handle's own direct-mode drain (a cyclic GC on
     the listener thread): hand the blocking half off as the destroy path
     does — the detached slots turn the rest of this dealloc into no-ops */
  if (own && notify_cb_active != NULL && self->notify != NULL &&
      self->notify == notify_cb_active &&
      deferred_teardown(&self->notify, &self->vcache, self->core, 0))
    self->core = NULL;
  notify_teardown(&self->notify, own);
  /* destroy signals close and runs the non-blocking rendezvous check; a
     forked child's copy abandons instead — only its own mapping and heap
     release, the parent's channel untouched */
  if (self->core != NULL) {
    if (own)
      mizu_channel_destroy(self->core);
    else
      mizu_channel_abandon(self->core);
  }
  view_cache_free(self->vcache);
  Py_XDECREF(self->aio_state);
  MizuChannelType.tp_free((PyObject *) self);
}

PyDoc_STRVAR(chan_notify_arm_doc,
"_notify_arm(loop, drain_cb) -> bool\n\n\
The asyncio bridge: register the notify watch (first arm) and arm this\n\
side's endpoint; drain_cb is scheduled on `loop` per wake (loop None calls\n\
it directly on the listener thread). Returns the arm's availability\n\
report — drain synchronously what it reports, then stay armed.");

PyDoc_STRVAR(chan_notify_rearm_doc,
"_notify_rearm() -> bool\n\n\
Re-set this side's notify bit (idempotent, cheap) and report availability.\n\
The drain's re-check step: a publish racing it clears the bit and signals,\n\
riding the next wake.");

PyDoc_STRVAR(chan_notify_disarm_doc,
"_notify_disarm() -> None\n\n\
Clear this side's notify bit and drop the loop/drain refs; the watch\n\
stays registered for a later re-arm. No-op when never armed or closed.");

static PyObject *Channel_notify_arm(MizuChannel *self, PyObject *args) {
  PyObject *loop, *cb;
  if (!PyArg_ParseTuple(args, "OO:_notify_arm", &loop, &cb))
    return NULL;
  if (notify_drain_check(cb) < 0) return NULL;
  mizu_channel *c = chan_get(self);
  if (c == NULL) return NULL;
  MizuNotify *rec = self->notify;
  if (rec == NULL) {
    rec = notify_alloc(&self->notify, c, 0);
    if (rec == NULL) return PyErr_NoMemory();
  }
  if (!rec->watching) {
    if (mizu_channel_notify_watch(c, notify_cb, rec) != MIZU_OK)
      return raise_handle(c);
    rec->watching = 1;
  }
  int avail = 0;
  if (mizu_channel_notify_arm(c, 1, &avail) != MIZU_OK)
    return raise_handle(c);
  notify_store(rec, loop, cb);
  return PyBool_FromLong(avail != 0);
}

static PyObject *Channel_notify_rearm(MizuChannel *self,
                                      PyObject *Py_UNUSED(args)) {
  mizu_channel *c = chan_get(self);
  if (c == NULL) return NULL;
  int avail = 0;
  if (mizu_channel_notify_arm(c, 1, &avail) != MIZU_OK)
    return raise_handle(c);
  return PyBool_FromLong(avail != 0);
}

static PyObject *Channel_notify_disarm(MizuChannel *self,
                                       PyObject *Py_UNUSED(args)) {
  notify_disarm(self->core, self->notify, 0);
  Py_RETURN_NONE;
}

static PyObject *Channel_aio_get(MizuChannel *self, void *Py_UNUSED(closure)) {
  return aio_get(self->aio_state);
}

static int Channel_aio_set(MizuChannel *self, PyObject *v,
                           void *Py_UNUSED(closure)) {
  return aio_set(&self->aio_state, v);
}

static PyMethodDef Channel_methods[] = {
  {"send", (PyCFunction) Channel_send, METH_O, send_doc},
  {"_send_error", (PyCFunction) Channel_send_error, METH_O, send_error_doc},
  {"send_batch", (PyCFunction) Channel_send_batch, METH_O, send_batch_doc},
  {"recv", (PyCFunction)(void (*)(void)) Channel_recv,
   METH_FASTCALL | METH_KEYWORDS, recv_doc},
  {"recv_batch", (PyCFunction)(void (*)(void)) Channel_recv_batch,
   METH_FASTCALL | METH_KEYWORDS, recv_batch_doc},
  {"close", (PyCFunction)(void (*)(void)) Channel_close,
   METH_FASTCALL | METH_KEYWORDS, close_doc},
  {"close_signal", (PyCFunction) Channel_close_signal, METH_NOARGS,
   close_signal_doc},
  {"destroy", (PyCFunction) Channel_destroy, METH_NOARGS, destroy_doc},
  {"alive", (PyCFunction) Channel_alive, METH_NOARGS, alive_doc},
  {"ready_set", (PyCFunction) Channel_ready_set, METH_NOARGS, ready_set_doc},
  {"ready_wait", (PyCFunction) Channel_ready_wait, METH_O, ready_wait_doc},
  {"_peer_ident", (PyCFunction) Channel_peer_ident, METH_NOARGS,
   peer_ident_doc},
  {"info", (PyCFunction) Channel_info, METH_NOARGS, info_doc},
  {"_notify_arm", (PyCFunction) Channel_notify_arm, METH_VARARGS,
   chan_notify_arm_doc},
  {"_notify_rearm", (PyCFunction) Channel_notify_rearm, METH_NOARGS,
   chan_notify_rearm_doc},
  {"_recv_burst", (PyCFunction) Channel_recv_burst, METH_O,
   recv_burst_doc},
  {"_notify_disarm", (PyCFunction) Channel_notify_disarm, METH_NOARGS,
   chan_notify_disarm_doc},
  {NULL, NULL, 0, NULL}
};

static PyGetSetDef Channel_getset[] = {
  {"token", (getter) Channel_token_get, NULL,
   "The join token (\"<pid hex>_<counter hex>\") for the peer's attach.",
   NULL},
  {"_aio", (getter) Channel_aio_get, (setter) Channel_aio_set,
   "The Python async state slot (pymizu._aio's per-handle registry).", NULL},
  {NULL, NULL, NULL, NULL, NULL}
};

static PyTypeObject MizuChannelType = {
  PyVarObject_HEAD_INIT(NULL, 0)
  .tp_name = "_pymizu._Channel",
  .tp_basicsize = sizeof(MizuChannel),
  .tp_repr = (reprfunc) Channel_repr,
  .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
  .tp_doc = "A channel handle (process-private; does not survive fork()). "
            "Construct through pymizu.Channel.create() / Channel.attach().",
  .tp_methods = Channel_methods,
  .tp_getset = Channel_getset,
  .tp_dealloc = (destructor) Channel_dealloc,
  .tp_traverse = (traverseproc) Channel_traverse,
  .tp_clear = (inquiry) Channel_clear,
};


// The pool handle ----------------------------------------------------------------

typedef struct {
  PyObject_HEAD
  uint64_t word;       /* the core's 8-byte mizu_task, by value */
  PyObject *pool;      /* keeps the pool handle alive */
  unsigned async_pending;  /* an asyncio consumer enrolled: blocking
                              collects refuse (one consumer per result) */
  unsigned cancelled;      /* cancel() won: the worker frees the slot at its
                              skip or publish, after which the core reads
                              the handle as collected */
} MizuTask;

/* One entry per enrolled single-task asyncio waiter, the R registry's
   form: the cached mizu_task word beside the task handle (the word serves
   the per-wake scan — mizu_pool_task_state is total on a stale word, so
   no handle is re-read — while the handle rides along only for the
   async_pending release) and the _WaiterFuture to settle. */
typedef struct {
  uint64_t word;
  MizuTask *task;    /* owned */
  PyObject *future;  /* owned */
} MizuAsyncWaiter;

typedef struct {
  PyObject_HEAD
  mizu_pool *core;
  mizu_pool *zombie;
  long self_pid;
  unsigned in_flight;
  unsigned stopping;   /* a stop's core call is in flight (GIL-guarded):
                          the stop gate (pool_stop_gate) holds every other
                          verb off the mapping it releases */
  unsigned stopped;    /* stop() released the core handle, which stays
                          allocated and answers as a closed handle */
  mizu_role role;
  MizuViewCache *vcache;
  PyObject *trace_fn;
  MizuNotify *notify;
  PyObject *aio_state;
  MizuAsyncWaiter *waiters;  /* the asyncio singles registry */
  Py_ssize_t n_waiters;
  Py_ssize_t waiters_cap;
  MIZU_ATOMIC(unsigned) producer_active;  /* the single-producer guard */
  MIZU_ATOMIC(unsigned) waiter_active;    /* the one-waiter guard: parking
                                             waits only — a zero-timeout
                                             poll never announces or parks */
} MizuPool;

/* Submitter/controller handles release the GIL around core calls except
   single submit's first nonblocking attempt; worker handles hold it
   (exec_fn reentry) and drop it only around bounded sleeps via the park
   hook. The in-flight count pins every core call against Pool_destroy on
   another thread (a reducer can drop the GIL even on the held path): an
   unmap under an in-flight call is a segv. The GIL itself serializes the
   count, and pool_call_done must run once the GIL is back. */
#define POOL_ALLOW_THREADS(self) \
  PYMIZU_ASSERT(PyGILState_Check()); \
  PYMIZU_ASSERT((self)->in_flight < UINT_MAX); \
  (self)->in_flight++; \
  PyThreadState *_save = \
    (self)->role == MIZU_ROLE_WORKER ? NULL : PyEval_SaveThread()
#define POOL_RESUME() \
  do { \
    if (_save != NULL) PyEval_RestoreThread(_save); \
    PYMIZU_ASSERT(PyGILState_Check()); \
  } while (0)
#define POOL_CALL(self, p, st, expr, err) \
  do { \
    POOL_ALLOW_THREADS(self); \
    (st) = (expr); \
    POOL_RESUME(); \
    (err) = pool_call_done((self), (p), (st)); \
  } while (0)
#define POOL_CALL_GIL(self, p, st, expr, err) \
  do { \
    PYMIZU_ASSERT(PyGILState_Check()); \
    PYMIZU_ASSERT((self)->in_flight < UINT_MAX); \
    (self)->in_flight++; \
    (st) = (expr); \
    (err) = pool_call_done((self), (p), (st)); \
  } while (0)

static void pool_binding(mizu_binding *b, int worker) {
  mizu_binding_init(b);
  b->stage = py_stage;
  b->read = py_read;
  b->check = worker ? py_worker_check : py_check;
  b->exec = worker ? py_exec : NULL;
  b->park = worker ? py_park : NULL;
  b->sweep = worker ? py_sweep : NULL;
  b->ident = MIZU_PY_IDENT;
  b->drop = py_drop;
  /* A submitter handle's collect family may run on a thread other than
     its submit family's (the executor's drain polls on the listener
     thread while user threads submit; the GIL is released around both),
     so the core hands every collect-side release to the producing
     thread instead of touching the free list — no lock. A worker's two
     halves are one thread by construction. */
  b->flags = worker ? 0 : MIZU_BINDING_SPLIT_WAITER;
}

static void pool_gate_yield(void) {
  Py_BEGIN_ALLOW_THREADS
#ifdef _WIN32
  Sleep(1);
#else
  struct timespec ts = { 0, 1000000L };
  nanosleep(&ts, NULL);
#endif
  Py_END_ALLOW_THREADS
}

/* The stop gate. A stop releases the mapping inside its core call, and
   the role guards fence only the parking and producing verbs: the
   zero-timeout polls (the executor's and asyncio's drains settle with
   them beside an outside blocking collect by design) and the GIL-held
   reads (info, dump, state scans, the notify arms) would otherwise enter
   the core under the unmap. Every pool_get parks here while a stop is in
   flight — the released handle then answers them safely ("pool handle is
   closed") — and the any-thread trio (cancel, state, the finalizer's
   release) short-circuits to its released-pool answer instead, since a
   finalizer cannot wait. Both words are GIL-guarded like in_flight: the
   stop raises the flag, then yields the GIL until the in-flight count
   drains, so nothing is mid-call when the core releases. */
static int pool_stop_gate(MizuPool *self) {
  /* A direct-mode notify callback (the executor's drain) runs on the
     listener thread the core's watch stop waits out: parking it here
     deadlocks — the stop holding the word blocks on this very callback.
     Answer the closed handle instead; the drain treats it as the pool's
     mid-drain destroy and returns. */
  if (self->stopping && notify_cb_active != NULL) {
    PyErr_SetString(PyExc_ValueError, "pymizu: pool handle is closed");
    return -1;
  }
  while (self->stopping) pool_gate_yield();
  return 0;
}

static mizu_pool *pool_peek(MizuPool *self) {
  mizu_pool *p = self->core;
  if (p == NULL) return NULL;
  if (self->self_pid != mizu_self_pid()) {
    PyErr_SetString(MizuError, "pymizu: pool handles do not survive fork()");
    return NULL;
  }
  return p;
}

static mizu_pool *pool_get(MizuPool *self) {
  if (pool_stop_gate(self) < 0) return NULL;
  mizu_pool *p = pool_peek(self);
  if (p == NULL && !PyErr_Occurred())
    PyErr_SetString(PyExc_ValueError, "pymizu: pool handle is closed");
  return p;
}

/* The submit family's unwrap. */
static mizu_pool *pool_get_running(MizuPool *self) {
  if (self->stopped) {
    PyErr_SetString(MizuStoppedError, "pymizu: pool stopped");
    return NULL;
  }
  return pool_get(self);
}

static int task_cancelled(const MizuTask *t) {
  return t->cancelled || ((const MizuPool *) t->pool)->stopped;
}

static PyObject *pool_raise(mizu_pool *p) {
  if (PyErr_Occurred()) return NULL;
  mizu_errcat cat = mizu_pool_errcat(p);
  const char *msg = mizu_pool_error(p);
  switch (cat) {
  case MIZU_ERRCAT_STOPPED:
    PyErr_Format(MizuStoppedError, "pymizu: %s", msg);
    return NULL;
  case MIZU_ERRCAT_EXHAUSTED:
    PyErr_Format(MizuSlotsExhaustedError, "pymizu: %s", msg);
    return NULL;
  default:
    return raise_errcat(cat, msg);
  }
}

typedef struct {
  MizuNotify *notify;   /* the handle's record, detached from the object */
  MizuViewCache *vcache;
  void *core;           /* the deferred mizu_channel/mizu_pool */
  int is_pool;
} MizuDeferredTeardown;

static void deferred_teardown_main(void *arg) {
  MizuDeferredTeardown *dt = (MizuDeferredTeardown *) arg;
  PyGILState_STATE gil = PyGILState_Ensure();
  notify_teardown(&dt->notify, 1);
  if (dt->core != NULL) {
    if (dt->is_pool)
      mizu_pool_destroy((mizu_pool *) dt->core);
    else
      mizu_channel_destroy((mizu_channel *) dt->core);
  }
  view_cache_free(dt->vcache);
  PyGILState_Release(gil);
  free(dt);
}

/* Teardown inside this handle's own watch callback hands off (the
   notify_cb_active marker): the stop sync would otherwise wait on the
   very callback running it. The handle's slots are detached into the
   payload only once the thread is up, so the object needs no ref held
   across the handoff (a dealloc can hand off and free on its own frame).
   Returns nonzero when it handed off. */
static int deferred_teardown(MizuNotify **notify_slot,
                             MizuViewCache **vcache_slot, void *core,
                             int is_pool) {
  MizuDeferredTeardown *dt = malloc(sizeof(*dt));
  if (dt == NULL) return 0;   /* fall through to the in-place teardown */
  dt->notify = *notify_slot;
  dt->vcache = *vcache_slot;
  dt->core = core;
  dt->is_pool = is_pool;
  if (PyThread_start_new_thread(deferred_teardown_main, dt) < 0) {
    free(dt);
    return 0;
  }
  *notify_slot = NULL;
  *vcache_slot = NULL;
  return 1;
}

static void pool_teardown(MizuPool *self, mizu_pool *p) {
  PYMIZU_ASSERT(p != NULL);
  PYMIZU_ASSERT(self->in_flight == 0);
  if (notify_cb_active != NULL && self->notify != NULL &&
      self->notify == notify_cb_active &&
      deferred_teardown(&self->notify, &self->vcache, p, 1))
    return;
  notify_teardown(&self->notify, 1);
  mizu_pool_destroy(p);
  view_cache_free(self->vcache);
  self->vcache = NULL;
}

static void pool_abandon(MizuPool *self, mizu_pool *p) {
  notify_teardown(&self->notify, 0);
  mizu_pool_abandon(p);
#ifdef MIZU_TEST_HOOKS
  pymizu_test_record("pool-abandon");
#endif
  view_cache_free(self->vcache);
  self->vcache = NULL;
}

static void pool_in_flight_done(MizuPool *self) {
  PYMIZU_ASSERT(self->in_flight > 0);
  if (--self->in_flight == 0 && self->zombie != NULL) {
    mizu_pool *z = self->zombie;
    self->zombie = NULL;
    pool_teardown(self, z);
  }
}

static int pool_call_done(MizuPool *self, mizu_pool *p, mizu_status st) {
  PYMIZU_ASSERT(PyGILState_Check());
  if (st == MIZU_ERR) pool_raise(p);
  pool_in_flight_done(self);
  return st == MIZU_ERR;
}

static MizuPool *pool_wrap(mizu_pool *p, mizu_role role, MizuViewCache *vc) {
  MizuPool *self = (MizuPool *) MizuPoolType.tp_alloc(&MizuPoolType, 0);
  if (self == NULL) return NULL;
  self->core = p;
  self->self_pid = mizu_self_pid();
  self->role = role;
  self->vcache = vc;
  self->trace_fn = NULL;
  return self;
}

/* Task-lifecycle trace trampoline. Emit sites run on worker threads and on
   hot paths with the GIL released (submitter verbs), so the GIL is
   reacquired per call; a hook exception can never propagate into the
   core. */
static void pool_trace_cb(mizu_trace_event event, uint64_t task_id,
                          void *ctx) {
  static const char *const events[] = {
    "submit", "start", "done", "error", "drop", "rehome"
  };
  MizuPool *self = (MizuPool *) ctx;
  PyGILState_STATE gs = PyGILState_Ensure();
  PyObject *fn = self->trace_fn;
  if (fn != NULL) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%u:%llu", (unsigned) (task_id >> 48),
             (unsigned long long) (task_id & ((1ull << 48) - 1)));
    PyObject *r = PyObject_CallFunction(fn, "ss", events[event], buf);
    if (r == NULL)
      PyErr_WriteUnraisable(fn);
    else
      Py_DECREF(r);
  }
  PyGILState_Release(gs);
}

/* A collected value is either the task's result or a _Caught box carrying
   the outcome's exception. Unwrap and raise; with_index attributes the
   0-based position (collect_any / collect_all) twice: `position`
   unconditionally, and `index` unless the exception already carries one —
   a map error's element index (the envelope's fourth element) is the
   documented Pool.map contract and wins over the position stamp there,
   while a streaming spec map's window still finds its chunk through
   `position`. */
static PyObject *caught_or_value(PyObject *v, size_t index, int with_index) {
  if (Py_TYPE(v) != &MizuCaughtType) return v;
  PyObject *exc = ((MizuCaught *) v)->exc;
  Py_INCREF(exc);
  Py_DECREF(v);
  if (with_index) {
    PyObject *pos = PyLong_FromSize_t(index);
    if (pos == NULL || PyObject_SetAttrString(exc, "position", pos) < 0) {
      Py_XDECREF(pos);
      Py_DECREF(exc);
      return NULL;
    }
    Py_DECREF(pos);
    if (PyObject_HasAttrString(exc, "index") == 0) {
      PyObject *i = PyLong_FromSize_t(index);
      if (i == NULL || PyObject_SetAttrString(exc, "index", i) < 0) {
        Py_XDECREF(i);
        Py_DECREF(exc);
        return NULL;
      }
      Py_DECREF(i);
    }
  }
  PyErr_SetObject((PyObject *) Py_TYPE(exc), exc);
  Py_DECREF(exc);
  return NULL;
}

static PyObject *raise_cancelled(size_t index, int with_index) {
  PyObject *box = caught_cancelled();
  return box == NULL ? NULL : caught_or_value(box, index, with_index);
}

// Task handles -------------------------------------------------------------------

static MizuTask *task_wrap(MizuPool *pool, const mizu_task *t) {
  MizuTask *self = (MizuTask *) MizuTaskType.tp_alloc(&MizuTaskType, 0);
  if (self == NULL) return NULL;
  self->word = t->word;
  Py_INCREF(pool);
  self->pool = (PyObject *) pool;
  return self;
}

/* Unpack a task handle and its pool (NULL on error, with the exception
   set). Errors on a foreign or finalized handle; the core detects a stale
   (collected/released) sequence. */
static mizu_task task_get(MizuTask *self, MizuPool **pool_out) {
  MizuPool *pool = (MizuPool *) self->pool;
  mizu_task t = { self->word };
  if (self->word == 0) {
    PyErr_SetString(PyExc_ValueError, "pymizu: task handle is closed");
    pool = NULL;
  } else if (pool_get(pool) == NULL) {
    pool = NULL;
  }
  *pool_out = pool;
  return t;
}

typedef struct {
  mizu_task inline_ts[16];
  mizu_task *ts;
  size_t n;
  size_t cancelled;   /* the first handle already cancelled; n when none */
} MizuTaskArray;

static void tasks_dispose(MizuTaskArray *tasks) {
  if (tasks->ts != tasks->inline_ts) PyMem_Free(tasks->ts);
}

/* self (non-NULL): the collect/notify verbs' belong-to-this-pool check,
   folded in here. check_async: the collect verbs' one-consumer-per-result
   refusal — a task with a pending asyncio consumer rejects a blocking
   collect. */
static MizuPool *tasks_get(MizuPool *self, PyObject *arg,
                           MizuTaskArray *tasks, int check_async) {
  PyObject *seq = PySequence_Fast(
    arg, "pymizu: tasks must be a non-empty sequence of task handles");
  if (seq == NULL) return NULL;
  Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
  if (n < 1) {
    Py_DECREF(seq);
    PyErr_SetString(PyExc_ValueError,
                    "pymizu: tasks must be a non-empty sequence of task handles");
    return NULL;
  }
  tasks->ts = tasks->inline_ts;
  if ((size_t) n > sizeof(tasks->inline_ts) / sizeof(tasks->inline_ts[0])) {
    tasks->ts = PyMem_Malloc((size_t) n * sizeof(mizu_task));
    if (tasks->ts == NULL) {
      Py_DECREF(seq);
      PyErr_NoMemory();
      return NULL;
    }
  }
  mizu_task *ts = tasks->ts;
  MizuPool *pool = NULL;
  PyObject **items = PySequence_Fast_ITEMS(seq);
  tasks->cancelled = (size_t) n;
  for (Py_ssize_t i = 0; i < n; i++) {
    MizuTask *t = (MizuTask *) items[i];
    if (Py_TYPE(t) != &MizuTaskType) {
      PyErr_SetString(PyExc_TypeError, "pymizu: not a task handle");
      goto fail;
    }
    if (tasks->cancelled == (size_t) n && task_cancelled(t))
      tasks->cancelled = (size_t) i;
    if (check_async && t->async_pending) {
      PyErr_SetString(MizuError,
                      "pymizu: task has a pending async consumer — one "
                      "consumer per result");
      goto fail;
    }
    MizuPool *pi = (MizuPool *) t->pool;
    ts[i].word = t->word;
    if (t->word == 0) {
      PyErr_SetString(PyExc_ValueError, "pymizu: task handle is closed");
      goto fail;
    }
    /* one stop-gate check per homogeneous list: the first handle's
       pool_get covers every later item on the same handle */
    if (pi != pool && pool_get(pi) == NULL) goto fail;
    if (pool == NULL) {
      pool = pi;
    } else if (pool != pi) {
      PyErr_SetString(PyExc_ValueError,
                      "pymizu: task handles must belong to the same pool handle");
      goto fail;
    }
  }
  Py_DECREF(seq);
  if (self != NULL && pool != self) {
    tasks_dispose(tasks);
    PyErr_SetString(PyExc_ValueError,
                    "pymizu: task handles must belong to this pool handle");
    return NULL;
  }
  tasks->n = (size_t) n;
  return pool;
fail:
  tasks_dispose(tasks);
  Py_DECREF(seq);
  return NULL;
}

// The asyncio singles registry (pymizu._aio's per-pool waiters) ------------------

/* The asyncio fast path's cached lookups, resolved on first use (callers
   hold the GIL): asyncio.get_running_loop, _aio._WaiterFuture, and its
   inherited set_result / set_exception. */
static PyObject *aio_running_loop_fn;
static PyObject *aio_waiter_type;
static PyObject *aio_set_result_fn;
static PyObject *aio_set_exception_fn;

static int aio_cache_init(void) {
  if (aio_waiter_type != NULL) return 0;
  PyObject *mod = PyImport_ImportModule("asyncio");
  if (mod == NULL) return -1;
  aio_running_loop_fn = PyObject_GetAttrString(mod, "get_running_loop");
  Py_DECREF(mod);
  if (aio_running_loop_fn == NULL) return -1;
  mod = PyImport_ImportModule("pymizu._aio");
  if (mod == NULL) goto fail;
  aio_waiter_type = PyObject_GetAttrString(mod, "_WaiterFuture");
  Py_DECREF(mod);
  if (aio_waiter_type == NULL) goto fail;
  aio_set_result_fn = PyObject_GetAttrString(aio_waiter_type, "set_result");
  aio_set_exception_fn =
    PyObject_GetAttrString(aio_waiter_type, "set_exception");
  if (aio_set_result_fn == NULL || aio_set_exception_fn == NULL) goto fail;
  return 0;
fail:
  Py_CLEAR(aio_running_loop_fn);
  Py_CLEAR(aio_waiter_type);
  Py_CLEAR(aio_set_result_fn);
  Py_CLEAR(aio_set_exception_fn);
  return -1;
}

/* Settle a waiter with a collected outcome (v consumed): set_result, or
   set_exception with the _Caught box's exception. Tolerates a closed loop
   (as _aio._settle does); anything else propagates. */
static int aio_settle(PyObject *fut, PyObject *v) {
  PyObject *meth, *arg;
  if (Py_TYPE(v) == &MizuCaughtType) {
    meth = aio_set_exception_fn;
    arg = ((MizuCaught *) v)->exc;
  } else {
    meth = aio_set_result_fn;
    arg = v;
  }
  PyObject *cargs[2] = { fut, arg };
  PyObject *r = PyObject_Vectorcall(meth, cargs, 2, NULL);
  Py_DECREF(v);
  if (r != NULL) {
    Py_DECREF(r);
    return 0;
  }
  if (PyErr_ExceptionMatches(PyExc_RuntimeError)) {
    PyErr_Clear();
    return 0;
  }
  return -1;
}

/* Swap-remove: the settle order of independent waiters is not contractual
   (each future's callbacks queue in loop order regardless). */
static void waiters_remove(MizuPool *self, Py_ssize_t i) {
  MizuAsyncWaiter *w = &self->waiters[i];
  Py_DECREF(w->task);
  Py_DECREF(w->future);
  Py_ssize_t last = --self->n_waiters;
  if (i != last) self->waiters[i] = self->waiters[last];
}

/* Drop every entry, releasing each task's async_pending flag so the tasks
   stay collectible: the GC clear and the dealloc. Announce withdrawal is
   the wake's or the teardown's business, never the GC's. */
static void waiters_clear(MizuPool *self) {
  for (Py_ssize_t i = 0; i < self->n_waiters; i++) {
    MizuAsyncWaiter *w = &self->waiters[i];
    w->task->async_pending = 0;
    Py_DECREF(w->task);
    Py_DECREF(w->future);
  }
  self->n_waiters = 0;
}

/* Settle one registry entry whose word turned terminal: collect at 0
   (never parks), settle the future, release the flag, unlink. The entry
   leaves the registry either way — a collect failure (a stale word)
   settles the future with the error, the pump's per-task discipline. */
static int waiters_settle_one(MizuPool *self, mizu_pool *p, Py_ssize_t i) {
  MizuAsyncWaiter *w = &self->waiters[i];
  PyObject *fut = w->future;
  Py_INCREF(fut);            /* outlives the unlink below */
  mizu_task t = { w->word };
  void *v = NULL;
  mizu_status st = mizu_pool_collect(p, &t, &v, 0);
  w->task->async_pending = 0;
  waiters_remove(self, i);
  int rc;
  if (st == MIZU_OK) {
    rc = aio_settle(fut, (PyObject *) v);
  } else {
    if (st == MIZU_TIMEOUT)  /* the state read raced a slot transition */
      PyErr_SetString(MizuError,
                      "pymizu: internal: terminal task collect timed out");
    else
      pool_raise(p);
    PyObject *exc = PyErr_GetRaisedException();
    PyObject *cargs[2] = { fut, exc };
    PyObject *r = PyObject_Vectorcall(aio_set_exception_fn, cargs, 2, NULL);
    Py_XDECREF(r);
    Py_DECREF(exc);
    if (r != NULL) {
      rc = 0;
    } else if (PyErr_ExceptionMatches(PyExc_RuntimeError)) {
      PyErr_Clear();         /* a closed loop: unnotifyable either way */
      rc = 0;
    } else {
      rc = -1;
    }
  }
  Py_DECREF(fut);
  return rc;
}

PyDoc_STRVAR(pool_pump_singles_doc,
"_pump_singles(max_settle) -> (settled, remaining)\n\n\
The pool pump's singles half: one scan over the enrolled words, collecting\n\
at 0 and settling every terminal entry, at most max_settle of them (the\n\
drain quantum's remainder). Returns the settled count and the registry's\n\
size after the pass.\n\n");

static PyObject *Pool_pump_singles(MizuPool *self, PyObject *arg) {
  Py_ssize_t max = PyNumber_AsSsize_t(arg, PyExc_OverflowError);
  if (max == -1 && PyErr_Occurred()) return NULL;
  if (aio_cache_init() < 0) return NULL;
  mizu_pool *p = pool_get(self);
  if (p == NULL) return NULL;
  const Py_ssize_t nw = self->n_waiters;
  if (nw == 0 || max <= 0)
    return Py_BuildValue("(nn)", (Py_ssize_t) 0, nw);

  /* Probe-select up to max terminal entries, claim them in one core
     batch collect, then settle their futures descending (a swap-removal
     never re-shifts an unprocessed index). A word the reaper takes back
     to RUNNING skips the claim and keeps waiting. */
  enum { STACK_N = 64 };
  Py_ssize_t stack_sel[STACK_N];
  mizu_task stack_words[STACK_N];
  void *stack_vals[STACK_N];
  PyObject *stack_errs[STACK_N];
  Py_ssize_t *sel = stack_sel;
  mizu_task *words = stack_words;
  void **vals = stack_vals;
  PyObject **errs = stack_errs;
  const Py_ssize_t cap = nw < max ? nw : max;
  if (cap > STACK_N) {
    sel = PyMem_Malloc((size_t) cap * sizeof(*sel));
    words = PyMem_Malloc((size_t) cap * sizeof(*words));
    vals = PyMem_Calloc((size_t) cap, sizeof(*vals));
    errs = PyMem_Calloc((size_t) cap, sizeof(*errs));
    if (sel == NULL || words == NULL || vals == NULL || errs == NULL) {
      PyMem_Free(sel);
      PyMem_Free(words);
      PyMem_Free(vals);
      PyMem_Free(errs);
      return PyErr_NoMemory();
    }
  } else {
    memset(vals, 0, sizeof(stack_vals));
    memset(errs, 0, sizeof(stack_errs));
  }
  Py_ssize_t k = 0;
  for (Py_ssize_t i = 0; i < nw && k < cap; i++) {
    mizu_task t = { self->waiters[i].word };
    const int tst = mizu_pool_task_state(p, &t);
    if (tst == MIZU_RS_PENDING || tst == MIZU_RS_RUNNING) continue;
    sel[k] = i;
    words[k] = t;
    k++;
  }

  /* the claim phase: a per-item failure ends the batch at that index
     (its Python error fetched before any further Python call) and parks
     the exception in errs; the batch resumes past it */
  for (Py_ssize_t base = 0; base < k;) {
    size_t count = 0, fail = 0;
    mizu_status st = mizu_pool_collect_terminal(p, words + base,
                                                (size_t) (k - base),
                                                vals + base, &count, &fail);
    if (st == MIZU_OK) break;
    (void) pool_raise(p);
    errs[base + (Py_ssize_t) fail] = PyErr_GetRaisedException();
    base += (Py_ssize_t) fail + 1;
  }

  Py_ssize_t settled = 0, rc = 0;
  for (Py_ssize_t j = k - 1; j >= 0; j--) {
    PyObject *v, *exc = NULL;
    if (vals[j] != NULL) {
      v = (PyObject *) vals[j];
      vals[j] = NULL;
    } else if (errs[j] != NULL) {
      v = NULL;
      exc = errs[j];
      errs[j] = NULL;
    } else {
      continue;   /* taken back to RUNNING: keeps waiting */
    }
    MizuAsyncWaiter *w = &self->waiters[sel[j]];
    PyObject *fut = w->future;
    Py_INCREF(fut);
    w->task->async_pending = 0;
    waiters_remove(self, sel[j]);
    if (v != NULL) {
      rc = aio_settle(fut, v);
    } else {
      PyObject *cargs[2] = { fut, exc };
      PyObject *r = PyObject_Vectorcall(aio_set_exception_fn, cargs, 2,
                                        NULL);
      Py_DECREF(exc);
      Py_XDECREF(r);
      if (r != NULL) {
        rc = 0;
      } else if (PyErr_ExceptionMatches(PyExc_RuntimeError)) {
        PyErr_Clear();
        rc = 0;
      } else {
        rc = -1;
      }
    }
    Py_DECREF(fut);
    if (rc < 0) break;
    settled++;
  }
  /* a mid-phase abort leaves later claims unreported: their entries
     stay enrolled and settle with the stale-word error on a later pass
     (the drain itself has failed by then) */
  for (Py_ssize_t j = 0; j < k; j++) {
    Py_XDECREF((PyObject *) vals[j]);
    Py_XDECREF(errs[j]);
  }
  if (cap > STACK_N) {
    PyMem_Free(sel);
    PyMem_Free(words);
    PyMem_Free(vals);
    PyMem_Free(errs);
  }
  if (rc < 0) return NULL;
  return Py_BuildValue("(nn)", settled, self->n_waiters);
}

PyDoc_STRVAR(pool_singles_add_doc,
"_singles_add(task, future) -> None\n\n\
Register one pending single-task waiter (the enrollment's flag and\n\
announce are already on), then run the transplant's post-arm re-check on\n\
the new entry only: a task that published between the enrollment probe\n\
and the arm settles here.\n\n");

static PyObject *Pool_singles_add(MizuPool *self, PyObject *args) {
  PyObject *task_o, *fut;
  if (!PyArg_ParseTuple(args, "OO:_singles_add", &task_o, &fut))
    return NULL;
  if (Py_TYPE(task_o) != &MizuTaskType) {
    PyErr_SetString(PyExc_TypeError, "pymizu: not a task handle");
    return NULL;
  }
  MizuTask *task = (MizuTask *) task_o;
  if ((MizuPool *) task->pool != self) {
    PyErr_SetString(PyExc_ValueError,
                    "pymizu: task handles must belong to this pool handle");
    return NULL;
  }
  if (aio_cache_init() < 0) return NULL;
  mizu_pool *p = pool_get(self);
  if (p == NULL) return NULL;
  if (self->n_waiters == self->waiters_cap) {
    Py_ssize_t cap = self->waiters_cap > 0 ? self->waiters_cap * 2 : 8;
    MizuAsyncWaiter *nw =
      PyMem_Realloc(self->waiters, (size_t) cap * sizeof(*nw));
    if (nw == NULL) return PyErr_NoMemory();
    self->waiters = nw;
    self->waiters_cap = cap;
  }
  MizuAsyncWaiter *w = &self->waiters[self->n_waiters++];
  w->word = task->word;
  Py_INCREF(task);
  w->task = task;
  Py_INCREF(fut);
  w->future = fut;
  mizu_task t = { task->word };
  const int tst = mizu_pool_task_state(p, &t);
  if (tst != MIZU_RS_PENDING && tst != MIZU_RS_RUNNING &&
      waiters_settle_one(self, p, self->n_waiters - 1) < 0)
    return NULL;
  Py_RETURN_NONE;
}

PyDoc_STRVAR(pool_singles_remove_doc,
"_singles_remove(task) -> bool\n\n\
Drop one registered waiter (the detach): clear its async_pending flag and\n\
best-effort withdraw the announce (a destroyed pool has nothing to\n\
withdraw from). True when the task was registered.\n\n");

static PyObject *Pool_singles_remove(MizuPool *self, PyObject *arg) {
  if (Py_TYPE(arg) != &MizuTaskType) {
    PyErr_SetString(PyExc_TypeError, "pymizu: not a task handle");
    return NULL;
  }
  MizuTask *task = (MizuTask *) arg;
  for (Py_ssize_t i = 0; i < self->n_waiters; i++) {
    if (self->waiters[i].task != task) continue;
    task->async_pending = 0;
    if (self->core != NULL && !self->stopping &&
        self->self_pid == mizu_self_pid()) {
      mizu_task t = { self->waiters[i].word };
      (void) mizu_pool_task_notify(self->core, &t, 1, 0);
    }
    waiters_remove(self, i);
    Py_RETURN_TRUE;
  }
  Py_RETURN_FALSE;
}

PyDoc_STRVAR(pool_singles_fail_doc,
"_singles_fail(exc) -> int\n\n\
Settle every registered waiter with the same exception (the _aio fail-all\n\
sweep): flags cleared, announces withdrawn best-effort, futures failed\n\
tolerating a closed loop. Returns the dropped count.\n\n");

static PyObject *Pool_singles_fail(MizuPool *self, PyObject *exc) {
  if (aio_cache_init() < 0) return NULL;
  const int live = self->core != NULL && !self->stopping &&
    self->self_pid == mizu_self_pid();
  for (Py_ssize_t i = 0; i < self->n_waiters; i++) {
    MizuAsyncWaiter *w = &self->waiters[i];
    w->task->async_pending = 0;
    if (live) {
      mizu_task t = { w->word };
      (void) mizu_pool_task_notify(self->core, &t, 1, 0);
    }
    PyObject *cargs[2] = { w->future, exc };
    PyObject *r = PyObject_Vectorcall(aio_set_exception_fn, cargs, 2, NULL);
    /* the sweep never aborts mid-way: a closed loop's waiter is
       unnotifyable either way */
    if (r == NULL) PyErr_Clear();
    else Py_DECREF(r);
  }
  Py_ssize_t n = self->n_waiters;
  waiters_clear(self);
  return PyLong_FromSsize_t(n);
}

// The PoolExecutor's fused verbs -------------------------------------------------

PyDoc_STRVAR(pool_exec_submit_doc,
"_exec_submit(payload, timeout=None) -> (_Task, bool)\n\n\
The executor's fused submit: the submit, the per-slot NOTIFY announce,\n\
and the terminal re-check in one call (no task array or bool-list\n\
allocations). The bool is the re-check's verdict: a task already\n\
terminal at this point resolves at the call site. Same error taxonomy\n\
as submit().\n\n");

static PyObject *Pool_exec_submit(MizuPool *self, PyObject *const *args,
                                  Py_ssize_t nargs, PyObject *kwnames) {
  PyObject *kw[2] = {mizu_py_str_payload, mizu_py_str_timeout};
  PyObject *slots[2];
  if (!fast_kw_parse(args, nargs, kwnames, "_exec_submit", kw, 1, 2, slots))
    return NULL;
  PyObject *payload = slots[0];
  PyObject *tmo = slots[1] != NULL ? slots[1] : Py_None;
  mizu_pool *p = pool_get_running(self);
  if (p == NULL) return NULL;
  double ms;
  if (timeout_ms_of(tmo, &ms) < 0) return NULL;
  if (role_enter(&self->producer_active, pool_producer_msg)) return NULL;
  mizu_task t;
  mizu_status st = MIZU_OK;
  int err = 0;
  double slice = ms < 0 ? MIZU_PY_WAIT_SLICE_MS : ms;
  for (;;) {
    POOL_CALL(self, p, st,
              mizu_pool_submit_flags(p, (void *) payload, 0, &t, slice), err);
    if (err) break;
    if (st != MIZU_FULL || ms >= 0 || self->core == NULL) break;
  }
  role_leave(&self->producer_active);
  if (err) return NULL;
  if (st == MIZU_FULL && ms < 0) {
    pool_get(self);   /* destroyed mid-wait: the closed-handle ValueError */
    return NULL;
  }
  if (st == MIZU_FULL) {
    PyErr_SetString(MizuSubmitTimeoutError,
                    "pymizu: submission timed out (injection ring full)");
    return NULL;
  }
  /* a destroy may have landed mid-wait (pool_call_done may free p):
     re-validate before the announce */
  p = pool_get(self);
  if (p == NULL) return NULL;
  /* Allocate before the announce: afterwards only the terminal probe and
     infallible singleton stores remain. Without a wrapper, release the core
     task explicitly; otherwise the wrapper's finalizer owns that release. */
#ifdef MIZU_TEST_HOOKS
  if (pymizu_test_alloc_fail("task-wrapper")) goto fail_task_wrap;
#endif
  PyObject *task = (PyObject *) task_wrap(self, &t);
  if (task == NULL) goto fail_task_wrap;
#ifdef MIZU_TEST_HOOKS
  if (pymizu_test_alloc_fail("result-tuple")) goto fail_result_tuple;
#endif
  PyObject *out = PyTuple_New(2);
  if (out == NULL) goto fail_result_tuple;
  if (mizu_pool_task_notify(p, &t, 1, 1) != MIZU_OK) {
    Py_DECREF(out);
    Py_DECREF(task);
    return pool_raise(p);
  }
  const int tst = mizu_pool_task_state(p, &t);
  PyObject *terminal =
    tst != MIZU_RS_PENDING && tst != MIZU_RS_RUNNING ? Py_True : Py_False;
  Py_INCREF(terminal);
  PyTuple_SET_ITEM(out, 0, task);
  PyTuple_SET_ITEM(out, 1, terminal);
  return out;
fail_result_tuple:
  Py_DECREF(task);
  return NULL;
fail_task_wrap:
  mizu_pool_task_release(p, &t);
  return NULL;
}

PyDoc_STRVAR(pool_tasks_collect_terminal_doc,
"_tasks_collect_terminal(tasks) -> list of (index, value, is_exc)\n\n\
The executor drain's fused scan: the core's batch collect claims every\n\
terminal task in one pass (never parks), reporting (index,\n\
value-or-exception, is_exc) per claim. A per-item failure (a stale\n\
word) reports the exception as the value — the drain's per-task\n\
discipline, never aborting the pass.\n\n");

static PyObject *Pool_tasks_collect_terminal(MizuPool *self,
                                             PyObject *arg) {
  MizuTaskArray tasks;
  MizuPool *pool = tasks_get(self, arg, &tasks, 0);
  if (pool == NULL) return NULL;
  mizu_task *ts = tasks.ts;
  size_t n = tasks.n;
  mizu_pool *p = pool_get(self);
  if (p == NULL) {
    tasks_dispose(&tasks);
    return NULL;
  }
  PyObject *out = PyList_New(0);
  if (out == NULL) {
    tasks_dispose(&tasks);
    return NULL;
  }
  void **vals = PyMem_Calloc(n, sizeof(void *));
  if (vals == NULL) {
    tasks_dispose(&tasks);
    Py_DECREF(out);
    return PyErr_NoMemory();
  }
  /* The core's batch collect claims every terminal task in one pass; a
     per-item failure ends the batch at that index (a read hook's Python
     error is fetched before any further Python call) and the drain's
     per-task discipline settles it as an exception row, then the batch
     resumes past it. */
  PyObject *err_val = NULL;
  size_t base = 0;
  while (base < n) {
    size_t count = 0, fail = 0;
    mizu_status st = mizu_pool_collect_terminal(p, ts + base, n - base,
                                                vals + base, &count, &fail);
    const size_t stop = st == MIZU_OK ? n - base : fail;
    if (st != MIZU_OK) {
      (void) pool_raise(p);
      err_val = PyErr_GetRaisedException();
    }
    size_t i = 0;
    for (i = 0; i < stop; i++) {
      void *v = vals[base + i];
      if (v == NULL) continue;
      PyObject *val;
      int is_exc = 0;
      if (Py_TYPE(v) == &MizuCaughtType) {
        val = ((MizuCaught *) v)->exc;
        Py_INCREF(val);
        Py_DECREF(v);
        is_exc = 1;
      } else {
        val = (PyObject *) v;
      }
      vals[base + i] = NULL;   /* consumed into the row */
      PyObject *row =
        Py_BuildValue("(nNi)", (Py_ssize_t)(base + i), val, is_exc);
      if (row == NULL || PyList_Append(out, row) < 0) {
        Py_XDECREF(row);
        goto fail_rows;
      }
      Py_DECREF(row);
    }
    if (st == MIZU_OK) break;
    PyObject *row =
      Py_BuildValue("(nNi)", (Py_ssize_t)(base + fail), err_val, 1);
    if (row != NULL) err_val = NULL;   /* the row stole it */
    if (row == NULL || PyList_Append(out, row) < 0) {
      Py_XDECREF(row);
      goto fail_rows;
    }
    Py_DECREF(row);
    base += fail + 1;
  }
  PyMem_Free(vals);
  tasks_dispose(&tasks);
  return out;
fail_rows:
  Py_XDECREF(err_val);
  for (size_t j = 0; j < n; j++) Py_XDECREF((PyObject *) vals[j]);
  PyMem_Free(vals);
  tasks_dispose(&tasks);
  Py_DECREF(out);
  return NULL;
}

// Pool verbs ---------------------------------------------------------------------

PyDoc_STRVAR(pool_submit_doc,
"submit(payload, timeout=None) -> _Task\n\n\
Stage and submit one task payload (the facade's (fn, args, kwargs) tuple).\n\
Blocks only for injection-ring space, up to `timeout` seconds (None waits\n\
indefinitely, 0 polls): pymizu.SubmitTimeoutError on expiry,\n\
pymizu.SlotsExhaustedError / pymizu.StoppedError on the fatal outcomes.");

/* The submit verbs' shared body: submit with the wire flags word (0 for
   submit, MIZU_ENTRY_RUNNER for a map runner — a doorbell help beat
   re-homes a runner onto the helper's own deque instead of executing a
   join ticket nested). */
static PyObject *pool_submit_impl(MizuPool *self, PyObject *const *args,
                                  Py_ssize_t nargs, PyObject *kwnames,
                                  uint16_t flags) {
  PyObject *kw[2] = {mizu_py_str_payload, mizu_py_str_timeout};
  PyObject *slots[2];
  if (!fast_kw_parse(args, nargs, kwnames, "submit", kw, 1, 2, slots))
    return NULL;
  PyObject *payload = slots[0];
  PyObject *tmo = slots[1] != NULL ? slots[1] : Py_None;
  mizu_pool *p = pool_get_running(self);
  if (p == NULL) return NULL;
  double ms;
  if (timeout_ms_of(tmo, &ms) < 0) return NULL;
  if (role_enter(&self->producer_active, pool_producer_msg)) return NULL;
  mizu_task t;
  mizu_status st = MIZU_OK;
  int err = 0;
  POOL_CALL_GIL(self, p, st,
                mizu_pool_submit_flags(p, (void *) payload, flags, &t, 0), err);
  /* Sliced like collect: a Pool_destroy breaks the wait out. A FULL attempt
     staged nothing (the space wait precedes staging), so re-entry is clean. */
  double slice = ms < 0 ? MIZU_PY_WAIT_SLICE_MS : ms;
  while (!err && st == MIZU_FULL && ms != 0) {
    POOL_CALL(self, p, st,
              mizu_pool_submit_flags(p, (void *) payload, flags, &t, slice), err);
    if (err) break;
    if (st != MIZU_FULL || ms >= 0 || self->core == NULL) break;
  }
  role_leave(&self->producer_active);
  if (err) return NULL;
  if (st == MIZU_OK) return (PyObject *) task_wrap(self, &t);
  if (st == MIZU_FULL && ms < 0) {
    pool_get(self);
    return NULL;
  }
  PYMIZU_ASSERT(st == MIZU_FULL);
  PyErr_SetString(MizuSubmitTimeoutError,
                  "pymizu: submission timed out (injection ring full)");
  return NULL;
}

static PyObject *Pool_submit(MizuPool *self, PyObject *const *args,
                             Py_ssize_t nargs, PyObject *kwnames) {
  return pool_submit_impl(self, args, nargs, kwnames, 0);
}

PyDoc_STRVAR(pool_worker_ident_doc,
"_worker_ident() -> (int, int) | None\n\n\
The pool's worker identity word as (language, capabilities), or None\n\
while no worker has joined. The word never resets once set; while None\n\
it is re-read on every call (an attach can race ahead of the first\n\
join).");

static PyObject *Pool_worker_ident(MizuPool *self,
                                   PyObject *Py_UNUSED(args)) {
  mizu_pool *p = pool_get_running(self);
  if (p == NULL) return NULL;
  MizuHandleCtx *hctx = (MizuHandleCtx *) self->vcache;
  if (hctx->pool_ident == 0)
    hctx->pool_ident = mizu_pool_worker_ident(p);
  if (hctx->pool_ident == 0) Py_RETURN_NONE;
  return Py_BuildValue("(I I)",
                       (unsigned) MIZU_IDENT_LANG(hctx->pool_ident),
                       (unsigned) MIZU_IDENT_CAPS(hctx->pool_ident));
}

PyDoc_STRVAR(pool_exec_fail_doc,
"_exec_fail(on) -> None\n\n\
Test-only seam on a worker handle: arm (1) the decode-failure or (2) the\n\
vanished-payload (gone read) branch of the next task's exec; 0 clears.\n\
Sticky until cleared — mirrors mizu's mizu_pool_exec_fail.");

static PyObject *Pool_exec_fail(MizuPool *self, PyObject *arg) {
  long on = PyLong_AsLong(arg);
  if (on == -1 && PyErr_Occurred()) return NULL;
  if (on < PYMIZU_EXEC_FAIL_NONE || on > PYMIZU_EXEC_FAIL_GONE) {
    PyErr_SetString(PyExc_ValueError, "pymizu: _exec_fail expects 0, 1 or 2");
    return NULL;
  }
  if (pool_get(self) == NULL) return NULL;
  MizuHandleCtx *hctx = (MizuHandleCtx *) self->vcache;
  hctx->exec_fail = (mizu_py_exec_fail) on;
  Py_RETURN_NONE;
}

PyDoc_STRVAR(pool_submit_batch_doc,
"submit_batch(payloads, timeout=None) -> list of _Task\n\n\
One task per payload in a single crossing: zero-arg callables are framed\n\
in C (the facade's batch contract); ready _TaskFrame payloads pass\n\
through. Ring-full past `timeout` ends the batch short — the accepted\n\
handles stay valid and collectible; the fatal outcomes still raise. A\n\
mid-batch failure raises with an `accepted` attribute holding the\n\
handles already submitted.");

static PyObject *Pool_submit_batch(MizuPool *self, PyObject *const *args,
                                   Py_ssize_t nargs, PyObject *kwnames) {
  PyObject *kw[2] = {mizu_py_str_payloads, mizu_py_str_timeout};
  PyObject *slots[2];
  if (!fast_kw_parse(args, nargs, kwnames, "submit_batch", kw, 1, 2, slots))
    return NULL;
  PyObject *seq = slots[0];
  PyObject *tmo = slots[1] != NULL ? slots[1] : Py_None;
  mizu_pool *p = pool_get_running(self);
  if (p == NULL) return NULL;
  double ms;
  if (timeout_ms_of(tmo, &ms) < 0) return NULL;
  PyObject *fast = PySequence_Tuple(seq);
  if (fast == NULL) return NULL;
  const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
  PyObject **items = PySequence_Fast_ITEMS(fast);
  /* frame the zero-arg callables in C (one shared empty args/kwargs per
     call): the whole batch validates before any submission */
  PyObject *frames = PyList_New(n);
  if (frames == NULL) {
    Py_DECREF(fast);
    return NULL;
  }
  PyObject *empty_args = NULL, *empty_kwargs = NULL;
  for (Py_ssize_t i = 0; i < n; i++) {
    PyObject *it = items[i];
    if (PyObject_TypeCheck(it, &MizuTaskFrameType)) {
      Py_INCREF(it);
    } else {
      if (!PyCallable_Check(it)) {
        PyErr_SetString(PyExc_TypeError,
                        "pymizu: batch items must be callable");
        goto wrap_fail;
      }
      if (empty_args == NULL) {
        empty_args = PyTuple_New(0);
        empty_kwargs = PyDict_New();
        if (empty_args == NULL || empty_kwargs == NULL) goto wrap_fail;
      }
      it = task_frame_new(it, empty_args, empty_kwargs);
      if (it == NULL) goto wrap_fail;
    }
    PyList_SET_ITEM(frames, i, it);
  }
  mizu_task *ts = PyMem_Malloc((size_t) (n != 0 ? n : 1) * sizeof(mizu_task));
  if (ts == NULL) {
    PyErr_NoMemory();
    goto wrap_fail;
  }
  size_t done = 0;
  mizu_status st;
  if (role_enter(&self->producer_active, pool_producer_msg)) {
    PyMem_Free(ts);
    goto wrap_fail;
  }
  int err;
  POOL_CALL(self, p, st,
            mizu_pool_submit_batch(p, (void **) PySequence_Fast_ITEMS(frames),
                                   (size_t) n, ts, &done, ms), err);
  role_leave(&self->producer_active);
  Py_DECREF(frames);
  Py_DECREF(fast);
  Py_XDECREF(empty_args);
  Py_XDECREF(empty_kwargs);
  if (err) {
    if (done == 0) {
      PyMem_Free(ts);
      return NULL;
    }
    /* a mid-batch failure: the accepted tasks run regardless — wrap their
       handles onto the exception instead of orphaning the result slots */
    PyObject *exc = PyErr_GetRaisedException();
    PyObject *acc = PyList_New((Py_ssize_t) done);
    for (size_t i = 0; acc != NULL && i < done; i++) {
      MizuTask *t = task_wrap(self, &ts[i]);
      if (t == NULL)
        Py_CLEAR(acc);
      else
        PyList_SET_ITEM(acc, (Py_ssize_t) i, (PyObject *) t);
    }
    /* a secondary failure keeps the original error */
    if (acc == NULL || PyObject_SetAttrString(exc, "accepted", acc) < 0)
      PyErr_Clear();
    Py_XDECREF(acc);
    PyErr_SetRaisedException(exc);
    PyMem_Free(ts);
    return NULL;
  }
  PyObject *out = PyList_New((Py_ssize_t) done);
  if (out == NULL) {
    PyMem_Free(ts);
    return NULL;
  }
  for (size_t i = 0; i < done; i++) {
    MizuTask *t = task_wrap(self, &ts[i]);
    if (t == NULL) {
      PyMem_Free(ts);
      Py_DECREF(out);
      return NULL;
    }
    PyList_SET_ITEM(out, (Py_ssize_t) i, (PyObject *) t);
  }
  PyMem_Free(ts);
  return out;
wrap_fail:
  Py_DECREF(frames);
  Py_DECREF(fast);
  Py_XDECREF(empty_args);
  Py_XDECREF(empty_kwargs);
  return NULL;
}

PyDoc_STRVAR(pool_collect_any_doc,
"collect_any(tasks, timeout=None) -> (index, value) | sentinel\n\n\
Wait on several of this handle's tasks at once; return the first terminal\n\
one as its 0-based position and value (ties among already-terminal handles\n\
break to the earliest position). A non-OK outcome raises with an `index`\n\
attribute. pymizu.TIMEOUT on expiry; the reported handle is consumed, the\n\
rest stay collectible.");

static PyObject *Pool_collect_any(MizuPool *self, PyObject *const *args,
                                  Py_ssize_t nargs, PyObject *kwnames) {
  PyObject *kw[2] = {mizu_py_str_tasks, mizu_py_str_timeout};
  PyObject *slots[2];
  if (!fast_kw_parse(args, nargs, kwnames, "collect_any", kw, 1, 2, slots))
    return NULL;
  PyObject *seq = slots[0];
  PyObject *tmo = slots[1] != NULL ? slots[1] : Py_None;
  double ms;
  if (timeout_ms_of(tmo, &ms) < 0) return NULL;
  MizuTaskArray tasks;
  MizuPool *pool = tasks_get(self, seq, &tasks, 1);
  if (pool == NULL) return NULL;
  mizu_task *ts = tasks.ts;
  /* a cancelled handle is terminal already: only the handles ahead of it
     can report first, and only if one is terminal now */
  const size_t cancelled = tasks.cancelled;
  const int has_cancelled = cancelled < tasks.n;
  size_t n = has_cancelled ? cancelled : tasks.n;
  if (has_cancelled) ms = 0;
  void *v = NULL;
  size_t idx = 0;
  mizu_status st = MIZU_TIMEOUT;
  int err = 0;
  mizu_pool *p = self->core;
  const int parks = ms != 0;
  if (parks && role_enter(&self->waiter_active, pool_waiter_msg)) {
    tasks_dispose(&tasks);
    return NULL;
  }
  double slice = ms < 0 ? MIZU_PY_WAIT_SLICE_MS : ms;
  while (n > 0) {
    POOL_CALL(self, p, st, mizu_pool_collect_any(p, ts, n, &idx, &v, slice), err);
    if (err) break;
    if (st != MIZU_TIMEOUT || ms >= 0 || self->core == NULL) break;
  }
  if (parks) role_leave(&self->waiter_active);
  tasks_dispose(&tasks);
  if (err) return NULL;
  if (st == MIZU_TIMEOUT) {
    if (has_cancelled) return raise_cancelled(cancelled, 1);
    if (ms < 0) {
      pool_get(self);
      return NULL;
    }
    Py_INCREF(SentTimeout);
    return SentTimeout;
  }
  PyObject *val = caught_or_value((PyObject *) v, idx, 1);
  if (val == NULL) return NULL;
  PyObject *i = PyLong_FromSize_t(idx);
  PyObject *out = i != NULL ? PyTuple_New(2) : NULL;
  if (out != NULL) {
    PyTuple_SET_ITEM(out, 0, i);
    PyTuple_SET_ITEM(out, 1, val);
  } else {
    Py_XDECREF(i);
    Py_DECREF(val);
  }
  return out;
}

/* The set holds a cancelled handle, so it can only fail: the first failure
   by position raises at once and nothing else is consumed. Ahead of the
   cancelled handle only an outcome that is final now counts — DIED is left
   out because a take-back can still turn it into a result, which a claim
   here would then consume. */
static PyObject *collect_all_cancelled(MizuPool *self,
                                       const MizuTaskArray *tasks) {
  mizu_pool *p = self->core;
  for (size_t i = 0; !self->stopped && i < tasks->cancelled; i++) {
    const int tst = mizu_pool_task_state(p, &tasks->ts[i]);
    if (tst != MIZU_RS_ERR && tst != MIZU_RS_CANCEL && tst != MIZU_RS_LOST)
      continue;
    void *v = NULL;
    mizu_status st = MIZU_OK;
    int err = 0;
    POOL_CALL(self, p, st, mizu_pool_collect(p, &tasks->ts[i], &v, 0), err);
    /* the call may have run a deferred teardown: p is not read again */
    if (err) return NULL;
    if (st == MIZU_OK && Py_TYPE((PyObject *) v) == &MizuCaughtType)
      return caught_or_value((PyObject *) v, i, 1);
    if (st == MIZU_OK) Py_DECREF((PyObject *) v);
    break;
  }
  return raise_cancelled(tasks->cancelled, 1);
}

PyDoc_STRVAR(pool_collect_all_doc,
"collect_all(tasks, timeout=None) -> list | sentinel\n\n\
Wait until every task is terminal; return all values in input order. On\n\
the first non-OK outcome by position it raises with an `index` attribute\n\
— only the reported handle is consumed; every other, the results ahead\n\
of it included, stays collectible. A result that fails to read raises\n\
with `index` and a `values` attribute carrying the consumed prefix.\n\
pymizu.TIMEOUT consumes nothing. A task already cancelled with cancel()\n\
cannot succeed, so the call does not wait for the others: it raises at\n\
once, for that task or for one ahead of it that has already failed.");

static PyObject *Pool_collect_all(MizuPool *self, PyObject *const *args,
                                  Py_ssize_t nargs, PyObject *kwnames) {
  PyObject *kw[2] = {mizu_py_str_tasks, mizu_py_str_timeout};
  PyObject *slots[2];
  if (!fast_kw_parse(args, nargs, kwnames, "collect_all", kw, 1, 2, slots))
    return NULL;
  PyObject *seq = slots[0];
  PyObject *tmo = slots[1] != NULL ? slots[1] : Py_None;
  double ms;
  if (timeout_ms_of(tmo, &ms) < 0) return NULL;
  MizuTaskArray tasks;
  MizuPool *pool = tasks_get(self, seq, &tasks, 1);
  if (pool == NULL) return NULL;
  mizu_task *ts = tasks.ts;
  size_t n = tasks.n;
  if (tasks.cancelled < n) {
    PyObject *r = collect_all_cancelled(self, &tasks);
    tasks_dispose(&tasks);
    return r;
  }
  PyObject *out = PyList_New((Py_ssize_t) n);
  if (out == NULL) {
    tasks_dispose(&tasks);
    return NULL;
  }
  size_t err_idx = 0, consumed = 0;
  mizu_status st = MIZU_OK;
  int err = 0;
  mizu_pool *p = self->core;
  const int parks = ms != 0;
  if (parks && role_enter(&self->waiter_active, pool_waiter_msg)) {
    tasks_dispose(&tasks);
    Py_DECREF(out);
    return NULL;
  }
  /* Sliced like collect: each call is all-or-nothing (the core's timeout
     consumes nothing), so a timed-out slice re-enters with the same set —
     the only prefix consumer is the terminal error path below. */
  double slice = ms < 0 ? MIZU_PY_WAIT_SLICE_MS : ms;
  for (;;) {
    POOL_CALL(self, p, st,
              mizu_pool_collect_all_fn(p, ts, n, list_sink, out, &err_idx,
                                       &consumed, slice), err);
    if (err) break;
    if (st != MIZU_TIMEOUT || ms >= 0 || self->core == NULL) break;
  }
  if (parks) role_leave(&self->waiter_active);
  if (err) {
    if (consumed == 0) {
      tasks_dispose(&tasks);
      Py_DECREF(out);
      return NULL;
    }
    /* a mid-batch read failure: the consumed prefix's slots are already
       freed, so the values live only here — attach them (and the
       failing slot's 0-based index) to the exception rather than
       dropping them */
    PyObject *exc = PyErr_GetRaisedException();
    PyObject *prefix = PyList_GetSlice(out, 0, (Py_ssize_t) consumed);
    PyObject *i = PyLong_FromSize_t(err_idx);
    if (prefix == NULL || i == NULL ||
        PyObject_SetAttrString(exc, "index", i) < 0 ||
        PyObject_SetAttrString(exc, "values", prefix) < 0)
      PyErr_Clear();
    Py_XDECREF(prefix);
    Py_XDECREF(i);
    tasks_dispose(&tasks);
    Py_DECREF(out);
    PyErr_SetRaisedException(exc);
    return NULL;
  }
  tasks_dispose(&tasks);
  if (st == MIZU_TIMEOUT) {
    Py_DECREF(out);
    if (ms < 0) {
      pool_get(self);
      return NULL;
    }
    Py_INCREF(SentTimeout);
    return SentTimeout;
  }
  if (err_idx < n) {
    /* the first non-OK by position: its box, with the 0-based index */
    PyObject *box = PyList_GET_ITEM(out, (Py_ssize_t) err_idx);
    Py_INCREF(box);
    Py_DECREF(out);
    return caught_or_value(box, err_idx, 1);
  }
  return out;
}

PyDoc_STRVAR(pool_ready_wait_doc,
"ready_wait(slots, timeout) -> bool\n\n\
The startup / elastic-spawn rendezvous: wait up to `timeout` seconds for\n\
the given worker slots to join. False on expiry. Controller only.");

static PyObject *Pool_ready_wait(MizuPool *self, PyObject *const *args,
                                 Py_ssize_t nargs, PyObject *kwnames) {
  PyObject *kw[2] = {mizu_py_str_slots, mizu_py_str_timeout};
  PyObject *pa[2];
  if (!fast_kw_parse(args, nargs, kwnames, "ready_wait", kw, 2, 2, pa))
    return NULL;
  PyObject *seq = pa[0];
  PyObject *tmo = pa[1];
  mizu_pool *p = pool_get(self);
  if (p == NULL) return NULL;
  if (self->role != MIZU_ROLE_CONTROLLER) {
    PyErr_SetString(MizuError, "pymizu: only the controller can wait for workers");
    return NULL;
  }
  double ms;
  if (timeout_ms_of(tmo, &ms) < 0) return NULL;
  PyObject *fast = PySequence_Fast(seq, "pymizu: expected worker slot indices");
  if (fast == NULL) return NULL;
  Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
  uint32_t *slots = PyMem_Malloc((size_t) (n != 0 ? n : 1) * sizeof(uint32_t));
  if (slots == NULL) {
    Py_DECREF(fast);
    return PyErr_NoMemory();
  }
  PyObject **items = PySequence_Fast_ITEMS(fast);
  for (Py_ssize_t i = 0; i < n; i++) {
    long s = PyLong_AsLong(items[i]);
    if (s == -1 && PyErr_Occurred()) {
      PyMem_Free(slots);
      Py_DECREF(fast);
      return NULL;
    }
    if (s < 0 || s >= MIZU_MAX_WORKERS) {
      PyMem_Free(slots);
      Py_DECREF(fast);
      PyErr_SetString(PyExc_ValueError, "pymizu: worker slot out of range");
      return NULL;
    }
    slots[i] = (uint32_t) s;
  }
  Py_DECREF(fast);
  mizu_status st = MIZU_OK;
  int err = 0;
  const int parks = ms != 0;
  if (parks && role_enter(&self->waiter_active, pool_waiter_msg)) {
    PyMem_Free(slots);
    return NULL;
  }
  double slice = ms < 0 ? MIZU_PY_WAIT_SLICE_MS : ms;
  for (;;) {
    POOL_CALL(self, p, st, mizu_pool_ready_wait(p, slots, (size_t) n, slice), err);
    if (err) break;
    if (st != MIZU_TIMEOUT || ms >= 0 || self->core == NULL) break;
  }
  if (parks) role_leave(&self->waiter_active);
  PyMem_Free(slots);
  if (err) return NULL;
  return PyBool_FromLong(st == MIZU_OK);
}

PyDoc_STRVAR(pool_retire_doc,
"retire(slot) -> None\n\n\
Ask one worker to exit cleanly: non-blocking, never preemptive. The worker\n\
observes between tasks and releases its slot; the remaining workers\n\
consume its queued work in place. Controller only.");

static PyObject *Pool_retire(MizuPool *self, PyObject *arg) {
  mizu_pool *p = pool_get(self);
  if (p == NULL) return NULL;
  if (self->role != MIZU_ROLE_CONTROLLER) {
    PyErr_SetString(MizuError, "pymizu: only the controller can retire a worker");
    return NULL;
  }
  long slot = PyLong_AsLong(arg);
  if (slot == -1 && PyErr_Occurred()) return NULL;
  if (slot < 0 || slot >= MIZU_MAX_WORKERS) {
    PyErr_SetString(PyExc_ValueError, "pymizu: worker slot out of range");
    return NULL;
  }
  if (mizu_pool_retire(p, (uint32_t) slot) != MIZU_OK)
    return pool_raise(p);
  Py_RETURN_NONE;
}

PyDoc_STRVAR(pool_stop_doc,
"stop(timeout=5.0) -> bool\n\n\
Orderly shutdown, controller only: broadcast shutdown, wake every parked\n\
participant, cancel all pending tasks (blocked collectors raise\n\
pymizu.CancelledError), then wait up to `timeout` seconds for clean worker\n\
exits and unlink. False on expiry — the workers still exit on their own.\n\
Idempotent; the handle is dead afterwards: a submit raises\n\
pymizu.StoppedError and collecting one of its tasks raises\n\
pymizu.CancelledError.");

static PyObject *Pool_stop(MizuPool *self, PyObject *const *args,
                           Py_ssize_t nargs, PyObject *kwnames) {
  PyObject *kw[1] = {mizu_py_str_timeout};
  PyObject *slots[1];
  if (!fast_kw_parse(args, nargs, kwnames, "stop", kw, 0, 1, slots))
    return NULL;
  PyObject *tmo = slots[0] != NULL ? slots[0] : Py_None;
  if (self->core == NULL) Py_RETURN_TRUE;    /* idempotent */
  if (self->self_pid != mizu_self_pid()) {
    mizu_pool *p = self->core;
    self->core = NULL;
    pool_abandon(self, p);
    Py_RETURN_TRUE;
  }
  if (self->role != MIZU_ROLE_CONTROLLER) {
    PyErr_SetString(MizuError, "pymizu: only the controller can stop a pool");
    return NULL;
  }
  double ms;
  if (tmo == Py_None) {
    ms = 5000.0;
  } else if (timeout_ms_of(tmo, &ms) < 0) {
    return NULL;
  }
  mizu_status st;
  mizu_pool *p = self->core;
  /* the stop releases (unmaps) the pool inside the core call, so it must
     exclude both halves for the whole wait — the waiter guard alone left
     a producer-thread submit parked on the mapping */
  if (role_enter(&self->producer_active, pool_producer_msg))
    return NULL;
  if (role_enter(&self->waiter_active, pool_waiter_msg)) {
    role_leave(&self->producer_active);
    return NULL;
  }
  /* The stop gate (pool_stop_gate): fence the verbs the roles do not —
     the polls and the GIL-held reads — then let the in-flight ones
     finish before the core's release. */
  self->stopping = 1;
  while (self->in_flight > 0) pool_gate_yield();
  /* Not sliced like the other waits: each stop call releases the handle,
     so a re-entered stop short-circuits to OK on the released handle —
     an indefinite stop waits out its own deadline past a destroy. */
  POOL_ALLOW_THREADS(self);
  st = mizu_pool_stop(p, ms);
  POOL_RESUME();
  self->stopping = 0;
  int err = pool_call_done(self, p, st);
  role_leave(&self->waiter_active);
  role_leave(&self->producer_active);
  if (err) return NULL;
  /* the handle stays alive, released; the finalizer's destroy is a no-op
     after */
  self->stopped = 1;
  return PyBool_FromLong(st == MIZU_OK);
}

PyDoc_STRVAR(pool_destroy_doc,
"destroy() -> None\n\n\
Idempotent, never blocks: a controller broadcasts shutdown without the\n\
wait; a participant releases its slot. The finalizer target.");

static PyObject *Pool_destroy(MizuPool *self, PyObject *Py_UNUSED(args)) {
  mizu_pool *p = self->core;
  self->core = NULL;
  if (p != NULL && self->self_pid != mizu_self_pid()) {
    pool_abandon(self, p);
  } else if (p != NULL) {
    if (self->in_flight == 0)
      pool_teardown(self, p);
    else
      self->zombie = p;
  }
  Py_CLEAR(self->trace_fn);
  Py_RETURN_NONE;
}

PyDoc_STRVAR(pool_run_doc,
"run() -> int\n\n\
The worker loop: claim/steal tasks and execute them on this thread,\n\
blocking until an exit reason — 0 shutdown, 1 owner gone, 2 retired.\n\
Raises on infrastructure failure. Worker handles only. The GIL stays held\n\
(the park hook drops it around each bounded sleep).");

static PyObject *Pool_run(MizuPool *self, PyObject *Py_UNUSED(args)) {
  mizu_pool *p = pool_get(self);
  if (p == NULL) return NULL;
  if (self->role != MIZU_ROLE_WORKER) {
    PyErr_SetString(MizuError, "pymizu: not a worker handle");
    return NULL;
  }
  PYMIZU_ASSERT(PyGILState_Check());
  PYMIZU_ASSERT(self->in_flight < UINT_MAX);
  self->in_flight++;
  mizu_worker_exit ex = mizu_pool_worker_run(p);
  if (pool_call_done(self, p, ex == MIZU_EXIT_ERROR ? MIZU_ERR : MIZU_OK))
    return NULL;
  if (PyErr_Occurred()) return NULL;   /* a BaseException escaped a task */
  return PyLong_FromLong((long) ex);
}

PyDoc_STRVAR(pool_leave_doc,
"leave() -> None\n\n\
The clean-exit handshake of a worker. No-op on a released handle.");

static PyObject *Pool_leave(MizuPool *self, PyObject *Py_UNUSED(args)) {
  mizu_pool *p = self->core;
  if (p == NULL || self->self_pid != mizu_self_pid()) Py_RETURN_NONE;
  if (self->role != MIZU_ROLE_WORKER) {
    PyErr_SetString(MizuError, "pymizu: not a worker handle");
    return NULL;
  }
  if (mizu_pool_leave(p) != MIZU_OK) return pool_raise(p);
  Py_RETURN_NONE;
}

PyDoc_STRVAR(pool_lame_duck_doc,
"lame_duck() -> bool\n\n\
One linger beat for a retired worker anchoring its uncollected results:\n\
True when the anchor may drop (shutdown or owner death ends the linger).");

static PyObject *Pool_lame_duck(MizuPool *self, PyObject *Py_UNUSED(args)) {
  mizu_pool *p = self->core;
  if (p == NULL || self->self_pid != mizu_self_pid()) Py_RETURN_TRUE;
  return PyBool_FromLong(mizu_pool_lame_duck(p));
}

// Pool introspection --------------------------------------------------------------

static const char *const wk_states[] =
  {"free", "claiming", "live", "leaving", "reaping"};
static const char *const sub_states[] = {"free", "live", "reaping"};
static const char *const rs_states[] =
  {"free", "pending", "running", "ok", "err", "cancel", "died", "lost"};

static int dict_set_sll(PyObject *d, const char *key, long long v) {
  PyObject *o = PyLong_FromLongLong(v);
  if (o == NULL) return -1;
  int rc = PyDict_SetItemString(d, key, o);
  Py_DECREF(o);
  return rc;
}

static int dict_set_str(PyObject *d, const char *key, const char *s) {
  PyObject *o = PyUnicode_FromString(s);
  if (o == NULL) return -1;
  int rc = PyDict_SetItemString(d, key, o);
  Py_DECREF(o);
  return rc;
}

static PyObject *state_list(const uint8_t *states, uint32_t n,
                            const char *const *names, int nnames) {
  PyObject *out = PyList_New((Py_ssize_t) n);
  if (out == NULL) return NULL;
  for (uint32_t i = 0; i < n; i++) {
    int s = states[i];
    PyObject *o = PyUnicode_FromString(
      s >= 0 && s < nnames ? names[s] : "unknown");
    if (o == NULL) {
      Py_DECREF(out);
      return NULL;
    }
    PyList_SET_ITEM(out, (Py_ssize_t) i, o);
  }
  return out;
}

PyDoc_STRVAR(pool_info_doc,
"info() -> dict\n\n\
A read-only wire-state snapshot: registry states, parked-worker count,\n\
queued injection entries, and result-slot occupancy.");

static PyObject *Pool_info(MizuPool *self, PyObject *Py_UNUSED(args)) {
  mizu_pool *p = pool_get(self);
  if (p == NULL) return NULL;
  mizu_pool_info st = { .size = sizeof(mizu_pool_info) };
  if (mizu_pool_info_get(p, &st) != MIZU_OK) return pool_raise(p);
  PyObject *d = PyDict_New();
  if (d == NULL) return NULL;
  const char *role = st.role == MIZU_ROLE_CONTROLLER ? "controller" :
    st.role == MIZU_ROLE_WORKER ? "worker" : "submitter";
  PyObject *workers = NULL, *submitters = NULL, *tasks = NULL, *deque = NULL;
  const int nparked = __builtin_popcountll(st.parked_mask);
  uint64_t queued = 0;
  for (uint32_t j = 0; j < st.max_submitters; j++)
    queued += st.inj_queued[j];
  workers = state_list(st.worker_state, st.max_workers, wk_states, 5);
  submitters = state_list(st.sub_state, st.max_submitters, sub_states, 3);
  tasks = PyDict_New();
  deque = PyList_New((Py_ssize_t) st.max_workers);
  if (workers == NULL || submitters == NULL || tasks == NULL || deque == NULL)
    goto fail;
  {
    static const char *const tnames[] =
      {"pending", "running", "ok", "err", "cancel", "died", "lost"};
    for (int s = 0; s < 7; s++)
      if (dict_set(tasks, tnames[s],
                   (unsigned long long) st.tasks_by_state[s + MIZU_RS_PENDING]) < 0)
        goto fail;
    for (uint32_t i = 0; i < st.max_workers; i++) {
      PyObject *o = PyLong_FromLongLong((long long) st.deque_depth[i]);
      if (o == NULL) goto fail;
      PyList_SET_ITEM(deque, (Py_ssize_t) i, o);
    }
  }
  if (dict_set_str(d, "name", st.name) < 0 ||
      dict_set_str(d, "role", role) < 0 ||
      dict_set(d, "max_workers", st.max_workers) < 0 ||
      dict_set(d, "max_submitters", st.max_submitters) < 0 ||
      dict_set(d, "injection_cap", st.injection_cap) < 0 ||
      dict_set(d, "result_slots", st.result_slots) < 0 ||
      dict_set(d, "slot_size", st.slot_size) < 0 ||
      dict_set(d, "parked", (unsigned long long) nparked) < 0 ||
      dict_set(d, "injection", queued) < 0 ||
      dict_set(d, "shutdown", (unsigned long long) (st.shutdown != 0)) < 0 ||
      PyDict_SetItemString(d, "workers", workers) < 0 ||
      PyDict_SetItemString(d, "submitters", submitters) < 0 ||
      PyDict_SetItemString(d, "tasks", tasks) < 0 ||
      PyDict_SetItemString(d, "deque", deque) < 0)
    goto fail;
  Py_DECREF(workers);
  Py_DECREF(submitters);
  Py_DECREF(tasks);
  Py_DECREF(deque);
  return d;
fail:
  Py_XDECREF(workers);
  Py_XDECREF(submitters);
  Py_XDECREF(tasks);
  Py_XDECREF(deque);
  Py_DECREF(d);
  return NULL;
}

PyDoc_STRVAR(pool_dump_doc,
"dump() -> dict\n\n\
A read-only debugging snapshot of the whole pool region, one level deeper\n\
than info(): per-slot registry detail, every occupied result slot, and\n\
the handle-local machinery under `local`. States can move mid-fill.");

/* One worker row. brief is stats()'s projection: the counters plus the
   derived deque depth, without the dump's park and deque internals. */
static PyObject *dump_worker(const mizu_pool_dump *d, uint32_t i,
                             int brief) {
  const mizu_worker_stat *w = &d->workers[i];
  PyObject *r = PyDict_New();
  if (r == NULL) return NULL;
  int s = w->status, ps = w->park_state;
  const int64_t dep = w->deque_bottom - w->deque_top;
  if (dict_set(r, "slot", i) < 0 ||
      dict_set_str(r, "status",
                   s >= 0 && s < 5 ? wk_states[s] : "unknown") < 0 ||
      dict_set_sll(r, "pid", (long long) w->pid) < 0 ||
      (!brief &&
       (dict_set_str(r, "park_state",
                     ps >= 0 && ps < 4 ?
                     (const char *[]) {"running", "idle", "parked",
                                       "waking"}[ps] : "unknown") < 0 ||
        dict_set(r, "parked", (unsigned long long)
                 ((d->info.parked_mask >> i) & 1)) < 0 ||
        dict_set_sll(r, "top", (long long) w->deque_top) < 0 ||
        dict_set_sll(r, "bottom", (long long) w->deque_bottom) < 0 ||
        dict_set_sll(r, "in_flight", (long long) w->in_flight_rs) < 0)) ||
      dict_set(r, "tasks", (unsigned long long) w->tasks) < 0 ||
      dict_set(r, "steals", (unsigned long long) w->steals) < 0 ||
      dict_set(r, "injections", (unsigned long long) w->injections) < 0 ||
      dict_set(r, "parks", (unsigned long long) w->parks) < 0 ||
      dict_set(r, "helps", (unsigned long long) w->helps) < 0 ||
      (brief &&
       dict_set(r, "deque", (unsigned long long) (dep > 0 ? dep : 0)) < 0)) {
    Py_DECREF(r);
    return NULL;
  }
  return r;
}

static PyObject *dump_submitter(const mizu_pool_dump *d, uint32_t j,
                                int brief) {
  const mizu_sub_stat *s = &d->submitters[j];
  PyObject *r = PyDict_New();
  if (r == NULL) return NULL;
  int st = s->status;
  if (dict_set(r, "slot", j) < 0 ||
      dict_set_str(r, "status",
                   st >= 0 && st < 3 ? sub_states[st] : "unknown") < 0 ||
      dict_set_sll(r, "pid", (long long) s->pid) < 0 ||
      (!brief &&
       (dict_set(r, "rs_start", s->rs_start) < 0 ||
        dict_set(r, "rs_count", s->rs_count) < 0)) ||
      dict_set(r, "queued",
               (unsigned long long) (s->injected - s->claimed)) < 0 ||
      dict_set(r, "injected", (unsigned long long) s->injected) < 0 ||
      dict_set(r, "claimed", (unsigned long long) s->claimed) < 0 ||
      dict_set(r, "spills", (unsigned long long) s->spills) < 0 ||
      dict_set(r, "spill_reuse", (unsigned long long) s->spill_reuse) < 0 ||
      (!brief &&
       (dict_set(r, "ready", (unsigned long long) (s->ready != 0)) < 0 ||
        dict_set(r, "full_waiter",
                 (unsigned long long) (s->full_waiter != 0)) < 0))) {
    Py_DECREF(r);
    return NULL;
  }
  return r;
}

static PyObject *Pool_dump(MizuPool *self, PyObject *Py_UNUSED(args)) {
  mizu_pool *p = pool_get(self);
  if (p == NULL) return NULL;
  mizu_pool_dump d = { .size = sizeof(mizu_pool_dump) };
  if (mizu_pool_dump_get(p, &d) != MIZU_OK) return pool_raise(p);
  PyObject *out = PyDict_New();
  PyObject *workers = NULL, *submitters = NULL, *tasks = NULL, *local = NULL;
  if (out == NULL) return NULL;
  workers = PyList_New((Py_ssize_t) d.n_workers);
  submitters = PyList_New((Py_ssize_t) d.n_submitters);
  tasks = PyList_New(0);
  local = PyDict_New();
  if (workers == NULL || submitters == NULL || tasks == NULL || local == NULL)
    goto fail;
  for (uint32_t i = 0; i < d.n_workers; i++) {
    PyObject *r = dump_worker(&d, i, 0);
    if (r == NULL) goto fail;
    PyList_SET_ITEM(workers, (Py_ssize_t) i, r);
  }
  for (uint32_t j = 0; j < d.n_submitters; j++) {
    PyObject *r = dump_submitter(&d, j, 0);
    if (r == NULL) goto fail;
    PyList_SET_ITEM(submitters, (Py_ssize_t) j, r);
  }
  {
    /* every non-FREE result slot, paged in one call (result_slots rows is
       always enough) */
    uint32_t cap = d.info.result_slots;
    mizu_rs_row *rows = PyMem_Malloc((size_t) (cap != 0 ? cap : 1) *
                                    sizeof(mizu_rs_row));
    if (rows == NULL) {
      PyErr_NoMemory();
      goto fail;
    }
    uint32_t n = 0;
    mizu_status st = mizu_pool_tasks_get(p, rows, cap, &n);
    if (st != MIZU_OK) {
      PyMem_Free(rows);
      pool_raise(p);
      goto fail_no_raise;
    }
    for (uint32_t m = 0; m < n; m++) {
      PyObject *r = PyDict_New();
      int s = rows[m].status;
      int ok = r != NULL &&
               dict_set(r, "slot", rows[m].slot) == 0 &&
               dict_set_str(r, "status",
                            s >= 0 && s < 8 ? rs_states[s] : "unknown") == 0 &&
               dict_set(r, "sequence",
                        (unsigned long long) rows[m].sequence) == 0 &&
               dict_set_sll(r, "worker", (long long) rows[m].worker_slot) == 0 &&
               dict_set_sll(r, "waiter", (long long) rows[m].waiter_slot) == 0 &&
               PyList_Append(tasks, r) == 0;
      Py_XDECREF(r);
      if (!ok) {
        PyMem_Free(rows);
        goto fail;
      }
    }
    PyMem_Free(rows);
  }
  if (dict_set(local, "fl_entries", (unsigned long long) d.fl_entries) < 0 ||
      dict_set(local, "fl_bytes", (unsigned long long) d.fl_bytes) < 0 ||
      dict_set(local, "fl_hits", (unsigned long long) d.fl_hits) < 0 ||
      dict_set(local, "open_hits", (unsigned long long) d.open_hits) < 0 ||
      dict_set(local, "open_misses", (unsigned long long) d.open_misses) < 0 ||
      dict_set(local, "collect_parks",
               (unsigned long long) d.collect_parks) < 0 ||
      dict_set(local, "notify_sends",
               (unsigned long long) d.notify_sends) < 0 ||
      dict_set_str(out, "name", d.info.name) < 0 ||
      dict_set(out, "shutdown",
               (unsigned long long) (d.info.shutdown != 0)) < 0 ||
      dict_set(out, "help", (unsigned long long) (d.help_wanted != 0)) < 0 ||
      PyDict_SetItemString(out, "workers", workers) < 0 ||
      PyDict_SetItemString(out, "submitters", submitters) < 0 ||
      PyDict_SetItemString(out, "tasks", tasks) < 0 ||
      PyDict_SetItemString(out, "local", local) < 0)
    goto fail;
  Py_DECREF(workers);
  Py_DECREF(submitters);
  Py_DECREF(tasks);
  Py_DECREF(local);
  return out;
fail:
fail_no_raise:
  Py_XDECREF(workers);
  Py_XDECREF(submitters);
  Py_XDECREF(tasks);
  Py_XDECREF(local);
  Py_DECREF(out);
  return NULL;
}

PyDoc_STRVAR(pool_stats_doc,
"stats() -> dict\n\n\
Cumulative per-worker and per-submitter counters since each participant\n\
joined: tasks, steals, injections, parks, helps, and deque depth\n\
(workers); injected, claimed, spills, spill_reuse, and queued\n\
(submitters). Read-only; states can move mid-fill.");

static PyObject *Pool_stats(MizuPool *self, PyObject *Py_UNUSED(args)) {
  mizu_pool *p = pool_get(self);
  if (p == NULL) return NULL;
  mizu_pool_dump d = { .size = sizeof(mizu_pool_dump) };
  if (mizu_pool_dump_get(p, &d) != MIZU_OK) return pool_raise(p);
  PyObject *out = PyDict_New();
  PyObject *workers = NULL, *submitters = NULL;
  if (out == NULL) return NULL;
  workers = PyList_New((Py_ssize_t) d.n_workers);
  submitters = PyList_New((Py_ssize_t) d.n_submitters);
  if (workers == NULL || submitters == NULL) goto fail;
  for (uint32_t i = 0; i < d.n_workers; i++) {
    PyObject *r = dump_worker(&d, i, 1);
    if (r == NULL) goto fail;
    PyList_SET_ITEM(workers, (Py_ssize_t) i, r);
  }
  for (uint32_t j = 0; j < d.n_submitters; j++) {
    PyObject *r = dump_submitter(&d, j, 1);
    if (r == NULL) goto fail;
    PyList_SET_ITEM(submitters, (Py_ssize_t) j, r);
  }
  if (PyDict_SetItemString(out, "workers", workers) < 0 ||
      PyDict_SetItemString(out, "submitters", submitters) < 0)
    goto fail;
  Py_DECREF(workers);
  Py_DECREF(submitters);
  return out;
fail:
  Py_XDECREF(workers);
  Py_XDECREF(submitters);
  Py_DECREF(out);
  return NULL;
}

PyDoc_STRVAR(pool_set_trace_doc,
"set_trace(fn) -> None\n\n\
Register a per-handle task-lifecycle hook called as fn(event, id) at each\n\
event this process observes: 'submit' on the submitting thread; 'start',\n\
'done', 'error', 'drop', 'rehome' on worker handles. id is\n\
'<submitter slot>:<counter>'. None removes the hook.");

static PyObject *Pool_set_trace(MizuPool *self, PyObject *fn) {
  mizu_pool *p = pool_get(self);
  if (p == NULL) return NULL;
  if (fn == Py_None) {
    mizu_pool_set_trace(p, NULL, NULL);
    Py_CLEAR(self->trace_fn);
    Py_RETURN_NONE;
  }
  if (!PyCallable_Check(fn)) {
    PyErr_SetString(PyExc_TypeError, "pymizu: expected a callable or None");
    return NULL;
  }
  Py_INCREF(fn);
  Py_XSETREF(self->trace_fn, fn);
  if (mizu_pool_set_trace(p, pool_trace_cb, self) != MIZU_OK) {
    mizu_pool_set_trace(p, NULL, NULL);
    Py_CLEAR(self->trace_fn);
    return pool_raise(p);
  }
  Py_RETURN_NONE;
}

static PyObject *Pool_token_get(MizuPool *self, void *Py_UNUSED(closure)) {
  mizu_pool *p = pool_get(self);
  if (p == NULL) return NULL;
  char buf[64];
  if (mizu_pool_token(p, buf, sizeof(buf)) != MIZU_OK)
    return pool_raise(p);
  return PyUnicode_FromString(buf);
}

static PyObject *Pool_repr(MizuPool *self) {
  if (self->core == NULL)
    return PyUnicode_FromString("<pymizu.Pool (closed)>");
  char buf[64];
  if (mizu_pool_token(self->core, buf, sizeof(buf)) != MIZU_OK)
    buf[0] = '\0';
  const char *role = self->role == MIZU_ROLE_CONTROLLER ? "controller" :
    self->role == MIZU_ROLE_WORKER ? "worker" : "submitter";
  return PyUnicode_FromFormat("<pymizu.Pool %s (%s)>", buf, role);
}

static int Pool_traverse(MizuPool *self, visitproc visit, void *arg) {
  Py_VISIT(self->trace_fn);
  Py_VISIT(self->aio_state);
  for (Py_ssize_t i = 0; i < self->n_waiters; i++) {
    Py_VISIT(self->waiters[i].task);
    Py_VISIT(self->waiters[i].future);
  }
  return 0;
}

static int Pool_clear(MizuPool *self) {
  Py_CLEAR(self->trace_fn);
  Py_CLEAR(self->aio_state);
  waiters_clear(self);   /* a future callback closing over the pool must
                            not pin it (the trace_fn discipline) */
  return 0;
}

static void Pool_dealloc(MizuPool *self) {
  PyObject_GC_UnTrack(self);
  int own = self->self_pid == mizu_self_pid();
  if (own && notify_cb_active != NULL && self->notify != NULL &&
      self->notify == notify_cb_active &&
      deferred_teardown(&self->notify, &self->vcache, self->core, 1))
    self->core = NULL;
  notify_teardown(&self->notify, own);
  /* a controller destroy broadcasts shutdown (no wait); a participant
     releases its slot; a forked child's copy abandons instead — only its
     own mapping and heap release, the parent's pool untouched */
  if (self->core != NULL) {
    if (own)
      mizu_pool_destroy(self->core);
    else
      mizu_pool_abandon(self->core);
  }
  view_cache_free(self->vcache);
  waiters_clear(self);
  PyMem_Free(self->waiters);
  Py_XDECREF(self->trace_fn);
  Py_XDECREF(self->aio_state);
  MizuPoolType.tp_free((PyObject *) self);
}

// Pool map support (the Pool.map veneers) -----------------------------------

PyDoc_STRVAR(pool_map_caps_doc,
"_map_caps() -> (live_workers, free_result_slots, injection_cap, \\\n\
inline_entry_budget)\n\n\
A map's batch-sizing inputs in one read pass. A worker's first nested map\n\
claims its submitter slot here, exactly as a first nested submit does.");

static PyObject *Pool_map_caps(MizuPool *self, PyObject *Py_UNUSED(args)) {
  mizu_pool *p = pool_get_running(self);
  if (p == NULL) return NULL;
  uint32_t live, free_rs, inj_cap, inline_entry;
  if (mizu_pool_map_caps(p, &free_rs, &inj_cap, &inline_entry, &live) != 0)
    return pool_raise(p);
  return Py_BuildValue("(IIII)", live, free_rs, inj_cap, inline_entry);
}

static void pool_sig_capsule_free(PyObject *caps) {
  void *p = PyCapsule_GetPointer(caps, MIZU_PY_SIG_CAPSULE);
  if (p == NULL) {
    PyErr_Clear();   /* NULL payload tolerated */
    return;
  }
  free(p);
}

PyDoc_STRVAR(pool_signals_doc,
"_signals() -> capsule\n\n\
The opaque pool-signal trio a map runner loads once per batch transition\n\
(the help_wanted doorbell, the shared shutdown word, the owner-dead\n\
flag). Worker-local only: the capsule wraps raw addresses, valid only in\n\
the process that created it — a runner calls this on its own attached\n\
pool handle, never on one received from a submitter.");

static PyObject *Pool_signals(MizuPool *self, PyObject *Py_UNUSED(args)) {
  mizu_pool *p = pool_get(self);
  if (p == NULL) return NULL;
  mizu_pool_sig *s = mizu_pool_signals(p);
  if (s == NULL) return PyErr_NoMemory();
  return PyCapsule_New(s, MIZU_PY_SIG_CAPSULE, pool_sig_capsule_free);
}

PyDoc_STRVAR(pool_help_once_doc,
"_help_once() -> bool\n\n\
One doorbell help beat at a runner's batch boundary: claims one foreign\n\
injection task (a runner-flagged one is re-homed onto this worker's own\n\
deque, not executed). True when it claimed. The worker keeps holding the\n\
GIL around the call: a claimed task's Python callable needs it.");

static PyObject *Pool_help_once(MizuPool *self, PyObject *Py_UNUSED(args)) {
  mizu_pool *p = pool_get(self);
  if (p == NULL) return NULL;
  int rc = mizu_pool_help_once(p);
  if (rc < 0) return pool_raise(p);
  return PyBool_FromLong(rc);
}

PyDoc_STRVAR(pool_submit_runner_doc,
"_submit_runner(payload, timeout=None) -> _Task\n\n\
A map runner's submit: submit plus the MIZU_ENTRY_RUNNER wire flag, so a\n\
doorbell help beat re-homes it onto the helper's own deque instead of\n\
executing a join ticket nested. Same error taxonomy as submit().");

static PyObject *Pool_submit_runner(MizuPool *self, PyObject *const *args,
                                    Py_ssize_t nargs, PyObject *kwnames) {
  return pool_submit_impl(self, args, nargs, kwnames, MIZU_ENTRY_RUNNER);
}

PyDoc_STRVAR(pool_notify_arm_doc,
"_notify_arm(loop, drain_cb) -> None\n\n\
The asyncio bridge: register the notify watch (first arm) and arm the\n\
submitter's notify word; drain_cb is scheduled on `loop` per wake (loop\n\
None calls it directly on the listener thread). The per-task NOTIFY\n\
announce is _task_notify's; announce before arming, then re-check.");

PyDoc_STRVAR(pool_notify_rearm_doc,
"_notify_rearm() -> None\n\n\
Re-set the submitter's notify word (idempotent, cheap) — the drain's\n\
per-pass re-arm: a publish racing it clears the word and signals, riding\n\
the next wake.");

PyDoc_STRVAR(pool_notify_disarm_doc,
"_notify_disarm() -> None\n\n\
Clear the submitter's notify word and drop the loop/drain refs; the watch\n\
stays registered for a later re-arm. No-op when never armed or closed.");

static PyObject *Pool_notify_arm(MizuPool *self, PyObject *args) {
  PyObject *loop, *cb;
  if (!PyArg_ParseTuple(args, "OO:_notify_arm", &loop, &cb))
    return NULL;
  if (notify_drain_check(cb) < 0) return NULL;
  mizu_pool *p = pool_get_running(self);
  if (p == NULL) return NULL;
  MizuNotify *rec = self->notify;
  if (rec == NULL) {
    rec = notify_alloc(&self->notify, p, 1);
    if (rec == NULL) return PyErr_NoMemory();
  }
  if (!rec->watching) {
    if (mizu_pool_notify_watch(p, notify_cb, rec) != MIZU_OK)
      return pool_raise(p);
    rec->watching = 1;
  }
  if (mizu_pool_notify_arm(p, 1) != MIZU_OK) return pool_raise(p);
  notify_store(rec, loop, cb);
  Py_RETURN_NONE;
}

static PyObject *Pool_notify_rearm(MizuPool *self,
                                   PyObject *Py_UNUSED(args)) {
  mizu_pool *p = pool_get(self);
  if (p == NULL) return NULL;
  if (mizu_pool_notify_arm(p, 1) != MIZU_OK) return pool_raise(p);
  Py_RETURN_NONE;
}

static PyObject *Pool_notify_disarm(MizuPool *self,
                                    PyObject *Py_UNUSED(args)) {
  notify_disarm(self->core, self->notify, 1);
  Py_RETURN_NONE;
}

PyDoc_STRVAR(pool_task_notify_doc,
"_task_notify(tasks, on) -> None\n\n\
The per-slot NOTIFY announce (on true) or withdraw (on false) for this\n\
submitter's tasks. Announce before arming the submitter word, then\n\
re-check the tasks' terminal states; withdrawing restores the plain\n\
announce on slots still holding it.");

static PyObject *Pool_task_notify(MizuPool *self, PyObject *args) {
  PyObject *seq;
  int on;
  if (!PyArg_ParseTuple(args, "Oi:_task_notify", &seq, &on))
    return NULL;
  MizuTaskArray tasks;
  MizuPool *pool = tasks_get(self, seq, &tasks, 0);
  if (pool == NULL) return NULL;
  mizu_status st =
    mizu_pool_task_notify(self->core, tasks.ts, tasks.n, on != 0);
  tasks_dispose(&tasks);
  if (st != MIZU_OK) return pool_raise(self->core);
  Py_RETURN_NONE;
}

PyDoc_STRVAR(pool_tasks_enroll_doc,
"_tasks_enroll(tasks, any=False, settle_cancelled=False) -> bool\n\n\
The asyncio enrollment (pymizu._aio), fused: flag every task's\n\
async-consumer marker and announce NOTIFY on its slot, all-or-nothing —\n\
a task with a pending async consumer raises with nothing flagged or\n\
announced. After the announce fence, return whether any (any=true) or all\n\
tasks are terminal, reusing the enrollment's task array without allocating.\n\
With settle_cancelled, a set holding an already cancelled task returns True\n\
with nothing flagged or announced: the settle collect reports it.");

static PyObject *Pool_tasks_enroll(MizuPool *self, PyObject *const *args,
                                   Py_ssize_t nargs) {
  if (nargs < 1 || nargs > 3) {
    PyErr_Format(PyExc_TypeError,
                 "_tasks_enroll() takes 1 to 3 arguments (%zd given)", nargs);
    return NULL;
  }
  int any = 0, settle_cancelled = 0;
  if (nargs >= 2) {
    any = PyObject_IsTrue(args[1]);
    if (any < 0) return NULL;
  }
  if (nargs == 3) {
    settle_cancelled = PyObject_IsTrue(args[2]);
    if (settle_cancelled < 0) return NULL;
  }
  PyObject *seq =
    PySequence_Fast(args[0], "pymizu: expected a task sequence");
  if (seq == NULL) return NULL;
  MizuTaskArray tasks;
  MizuPool *pool = tasks_get(self, seq, &tasks, 1);
  if (pool == NULL) {
    Py_DECREF(seq);
    return NULL;
  }
  if (settle_cancelled && tasks.cancelled < tasks.n) {
    tasks_dispose(&tasks);
    Py_DECREF(seq);
    Py_RETURN_TRUE;
  }
  PyObject **items = PySequence_Fast_ITEMS(seq);
  for (size_t i = 0; i < tasks.n; i++)
    ((MizuTask *) items[i])->async_pending = 1;
  mizu_status st = mizu_pool_task_notify(self->core, tasks.ts, tasks.n, 1);
  if (st != MIZU_OK) {
    for (size_t i = 0; i < tasks.n; i++)
      ((MizuTask *) items[i])->async_pending = 0;
    tasks_dispose(&tasks);
    Py_DECREF(seq);
    return pool_raise(self->core);
  }
  int ready = any == 0;
  for (size_t i = 0; i < tasks.n; i++) {
    const int tst = mizu_pool_task_state(self->core, &tasks.ts[i]);
    const int terminal = tst != MIZU_RS_PENDING && tst != MIZU_RS_RUNNING;
    ready = any ? ready || terminal : ready && terminal;
  }
  tasks_dispose(&tasks);
  Py_DECREF(seq);
  return PyBool_FromLong(ready);
}

PyDoc_STRVAR(pool_tasks_release_doc,
"_tasks_release(tasks) -> None\n\n\
The enrollment unwind: clear every task's async-consumer flag, then\n\
best-effort withdraw this submitter's announces — a consumed announce is\n\
already gone, a destroyed pool has nothing to withdraw from. The flags\n\
are cleared unconditionally; only a non-task sequence raises.");

static PyObject *Pool_tasks_release(MizuPool *self, PyObject *arg) {
  PyObject *seq = PySequence_Fast(arg, "pymizu: expected a task sequence");
  if (seq == NULL) return NULL;
  Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
  PyObject **items = PySequence_Fast_ITEMS(seq);
  for (Py_ssize_t i = 0; i < n; i++) {
    if (Py_TYPE(items[i]) != &MizuTaskType) {
      Py_DECREF(seq);
      PyErr_SetString(PyExc_TypeError, "pymizu: not a task handle");
      return NULL;
    }
    ((MizuTask *) items[i])->async_pending = 0;
  }
  MizuTaskArray tasks;
  MizuPool *pool = tasks_get(NULL, seq, &tasks, 0);
  if (pool == NULL) {
    PyErr_Clear();  /* closed/destroyed handle: nothing to withdraw from */
    Py_DECREF(seq);
    Py_RETURN_NONE;
  }
  if (pool == self)
    mizu_pool_task_notify(self->core, tasks.ts, tasks.n, 0);
  tasks_dispose(&tasks);
  Py_DECREF(seq);
  Py_RETURN_NONE;
}

PyDoc_STRVAR(pool_tasks_terminal_doc,
"_tasks_terminal(tasks) -> list of bool\n\n\
The per-wake terminal scan (atomic loads only, one call for the whole\n\
armed set): True per task whose result slot is no longer pending.");

/* The per-wake terminal scan's one walk (atomic loads only, one call for
   the whole armed set): as_set 0 the bool list per task, 1 the set of the
   terminal ones (the drain resolves only what turned terminal, so it
   never builds the full bool list). */
static PyObject *tasks_terminal_impl(MizuPool *self, PyObject *arg,
                                     int as_set) {
  /* the set form's items ride the caller's own fast sequence */
  PyObject *seq = as_set ?
    PySequence_Fast(arg, "pymizu: expected a task sequence") : NULL;
  if (as_set && seq == NULL) return NULL;
  MizuTaskArray tasks;
  MizuPool *pool = tasks_get(self, as_set ? seq : arg, &tasks, 0);
  if (pool == NULL) {
    Py_XDECREF(seq);
    return NULL;
  }
  mizu_pool *p = pool_get(self);
  if (p == NULL) {
    tasks_dispose(&tasks);
    Py_XDECREF(seq);
    return NULL;
  }
  PyObject *out =
    as_set ? PySet_New(NULL) : PyList_New((Py_ssize_t) tasks.n);
  if (out == NULL) {
    tasks_dispose(&tasks);
    Py_XDECREF(seq);
    return NULL;
  }
  for (size_t i = 0; i < tasks.n; i++) {
    const int tst = mizu_pool_task_state(p, &tasks.ts[i]);
    const int terminal = tst != MIZU_RS_PENDING && tst != MIZU_RS_RUNNING;
    if (as_set) {
      if (terminal &&
          PySet_Add(out, PySequence_Fast_GET_ITEM(seq, (Py_ssize_t) i)) < 0)
        goto fail;
    } else {
      PyObject *b = PyBool_FromLong(terminal);
      if (b == NULL) goto fail;
      PyList_SET_ITEM(out, (Py_ssize_t) i, b);
    }
  }
  tasks_dispose(&tasks);
  Py_XDECREF(seq);
  return out;
fail:
  tasks_dispose(&tasks);
  Py_XDECREF(seq);
  Py_DECREF(out);
  return NULL;
}

static PyObject *Pool_tasks_terminal(MizuPool *self, PyObject *arg) {
  return tasks_terminal_impl(self, arg, 0);
}

PyDoc_STRVAR(pool_tasks_terminal_set_doc,
"_tasks_terminal_set(tasks) -> set\n\n\
The per-wake scan's subset form: the enrolled tasks whose result slot\n\
is no longer pending, as a set for O(1) membership. The drain resolves\n\
only what turned terminal, so it never builds the full bool list.");

static PyObject *Pool_tasks_terminal_set(MizuPool *self, PyObject *arg) {
  return tasks_terminal_impl(self, arg, 1);
}

static PyObject *Pool_aio_get(MizuPool *self, void *Py_UNUSED(closure)) {
  return aio_get(self->aio_state);
}

static int Pool_aio_set(MizuPool *self, PyObject *v,
                        void *Py_UNUSED(closure)) {
  return aio_set(&self->aio_state, v);
}

static PyMethodDef Pool_methods[] = {
  {"submit", (PyCFunction)(void (*)(void)) Pool_submit,
   METH_FASTCALL | METH_KEYWORDS, pool_submit_doc},
  {"submit_batch", (PyCFunction)(void (*)(void)) Pool_submit_batch,
   METH_FASTCALL | METH_KEYWORDS, pool_submit_batch_doc},
  {"_worker_ident", (PyCFunction) Pool_worker_ident, METH_NOARGS,
   pool_worker_ident_doc},
  {"collect_any", (PyCFunction)(void (*)(void)) Pool_collect_any,
   METH_FASTCALL | METH_KEYWORDS, pool_collect_any_doc},
  {"collect_all", (PyCFunction)(void (*)(void)) Pool_collect_all,
   METH_FASTCALL | METH_KEYWORDS, pool_collect_all_doc},
  {"ready_wait", (PyCFunction)(void (*)(void)) Pool_ready_wait,
   METH_FASTCALL | METH_KEYWORDS, pool_ready_wait_doc},
  {"retire", (PyCFunction) Pool_retire, METH_O, pool_retire_doc},
  {"stop", (PyCFunction)(void (*)(void)) Pool_stop,
   METH_FASTCALL | METH_KEYWORDS, pool_stop_doc},
  {"destroy", (PyCFunction) Pool_destroy, METH_NOARGS, pool_destroy_doc},
  {"run", (PyCFunction) Pool_run, METH_NOARGS, pool_run_doc},
  {"leave", (PyCFunction) Pool_leave, METH_NOARGS, pool_leave_doc},
  {"lame_duck", (PyCFunction) Pool_lame_duck, METH_NOARGS, pool_lame_duck_doc},
  {"info", (PyCFunction) Pool_info, METH_NOARGS, pool_info_doc},
  {"dump", (PyCFunction) Pool_dump, METH_NOARGS, pool_dump_doc},
  {"stats", (PyCFunction) Pool_stats, METH_NOARGS, pool_stats_doc},
  {"set_trace", (PyCFunction) Pool_set_trace, METH_O, pool_set_trace_doc},
  {"_map_caps", (PyCFunction) Pool_map_caps, METH_NOARGS, pool_map_caps_doc},
  {"_signals", (PyCFunction) Pool_signals, METH_NOARGS, pool_signals_doc},
  {"_help_once", (PyCFunction) Pool_help_once, METH_NOARGS,
   pool_help_once_doc},
  {"_submit_runner", (PyCFunction)(void (*)(void)) Pool_submit_runner,
   METH_FASTCALL | METH_KEYWORDS, pool_submit_runner_doc},
  {"_exec_fail", (PyCFunction) Pool_exec_fail, METH_O, pool_exec_fail_doc},
  {"_notify_arm", (PyCFunction) Pool_notify_arm, METH_VARARGS,
   pool_notify_arm_doc},
  {"_notify_rearm", (PyCFunction) Pool_notify_rearm, METH_NOARGS,
   pool_notify_rearm_doc},
  {"_notify_disarm", (PyCFunction) Pool_notify_disarm, METH_NOARGS,
   pool_notify_disarm_doc},
  {"_task_notify", (PyCFunction) Pool_task_notify, METH_VARARGS,
   pool_task_notify_doc},
  {"_tasks_enroll", (PyCFunction)(void (*)(void)) Pool_tasks_enroll,
   METH_FASTCALL, pool_tasks_enroll_doc},
  {"_tasks_release", (PyCFunction) Pool_tasks_release, METH_O,
   pool_tasks_release_doc},
  {"_tasks_terminal_set", (PyCFunction) Pool_tasks_terminal_set, METH_O,
   pool_tasks_terminal_set_doc},
  {"_tasks_terminal", (PyCFunction) Pool_tasks_terminal, METH_O,
   pool_tasks_terminal_doc},
  {"_pump_singles", (PyCFunction) Pool_pump_singles, METH_O,
   pool_pump_singles_doc},
  {"_singles_add", (PyCFunction) Pool_singles_add, METH_VARARGS,
   pool_singles_add_doc},
  {"_singles_remove", (PyCFunction) Pool_singles_remove, METH_O,
   pool_singles_remove_doc},
  {"_singles_fail", (PyCFunction) Pool_singles_fail, METH_O,
   pool_singles_fail_doc},
  {"_exec_submit", (PyCFunction)(void (*)(void)) Pool_exec_submit,
   METH_FASTCALL | METH_KEYWORDS, pool_exec_submit_doc},
  {"_tasks_collect_terminal", (PyCFunction) Pool_tasks_collect_terminal,
   METH_O, pool_tasks_collect_terminal_doc},
  {NULL, NULL, 0, NULL}
};

static PyGetSetDef Pool_getset[] = {
  {"token", (getter) Pool_token_get, NULL,
   "The join token (\"<pid hex>_<counter hex>\") for worker/submitter attach.",
   NULL},
  {"_aio", (getter) Pool_aio_get, (setter) Pool_aio_set,
   "The Python async state slot (pymizu._aio's per-handle registry).", NULL},
  {NULL, NULL, NULL, NULL, NULL}
};

static PyTypeObject MizuPoolType = {
  PyVarObject_HEAD_INIT(NULL, 0)
  .tp_name = "_pymizu._Pool",
  .tp_basicsize = sizeof(MizuPool),
  .tp_repr = (reprfunc) Pool_repr,
  .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
  .tp_doc = "A pool handle (process-private; does not survive fork()). "
            "Construct through pymizu.Pool.create() / Pool.attach().",
  .tp_methods = Pool_methods,
  .tp_getset = Pool_getset,
  .tp_dealloc = (destructor) Pool_dealloc,
  .tp_traverse = (traverseproc) Pool_traverse,
  .tp_clear = (inquiry) Pool_clear,
};

// Task verbs ---------------------------------------------------------------------

PyDoc_STRVAR(task_collect_doc,
"collect(timeout=None) -> value | sentinel\n\n\
Wait up to `timeout` seconds (None indefinitely, 0 polls once) for the\n\
task to finish and return its result. A task error re-raises as\n\
pymizu.TaskError (carrying remote_type and detail), a cancellation as\n\
pymizu.CancelledError, a dead worker as pymizu.WorkerDiedError, and a\n\
lost result as pymizu.TaskLostError. Returns pymizu.TIMEOUT on expiry.\n\
A task is collected exactly once.");

static PyObject *Task_collect(MizuTask *self, PyObject *const *args,
                              Py_ssize_t nargs, PyObject *kwnames) {
  PyObject *kw[1] = {mizu_py_str_timeout};
  PyObject *slots[1];
  if (!fast_kw_parse(args, nargs, kwnames, "collect", kw, 0, 1, slots))
    return NULL;
  PyObject *tmo = slots[0] != NULL ? slots[0] : Py_None;
  MizuPool *pool;
  mizu_task t = task_get(self, &pool);
  if (pool == NULL) return NULL;
  if (self->async_pending) {
    PyErr_SetString(MizuError,
                    "pymizu: task has a pending async consumer — one "
                    "consumer per result");
    return NULL;
  }
  double ms;
  if (timeout_ms_of(tmo, &ms) < 0) return NULL;
  if (task_cancelled(self)) return raise_cancelled(0, 0);
  /* the executor's drain settles with collect(0) alongside an outside
     blocking collect by design: polls stay unguarded */
  const int parks = ms != 0;
  if (parks && role_enter(&pool->waiter_active, pool_waiter_msg))
    return NULL;
  void *v = NULL;
  mizu_status st = MIZU_OK;
  int err = 0;
  mizu_pool *p = pool->core;
  /* An indefinite wait slices into bounded core calls: a Pool_destroy on
     another thread nulls pool->core between slices, breaking the wait out
     so the deferred teardown (and its shutdown broadcast) runs promptly.
     pool_call_done may run the teardown, freeing p — after it, only st
     and pool may be consulted. */
  double slice = ms < 0 ? MIZU_PY_WAIT_SLICE_MS : ms;
  for (;;) {
    POOL_CALL(pool, p, st, mizu_pool_collect(p, &t, &v, slice), err);
    if (err) break;
    if (st != MIZU_TIMEOUT || ms >= 0 || pool->core == NULL) break;
  }
  if (parks) role_leave(&pool->waiter_active);
  if (err) return NULL;
  if (st == MIZU_TIMEOUT) {
    if (ms < 0) {
      pool_get(pool);
      return NULL;
    }
    Py_INCREF(SentTimeout);
    return SentTimeout;
  }
  return caught_or_value((PyObject *) v, 0, 0);
}

PyDoc_STRVAR(task_cancel_doc,
"cancel() -> bool\n\n\
Advisory only, and never interrupts: a queued task is skipped, and a\n\
running one completes with its result dropped. Returns True when this\n\
call cancelled the task, False in every other case. A cancelled task\n\
raises pymizu.CancelledError from collect() from then on, and\n\
collect_any() / collect_all() report it at once with its `index`.");

static PyObject *Task_cancel(MizuTask *self, PyObject *Py_UNUSED(args)) {
  MizuPool *pool = (MizuPool *) self->pool;
  int cancelled = 0;
  /* a stop in flight owns every slot (its cancel sweep): the released
     pool's answer, without touching the mapping it is releasing */
  if (self->word != 0 && pool->core != NULL && !pool->stopping &&
      pool->self_pid == mizu_self_pid()) {
    mizu_task t = { self->word };
    cancelled = mizu_pool_cancel(pool->core, &t);
  }
  if (cancelled) self->cancelled = 1;
  return PyBool_FromLong(cancelled);
}

static PyObject *Task_state_get(MizuTask *self, void *Py_UNUSED(closure)) {
  MizuPool *pool = (MizuPool *) self->pool;
  const char *state = "dropped";
  if (self->word != 0 && pool->core != NULL && task_cancelled(self)) {
    state = "cancel";
  } else if (self->word != 0 && pool->core != NULL && pool->stopping) {
    state = "collected";   /* the released pool's answer (FREE), as after */
  } else if (self->word != 0 && pool->core != NULL &&
             pool->self_pid == mizu_self_pid()) {
    mizu_task t = { self->word };
    switch (mizu_pool_task_state(pool->core, &t)) {
    case MIZU_RS_PENDING: state = "pending"; break;
    case MIZU_RS_RUNNING: state = "running"; break;
    case MIZU_RS_OK:      state = "ok"; break;
    case MIZU_RS_ERR:     state = "err"; break;
    case MIZU_RS_CANCEL:  state = "cancel"; break;
    case MIZU_RS_DIED:    state = "died"; break;
    case MIZU_RS_LOST:    state = "lost"; break;
    default:             state = "collected"; break;   /* FREE / stale */
    }
  }
  return PyUnicode_FromString(state);
}

static PyObject *Task_pool_get(MizuTask *self, void *Py_UNUSED(closure)) {
  Py_INCREF(self->pool);
  return self->pool;
}

static PyObject *Task_repr(MizuTask *self) {
  return PyUnicode_FromFormat("<pymizu.Task seq=%llu slot=%u>",
                              (unsigned long long) (self->word & ((1ULL << 40) - 1)),
                              (unsigned int) (self->word >> 40));
}

static int Task_traverse(MizuTask *self, visitproc visit, void *arg) {
  Py_VISIT(self->pool);
  return 0;
}

static void Task_dealloc(MizuTask *self) {
  PyObject_GC_UnTrack(self);
  MizuPool *pool = (MizuPool *) self->pool;
  /* the finalizer release for a handle that was never collected: cancels a
     pending task, frees a terminal one — advisory and total, so safe for a
     stale handle, a released pool, or a forked child (guarded) alike */
  if (self->word != 0 && pool->core != NULL && !pool->stopping &&
      pool->self_pid == mizu_self_pid()) {
    mizu_task t = { self->word };
    mizu_pool_task_release(pool->core, &t);
  }
  Py_DECREF(self->pool);
  MizuTaskType.tp_free((PyObject *) self);
}

// The asyncio bridge (pymizu._aio is the drain half) ----------------------

/* pymizu._aio's named entry, imported lazily on the first async call so
   `import pymizu` never pays for asyncio; the attr resolve cached per
   entry point (callers hold the GIL). */
static PyObject *aio_func(const char *name) {
  static PyObject *aio_mod;
  static struct { const char *name; PyObject *fn; } cache[8];
  static size_t ncache;
  for (size_t i = 0; i < ncache; i++)
    if (strcmp(cache[i].name, name) == 0) return Py_NewRef(cache[i].fn);
  if (aio_mod == NULL) {
    aio_mod = PyImport_ImportModule("pymizu._aio");
    if (aio_mod == NULL) return NULL;
  }
  PyObject *fn = PyObject_GetAttrString(aio_mod, name);
  if (fn == NULL || ncache == sizeof(cache) / sizeof(cache[0])) return fn;
  cache[ncache].name = name;
  cache[ncache].fn = fn;
  ncache++;
  return Py_NewRef(fn);
}

PyDoc_STRVAR(task_collect_async_doc,
"collect_async() -> asyncio.Future\n\n\
The event-driven collect: an asyncio.Future that resolves with the\n\
task's result (or raises the error collect() raises) when the result\n\
arrives, without blocking or polling. Cancelling the Future detaches the\n\
waiter, so a later blocking collect() works again, and never cancels the\n\
task (only cancel() does).");

static PyObject *Task_collect_async(MizuTask *self,
                                    PyObject *Py_UNUSED(args)) {
  if (aio_cache_init() < 0) return NULL;
  /* the running-loop guard, as _aio's engine: collect_async outside a
     loop raises before any enrollment */
  PyObject *loop = PyObject_CallNoArgs(aio_running_loop_fn);
  if (loop == NULL) return NULL;
  Py_DECREF(loop);
  MizuPool *pool;
  mizu_task t = task_get(self, &pool);
  if (pool == NULL) return NULL;
  if (self->async_pending) {
    PyErr_SetString(MizuError,
                    "pymizu: task has a pending async consumer — one "
                    "consumer per result");
    return NULL;
  }
  if (task_cancelled(self)) {
    PyObject *box = caught_cancelled();
    PyObject *fut = box != NULL ? PyObject_CallNoArgs(aio_waiter_type) : NULL;
    if (fut == NULL) {
      Py_XDECREF(box);
      return NULL;
    }
    if (aio_settle(fut, box) < 0) {
      Py_DECREF(fut);
      return NULL;
    }
    return fut;
  }
  mizu_pool *p = pool_get(pool);
  if (p == NULL) return NULL;
  /* the R enroll's order: flag, announce, probe — and only a pending task
     arms (the Python half registers and re-checks the one entry) */
  self->async_pending = 1;
  if (mizu_pool_task_notify(p, &t, 1, 1) != MIZU_OK) {
    self->async_pending = 0;
    return pool_raise(p);
  }
  const int tst = mizu_pool_task_state(p, &t);
  if (tst == MIZU_RS_PENDING || tst == MIZU_RS_RUNNING) {
    PyObject *fn = aio_func("_collect_async_pending");
    if (fn == NULL) goto unwind;
    PyObject *r = PyObject_CallOneArg(fn, (PyObject *) self);
    Py_DECREF(fn);
    if (r != NULL) return r;
  unwind:
    /* best-effort (idempotent): the helper's own rollback usually ran */
    self->async_pending = 0;
    (void) mizu_pool_task_notify(p, &t, 1, 0);
    return NULL;
  }
  /* terminal at enrollment: collect, release the enrollment, settle a
     fresh waiter — no arm cycle, no Python frame */
  void *v = NULL;
  mizu_status st = mizu_pool_collect(p, &t, &v, 0);
  self->async_pending = 0;
  (void) mizu_pool_task_notify(p, &t, 1, 0);
  if (st != MIZU_OK) {
    if (st == MIZU_TIMEOUT)
      PyErr_SetString(MizuError,
                      "pymizu: internal: terminal task collect timed out");
    else
      pool_raise(p);
    return NULL;
  }
  PyObject *fut = PyObject_CallNoArgs(aio_waiter_type);
  if (fut == NULL) {
    Py_DECREF((PyObject *) v);
    return NULL;
  }
  if (aio_settle(fut, (PyObject *) v) < 0) {
    Py_DECREF(fut);
    return NULL;
  }
  return fut;
}

static PyObject *Task_am_await(MizuTask *self) {
  PyObject *fut = Task_collect_async(self, NULL);
  if (fut == NULL) return NULL;
  PyObject *it = PyObject_CallMethod(fut, "__await__", NULL);
  Py_DECREF(fut);
  return it;
}

static PyAsyncMethods Task_as_async = {
  .am_await = (unaryfunc) Task_am_await,
};

static PyMethodDef Task_methods[] = {
  {"collect", (PyCFunction)(void (*)(void)) Task_collect,
   METH_FASTCALL | METH_KEYWORDS, task_collect_doc},
  {"cancel", (PyCFunction) Task_cancel, METH_NOARGS, task_cancel_doc},
  {"collect_async", (PyCFunction) Task_collect_async, METH_NOARGS,
   task_collect_async_doc},
  {NULL, NULL, 0, NULL}
};

static PyGetSetDef Task_getset[] = {
  {"state", (getter) Task_state_get, NULL,
   "The task's state (\"pending\" / \"running\" / \"ok\" / \"err\" / "
   "\"cancel\" / \"died\" / \"lost\" / \"collected\" / \"dropped\"); "
   "informational, racy against slot reuse.",
   NULL},
  {"pool", (getter) Task_pool_get, NULL,
   "The pool handle this task was submitted on.", NULL},
  {NULL, NULL, NULL, NULL, NULL}
};

static PyTypeObject MizuTaskType = {
  PyVarObject_HEAD_INIT(NULL, 0)
  .tp_name = "_pymizu._Task",
  .tp_basicsize = sizeof(MizuTask),
  .tp_repr = (reprfunc) Task_repr,
  .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
  .tp_doc = "A task handle from Pool.submit(). It is collected exactly once, "
            "and an uncollected handle releases its slot when garbage collected.",
  .tp_methods = Task_methods,
  .tp_getset = Task_getset,
  .tp_as_async = &Task_as_async,
  .tp_dealloc = (destructor) Task_dealloc,
  .tp_traverse = (traverseproc) Task_traverse,
};

// Create / attach (module functions; the policy layer lives in pymizu.Channel) ------

static int mizu_pow2(uint64_t v) {
  return v != 0 && (v & (v - 1)) == 0;
}

/* The join-token shape: "<pid hex>_<counter hex>". */
static int token_valid(const char *token) {
  const char *us = strchr(token, '_');
  int ok = us != NULL && us != token && us[1] != '\0' &&
           strchr(us + 1, '_') == NULL;
  for (const char *p = token; ok && *p != '\0'; p++)
    ok = (*p >= '0' && *p <= '9') || (*p >= 'a' && *p <= 'f') || *p == '_';
  return ok;
}

/* The test-only identity-word override: a (lang, caps) pair standing in
   for this build's word. Sets *lang (*caps valid only when *lang >= 0);
   lang -1 when ident is Py_None. Returns -1 with the error set. */
static int parse_ident(PyObject *ident, long *lang, long *caps) {
  *lang = -1;
  *caps = 0;
  if (ident == Py_None) return 0;
  if (PyTuple_Check(ident) && PyTuple_GET_SIZE(ident) == 2) {
    long la = PyLong_AsLong(PyTuple_GET_ITEM(ident, 0));
    long ca = PyLong_AsLong(PyTuple_GET_ITEM(ident, 1));
    if ((la == -1 || ca == -1) && PyErr_Occurred()) return -1;
    if (la >= 0 && la <= 255 && ca >= 0) {
      *lang = la;
      *caps = ca;
      return 0;
    }
  }
  PyErr_SetString(PyExc_ValueError,
                  "pymizu: _ident must be a (lang, caps) pair of ints");
  return -1;
}

static MizuViewCache *handle_ctx_alloc(void) {
  MizuHandleCtx *hc = PyMem_Calloc(1, sizeof(MizuHandleCtx));
  return hc == NULL ? NULL : &hc->vc;
}

PyDoc_STRVAR(channel_new_doc,
"_channel_new(capacity, slot_size, arena_size, spin, drop) -> _Channel\n\n\
Host side: write the preamble and return the handle. The caller spawns\n\
the peer (with the token) and completes the startup rendezvous.");

static PyObject *pymizu_channel_new(PyObject *Py_UNUSED(module),
                                   PyObject *args, PyObject *kw) {
  static char *kwlist[] =
    {"capacity", "slot_size", "arena_size", "spin", "drop", NULL};
  unsigned int cap, slot;
  unsigned long long arena;
  int spin;
  Py_buffer drop;
  if (!PyArg_ParseTupleAndKeywords(args, kw, "IIKpy*:_channel_new", kwlist,
                                   &cap, &slot, &arena, &spin, &drop))
    return NULL;
  if (!mizu_pow2(cap) || cap < 2 || cap > (1u << 24)) {
    PyBuffer_Release(&drop);
    PyErr_SetString(PyExc_ValueError,
                    "pymizu: capacity must be a power of two between 2 and 2^24");
    return NULL;
  }
  if (!mizu_pow2(slot) || slot < 64 || slot > (1u << 20)) {
    PyBuffer_Release(&drop);
    PyErr_SetString(PyExc_ValueError,
              "pymizu: slot_size must be a power of two between 64 and 2^20");
    return NULL;
  }
  if (arena % 128 != 0) {
    PyBuffer_Release(&drop);
    PyErr_SetString(PyExc_ValueError,
                    "pymizu: arena_size must be a non-negative multiple of 128");
    return NULL;
  }
  mizu_channel_opts opts;
  mizu_channel_opts_init(&opts);
  opts.capacity = (uint32_t) cap;
  opts.slot_size = (uint32_t) slot;
  opts.arena_size = (uint64_t) arena;
  opts.flags = spin ? MIZU_FLAG_SPIN : 0;
  opts.drop = drop.len > 0 ? (const uint8_t *) drop.buf : NULL;
  opts.drop_size = (uint64_t) drop.len;
  MizuViewCache *vc = handle_ctx_alloc();
  if (vc == NULL) {
    PyBuffer_Release(&drop);
    return PyErr_NoMemory();
  }
  mizu_binding b;
  chan_binding(&b);
  b.ctx = vc;
  mizu_channel *c;
  mizu_status st;
  Py_BEGIN_ALLOW_THREADS
  st = mizu_channel_create(&c, &opts, &b);
  Py_END_ALLOW_THREADS
  PyBuffer_Release(&drop);
  if (st != MIZU_OK) {
    view_cache_free(vc);
    raise_tls();
    return NULL;
  }
  MizuChannel *self = chan_wrap(c, vc);
  if (self == NULL) {
    mizu_channel_destroy(c);
    view_cache_free(vc);
  }
  return (PyObject *) self;
}

PyDoc_STRVAR(channel_attach_doc,
"_channel_attach(token, *, _ident=None) -> (_Channel, bytes)\n\n\
Peer side: attach to the channel named by the join token and return the\n\
handle with the drop (the peer bootstrap bytes). The caller consumes the\n\
drop, then signals ready_set. _ident is the test-only identity-word\n\
override: a (lang, caps) pair standing in for this build's word.");

static PyObject *pymizu_channel_attach(PyObject *Py_UNUSED(module),
                                      PyObject *args, PyObject *kw) {
  static char *kwlist[] = {"token", "_ident", NULL};
  const char *token;
  PyObject *ident = Py_None;
  if (!PyArg_ParseTupleAndKeywords(args, kw, "s|O:_channel_attach", kwlist,
                                   &token, &ident))
    return NULL;
  if (!token_valid(token)) {
    PyErr_SetString(PyExc_ValueError, "pymizu: malformed join token");
    return NULL;
  }
  long lang, caps;
  if (parse_ident(ident, &lang, &caps) != 0) return NULL;
  MizuViewCache *vc = handle_ctx_alloc();
  if (vc == NULL) return PyErr_NoMemory();
  mizu_binding b;
  chan_binding(&b);
  if (lang >= 0)
    b.ident = MIZU_IDENT((uint32_t) lang, (uint32_t) caps);
  b.ctx = vc;
  mizu_channel *c;
  mizu_status st;
  Py_BEGIN_ALLOW_THREADS
  st = mizu_channel_attach(&c, token, &b);
  Py_END_ALLOW_THREADS
  if (st != MIZU_OK) {
    view_cache_free(vc);
    raise_tls();
    return NULL;
  }
  MizuChannel *self = chan_wrap(c, vc);
  if (self == NULL) {
    mizu_channel_destroy(c);
    view_cache_free(vc);
    return NULL;
  }
  {
    /* the host's word is on the region at attach */
    uint64_t word = mizu_channel_peer_ident(c);
    MizuHandleCtx *hc = (MizuHandleCtx *) self->vcache;
    hc->peer_lang = MIZU_IDENT_LANG(word);
    hc->peer_caps = MIZU_IDENT_CAPS(word);
  }
  /* borrowed drop bytes, valid until destroy — copy out for the caller */
  const uint8_t *bytes;
  uint64_t n;
  mizu_channel_drop(c, &bytes, &n);
  PyObject *drop = PyBytes_FromStringAndSize((const char *) bytes,
                                             (Py_ssize_t) n);
  if (drop == NULL) {
    Py_DECREF(self);
    return NULL;
  }
  PyObject *out = PyTuple_Pack(2, (PyObject *) self, drop);
  Py_DECREF(self);
  Py_DECREF(drop);
  return out;
}


// Pool create / attach / join -----------------------------------------------------

MIZU_STATIC_ASSERT(MIZU_POOL_SLOT_MIN >= sizeof(mizu_rs_hdr) +
                     MIZU_NAME_MAX + MIZU_IX_ERR_OVERHEAD,
                   "the minimum result slot fits its payload contracts");
MIZU_STATIC_ASSERT(MIZU_POOL_SLOT_MIN >= sizeof(mizu_entry_hdr) +
                     MIZU_NAME_MAX + MIZU_IX_ERR_OVERHEAD,
                   "the minimum entry slot fits its payload contracts");

PyDoc_STRVAR(pool_new_doc,
"_pool_new(max_workers, max_submitters, injection_cap, per_worker_cap, "
"result_slots, slot_size) -> _Pool\n\n\
Controller side: create the pool region and return the handle (holding\n\
submitter slot 0). The caller spawns the workers (with the token) and\n\
completes the startup rendezvous.");

static PyObject *pymizu_pool_new(PyObject *Py_UNUSED(module),
                                PyObject *args, PyObject *kw) {
  static char *kwlist[] = {"max_workers", "max_submitters", "injection_cap",
                           "per_worker_cap", "result_slots", "slot_size",
                           NULL};
  unsigned int maxw, maxs, inj, deq, rslots, slot;
  if (!PyArg_ParseTupleAndKeywords(args, kw, "IIIIII:_pool_new", kwlist,
                                   &maxw, &maxs, &inj, &deq, &rslots, &slot))
    return NULL;
  if (maxw < 1 || maxw > MIZU_MAX_WORKERS) {
    PyErr_Format(PyExc_ValueError,
                 "pymizu: max_workers must be between 1 and %d",
                 MIZU_MAX_WORKERS);
    return NULL;
  }
  if (maxs < 1 || maxs > MIZU_MAX_SUBMITTERS) {
    PyErr_Format(PyExc_ValueError,
                 "pymizu: max_submitters must be between 1 and %d",
                 MIZU_MAX_SUBMITTERS);
    return NULL;
  }
  if (!mizu_pow2(inj) || inj < 2 || inj > (1u << 24)) {
    PyErr_SetString(PyExc_ValueError,
                "pymizu: injection_cap must be a power of two between 2 and 2^24");
    return NULL;
  }
  if (!mizu_pow2(deq) || deq < 2 || deq > (1u << 24)) {
    PyErr_SetString(PyExc_ValueError,
              "pymizu: per_worker_cap must be a power of two between 2 and 2^24");
    return NULL;
  }
  /* floor 128: a result slot's inline budget (slot - 40) must hold a
     region name (up to 27 bytes on Windows) for an SHM_RAW spill */
  if (!mizu_pow2(slot) || slot < MIZU_POOL_SLOT_MIN || slot > (1u << 20)) {
    PyErr_SetString(PyExc_ValueError,
              "pymizu: slot_size must be a power of two between 128 and 2^20");
    return NULL;
  }
  if (rslots < maxs || rslots > MIZU_RS_SLOTS_MAX) {
    PyErr_SetString(PyExc_ValueError,
              "pymizu: result_slots must be between max_submitters and 2^24");
    return NULL;
  }
  rslots = (rslots + maxs - 1) / maxs * maxs;   /* per-submitter partition */
  mizu_pool_opts opts;
  mizu_pool_opts_init(&opts);
  opts.max_workers = (uint32_t) maxw;
  opts.max_submitters = (uint32_t) maxs;
  opts.injection_cap = (uint32_t) inj;
  opts.per_worker_cap = (uint32_t) deq;
  opts.result_slots = (uint32_t) rslots;
  opts.slot_size = (uint32_t) slot;
  MizuViewCache *vc = handle_ctx_alloc();
  if (vc == NULL) return PyErr_NoMemory();
  mizu_binding b;
  pool_binding(&b, 0);
  b.ctx = vc;
  mizu_pool *p;
  mizu_status st;
  Py_BEGIN_ALLOW_THREADS
  st = mizu_pool_create(&p, &opts, &b);
  Py_END_ALLOW_THREADS
  if (st != MIZU_OK) {
    view_cache_free(vc);
    raise_tls();
    return NULL;
  }
  MizuPool *self = pool_wrap(p, MIZU_ROLE_CONTROLLER, vc);
  if (self == NULL) {
    mizu_pool_destroy(p);
    view_cache_free(vc);
  }
  return (PyObject *) self;
}

PyDoc_STRVAR(pool_attach_doc,
"_pool_attach(token) -> _Pool\n\n\
Submitter side: join a live pool from another process, claiming a free\n\
submitter slot with its own injection ring and result-slot subrange.");

static PyObject *pymizu_pool_attach(PyObject *Py_UNUSED(module),
                                   PyObject *arg) {
  const char *token = PyUnicode_AsUTF8(arg);
  if (token == NULL) return NULL;
  if (!token_valid(token)) {
    PyErr_SetString(PyExc_ValueError, "pymizu: malformed join token");
    return NULL;
  }
  MizuViewCache *vc = handle_ctx_alloc();
  if (vc == NULL) return PyErr_NoMemory();
  mizu_binding b;
  pool_binding(&b, 0);
  b.ctx = vc;
  mizu_pool *p;
  mizu_status st;
  Py_BEGIN_ALLOW_THREADS
  st = mizu_pool_attach(&p, token, &b);
  Py_END_ALLOW_THREADS
  if (st != MIZU_OK) {
    view_cache_free(vc);
    raise_tls();
    return NULL;
  }
  MizuPool *self = pool_wrap(p, MIZU_ROLE_SUBMITTER, vc);
  if (self == NULL) {
    mizu_pool_destroy(p);
    view_cache_free(vc);
  }
  return (PyObject *) self;
}

PyDoc_STRVAR(pool_worker_join_doc,
"_pool_worker_join(token, slot) -> _Pool\n\n\
Worker side: attach to the pool named by the join token as worker `slot`\n\
(the liveness lock before the status CAS), registering the exec callback.\n\
The entry point is python -m pymizu.worker.");

static PyObject *pymizu_pool_worker_join(PyObject *Py_UNUSED(module),
                                        PyObject *args, PyObject *kw) {
  static char *kwlist[] = {"token", "slot", "_ident", NULL};
  const char *token;
  unsigned int slot;
  PyObject *ident = Py_None;
  if (!PyArg_ParseTupleAndKeywords(args, kw, "sI|O:_pool_worker_join",
                                   kwlist, &token, &slot, &ident))
    return NULL;
  if (!token_valid(token)) {
    PyErr_SetString(PyExc_ValueError, "pymizu: malformed join token");
    return NULL;
  }
  long lang, caps;
  if (parse_ident(ident, &lang, &caps) != 0) return NULL;
  MizuViewCache *vc = handle_ctx_alloc();
  if (vc == NULL) return PyErr_NoMemory();
  mizu_binding b;
  pool_binding(&b, 1);
  if (lang >= 0)
    b.ident = MIZU_IDENT((uint32_t) lang, (uint32_t) caps);
  b.ctx = vc;
  mizu_pool *p;
  mizu_status st;
  Py_BEGIN_ALLOW_THREADS
  st = mizu_pool_worker_join(&p, token, (uint32_t) slot, &b);
  Py_END_ALLOW_THREADS
  if (st != MIZU_OK) {
    view_cache_free(vc);
    raise_tls();
    return NULL;
  }
  MizuPool *self = pool_wrap(p, MIZU_ROLE_WORKER, vc);
  if (self == NULL) {
    mizu_pool_destroy(p);
    view_cache_free(vc);
  }
  return (PyObject *) self;
}

PyDoc_STRVAR(task_frame_doc,
"_task_frame(fn, args, kwargs) -> tuple\n\n\
The Pool.submit payload marker: a (fn, args, kwargs) tuple tagged for\n\
the structured frame codec. Facade use only.");

static PyObject *pymizu_task_frame(PyObject *Py_UNUSED(module),
                                  PyObject *const *args,
                                  Py_ssize_t nargs) {
  if (nargs != 3 || !PyTuple_Check(args[1]) || !PyDict_Check(args[2])) {
    PyErr_SetString(PyExc_TypeError,
                    "pymizu: _task_frame expects (fn, args tuple, kwargs dict)");
    return NULL;
  }
  return task_frame_new(args[0], args[1], args[2]);
}

PyDoc_STRVAR(frame_input_doc,
"_frame_input(frame, inline_max) -> Frame | None\n\n\
The Pool.map frame source as a region-backed root Frame: the frame itself\n\
when it already is one, else one fresh standalone region written once and\n\
wrapped, the returned Frame its sole unlinking owner. None when no region\n\
is written (below the zero-copy gate, an export decline, a failed create):\n\
the caller keeps its descriptor path. Facade use only.");

static PyObject *pymizu_frame_input(PyObject *Py_UNUSED(module),
                                    PyObject *const *args,
                                    Py_ssize_t nargs) {
  if (nargs != 2 || Py_TYPE(args[0]) != &MizuFrameType) {
    PyErr_SetString(PyExc_TypeError,
                    "pymizu: _frame_input expects (Frame, inline_max)");
    return NULL;
  }
  const unsigned long inline_max = PyLong_AsUnsignedLong(args[1]);
  if (inline_max == (unsigned long) -1 && PyErr_Occurred()) return NULL;
  if (inline_max > UINT32_MAX) {
    PyErr_SetString(PyExc_OverflowError, "pymizu: inline_max out of range");
    return NULL;
  }
  if (frame_named_shm(args[0]) != NULL) return Py_NewRef(args[0]);
  uint64_t aux = 0;
  mizu_shm *creator =
    pymizu_frame_write_standalone(args[0], (uint32_t) inline_max, &aux);
  if (creator == NULL) Py_RETURN_NONE;
  const char *name = mizu_shm_name(creator);
  PyObject *root = NULL;
  MizuShmOwner *owner =
    open_region_owner((const uint8_t *) name, (uint32_t) strlen(name), NULL);
  if (owner != NULL) {
    root = view_wrap_region(owner, aux);
    Py_DECREF(owner);
  }
  if (root == NULL || frame_named_shm(root) == NULL) {
    if (root != NULL)
      PyErr_SetString(MizuError,
                      "pymizu: a map input region did not wrap as a Frame");
    Py_XDECREF(root);
    mizu_py_frame_creator_end(creator);
    return NULL;
  }
  mizu_py_frame_creator_adopt(root, creator);
  return root;
}

PyDoc_STRVAR(region_zc_doc,
"_region_zc(name) -> tuple[int, int] | None\n\n\
A named region's zero-copy (refcount, flags) words read without a counted\n\
add, None when the name no longer resolves (test-only).");

static PyObject *pymizu_region_zc(PyObject *Py_UNUSED(module),
                                  PyObject *arg) {
  const char *name = PyUnicode_AsUTF8(arg);
  if (name == NULL) return NULL;
  mizu_shm *shm;
  if (mizu_shm_open(&shm, name) != MIZU_OK) Py_RETURN_NONE;
  PyObject *out = Py_BuildValue("(kk)",
                                (unsigned long) mizu_zc_refcount(shm),
                                (unsigned long) mizu_zc_flags(shm));
  mizu_shm_close(shm, 0);
  return out;
}

PyDoc_STRVAR(call_frame_doc,
"_call_frame(spec, ident=None) -> tuple\n\n\
The Pool.submit payload marker for a pymizu.call spec: tagged for the\n\
interop task stream. Facade use only.");

PyDoc_STRVAR(runner_frame_doc,
"_runner_frame(name, ordinal, generation, seed) -> tuple\n\n\
The spec map's runner payload marker: tagged for the kind-2 interop\n\
task stream. Facade use only (the Pool.map path builds it).");

static PyObject *pymizu_runner_frame(PyObject *Py_UNUSED(module),
                                     PyObject *const *args,
                                     Py_ssize_t nargs) {
  if (nargs != 4 || !PyUnicode_CheckExact(args[0]) ||
      (args[3] != Py_None && !PyTuple_CheckExact(args[3]))) {
    PyErr_SetString(
      PyExc_TypeError,
      "pymizu: _runner_frame expects (str, int, int, tuple|None)");
    return NULL;
  }
  uint32_t ordinal, generation;
  if (mizu_py_u32_arg(args[1], "runner ordinal", &ordinal) < 0 ||
      mizu_py_u32_arg(args[2], "runner generation", &generation) < 0)
    return NULL;
  return runner_frame_new(args[0], args[1], args[2], args[3]);
}

static PyObject *pymizu_call_frame(PyObject *Py_UNUSED(module),
                                   PyObject *const *args,
                                   Py_ssize_t nargs) {
  if (nargs < 1 || nargs > 2) {
    PyErr_SetString(PyExc_TypeError,
                    "pymizu: _call_frame expects (spec, ident=None)");
    return NULL;
  }
  return call_frame_new(args[0], nargs == 2 ? args[1] : Py_None);
}

PyDoc_STRVAR(map_result_doc,
"_map_result(hist, vals) -> tuple\n\n\
The morsel runner's result marker: a (hist, vals) publish tagged for the\n\
typed map-result codec. vals is the list of per-batch lists, or None on\n\
the template path. Facade use only (the Pool.map runner builds it).");

static PyObject *pymizu_map_result(PyObject *Py_UNUSED(module),
                                   PyObject *const *args,
                                   Py_ssize_t nargs) {
  if (nargs != 2 || !PyList_Check(args[0]) ||
      (args[1] != Py_None && !PyList_Check(args[1]))) {
    PyErr_SetString(PyExc_TypeError,
                    "pymizu: _map_result expects (list, list|None)");
    return NULL;
  }
  return map_result_new(args[0], args[1]);
}

PyDoc_STRVAR(batch_result_doc,
"_batch_result(batch) -> tuple\n\n\
The blob / streaming chunk's result marker: one bare batch list tagged\n\
for the typed map-result codec. Facade use only (the Pool.map chunk\n\
tasks build it).");

static PyObject *pymizu_batch_result(PyObject *Py_UNUSED(module),
                                     PyObject *const *args,
                                     Py_ssize_t nargs) {
  if (nargs != 1 || !PyList_Check(args[0])) {
    PyErr_SetString(PyExc_TypeError,
                    "pymizu: _batch_result expects a list");
    return NULL;
  }
  return batch_result_new(args[0]);
}

PyDoc_STRVAR(write_task_doc,
"_write_task(code, kind, args, kwargs, target, ident) -> bytes\n\n\
Frame a task stream (tag 0x12) from its components, the exec hook's\n\
wire form. Exposed for the test suite (the golden corpus drives it).");

static PyObject *pymizu_write_task(PyObject *Py_UNUSED(module),
                                   PyObject *const *args,
                                   Py_ssize_t nargs) {
  if (nargs != 6) {
    PyErr_SetString(PyExc_TypeError,
                    "pymizu: _write_task expects (code, kind, args, kwargs, "
                    "target, ident)");
    return NULL;
  }
  long kind = PyLong_AsLong(args[1]);
  long target = PyLong_AsLong(args[4]);
  unsigned long long ident = PyLong_AsUnsignedLongLong(args[5]);
  if ((kind == -1 || target == -1 ||
        ident == (unsigned long long) -1) && PyErr_Occurred())
    return NULL;
  if (target < 0 || target > 255) {
    PyErr_SetString(PyExc_ValueError, "pymizu: expected a language byte");
    return NULL;
  }
  return pymizu_ix_write_task_stream(args[0], kind, args[2], args[3],
                                     (uint32_t) target, (uint64_t) ident);
}

PyDoc_STRVAR(map_desc_write_doc,
"_map_desc_write(code, kind, args, kwargs, x, target) -> bytes\n\n\
Frame a spec map's 'I' descriptor — list[task, x | nil] — from its\n\
components (x the list-x, or None when the raw section carries it).\n\
Raises DeclinedError for a value outside the portable subset.");

static PyObject *pymizu_map_desc_write(PyObject *Py_UNUSED(module),
                                       PyObject *const *args,
                                       Py_ssize_t nargs) {
  if (nargs != 6) {
    PyErr_SetString(PyExc_TypeError,
                    "pymizu: _map_desc_write expects (code, kind, args, "
                    "kwargs, x, target)");
    return NULL;
  }
  long kind = PyLong_AsLong(args[1]);
  long target = PyLong_AsLong(args[5]);
  if ((kind == -1 || target == -1) && PyErr_Occurred()) return NULL;
  if (target < 0 || target > 255) {
    PyErr_SetString(PyExc_ValueError, "pymizu: expected a language byte");
    return NULL;
  }
  return pymizu_ix_write_map_desc(args[0], kind, args[2], args[3], args[4],
                                  (uint32_t) target);
}

PyDoc_STRVAR(map_desc_read_doc,
"_map_desc_read(stream) -> (kind, code, positional, kwargs, x)\n\n\
Decode a spec map's 'I' descriptor: the spec's components and the list-x\n\
(None when the raw section carries it).");

static PyObject *pymizu_map_desc_read(PyObject *Py_UNUSED(module),
                                      PyObject *arg) {
  if (!PyBytes_CheckExact(arg)) {
    PyErr_SetString(PyExc_TypeError, "pymizu: expected a bytes stream");
    return NULL;
  }
  return pymizu_ix_read_map_desc((const uint8_t *) PyBytes_AS_STRING(arg),
                                 (size_t) PyBytes_GET_SIZE(arg));
}

PyDoc_STRVAR(write_runner_doc,
"_write_runner(name, ordinal, generation, seed, target, ident) -> bytes\n\n\
Frame a kind-2 (runner) task stream from its fields, the exec hook's\n\
wire form. Exposed for the test suite.");

static PyObject *pymizu_write_runner(PyObject *Py_UNUSED(module),
                                     PyObject *const *args,
                                     Py_ssize_t nargs) {
  if (nargs != 6 || !PyUnicode_CheckExact(args[0])) {
    PyErr_SetString(
      PyExc_TypeError,
      "pymizu: _write_runner expects (str, int, int, tuple|None, target, ident)");
    return NULL;
  }
  uint32_t ordinal, generation;
  if (mizu_py_u32_arg(args[1], "runner ordinal", &ordinal) < 0 ||
      mizu_py_u32_arg(args[2], "runner generation", &generation) < 0)
    return NULL;
  long target = PyLong_AsLong(args[4]);
  unsigned long long ident = PyLong_AsUnsignedLongLong(args[5]);
  if ((target == -1 || ident == (unsigned long long) -1) &&
      PyErr_Occurred())
    return NULL;
  if (target < 0 || target > 255) {
    PyErr_SetString(PyExc_ValueError, "pymizu: expected a language byte");
    return NULL;
  }
  return pymizu_ix_write_runner_stream(args[0], ordinal, generation, args[3],
                                       (uint32_t) target, (uint64_t) ident);
}

static PyObject *pymizu_runner_gen_pack(PyObject *Py_UNUSED(module),
                                        PyObject *const *args,
                                        Py_ssize_t nargs) {
  if (nargs != 2) {
    PyErr_SetString(PyExc_TypeError,
                    "pymizu: _runner_gen_pack expects (ordinal, generation)");
    return NULL;
  }
  uint32_t ordinal, generation;
  if (mizu_py_u32_arg(args[0], "runner ordinal", &ordinal) < 0 ||
      mizu_py_u32_arg(args[1], "runner generation", &generation) < 0)
    return NULL;
  return PyLong_FromLongLong(mizu_ix_runner_gen_pack(ordinal, generation));
}

static PyObject *pymizu_runner_gen_unpack(PyObject *Py_UNUSED(module),
                                          PyObject *arg) {
  const long long word = PyLong_AsLongLong(arg);
  if (word == -1 && PyErr_Occurred()) return NULL;
  uint32_t ordinal, generation;
  mizu_ix_runner_gen_unpack((int64_t) word, &ordinal, &generation);
  return Py_BuildValue("(II)", ordinal, generation);
}

PyDoc_STRVAR(read_task_doc,
"_read_task(stream) -> (target, kind, ident, code, positional, named)\n\n\
Decode a task stream (tag 0x12) to its components: the exec-hook\n\
decode's shape checks, no resolution or eval. Exposed for the test\n\
suite (the golden corpus drives it).");

static PyObject *pymizu_read_task(PyObject *Py_UNUSED(module),
                                  PyObject *arg) {
  if (!PyBytes_Check(arg)) {
    PyErr_SetString(PyExc_TypeError, "pymizu: expected a bytes stream");
    return NULL;
  }
  return pymizu_ix_read_task_components(
    (const uint8_t *) PyBytes_AS_STRING(arg),
    (size_t) PyBytes_GET_SIZE(arg));
}

PyDoc_STRVAR(read_stream_doc,
"_read_stream(stream) -> object\n\n\
Decode a serialized-stream frame (the read side's parser, exposed for\n\
the test suite: corrupt-stream and wire-dispatch coverage).");

static PyObject *pymizu_read_stream(PyObject *Py_UNUSED(module),
                                   PyObject *arg) {
  if (!PyBytes_Check(arg)) {
    PyErr_SetString(PyExc_TypeError, "pymizu: expected a bytes stream");
    return NULL;
  }
  mizu_read_ctx ctx;
  memset(&ctx, 0, sizeof(ctx));
  ctx.size = (uint32_t) sizeof(ctx);
  ctx.outcome = MIZU_RS_OK;
  ctx.died_slot = -1;
  PyObject *r = read_stream((const uint8_t *) PyBytes_AS_STRING(arg),
                            (size_t) PyBytes_GET_SIZE(arg), &ctx);
  if (r == NULL && !PyErr_Occurred()) {
    if (ctx.gone)
      PyErr_SetString(MizuError, "pymizu: referenced region is gone");
    else
      PyErr_SetString(MizuError, "pymizu: corrupt payload slot");
  }
  return r;
}

PyDoc_STRVAR(codec_stream_doc,
"_codec_stream(obj) -> bytes | None\n\n\
The compact codec's exact stream bytes for obj (the write side's walk,\n\
exposed for the test suite: writer byte pins — version-mixed pools make\n\
them a compat contract). None for a value outside the codec's subset\n\
(the send path falls back to pickle there).");

static PyObject *pymizu_codec_stream(PyObject *Py_UNUSED(module),
                                     PyObject *arg) {
  /* the stage's own paths: the fused inline walk against a scratch
     budget, the exact count + the fill's re-walk past it */
  uint8_t scratch[4096];
  uint64_t sz;
  int rc = codec_stream_write(arg, scratch, (uint32_t) sizeof scratch, &sz);
  if (rc < 0) Py_RETURN_NONE;
  if (rc == 0)
    return PyBytes_FromStringAndSize((const char *) scratch, (Py_ssize_t) sz);
  PyObject *out = PyBytes_FromStringAndSize(NULL, (Py_ssize_t) sz);
  if (out == NULL) return NULL;
  if (codec_stream_fill(arg, (uint8_t *) PyBytes_AS_STRING(out), sz) < 0) {
    Py_DECREF(out);
    PyErr_SetString(MizuError, "pymizu: codec write mismatch");
    return NULL;
  }
  return out;
}

#ifdef MIZU_TEST_HOOKS
static PyObject *pymizu_test_codec_fill(PyObject *Py_UNUSED(module),
                                        PyObject *args) {
  PyObject *obj;
  unsigned long long capacity;
  if (!PyArg_ParseTuple(args, "OK:_test_codec_fill", &obj, &capacity))
    return NULL;
  uint8_t expected[256];
  uint64_t sz;
  if (codec_stream_write(obj, expected, (uint32_t) sizeof expected, &sz) != 0) {
    PyErr_SetString(PyExc_ValueError,
                    "pymizu: codec canary object must fit the scratch buffer");
    return NULL;
  }
  if (capacity > sz) {
    PyErr_SetString(PyExc_ValueError,
                    "pymizu: codec canary capacity exceeds the stream size");
    return NULL;
  }
  uint8_t *buf = PyMem_Malloc((size_t) sz + 2);
  if (buf == NULL) return PyErr_NoMemory();
  memset(buf, 0xA5, (size_t) sz + 2);
  int rc = codec_stream_fill(obj, buf + 1, (uint64_t) capacity);
  int intact = buf[0] == 0xA5 && buf[capacity + 1] == 0xA5;
  if (rc == 0 && memcmp(buf + 1, expected, (size_t) sz) != 0) rc = -2;
  PyMem_Free(buf);
  if (!intact) {
    PyErr_SetString(MizuError, "pymizu: codec canary overwrite");
    return NULL;
  }
  return PyLong_FromLong(rc);
}

static PyObject *pymizu_test_task_frame_fill(PyObject *Py_UNUSED(module),
                                             PyObject *args) {
  PyObject *handle, *frame;
  unsigned long long capacity;
  if (!PyArg_ParseTuple(args, "OOK:_test_task_frame_fill", &handle, &frame,
                        &capacity))
    return NULL;
  if (!PyObject_TypeCheck(handle, &MizuPoolType)) {
    PyErr_SetString(PyExc_TypeError, "pymizu: expected a _Pool handle");
    return NULL;
  }
  MizuPool *pool = (MizuPool *) handle;
  if (pool->core == NULL) {
    PyErr_SetString(PyExc_ValueError, "pymizu: pool handle is closed");
    return NULL;
  }
  frame_plan fp;
  int rc = frame_size(frame, &fp, 256, (mizu_handle *) pool->core);
  if (rc != 0) {
    if (!PyErr_Occurred())
      PyErr_SetString(PyExc_ValueError,
                      "pymizu: task frame is outside the compact subset");
    return NULL;
  }
  if (fp.form == FRAME_FORM_SOLO) {
    frame_plan_clear(&fp);
    PyErr_SetString(PyExc_ValueError,
                    "pymizu: a solo leaf's write takes a checkout");
    return NULL;
  }
  const uint64_t sz = fp.sz - 1;
  if (capacity > sz) {
    frame_plan_clear(&fp);
    PyErr_SetString(PyExc_ValueError,
                    "pymizu: task canary capacity exceeds the stream size");
    return NULL;
  }
  if (sz > SIZE_MAX - 2) {
    frame_plan_clear(&fp);
    return PyErr_NoMemory();
  }
  uint8_t *expected = PyMem_Malloc((size_t) sz);
  uint8_t *buf = PyMem_Malloc((size_t) sz + 2);
  if (expected == NULL || buf == NULL) {
    PyMem_Free(expected);
    PyMem_Free(buf);
    frame_plan_clear(&fp);
    return PyErr_NoMemory();
  }
  size_t used = 0;
  rc = frame_body_write(frame, &fp, (mizu_handle *) pool->core, expected,
                        expected + sz, &used);
  if (rc == 0 && used != (size_t) sz) rc = -2;
  memset(buf, 0xA5, (size_t) sz + 2);
  if (rc == 0) {
    used = 0;
    fp.leaf_next = 0;
    rc = frame_body_write(frame, &fp, (mizu_handle *) pool->core, buf + 1,
                          buf + 1 + capacity, &used);
  }
  int intact = buf[0] == 0xA5 && buf[capacity + 1] == 0xA5;
  if (rc == 0 &&
      (used != (size_t) sz || memcmp(buf + 1, expected, (size_t) sz) != 0))
    rc = -2;
  PyMem_Free(expected);
  PyMem_Free(buf);
  frame_plan_clear(&fp);
  if (!intact) {
    PyErr_SetString(MizuError, "pymizu: task frame canary overwrite");
    return NULL;
  }
  return Py_BuildValue("(iK)", rc, (unsigned long long) sz);
}

static PyObject *pymizu_test_mapres_fill(PyObject *Py_UNUSED(module),
                                         PyObject *args) {
  PyObject *frame;
  unsigned long long capacity;
  if (!PyArg_ParseTuple(args, "OK:_test_mapres_fill", &frame, &capacity))
    return NULL;
  if (Py_TYPE(frame) != &MizuMapResultType) {
    PyErr_SetString(PyExc_TypeError, "pymizu: expected a _MapResult frame");
    return NULL;
  }
  const int form1 = PyTuple_GET_ITEM(frame, MAPRESULT_FORM) == Py_True;
  mapres_plan mp;
  int rc = mapres_plan_size(frame, form1, &mp);
  if (rc != 0) {
    mapres_plan_clear(&mp);
    if (!PyErr_Occurred())
      PyErr_SetString(PyExc_ValueError,
                      "pymizu: map result is outside the compact subset");
    return NULL;
  }
  const uint64_t sz = mp.sz;
  if (capacity > sz) {
    mapres_plan_clear(&mp);
    PyErr_SetString(PyExc_ValueError,
                    "pymizu: map result canary capacity exceeds the stream size");
    return NULL;
  }
  if (sz > SIZE_MAX - 2) {
    mapres_plan_clear(&mp);
    return PyErr_NoMemory();
  }
  uint8_t *expected = PyMem_Malloc((size_t) sz);
  uint8_t *buf = PyMem_Malloc((size_t) sz + 2);
  if (expected == NULL || buf == NULL) {
    PyMem_Free(expected);
    PyMem_Free(buf);
    mapres_plan_clear(&mp);
    return PyErr_NoMemory();
  }
  size_t used = 0;
  rc = mapres_write(form1, &mp, expected, expected + sz, &used);
  if (rc == 0 && used != (size_t) sz) rc = -2;
  memset(buf, 0xA5, (size_t) sz + 2);
  if (rc == 0) {
    used = 0;
    rc = mapres_write(form1, &mp, buf + 1, buf + 1 + capacity, &used);
  }
  int intact = buf[0] == 0xA5 && buf[capacity + 1] == 0xA5;
  if (rc == 0 &&
      (used != (size_t) sz || memcmp(buf + 1, expected, (size_t) sz) != 0))
    rc = -2;
  PyMem_Free(expected);
  PyMem_Free(buf);
  mapres_plan_clear(&mp);
  if (!intact) {
    PyErr_SetString(MizuError, "pymizu: map result canary overwrite");
    return NULL;
  }
  return Py_BuildValue("(iK)", rc, (unsigned long long) sz);
}
#endif

PyDoc_STRVAR(write_stream_doc,
"_write_stream(obj) -> bytes\n\n\
Encode a value as an 'I' interchange stream (the write side's walk,\n\
exposed for the test suite: the golden corpus drives it). Raises\n\
DeclinedError for a value outside the portable subset.");

static PyObject *pymizu_write_stream(PyObject *Py_UNUSED(module),
                                     PyObject *arg) {
  return pymizu_ix_write_stream(arg);
}

PyDoc_STRVAR(write_err_doc,
"_write_err(type, message, detail, index=None, budget=240) -> bytes\n\n\
Frame an err stream (tag 0x11) from its fields, truncated to the inline\n\
budget (240 is the default slot's) so it fits by construction. Exposed\n\
for the test suite: the golden corpus drives it.");

static PyObject *pymizu_write_err(PyObject *Py_UNUSED(module),
                                  PyObject *args, PyObject *kw) {
  static char *kwlist[] = {"type", "message", "detail", "index", "budget",
                           NULL};
  const char *type, *message, *detail;
  Py_ssize_t tn, mn, dn;
  PyObject *index = Py_None;
  unsigned int budget = 240;
  if (!PyArg_ParseTupleAndKeywords(args, kw, "s#s#s#|OI:_write_err", kwlist,
                                   &type, &tn, &message, &mn, &detail, &dn,
                                   &index, &budget))
    return NULL;
  int has_index = index != Py_None;
  unsigned long long idx = 0;
  if (has_index) {
    idx = PyLong_AsUnsignedLongLong(index);
    if (idx == (unsigned long long) -1 && PyErr_Occurred()) return NULL;
  }
  uint8_t stackbuf[512];
  uint8_t *dst = stackbuf;
  if (budget > sizeof stackbuf) {
    dst = PyMem_Malloc(budget);
    if (dst == NULL) return PyErr_NoMemory();
  }
  size_t n = mizu_ix_write_err(dst, (uint32_t) budget,
                                 type, (size_t) tn, message, (size_t) mn,
                                 detail, (size_t) dn, has_index, idx);
  PyObject *out = PyBytes_FromStringAndSize((const char *) dst,
                                            (Py_ssize_t) n);
  if (dst != stackbuf) PyMem_Free(dst);
  return out;
}

PyDoc_STRVAR(is_sentinel_doc,
"is_sentinel(x) -> bool\n\n\
True only for the exact sentinel singletons this process's verbs\n\
return, so a look-alike payload never passes. The test is identity, not\n\
class.");

static PyObject *pymizu_is_sentinel(PyObject *Py_UNUSED(module), PyObject *x) {
  return PyBool_FromLong(x == SentFull || x == SentTimeout ||
                         x == SentClosed || x == SentGone);
}

PyDoc_STRVAR(abi_version_doc,
"_abi_version() -> int\n\n\
Wire-format ABI version of the compiled-in libmizu core.");

static PyObject *pymizu_abi_version(PyObject *Py_UNUSED(module),
                                   PyObject *Py_UNUSED(args)) {
  return PyLong_FromUnsignedLong((unsigned long) MIZU_ABI_VERSION);
}

PyDoc_STRVAR(prune_doc,
"prune() -> list[str]\n\n\
Reap the /mizu_ shared-memory regions dead processes leave behind.\n\
Returns the region names removed; empty when none — always empty on\n\
Windows, where a mapping cannot outlive its creator.");

static PyObject *pymizu_prune(PyObject *Py_UNUSED(module),
                             PyObject *Py_UNUSED(args)) {
  int n = 0;
  char **list = mizu_shm_reap(&n);
  PyObject *out = PyList_New(n);
  if (out == NULL) {
    for (int i = 0; i < n; i++) free(list[i]);
    free(list);
    return NULL;
  }
  for (int i = 0; i < n; i++) {
    PyObject *s = PyUnicode_FromString(list[i]);
    free(list[i]);
    if (s == NULL) {
      for (i++; i < n; i++) free(list[i]);
      free(list);
      Py_DECREF(out);
      return NULL;
    }
    PyList_SET_ITEM(out, i, s);
  }
  free(list);
  return out;
}

PyDoc_STRVAR(tune_malloc_doc,
"_tune_malloc() -> None\n\n\
Apply the core's glibc malloc tuning (larger mmap/trim thresholds) to\n\
this process. Called by the spawned child/worker entry points; a\n\
process that set its own GLIBC_TUNABLES is left untouched. No-op off\n\
glibc.");

static PyObject *pymizu_tune_malloc(PyObject *Py_UNUSED(module),
                                   PyObject *Py_UNUSED(args)) {
  mizu_tune();
  Py_RETURN_NONE;
}

PyDoc_STRVAR(channel_send_raw_doc,
"_channel_send_raw(h, payload) -> None | sentinel\n\n\
Test-only: stage the caller's bytes verbatim as the payload stream (the\n\
INLINE / ARENA / SHM_RAW tiers), bypassing the value codecs — the\n\
receive-side decline path has no natural trigger otherwise (a known\n\
foreign peer is gated at send). An (identifier, aux) pair is staged as\n\
a REF slot instead. send()'s returns.");

static PyObject *pymizu_channel_send_raw(PyObject *Py_UNUSED(module),
                                         PyObject *args) {
  PyObject *h, *b;
  if (!PyArg_ParseTuple(args, "OO:_channel_send_raw", &h, &b))
    return NULL;
  if (!PyObject_TypeCheck(h, &MizuChannelType)) {
    PyErr_SetString(PyExc_TypeError, "pymizu: expected a _Channel handle");
    return NULL;
  }
  if (!PyBytes_Check(b) && !PyTuple_Check(b)) {
    PyErr_SetString(PyExc_TypeError, "pymizu: expected a bytes payload or "
                    "an (identifier, aux) pair");
    return NULL;
  }
  MizuChannel *self = (MizuChannel *) h;
  MizuHandleCtx *hctx = (MizuHandleCtx *) self->vcache;
  return chan_send_pinned(self, b, &hctx->raw_payload, 0);
}

PyDoc_STRVAR(pickle_dump_count_doc,
"_pickle_dump_count() -> int\n\n\
Test-only: the number of pickle dumps the transport has made in this\n\
process, protocol 4 and protocol 5 alike.");

static PyObject *pymizu_pickle_dump_count(PyObject *Py_UNUSED(module),
                                          PyObject *Py_UNUSED(dummy)) {
  return PyLong_FromUnsignedLongLong(mizu_dump_calls);
}

PyDoc_STRVAR(pickle_dumps_doc,
"_pickle_dumps(obj) -> bytes\n\n\
The shared protocol-4 dump policy: cloudpickle when installed, stock\n\
pickle otherwise, resolved and cached on first use. Facade use only.");

static PyObject *pymizu_pickle_dumps(PyObject *Py_UNUSED(module),
                                     PyObject *obj) {
  return pickle_dumps(obj);
}

static PyMethodDef pymizu_methods[] = {
  {"_channel_new", (PyCFunction)(void (*)(void)) pymizu_channel_new,
   METH_VARARGS | METH_KEYWORDS, channel_new_doc},
  {"_channel_attach", (PyCFunction)(void (*)(void)) pymizu_channel_attach,
   METH_VARARGS | METH_KEYWORDS, channel_attach_doc},
  {"_channel_send_raw", (PyCFunction) pymizu_channel_send_raw,
   METH_VARARGS, channel_send_raw_doc},
  {"_pickle_dumps", pymizu_pickle_dumps, METH_O, pickle_dumps_doc},
  {"_pickle_dump_count", pymizu_pickle_dump_count, METH_NOARGS,
   pickle_dump_count_doc},
  {"_buffer_type_probe", pymizu_buffer_type_probe, METH_VARARGS,
   buffer_type_probe_doc},
  {"_pool_new", (PyCFunction)(void (*)(void)) pymizu_pool_new,
   METH_VARARGS | METH_KEYWORDS, pool_new_doc},
  {"_pool_attach", (PyCFunction) pymizu_pool_attach, METH_O, pool_attach_doc},
  {"_pool_worker_join", (PyCFunction)(void (*)(void))
   pymizu_pool_worker_join, METH_VARARGS | METH_KEYWORDS,
   pool_worker_join_doc},
  {"_task_frame", (PyCFunction)(void (*)(void)) pymizu_task_frame,
   METH_FASTCALL, task_frame_doc},
  {"_frame_input", (PyCFunction)(void (*)(void)) pymizu_frame_input,
   METH_FASTCALL, frame_input_doc},
  {"_region_zc", pymizu_region_zc, METH_O, region_zc_doc},
  {"_call_frame", (PyCFunction)(void (*)(void)) pymizu_call_frame,
   METH_FASTCALL, call_frame_doc},
  {"_runner_frame", (PyCFunction)(void (*)(void)) pymizu_runner_frame,
   METH_FASTCALL, runner_frame_doc},
  {"_map_result", (PyCFunction)(void (*)(void)) pymizu_map_result,
   METH_FASTCALL, map_result_doc},
  {"_batch_result", (PyCFunction)(void (*)(void)) pymizu_batch_result,
   METH_FASTCALL, batch_result_doc},
  {"_write_task", (PyCFunction)(void (*)(void)) pymizu_write_task,
   METH_FASTCALL, write_task_doc},
  {"_map_desc_write", (PyCFunction)(void (*)(void)) pymizu_map_desc_write,
   METH_FASTCALL, map_desc_write_doc},
  {"_map_desc_read", pymizu_map_desc_read, METH_O, map_desc_read_doc},
  {"_write_runner", (PyCFunction)(void (*)(void)) pymizu_write_runner,
   METH_FASTCALL, write_runner_doc},
  {"_runner_gen_pack", (PyCFunction)(void (*)(void)) pymizu_runner_gen_pack,
   METH_FASTCALL, NULL},
  {"_runner_gen_unpack", pymizu_runner_gen_unpack, METH_O, NULL},
  {"_read_task", pymizu_read_task, METH_O, read_task_doc},
  {"_read_stream", pymizu_read_stream, METH_O, read_stream_doc},
  {"_codec_stream", pymizu_codec_stream, METH_O, codec_stream_doc},
  {"_write_stream", pymizu_write_stream, METH_O, write_stream_doc},
  {"_write_err", (PyCFunction)(void (*)(void)) pymizu_write_err,
   METH_VARARGS | METH_KEYWORDS, write_err_doc},
  {"is_sentinel", pymizu_is_sentinel, METH_O, is_sentinel_doc},
  {"_debug_export_spans", (PyCFunction) pymizu_debug_export_spans,
   METH_NOARGS, debug_export_spans_doc},
  {"_view_check", (PyCFunction) pymizu_view_check, METH_O, view_check_doc},
  {"_factor_register", (PyCFunction) pymizu_factor_register, METH_O,
   factor_register_doc},
  {"_factor_codes", (PyCFunction) pymizu_factor_codes, METH_VARARGS,
   factor_codes_doc},
  {"_factor_arrow", (PyCFunction) pymizu_factor_arrow, METH_VARARGS,
   factor_arrow_doc},
  {"_abi_version", (PyCFunction) pymizu_abi_version, METH_NOARGS, abi_version_doc},
  {"prune", (PyCFunction) pymizu_prune, METH_NOARGS, prune_doc},
  {"_tune_malloc", (PyCFunction) pymizu_tune_malloc, METH_NOARGS,
   tune_malloc_doc},
#ifdef MIZU_TEST_HOOKS
  {"_test_fail", pymizu_test_fail, METH_O, NULL},
  {"_test_fail_hits", pymizu_test_fail_hits, METH_O, NULL},
  {"_test_pv_release", pymizu_test_pv_release, METH_NOARGS, NULL},
  {"_test_r_attrs_early", pymizu_test_r_attrs_early, METH_O, NULL},
  {"_test_assert_no_eval", pymizu_test_assert_no_eval, METH_NOARGS, NULL},
  {"_test_assert_fail", pymizu_test_assert_fail, METH_NOARGS, NULL},
  {"_test_codec_fill", pymizu_test_codec_fill, METH_VARARGS, NULL},
  {"_test_task_frame_fill", pymizu_test_task_frame_fill, METH_VARARGS, NULL},
  {"_test_mapres_fill", pymizu_test_mapres_fill, METH_VARARGS, NULL},
  {"_test_ix_fill", pymizu_test_ix_fill, METH_VARARGS, NULL},
  {"_test_ix_runner_fill", pymizu_test_ix_runner_fill, METH_VARARGS, NULL},
  {"_test_ix_attr_fill", pymizu_test_ix_attr_fill, METH_VARARGS, NULL},
  {"_test_ix_geometry", pymizu_test_ix_geometry, METH_VARARGS, NULL},
  {"_test_ix_nd_geometry", pymizu_test_ix_nd_geometry, METH_VARARGS, NULL},
  {"_test_ix_np_fill", pymizu_test_ix_np_fill, METH_VARARGS, NULL},
  {"_test_fc_err_reraise", pymizu_test_fc_err_reraise, METH_NOARGS, NULL},
#endif
  {NULL, NULL, 0, NULL}
};

PyDoc_STRVAR(pymizu_module_doc,
"Thread-speed async and parallel Python over shared memory\n\
(the libmizu core, compiled in).");

static struct PyModuleDef pymizu_module = {
  PyModuleDef_HEAD_INIT, "_pymizu", pymizu_module_doc, -1, pymizu_methods,
  NULL, NULL, NULL, NULL
};

static int add_exception(PyObject *m, PyObject **slot, const char *name,
                         PyObject *base, PyObject *base2, const char *doc) {
  PyObject *dict = PyDict_New();
  PyObject *docstr = PyUnicode_FromString(doc);
  if (dict == NULL || docstr == NULL) {
    Py_XDECREF(dict);
    Py_XDECREF(docstr);
    return -1;
  }
  int rc = PyDict_SetItemString(dict, "__doc__", docstr);
  Py_DECREF(docstr);
  /* a second base gives the class a stdlib-interop home
     (ShmError is an OSError, SubmitTimeoutError a TimeoutError) */
  PyObject *bases = NULL;
  if (rc == 0 && base2 != NULL) {
    bases = PyTuple_Pack(2, base, base2);
    if (bases == NULL) rc = -1;
  }
  if (rc == 0)
    *slot = PyErr_NewException(name, bases != NULL ? bases : base, dict);
  Py_XDECREF(bases);
  Py_DECREF(dict);
  if (rc != 0 || *slot == NULL) return -1;
  const char *dot = strchr(name, '.');
  return PyModule_AddObject(m, dot != NULL ? dot + 1 : name, *slot);
}

static int add_constants(PyObject *m) {
#define PYMIZU_ADD_INT_CONSTANT(c) \
  if (PyModule_AddIntConstant(m, #c, c) < 0) return -1
  PYMIZU_ADD_INT_CONSTANT(MIZU_ABI_VERSION);
  PYMIZU_ADD_INT_CONSTANT(MIZU_KIND_INLINE);
  PYMIZU_ADD_INT_CONSTANT(MIZU_KIND_ARENA);
  PYMIZU_ADD_INT_CONSTANT(MIZU_KIND_SHM_RAW);
  PYMIZU_ADD_INT_CONSTANT(MIZU_KIND_RAWVEC);
  PYMIZU_ADD_INT_CONSTANT(MIZU_KIND_SHM_VEC);
  PYMIZU_ADD_INT_CONSTANT(MIZU_KIND_REF);
  PYMIZU_ADD_INT_CONSTANT(MIZU_KIND_NIL);
  PYMIZU_ADD_INT_CONSTANT(MIZU_KIND_STR1);
  PYMIZU_ADD_INT_CONSTANT(MIZU_KIND_RAWSPILL);
  PYMIZU_ADD_INT_CONSTANT(MIZU_CAP_MIZS);
  PYMIZU_ADD_INT_CONSTANT(MIZU_CAP_ATTRS);
  PYMIZU_ADD_INT_CONSTANT(MIZU_CAP_MIZL);
  PYMIZU_ADD_INT_CONSTANT(MIZU_CAP_TASKREF);
  PYMIZU_ADD_INT_CONSTANT(MIZU_CAP_MIZL_REF);
  PYMIZU_ADD_INT_CONSTANT(MIZU_CAP_MIZL_TSN);
  PYMIZU_ADD_INT_CONSTANT(MIZU_CAP_MIZL_U64V);
  PYMIZU_ADD_INT_CONSTANT(MIZU_CAP_LABELED);
  PYMIZU_ADD_INT_CONSTANT(MIZU_CAP_ORDERED);
  PYMIZU_ADD_INT_CONSTANT(MIZU_CAP_LABELED_STR);
  PYMIZU_ADD_INT_CONSTANT(MIZU_CAP_LABELED_FACTOR);
  PYMIZU_ADD_INT_CONSTANT(MIZU_CAP_MIZT);
  PYMIZU_ADD_INT_CONSTANT(MIZU_LANG_NONE);
  PYMIZU_ADD_INT_CONSTANT(MIZU_LANG_BYTES);
  PYMIZU_ADD_INT_CONSTANT(MIZU_LANG_R);
  PYMIZU_ADD_INT_CONSTANT(MIZU_LANG_PYTHON);
  PYMIZU_ADD_INT_CONSTANT(MIZU_TYPE_LGL);
  PYMIZU_ADD_INT_CONSTANT(MIZU_TYPE_INT);
  PYMIZU_ADD_INT_CONSTANT(MIZU_TYPE_REAL);
  PYMIZU_ADD_INT_CONSTANT(MIZU_TYPE_CPLX);
  PYMIZU_ADD_INT_CONSTANT(MIZU_TYPE_STR);
  PYMIZU_ADD_INT_CONSTANT(MIZU_TYPE_VEC);
  PYMIZU_ADD_INT_CONSTANT(MIZU_TYPE_RAW);
  PYMIZU_ADD_INT_CONSTANT(MIZU_TYPE_INT64);
  PYMIZU_ADD_INT_CONSTANT(MIZU_TYPE_TENSOR);
  PYMIZU_ADD_INT_CONSTANT(MIZU_ZC_FLOOR);
  PYMIZU_ADD_INT_CONSTANT(MIZU_ZC_FLOOR_RAW);
  PYMIZU_ADD_INT_CONSTANT(MIZU_NAME_MAX);
  PYMIZU_ADD_INT_CONSTANT(MIZU_HEADER_SIZE);
  PYMIZU_ADD_INT_CONSTANT(MIZU_POOL_SLOT_MIN);
  PYMIZU_ADD_INT_CONSTANT(MIZU_OPEN_CACHE_MAX);
  PYMIZU_ADD_INT_CONSTANT(MIZU_DROP_SOURCE);
  PYMIZU_ADD_INT_CONSTANT(MIZU_CODEC_MAGIC);
  PYMIZU_ADD_INT_CONSTANT(MIZU_PYMIZU_CODEC_MAGIC);
  PYMIZU_ADD_INT_CONSTANT(MIZU_PYMIZU_BUNDLE_MAGIC);
  PYMIZU_ADD_INT_CONSTANT(MIZU_PYMIZU_PICKLE_MAGIC);
  PYMIZU_ADD_INT_CONSTANT(MIZU_MORSEL_X_DESC);
  PYMIZU_ADD_INT_CONSTANT(MIZU_MORSEL_X_RAW);
  PYMIZU_ADD_INT_CONSTANT(MIZU_MORSEL_IDLE);
  PYMIZU_ADD_INT_CONSTANT(MIZU_MORSEL_RUNNING);
  PYMIZU_ADD_INT_CONSTANT(MIZU_MORSEL_ABANDONED);
  PYMIZU_ADD_INT_CONSTANT(MIZU_MORSEL_BATCH_CAP);
  PYMIZU_ADD_INT_CONSTANT(MIZU_ZC_FLAG_REFHELD);
  PYMIZU_ADD_INT_CONSTANT(MIZU_ENTRY_RUNNER);
  PYMIZU_ADD_INT_CONSTANT(MIZU_PY_CAPS);
  PYMIZU_ADD_INT_CONSTANT(MIZU_INTEROP_MAGIC);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_DEPTH_MAX);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TAG_NIL);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TAG_LGL1);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TAG_INT);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TAG_REAL);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TAG_STR);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TAG_BYTES);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TAG_LGLV);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TAG_INTV);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TAG_REALV);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TAG_CPLXV);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TAG_RAWV);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TAG_STRV);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TAG_LIST);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TAG_DICT);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TAG_I64V);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TAG_ATTR);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TAG_CPLX);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TAG_ERR);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TAG_TASK);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TAG_REF);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TAG_TENSOR);
  PYMIZU_ADD_INT_CONSTANT(MIZU_MIZL_TAG_REMOTE);
  PYMIZU_ADD_INT_CONSTANT(MIZU_REF_ID_MAX);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TASK_OFF_TAG);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TASK_OFF_TARGET);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TASK_OFF_KIND);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TASK_NAME);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TASK_SOURCE);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TASK_RUNNER);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_TASK_KIND_N);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_RUNNER_GEN_SHIFT);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_ERR_HAS_INDEX);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_ERR_OVERHEAD);
  PYMIZU_ADD_INT_CONSTANT(MIZU_IX_ERR_TYPE_SHARE);
  if (PyModule_AddIntConstant(m, "MIZU_SLOT_HDR_SIZE",
                              sizeof(mizu_slot_hdr)) < 0 ||
      PyModule_AddIntConstant(m, "MIZU_RS_HDR_SIZE",
                              sizeof(mizu_rs_hdr)) < 0 ||
      PyModule_AddIntConstant(m, "MIZU_ENTRY_HDR_SIZE",
                              sizeof(mizu_entry_hdr)) < 0)
    return -1;
  PYMIZU_ADD_INT_CONSTANT(PYMIZU_CODEC_MAXDEPTH);
  PYMIZU_ADD_INT_CONSTANT(PYMIZU_CODEC_CAP);
  PYMIZU_ADD_INT_CONSTANT(PYMIZU_CODEC_SEEN_INLINE);
  PYMIZU_ADD_INT_CONSTANT(PYMIZU_REF_HOPS);
  PYMIZU_ADD_INT_CONSTANT(PYMIZU_MAP_STACK_PLAN_MAX);
  PYMIZU_ADD_INT_CONSTANT(PYMIZU_TF_LEAVES_SEED);
  PYMIZU_ADD_INT_CONSTANT(PYMIZU_PV_MAX);
  PYMIZU_ADD_INT_CONSTANT(MIZU_EXIT_SHUTDOWN);
  PYMIZU_ADD_INT_CONSTANT(MIZU_EXIT_OWNER_GONE);
  PYMIZU_ADD_INT_CONSTANT(MIZU_EXIT_RETIRED);
  PYMIZU_ADD_INT_CONSTANT(MIZU_EXIT_ERROR);
  PYMIZU_ADD_INT_CONSTANT(PYMIZU_EXEC_FAIL_NONE);
  PYMIZU_ADD_INT_CONSTANT(PYMIZU_EXEC_FAIL_DECODE);
  PYMIZU_ADD_INT_CONSTANT(PYMIZU_EXEC_FAIL_GONE);
#undef PYMIZU_ADD_INT_CONSTANT
  PyObject *target = PyFloat_FromDouble(MIZU_MORSEL_T_TARGET);
  if (target == NULL) return -1;
  if (PyModule_AddObject(m, "MIZU_MORSEL_T_TARGET", target) < 0) {
    Py_DECREF(target);
    return -1;
  }
  PyObject *ident = PyLong_FromUnsignedLongLong(MIZU_PY_IDENT);
  if (ident == NULL) return -1;
  if (PyModule_AddObject(m, "MIZU_PY_IDENT", ident) < 0) {
    Py_DECREF(ident);
    return -1;
  }
  return 0;
}

PyMODINIT_FUNC
PyInit__pymizu(void)
{
  if (PyType_Ready(&MizuSentinelType) < 0) return NULL;
  if (PyType_Ready(&MizuCaughtType) < 0) return NULL;
  if (PyType_Ready(&MizuChannelType) < 0) return NULL;
  if (PyType_Ready(&MizuPoolType) < 0) return NULL;
  if (PyType_Ready(&MizuTaskType) < 0) return NULL;
  if (PyType_Ready(&MizuShmViewType) < 0) return NULL;
  if (PyType_Ready(&MizuShmStrViewType) < 0) return NULL;
  if (PyType_Ready(&MizuShmOwnerType) < 0) return NULL;
  if (PyType_Ready(&MizuShmLoanType) < 0) return NULL;
  MizuTaskFrameType.tp_base = &PyTuple_Type;
  if (PyType_Ready(&MizuTaskFrameType) < 0) return NULL;
  if (PyType_Ready(&MizuBufferIterType) < 0) return NULL;
  MizuCallFrameType.tp_base = &PyTuple_Type;
  if (PyType_Ready(&MizuCallFrameType) < 0) return NULL;
  MizuRunnerFrameType.tp_base = &PyTuple_Type;
  if (PyType_Ready(&MizuRunnerFrameType) < 0) return NULL;
  MizuMapResultType.tp_base = &PyTuple_Type;
  if (PyType_Ready(&MizuMapResultType) < 0) return NULL;

  PyObject *pickler = PyImport_ImportModule("pickle");
  if (pickler == NULL) return NULL;
  mizu_loads = PyObject_GetAttrString(pickler, "loads");
  Py_DECREF(pickler);
  if (mizu_loads == NULL) return NULL;
  mizu_pickle_proto = PyLong_FromLong(PYMIZU_PICKLE_PROTO);
  mizu_pickle_proto5 = PyLong_FromLong(PYMIZU_BUNDLE_PROTO);
  if (mizu_pickle_proto == NULL || mizu_pickle_proto5 == NULL) return NULL;

  mizu_py_str_arrow_c_array = PyUnicode_InternFromString("__arrow_c_array__");
  mizu_py_str_arrow_c_stream =
    PyUnicode_InternFromString("__arrow_c_stream__");
  mizu_py_str_module = PyUnicode_InternFromString("__module__");
  mizu_py_str_qualname = PyUnicode_InternFromString("__qualname__");
  mizu_py_str_cloudpickle = PyUnicode_InternFromString("cloudpickle");
  mizu_py_str_base = PyUnicode_InternFromString("base");
  mizu_py_str_dtype = PyUnicode_InternFromString("dtype");
  mizu_py_str_fortran = PyUnicode_InternFromString("F");
  mizu_py_str_str = PyUnicode_InternFromString("str");
  mizu_py_str_view = PyUnicode_InternFromString("view");
  mizu_py_str_empty = PyUnicode_InternFromString("empty");
  mizu_py_str_timeout = PyUnicode_InternFromString("timeout");
  mizu_py_str_payload = PyUnicode_InternFromString("payload");
  mizu_py_str_payloads = PyUnicode_InternFromString("payloads");
  mizu_py_str_tasks = PyUnicode_InternFromString("tasks");
  mizu_py_str_slots = PyUnicode_InternFromString("slots");
  mizu_py_str_n = PyUnicode_InternFromString("n");
  mizu_py_str_buffer_callback = PyUnicode_InternFromString("buffer_callback");
  mizu_py_str_buffers = PyUnicode_InternFromString("buffers");
  if (mizu_py_str_buffer_callback != NULL)
    mizu_pickle_buffer_callback_kw =
      PyTuple_Pack(1, mizu_py_str_buffer_callback);
  if (mizu_py_str_buffers != NULL)
    mizu_pickle_buffers_kw = PyTuple_Pack(1, mizu_py_str_buffers);
  mizu_py_dt_float64 = PyUnicode_FromString("float64");
  mizu_py_dt_int32 = PyUnicode_FromString("int32");
  mizu_py_dt_int64 = PyUnicode_FromString("int64");
  mizu_py_dt_complex128 = PyUnicode_FromString("complex128");
  mizu_py_dt_uint8 = PyUnicode_FromString("uint8");
  mizu_py_dt_uint64 = PyUnicode_FromString("uint64");
  mizu_py_dt_bool = PyUnicode_FromString("bool");
  if (mizu_py_str_arrow_c_array == NULL ||
      mizu_py_str_arrow_c_stream == NULL ||
      mizu_py_str_module == NULL || mizu_py_str_qualname == NULL ||
      mizu_py_str_cloudpickle == NULL || mizu_py_str_base == NULL ||
      mizu_py_str_dtype == NULL ||
      mizu_py_str_fortran == NULL ||
      mizu_py_str_str == NULL || mizu_py_str_view == NULL ||
      mizu_py_str_empty == NULL ||
      mizu_py_str_timeout == NULL || mizu_py_str_payload == NULL ||
      mizu_py_str_payloads == NULL || mizu_py_str_tasks == NULL ||
      mizu_py_str_slots == NULL || mizu_py_str_n == NULL ||
      mizu_py_str_buffer_callback == NULL || mizu_py_str_buffers == NULL ||
      mizu_pickle_buffer_callback_kw == NULL || mizu_pickle_buffers_kw == NULL ||
      mizu_py_dt_float64 == NULL || mizu_py_dt_int32 == NULL ||
      mizu_py_dt_int64 == NULL || mizu_py_dt_complex128 == NULL ||
      mizu_py_dt_uint8 == NULL || mizu_py_dt_uint64 == NULL ||
      mizu_py_dt_bool == NULL)
    return NULL;

  PyObject *m = PyModule_Create(&pymizu_module);
  if (m == NULL) return NULL;
  if (add_constants(m) < 0) {
    Py_DECREF(m);
    return NULL;
  }

  SentFull = sentinel_new("FULL");
  SentTimeout = sentinel_new("TIMEOUT");
  SentClosed = sentinel_new("CLOSED");
  SentGone = sentinel_new("PEER_GONE");
  if (SentFull == NULL || SentTimeout == NULL || SentClosed == NULL ||
      SentGone == NULL ||
      PyModule_AddObject(m, "FULL", SentFull) < 0 ||
      PyModule_AddObject(m, "TIMEOUT", SentTimeout) < 0 ||
      PyModule_AddObject(m, "CLOSED", SentClosed) < 0 ||
      PyModule_AddObject(m, "PEER_GONE", SentGone) < 0) {
    Py_DECREF(m);
    return NULL;
  }

  if (add_exception(m, &MizuError, "pymizu.MizuError", PyExc_Exception,
                    NULL,
                    "Base class for all pymizu errors.") < 0 ||
      add_exception(m, &MizuStartupError, "pymizu.StartupError", MizuError,
                    NULL,
                    "A channel peer or pool worker failed to attach within "
                    "the startup timeout.") < 0 ||
      add_exception(m, &MizuShmError, "pymizu.ShmError", MizuError,
                    PyExc_OSError,
                    "A shared-memory region operation failed. Also an "
                    "OSError: the failure is at the OS layer. Carries a "
                    "'bytes' attribute: the requested size of a region "
                    "that was not created, None when a region was not "
                    "opened.") < 0 ||
      add_exception(m, &MizuSubmitTimeoutError, "pymizu.SubmitTimeoutError",
                    MizuError, PyExc_TimeoutError,
                    "Pool.submit() timed out waiting for injection-ring "
                    "space. Also a TimeoutError.") < 0 ||
      add_exception(m, &MizuSlotsExhaustedError, "pymizu.SlotsExhaustedError",
                    MizuError, NULL,
                    "Pool.submit() found no free result slot: too many "
                    "outstanding (uncollected) tasks.") < 0 ||
      add_exception(m, &MizuStoppedError, "pymizu.StoppedError", MizuError,
                    NULL,
                    "The pool is stopped; no further submission is "
                    "possible.") < 0 ||
      add_exception(m, &MizuCancelledError, "pymizu.CancelledError",
                    MizuError, NULL,
                    "The task was cancelled before it ran.") < 0 ||
      add_exception(m, &MizuWorkerDiedError, "pymizu.WorkerDiedError",
                    MizuError, NULL,
                    "The executing worker died mid-task. Carries 'slot' "
                    "and 'pid' attributes identifying the worker.") < 0 ||
      add_exception(m, &MizuTaskLostError, "pymizu.TaskLostError", MizuError,
                    NULL,
                    "The task's payload region vanished or could not be "
                    "read before any worker ran it. No worker died.") < 0 ||
      add_exception(m, &MizuTaskError, "pymizu.TaskError", MizuError,
                    NULL,
                    "The task callable raised. Carries 'remote_type' and "
                    "'detail' attributes describing the "
                    "worker-side exception.") < 0 ||
      add_exception(m, &MizuDeclinedError, "pymizu.DeclinedError",
                    PyExc_TypeError, NULL,
                    "A send on a foreign-language channel of a value "
                    "outside the portable interchange subset. Carries "
                    "'path' and 'reason' attributes ('reason' includes "
                    "the one-line rewrite guidance for the value).") < 0 ||
      add_exception(m, &MizuForeignPayloadError, "pymizu.ForeignPayloadError",
                    MizuError, NULL,
                    "A received payload in a language-private or "
                    "unrecognized format: the peer sent a value outside the "
                    "portable interchange subset. The message is consumed, "
                    "so the ring is never blocked, and under recv_async() "
                    "only the Future waiting on that message rejects.") < 0 ||
      add_exception(m, &MizuConcurrentUseError, "pymizu.ConcurrentUseError",
                    MizuError, NULL,
                    "A verb ran concurrently with another verb in the "
                    "same handle role: each handle role is confined to "
                    "one thread at a time (libmizu 'Handle threading').") < 0) {
    Py_DECREF(m);
    return NULL;
  }

  /* the open-failure default: 'bytes' reads None unless a create site set
     the requested size on the instance (mizu's NA, mirrored) */
  if (PyObject_SetAttrString(MizuShmError, "bytes", Py_None) < 0) {
    Py_DECREF(m);
    return NULL;
  }

  if (PyModule_AddObject(m, "_Channel", (PyObject *) &MizuChannelType) < 0 ||
      PyModule_AddObject(m, "_Pool", (PyObject *) &MizuPoolType) < 0 ||
      PyModule_AddObject(m, "_Task", (PyObject *) &MizuTaskType) < 0 ||
      PyModule_AddObject(m, "Sentinel", (PyObject *) &MizuSentinelType) < 0 ||
      PyModule_AddStringConstant(m, "_core_version",
                                 MIZU_VERSION_STRING) < 0 ||
      mizu_py_map_register(m, MizuError, MizuShmError) < 0 ||
      mizu_py_interop_register(m, MizuError, MizuDeclinedError) < 0 ||
      mizu_py_layout_register(m, MizuError) < 0 ||
      mizu_py_tensor_register(m, MizuError) < 0) {
    Py_DECREF(m);
    return NULL;
  }
  notify_trampoline = PyCFunction_New(&notify_trampoline_def, NULL);
  if (notify_trampoline == NULL) {
    Py_DECREF(m);
    return NULL;
  }
  /* the watches ride the core's listener thread: stop them all before
     the interpreter goes down (a late callback would wake a dead loop) */
  Py_AtExit(notify_fini);
  return m;
}
