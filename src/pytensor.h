/* pytensor.h — dense tensors (MIZT): tensor.c's interface to _pymizu.c and
 * interop.c, and the view-layer wrappers it needs from _pymizu.c. */

#ifndef PYMIZU_TENSOR_H
#define PYMIZU_TENSOR_H

#include "pyinterop.h"

#define PYMIZU_REF_PATH_MAX 128

MIZU_STATIC_ASSERT(sizeof(Py_ssize_t) == sizeof(int64_t),
                   "tensor extents are 64-bit on every supported platform");
MIZU_STATIC_ASSERT(MIZU_NAME_MAX + PYMIZU_REF_PATH_MAX <= MIZU_REF_ID_MAX,
                   "a region name and a path fit one identifier");

/* One tensor ready to stage: its wire descriptor, the source bytes, and
   whatever keeps those bytes alive until mizu_py_tensor_src_clear. A source
   whose strided span exceeds its dense bytes is gathered compact on write,
   so the wire never carries more than numel * itemsize. */
typedef struct {
  mizu_tensor_desc desc;
  int64_t shape[MIZU_TENSOR_NDIM_MAX];
  int64_t strides[MIZU_TENSOR_NDIM_MAX];   /* the source's, in elements */
  const uint8_t *data;
  size_t itemsize;
  int64_t numel;
  int64_t span;       /* data bytes on the wire */
  size_t total;       /* the wire layout's exact size */
  int gather;
  void *managed;      /* a consumed DLPack capsule's payload */
  Py_buffer view;
  int has_view;
  PyObject *keep;
  const char *why;    /* the decline reason, a static string */
} mizu_py_tensor_src;

/* A live view's identifier, not NUL-terminated, the region it names, the
   home of the object that is sent (0 keeps the layout's), and the layout's. */
typedef struct {
  mizu_shm *shm;
  uint8_t len;
  uint8_t home;
  uint8_t layout_home;
  char id[MIZU_REF_ID_MAX];
} mizu_py_tensor_ref;

/* Whether a reference with no home field still arrives as the type sent. */
static inline int mizu_py_tensor_ref_keeps_home(
  const mizu_py_tensor_ref *ref) {
  return ref->home == MIZU_TENSOR_HOME_NONE || ref->home == ref->layout_home;
}

/* 1 when torch is loaded, so a value can hold a torch.Tensor. */
int mizu_py_torch_present(void);

/* 1 when obj's type is exactly torch.Tensor. The type resolves from
   sys.modules, never by import. */
int mizu_py_torch_exact(PyObject *obj);

int mizu_py_tensor_view_check(PyObject *obj);

/* What a writer accepts as a tensor. */
enum {
  PY_TENSOR_VIEW = 1,    /* an exact _TensorView */
  PY_TENSOR_TORCH = 2,   /* an exact torch.Tensor */
  PY_TENSOR_DLPACK = 4,  /* any __dlpack__ producer, torch.Tensor included,
                            that exports neither a buffer nor Arrow */
  PY_TENSOR_BUFFER = 8   /* an exact ndarray or memoryview over a live view's
                            exact bytes: by reference or not a tensor */
};

typedef enum {
  PY_TENSOR_KIND_NONE,      /* not a tensor under accept */
  PY_TENSOR_KIND_REF,       /* ref is filled and src is built */
  PY_TENSOR_KIND_VALUE,     /* src is built */
  PY_TENSOR_KIND_DECLINED,  /* src->why is set, no exception */
  PY_TENSOR_KIND_RAISED     /* the producer's exception is set */
} mizu_py_tensor_kind;

/* Whether obj is a tensor for a peer with caps, and how it crosses. The
   caller clears a built src. A NULL ref asks for the value alone. A producer
   is not called for a peer that reads no tensors. */
mizu_py_tensor_kind mizu_py_tensor_classify(PyObject *obj, unsigned accept,
                                            uint32_t caps,
                                            mizu_py_tensor_src *src,
                                            mizu_py_tensor_ref *ref);

/* The sources of one value's tensors, in walk order, held from the first walk
   that builds them, so a value that is sized, then written, exports each
   tensor once and both walks see the same bytes. */
struct mizu_py_tensor_walk_s {
  struct mizu_py_tensor_held_s *head;
  struct mizu_py_tensor_held_s **at;   /* the running walk's place */
  mizu_py_tensor_src last;             /* a source that is not held */
  int has_last;
};

void mizu_py_tensor_walk_init(mizu_py_tensor_walk *w);
/* Every walk of the value starts here. */
void mizu_py_tensor_walk_rewind(mizu_py_tensor_walk *w);
void mizu_py_tensor_walk_clear(mizu_py_tensor_walk *w);
/* mizu_py_tensor_classify for the walk's next tensor. The walk owns *src,
   which is good until the next call. An object other than the one the last
   walk met here is classified afresh. */
mizu_py_tensor_kind mizu_py_tensor_walk_next(mizu_py_tensor_walk *w,
                                             PyObject *obj, unsigned accept,
                                             uint32_t caps,
                                             const mizu_py_tensor_src **src,
                                             mizu_py_tensor_ref *ref);

/* A buffer as a source: 0 built, -1 no MIZT form, with src->why set. It
   borrows v unless the caller hands it over with adopt. */
int mizu_py_tensor_src_buffer(const Py_buffer *v, mizu_py_tensor_src *src);
void mizu_py_tensor_src_adopt(mizu_py_tensor_src *src, const Py_buffer *v);
/* src moved into its own PyMem block; NULL, with src cleared, on failure. */
mizu_py_tensor_src *mizu_py_tensor_src_own(mizu_py_tensor_src *src);
void mizu_py_tensor_src_clear(mizu_py_tensor_src *src);
void mizu_py_tensor_src_fill(uint8_t *dst, const mizu_py_tensor_src *src);

/* Both carriers: a region past the zero-copy gate, else the 0x14 stream.
   PY_STAGE_DECLINE when caps lacks MIZU_CAP_MIZT; nothing is staged then. */
mizu_py_stage_rc mizu_py_tensor_stage(const mizu_py_tensor_src *src,
                                      mizu_slot_hdr *hdr, uint8_t *payload,
                                      uint32_t inline_max, mizu_handle *h,
                                      uint32_t caps);

/* The 0x14 leaf of an 'I' stream: a NULL dst sizes. */
size_t mizu_py_tensor_ix_put(uint8_t *dst, const mizu_py_tensor_src *src);

/* src as one MIZT region in the stage's spill checkout, retained. NULL with
   nothing checked out on a decline. */
mizu_shm *mizu_py_tensor_region_stage(const mizu_py_tensor_src *src,
                                      mizu_handle *h);

/* The region-backed views with elements that are alive in this process. */
size_t mizu_py_tensor_live(void);

/* REF with the sender's object pinned until consumer-done. PY_STAGE_DECLINE
   when the identifier does not fit the slot. */
mizu_py_stage_rc mizu_py_tensor_stage_ref(const mizu_py_tensor_ref *ref,
                                          PyObject *pin, mizu_slot_hdr *hdr,
                                          uint8_t *payload,
                                          uint32_t inline_max, mizu_handle *h);

/* The region-backed view over a validated layout inside owner's mapping.
   With loan NULL the view takes over the caller's counted add on success;
   with a loan it holds the tree's anchor. NULL with an exception. */
PyObject *mizu_py_tensor_view_region(PyObject *owner, PyObject *loan,
                                     const uint8_t *layout,
                                     const mizu_mizt_geom *g);

/* The stream carrier's view: the data span copied into aligned owned
   storage. *used takes the layout's total. NULL with an exception. */
PyObject *mizu_py_tensor_view_stream(const uint8_t *layout, size_t size,
                                     size_t *used);

/* The wrap policy over a view: numpy for a numpy home, torch when loaded or
   named by the home byte, numpy, then the view. Steals the reference. */
PyObject *mizu_py_tensor_home_steal(PyObject *view);

int mizu_py_tensor_register(PyObject *m, PyObject *mizu_error);

// What tensor.c calls in _pymizu.c ---------------------------------------------

mizu_shm *mizu_py_owner_shm(PyObject *owner);
void mizu_py_view_owner_release(PyObject *owner, PyObject *loan, long pid);

/* A tensor by identifier: a MIZT region's name, or name[i,j] ending at a
   list-layout tensor leaf. A nonzero home overrides the layout's. Any other
   target, or a home past the last, is corrupt. */
PyObject *mizu_py_view_resolve_tensor(const char *id, size_t id_len,
                                      uint8_t home, mizu_read_ctx *ctx);

// What tensor.c calls in interop.c ---------------------------------------------

/* DeclinedError for a top-level value, in the 'I' writer's wording. */
void mizu_py_decline_value(const char *reason);

#endif
