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

/* A live view's identifier, not NUL-terminated, the region it names, and the
   home of the object that is sent (0 keeps the layout's). */
typedef struct {
  mizu_shm *shm;
  uint8_t len;
  uint8_t home;
  char id[MIZU_REF_ID_MAX];
} mizu_py_tensor_ref;

/* 1 when obj's type is exactly torch.Tensor. The type resolves from
   sys.modules, never by import. */
int mizu_py_torch_exact(PyObject *obj);

/* 1 with a new reference to obj's __dlpack__ when obj is a DLPack producer
   that exports neither a buffer nor Arrow, 0 otherwise. Never leaves an
   exception set. */
int mizu_py_dlpack_probe(PyObject *obj, PyObject **meth);

int mizu_py_tensor_view_check(PyObject *obj);

/* The source builders. 0 built (the caller clears it); -1 no MIZT form, with
   src->why set and no exception; 1 the producer's own exception is set.
   The buffer form borrows v unless the caller hands it over with adopt. */
int mizu_py_tensor_src_dlpack(PyObject *obj, PyObject *meth, int home,
                              mizu_py_tensor_src *src);
int mizu_py_tensor_src_buffer(const Py_buffer *v, mizu_py_tensor_src *src);
void mizu_py_tensor_src_adopt(mizu_py_tensor_src *src, const Py_buffer *v);
int mizu_py_tensor_src_view(PyObject *view, mizu_py_tensor_src *src);
/* An exact _TensorView, or a DLPack producer through its bound __dlpack__
   (NULL looks it up). */
int mizu_py_tensor_src_object(PyObject *obj, PyObject *dlpack,
                              mizu_py_tensor_src *src);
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

/* The by-reference verdict: 1 when src is the exact bytes and geometry of a
   live region-backed view and caps admits its identifier, written to ref. */
int mizu_py_tensor_ref_id(const mizu_py_tensor_src *src, uint32_t caps,
                          mizu_py_tensor_ref *ref);

/* The same verdict for an arbitrary object: an exact _TensorView, an exact
   torch.Tensor, or an exact ndarray or memoryview over a view's bytes. */
int mizu_py_tensor_ref_probe(PyObject *obj, uint32_t caps,
                             mizu_py_tensor_ref *ref);

/* REF with the sender pinned until consumer-done: for a built source, and
   for an object probed as mizu_py_tensor_ref_probe does. PY_STAGE_DECLINE
   on a miss. */
mizu_py_stage_rc mizu_py_tensor_stage_ref(const mizu_py_tensor_src *src,
                                          PyObject *pin, mizu_slot_hdr *hdr,
                                          uint8_t *payload,
                                          uint32_t inline_max, mizu_handle *h,
                                          uint32_t caps);
mizu_py_stage_rc mizu_py_tensor_stage_relay(PyObject *obj, mizu_slot_hdr *hdr,
                                            uint8_t *payload,
                                            uint32_t inline_max,
                                            mizu_handle *h, uint32_t caps);

/* A flat MIZL whose n directory entries are tensor leaves in order: the
   exact region size (0 on overflow), then the write into a ZC checkout. */
size_t mizu_py_tensor_pack_size(mizu_py_tensor_src *const *srcs, size_t n);
int mizu_py_tensor_pack_write(uint8_t *base, size_t size,
                              mizu_py_tensor_src *const *srcs, size_t n);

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
