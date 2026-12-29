/* tensor.c — dense tensors (MIZT): the DLPack capsule helper, the region and
 * stream carriers, the live-view table behind by-reference relay, and the
 * _TensorView receive type with its wrap policy. The layout, its validators
 * and the region stager are the vendored core's (tensor.c there). */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <stdatomic.h>
#include <string.h>

#include "pytensor.h"
#ifdef MIZU_TEST_HOOKS
#include "test_hooks.h"
#endif

static PyObject *MizuErr;   /* pymizu.MizuError (incref'd at registration) */
static PyTypeObject MizuTensorViewType;

static PyObject *str_dlpack;        /* __dlpack__ */
static PyObject *str_torch;
static PyTypeObject *torch_tensor_type;
static PyObject *torch_from_dlpack;
static int torch_import_failed;
static PyObject *np_asarray;

// DLPack -------------------------------------------------------------------------

/* The unversioned "dltensor" payload of DLPack's stable C ABI. */
typedef struct {
  void *data;
  struct { int32_t device_type, device_id; } device;
  int32_t ndim;
  struct { uint8_t code, bits; uint16_t lanes; } dtype;
  int64_t *shape;
  int64_t *strides;
  uint64_t byte_offset;
} pymizu_dl_tensor;

typedef struct pymizu_dl_managed_s {
  pymizu_dl_tensor dl_tensor;
  void *manager_ctx;
  void (*deleter)(struct pymizu_dl_managed_s *self);
} pymizu_dl_managed;

MIZU_STATIC_ASSERT(sizeof(void *) == 8 &&
                   offsetof(pymizu_dl_tensor, device) == 8 &&
                   offsetof(pymizu_dl_tensor, ndim) == 16 &&
                   offsetof(pymizu_dl_tensor, dtype) == 20 &&
                   offsetof(pymizu_dl_tensor, shape) == 24 &&
                   offsetof(pymizu_dl_tensor, strides) == 32 &&
                   offsetof(pymizu_dl_tensor, byte_offset) == 40 &&
                   sizeof(pymizu_dl_tensor) == 48 &&
                   offsetof(pymizu_dl_managed, manager_ctx) == 48 &&
                   offsetof(pymizu_dl_managed, deleter) == 56,
                   "DLManagedTensor keeps its 64-bit ABI layout");

static const char dl_name[] = "dltensor";
static const char dl_used[] = "used_dltensor";

/* New reference, or NULL without an exception when torch is not loaded. */
static PyObject *torch_loaded(void) {
  PyObject *mod = PyDict_GetItemWithError(PyImport_GetModuleDict(), str_torch);
  if (mod == NULL || mod == Py_None) {
    PyErr_Clear();
    return NULL;
  }
  return Py_NewRef(mod);
}

int mizu_py_torch_exact(PyObject *obj) {
  PyTypeObject *tp = Py_TYPE(obj);
  if (torch_tensor_type != NULL) return tp == torch_tensor_type;
  /* torch.Tensor is a Python-level class: a static type is never it */
  if (!PyType_HasFeature(tp, Py_TPFLAGS_HEAPTYPE)) return 0;
  PyObject *mod = torch_loaded();
  if (mod == NULL) return 0;
  PyObject *t = PyObject_GetAttrString(mod, "Tensor");
  Py_DECREF(mod);
  if (t == NULL || !PyType_Check(t)) {
    Py_XDECREF(t);
    PyErr_Clear();   /* a torch still importing: resolve on a later send */
    return 0;
  }
  torch_tensor_type = (PyTypeObject *) t;
  return tp == torch_tensor_type;
}

int mizu_py_dlpack_probe(PyObject *obj, PyObject **meth) {
  *meth = NULL;
  if (PyObject_CheckBuffer(obj)) return 0;
  PyObject *names[2] = { mizu_py_str_arrow_c_array,
                         mizu_py_str_arrow_c_stream };
  for (int i = 0; i < 2; i++) {
    PyObject *arrow = NULL;
    const int has = mizu_py_get_optional_attr(obj, names[i], &arrow);
    Py_XDECREF(arrow);
    if (has != 0) {
      PyErr_Clear();
      return 0;
    }
  }
  if (mizu_py_get_optional_attr(obj, str_dlpack, meth) <= 0) {
    PyErr_Clear();
    return 0;
  }
  return 1;
}

// Sources ------------------------------------------------------------------------

static int src_decline(mizu_py_tensor_src *src, const char *why) {
  mizu_py_tensor_src_clear(src);
  src->why = why;
  return -1;
}

void mizu_py_tensor_src_clear(mizu_py_tensor_src *src) {
  if (src->managed != NULL) {
    pymizu_dl_managed *m = (pymizu_dl_managed *) src->managed;
    src->managed = NULL;
    if (m->deleter != NULL) m->deleter(m);
  }
  if (src->has_view) {
    src->has_view = 0;
    PyBuffer_Release(&src->view);
  }
  Py_CLEAR(src->keep);
}

/* Settle the wire form once code, bits, ndim, shape and the source strides
   (NULL for C-contiguous) are in: the dense size, the span, and under
   compact the verdict that a span past the dense bytes is gathered. */
static int src_settle(mizu_py_tensor_src *src, const int64_t *strides,
                      int compact) {
  src->desc.lanes = 1;
  src->desc.device_type = MIZU_DL_CPU;
  src->desc.shape = src->shape;
  src->desc.strides = NULL;
  int64_t dense = 0;
  const size_t dense_total = mizu_mizt_size(&src->desc, &dense);
  if (dense_total == 0)
    return src_decline(src, "a tensor of this dtype or shape has no "
                       "portable home");
  src->itemsize = (size_t) src->desc.bits / 8;
  src->numel = dense / (int64_t) src->itemsize;
  int64_t run = 1;
  for (uint32_t i = src->desc.ndim; i-- > 0;) {
    src->strides[i] = strides != NULL ? strides[i] : run;
    if (src->numel != 0) run *= src->shape[i];
  }
  src->span = dense;
  src->total = dense_total;
  if (strides == NULL) return 0;
  src->desc.strides = src->strides;
  int64_t span = 0;
  const size_t total = mizu_mizt_size(&src->desc, &span);
  if (total == 0)
    return src_decline(src, "a tensor with negative strides has no "
                       "portable home");
  if (compact && span > dense) {
    src->gather = 1;
    src->desc.strides = NULL;
  } else {
    src->span = span;
    src->total = total;
  }
  return 0;
}

int mizu_py_tensor_src_dlpack(PyObject *obj, PyObject *meth, int home,
                              mizu_py_tensor_src *src) {
  memset(src, 0, sizeof *src);
  PyObject *cap = meth != NULL ? PyObject_CallNoArgs(meth) :
    PyObject_CallMethodNoArgs(obj, str_dlpack);
  if (cap == NULL) return 1;
  const char *name = PyCapsule_CheckExact(cap) ? PyCapsule_GetName(cap) : NULL;
  if (name == NULL || strcmp(name, dl_name) != 0) {
    /* an unconsumed capsule's own destructor runs its deleter */
    Py_DECREF(cap);
    PyErr_Clear();
    return src_decline(src, "a DLPack producer that does not export a "
                       "legacy \"dltensor\" capsule has no portable home");
  }
  pymizu_dl_managed *m = (pymizu_dl_managed *) PyCapsule_GetPointer(cap,
                                                                    dl_name);
  if (m == NULL || PyCapsule_SetName(cap, dl_used) < 0) {
    Py_DECREF(cap);
    return 1;
  }
  Py_DECREF(cap);
  src->managed = m;
  const pymizu_dl_tensor *t = &m->dl_tensor;
  if (t->device.device_type != MIZU_DL_CPU || t->device.device_id != 0)
    return src_decline(src, "a tensor on a non-CPU device has no portable "
                       "home (move it with .cpu())");
  if (t->dtype.lanes != 1 || t->ndim < 0 ||
      t->ndim > PYMIZU_TENSOR_NDIM_MAX)
    return src_decline(src, "a tensor of this dtype or shape has no "
                       "portable home");
  src->desc.code = t->dtype.code;
  src->desc.bits = t->dtype.bits;
  src->desc.ndim = (uint32_t) t->ndim;
  src->desc.home = (uint8_t) home;
  if (t->ndim != 0) memcpy(src->shape, t->shape, 8 * (size_t) t->ndim);
  if (src_settle(src, t->ndim != 0 ? t->strides : NULL, 1) != 0) return -1;
  src->data = (const uint8_t *) t->data + t->byte_offset;
  return 0;
}

/* A PEP 3118 format to its DLPack dtype: native byte order alone, the
   (char, itemsize) keying of the raw tier's own table. */
static int dtype_of_format(const char *f, Py_ssize_t itemsize, uint8_t *code,
                           uint8_t *bits) {
  if (f == NULL) f = "B";
  if (f[0] == '=' || f[0] == '<') f++;
  int c = -1;
  if (f[0] != '\0' && f[1] == '\0') {
    switch (f[0]) {
    case '?': c = MIZU_DL_BOOL; break;
    case 'b': case 'h': case 'i': case 'l': case 'q': c = MIZU_DL_INT; break;
    case 'B': case 'H': case 'I': case 'L': case 'Q': c = MIZU_DL_UINT; break;
    case 'e': case 'f': case 'd': c = MIZU_DL_FLOAT; break;
    }
  } else if (f[0] == 'Z' && (f[1] == 'f' || f[1] == 'd') && f[2] == '\0') {
    c = MIZU_DL_COMPLEX;
  }
  if (c < 0 || itemsize < 1 || itemsize > 16) return 0;
  *code = (uint8_t) c;
  *bits = (uint8_t) (itemsize * 8);
  return 1;
}

int mizu_py_tensor_src_buffer(const Py_buffer *v, mizu_py_tensor_src *src) {
  memset(src, 0, sizeof *src);
  if (v->suboffsets != NULL || v->ndim < 0 ||
      v->ndim > PYMIZU_TENSOR_NDIM_MAX ||
      (v->ndim != 0 && v->shape == NULL) ||
      !dtype_of_format(v->format, v->itemsize, &src->desc.code,
                       &src->desc.bits))
    return src_decline(src, "a buffer of this dtype or shape has no "
                       "tensor form");
  src->desc.ndim = (uint32_t) v->ndim;
  src->desc.home = PYMIZU_TENSOR_HOME_NUMPY;
  int64_t strides[PYMIZU_TENSOR_NDIM_MAX];
  for (int i = 0; i < v->ndim; i++) {
    src->shape[i] = (int64_t) v->shape[i];
    if (v->strides == NULL) continue;
    if (v->strides[i] < 0 || v->strides[i] % v->itemsize != 0)
      return src_decline(src, "a buffer with these strides has no tensor "
                         "form");
    strides[i] = (int64_t) (v->strides[i] / v->itemsize);
  }
  if (src_settle(src, v->strides != NULL ? strides : NULL, 1) != 0)
    return -1;
  src->data = (const uint8_t *) v->buf;
  return 0;
}

void mizu_py_tensor_src_adopt(mizu_py_tensor_src *src, const Py_buffer *v) {
  src->view = *v;
  src->has_view = 1;
}

/* Copy the source's elements in C order: one memcpy per innermost
   contiguous run. */
static void tensor_gather(uint8_t *dst, const mizu_py_tensor_src *src) {
  const uint32_t nd = src->desc.ndim;
  int64_t run = 1;
  uint32_t outer = nd;
  while (outer > 0 && (src->shape[outer - 1] == 1 ||
                       src->strides[outer - 1] == run)) {
    run *= src->shape[outer - 1];
    outer--;
  }
  const size_t run_bytes = (size_t) run * src->itemsize;
  int64_t idx[PYMIZU_TENSOR_NDIM_MAX] = { 0 };
  const uint8_t *p = src->data;
  for (;;) {
    memcpy(dst, p, run_bytes);
    dst += run_bytes;
    uint32_t d = outer;
    for (;;) {
      if (d == 0) return;
      d--;
      const size_t step = (size_t) src->strides[d] * src->itemsize;
      if (++idx[d] < src->shape[d]) {
        p += step;
        break;
      }
      p -= step * (size_t) (src->shape[d] - 1);
      idx[d] = 0;
    }
  }
}

void mizu_py_tensor_src_fill(uint8_t *dst, const mizu_py_tensor_src *src) {
  if (src->span == 0) return;
  if (src->gather)
    tensor_gather(dst, src);
  else
    memcpy(dst, src->data, (size_t) src->span);
}

// Carriers -----------------------------------------------------------------------

size_t mizu_py_tensor_ix_put(uint8_t *dst, const mizu_py_tensor_src *src) {
  if (src->total > SIZE_MAX - PYMIZU_IX_TAG_SIZE) return 0;
  if (dst != NULL) {
    dst[0] = MIZU_IX_TAG_TENSOR;
    uint8_t *data = (uint8_t *) mizu_mizt_write(dst + PYMIZU_IX_TAG_SIZE,
                                               &src->desc);
    if (data == NULL) return 0;
    mizu_py_tensor_src_fill(data, src);
  }
  return PYMIZU_IX_TAG_SIZE + src->total;
}

static mizu_py_stage_rc stage_stream(const mizu_py_tensor_src *src,
                                     mizu_slot_hdr *hdr, uint8_t *payload,
                                     uint32_t inline_max, mizu_handle *h) {
  const size_t item = mizu_py_tensor_ix_put(NULL, src);
  if (item == 0 || item > SIZE_MAX - PYMIZU_IX_HEADER_SIZE) {
    PyErr_SetString(PyExc_OverflowError, "pymizu: tensor size overflow");
    return PY_STAGE_RAISED;
  }
  const size_t n = PYMIZU_IX_HEADER_SIZE + item;
  const int in_line = n <= (size_t) inline_max;
  uint8_t *dst = in_line ? payload :
    mizu_py_stage_reserve(n, hdr, payload, inline_max, h);
  if (dst == NULL) return PY_STAGE_RAISED;
  const size_t head = mizu_ix_put_header(dst);
  if (head != PYMIZU_IX_HEADER_SIZE ||
      mizu_py_tensor_ix_put(dst + head, src) != item) {
    if (!in_line) mizu_stage_rollback(h);
    PyErr_SetString(MizuErr, "pymizu: tensor write mismatch");
    return PY_STAGE_RAISED;
  }
  if (in_line) {
    hdr->kind = MIZU_KIND_INLINE;
    hdr->len = (uint32_t) n;
    hdr->aux = MIZU_AUX_F_KEEPERLESS;
  }
  return PY_STAGE_OK;
}

mizu_py_stage_rc mizu_py_tensor_stage(const mizu_py_tensor_src *src,
                                      mizu_slot_hdr *hdr, uint8_t *payload,
                                      uint32_t inline_max, mizu_handle *h,
                                      uint32_t caps) {
  if ((caps & MIZU_CAP_MIZT) == 0) return PY_STAGE_DECLINE;
  if ((uint64_t) src->span >= (uint64_t) mizu_py_zc_gate(inline_max)) {
    mizu_shm *shm = NULL;
    void *data = NULL;
    if (mizu_tensor_begin(h, &src->desc, caps, hdr, payload, &shm,
                          &data) == MIZU_OK) {
      mizu_py_tensor_src_fill((uint8_t *) data, src);
      if (mizu_stage_retain_zc(h, shm) != MIZU_OK) {
        mizu_stage_rollback(h);
        PyErr_SetString(MizuErr, "pymizu: tensor region retain failed");
        return PY_STAGE_RAISED;
      }
      return PY_STAGE_OK;
    }
  }
  return stage_stream(src, hdr, payload, inline_max, h);
}

static int pack_align(size_t n, size_t *out) {
  if (n > SIZE_MAX - 63) return 0;
  *out = (n + 63) & ~(size_t) 63;
  return 1;
}

size_t mizu_py_tensor_pack_size(mizu_py_tensor_src *const *srcs, size_t n) {
  size_t total;
  if (n > (size_t) INT32_MAX ||
      !pack_align(MIZU_MIZL_ENTRY_OFF(n), &total))
    return 0;
  for (size_t i = 0; i < n; i++) {
    size_t leaf;
    if (!pack_align(srcs[i]->total, &leaf) || leaf > SIZE_MAX - total)
      return 0;
    total += leaf;
  }
  return total;
}

int mizu_py_tensor_pack_write(uint8_t *base, size_t size,
                              mizu_py_tensor_src *const *srcs, size_t n) {
  if (mizu_py_tensor_pack_size(srcs, n) != size || size == 0) return -1;
  size_t cur = (MIZU_MIZL_ENTRY_OFF(n) + 63) & ~(size_t) 63;
  for (size_t i = 0; i < n; i++) {
    const mizu_py_tensor_src *s = srcs[i];
    const int64_t ent[2] = { (int64_t) cur, (int64_t) s->total };
    const int32_t tag[2] = { MIZU_TYPE_TENSOR, 0 };
    uint8_t *e = base + MIZU_MIZL_ENTRY_OFF(i);
    memcpy(e + MIZU_MIZL_DATA_OFFSET_OFF, ent, sizeof ent);
    memcpy(e + MIZU_MIZL_SEXPTYPE_OFF, tag, sizeof tag);
    memcpy(e + MIZU_MIZL_LENGTH_OFF, &s->numel, 8);
    uint8_t *data = (uint8_t *) mizu_mizt_write(base + cur, &s->desc);
    if (data == NULL) return -1;
    mizu_py_tensor_src_fill(data, s);
    cur += (s->total + 63) & ~(size_t) 63;
  }
  const uint32_t magic = MIZU_MAGIC_LIST;
  const int32_t n32 = (int32_t) n;
  const int64_t attrs[2] = { (int64_t) cur, 0 };
  memcpy(base, &magic, 4);
  memcpy(base + MIZU_MIZL_COUNT_OFF, &n32, 4);
  memcpy(base + MIZU_MIZL_ATTRS_OFF, attrs, sizeof attrs);
  return 0;
}

// The live-view table ------------------------------------------------------------

/* Region-backed views by data pointer, so a tensor or array over a view's
   exact bytes re-sends by reference. Entries are non-owning: a registered
   view holds its mapping, and a mapping's address is never reused while it
   lives, so a hit is never stale. Two views of one layout share an entry.
   The GIL serializes every access. */
typedef struct {
  const uint8_t *data;       /* NULL marks a free slot */
  const uint8_t *layout;
  size_t layout_size;
  mizu_shm *shm;
  uint32_t count;
} live_ent;

static struct {
  live_ent *tab;
  size_t cap;                /* a power of two, or 0 */
  size_t n;
} live;

#define LIVE_CAP_MIN 16

/* The product's top bits: data pointers share their low bits (a page-aligned
   base plus a small data offset), which the low bits of a multiplicative
   hash would keep. */
static size_t live_slot(const uint8_t *data, size_t cap) {
  PYMIZU_ASSERT(cap >= LIVE_CAP_MIN && (cap & (cap - 1)) == 0);
  const unsigned bits = (unsigned) __builtin_ctzll((unsigned long long) cap);
  return (size_t) (((uint64_t) (uintptr_t) data *
                    UINT64_C(0x9E3779B97F4A7C15)) >> (64 - bits));
}

static live_ent *live_find(const uint8_t *data) {
  if (live.n == 0) return NULL;
  for (size_t i = live_slot(data, live.cap);; i = (i + 1) & (live.cap - 1)) {
    live_ent *e = &live.tab[i];
    if (e->data == NULL) return NULL;
    if (e->data == data) return e;
  }
}

static int live_grow(void) {
  const size_t cap = live.cap != 0 ? live.cap * 2 : LIVE_CAP_MIN;
  live_ent *tab = (live_ent *) PyMem_Calloc(cap, sizeof *tab);
  if (tab == NULL) return -1;
  for (size_t i = 0; i < live.cap; i++) {
    const live_ent *e = &live.tab[i];
    if (e->data == NULL) continue;
    size_t j = live_slot(e->data, cap);
    while (tab[j].data != NULL) j = (j + 1) & (cap - 1);
    tab[j] = *e;
  }
  PyMem_Free(live.tab);
  live.tab = tab;
  live.cap = cap;
  return 0;
}

/* 1 registered, 0 left out, -1 out of memory. A crafted region can overlap
   two layouts on one data pointer: the second is left out and its bytes
   then re-send by value. */
static int live_add(const uint8_t *data, const uint8_t *layout,
                    size_t layout_size, mizu_shm *shm) {
  live_ent *e = live_find(data);
  if (e != NULL) {
    if (e->layout != layout || e->shm != shm) return 0;
    e->count++;
    return 1;
  }
  if (2 * (live.n + 1) > live.cap && live_grow() != 0) return -1;
  size_t i = live_slot(data, live.cap);
  while (live.tab[i].data != NULL) i = (i + 1) & (live.cap - 1);
  live.tab[i] = (live_ent) { data, layout, layout_size, shm, 1 };
  live.n++;
  return 1;
}

static void live_remove(const uint8_t *data) {
  live_ent *e = live_find(data);
  PYMIZU_ASSERT(e != NULL);
  if (e == NULL || --e->count != 0) return;
  /* backward-shift deletion keeps every probe chain unbroken */
  const size_t mask = live.cap - 1;
  size_t hole = (size_t) (e - live.tab);
  for (size_t j = (hole + 1) & mask; live.tab[j].data != NULL;
       j = (j + 1) & mask) {
    const size_t home = live_slot(live.tab[j].data, live.cap);
    if (((j - home) & mask) >= ((j - hole) & mask)) {
      live.tab[hole] = live.tab[j];
      hole = j;
    }
  }
  live.tab[hole].data = NULL;
  live.n--;
}

size_t mizu_py_tensor_live(void) {
  return live.n;
}

/* The "[i,j,...]" path from the list-layout node at `node` to the tensor
   leaf whose layout starts at `target`, appended at out[*len]. */
static int path_find(const uint8_t *node, size_t size, const uint8_t *target,
                     char *out, size_t cap, size_t *len, unsigned depth) {
  int64_t n, attrs_off, attrs_size, valid[2];
  if (depth > MIZU_IX_DEPTH_MAX ||
      mizu_mizl_check(node, size, &n, &attrs_off, &attrs_size, valid) != 0)
    return 0;
  for (int64_t i = 0; i < n; i++) {
    mizu_mizl_entry e;
    if (mizu_mizl_elem(node, size, i, &e) != 0) return 0;
    const uint8_t *child = node + e.data_offset;
    if (target < child || target >= child + e.data_size) continue;
    const int at = snprintf(out + *len, cap - *len, "%lld",
                            (long long) i + 1);
    if (at < 0 || (size_t) at >= cap - *len) return 0;
    const size_t mark = *len + (size_t) at;
    if (e.sexptype == MIZU_TYPE_TENSOR && child == target) {
      *len = mark;
      return 1;
    }
    if (e.sexptype != MIZU_TYPE_VEC || e.attrs_size != 0 ||
        mark + 1 >= cap)
      return 0;
    out[mark] = ',';
    *len = mark + 1;
    return path_find(child, (size_t) e.data_size, target, out, cap, len,
                     depth + 1);
  }
  return 0;
}

/* A view's identifier: its region's name for a MIZT region, name[i,j] for
   a list-layout leaf. *path reports the second form. */
static int live_ident(const live_ent *e, char *id, size_t *id_len,
                      int *path) {
  mizu_shm *shm = e->shm;
  const uint8_t *base = (const uint8_t *) mizu_shm_addr(shm);
  if (shm->name_len <= 0 || shm->name_len >= MIZU_NAME_MAX) return 0;
  size_t len = (size_t) shm->name_len;
  memcpy(id, shm->name, len);
  *path = e->layout != base;
  if (*path) {
    const size_t cap = len + PYMIZU_REF_PATH_MAX - 1;
    id[len++] = '[';
    if (!path_find(base, mizu_shm_size(shm), e->layout, id, cap - 1, &len, 0))
      return 0;
    id[len++] = ']';
  }
  *id_len = len;
  return 1;
}

int mizu_py_tensor_ref_id(const mizu_py_tensor_src *src, uint32_t caps,
                          mizu_shm **shm, char *id, size_t *id_len) {
  if ((caps & MIZU_CAP_MIZT) == 0 || src->gather) return 0;
  const live_ent *e = live_find(src->data);
  if (e == NULL) return 0;
  mizu_mizt_geom g;
  const uint32_t nd = src->desc.ndim;
  if (mizu_mizt_check(e->layout, e->layout_size, &g) != 0 ||
      g.code != src->desc.code || g.bits != src->desc.bits || g.ndim != nd ||
      memcmp(g.shape, src->shape, 8 * (size_t) nd) != 0 ||
      memcmp(g.strides, src->strides, 8 * (size_t) nd) != 0)
    return 0;
  int path = 0;
  if (!live_ident(e, id, id_len, &path)) return 0;
  if (path && (caps & MIZU_CAP_MIZL) == 0) return 0;
  *shm = e->shm;
  return 1;
}

int mizu_py_tensor_ref_probe(PyObject *obj, uint32_t caps, mizu_shm **shm,
                             char *id, size_t *id_len) {
  if (live.n == 0) return 0;
  mizu_py_tensor_src src;
  int built = -1;
  if (mizu_py_tensor_view_check(obj)) {
    built = mizu_py_tensor_src_view(obj, &src);
  } else if (mizu_py_torch_exact(obj)) {
    built = mizu_py_tensor_src_dlpack(obj, NULL, PYMIZU_TENSOR_HOME_TORCH,
                                      &src);
    if (built > 0) PyErr_Clear();
  } else if (Py_IS_TYPE(obj, &PyMemoryView_Type) ||
             (mizu_py_np_kind(obj) == NP_ARRAY &&
              !mizu_py_dimarray_check(obj))) {
    /* the homes the wrap policy hands out, never a subclass: a mask or a
       label set rides the object, not the region */
    Py_buffer v;
    if (PyObject_GetBuffer(obj, &v, PyBUF_FULL_RO) != 0) {
      PyErr_Clear();
    } else {
      built = mizu_py_tensor_src_buffer(&v, &src);
      if (built == 0)
        mizu_py_tensor_src_adopt(&src, &v);
      else
        PyBuffer_Release(&v);
    }
  }
  if (built != 0) return 0;
  const int hit = mizu_py_tensor_ref_id(&src, caps, shm, id, id_len);
  mizu_py_tensor_src_clear(&src);
  return hit;
}

/* REFHELD before the identifier goes out, then the sender's home pinned:
   it keeps the view, and so the region's count, until the receiver's own
   add lands. */
static mizu_py_stage_rc ref_emit(mizu_shm *shm, const char *id, size_t id_len,
                                 PyObject *pin, mizu_slot_hdr *hdr,
                                 uint8_t *payload, uint32_t inline_max,
                                 mizu_handle *h) {
  if (id_len > (size_t) inline_max) return PY_STAGE_DECLINE;
  atomic_fetch_or_explicit(mizu_zc_flags_(mizu_shm_addr(shm)),
                           MIZU_ZC_FLAG_REFHELD, memory_order_acq_rel);
  hdr->kind = MIZU_KIND_REF;
  hdr->len = (uint32_t) id_len;
  hdr->aux = 0;
  memcpy(payload, id, id_len);
  Py_INCREF(pin);
  mizu_stage_pin(h, (void *) pin);
  return PY_STAGE_OK;
}

mizu_py_stage_rc mizu_py_tensor_stage_relay(PyObject *obj, mizu_slot_hdr *hdr,
                                            uint8_t *payload,
                                            uint32_t inline_max,
                                            mizu_handle *h, uint32_t caps) {
  char id[MIZU_REF_ID_MAX];
  size_t id_len = 0;
  mizu_shm *shm = NULL;
  if (!mizu_py_tensor_ref_probe(obj, caps, &shm, id, &id_len))
    return PY_STAGE_DECLINE;
  return ref_emit(shm, id, id_len, obj, hdr, payload, inline_max, h);
}

mizu_py_stage_rc mizu_py_tensor_stage_ref(const mizu_py_tensor_src *src,
                                          PyObject *pin, mizu_slot_hdr *hdr,
                                          uint8_t *payload,
                                          uint32_t inline_max, mizu_handle *h,
                                          uint32_t caps) {
  char id[MIZU_REF_ID_MAX];
  size_t id_len = 0;
  mizu_shm *shm = NULL;
  if (live.n == 0 || !mizu_py_tensor_ref_id(src, caps, &shm, id, &id_len))
    return PY_STAGE_DECLINE;
  return ref_emit(shm, id, id_len, pin, hdr, payload, inline_max, h);
}

// _TensorView --------------------------------------------------------------------

/* A received tensor: a validated MIZT layout inside a region mapping (the
   owner and count discipline of _ShmView), or the stream carrier's data
   copied into aligned owned storage. The trailing slots hold, per
   dimension, the int64 shape and element strides DLPack exports, then the
   Py_ssize_t shape and byte strides the buffer protocol exports. */
typedef struct {
  PyObject_VAR_HEAD
  PyObject *owner;
  PyObject *loan;
  long pid;
  void *owned;
  const uint8_t *layout;
  size_t layout_size;
  uint8_t *data;
  int64_t numel;
  uint8_t code, bits, home, contig;
  int ndim;
  int registered;
  int64_t dims[];
} MizuTensorView;

static inline int64_t *tv_shape(MizuTensorView *v) {
  return v->dims;
}

static inline int64_t *tv_strides(MizuTensorView *v) {
  return v->dims + v->ndim;
}

static inline Py_ssize_t *tv_buf_shape(MizuTensorView *v) {
  return (Py_ssize_t *) (void *) (v->dims + 2 * v->ndim);
}

static inline Py_ssize_t *tv_buf_strides(MizuTensorView *v) {
  return (Py_ssize_t *) (void *) (v->dims + 3 * v->ndim);
}

int mizu_py_tensor_view_check(PyObject *obj) {
  return Py_TYPE(obj) == &MizuTensorViewType;
}

static const char *tv_format(const MizuTensorView *v) {
  switch (v->code) {
  case MIZU_DL_BOOL: return "?";
  case MIZU_DL_INT:
    return v->bits == 8 ? "b" : v->bits == 16 ? "h" : v->bits == 32 ? "i" : "q";
  case MIZU_DL_UINT:
    return v->bits == 8 ? "B" : v->bits == 16 ? "H" : v->bits == 32 ? "I" : "Q";
  case MIZU_DL_FLOAT:
    return v->bits == 16 ? "e" : v->bits == 32 ? "f" : "d";
  case MIZU_DL_COMPLEX: return v->bits == 64 ? "Zf" : "Zd";
  default: return NULL;   /* bfloat16 has no PEP 3118 code */
  }
}

static PyObject *tv_dtype(PyObject *obj, void *Py_UNUSED(closure)) {
  const MizuTensorView *v = (const MizuTensorView *) obj;
  const char *kind = "bool";
  switch (v->code) {
  case MIZU_DL_INT: kind = "int"; break;
  case MIZU_DL_UINT: kind = "uint"; break;
  case MIZU_DL_FLOAT: kind = "float"; break;
  case MIZU_DL_BFLOAT: kind = "bfloat"; break;
  case MIZU_DL_COMPLEX: kind = "complex"; break;
  case MIZU_DL_BOOL: return PyUnicode_FromString("bool");
  }
  return PyUnicode_FromFormat("%s%d", kind, (int) v->bits);
}

static MizuTensorView *tv_alloc(const mizu_mizt_geom *g) {
  MizuTensorView *v = (MizuTensorView *)
    MizuTensorViewType.tp_alloc(&MizuTensorViewType, 4 * (Py_ssize_t) g->ndim);
  if (v == NULL) return NULL;
  v->ndim = (int) g->ndim;
  v->code = g->code;
  v->bits = g->bits;
  v->home = g->home;
  v->contig = g->contig;
  v->numel = g->numel;
  const int64_t itemsize = g->bits / 8;
  for (int i = 0; i < v->ndim; i++) {
    tv_shape(v)[i] = g->shape[i];
    tv_strides(v)[i] = g->strides[i];
    tv_buf_shape(v)[i] = (Py_ssize_t) g->shape[i];
    int64_t bytes;
    /* only an extent-1 axis can carry a stride the span check did not
       bound; no element is ever reached through it */
    if (__builtin_mul_overflow(g->strides[i], itemsize, &bytes)) bytes = 0;
    tv_buf_strides(v)[i] = (Py_ssize_t) bytes;
  }
  return v;
}

PyObject *mizu_py_tensor_view_region(PyObject *owner, PyObject *loan,
                                     const uint8_t *layout,
                                     const mizu_mizt_geom *g) {
  mizu_shm *shm = mizu_py_owner_shm(owner);
#ifdef MIZU_TEST_HOOKS
  pymizu_test_view_protect_begin();
#endif
  const mizu_status writable = mizu_shm_view_rw(shm);
#ifdef MIZU_TEST_HOOKS
  pymizu_test_view_protect_end();
#endif
  if (writable != MIZU_OK) {
    PyErr_SetString(MizuErr, "pymizu: a tensor region could not be made "
                    "writable");
    return NULL;
  }
  MizuTensorView *v = tv_alloc(g);
  if (v == NULL) return NULL;
  v->layout = layout;
  v->layout_size = g->total;
  v->data = (uint8_t *) g->data;
  if (g->numel != 0) {
    const int added = live_add(g->data, layout, g->total, shm);
    if (added < 0) {
      Py_DECREF(v);
      return PyErr_NoMemory();
    }
    v->registered = added;
  }
  v->owner = Py_NewRef(owner);
  v->loan = Py_XNewRef(loan);
  v->pid = mizu_self_pid();
  return (PyObject *) v;
}

PyObject *mizu_py_tensor_view_stream(const uint8_t *layout, size_t size,
                                     size_t *used) {
  mizu_mizt_geom g;
  if (mizu_mizt_check(layout, size, &g) != 0) {
    PyErr_SetString(MizuErr, "pymizu: corrupt payload slot");
    return NULL;
  }
  MizuTensorView *v = tv_alloc(&g);
  if (v == NULL) return NULL;
  v->owned = PyMem_RawMalloc((size_t) g.data_bytes + 64);
  if (v->owned == NULL) {
    Py_DECREF(v);
    return PyErr_NoMemory();
  }
  v->data = (uint8_t *) (((uintptr_t) v->owned + 63) & ~(uintptr_t) 63);
  if (g.data_bytes != 0) memcpy(v->data, g.data, (size_t) g.data_bytes);
  *used = g.total;
  return (PyObject *) v;
}

int mizu_py_tensor_src_view(PyObject *view, mizu_py_tensor_src *src) {
  MizuTensorView *v = (MizuTensorView *) view;
  memset(src, 0, sizeof *src);
  src->desc.code = v->code;
  src->desc.bits = v->bits;
  src->desc.ndim = (uint32_t) v->ndim;
  src->desc.home = v->home;
  if (v->ndim != 0) memcpy(src->shape, tv_shape(v), 8 * (size_t) v->ndim);
  /* a view's span is already here whole: it re-sends with its geometry */
  if (src_settle(src, v->ndim != 0 ? tv_strides(v) : NULL, 0) != 0) return -1;
  src->data = v->data;
  src->keep = Py_NewRef(view);
  return 0;
}

static void tv_dealloc(PyObject *obj) {
  MizuTensorView *v = (MizuTensorView *) obj;
  if (v->registered) live_remove(v->data);
  if (v->owner != NULL) mizu_py_view_owner_release(v->owner, v->loan, v->pid);
  PyMem_RawFree(v->owned);
  Py_TYPE(obj)->tp_free(obj);
}

static int tv_getbuffer(PyObject *obj, Py_buffer *b, int flags) {
  MizuTensorView *v = (MizuTensorView *) obj;
  const char *format = tv_format(v);
  if (format == NULL) {
    PyErr_SetString(PyExc_BufferError, "pymizu: bfloat16 has no buffer "
                    "format (use the DLPack export)");
    return -1;
  }
  const int strided = (flags & PyBUF_STRIDES) == PyBUF_STRIDES;
  if (!v->contig &&
      (!strided ||
       (flags & PyBUF_C_CONTIGUOUS) == PyBUF_C_CONTIGUOUS ||
       (flags & PyBUF_F_CONTIGUOUS) == PyBUF_F_CONTIGUOUS ||
       (flags & PyBUF_ANY_CONTIGUOUS) == PyBUF_ANY_CONTIGUOUS)) {
    PyErr_SetString(PyExc_BufferError, "pymizu: this tensor view is not "
                    "contiguous");
    return -1;
  }
  if (v->ndim > 1 &&
      (flags & PyBUF_F_CONTIGUOUS) == PyBUF_F_CONTIGUOUS &&
      (flags & PyBUF_C_CONTIGUOUS) != PyBUF_C_CONTIGUOUS) {
    PyErr_SetString(PyExc_BufferError, "pymizu: this tensor view is not "
                    "Fortran-contiguous");
    return -1;
  }
  const Py_ssize_t itemsize = v->bits / 8;
  b->buf = v->data;
  b->obj = Py_NewRef(obj);
  b->len = (Py_ssize_t) v->numel * itemsize;
  b->readonly = 0;
  b->itemsize = itemsize;
  b->format = (flags & PyBUF_FORMAT) ? (char *) format : NULL;
  b->ndim = v->ndim;
  b->shape = (flags & PyBUF_ND) ? tv_buf_shape(v) : NULL;
  b->strides = strided ? tv_buf_strides(v) : NULL;
  b->suboffsets = NULL;
  b->internal = NULL;
  return 0;
}

static PyBufferProcs tv_as_buffer = {
  .bf_getbuffer = tv_getbuffer,
};

/* numpy's array_dlpack_deleter discipline: a consumer may drop its last
   reference from any thread, so the release takes the GIL, and never
   touches a finalized interpreter. */
static void tv_dl_deleter(pymizu_dl_managed *m) {
  if (!Py_IsInitialized()) return;
  PyGILState_STATE gil = PyGILState_Ensure();
  Py_DECREF((PyObject *) m->manager_ctx);
  PyGILState_Release(gil);
  PyMem_RawFree(m);
}

static void tv_capsule_free(PyObject *cap) {
  if (!PyCapsule_IsValid(cap, dl_name)) return;
  pymizu_dl_managed *m =
    (pymizu_dl_managed *) PyCapsule_GetPointer(cap, dl_name);
  if (m != NULL) m->deleter(m);
}

/* The export aliases the view's own mapping and holds the view, so it
   cannot outlive the bytes. */
static PyObject *tv_capsule(MizuTensorView *v) {
  pymizu_dl_managed *m = (pymizu_dl_managed *) PyMem_RawMalloc(sizeof *m);
  if (m == NULL) return PyErr_NoMemory();
  memset(m, 0, sizeof *m);
  m->dl_tensor.data = v->data;
  m->dl_tensor.device.device_type = MIZU_DL_CPU;
  m->dl_tensor.ndim = v->ndim;
  m->dl_tensor.dtype.code = v->code;
  m->dl_tensor.dtype.bits = v->bits;
  m->dl_tensor.dtype.lanes = 1;
  m->dl_tensor.shape = v->ndim != 0 ? tv_shape(v) : NULL;
  m->dl_tensor.strides = v->contig ? NULL : tv_strides(v);
  m->manager_ctx = Py_NewRef((PyObject *) v);
  m->deleter = tv_dl_deleter;
  PyObject *cap = PyCapsule_New(m, dl_name, tv_capsule_free);
  if (cap == NULL) {
    Py_DECREF((PyObject *) v);
    PyMem_RawFree(m);
  }
  return cap;
}

PyDoc_STRVAR(tv_dlpack_doc,
"__dlpack__(*, stream=None, max_version=None, dl_device=None, copy=None,\n\
           read_only=False)\n\n\
Export the tensor as a legacy DLPack capsule over the view's own memory.\n\
The export is writable and never copies: copy=True, read_only=True, a\n\
stream, or a device other than the CPU raises BufferError.");

static PyObject *tv_dlpack(PyObject *obj, PyObject *args, PyObject *kwargs) {
  static char *kwlist[] = { "stream", "max_version", "dl_device", "copy",
                            "read_only", NULL };
  PyObject *stream = Py_None, *max_version = Py_None, *dl_device = Py_None;
  PyObject *copy = Py_None, *read_only = Py_False;
  if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|$OOOOO:__dlpack__", kwlist,
                                   &stream, &max_version, &dl_device, &copy,
                                   &read_only))
    return NULL;
  if (stream != Py_None) {
    PyErr_SetString(PyExc_BufferError, "pymizu: a CPU tensor view takes no "
                    "DLPack stream");
    return NULL;
  }
  if (copy == Py_True) {
    PyErr_SetString(PyExc_BufferError, "pymizu: a tensor view exports "
                    "without copying");
    return NULL;
  }
  const int ro = PyObject_IsTrue(read_only);
  if (ro < 0) return NULL;
  if (ro) {
    PyErr_SetString(PyExc_BufferError, "pymizu: a legacy DLPack capsule "
                    "cannot be read-only");
    return NULL;
  }
  if (dl_device != Py_None) {
    int type = 0, id = 0;
    if (!PyTuple_Check(dl_device) ||
        !PyArg_ParseTuple(dl_device, "ii", &type, &id)) {
      PyErr_Clear();
      type = -1;
    }
    if (type != MIZU_DL_CPU || id != 0) {
      PyErr_SetString(PyExc_BufferError, "pymizu: a tensor view lives on "
                      "the CPU");
      return NULL;
    }
  }
  return tv_capsule((MizuTensorView *) obj);
}

static PyObject *tv_dlpack_device(PyObject *Py_UNUSED(obj),
                                  PyObject *Py_UNUSED(dummy)) {
  return Py_BuildValue("(ii)", (int) MIZU_DL_CPU, 0);
}

static PyObject *tv_reduce(PyObject *Py_UNUSED(obj),
                           PyObject *Py_UNUSED(dummy)) {
  PyErr_SetString(PyExc_TypeError, "pymizu: a tensor view does not pickle; "
                  "send the torch.Tensor or numpy array it wraps");
  return NULL;
}

static PyObject *tv_tuple(const int64_t *vals, int n) {
  PyObject *out = PyTuple_New(n);
  if (out == NULL) return NULL;
  for (int i = 0; i < n; i++) {
    PyObject *x = PyLong_FromLongLong(vals[i]);
    if (x == NULL) {
      Py_DECREF(out);
      return NULL;
    }
    PyTuple_SET_ITEM(out, i, x);
  }
  return out;
}

static PyObject *tv_get_shape(PyObject *obj, void *Py_UNUSED(closure)) {
  MizuTensorView *v = (MizuTensorView *) obj;
  return tv_tuple(tv_shape(v), v->ndim);
}

static PyObject *tv_get_strides(PyObject *obj, void *Py_UNUSED(closure)) {
  MizuTensorView *v = (MizuTensorView *) obj;
  return tv_tuple(tv_strides(v), v->ndim);
}

static PyObject *tv_get_home(PyObject *obj, void *Py_UNUSED(closure)) {
  return PyLong_FromLong(((MizuTensorView *) obj)->home);
}

static PyObject *tv_get_refcount(PyObject *obj, void *Py_UNUSED(closure)) {
  MizuTensorView *v = (MizuTensorView *) obj;
  if (v->owner == NULL) Py_RETURN_NONE;
  return PyLong_FromUnsignedLong(mizu_zc_refcount(mizu_py_owner_shm(v->owner)));
}

static PyObject *tv_get_flags(PyObject *obj, void *Py_UNUSED(closure)) {
  MizuTensorView *v = (MizuTensorView *) obj;
  if (v->owner == NULL) Py_RETURN_NONE;
  return PyLong_FromUnsignedLong(mizu_zc_flags(mizu_py_owner_shm(v->owner)));
}

static PyObject *tv_get_identifier(PyObject *obj, void *Py_UNUSED(closure)) {
  MizuTensorView *v = (MizuTensorView *) obj;
  if (v->owner == NULL) Py_RETURN_NONE;
  const live_ent e = { v->data, v->layout, v->layout_size,
                       mizu_py_owner_shm(v->owner), 1 };
  char id[MIZU_REF_ID_MAX];
  size_t id_len = 0;
  int path = 0;
  if (!live_ident(&e, id, &id_len, &path)) Py_RETURN_NONE;
  return PyUnicode_FromStringAndSize(id, (Py_ssize_t) id_len);
}

static PyObject *tv_repr(PyObject *obj) {
  PyObject *dtype = tv_dtype(obj, NULL);
  PyObject *shape = tv_get_shape(obj, NULL);
  PyObject *out = dtype != NULL && shape != NULL ?
    PyUnicode_FromFormat("<_TensorView %U %R>", dtype, shape) : NULL;
  Py_XDECREF(dtype);
  Py_XDECREF(shape);
  return out;
}

static PyMethodDef tv_methods[] = {
  { "__dlpack__", (PyCFunction) (void (*)(void)) tv_dlpack,
    METH_VARARGS | METH_KEYWORDS, tv_dlpack_doc },
  { "__dlpack_device__", tv_dlpack_device, METH_NOARGS,
    "The DLPack device pair: always the CPU, (1, 0)." },
  { "__reduce__", tv_reduce, METH_NOARGS, NULL },
  { NULL, NULL, 0, NULL }
};

static PyGetSetDef tv_getset[] = {
  { "shape", tv_get_shape, NULL, "The tensor's extents.", NULL },
  { "strides", tv_get_strides, NULL, "The strides, in elements.", NULL },
  { "dtype", tv_dtype, NULL, "The element type's name.", NULL },
  { "home", tv_get_home, NULL,
    "The sender's home hint: 0 unspecified, 1 torch, 2 numpy.", NULL },
  { "refcount", tv_get_refcount, NULL,
    "The region's cross-process view refcount; None for an owned copy.",
    NULL },
  { "flags", tv_get_flags, NULL,
    "The region's zero-copy flags word; None for an owned copy.", NULL },
  { "identifier", tv_get_identifier, NULL,
    "The identifier a by-reference re-send carries; None for an owned copy.",
    NULL },
  { NULL, NULL, NULL, NULL, NULL }
};

static PyTypeObject MizuTensorViewType = {
  PyVarObject_HEAD_INIT(NULL, 0)
  .tp_name = "_pymizu._TensorView",
  .tp_basicsize = offsetof(MizuTensorView, dims),
  .tp_itemsize = sizeof(int64_t),
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_doc = "A received dense tensor. It exports DLPack and, for every "
            "dtype but bfloat16, a writable buffer.",
  .tp_dealloc = tv_dealloc,
  .tp_repr = tv_repr,
  .tp_as_buffer = &tv_as_buffer,
  .tp_methods = tv_methods,
  .tp_getset = tv_getset,
};

// The wrap policy ----------------------------------------------------------------

/* A backend that is absent or declines the tensor yields NULL with no
   exception, so an optional package never fails a valid receive. */
static PyObject *home_miss(void) {
  if (PyErr_ExceptionMatches(PyExc_Exception) &&
      !PyErr_ExceptionMatches(PyExc_MemoryError))
    PyErr_Clear();
  return NULL;
}

static PyObject *home_numpy(MizuTensorView *v) {
  if (tv_format(v) == NULL) return NULL;
  PyObject *np = mizu_py_numpy_module();
  if (np == NULL) return NULL;
  if (np_asarray == NULL) {
    np_asarray = PyObject_GetAttrString(np, "asarray");
    if (np_asarray == NULL) return home_miss();
  }
  PyObject *arr = PyObject_CallOneArg(np_asarray, (PyObject *) v);
  return arr != NULL ? arr : home_miss();
}

static PyObject *home_torch(MizuTensorView *v) {
  if (torch_from_dlpack == NULL) {
    PyObject *mod = torch_loaded();
    if (mod == NULL && v->home == PYMIZU_TENSOR_HOME_TORCH &&
        !torch_import_failed) {
      mod = PyImport_ImportModule("torch");
      if (mod == NULL) {
        torch_import_failed = 1;
        return home_miss();
      }
    }
    if (mod == NULL) return NULL;
    torch_from_dlpack = PyObject_GetAttrString(mod, "from_dlpack");
    Py_DECREF(mod);
    if (torch_from_dlpack == NULL) return home_miss();
  }
  /* the capsule, not the view: torch then makes no call back into the
     view's dunders */
  PyObject *cap = tv_capsule(v);
  if (cap == NULL) return NULL;
  PyObject *t = PyObject_CallOneArg(torch_from_dlpack, cap);
  Py_DECREF(cap);
  return t != NULL ? t : home_miss();
}

PyObject *mizu_py_tensor_home_steal(PyObject *view) {
  MizuTensorView *v = (MizuTensorView *) view;
  PyObject *out = NULL;
  const int numpy_first = v->home == PYMIZU_TENSOR_HOME_NUMPY;
  if (numpy_first) out = home_numpy(v);
  if (out == NULL && !PyErr_Occurred()) out = home_torch(v);
  if (out == NULL && !PyErr_Occurred() && !numpy_first) out = home_numpy(v);
  if (out == NULL && !PyErr_Occurred()) return view;
  Py_DECREF(view);
  return out;
}

// Module ---------------------------------------------------------------------------

PyDoc_STRVAR(tensor_view_doc,
"_tensor_view(layout) -> _TensorView\n\n\
Test-only: the owned-storage view over one complete MIZT layout, with no\n\
wrap policy applied.");

static PyObject *pymizu_tensor_view(PyObject *Py_UNUSED(m), PyObject *arg) {
  if (!PyBytes_Check(arg)) {
    PyErr_SetString(PyExc_TypeError, "pymizu: expected MIZT layout bytes");
    return NULL;
  }
  const size_t n = (size_t) PyBytes_GET_SIZE(arg);
  size_t used = 0;
  PyObject *v = mizu_py_tensor_view_stream(
    (const uint8_t *) PyBytes_AS_STRING(arg), n, &used);
  if (v != NULL && used != n) {
    Py_DECREF(v);
    PyErr_SetString(MizuErr, "pymizu: corrupt payload slot");
    return NULL;
  }
  return v;
}

PyDoc_STRVAR(tensor_live_doc,
"_tensor_live() -> int\n\n\
Test-only: the number of distinct region-backed tensor layouts with a live\n\
view in this process.");

static PyObject *pymizu_tensor_live(PyObject *Py_UNUSED(m),
                                    PyObject *Py_UNUSED(dummy)) {
  return PyLong_FromSize_t(live.n);
}

PyDoc_STRVAR(tensor_ref_doc,
"_tensor_ref(obj) -> str | None\n\n\
Test-only: the identifier obj would re-send by reference under this\n\
build's capabilities, or None when it would cross by value.");

static PyObject *pymizu_tensor_ref(PyObject *Py_UNUSED(m), PyObject *obj) {
  char id[MIZU_REF_ID_MAX];
  size_t id_len = 0;
  mizu_shm *shm = NULL;
  if (!mizu_py_tensor_ref_probe(obj, MIZU_PY_CAPS, &shm, id, &id_len))
    Py_RETURN_NONE;
  return PyUnicode_FromStringAndSize(id, (Py_ssize_t) id_len);
}

static PyMethodDef tensor_methods[] = {
  { "_tensor_view", pymizu_tensor_view, METH_O, tensor_view_doc },
  { "_tensor_ref", pymizu_tensor_ref, METH_O, tensor_ref_doc },
  { "_tensor_live", pymizu_tensor_live, METH_NOARGS, tensor_live_doc },
  { NULL, NULL, 0, NULL }
};

int mizu_py_tensor_register(PyObject *m, PyObject *mizu_error) {
  MizuErr = Py_NewRef(mizu_error);
  str_dlpack = PyUnicode_InternFromString("__dlpack__");
  str_torch = PyUnicode_InternFromString("torch");
  if (str_dlpack == NULL || str_torch == NULL ||
      PyType_Ready(&MizuTensorViewType) < 0 ||
      PyModule_AddFunctions(m, tensor_methods) < 0)
    return -1;
  return PyModule_AddObjectRef(m, "_TensorView",
                               (PyObject *) &MizuTensorViewType);
}
