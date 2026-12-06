/* pyshmframe.h — the pulled-batch Arrow stream state shared by interop.c's
 * frame paths (the 'I' inline writer and the core's MIZL writer), the
 * custom-row_names blob emitter, and shmframe.c's export-provenance
 * registry. */

#ifndef PYMIZU_SHMFRAME_H
#define PYMIZU_SHMFRAME_H

#include "pyinterop.h"

#define PYMIZU_PV_MAX 256

// The pulled-batch stream state (interop.c's driver fills) --------------------

/* The held batches of a producer stream (single-consumption: pulled once,
   in the size pass, and written from in the write pass). */
typedef struct {
  ArrowArray *arrs;
  size_t nb, cap;
  int64_t rows;
} ixs_hold;

enum { IXS_COLS_STASH = 8 };   /* the stack plan array's column budget */

typedef struct {
  ArrowArrayStream *st;
  PyObject *cap;
  ArrowSchema schema;
  int schema_owned;
  int borrowed_hold;   /* the hold is a borrowed single batch (a capsule
                          pair), never pulled or released */
  ixs_hold hold;
  mizu_arrow_col *cols;
  mizu_arrow_col cols_stash[IXS_COLS_STASH];  /* the stack plan array: cols
                          points here while ncols fits, ixs_free freeing
                          only the heap form */
  int ncols;
  int single;
  uint32_t caps;       /* the peer's capability mask (frame gate) */
  uint32_t lang;       /* the peer's language (the sentinel warnings gate) */
  PyObject *row_names; /* a Frame's row_names (borrowed); NULL writes the
                          automatic c(NA, -n) form */
  PyObject *r_attrs;   /* a Frame's extended-frame stash (borrowed); NULL
                          writes the plain dict */
  cvt_warn warn;       /* the 'I' frame emit's conversion warnings,
                          raised after the write completes (the MIZL
                          writer keeps its own) */
} ixs;

// The root-blob override emitter (interop.c's; a complete 'I' stream) -----------

/* The frame dict {names, class, row.names[, extras...]} with a custom
   (int32 or character) row_names — the override handed to the core
   writer's mizu_arrow_root_blob — plus, when r_attrs is set, the
   extended frame's stash: the class vector verbatim and the extras
   spliced raw in stored order (MIZU_CAP_LABELED; caps must carry the
   bit). The automatic c(NA, -n) form is the core's. dst NULL sizes, a
   real dst writes behind the size pass's count. 0 with an exception
   set on a malformed row_names or a caps-less peer. */
size_t mizu_py_blob_frame(uint8_t *dst, size_t cap, char **names, int ncols,
                          int64_t rows, PyObject *row_names,
                          PyObject *r_attrs, uint32_t caps);

// The Frame.from_arrow builder (interop.c's; interop_frame.c wraps) -----------

/* Drain an __arrow_c_stream__ producer into a fresh column block: a single
   batch's columns whose fcol layout IS the Arrow layout adopt the
   producer's buffers behind one mizu_py_arrow_hold (nulls included — the
   validity bitmap adopts with the values); the rest copy per column
   (multi-batch concat, typed conversions, string gathers). Names from the
   schema children; nrow the drained row count. NULL with an exception set
   (MizuError — an unsupported type names its column, a producer/export
   failure the export's own text). */
struct frame_cols *ixs_frame_cols_build(PyObject *obj);

// shmframe.c: the export-provenance registry -------------------------------------

/* A region-backed Frame's Arrow export records what each acquisition
   handed out; an outgoing frame whose columns all match one acquisition's
   record stages as the region's REF. */
void pymizu_shmframe_pv_register(mizu_shm *acq, int ncols, char **names,
                                 const ArrowSchema *col_s,
                                 const ArrowArray *col_a, const void *owner);
/* Unlink the owner's record. destroy runs once, outside pv_lock, after any
   retained hits release; it also runs directly when registration dropped. */
void pymizu_shmframe_pv_unregister(const void *owner,
                                   void (*destroy)(const void *owner));
/* 0 staged (REF), -1 no whole-frame match (the caller writes MIZL). */
struct pv_entry;   /* shmframe.c's provenance record */
int pymizu_shmframe_pv_match(ixs *x, char **names, mizu_slot_hdr *hdr,
                             uint8_t *payload, uint32_t inline_max);
/* Each matched column gains one reference on its acquisition under pv_lock.
   Release after the write; pure C, callable on any thread without the GIL. */
int pymizu_shmframe_pv_match_cols(ixs *x, char **names,
                                  struct pv_entry const **hits);
void pymizu_shmframe_pv_hits_release(struct pv_entry const *const *hits,
                                     int ncols);

/* A matched entry's region (mizu_shm_addr / mizu_shm_size inputs to the
   core writer's mizu_arrow_remote) and its name span. */
mizu_shm *pymizu_shmframe_pv_acq(struct pv_entry const *e);

#endif
