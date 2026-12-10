# Benchmark records

Measurements of the registered benchmark rows at the two most recent release
points, one table per recorded platform. `record` writes them; nothing else
does. A cell is the median over 20 process invocations of the median of five
samples, taken with the runner and the toolchain of the day the table was
written.

Cells are measurements, not verdicts. Whether a change regressed a row is
answered only by a paired `ab` run, never by reading two cells or two versions
of this file. The rules, the report-only workloads and the release sequence are
in `dev/design/tooling.md`.

## Commands

Run from the repository root:

```sh
python3 ../libmizu/tools/bench.py list
python3 ../libmizu/tools/bench.py ab --base <ref> [--row <id> ...] [--output <path>]
python3 ../libmizu/tools/bench.py record --minor <tag> --latest <tag> [--platform <id>]
python3 ../libmizu/tools/bench.py render
python3 ../libmizu/tools/bench.py lint
python benchmarks/mizu-bench.py    # the report, including the unregistered rows
```

## Records

The tables between the `bench:` markers are generated from
`benchmarks/records/<id>.json`. Do not edit them: `lint` compares each one
byte for byte with its record, and `render` regenerates them.

<!-- bench:records -->

<!-- bench:begin m4pro-macos -->
### m4pro-macos — Python 3.14.8, Apple clang 21.0.0, -O3 -flto

| row | unit | minor v0.1.0 | latest v0.1.1 |
|---|---|---:|---:|
| seq.channel | us/rt | 0.384 | 0.369 |
| seq.channel_codec_list | us/rt | 0.537 | 0.508 |
| seq.channel_codec_dict | us/rt | 0.635 | 0.577 |
| seq.pool | us/task | 0.839 | 0.654 |
| pipe.channel | rt/s | 4,130,000 | 4,340,000 |
| pipe.channel_batch | rt/s | 9,710,000 | 9,550,000 |
| pipe.pool | tasks/s | 1,950,000 | 1,860,000 |
| pipe.pool_batch | tasks/s | 1,750,000 | 2,450,000 |
| payload.8KB | us/task | 2.71 | 1.93 |
| payload.800KB | us/task | 59.1 | 57.2 |
| payload.8MB | us/task | 106 | 106 |
| fanout.pool | tasks/s | 361,000 | 353,000 |
| stream.channel | msg/s | 20,500,000 | 20,300,000 |
| map.plain | us/elt | 0.280 | 0.0495 |
| map.template | us/elt | 0.0489 | 0.0315 |
| map.seed | us/elt | 1.83 | 1.62 |
| map.stream | us/elt | 0.219 | 0.0925 |
| map.prepared | us/elt | 0.277 | 0.0475 |
<!-- bench:end m4pro-macos -->

## Calibration

Facts needed to measure correctly or to read a row correctly. Each stays true
until the code or the host changes. This section is edited by hand and is never
appended to by a run; results and history live in Git.

### Measurement discipline

- Rows drift between sessions: before/after pairs of full suite runs have
  shown gaps of 20% and more on rows where paired arms sat level. That is why
  `ab` pairs the two arms invocation by invocation, and why two report runs,
  or two recorded cells, say nothing about a change.
- The arms must be the same build apart from the change. `tools/bench-arm.sh`
  builds both under one pinned environment and the driver's selftest checks
  that the controller and a spawned worker load the package and the extension
  from the arm. Without such a check, a 1.0-1.5% slowdown once repeated in 15
  of 20 pairs in two independent sets and then vanished under a controlled
  rebuild.
- Before a report run, rebuild from the current source with
  `pip install . --no-cache-dir`, so that the installed extension is the code
  under test: the version string does not change with a C edit, and a cached
  wheel would be served in its place.
- Keep `OPENBLAS_NUM_THREADS=1`, the report's default and the adapter's
  setting for every runner (with `OMP_NUM_THREADS` and
  `VECLIB_MAXIMUM_THREADS`). OpenBLAS idles its thread pool spinning at 100%
  CPU and contends with the measured processes: on a 4C/8T host the pipelined
  pool row swings 31% unpinned and about 3.5% pinned.
- Run on an idle machine and discard a run that overlapped other work. A
  concurrent compile, a container job or Spotlight re-indexing after a reboot
  lifts every row together.
- For nanosecond-scale boundary micro rows, disable GC, take the best of 5 per
  process and summarise by the median within-pair ratio. Single pairs land
  17-20% off on unchanged code.
- The report prints one decimal, so a one-digit step in a sub-microsecond row
  (0.7 to 0.8 us/task) is 12-17% of quantization and the trivial-f map rows
  round to 0.1 or 0.0. The registry rows carry full precision.
- Use the in-process anchor rows, and the R-side rows a Python change cannot
  touch, as the noise witness for a run. The anchors swing up to 18% and the R
  control rows up to 16% on unchanged code; a delta smaller than their swing
  is host drift.

### Host and toolchain

- The reference host is an Apple M4 Pro; on a Linux x86 laptop (i7-1165G7,
  4C/8T) nearly every row lands 2.4-3.3x slower, which is the hardware band.
  Some tuning is x86-only: the masked-conversion kernels' run coalescing and
  fused sentinel count are x86 cache-regime wins that do not transfer to the
  M4. The Linux view-open prefault helps fresh mappings only, not steady-state
  rows where the view cache recycles the mapping.
- `setup.py` pins `-O3 -DNDEBUG -fvisibility=hidden -flto`. Homebrew Python's
  own flags already carry `-O3`, so the pin changes nothing locally, and LTO
  plus hidden visibility move no row beyond run-to-run noise.
- Absolute levels ride the host's state. The synchronous anchor rows read about
  10% apart between runs on one day, on some days no build reaches rates the
  same code produced earlier, and the first suite run of a session reads low
  on the pipelined pool row.
- The R rows (task arguments, submit plan, frame relay, matrix echo, the
  cross-language map) run against the installed mizu package and its own
  vendored core. Their level moves with that install: an R-side receive change
  moves the frame REF rows by more than an order of magnitude with no pymizu
  change.

### What the rows exercise

- The stdlib comparison columns take the most favourable of several runs per
  row. The thread pool wins the larger payload rows because an in-process
  handoff serializes nothing, and the interpreter-pool leg prints
  "unsupported" on every numpy-shaped row because its shareability gate
  rejects numpy arrays and scalars.
- The 8 MB payload row is a zero-copy row: the vector crosses as a region
  referenced by name and arrives as a read-only view. A per-handle view cache
  means repeat receives of a live region skip the open and mmap, so the row
  does not measure mapping cost.
- The synchronous round-trip rows hide staging, which is a small share of one
  crossing; a staging change shows on the pipelined and send-only rows. The
  pipelined pool row is bound by submit-side staging (workers park on under
  0.2% of tasks), while the pool batch and async fan-out rows have worker
  decode on the hot path.
- The stage rows are 8 MB one-way sends against an acking sink, so they
  measure the send-side stage alone. Their absolute level follows the run's
  memory bandwidth; read each as a ratio to the stage memcpy row of the same
  run.
- The widen and masked stage rows run on an in-process foreign pair, because
  the conversion pass serves foreign handles only. int64 is a native wire type
  at memcpy cost, so the widen row is uint64 to float64 through a
  range-checked scalar loop at roughly 2.3-2.8x memcpy. The masked rows carry
  an all-valid bitmap with an unknown null count, and masked+scan is int32
  plus the count of genuine sentinel values, fused into the copy.
- The stage nested tree row is a 64-key dict of [int, float, str, tuple]
  lists, about 450 nodes, through the compact codec. One leaf of an
  unsupported type, or a container referenced more than once, sends the whole
  tree to pickle; the tree's shared tuple of scalars is exempt from that alias
  guard.
- The stage str list MIZS row is a 1e6-element `list[str]`, about 20 MB, as
  one layout write into a spill region on a foreign pair. The tier is
  foreign-only and gated on the peer's capability and the zero-copy floor; a
  smaller list or one non-str element measures the by-value copy instead.
- The f64 matrix MIZH rows take the layout tier only for an F-contiguous
  array; C-order and strided arrays keep the reordering value copy. The
  send-only row sits at memcpy parity, but its pairing with the by-value row
  is not like for like (that row's acking read materializes a copy, the MIZH
  row's wraps a view), so the echo pair through R is the relation of record.
- The frame 10col relay rows are a 10 x 1e6 float64 frame going R, polars, R:
  "unmodified" is the whole-frame REF with zero payload bytes, and "one
  computed col" is one layout leaf plus nine remote leaves. The strcol relay
  row costs a read-only verification scan, not a string write, because polars
  exports strings only as string_view and the REF match checks short rows by
  value and long rows by pointer identity.
- The frame relay "Python (flat)" row stages a heap-backed frame into an 80 MB
  region, above the 64 MB spill free-list cap, so its level depends on the
  spill large slot keeping one over-cap region per handle; without it every
  send pays a region create. Of the frame resend rows, the region-backed one
  is O(1) (a fully borrowed frame stages remote leaves only) and the
  heap-backed one measures the stage construction cached at the first
  same-language send.
- The submit plan k rows are a 3,000-float by-value list plus k 40 KB buffers,
  submit and collect on R workers. They are flat in k by design: the residual
  growth is the spill bytes, and the per-candidate slope lives in the R
  workers' own core.
- In the task-argument rows, Python submitter to R workers is dominated by the
  R worker's per-task floor, and R submitter to Python workers pays mizu's
  validity scan on a fresh vector. The same-language "flat" row is
  bandwidth-bound in steady state.
- Map results cross as one typed leaf per batch. A batch that changes type
  part way, or holds bool, str, None, an int past int64 or an unmappable numpy
  dtype, falls back to a per-batch pickle, which changes the row's level. The
  map seed row is dominated by `random.seed()`'s per-element SHA-512 and keeps
  the per-element closure path, so loop and hashing changes barely move it.
- In the cross-language map rows, the compute-regime gap to the native map is
  per-element language cost (R's runif and sum against numpy's winsum), not
  transport. The spec seed row pays an L'Ecuyer-CMRG step per element on the R
  side.
- In the event-driven rows, "armed" holds one recv future pending for the
  whole run, recv_async awaits per message, collect_async awaits per task,
  collect_all_async is one future per collection, and "64 waiters" is the
  per-wake scan over the one coalescing submitter word.
- The executor outstanding rows fan trivial tasks out n at a time and await
  them through `asyncio.wrap_future` and `gather`. Their ceiling near 80k
  tasks/s is asyncio's per-future plumbing, not the drain (one wake collects
  nearly every terminal task); the signal is growth with n. The executor sync
  row (submit 1,000, then `result()` 1,000) is the adapter without asyncio.
- The canonical suite has no first-task row and no short-batch row on a parked
  pool. Warm-up hides the worker's import of the task module (about 28 ms for
  `benchmarks.tasks`, which is numpy), and both shapes need probes: a fresh
  pool per sample, or a pause between rounds so the pool parks.

### Floors and gaps

- The trivial-f map's floor is the worker's element loop: about 39 ns for
  `ndarray.__getitem__` plus about 34 ns for the fn call and numpy arithmetic,
  per element per worker. A C batch loop was evaluated and dropped: its
  remaining ceiling is about 10 ns per element per worker (3 ns of wall at 4
  workers), and creating an `np.float64` from C costs about 43 ns.
- A non-waiting verb call costs about 40-50 ns at the C boundary (60-110 ns
  for collect_any and collect_all, growing with the task count). A keyword
  argument adds about 100-112 ns, because keyword-bearing calls go through
  CPython's native parser; hand-matched keywords were faster and were dropped
  for native binding and error semantics.
- Task fn resolution is a `sys.modules` lookup of about 0.05-0.08 us per task.
  Per-worker fn caches cut that to about 0.04 us on repeats and were dropped:
  their 64-entry clear-on-full cap thrashed once a workload used more
  distinct fns.
- Two validation costs are kept deliberately: about 14 ns per task (3%) on the
  synchronous burst path for the core's check of the snapshot's payload span,
  and about 1% on the MIZS writer for a capacity check per string. Direct
  section writes and a cold-branch hint did not make the writer faster, and
  per-element geometry helpers cost about 5%.
- Rejected on the collection path: a short-circuiting readiness scan regresses
  large collections, and removing the second defensive list copy regresses
  the 64-waiters shape by 3-4%. Removing the runner-frame factory's duplicate
  integer conversions makes submit about 6% slower. A whole-map preflight of
  result geometry is unsound, not merely slow: a later pickle or `__index__`
  call can mutate an earlier batch's geometry, so the per-leaf check stays.
- The 64-waiters row includes latency placement: O(1) enrollments defer every
  settle to two or three wake passes after the enrollment burst, about 1 ms
  of loop round trips per rep. A dip there is not lost throughput.
- CPython's refcounting frees argument views at exec completion, so Python
  workers release regions with no collector pass. R peers charge wrapped
  regions to R's garbage collector, which is one way an R-side change reaches
  the frame relay rows.
- The R-hosted mirror of the cross-language channel bench is structurally
  slower in two places: R string layout writes walk CHARSXPs where Python has
  ready UTF-8, and R vector layout writes pay an NA validity scan that a numpy
  buffer skips.

### Known noise

- Pipelined pool reads up to 25% apart between same-build suite runs.
  Pipelined pool batch is wider still, from 2.3M to over 4M tasks/s on one
  build across host states, and a 20% gap that repeats on two suite pairs has
  been noise.
- Channel armed reads from 1.67M to 2.70M rt/s on untouched publish code.
  Judge it as a ratio to the same run's pipelined channel row.
- Map winsum x 2000 reads about 15% apart in back-to-back runs of one build.
  The x 20000 row holds within a few percent and is the better read of the
  compute regime.
- Payload 800,000 B drifts by about 4 us (7%) on its own within a session, and
  the 8,000 B row's best-of-3 occasionally catches a slow set, for a spread of
  about 25%.
- Fan-out spreads about 10%, the executor outstanding rows about 7% per count,
  and executor sync reads 4.3 to 5.6 us/task on one build. The skew wall-time
  row jitters past 5% as well.
- Frame 10col relay "one computed col" reads 27% apart on one build. The widen
  and R echo rows move 20% on untouched code on a jittery host, and
  masked+scan reads 20% apart in back-to-back runs.
- Stage masked int64 has no settled level on the M4 Pro: it reads near 98,
  near 140 and at 183-210 us/send in different sessions. Its level tracks the
  vendored core's masked-conversion kernel, and the A/B that would separate
  the x86-tuned kernel from host drift has not been run.
- In the cross-language channel bench, individual rows move 9-37% between full
  runs. The C-order sink row is page-fault-sensitive (the gather touches
  freshly mapped pages per send) and reads 3x apart, as does the MIZL tree
  sink row.
