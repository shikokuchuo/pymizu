"""Type stubs for the pymizu._pymizu C extension module."""

from collections.abc import Callable, Iterable
from typing import Any, Self

_core_version: str

MIZU_ABI_VERSION: int
MIZU_KIND_INLINE: int
MIZU_KIND_ARENA: int
MIZU_KIND_SHM_RAW: int
MIZU_KIND_RAWVEC: int
MIZU_KIND_SHM_VEC: int
MIZU_KIND_REF: int
MIZU_KIND_NIL: int
MIZU_KIND_STR1: int
MIZU_KIND_RAWSPILL: int
MIZU_CAP_MIZS: int
MIZU_CAP_ATTRS: int
MIZU_CAP_MIZL: int
MIZU_CAP_TASKREF: int
MIZU_CAP_MIZL_REF: int
MIZU_CAP_MIZL_TSN: int
MIZU_CAP_MIZL_U64V: int
MIZU_CAP_LABELED: int
MIZU_CAP_ORDERED: int
MIZU_CAP_LABELED_STR: int
MIZU_CAP_LABELED_FACTOR: int
MIZU_CAP_MIZT: int
MIZU_LANG_NONE: int
MIZU_LANG_BYTES: int
MIZU_LANG_R: int
MIZU_LANG_PYTHON: int
MIZU_TYPE_LGL: int
MIZU_TYPE_INT: int
MIZU_TYPE_REAL: int
MIZU_TYPE_CPLX: int
MIZU_TYPE_STR: int
MIZU_TYPE_VEC: int
MIZU_TYPE_RAW: int
MIZU_TYPE_INT64: int
MIZU_TYPE_TENSOR: int
MIZU_ZC_FLOOR: int
MIZU_ZC_FLOOR_RAW: int
MIZU_NAME_MAX: int
MIZU_HEADER_SIZE: int
MIZU_POOL_SLOT_MIN: int
MIZU_OPEN_CACHE_MAX: int
MIZU_DROP_SOURCE: int
MIZU_CODEC_MAGIC: int
MIZU_PYMIZU_CODEC_MAGIC: int
MIZU_PYMIZU_BUNDLE_MAGIC: int
MIZU_PYMIZU_PICKLE_MAGIC: int
MIZU_MORSEL_X_DESC: int
MIZU_MORSEL_X_RAW: int
MIZU_MORSEL_IDLE: int
MIZU_MORSEL_RUNNING: int
MIZU_MORSEL_ABANDONED: int
MIZU_MORSEL_T_TARGET: float
MIZU_MORSEL_BATCH_CAP: int
MIZU_ZC_FLAG_REFHELD: int
MIZU_ENTRY_RUNNER: int
MIZU_PY_CAPS: int
MIZU_PY_IDENT: int
MIZU_INTEROP_MAGIC: int
MIZU_IX_DEPTH_MAX: int
MIZU_IX_TAG_NIL: int
MIZU_IX_TAG_LGL1: int
MIZU_IX_TAG_INT: int
MIZU_IX_TAG_REAL: int
MIZU_IX_TAG_STR: int
MIZU_IX_TAG_BYTES: int
MIZU_IX_TAG_LGLV: int
MIZU_IX_TAG_INTV: int
MIZU_IX_TAG_REALV: int
MIZU_IX_TAG_CPLXV: int
MIZU_IX_TAG_RAWV: int
MIZU_IX_TAG_STRV: int
MIZU_IX_TAG_LIST: int
MIZU_IX_TAG_DICT: int
MIZU_IX_TAG_I64V: int
MIZU_IX_TAG_ATTR: int
MIZU_IX_TAG_CPLX: int
MIZU_IX_TAG_ERR: int
MIZU_IX_TAG_TASK: int
MIZU_IX_TAG_REF: int
MIZU_IX_TAG_TENSOR: int
MIZU_MIZL_TAG_REMOTE: int
MIZU_REF_ID_MAX: int
MIZU_IX_TASK_OFF_TAG: int
MIZU_IX_TASK_OFF_TARGET: int
MIZU_IX_TASK_OFF_KIND: int
MIZU_IX_TASK_NAME: int
MIZU_IX_TASK_SOURCE: int
MIZU_IX_TASK_RUNNER: int
MIZU_IX_TASK_KIND_N: int
MIZU_IX_RUNNER_GEN_SHIFT: int
MIZU_IX_ERR_HAS_INDEX: int
MIZU_IX_ERR_OVERHEAD: int
MIZU_IX_ERR_TYPE_SHARE: int
MIZU_SLOT_HDR_SIZE: int
MIZU_RS_HDR_SIZE: int
MIZU_ENTRY_HDR_SIZE: int
PYMIZU_CODEC_MAXDEPTH: int
PYMIZU_CODEC_CAP: int
PYMIZU_CODEC_SEEN_INLINE: int
PYMIZU_REF_HOPS: int
PYMIZU_MAP_STACK_PLAN_MAX: int
PYMIZU_TF_LEAVES_SEED: int
PYMIZU_PV_MAX: int
MIZU_EXIT_SHUTDOWN: int
MIZU_EXIT_OWNER_GONE: int
MIZU_EXIT_RETIRED: int
MIZU_EXIT_ERROR: int
PYMIZU_EXEC_FAIL_NONE: int
PYMIZU_EXEC_FAIL_DECODE: int
PYMIZU_EXEC_FAIL_GONE: int

class Sentinel:
    """A terminal state returned as a value (identity-tested)."""

    def __repr__(self) -> str: ...

FULL: Sentinel
TIMEOUT: Sentinel
CLOSED: Sentinel
PEER_GONE: Sentinel

def is_sentinel(x: Any) -> bool: ...
def _abi_version() -> int: ...
def _pickle_dumps(obj: Any) -> bytes: ...
def _pickle_dump_count() -> int: ...
def prune() -> list[str]: ...
def _tune_malloc() -> None: ...
def _test_fail(site: str) -> None: ...  # MIZU_TEST_HOOKS builds only
def _test_fail_hits(site: str) -> int: ...  # MIZU_TEST_HOOKS builds only
def _test_r_attrs_early(n: int) -> int: ...  # MIZU_TEST_HOOKS builds only
def _test_codec_fill(
    obj: Any, capacity: int
) -> int: ...  # MIZU_TEST_HOOKS builds only
def _test_task_frame_fill(
    pool: Any, frame: Any, capacity: int
) -> tuple[int, int]: ...  # MIZU_TEST_HOOKS builds only
def _test_mapres_fill(
    frame: Any, capacity: int
) -> tuple[int, int]: ...  # MIZU_TEST_HOOKS builds only
def _test_ix_fill(
    obj: Any, capacity: int
) -> tuple[int, int]: ...  # MIZU_TEST_HOOKS builds only
def _test_ix_runner_fill(
    name: str, capacity: int
) -> tuple[int, int]: ...  # MIZU_TEST_HOOKS builds only
def _test_ix_attr_fill(
    kind: str, obj: Any, capacity: int
) -> tuple[int, int]: ...  # MIZU_TEST_HOOKS builds only
def _test_ix_geometry(
    n: int, width: int
) -> int: ...  # MIZU_TEST_HOOKS builds only
def _test_ix_nd_geometry(
    shape: tuple[int, ...], w_in: int, w_out: int
) -> Any: ...  # MIZU_TEST_HOOKS builds only
def _test_ix_np_fill(
    arr: Any, n: int
) -> None: ...  # MIZU_TEST_HOOKS builds only
def _test_fc_err_reraise() -> None: ...  # MIZU_TEST_HOOKS builds only
def _test_layout_tree_fill(
    obj: Any, capacity: int
) -> tuple[int, int]: ...  # MIZU_TEST_HOOKS builds only
def _test_layout_check(
    data: bytes,
) -> tuple[int, ...]: ...  # MIZU_TEST_HOOKS builds only

class MizuError(Exception):
    """Base class for pymizu errors."""

class DeclinedError(TypeError):
    """A value sent to a peer of another language, outside the portable
    subset. `reason` includes the one-line rewrite guidance for the
    value."""

    path: str
    reason: str

class ForeignPayloadError(MizuError):
    """A received payload in a language-private or unrecognized format.

    Receiving consumes the message. An async drain rejects only the head
    waiter, then continues.
    """

class Frame:
    """A data.frame's Python home: named columns with a row count."""

    @property
    def names(self) -> tuple[str, ...]: ...
    @property
    def row_names(self) -> Any: ...
    def to_dict(self) -> dict[str, Any]: ...
    @classmethod
    def from_arrow(cls, obj: Any) -> Self: ...
    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any: ...
    def __len__(self) -> int: ...
    def __reduce__(self) -> Any: ...
    def _column(self, i: int, /) -> Any: ...

class ShmError(MizuError, OSError):
    """Shared-memory setup/teardown failure (also an OSError). `bytes`
    is the requested size of a region that was not created, None when a
    region was not opened."""

    bytes: int | None

class StartupError(MizuError):
    """A peer or worker failed to attach within the startup timeout."""

class StoppedError(MizuError):
    """The pool is stopped or stopping."""

class SlotsExhaustedError(MizuError):
    """No free result slots for a submission."""

class SubmitTimeoutError(MizuError, TimeoutError):
    """Submission timed out waiting for queue space (also a
    TimeoutError)."""

class CancelledError(MizuError):
    """The task was cancelled before it ran."""

class TaskError(MizuError):
    """A task raised; carries the error's type and traceback."""

    remote_type: str
    detail: str
    index: int  # set by Pool.map on the element-error path

class WorkerDiedError(MizuError):
    """The worker died while running the task."""

    slot: int | None  # None on the registry-read death verdict
    pid: int | None
    lost: list  # set by Pool.map on the worker-death path
    index: int  # the position stamp of collect_any

class TaskLostError(MizuError):
    """The task's data could not be read, and the worker is not known to
    have died (a vanished or unreadable shared region, not a dead worker)."""

class ConcurrentUseError(MizuError):
    """Two verbs ran at the same time in the same handle role: each
    handle role belongs to one thread at a time."""

class _Task:
    """A submitted-task handle."""

    @property
    def state(self) -> str: ...
    @property
    def pool(self) -> _Pool: ...
    def collect(self, timeout: float | None = None) -> Any: ...
    def cancel(self) -> bool: ...
    def collect_async(self) -> Any: ...  # an asyncio.Future
    def __await__(self) -> Any: ...

class _Channel:
    """Low-level channel handle (use pymizu.Channel)."""

    @property
    def token(self) -> str: ...
    def ready_wait(self, timeout: float) -> bool: ...
    def ready_set(self) -> None: ...
    def send(self, x: Any) -> Sentinel | None: ...
    def _send_error(self, exc: BaseException) -> bool: ...
    def send_batch(self, xs: Any) -> int: ...
    def recv(self, timeout: float | None = None) -> Any: ...
    def recv_batch(
        self, n: int = 256, timeout: float | None = None
    ) -> Any: ...
    def _recv_burst(self, n: int) -> list: ...
    def close(self, timeout: float = 5.0) -> bool: ...
    def close_signal(self) -> None: ...
    def destroy(self) -> None: ...
    def alive(self) -> bool: ...
    def info(self) -> dict: ...
    def _notify_arm(self, loop: Any, drain_cb: Any) -> bool: ...
    def _notify_rearm(self) -> bool: ...
    def _notify_disarm(self) -> None: ...
    @property
    def _aio(self) -> Any: ...
    @_aio.setter
    def _aio(self, v: Any) -> None: ...

class _Pool:
    """Low-level pool handle (use pymizu.Pool)."""

    @property
    def token(self) -> str: ...
    def ready_wait(self, slots: list, timeout: float) -> bool: ...
    def submit(
        self, payload: tuple, timeout: float | None = None
    ) -> _Task: ...
    def submit_batch(
        self, payloads: Iterable, timeout: float | None = None
    ) -> list: ...
    def collect_any(
        self, tasks: Iterable[_Task], timeout: float | None = None
    ) -> Any: ...
    def collect_all(
        self, tasks: Iterable[_Task], timeout: float | None = None
    ) -> Any: ...
    def retire(self, slot: int) -> None: ...
    def stop(self, timeout: float = 5.0) -> bool: ...
    def destroy(self) -> None: ...
    def info(self) -> dict: ...
    def dump(self) -> dict: ...
    def stats(self) -> dict: ...
    def set_trace(self, fn: Callable[[str, str], None] | None) -> None: ...
    def lame_duck(self) -> bool: ...
    def leave(self) -> None: ...
    def run(self) -> int: ...
    def _signals(self) -> Any: ...
    def _help_once(self) -> bool: ...
    def _map_caps(self) -> tuple: ...
    def _submit_runner(
        self, payload: tuple, timeout: float | None = None
    ) -> _Task: ...
    def _worker_ident(self) -> tuple[int, int] | None: ...
    def _exec_fail(self, on: int) -> None: ...  # test-only
    def _notify_arm(self, loop: Any, drain_cb: Any) -> None: ...
    def _notify_rearm(self) -> None: ...
    def _notify_disarm(self) -> None: ...
    def _task_notify(self, tasks: Iterable[_Task], on: bool) -> None: ...
    def _tasks_enroll(
        self,
        tasks: Iterable[_Task],
        any: bool = False,
        settle_cancelled: bool = False,
    ) -> bool: ...
    def _tasks_release(self, tasks: Iterable[_Task]) -> None: ...
    def _tasks_terminal(self, tasks: Iterable[_Task]) -> list: ...
    def _tasks_terminal_set(self, tasks: Iterable[_Task]) -> set: ...
    def _pump_singles(self, max_settle: int) -> tuple[int, int]: ...
    def _singles_add(self, task: _Task, future: Any) -> None: ...
    def _singles_remove(self, task: _Task) -> bool: ...
    def _singles_fail(self, exc: BaseException) -> int: ...
    def _exec_submit(
        self, payload: tuple, timeout: float | None = None
    ) -> tuple[_Task, bool]: ...
    def _tasks_collect_terminal(self, tasks: Iterable[_Task]) -> list: ...
    @property
    def _aio(self) -> Any: ...
    @_aio.setter
    def _aio(self, v: Any) -> None: ...

def _channel_new(
    capacity: int,
    slot_size: int,
    arena_size: int,
    spin: bool,
    drop: bytes,
) -> _Channel: ...
def _channel_attach(
    token: str, *, _ident: tuple[int, int] | None = None
) -> tuple: ...
def _pool_new(
    max_workers: int,
    max_submitters: int,
    injection_cap: int,
    per_worker_cap: int,
    result_slots: int,
    slot_size: int,
) -> _Pool: ...
def _pool_attach(token: str) -> _Pool: ...
def _pool_worker_join(
    token: str, slot: int, *, _ident: tuple[int, int] | None = None
) -> _Pool: ...
def _task_frame(fn: Any, args: tuple, kwargs: dict) -> tuple: ...
def _call_frame(spec: Any, ident: Any = None) -> tuple: ...
def _runner_frame(
    name: str, ordinal: int, generation: int, seed: Any
) -> tuple: ...
def _runner_gen_pack(ordinal: int, generation: int) -> int: ...
def _runner_gen_unpack(word: int) -> tuple[int, int]: ...
def _map_result(hist: list, vals: list | None) -> tuple: ...
def _batch_result(batch: list) -> tuple: ...
def _write_runner(
    name: str,
    ordinal: int,
    generation: int,
    seed: Any,
    target: int,
    ident: int,
) -> bytes: ...
def _map_desc_write(
    code: str,
    kind: int,
    args: tuple,
    kwargs: dict,
    x: Any,
    target: int,
) -> bytes: ...
def _map_desc_read(stream: bytes) -> tuple: ...
def _read_stream(stream: bytes) -> Any: ...
def _codec_stream(obj: Any) -> bytes | None: ...
def _buffer_type_probe(
    format: str | None, itemsize: int
) -> tuple[int, int, int, int, int]: ...
def _write_stream(obj: Any) -> bytes: ...
def _read_task(stream: bytes) -> tuple: ...
def _write_task(
    code: str,
    kind: int,
    args: tuple,
    kwargs: dict,
    target: int,
    ident: int,
) -> bytes: ...
def _write_err(
    type: str,
    message: str,
    detail: str,
    index: int | None = None,
    budget: int = 240,
) -> bytes: ...

# Frame internals (src/interop_frame.c), test-only.
def _frame_rebuild(names: list, columns: list, rn: Any) -> Frame: ...
def _frame_debug(frame: Frame) -> dict: ...
def _frame_input(frame: Frame, inline_max: int, /) -> Frame | None: ...
def _frame_inputs_live() -> int: ...
def _region_zc(name: str, /) -> tuple[int, int] | None: ...

# Tensors (src/tensor.c). The view is what a receive returns when neither
# torch nor numpy can hold the tensor; the functions are test-only.
class _TensorView:
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def strides(self) -> tuple[int, ...]: ...
    @property
    def dtype(self) -> str: ...
    @property
    def home(self) -> int: ...
    @property
    def refcount(self) -> int | None: ...
    @property
    def flags(self) -> int | None: ...
    @property
    def identifier(self) -> str | None: ...
    def __dlpack__(
        self,
        *,
        stream: Any = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
        read_only: bool = False,
    ) -> Any: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...
    def __buffer__(self, flags: int, /) -> memoryview: ...

def _tensor_view(layout: bytes, /) -> _TensorView: ...
def _tensor_ref(obj: Any, /) -> str | None: ...
def _tensor_classify(
    obj: Any, accept: int, /
) -> tuple[str, str | int | None]: ...
def _tensor_live() -> int: ...

# Interop / layout internals (src/interop.c, src/layout.c), test-only.
def _channel_send_raw(
    h: _Channel, payload: bytes | tuple[str, int]
) -> Sentinel | None: ...
def _debug_export_spans() -> list: ...
def _layout_leaf(obj: Any) -> tuple[bytes, bytes] | None: ...

# Parallel-map support (src/map.c); capsules are opaque region handles.
def _map_probe_x(x: Any, convert: bool) -> tuple: ...
def _view_check(x: Any) -> bool: ...
def _factor_register(cls: type) -> None: ...
def _factor_codes(codes: Any, nlev: int, base: int) -> bytes: ...
def _factor_arrow(
    codes: bytes, levels: tuple[str, ...], ordered: bool
) -> tuple[Any, Any]: ...
def _map_stage(
    desc: bytes,
    x: Any,
    n: int,
    morsel_size: int,
    template: Any,
    convert: bool,
    lang: int,
) -> tuple: ...
def _map_open(name: str) -> Any: ...
def _map_close(capsule: Any) -> None: ...
def _map_header(capsule: Any) -> dict: ...
def _map_desc(capsule: Any) -> bytes: ...
def _map_x_view(capsule: Any) -> Any: ...
def _map_next(capsule: Any, signals: Any, ordinal: int, gen: int) -> Any: ...
def _map_cancel_set(capsule: Any) -> None: ...
def _map_cancel_get(capsule: Any) -> bool: ...
def _map_reset(capsule: Any) -> int: ...
def _map_swap_x(capsule: Any, x: Any, convert: bool, lang: int) -> None: ...
def _map_reset_swap_x(
    capsule: Any, x: Any, convert: bool, lang: int
) -> int: ...
def _map_abandon(capsule: Any, k: int, gen: int) -> Any: ...
def _map_lost(capsule: Any, hists: list) -> list: ...
def _map_write(capsule: Any, lo: int, values: Any) -> None: ...
def _map_gather(capsule: Any) -> bytearray: ...
def _map_gather_into(capsule: Any, out: Any, byte_offset: int) -> None: ...
def _map_gather_view(capsule: Any) -> Any: ...
