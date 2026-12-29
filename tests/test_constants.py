import pymizu
from pymizu import _pymizu

EXPECTED = {
    "MIZU_ABI_VERSION": 2,
    "MIZU_KIND_INLINE": 0,
    "MIZU_KIND_ARENA": 1,
    "MIZU_KIND_SHM_RAW": 2,
    "MIZU_KIND_RAWVEC": 3,
    "MIZU_KIND_SHM_VEC": 4,
    "MIZU_KIND_REF": 5,
    "MIZU_KIND_NIL": 6,
    "MIZU_KIND_STR1": 7,
    "MIZU_KIND_RAWSPILL": 8,
    "MIZU_CAP_MIZS": 1,
    "MIZU_CAP_ATTRS": 2,
    "MIZU_CAP_MIZL": 4,
    "MIZU_CAP_TASKREF": 8,
    "MIZU_CAP_MIZL_REF": 16,
    "MIZU_CAP_MIZL_TSN": 32,
    "MIZU_CAP_MIZL_U64V": 64,
    "MIZU_CAP_LABELED": 128,
    "MIZU_CAP_ORDERED": 256,
    "MIZU_CAP_LABELED_STR": 512,
    "MIZU_CAP_LABELED_FACTOR": 1024,
    "MIZU_CAP_MIZT": 2048,
    "MIZU_LANG_NONE": 0,
    "MIZU_LANG_BYTES": 1,
    "MIZU_LANG_R": 2,
    "MIZU_LANG_PYTHON": 3,
    "MIZU_TYPE_LGL": 10,
    "MIZU_TYPE_INT": 13,
    "MIZU_TYPE_REAL": 14,
    "MIZU_TYPE_CPLX": 15,
    "MIZU_TYPE_STR": 16,
    "MIZU_TYPE_VEC": 19,
    "MIZU_TYPE_RAW": 24,
    "MIZU_TYPE_INT64": 32,
    "MIZU_TYPE_TENSOR": 34,
    "MIZU_ZC_FLOOR": 32768,
    "MIZU_ZC_FLOOR_RAW": 262144,
    "MIZU_NAME_MAX": 30,
    "MIZU_HEADER_SIZE": 64,
    "MIZU_POOL_SLOT_MIN": 128,
    "MIZU_OPEN_CACHE_MAX": 16,
    "MIZU_DROP_SOURCE": 83,
    "MIZU_CODEC_MAGIC": 82,
    "MIZU_PYMIZU_CODEC_MAGIC": 80,
    "MIZU_PYMIZU_BUNDLE_MAGIC": 81,
    "MIZU_PYMIZU_PICKLE_MAGIC": 128,
    "MIZU_MORSEL_X_DESC": 0,
    "MIZU_MORSEL_X_RAW": 1,
    "MIZU_MORSEL_IDLE": 0,
    "MIZU_MORSEL_RUNNING": 1,
    "MIZU_MORSEL_ABANDONED": 2,
    "MIZU_MORSEL_T_TARGET": 0.0002,
    "MIZU_MORSEL_BATCH_CAP": 64,
    "MIZU_ZC_FLAG_REFHELD": 1,
    "MIZU_ENTRY_RUNNER": 1,
    "MIZU_PY_CAPS": 4095,
    "MIZU_PY_IDENT": 17587891077123,
    "MIZU_INTEROP_MAGIC": 73,
    "MIZU_IX_DEPTH_MAX": 64,
    "MIZU_IX_TAG_NIL": 0,
    "MIZU_IX_TAG_LGL1": 1,
    "MIZU_IX_TAG_INT": 2,
    "MIZU_IX_TAG_REAL": 3,
    "MIZU_IX_TAG_STR": 4,
    "MIZU_IX_TAG_BYTES": 5,
    "MIZU_IX_TAG_LGLV": 6,
    "MIZU_IX_TAG_INTV": 7,
    "MIZU_IX_TAG_REALV": 8,
    "MIZU_IX_TAG_CPLXV": 9,
    "MIZU_IX_TAG_RAWV": 10,
    "MIZU_IX_TAG_STRV": 11,
    "MIZU_IX_TAG_LIST": 12,
    "MIZU_IX_TAG_DICT": 13,
    "MIZU_IX_TAG_I64V": 14,
    "MIZU_IX_TAG_ATTR": 15,
    "MIZU_IX_TAG_CPLX": 16,
    "MIZU_IX_TAG_ERR": 17,
    "MIZU_IX_TAG_TASK": 18,
    "MIZU_IX_TAG_REF": 19,
    "MIZU_IX_TAG_TENSOR": 20,
    "MIZU_MIZL_TAG_REMOTE": 33,
    "MIZU_REF_ID_MAX": 255,
    "MIZU_IX_TASK_OFF_TAG": 2,
    "MIZU_IX_TASK_OFF_TARGET": 3,
    "MIZU_IX_TASK_OFF_KIND": 4,
    "MIZU_IX_TASK_NAME": 0,
    "MIZU_IX_TASK_SOURCE": 1,
    "MIZU_IX_TASK_RUNNER": 2,
    "MIZU_IX_TASK_KIND_N": 3,
    "MIZU_IX_RUNNER_GEN_SHIFT": 32,
    "MIZU_IX_ERR_HAS_INDEX": 1,
    "MIZU_IX_ERR_OVERHEAD": 25,
    "MIZU_IX_ERR_TYPE_SHARE": 128,
    "MIZU_SLOT_HDR_SIZE": 16,
    "MIZU_RS_HDR_SIZE": 40,
    "MIZU_ENTRY_HDR_SIZE": 40,
    "PYMIZU_CODEC_MAXDEPTH": 500,
    "PYMIZU_CODEC_CAP": 64,
    "PYMIZU_CODEC_SEEN_INLINE": 16,
    "PYMIZU_REF_HOPS": 8,
    "PYMIZU_MAP_STACK_PLAN_MAX": 8,
    "PYMIZU_TF_VIEWS_SEED": 4,
    "PYMIZU_TF_KINDS_SEED": 16,
    "PYMIZU_TENSORREF_MAX": 43,
    "PYMIZU_PV_MAX": 256,
    "MIZU_EXIT_SHUTDOWN": 0,
    "MIZU_EXIT_OWNER_GONE": 1,
    "MIZU_EXIT_RETIRED": 2,
    "MIZU_EXIT_ERROR": 3,
    "PYMIZU_EXEC_FAIL_NONE": 0,
    "PYMIZU_EXEC_FAIL_DECODE": 1,
    "PYMIZU_EXEC_FAIL_GONE": 2,
}


def test_private_constants_known_values_and_no_aliases():
    actual = {
        name: getattr(_pymizu, name)
        for name in dir(_pymizu)
        if name.startswith(("MIZU_", "PYMIZU_"))
    }
    assert actual == EXPECTED
    assert all(
        type(value) is int
        for value in actual.values()
        if isinstance(value, int)
    )
    assert type(actual["MIZU_MORSEL_T_TARGET"]) is float
    assert _pymizu.MIZU_PY_IDENT == (4095 << 32) | 3
    assert _pymizu.MIZU_PY_IDENT > 2**32
    assert not any(hasattr(pymizu, name) for name in EXPECTED)


def test_production_constants_are_cached_at_initialization():
    from pymizu import _map, child, worker

    assert pymizu._DROP_SOURCE == 83
    assert child._DROP_SOURCE == 83
    assert worker._EXIT_RETIRED == 2
    assert pymizu._LANG_R == 2
    assert pymizu._LANG_PYTHON == 3
    assert _map._X_RAWBUF == 1
    assert _map._INTEROP_MAGIC == 73
    assert (
        _map._MORSEL_IDLE,
        _map._MORSEL_RUNNING,
        _map._MORSEL_ABANDONED,
    ) == (
        0,
        1,
        2,
    )
    assert _map._TAG_COMPLEX == 15
    assert set(_map._TAG_NP) == {24, 14, 13, 10, 15, 32}
    assert set(_map._TAG_MV) == {24, 14, 13, 10, 32}
