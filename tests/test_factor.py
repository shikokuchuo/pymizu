import copy
import gc
import pickle

import pytest
from tests.helpers import CAPS_R, foreign_pair

import pymizu
from pymizu import Factor, _pymizu

ORDERED = _pymizu.MIZU_CAP_ORDERED
NAMED = _pymizu.MIZU_CAP_LABELED_FACTOR


def plain():
    return Factor(["b", "a", None, "b"], levels=["a", "b", "c"])


def named():
    return Factor(
        ["b", "a", None, "b"],
        levels=["a", "b", "c"],
        names=["p", None, "", "p"],
    )


def ordered():
    return Factor(["lo", "hi", None], levels=["lo", "hi"], ordered=True)


def roundtrip(x):
    return _pymizu._read_stream(_pymizu._write_stream(x))


def test_factor_sequence_surface():
    f = named()
    assert len(f) == 4
    assert list(f) == ["b", "a", None, "b"]
    assert [f[i] for i in range(4)] == list(f)
    assert f[-1] == "b"
    assert list(reversed(f)) == ["b", None, "a", "b"]
    assert "a" in f and None in f and "c" not in f
    assert f.index("a") == 1 and f.count("b") == 2
    with pytest.raises(IndexError):
        f[4]
    assert f.levels == ("a", "b", "c")
    assert f.ordered is False
    assert f.names == ("p", None, "", "p")
    assert f.codes.tolist() == [1, 0, -1, 1]
    assert f.codes.readonly and f.codes.format == "i"
    assert repr(f) == "Factor(['b', 'a', None, 'b'], levels=['a', 'b', 'c'])"
    assert repr(ordered()).endswith("ordered=True)")
    assert repr(Factor(["a"] * 11)).count("'a'") == 11
    assert ", ..." in repr(Factor(["a"] * 11))
    with pytest.raises(TypeError):
        hash(f)
    with pytest.raises(AttributeError):
        f.levels = ("x",)
    with pytest.raises(TypeError):
        memoryview(f)


def test_factor_default_levels_are_sorted_unique():
    f = Factor(["b", "a", None, "b"])
    assert f.levels == ("a", "b")
    assert f.codes.tolist() == [1, 0, -1, 1]
    assert Factor([]).levels == ()
    assert Factor([None, None]).codes.tolist() == [-1, -1]
    assert Factor(["a"], ordered=1).ordered is True


def test_factor_slices_keep_levels_and_names():
    f = named()
    s = f[1:]
    assert type(s) is Factor
    assert list(s) == ["a", None, "b"]
    assert s.levels == f.levels
    assert s.names == (None, "", "p")
    assert f[::2].names == ("p", "")
    assert f[::-1].codes.tolist() == [1, -1, 0, 1]
    assert ordered()[:1].ordered is True
    assert len(f[4:]) == 0 and f[4:].names == ()
    assert plain()[1:].names is None


def test_factor_to_list_carries_names():
    assert plain().to_list() == ["b", "a", None, "b"]
    assert type(plain().to_list()) is list
    out = named().to_list()
    assert type(out) is pymizu.StringVector
    assert out == ["b", "a", None, "b"]
    assert out.names == ("p", None, "", "p")


def test_factor_equality_covers_every_field():
    f = named()
    assert f == named()
    assert f != plain()
    assert f != Factor(list(f), levels=["a", "b", "c", "d"], names=f.names)
    assert ordered() != Factor(list(ordered()), levels=["lo", "hi"])
    assert f != ["b", "a", None, "b"]
    assert plain() != Factor(["b", "a", None, "a"], levels=["a", "b", "c"])


def test_factor_copy_and_pickle_keep_names():
    for f in (plain(), named(), ordered(), Factor([])):
        assert copy.copy(f) is f
        assert copy.deepcopy(f) is f
        for protocol in range(2, pickle.HIGHEST_PROTOCOL + 1):
            g = pickle.loads(pickle.dumps(f, protocol))
            assert type(g) is Factor
            assert g == f


def test_factor_pickle_state_is_validated():
    fn, (codes, levels, is_ordered, names) = plain().__reduce__()
    assert fn(codes, levels, is_ordered, names) == plain()
    bad = (5).to_bytes(4, "little", signed=True) * 4
    with pytest.raises(ValueError, match="outside the levels"):
        fn(bad, levels, is_ordered, names)
    with pytest.raises(ValueError, match="names"):
        fn(codes, levels, is_ordered, ("only",))


def test_factor_from_codes():
    f = Factor.from_codes([1, 0, None, -1], ["a", "b"], ordered=True)
    assert list(f) == ["b", "a", None, None]
    assert f.ordered is True
    g = Factor.from_codes(f.codes, f.levels, ordered=True)
    assert g == f
    strided = Factor.from_codes([0, 0, 1, 1], ["a", "b"]).codes[::2]
    assert Factor.from_codes(strided, ["a", "b"]).codes.tolist() == [0, 1]
    assert Factor.from_codes([], []).levels == ()
    for bad in ([2], [-2], [2**40], [0, 1, 2]):
        with pytest.raises(ValueError, match="outside the levels"):
            Factor.from_codes(bad, ["a", "b"])
    with pytest.raises(ValueError, match="outside the levels"):
        Factor.from_codes([0], [])


@pytest.mark.parametrize(
    ("kwargs", "exc"),
    [
        ({"values": ["z"], "levels": ["a"]}, ValueError),
        ({"values": ["a"], "levels": ["a", "a"]}, ValueError),
        ({"values": ["a"], "levels": ["a", None]}, TypeError),
        ({"values": ["a"], "levels": "a"}, TypeError),
        ({"values": "abc"}, TypeError),
        ({"values": [1, 2]}, TypeError),
        ({"values": ["a"], "names": ["x", "y"]}, ValueError),
        ({"values": ["a"], "names": [1]}, TypeError),
        ({"values": ["a"], "names": "x"}, TypeError),
    ],
    ids=str,
)
def test_factor_construction_validates(kwargs, exc):
    with pytest.raises(exc):
        Factor(**kwargs)


def test_factor_inline_stream_roundtrip():
    for f in (
        plain(),
        named(),
        ordered(),
        Factor([]),
        Factor([None, None]),
        Factor(["x"]),
        Factor(["x"], names=["n"]),
        Factor(["lo"], levels=["lo", "hi"], ordered=True, names=[None]),
    ):
        got = roundtrip(f)
        assert type(got) is Factor
        assert got == f
        assert _pymizu._write_stream(got) == _pymizu._write_stream(f)
    nested = roundtrip({"k": named(), "l": [plain(), 1]})
    assert nested["k"] == named()
    assert nested["l"][0] == plain()


def test_factor_str_subclasses_cross_stream_and_arrow():
    class Label(str):
        pass

    f = Factor(
        [Label("b"), Label("a")],
        levels=[Label("a"), Label("b")],
        names=[Label("first"), Label("second")],
    )
    assert roundtrip(f) == f
    schema, array = f.__arrow_c_array__()
    del schema, array


def test_factor_names_ride_first_in_the_attribute_dict():
    stream = _pymizu._write_stream(Factor(["x", "y"], names=["p", "q"]))
    assert stream.index(b"names") < stream.index(b"levels")
    assert stream.index(b"levels") < stream.index(b"class")


def test_factor_reader_rejects_malformed_shapes():
    good = bytearray(_pymizu._write_stream(Factor(["a", "b"])))
    second_code = 2 + 1 + 9 + 4
    assert good[second_code : second_code + 4] == (2).to_bytes(4, "little")
    good[second_code : second_code + 4] = (3).to_bytes(4, "little")
    with pytest.raises(pymizu.MizuError, match="outside the levels"):
        _pymizu._read_stream(bytes(good))
    dup = _pymizu._write_stream(Factor(["a", "b"])).replace(b"b", b"a")
    with pytest.raises(pymizu.MizuError, match="duplicate factor levels"):
        _pymizu._read_stream(dup)


def test_factor_capability_gates_decline_at_send():
    h, p = foreign_pair(CAPS_R)
    try:
        h.send(plain())
        assert p.recv(5) == plain()
        with pytest.raises(pymizu.DeclinedError, match="ordered factor"):
            h.send(ordered())
        with pytest.raises(pymizu.DeclinedError, match="named factor"):
            h.send(named())
        with pytest.raises(pymizu.DeclinedError, match="named factor"):
            h.send([1, named()])
    finally:
        p.destroy()
        h.destroy()
    h, p = foreign_pair(CAPS_R | ORDERED)
    try:
        h.send(ordered())
        assert p.recv(5) == ordered()
        with pytest.raises(pymizu.DeclinedError, match="named factor"):
            h.send(named())
    finally:
        p.destroy()
        h.destroy()
    both = Factor(["lo"], levels=["lo", "hi"], ordered=True, names=["n"])
    h, p = foreign_pair(CAPS_R | NAMED)
    try:
        h.send(named())
        assert p.recv(5) == named()
        with pytest.raises(pymizu.DeclinedError, match="ordered factor"):
            h.send(both)
    finally:
        p.destroy()
        h.destroy()
    h, p = foreign_pair(CAPS_R | ORDERED | NAMED)
    try:
        h.send(both)
        assert p.recv(5) == both
    finally:
        p.destroy()
        h.destroy()


def test_factor_staging_precedes_the_arrow_front_end():
    h, p = foreign_pair(CAPS_R | NAMED)
    try:
        h.send(named())
        got = p.recv(5)
        assert type(got) is Factor
        assert got.names == named().names
    finally:
        p.destroy()
        h.destroy()


def test_large_factor_crosses_by_value():
    n = 60000
    f = Factor.from_codes(
        [i % 3 - 1 for i in range(n)],
        ["a", "b"],
        names=[f"n{i}" for i in range(n)],
    )
    assert not _pymizu._view_check(f)
    h, p = foreign_pair(CAPS_R | NAMED)
    try:
        h.send(f)
        got = p.recv(10)
        assert got == f
        h.send({"f": f, "tail": [1.5] * 4})
        assert p.recv(10)["f"] == f
    finally:
        p.destroy()
        h.destroy()


def test_region_factor_ref_survives_codes_access():
    f = Factor.from_codes([i % 2 for i in range(60000)], ["a", "b"])
    h, p = foreign_pair(CAPS_R)
    try:
        h.send(f)
        got = p.recv(10)
        assert got._view is not None
        assert got.codes[:3].tolist() == [0, 1, 0]
        p.send(got)
        echoed = h.recv(10)
        assert echoed._view is not None
        assert echoed == got
    finally:
        p.destroy()
        h.destroy()


def test_factor_arrow_export():
    pa = pytest.importorskip("pyarrow")
    f = named()
    arr = pa.array(f)
    arr.validate(full=True)
    assert arr.type == pa.dictionary(pa.int32(), pa.string())
    assert arr.to_pylist() == list(f)
    assert arr.null_count == 1
    assert arr.dictionary.to_pylist() == list(f.levels)
    assert arr.indices.to_pylist() == [1, 0, None, 1]
    assert pa.array(ordered()).type.ordered
    assert pa.array(plain()).null_count == 1
    assert pa.array(Factor(["a", "b"])).null_count == 0
    empty = pa.array(Factor([]))
    empty.validate(full=True)
    assert len(empty) == 0 and len(empty.dictionary) == 0
    na = pa.array(Factor([None] * 9))
    na.validate(full=True)
    assert na.null_count == 9
    wide = pa.array(Factor([f"s{i}" for i in range(17)] + [None]))
    wide.validate(full=True)
    assert wide.to_pylist()[-1] is None and wide.to_pylist()[16] == "s16"


def test_factor_arrow_export_outlives_the_factor():
    pa = pytest.importorskip("pyarrow")
    f = Factor(["é", "b", None] * 1000, levels=["b", "é"])
    schema_cap, array_cap = f.__arrow_c_array__()
    del schema_cap, array_cap
    arr = pa.array(f)
    del f
    gc.collect()
    arr.validate(full=True)
    assert arr.to_pylist()[:3] == ["é", "b", None]
    levels = arr.dictionary
    del arr
    gc.collect()
    assert levels.to_pylist() == ["b", "é"]


def test_factor_arrow_helper_validates():
    with pytest.raises(ValueError, match="outside the levels"):
        _pymizu._factor_arrow((3).to_bytes(4, "little"), ("a",), False)
    with pytest.raises(TypeError):
        _pymizu._factor_arrow(b"\x00" * 3, ("a",), False)
    with pytest.raises(TypeError):
        _pymizu._factor_arrow(b"\x00" * 4, ("a", 1), False)
    with pytest.raises(ValueError, match="base"):
        _pymizu._factor_codes(b"", 0, 2)
    with pytest.raises(ValueError, match="int32"):
        _pymizu._factor_codes(b"\x00" * 3, 1, 0)


def test_factor_feeds_polars_and_pandas():
    pl = pytest.importorskip("polars")
    s = pl.Series(ordered())
    assert s.to_list() == ["lo", "hi", None]
    assert s.dtype in (pl.Categorical, pl.Enum) or isinstance(s.dtype, pl.Enum)
    pd = pytest.importorskip("pandas")
    f = ordered()
    cat = pd.Categorical.from_codes(f.codes, f.levels, ordered=f.ordered)
    assert cat.tolist()[:2] == ["lo", "hi"]
    assert list(cat.categories) == ["lo", "hi"] and cat.ordered


def test_arrow_dictionary_still_crosses_as_a_factor():
    pa = pytest.importorskip("pyarrow")
    h, p = foreign_pair(CAPS_R | ORDERED)
    try:
        h.send(pa.array(ordered()))
        got = p.recv(5)
        assert got == ordered()
    finally:
        p.destroy()
        h.destroy()
