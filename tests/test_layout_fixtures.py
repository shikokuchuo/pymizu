from pathlib import Path

import pytest

import pymizu
from pymizu import _pymizu


def _fixture(name):
    path = Path(__file__).parent / "interop-corpus" / "layout.txt"
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        key, value = (part.strip() for part in line.split("|"))
        if key == name:
            return bytes.fromhex(value)
    raise AssertionError(f"missing layout fixture {name}")


def test_frame_a_interchange_literal_writer_and_reader():
    expected = _fixture("frame-a-ix")
    frame = _pymizu._frame_rebuild(
        ["x", "s"],
        [("i", [1, None, 999]), ("s", ["a", None, "bc"])],
        None,
    )
    assert _pymizu._write_stream(frame) == expected

    got = _pymizu._read_stream(expected)
    assert got.names == ("x", "s")
    assert got.row_names is None
    values = got.to_dict()
    assert values["x"].tolist()[0] == 1
    assert values["x"].tolist()[2] == 999
    assert values["s"] == ["a", None, "bc"]


def test_mizs_literal_leaf_writer_and_reader_geometry():
    expected = _fixture("mizs-two-utf8")
    body, blob = _pymizu._layout_leaf(["a", "bc"])
    assert blob == b""
    assert expected[0] == 0x53 and expected[64] == 0x03
    assert body[0] == 0xFF
    # alignment gaps are unwritten; only the addressed sections are wire data
    assert body[64:88] == expected[128:152]
    assert body[128:130] == expected[192:194]
    assert body[192:] == expected[256:]
    if hasattr(_pymizu, "_test_layout_check"):
        assert _pymizu._test_layout_check(expected) == (2, 195, 0)


def test_mizh_literal_named_leaf_writer_and_attr_reader():
    np = pytest.importorskip("numpy")
    expected = _fixture("mizh-int-named")
    value = np.array([7, 9], dtype=np.int32).view(pymizu.DimArray)
    value.names = ("a", "b")
    body, blob = _pymizu._layout_leaf(value)
    assert expected[:64] + body + blob == expected
    assert body == bytes.fromhex("0700000009000000")
    assert _pymizu._read_stream(blob) == {"names": ["a", "b"]}
    if hasattr(_pymizu, "_test_layout_check"):
        assert _pymizu._test_layout_check(expected) == (13, 2, 0, 0)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("frame-a-mizl", (2, 13, 128, 12, 3, 0)),
        ("mizl-remote-leaf", (1, 33, 128, 15, 3, 0)),
        # a root's shared-reference table leaves its directory readable
        ("mizl-table", (1, 33, 128, 15, 3, 0)),
    ],
)
def test_mizl_literal_reader_geometry(name, expected):
    if not hasattr(_pymizu, "_test_layout_check"):
        pytest.skip("requires MIZU_TEST_HOOKS")
    data = _fixture(name)
    assert _pymizu._test_layout_check(data) == expected
    if name == "mizl-remote-leaf":
        assert data[128:143] == b"/mizu_remote[1]"
