import re
from pathlib import Path

import pymizu
from pymizu import _aio, _map


def _policy():
    path = Path(__file__).parent / "interop-corpus" / "policy-parity.txt"
    rows = {}
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        key, value = (part.strip() for part in line.split("|"))
        rows[key] = int(value)
    return rows


def test_independent_policy_parity_fixture():
    policy = _policy()
    assert policy == {
        "notify-quantum": 2048,
        "morsel-cap": 256,
        "morsels-per-runner": 256,
    }
    assert _aio._QUANTUM_N == policy["notify-quantum"]
    assert _map._MORSEL_CAP == policy["morsel-cap"]
    assert _map._MORSELS_PER_RUNNER == policy["morsels-per-runner"]


def test_recv_batch_async_docstring_names_binding_quantum():
    doc = pymizu.Channel.recv_batch_async.__doc__
    match = re.search(r"drain quantum \((\d+)\)", doc)
    assert match is not None
    assert (
        int(match.group(1)) == _aio._QUANTUM_N == _policy()["notify-quantum"]
    )


def test_representative_morsel_geometry_uses_the_same_policy():
    policy = _policy()
    per_runner = policy["morsels-per-runner"]
    cap = policy["morsel-cap"]

    n = 4 * per_runner * 100
    assert _map._morsel_geometry(n, None, 4, 4, 4) == (
        4,
        100,
        4 * per_runner,
    )

    n = 4 * per_runner * (cap + 1)
    assert _map._morsel_geometry(n, None, 4, 4, 4) == (
        4,
        cap,
        4 * per_runner * (cap + 1) // cap,
    )
    assert _map._morsel_geometry(100, 7, 1, 1, 1) == (1, 15, 7)
    assert _map._morsel_geometry(1000, None, 8, 3, 2) == (2, 1, 1000)
    assert _map._morsel_geometry(0, None, 8, 3, 2) == (2, 1, 0)
