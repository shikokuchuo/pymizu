"""An immutable categorical vector for R factors."""

from __future__ import annotations

from array import array as _array
from collections.abc import Iterable as _Iterable
from collections.abc import Iterator as _Iterator
from typing import Any as _Any
from typing import overload as _overload

from . import _pymizu
from ._stringvector import StringVector as _StringVector


def _levels_tuple(levels: _Any) -> tuple[str, ...]:
    if isinstance(levels, str):
        raise TypeError("levels must be a sequence of str, not a single str")
    out = tuple(levels)
    if not all(isinstance(lv, str) for lv in out):
        raise TypeError("every level must be a str")
    if len(set(out)) != len(out):
        raise ValueError("levels must be unique")
    return out


def _names_tuple(names: _Any, n: int) -> tuple[str | None, ...] | None:
    if names is None:
        return None
    if isinstance(names, str):
        raise TypeError("names must be a sequence of str or None")
    out = tuple(names)
    if not all(nm is None or isinstance(nm, str) for nm in out):
        raise TypeError("every name must be a str or None")
    if len(out) != n:
        raise ValueError(f"names has {len(out)} entries for {n} elements")
    return out


def _codes_bytes(codes: _Any, nlev: int) -> bytes:
    try:
        view = memoryview(codes)
    except TypeError:
        view = None
    if (
        view is None
        or view.ndim != 1
        or view.format not in ("i", "<i", "=i")
        or not view.c_contiguous
    ):
        try:
            codes = _array("i", [-1 if c is None else c for c in codes])
        except OverflowError:
            raise ValueError("a code is outside the levels") from None
    return _pymizu._factor_codes(codes, nlev, 0)


def _rebuild(
    codes: bytes,
    levels: tuple[str, ...],
    ordered: bool,
    names: tuple[str | None, ...] | None,
) -> Factor:
    return Factor.from_codes(
        memoryview(codes).cast("i"), levels, ordered=ordered, names=names
    )


class Factor:
    """An immutable sequence of category labels: the home of an R factor.

    A standalone R factor arrives as a `Factor`, and a `Factor` sent to R
    arrives as a factor. An unmodified echo is `identical()` in R, including
    the level order, unused levels, an ordered factor's ordering and element
    names.

    It behaves as a read-only sequence of `str | None`, with `None` for
    `NA`: `len()`, indexing, iteration and `list()` all yield labels. A slice
    is a `Factor` with the same levels and the matching names.
    [`codes`](`pymizu.Factor.codes`) holds zero-based positions into
    [`levels`](`pymizu.Factor.levels`), with `-1` for `NA`.

    Any Arrow consumer takes one as a dictionary array: `pa.array(f)` or
    `pl.Series(f)`. Names do not cross that export, since Arrow has no
    element labels. For pandas, use
    `pd.Categorical.from_codes(f.codes, f.levels, ordered=f.ordered)`.

    Parameters
    ----------
    values
        The labels: an iterable of `str` or `None`.
    levels
        The categories, in order. Defaults to the sorted unique labels. A
        label that is not a level raises `ValueError`.
    ordered
        Whether the levels are ordered, as R's `ordered()`.
    names
        Element names: one `str` or `None` per element.

    Examples
    --------
    ```{python}
    import pymizu

    f = pymizu.Factor(["lo", "hi", None, "lo"], levels=["lo", "mid", "hi"])
    list(f)
    ```

    ```{python}
    list(f.codes), f.levels
    ```
    """

    __slots__ = ("_codes", "_levels", "_n", "_names", "_ordered", "_view")

    _codes: bytes | None
    _levels: tuple[str, ...]
    _n: int
    _names: tuple[str | None, ...] | None
    _ordered: bool
    _view: _Any

    def __init__(
        self,
        values: _Iterable[str | None],
        levels: _Iterable[str] | None = None,
        *,
        ordered: bool = False,
        names: _Iterable[str | None] | None = None,
    ) -> None:
        if isinstance(values, str):
            raise TypeError("values must be an iterable of str or None")
        vals = list(values)
        if not all(v is None or isinstance(v, str) for v in vals):
            raise TypeError("every value must be a str or None")
        if levels is None:
            levels = sorted({v for v in vals if v is not None})
        lv = _levels_tuple(levels)
        index = {level: i for i, level in enumerate(lv)}
        try:
            codes = _array("i", [-1 if v is None else index[v] for v in vals])
        except KeyError as e:
            raise ValueError(f"value {e.args[0]!r} is not a level") from None
        self._set(codes.tobytes(), None, lv, ordered, names)

    def _set(
        self,
        codes: bytes | None,
        view: _Any,
        levels: tuple[str, ...],
        ordered: _Any,
        names: _Any,
    ) -> None:
        self._codes = codes
        self._view = view
        self._levels = levels
        self._ordered = bool(ordered)
        nbytes = len(codes) if codes is not None else memoryview(view).nbytes
        self._n = nbytes // 4
        self._names = _names_tuple(names, self._n)

    @classmethod
    def from_codes(
        cls,
        codes: _Any,
        levels: _Iterable[str],
        *,
        ordered: bool = False,
        names: _Iterable[str | None] | None = None,
    ) -> Factor:
        """Build a factor from zero-based codes.

        Parameters
        ----------
        codes
            Positions into `levels`: an int32 buffer, or an iterable of
            `int` or `None`. `-1` and `None` both mean `NA`.
        levels
            The categories, in order.
        ordered
            Whether the levels are ordered.
        names
            Element names: one `str` or `None` per element.

        Returns
        -------
            The factor.

        Raises
        ------
        ValueError
            A code is outside the levels.
        """
        lv = _levels_tuple(levels)
        self = cls.__new__(cls)
        self._set(_codes_bytes(codes, len(lv)), None, lv, ordered, names)
        return self

    @classmethod
    def _from_wire(
        cls,
        codes: bytes | None,
        view: _Any,
        levels: tuple[str, ...],
        ordered: bool,
        names: tuple[str | None, ...] | None,
    ) -> Factor:
        self = cls.__new__(cls)
        self._set(codes, view, levels, ordered, names)
        return self

    def _zero(self) -> bytes:
        if self._codes is None:
            self._codes = _pymizu._factor_codes(
                self._view, len(self._levels), 1
            )
        return self._codes

    def _labels(self) -> list[str | None]:
        lv = self._levels
        if self._codes is not None:
            codes = memoryview(self._codes).cast("i")
            return [None if c < 0 else lv[c] for c in codes]
        codes = memoryview(self._view).cast("B").cast("i")
        return [None if c < 0 else lv[c - 1] for c in codes]

    @property
    def levels(self) -> tuple[str, ...]:
        """The categories, in order."""
        return self._levels

    @property
    def ordered(self) -> bool:
        """Whether the levels are ordered."""
        return self._ordered

    @property
    def names(self) -> tuple[str | None, ...] | None:
        """The element names, or `None`."""
        return self._names

    @property
    def codes(self) -> memoryview:
        """Zero-based positions into `levels`, with `-1` for `NA`.

        A read-only int32 buffer: `np.asarray(f.codes)` wraps it without a
        copy, and `pd.Categorical.from_codes(f.codes, f.levels)` takes it
        as is.
        """
        return memoryview(self._zero()).cast("i")

    def to_list(self) -> list[str | None]:
        """The labels as a list.

        Returns
        -------
            A `list` of `str` or `None`, or a
            [`StringVector`](`pymizu.StringVector`) carrying the names when
            the factor has them.
        """
        labels = self._labels()
        if self._names is None:
            return labels
        out = _StringVector(labels)
        out.names = self._names
        return out

    def __len__(self) -> int:
        return self._n

    @_overload
    def __getitem__(self, key: int) -> str | None: ...
    @_overload
    def __getitem__(self, key: slice) -> Factor: ...
    def __getitem__(self, key: int | slice) -> str | None | Factor:
        if isinstance(key, slice):
            names = None if self._names is None else self._names[key]
            return Factor._from_wire(
                self.codes[key].tobytes(),
                None,
                self._levels,
                self._ordered,
                names,
            )
        i = key.__index__()
        if i < 0:
            i += self._n
        if not 0 <= i < self._n:
            raise IndexError("Factor index out of range")
        if self._codes is not None:
            code = memoryview(self._codes).cast("i")[i]
        else:
            code = memoryview(self._view).cast("B").cast("i")[i] - 1
        return None if code < 0 else self._levels[code]

    def __iter__(self) -> _Iterator[str | None]:
        return iter(self._labels())

    def index(self, value: str | None) -> int:
        """The position of the first element equal to `value`."""
        return self._labels().index(value)

    def count(self, value: str | None) -> int:
        """The number of elements equal to `value`."""
        return self._labels().count(value)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Factor):
            return NotImplemented
        return (
            self._levels == other._levels
            and self._ordered == other._ordered
            and self._names == other._names
            and self._zero() == other._zero()
        )

    __hash__ = None

    def __repr__(self) -> str:
        shown = [self[i] for i in range(min(self._n, 10))]
        body = ", ".join(map(repr, shown)) + (", ..." if self._n > 10 else "")
        extra = ", ordered=True" if self._ordered else ""
        return f"Factor([{body}], levels={list(self._levels)!r}{extra})"

    def __copy__(self) -> Factor:
        return self

    def __deepcopy__(self, memo: _Any) -> Factor:
        return self

    def __reduce__(self) -> tuple[_Any, tuple[_Any, ...]]:
        return _rebuild, (
            self._zero(),
            self._levels,
            self._ordered,
            self._names,
        )

    def __arrow_c_array__(
        self, requested_schema: _Any = None
    ) -> tuple[_Any, _Any]:
        """Export as an Arrow dictionary array.

        Parameters
        ----------
        requested_schema
            Ignored: the export is always `dictionary<int32, string>`.

        Returns
        -------
            The Arrow C Data Interface schema and array capsules.
        """
        return _pymizu._factor_arrow(self._zero(), self._levels, self._ordered)


_pymizu._factor_register(Factor)
