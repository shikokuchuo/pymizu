"""A list subclass for R character-vector and array labels."""

from __future__ import annotations

from typing import Any as _Any


class StringVector(list):
    """A flat string sequence carrying R dimension and element labels.

    Values are `str` or `None`, with `None` crossing as `NA_character_`.
    Set `names` on a vector, or set `dim` on a matrix or n-D array whose
    flat values are in column-major order. Set `dimnames` alongside `dim`,
    with optional `axis_names` for R's `names(dimnames(x))`. Use either
    `names` or `dim`, not both.

    Slices, copies, pickle round trips, and other operations that build a
    new sequence drop all labels. A rebuilt sequence never inherits labels
    that no longer match its data.
    """

    names: tuple[str | None, ...] | None
    dim: tuple[int, ...] | None
    dimnames: tuple[tuple[str | None, ...] | None, ...] | None
    axis_names: tuple[str | None, ...] | None

    def __init__(self, values: _Any = ()) -> None:
        super().__init__(values)
        self.names = None
        self.dim = None
        self.dimnames = None
        self.axis_names = None

    def __getitem__(self, key: _Any) -> _Any:
        out = super().__getitem__(key)
        return type(self)(out) if isinstance(key, slice) else out

    def copy(self) -> StringVector:
        return type(self)(self)

    def __reduce__(self) -> tuple[type[StringVector], tuple[list]]:
        return type(self), (list(self),)
