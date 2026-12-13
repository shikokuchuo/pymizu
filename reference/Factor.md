# Factor

An immutable sequence of category labels: the home of an R factor.

Usage

[Source](https://github.com/shikokuchuo/pymizu/blob/main/python/pymizu/_factor.py#L68-L352)

``` python
Factor(
    values,
    levels=None,
    *,
    ordered=False,
    names=None,
)
```

A standalone R factor arrives as a [Factor](../reference/Factor.md#pymizu.Factor), and a [Factor](../reference/Factor.md#pymizu.Factor) sent to R arrives as a factor. An unmodified echo is `identical()` in R, including the level order, unused levels, an ordered factor's ordering and element names.

It behaves as a read-only sequence of `str | None`, with `None` for `NA`: `len()`, indexing, iteration and `list()` all yield labels. A slice is a [Factor](../reference/Factor.md#pymizu.Factor) with the same levels and the matching names. [`codes`](../reference/pymizu.Factor.codes.md) holds zero-based positions into [`levels`](../reference/pymizu.Factor.levels.md), with `-1` for `NA`.

Any Arrow consumer takes one as a dictionary array: `pa.array(f)` or `pl.Series(f)`. Names do not cross that export, since Arrow has no element labels. For pandas, use `pd.Categorical.from_codes(f.codes, f.levels, ordered=f.ordered)`.

## Parameters

`values: _Iterable[str | None]`  
The labels: an iterable of `str` or `None`.

`levels: _Iterable[str] | None = None`  
The categories, in order. Defaults to the sorted unique labels. A label that is not a level raises `ValueError`.

`ordered: bool = False`  
Whether the levels are ordered, as R's [ordered()](../reference/pymizu.Factor.ordered.md).

`names: _Iterable[str | None] | None = None`  
Element names: one `str` or `None` per element.

## Examples

``` python
import pymizu

f = pymizu.Factor(["lo", "hi", None, "lo"], levels=["lo", "mid", "hi"])
list(f)
```

    ['lo', 'hi', None, 'lo']

``` python
list(f.codes), f.levels
```

    ([0, 2, -1, 0], ('lo', 'mid', 'hi'))

## Attributes

| Name | Description |
|----|----|
| [codes](pymizu.Factor.codes.md) | Zero-based positions into [levels](../reference/pymizu.Factor.levels.md), with `-1` for `NA`. |
| [levels](pymizu.Factor.levels.md) | The categories, in order. |
| [names](pymizu.Factor.names.md) | The element names, or `None`. |
| [ordered](pymizu.Factor.ordered.md) | Whether the levels are ordered. |

## Functions

| Name | Description |
|----|----|
| [\_\_arrow_c_array\_\_()](pymizu.Factor.__arrow_c_array__.md) | Export as an Arrow dictionary array. |
| [count()](pymizu.Factor.count.md) | The number of elements equal to `value`. |
| [from_codes()](pymizu.Factor.from_codes.md) | Build a factor from zero-based codes. |
| [index()](pymizu.Factor.index.md) | The position of the first element equal to `value`. |
| [to_list()](pymizu.Factor.to_list.md) | The labels as a list. |
