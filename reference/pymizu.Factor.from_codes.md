# Factor.from_codes()

Build a factor from zero-based codes.

Usage

[Source](https://github.com/shikokuchuo/pymizu/blob/main/python/pymizu/_factor.py#L161-L196)

``` python
Factor.from_codes(
    codes,
    levels,
    *,
    ordered=False,
    names=None,
)
```

## Parameters

`codes: _Any`  
Positions into [levels](../reference/pymizu.Factor.levels.md): an int32 buffer, or an iterable of `int` or `None`. `-1` and `None` both mean `NA`.

`levels: _Iterable[str]`  
The categories, in order.

`ordered: bool = False`  
Whether the levels are ordered.

`names: _Iterable[str | None] | None = None`  
Element names: one `str` or `None` per element.

## Returns

`The factor.`  

## Raises

`ValueError`  
A code is outside the levels.
