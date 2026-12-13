# StringVector

A flat string sequence carrying R dimension and element labels.

Usage

[Source](https://github.com/shikokuchuo/pymizu/blob/main/python/pymizu/_stringvector.py#L8-L42)

``` python
StringVector(values=())
```

Values are `str` or `None`, with `None` crossing as `NA_character_`. Set [names](../reference/pymizu.Factor.names.md) on a vector, or set `dim` on a matrix or n-D array whose flat values are in column-major order. Set `dimnames` alongside `dim`, with optional `axis_names` for R's `names(dimnames(x))`. Use either [names](../reference/pymizu.Factor.names.md) or `dim`, not both.

Slices, copies, pickle round trips, and other operations that build a new sequence drop all labels. A rebuilt sequence never inherits labels that no longer match its data.
