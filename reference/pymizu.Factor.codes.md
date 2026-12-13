# Factor.codes

Zero-based positions into [levels](../reference/pymizu.Factor.levels.md), with `-1` for `NA`.

`Factor.codes: memoryview`

A read-only int32 buffer: `np.asarray(f.codes)` wraps it without a copy, and `pd.Categorical.from_codes(f.codes, f.levels)` takes it as is.
