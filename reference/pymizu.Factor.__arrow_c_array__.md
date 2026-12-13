# Factor.\_\_arrow_c_array\_\_()

Export as an Arrow dictionary array.

Usage

[Source](https://github.com/shikokuchuo/pymizu/blob/main/python/pymizu/_factor.py#L338-L352)

``` python
Factor.__arrow_c_array__(requested_schema=None)
```

## Parameters

`requested_schema: _Any = None`  
Ignored: the export is always `dictionary<int32, string>`.

## Returns

`The Arrow C Data Interface schema and array capsules.`  
