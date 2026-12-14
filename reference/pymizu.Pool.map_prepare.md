# Pool.map_prepare()

Stage a map for repeated runs and return a [PreparedMap](../reference/PreparedMap.md#pymizu.PreparedMap).

Usage

[Source](https://github.com/shikokuchuo/pymizu/blob/main/python/pymizu/__init__.py#L1425-L1462)

``` python
Pool.map_prepare(
    fn,
    x,
    *,
    args=(),
    kwargs=None,
    template=None,
    n_chunks=None,
    stream=False,
)
```

This takes the same arguments as [`map()`](../reference/pymizu.Pool.map.md) except `seed`, `timeout`, and `collect`. Those are per-run options of [`PreparedMap.run()`](../reference/PreparedMap.md#pymizu.PreparedMap.run). See [`PreparedMap`](../reference/PreparedMap.md#pymizu.PreparedMap) for reuse and shared-memory lifetime.

A [`Frame`](../reference/Frame.md#pymizu.Frame) as `x` maps over its columns, as in [`map()`](../reference/pymizu.Pool.map.md). The prepared map keeps the frame's shared memory for every run, so repeated runs write it only once.

With a [`call`](../reference/call.md#pymizu.call) spec and `stream=True`, `x` must be a supported raw buffer. The window's shared-memory regions are refilled between chunks and runs. A replacement of the same wire type and length keeps them; any other replacement stages fresh regions.
