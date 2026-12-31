# Pool.collect_all()

Wait until every task is terminal.

Usage

[Source](https://github.com/shikokuchuo/pymizu/blob/main/python/pymizu/__init__.py#L1063-L1095)

``` python
Pool.collect_all(
    tasks,
    timeout=None,
)
```

## Parameters

`tasks: _Iterable[Task]`  
The [`Task`](../reference/Task.md#pymizu.Task) handles to wait on.

`timeout: float | None = None`  
Seconds to wait; None waits indefinitely.

## Returns

`All values in input order. On the first failure by position, raises`  
with an [index](../reference/pymizu.Factor.index.md) attribute (0-based). Only the reported handle is consumed, and every other handle, including the results ahead of it, stays collectible. A result that fails to read raises with [index](../reference/pymizu.Factor.index.md) and a `values` attribute carrying the consumed prefix. The `TIMEOUT` sentinel consumes nothing. A task already cancelled with `cancel()` cannot succeed, so the call does not wait for the others: it raises at once, for that task or for one ahead of it that has already failed.

## Raises

`ConcurrentUseError`  
Another wait-half verb (a blocking collect, [stop()](../reference/pymizu.Pool.stop.md)) is in flight on this handle from a second thread: the waiting half is confined to one thread (the class docstring).
