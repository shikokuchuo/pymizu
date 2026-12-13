# Pool.collect_any()

Wait on several tasks.

Usage

[Source](https://github.com/shikokuchuo/pymizu/blob/main/python/pymizu/__init__.py#L1035-L1061)

``` python
Pool.collect_any(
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

`(index, value) of the first task to finish, or the`  
`TIMEOUT` sentinel. A failure raises with an [index](../reference/pymizu.Factor.index.md) attribute (0-based).

## Raises

`ConcurrentUseError`  
Another wait-half verb (a blocking collect, [stop()](../reference/pymizu.Pool.stop.md)) is in flight on this handle from a second thread: the waiting half is confined to one thread (the class docstring).
