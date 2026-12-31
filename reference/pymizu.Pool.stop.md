# Pool.stop()

Orderly shutdown (controller only).

Usage

[Source](https://github.com/shikokuchuo/pymizu/blob/main/python/pymizu/__init__.py#L1521-L1548)

``` python
Pool.stop(timeout=5.0)
```

Tell the workers to exit, cancel pending tasks, wait up to `timeout` seconds for clean exits, and release the shared memory. Safe to call more than once. Afterwards a submit on this handle raises [StoppedError](../reference/StoppedError.md#pymizu.StoppedError), and collecting one of its tasks raises [CancelledError](../reference/CancelledError.md#pymizu.CancelledError).

## Returns

`True on clean worker exits within timeout.`  

## Raises

`ConcurrentUseError`  
A blocking collect or a submit is in flight on this handle from a second thread: each half is confined to one thread (the class docstring).
