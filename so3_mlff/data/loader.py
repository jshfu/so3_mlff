"""MLFF's persistent worker, prefetch and dynamic Jraph batching pipeline."""

import multiprocessing
import os
import queue
import time
import traceback
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from queue import Empty, Full, Queue
from threading import Event, Thread

import jraph
import numpy as np

from so3_mlff.data.dataset import Dataset, GraphSample
from so3_mlff.utils.batch import accumulate_batch

mp = multiprocessing.get_context("spawn")


def iterable_from_function[S](func: Callable[..., Iterator[S]], *args, **kwargs) -> Iterable[S]:
    """
    Create an iterable from a function that returns an iterator.
    Args:
        func (Callable): function that returns an iterator.
        *args: arguments to pass to the function.
        **kwargs: keyword arguments to pass to the function.
    Returns:
        Iterable: an iterable that yields items from the iterator returned by func.
    """

    def __iter__(self):
        iterator = func(*args, **kwargs)
        if not hasattr(iterator, "__next__"):
            raise TypeError("func must return an iterator")
        return iterator

    return type("IterableWrapper", (), {"__iter__": __iter__})()


def batch_iterable(
    data_iterable: Iterable[GraphSample],
    batch_size: int,
    graph_limits: dict[str, int],
    capacity_multiplier: float = 1.1,
    drop_last: bool = False,
) -> Iterable[jraph.GraphsTuple]:
    def create_iterator():
        sample_iterator = data_iterable.__iter__()
        buffer = []
        try:
            while True:
                try:
                    sample, lr_data = next(sample_iterator)
                except StopIteration:
                    sample = None
                    lr_data = None

                if sample is not None:
                    # ensure that graph limits are sufficient to hold the sample
                    num_nodes = len(sample.nodes.get("atomic_numbers"))
                    if num_nodes > graph_limits.get("max_n_node", 0):
                        graph_limits["max_n_node"] = int(num_nodes * capacity_multiplier)
                        print(
                            f"Updated max_n_node to {graph_limits['max_n_node']} based on sample with {num_nodes} nodes."
                        )
                    if num_nodes >= graph_limits["n_node"]:
                        graph_limits["n_node"] = max(
                            num_nodes + 1, int(num_nodes * capacity_multiplier)
                        )
                        print(
                            f"Updated n_node to {graph_limits['n_node']} based on sample with {num_nodes} nodes."
                        )

                    num_edges = len(sample.receivers)
                    if num_edges > graph_limits["n_edge"]:
                        graph_limits["n_edge"] = int(num_edges * capacity_multiplier)
                        print(
                            f"Updated n_edge to {graph_limits['n_edge']} based on sample with {num_edges} edges."
                        )

                    if lr_data is not None:
                        num_edges_lr = len(lr_data["idx_i_lr"])

                        if num_edges_lr > graph_limits["n_pairs"]:
                            graph_limits["n_pairs"] = int(num_edges_lr * capacity_multiplier)
                            print(
                                f"Updated n_pairs to {graph_limits['n_pairs']} based on sample with {num_edges_lr} LR edges."
                            )

                    buffer.append((sample, lr_data))

                if sample is None and drop_last and len(buffer) < batch_size:
                    buffer.clear()

                if (sample is None or len(buffer) >= batch_size) and len(buffer) > 0:
                    next_batch, num_samples = accumulate_batch(buffer, graph_limits)

                    # remove the samples from buffer
                    buffer = buffer[num_samples:]

                    yield next_batch

                if sample is None and len(buffer) == 0:
                    break
        finally:
            if hasattr(sample_iterator, "close"):
                sample_iterator.close()

    return iterable_from_function(create_iterator)


def map_iterable(iterable: Iterable, func: Callable) -> Iterable:
    return iterable_from_function(lambda: (func(x) for x in iterable))


# Unique sentinel object
_sentinel: object = object()
_exception_sentinel: object = object()


class DataLoaderWorkerError(RuntimeError):
    """Raised when a dataloader worker crashes or reports an exception."""

    def __init__(
        self,
        message: str,
        *,
        worker_pid: int | None = None,
        original_exc_repr: str | None = None,
        traceback_str: str | None = None,
    ):
        super().__init__(message)
        self.worker_pid = worker_pid
        self.original_exc_repr = original_exc_repr
        self.traceback_str = traceback_str


# Message tag used for exceptions sent over multiprocessing queues.
_MP_EXCEPTION_TAG = "__mlff_mp_worker_exception__"


def prefetch[S](source: Iterable[S], max_prefetch: int = 1024) -> Iterable[S]:
    """
    Prefetch items from `source` in a background thread.

    Yields items as they become available, stopping when `source` is exhausted.
    Propagates exceptions from the worker to the consumer.
    """
    q = Queue(max_prefetch)
    stop_event = Event()

    def worker():
        iterator = iter(source)
        try:
            while not stop_event.is_set():
                try:
                    item = next(iterator)
                except StopIteration:
                    break

                while not stop_event.is_set():
                    try:
                        q.put(item, timeout=0.1)
                        break
                    except Full:
                        # If the queue is full but the consumer has stopped,
                        # exit promptly instead of blocking indefinitely.
                        if stop_event.is_set():
                            break
                        continue
        except Exception as e:  # noqa: BLE001 - forward any producer error to the consumer
            if not stop_event.is_set():
                # Send exception to consumer
                q.put((_exception_sentinel, e))
        finally:
            # Ensure the consumer will always receive a termination sentinel.
            # If the queue is full at shutdown time, keep retrying briefly.
            if not stop_event.is_set():
                while not stop_event.is_set():
                    try:
                        q.put(_sentinel, timeout=0.1)
                        break
                    except Full:
                        continue

            # Ensure the underlying iterator is closed so that any
            # cleanup/finalizers (e.g. multiprocessing worker shutdown)
            # are executed even if not all data was consumed.
            if hasattr(iterator, "close"):
                iterator.close()

    t = Thread(target=worker, daemon=True)
    t.start()

    try:
        while True:
            # Use a timeout so we can detect worker-thread death and avoid
            # blocking forever if the sentinel couldn't be enqueued.
            try:
                item = q.get(timeout=0.5)
            except Empty:
                if not t.is_alive() and q.empty():
                    raise RuntimeError("prefetch worker thread exited without sending sentinel")
                continue

            if item is _sentinel:
                break
            if isinstance(item, tuple) and item[0] is _exception_sentinel:
                raise item[1]  # propagate worker exception
            yield item
    finally:
        # Signal the worker to stop and drain any leftover items to
        # avoid keeping background resources alive.
        stop_event.set()
        try:
            while not q.empty():
                q.get_nowait()
        except Empty:
            pass
        # Give the worker a brief chance to exit cleanly.
        t.join(timeout=1.0)


def prefetch_iterable[S](
    iterable: Iterable[S],
    max_prefetch: int = 1024,
) -> Iterable[S]:
    return iterable_from_function(
        lambda: prefetch(iterable, max_prefetch=max_prefetch),
    )


def _create_dataset_iterable_worker(
    job_queue,
    result_queue,
    dataset,
    transform,
):
    """Fetch graph chunks on a spawned worker with its own database handle."""
    task = job_queue.get()
    try:
        while True:
            if task is None:
                break
            request_id, idx_batch = task
            batch = None
            item = None

            try:
                batch = []
                for idx in idx_batch:
                    item = dataset.get_graph(idx)
                    if transform:
                        item = transform(item)
                    batch.append(item)

                payload = batch
            except Exception as e:  # noqa: BLE001 - forward failures across process boundaries
                # Propagate exception to the parent, including traceback.
                payload = (
                    _MP_EXCEPTION_TAG,
                    repr(e),
                    traceback.format_exc(),
                    os.getpid(),
                )

            is_exception = (
                isinstance(payload, tuple) and bool(payload) and payload[0] == _MP_EXCEPTION_TAG
            )

            try:
                while True:
                    try:
                        result_queue.put((request_id, payload), timeout=0.01)
                        break
                    except queue.Full:
                        continue
            finally:
                del payload, batch, item

            if is_exception:
                break

            task = job_queue.get()
    finally:
        dataset.close()


class _PersistentDatasetWorkerPool:
    """Reusable process pool backing one :class:`DataLoader` instance."""

    def __init__(
        self,
        dataset: Dataset,
        data_transform: Callable | None,
        num_workers: int,
        max_queue_size: int,
    ):
        if num_workers < 1:
            raise ValueError("num_workers must be at least 1")
        self.dataset = dataset
        self.data_transform = data_transform
        self.num_workers = num_workers
        self.max_queue_size = max_queue_size
        self.job_queue = mp.Queue(maxsize=max_queue_size)
        self.result_queue = mp.Queue(maxsize=max_queue_size)
        self.workers = []
        self._next_request_id = 0
        self._active = False
        self.closed = False

        for _ in range(num_workers):
            process = mp.Process(
                target=_create_dataset_iterable_worker,
                args=(
                    self.job_queue,
                    self.result_queue,
                    dataset,
                    data_transform,
                ),
            )
            process.daemon = True
            process.start()
            self.workers.append(process)

    def iterate(
        self,
        idx_iterable: Iterable[int],
        *,
        queue_batch_size: int,
        preserve_order: bool = True,
    ) -> Iterator:
        if self.closed:
            raise RuntimeError("dataloader worker pool is closed")
        if self._active:
            raise RuntimeError("concurrent iterators from the same DataLoader are not supported")

        self._active = True
        request_id = self._next_request_id
        self._next_request_id += 1
        completed = False
        submitted_batches = 0
        next_result = 0
        buffered_results = {}

        def job_token():
            nonlocal submitted_batches
            token = (request_id, submitted_batches) if preserve_order else request_id
            submitted_batches += 1
            return token

        try:
            idx_source = iter(idx_iterable)
            free_slots = self.max_queue_size

            while free_slots > 0:
                batch_indices = []
                try:
                    for _ in range(queue_batch_size):
                        batch_indices.append(next(idx_source))
                except StopIteration:
                    pass

                if not batch_indices:
                    break
                self.job_queue.put((job_token(), batch_indices))
                free_slots -= 1

            in_flight_batches = self.max_queue_size - free_slots
            result_get_timeout_s = 1.0
            stall_timeout_s = float(os.environ.get("MLFF_DATALOADER_STALL_TIMEOUT_SECONDS", "120"))
            last_progress = time.monotonic()

            while in_flight_batches > 0:
                try:
                    if preserve_order and next_result in buffered_results:
                        result_token = (request_id, next_result)
                        payload = buffered_results.pop(next_result)
                    else:
                        result_token, payload = self.result_queue.get(timeout=result_get_timeout_s)
                except queue.Empty:
                    crashed = [
                        process
                        for process in self.workers
                        if process.exitcode is not None and process.exitcode != 0
                    ]
                    if crashed:
                        process = crashed[0]
                        raise DataLoaderWorkerError(
                            "dataloader worker crashed "
                            f"(pid={process.pid}, exitcode={process.exitcode})",
                            worker_pid=process.pid,
                        )

                    if time.monotonic() - last_progress > stall_timeout_s:
                        statuses = [
                            (process.pid, process.exitcode, process.is_alive())
                            for process in self.workers
                        ]
                        raise TimeoutError(
                            "dataloader appears stalled: no batches received for "
                            f"{stall_timeout_s:.0f}s; worker statuses={statuses}"
                        )
                    continue

                if preserve_order:
                    result_request_id, sequence = result_token
                else:
                    result_request_id = result_token
                if result_request_id != request_id:
                    raise RuntimeError(
                        "received a stale dataloader result; the worker pool will be restarted"
                    )
                last_progress = time.monotonic()

                if (
                    isinstance(payload, tuple)
                    and len(payload) >= 4
                    and payload[0] == _MP_EXCEPTION_TAG
                ):
                    _tag, exc_repr, tb, pid = payload[:4]
                    raise DataLoaderWorkerError(
                        f"dataloader worker raised an exception (pid={pid}): {exc_repr}\n{tb}",
                        worker_pid=pid,
                        original_exc_repr=exc_repr,
                        traceback_str=tb,
                    )

                if preserve_order:
                    if sequence != next_result:
                        # Count buffered results against the same in-flight
                        # budget: a slow earlier task cannot grow RAM unboundedly.
                        buffered_results[sequence] = payload
                        continue
                    next_result += 1
                else:
                    for item in payload:
                        yield item

                in_flight_batches -= 1
                batch_indices = []
                try:
                    for _ in range(queue_batch_size):
                        batch_indices.append(next(idx_source))
                except StopIteration:
                    pass

                if batch_indices:
                    put_deadline = time.monotonic() + stall_timeout_s
                    token = job_token()
                    while True:
                        try:
                            self.job_queue.put((token, batch_indices), timeout=1.0)
                            break
                        except queue.Full:
                            if time.monotonic() > put_deadline:
                                raise TimeoutError(
                                    f"dataloader job queue stayed full for {stall_timeout_s:.0f}s"
                                )
                    in_flight_batches += 1

                if preserve_order:
                    # Refill before yielding the chunk so workers overlap with
                    # packing, transfers, and consumption of this result.
                    for item in payload:
                        yield item

                # Time spent suspended in yield belongs to the consumer (which
                # may compile an XLA program), not to the worker stall clock.
                last_progress = time.monotonic()

            completed = True
        finally:
            self._active = False
            # If a consumer stops early, jobs and results from this request may
            # still be queued. Restarting is the only reliable way to ensure
            # they cannot leak into the next epoch.
            if not completed:
                self.close()

    def close(self, *, graceful: bool = False) -> None:
        if self.closed:
            return
        self.closed = True

        if graceful:
            for _ in self.workers:
                self.job_queue.put(None)
            for process in self.workers:
                process.join(timeout=30.0)

        for process in self.workers:
            if process.is_alive():
                process.terminate()
        for process in self.workers:
            process.join(timeout=1.0)

        self.job_queue.cancel_join_thread()
        self.result_queue.cancel_join_thread()
        self.job_queue.close()
        self.result_queue.close()


class DataLoader:
    """
    Dataloader with persistent multiprocessing workers and batch prefetching.

    ``preserve_order=True`` emits graphs in the requested index order even
    when worker chunks finish out of order. Pending results share the bounded
    work queue budget. Use it for deterministic resume with multiple workers.
    """

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int | None = None,
        graph_limits: dict[str, int] | None = None,
        idx: Sequence[int] | None = None,
        graph_to_batch_fn: Callable[[jraph.GraphsTuple], dict] | None = None,
        transform: Callable[[GraphSample], GraphSample] | None = None,
        num_workers: int = 4,
        max_queue_size: int = 128,
        queue_batch_size: int = 128,
        prefetch_size: int = 8,
        drop_last: bool = False,
        graph_limit_n_repeat: int = 10,
        graph_limit_capacity_multiplier: float = 1.1,
        reserve_padding_graph: bool = False,
        recycle_workers_every_n_samples: int | None = None,
        preserve_order: bool = True,
    ):

        if batch_size is None or batch_size < 2:
            raise ValueError("Batch capacity must include a real graph and padding")
        if num_workers < 0:
            raise ValueError("num_workers must be nonnegative")
        idx = idx if idx is not None else np.arange(len(dataset))

        self.idx = idx
        self.dataset = dataset
        self.transform = transform
        self.num_workers = num_workers
        self.max_queue_size = max_queue_size
        self.queue_batch_size = queue_batch_size
        self.prefetch_size = prefetch_size
        self.preserve_order = bool(preserve_order)
        self.drop_last = drop_last
        self._worker_pool: _PersistentDatasetWorkerPool | None = None
        self.reserve_padding_graph = bool(reserve_padding_graph)
        if recycle_workers_every_n_samples is not None and recycle_workers_every_n_samples < 1:
            raise ValueError("recycle_workers_every_n_samples must be positive or None")
        self.recycle_workers_every_n_samples = recycle_workers_every_n_samples
        if graph_limits is not None:
            self.graph_limits = graph_limits
        else:
            self.graph_limits = self._determine_graph_limits(
                batch_size,
                n_repeat=graph_limit_n_repeat,
                capacity_multiplier=graph_limit_capacity_multiplier,
                reserve_padding_graph=self.reserve_padding_graph,
            )

        self.batch_size = batch_size
        self.graph_to_batch_fn = (
            graph_to_batch_fn if graph_to_batch_fn is not None else (lambda x: x)
        )

    def __call__(self, shuffle_seed: int | None = 0, *, skip_samples: int = 0):

        if shuffle_seed is None:
            indices = self.idx

        else:
            numpy_rng = np.random.RandomState(shuffle_seed)
            indices = numpy_rng.permutation(self.idx)
        if not 0 <= skip_samples <= len(indices):
            raise ValueError(f"skip_samples must be between 0 and {len(indices)}")
        indices = indices[skip_samples:]
        if self.num_workers == 0:
            for idx in indices:
                item = self.dataset.get_graph(int(idx))
                yield self.transform(item) if self.transform else item
            return
        recycle_size = self.recycle_workers_every_n_samples
        chunk_size = len(indices) if recycle_size is None else recycle_size

        for chunk_start in range(0, len(indices), max(chunk_size, 1)):
            if self._worker_pool is None or self._worker_pool.closed:
                self._worker_pool = _PersistentDatasetWorkerPool(
                    self.dataset,
                    self.transform,
                    self.num_workers,
                    self.max_queue_size,
                )
            chunk = indices[chunk_start : chunk_start + chunk_size]
            yield from self._worker_pool.iterate(
                chunk,
                queue_batch_size=self.queue_batch_size,
                preserve_order=self.preserve_order,
            )
            if recycle_size is not None:
                # Closing the process, rather than just its LMDB environments,
                # guarantees that mappings and allocator arenas are returned
                # to the OS before the next chunk.
                print(
                    f"Recycling dataloader workers after {len(chunk)} samples.",
                    flush=True,
                )
                self._worker_pool.close(graceful=True)
                self._worker_pool = None

    def __iter__(self):
        return self.__call__(None)

    def close(self) -> None:
        """Stop this loader's persistent worker processes."""
        if self._worker_pool is not None:
            self._worker_pool.close()
            self._worker_pool = None

    def start_epoch(self, seed: int | None = 0, to_gpu=True, *, skip_samples: int = 0):
        assert self.batch_size is not None
        assert self.graph_to_batch_fn is not None

        training_iter = self.__call__(seed, skip_samples=skip_samples)
        training_iter = batch_iterable(
            training_iter,
            self.batch_size,
            graph_limits=self.graph_limits,
            drop_last=self.drop_last,
        )
        if to_gpu:
            training_iter = map_iterable(training_iter, self.graph_to_batch_fn)
        training_iter = prefetch_iterable(training_iter, max_prefetch=self.prefetch_size)

        return training_iter

    def __len__(self):
        return len(self.idx)

    def _determine_graph_limits(
        self,
        batch_size,
        n_repeat=10,
        capacity_multiplier=1.1,
        reserve_padding_graph=False,
    ):

        iter = self.__call__(0)

        max_batches = int(np.floor(len(self.idx) / batch_size))

        if len(self.idx) == 0:
            raise ValueError("Cannot determine graph limits for an empty dataset")
        max_batches = max(1, max_batches)

        n_repeat = min(n_repeat, max_batches)

        total_num_samples = min(len(self.idx), batch_size * n_repeat)
        batch_num_edges = []
        batch_num_nodes = []
        batch_num_pairs = []
        num_edges_in_batch = 0
        num_nodes_in_batch = 0
        num_pairs_in_batch = 0
        max_num_nodes = 0

        from tqdm import trange

        for sample_idx in trange(total_num_samples, desc="Determining graph limits"):
            graph, lr_data = next(iter)
            num_nodes = len(graph.nodes["atomic_numbers"])
            num_edges = len(graph.receivers)
            num_edges_in_batch += num_edges
            num_nodes_in_batch += num_nodes
            max_num_nodes = max(max_num_nodes, num_nodes)
            if lr_data is not None:
                num_pairs = lr_data["idx_j_lr"].shape[0]
                num_pairs_in_batch += num_pairs

            if (sample_idx + 1) % batch_size == 0 or sample_idx + 1 == total_num_samples:
                batch_num_nodes.append(num_nodes_in_batch)
                batch_num_edges.append(num_edges_in_batch)
                batch_num_pairs.append(num_pairs_in_batch)
                num_nodes_in_batch = 0
                num_edges_in_batch = 0
                num_pairs_in_batch = 0

        # Static JAX batches must fit without silently reducing the number of
        # real graphs.  Base capacities on the largest sampled *batch*, not
        # the sampled mean, and retain a configurable headroom for later
        # shuffle epochs.
        def padded_limit(values):
            max_value = max(values)
            # Zero is a meaningful sentinel for datasets without long-range
            # data: it selects the short-range Jraph batching path.
            # Do not manufacture an LR pair merely for padding.
            if max_value == 0:
                return 0
            return int(np.ceil(max_value * capacity_multiplier)) + 1

        graph_limits = {
            "n_node": padded_limit(batch_num_nodes),
            "n_edge": padded_limit(batch_num_edges),
            "n_graph": batch_size + int(reserve_padding_graph),
            "n_pairs": padded_limit(batch_num_pairs),
            "max_n_node": int(np.ceil(max_num_nodes * capacity_multiplier)),
        }

        print(f"Determined graph limits based on {total_num_samples} samples: {graph_limits}")

        return graph_limits


@dataclass
class DatasetScales:
    energy_per_atom: float
    force_scale: float


def compute_dataset_scales(
    dataset: Dataset,
    num_samples: int = 1024,
    seed: int = 0,
) -> DatasetScales:
    start = time.time()
    rng = np.random.default_rng(seed)
    indices = rng.choice(
        np.arange(len(dataset)), size=min(num_samples, len(dataset)), replace=False
    )
    samples = (dataset.get_graph(int(i)) for i in indices)

    energies_per_atom = []
    forces = []
    for s in samples:
        graph, _ = s
        energy = graph.globals["energy"]
        formation_energy_per_atom = energy / len(graph.nodes["atomic_numbers"])
        energies_per_atom.append(formation_energy_per_atom)

        forces.append(graph.nodes["forces"].reshape(-1, 3))
    energy_per_atom_scale = float(np.std(energies_per_atom))
    forces = np.concatenate(forces, axis=0)
    force_scale = float(np.std(forces))

    res = DatasetScales(
        energy_per_atom=energy_per_atom_scale,
        force_scale=force_scale,
    )
    stop = time.time()

    print("Computed dataset scales:")
    print(f"  Energy per atom: {res.energy_per_atom:.4f}")
    print(f"  Force scale: {res.force_scale:.4f}")
    print(f"  Time taken: {stop - start:.3f} seconds")
    return res
