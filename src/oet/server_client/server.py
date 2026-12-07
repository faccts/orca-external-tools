#!/usr/bin/env python3
"""
Provides the class for running a server loaded with a calculator

Provides
--------
class: OtoolServer
    Main class for running a server
function: main
    Main function for executing
"""

from __future__ import annotations

import argparse
import concurrent
import concurrent.futures
import contextlib
import gc
import importlib
import io
import logging
import multiprocessing as mp
import os
import signal
import sys
import threading
import time
import traceback
import typing
from argparse import Action, ArgumentParser
from collections import OrderedDict
from collections.abc import Hashable, Mapping, Sequence
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor
from contextlib import redirect_stdout
from dataclasses import is_dataclass
from pathlib import Path
from types import FrameType
from typing import Any

import psutil
from flask import Flask, Response, jsonify, request
from waitress import serve

from oet import __version__ as version
from oet.core.base_calc import CALCULATOR_CLASSES, BaseCalc, CalculationData
from oet.core.misc import get_ncores_from_input

if typing.TYPE_CHECKING:
    from argparse import Namespace
    from multiprocessing.queues import SimpleQueue


# Cache of initialized calculators: each worker process populates its own copy of the cache
# This guarantees that for calculators which are inadvertently not thread-safe
# (because they temporarily hold calculation data in member variables)
# we never use the same instance by multiple processes in parallel.
# key: (module, class, normalized settings, unparsed args, input variant)
# OrderedDict, where the most recently used entry is moved to the end.
CacheKey = tuple[
    str,
    str,
    Hashable,
    tuple[str, ...],
]
_WORKER_CALC_CACHE: OrderedDict[CacheKey, BaseCalc] = OrderedDict()

# Logger
logger = logging.getLogger(__name__)


def _pop_one_worker(protected_key: CacheKey | None) -> bool:
    """
    Removes left most worker that isn't protected

    Parameters
    ----------
    protected_key: CacheKey | None
        Protected keys that should not be deleted.

    Returns
    -------
    bool
        Whether a worker could be deleted or not.
    """
    for k in list(_WORKER_CALC_CACHE.keys()):
        if protected_key is not None and k == protected_key:
            # Move protected to MRU end so we don't keep looping on it
            _WORKER_CALC_CACHE.move_to_end(k)
            continue
        _WORKER_CALC_CACHE.pop(k, None)
        logger.debug(f"PID {os.getpid()}: Deleted calculator with id: {k}")
        return True
    return False


def _evict_until_within_limits(mem_limit_mib: int, protected_key: CacheKey | None) -> None:
    """
    Evict least-recently-used calculators until the memory limit is satisfied.
    `protect_key` (if given) will not be evicted (skip over it).

    Parameters
    ----------
    mem_limit_mib: int
        Maximum memory usable by server in MiB
    protected_key: CacheKey | None
        The one that should not be deleted from the _WORKER_CALC_CACHE
    """
    # RSS-based eviction (only if we can read RSS and a limit is set)
    # Get memory usage in megabyte
    rss = psutil.Process(os.getpid()).memory_info().rss / (1024**2)
    # Return if memory can't be measured
    if rss is None:
        print("No memory use could be detected. Take care, memory usage might stack.")
        return
    # Evict until RSS is below budget (best effort; GC happens after pops)
    # Add a small grace (5%) to avoid thrashing around the threshold.
    grace = int(mem_limit_mib * 0.05)
    target = mem_limit_mib - grace
    # Avoid negative target
    target = max(target, int(mem_limit_mib * 0.5))
    logger.debug(f"PID {os.getpid()}: Memory use before: {rss} / {target}")
    # Try evicting a few items and rechecking RSS
    # (popping, then letting GC run once in a while)
    attempts = 0
    while rss > target and _WORKER_CALC_CACHE:
        attempts += 1
        if not _pop_one_worker(protected_key=protected_key):
            break
        # Run garbage collector
        gc.collect()
        # Refresh current memory usage
        rss = psutil.Process(os.getpid()).memory_info().rss / (1024**2)
    logger.debug(f"PID {os.getpid()}: Memory use after: {rss} / {target}")


def _memory_mib(procs: Sequence[psutil.Process]) -> tuple[float, set[str]]:
    """
    Sum the memory of the given processes in MiB.
    Use PSS on Linux and USS macOS, Windows.
    RSS is the fallback and overcounts shared pages.
    Processes that exit while being measured are skipped.

    Parameters
    ----------
    procs: Sequence[psutil.Process]
        Processes to measure

    Returns
    -------
    float
        Summed memory in MiB
    set[str]
        Memory metrics used ("pss", "uss" or "rss")
    """

    # Sum in bytes, convert to MiB once at the end
    total = 0
    metrics: set[str] = set()
    # Iterate over the processes.
    for proc in procs:
        try:
            # Check if PSS is available, else use USS.
            # RSS counts shared pages (e.g. the torch libraries mapped by every worker)
            # fully in each process, so a sum of RSS values would count them several times.
            # PSS divides shared pages between the processes using them, so values can be summed.
            # USS counts only private pages, so it slightly underestimates instead.
            full_info = proc.memory_full_info()
            metric = "pss" if hasattr(full_info, "pss") else "uss"
            value = getattr(full_info, metric)
        except psutil.NoSuchProcess:
            # The process exited after it was listed, so it no longer uses memory
            continue
        # Fallback RSS: memory_full_info() reads more detailed data (on Linux /proc/<pid>/smaps),
        # which can be denied, e.g. by a hardened /proc, while the basic RSS is still readable
        except (psutil.AccessDenied, psutil.ZombieProcess):
            try:
                metric, value = "rss", proc.memory_info().rss
            except psutil.Error:
                continue
        total += value
        metrics.add(metric)
    return total / (1024**2), metrics


class CalculatorRuntimeException(RuntimeError):
    """Custom exception class to pass STDOUT to the client along with any runtime error."""

    def __init__(self, stdout: str):
        self.stdout = stdout


def _make_cache_key(
    calc_module: str,
    calc_class: str,
    run_kwargs: Mapping[str, Any],
    inputfile_path: Path,
) -> CacheKey:
    """
    Builds the key that identifies a calculator setup.

    Calculations with the same key can reuse the same initialized calculator.
    It is computed in the server process, which uses it to send a request to a worker
    that already holds a matching calculator, and passed on to the worker as its cache key.

    Parameters
    ----------
    calc_module: str
        Module to load for calculator
    calc_class: str
        Calculator type
    run_kwargs: Mapping[str, Any]
        Infos from client about the run
    inputfile_path: Path
        The inputfile path.

    Returns
    -------
    CacheKey
        The cache key of the calculator setup
    """
    # Make run_kwargs with only method-specific settings
    # It is assumed that all not parsed arguments are also method specific
    # Also add input dependent calculator settings
    mod = importlib.import_module(calc_module)
    cls = getattr(mod, calc_class)
    calc_data = CalculationData(inputfile_path, None)
    settings = cls.process_input_keywords(
        args_parsed=run_kwargs["args_parsed"], calc_data=calc_data
    )
    # Calculators may return tuples or frozen dataclasses.
    # Both can be used directly as keys, without converting
    # the dataclass into a tuple and losing its field names/type.
    if not isinstance(settings, tuple):
        params = getattr(type(settings), "__dataclass_params__", None)
        if not (is_dataclass(settings) and params is not None and params.frozen and params.eq):
            raise TypeError(
                f"{calc_class}.process_input_keywords() must return a tuple "
                "or a frozen dataclass with value-based equality"
            )
    try:
        hash(settings)  # Also catches mutable fields inside a frozen dataclass.
    except TypeError as exc:
        raise TypeError(
            f"{calc_class}.process_input_keywords() returned unhashable settings: {settings!r}"
        ) from exc

    return (
        calc_module,
        calc_class,
        settings,
        tuple(run_kwargs["args_not_parsed"]),
    )


def _run_calc_in_process(
    calc_module: str,
    calc_class: str,
    key: CacheKey,
    run_kwargs: dict[str, Any],
    max_memory_per_thread: int,
) -> tuple[str, list[CacheKey]]:
    """
    Worker entrypoint. Runs in a separate process.
    We lazily create & cache a calculator instance per unique setup.

    Parameters
    ----------
    calc_module: str
        Module to load for calculator
    calc_class: str
        Calculator type
    key: CacheKey
        Cache key of the calculator setup, computed by the server with `_make_cache_key`
    run_kwargs: dict
        Infos from client about the run
    max_memory_per_thread: int
        Maximum memory in MiB

    Returns
    -------
    str
        The STDOUT of the calculator's `run` function
    list[CacheKey]
        The keys of all calculators cached in this worker after the run.
        The server uses them to send later requests to a worker with a matching calculator.
    """
    calc = _WORKER_CALC_CACHE.get(key)
    if calc is None:
        cls = getattr(importlib.import_module(calc_module), calc_class)
        calc = cls()
        _WORKER_CALC_CACHE[key] = calc
        logger.debug(f"PID {os.getpid()}: Initialized new calculator with id: {key}")
    else:
        logger.debug(f"PID {os.getpid()}: Using existing calculator with id: {key}")
    # Mark as most recently used (move it to the end of ordered dict)
    _WORKER_CALC_CACHE.move_to_end(key)

    # Evict old entries if max memory is used, but never evict the one that is used
    _evict_until_within_limits(max_memory_per_thread, protected_key=key)
    # Run calc.run and return its STDOUT
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            calc.run(**run_kwargs)
    except MemoryError as e:
        raise RuntimeError("Calculator failed: insufficient system memory (RAM).") from e
    except (Exception, SystemExit) as e:
        # Matched by name so no need to import torch/CUDA just for this check
        # Also works for subclasses of `OutOfMemoryError`
        if any(c.__name__ == "OutOfMemoryError" for c in type(e).__mro__):
            raise RuntimeError(f"Calculator failed: out of memory. {e}") from e

        # Attach captured STDOUT to the exception
        raise CalculatorRuntimeException(buf.getvalue()) from e
    # Report the cached calculators, which may have changed through eviction
    return buf.getvalue(), list(_WORKER_CALC_CACHE.keys())


class CoreLimiter:
    """
    Enforces a global core budget across concurrent jobs.
    Blocks until enough cores are free.
    """

    def __init__(self, total_cores: int) -> None:
        # Total cores of server
        self.total = int(total_cores)
        # Available cores of server
        self.available = int(total_cores)
        # Waiting
        self._cv = threading.Condition()

    def acquire(self, n: int) -> None:
        """
        Wait until the required cores for the job are available again

        Parameters
        ----------
        n: int
            Number of cores that are requested for the job
        """
        n = int(n)
        with self._cv:
            if n > self.total:
                # Fail fast: this job can never run on this server
                raise ValueError(f"Requested {n} cores but only {self.total} total available.")
            while n > self.available:
                self._cv.wait()
            self.available -= n

    def release(self, n: int) -> None:
        """
        Releases number of cores after the job is done

        Parameters
        ----------
        n: int
            Number of cores to release
        """
        n = int(n)
        with self._cv:
            self.available += n
            self.available = min(self.available, self.total)
            self._cv.notify_all()

    def snapshot(self) -> dict[str, int]:
        """
        Returns the total, used and available cores

        Returns
        -------
        dict[str, int]
            The total, used, and available cores.
        """
        # Hold the lock so that a job acquiring or releasing cores at the same time
        # cannot produce inconsistent numbers
        with self._cv:
            return {
                "total": self.total,
                "in_use": self.total - self.available,
                "available": self.available,
            }


class CalculatorClass:
    """
    Stores the calculator class and is used to build the full parser multiple times
    """

    def __init__(self, calc_type: str) -> None:
        """
        Set the calculator types and import it

        Parameters
        ----------
        calc_type: str
            Type of calculator
        """
        # Determine module and calculator name to be imported from dict
        import_module, calculator_name = CALCULATOR_CLASSES[calc_type]
        # Module to import from
        self.import_module = import_module
        # Name of calculator class
        self.calculator_name = calculator_name
        # Import module
        mod = importlib.import_module(import_module)
        # Set calculator type
        self._cls: type[BaseCalc] = getattr(mod, calculator_name)

    def build_full_parser(self, parser: ArgumentParser) -> None:
        """
        Extends the given argument parser by calling the class method `extend_parser` of the calculator class

        parser: ArgumentParser
            Parser to be extended
        """
        if self._cls is None:
            raise RuntimeError("Call set_calculator_type() first.")
        self._cls.extend_parser(parser)


class WorkerSlot:
    """
    One worker process, wrapped in its own single-worker ProcessPoolExecutor.

    With one shared pool, any idle worker takes the next request, regardless of which
    calculators it holds. A separate executor per worker lets the server choose the worker.
    The process is started on the first request sent to the slot.
    """

    def __init__(self, executor: ProcessPoolExecutor) -> None:
        # Executor with a single worker process
        self.executor = executor
        # Whether a request is currently running in this slot
        self.busy = False
        # Keys of the calculators cached in the worker, as reported after its last successful job
        self.keys: set[CacheKey] = set()
        # Whether the slot has received a request yet, i.e. whether its process was started
        self.used = False


class OtoolServer:
    def __init__(
        self,
        calc_class: CalculatorClass,
        total_cores: int,
        executors: Sequence[ProcessPoolExecutor],
        max_memory_per_thread: int,
        worker_pid_queue: SimpleQueue[int] | None = None,
    ):
        # Calculator class used to build parser
        self.calc_class = calc_class
        # Core limiter to prevent using more cores than the server has
        self.core_limiter = CoreLimiter(total_cores)
        # One single-worker executor per worker, so requests can be sent to a specific worker
        self.slots = [WorkerSlot(executor) for executor in executors]
        # Waitress handles requests in several threads. Choosing a slot and marking it busy
        # must happen under one lock, otherwise two requests could choose the same idle slot.
        self._slots_lock = threading.Lock()
        # Mechanism to handle a broken executor
        self._executor_lock = threading.Lock()
        self._executor_broken = False
        # Maximum memory of the server in MiB
        self.max_memory_per_thread = max_memory_per_thread
        # Each worker puts its PID into this queue when it starts (see `worker_initializer`).
        # ProcessPoolExecutor has no public API to list its workers, so they report themselves.
        self._worker_pid_queue = worker_pid_queue
        # Every PID is put into the queue only once, so the PIDs taken from it are kept here
        self._worker_pids: set[int] = set()
        # Waitress handles requests in several threads, so two /status requests can call
        # `_live_workers` at the same time. The lock prevents that, as both would
        # take items from the queue and modify `_worker_pids` concurrently.
        self._worker_pids_lock = threading.Lock()

    def _live_workers(self) -> list[psutil.Process]:
        """
        Returns the worker processes, sorted by PID.

        Collects the PIDs reported by new workers and forgets workers that have exited.
        A worker that has not finished starting yet is not listed, its memory then
        counts as `other_mib` in the status.

        Returns
        -------
        list[psutil.Process]
            Current worker processes
        """
        workers: list[psutil.Process] = []
        with self._worker_pids_lock:
            # Take the PIDs of workers started since the last call
            if self._worker_pid_queue is not None:
                while not self._worker_pid_queue.empty():
                    self._worker_pids.add(self._worker_pid_queue.get())
            for pid in sorted(self._worker_pids):
                try:
                    proc = psutil.Process(pid)
                    # Guard against the OS reusing the PID of an exited worker:
                    # workers are direct children of the server, an unrelated process is not
                    if proc.ppid() == os.getpid():
                        workers.append(proc)
                        continue
                except psutil.NoSuchProcess:
                    pass
                # If the worker exited (e.g. crashed or the pool was shut down) forget it
                self._worker_pids.discard(pid)
        return workers

    def _acquire_slot(self, key: CacheKey) -> WorkerSlot:
        """
        Chooses an idle worker slot for a request and marks it busy.

        Preference order:
        1. an idle worker that already holds a calculator for `key` (no initialization needed),
        2. an idle worker that is already running (no new process, only a new calculator),
           the one with the fewest cached calculators,
        3. an idle slot whose process has not been started yet.

        Parameters
        ----------
        key: CacheKey
            Cache key of the requested calculator setup

        Returns
        -------
        WorkerSlot
            The chosen slot, marked busy. Release it with `_release_slot`.
        """
        with self._slots_lock:
            idle = [slot for slot in self.slots if not slot.busy]
            if not idle:
                # Cannot happen while the number of slots equals the number of Waitress threads,
                # as each thread handles at most one request at a time
                raise RuntimeError("No idle worker available.")
            # min() picks the first slot with the lowest tuple, False sorts before True
            slot = min(idle, key=lambda s: (key not in s.keys, not s.used, len(s.keys)))
            slot.busy = True
            slot.used = True
            return slot

    def _release_slot(self, slot: WorkerSlot, keys: Sequence[CacheKey] | None) -> None:
        """
        Marks a slot idle again and stores the calculators its worker holds.

        Parameters
        ----------
        slot: WorkerSlot
            The slot to release
        keys: Sequence[CacheKey] | None
            Cache keys reported by the worker, or None if the job failed.
            Then the previous keys are kept. They may be slightly out of date,
            which only affects which worker is preferred, not the results.
        """
        with self._slots_lock:
            if keys is not None:
                slot.keys = set(keys)
            slot.busy = False

    def status(self) -> dict[str, Any]:
        """
        Collects the server status: cores, workers and memory usage.

        Returns
        -------
        dict[str, Any]
            The status report
        """
        # Check for broken calculators
        with self._executor_lock:
            broken = self._executor_broken

        # Get PID and memory
        server_proc = psutil.Process(os.getpid())
        server_mib, metrics = _memory_mib([server_proc])

        workers = []
        workers_mib = 0.0
        # PIDs already counted for a worker, so they are not counted again under "other"
        in_worker_tree: set[int] = set()
        for proc in self._live_workers():
            try:
                # Include subprocesses started by the worker, e.g. external binaries
                tree = [proc, *proc.children(recursive=True)]
            except psutil.NoSuchProcess:
                # The worker exited after `_live_workers` returned
                continue
            in_worker_tree.update(p.pid for p in tree)
            worker_mib, worker_metrics = _memory_mib(tree)
            metrics |= worker_metrics
            workers_mib += worker_mib
            workers.append({"pid": proc.pid, "memory_mib": round(worker_mib, 1)})

        # Other descendants of the server, e.g. the multiprocessing resource tracker
        # or a worker that is still starting and has not reported its PID yet.
        # Counting them keeps `total_mib` complete.
        others = [p for p in server_proc.children(recursive=True) if p.pid not in in_worker_tree]
        other_mib, other_metrics = _memory_mib(others)
        metrics |= other_metrics

        # Metrics are joined, e.g. "pss+rss", if the fallback was needed for some processes
        return {
            "status": "Unavailable" if broken else "OK",
            "cores": self.core_limiter.snapshot(),
            "workers": workers,
            "memory": {
                "metric": "+".join(sorted(metrics)),
                "server_mib": round(server_mib, 1),
                "workers_mib": round(workers_mib, 1),
                "other_mib": round(other_mib, 1),
                "total_mib": round(server_mib + workers_mib + other_mib, 1),
            },
        }

    def handle_client(self, content: Mapping[str, Any]) -> dict[str, Any]:
        """
        Takes the input from client and runs the calculation

        Parameters
        ----------
        content: Mapping[str, Any]
            Message received from client

        Returns
        -------
        dict[str, Any]
            Message to be sent to client
        """
        # First, check if the executor was broken when handling another request and if so, bail out directly
        with self._executor_lock:
            if self._executor_broken:
                raise RuntimeError("Server unavailable")

        arguments: Sequence[str] = content["arguments"]
        working_dir = Path(content["directory"]).resolve()

        # Parse client args
        inputfile, args, args_not_parsed = self.parse_client_input(arguments)

        # Make inputfile absolute (per-request, thread-safe)
        inputfile_path = (working_dir / inputfile).resolve()

        # Get per-job core demand
        ncores_job = get_ncores_from_input(inputfile_path)

        run_kwargs = {
            "inputfile": str(inputfile_path),
            "args_parsed": args,
            "args_not_parsed": args_not_parsed,
            "directory": str(working_dir),
        }
        # Identify the calculator setup, to prefer a worker that already holds it
        try:
            key = _make_cache_key(
                self.calc_class.import_module,
                self.calc_class.calculator_name,
                run_kwargs,
                inputfile_path,
            )
        except SystemExit as e:
            # Calculators may reject settings with SystemExit (like argparse). This now runs
            # in the server process, so convert it to an error that is reported to the client
            # instead of ending the request thread.
            raise ValueError(f"Invalid calculator settings: {e}") from e

        # Gate by cores
        self.core_limiter.acquire(ncores_job)
        slot: WorkerSlot | None = None
        worker_keys: list[CacheKey] | None = None
        try:
            # Choose the worker inside the try block, so the cores are released if it fails
            slot = self._acquire_slot(key)
            # Submit the job to the chosen worker process
            fut = slot.executor.submit(
                _run_calc_in_process,
                self.calc_class.import_module,
                self.calc_class.calculator_name,
                key,
                run_kwargs,
                self.max_memory_per_thread,
            )
            # Will raise if the worker raised
            output, worker_keys = fut.result()
        except BrokenExecutor as e:
            # If a worker process gets killed, e.g. by the OS's OOM killer, the process pool gets broken
            # and any subsequent requests will hang. The executor must be stopped and possibly restarted.
            # Mark it as broken to prevent other requests from hanging.
            with self._executor_lock:
                if not self._executor_broken:
                    self._executor_broken = True

                    # Print info into logger
                    logger.exception(
                        "A calculator worker terminated unexpectedly. "
                        "Possible causes include insufficient memory, "
                        "a segmentation fault, or external process termination."
                    )

                    # Since new requests are also likely to get killed, just kill the server completely.
                    # No need to do it asynchronously, so as not to leave and client requests hanging.
                    def _shutdown() -> None:
                        # Short delay to flush responses
                        time.sleep(0.5)
                        os.kill(os.getpid(), signal.SIGTERM)

                    threading.Thread(target=_shutdown, daemon=True).start()
            # Pass the exception up and to the client
            raise RuntimeError(
                "A calculator worker terminated unexpectedly. "
                "This may indicate insufficient RAM or GPU memory, "
                "possibly caused by too many simultaneous calculations. "
                "Check the system logs for OOM-killer messages. "
                "Server shutting down."
            ) from e
        except:
            raise
        else:
            return {"status": "Success", "stdout": output}
        finally:
            if slot is not None:
                self._release_slot(slot, worker_keys)
            self.core_limiter.release(ncores_job)

    def parse_client_input(self, arguments: Sequence[str]) -> tuple[str, Namespace, list[str]]:
        """
        Handles the input sent by client

        Parameters
        ----------
        arguments: list[str]
            Arguments from client

        Returns
        -------
        str
            inputfile name
        Namespace
            parsed settings
        list[str]
            not parsed settings
        """
        # First server-related settings
        parser = ArgumentParser(
            prog="oet_server",
            description="Client arguments parser.",
        )
        parser.add_argument("inputfile")

        # Let the calculator define its per-request flags
        self.calc_class.build_full_parser(parser)

        args, remaining_args = parser.parse_known_args(arguments)

        inputfile = args.inputfile
        delattr(args, "inputfile")

        return inputfile, args, remaining_args


def create_app(server: OtoolServer) -> Flask:
    """
    Takes the OtoolServer and returns a Flask application
    """
    app = Flask(__name__)

    @app.get("/healthz")
    def healthz() -> Response:
        return jsonify({"status": "OK"})

    @app.get("/status")
    def status() -> tuple[Response, int]:
        report = server.status()
        # 503 lets monitoring tools detect a broken worker pool from the status code alone
        return jsonify(report), 200 if report["status"] == "OK" else 503

    @app.post("/calculate")
    def calculate() -> Response:
        try:
            data = request.get_json(force=True, silent=False)
            if not isinstance(data, dict):
                return jsonify(
                    {
                        "status": "Error",
                        "error_message": "Invalid JSON payload",
                        "error_type": "ValueError",
                    }
                )

            arguments = data.get("arguments")
            directory = data.get("directory")

            if not isinstance(arguments, list) or not isinstance(directory, str):
                return jsonify(
                    {
                        "status": "Error",
                        "error_message": "Payload must have list 'arguments' and str 'directory'",
                        "error_type": "ValueError",
                    }
                )

            # Validate directory exists and is a dir
            p = Path(directory)
            if not p.exists() or not p.is_dir():
                return jsonify(
                    {
                        "status": "Error",
                        "error_message": f"Invalid directory: {p}",
                        "error_type": "ValueError",
                    }
                )

            # Delegate to server
            result = server.handle_client({"arguments": arguments, "directory": directory})
            return jsonify(result)

        except Exception as e:
            output = {
                "status": "Error",
                "error_message": str(e),
                "error_type": type(e).__name__,
                "traceback": traceback.format_exc(),
            }
            # attach STDOUT if possible
            if isinstance(e, CalculatorRuntimeException):
                output["stdout"] = e.stdout
            return jsonify(output)

    return app


def get_available_methods() -> list[str]:
    """
    Attempt to initialize all calculators in `CALCULATOR_CLASSES`
    and return the keys for those that don't throw an error.
    Note that this function takes a few seconds due to heavy imports.
    """
    available = []
    # discard stdour and stderr
    with (
        open(os.devnull, "w") as devnull,
        contextlib.redirect_stdout(devnull),
        contextlib.redirect_stderr(devnull),
    ):
        for method in CALCULATOR_CLASSES:
            with contextlib.suppress(Exception):
                CalculatorClass(method)
                available.append(method)
    return available


class PrintAvailableMethods(Action):
    """Custom parser action to print all available methods and exit"""

    def __call__(
        self,
        parser: ArgumentParser,
        _: Namespace,
        __: str | Sequence[Any] | None,
        ___: str | None = None,
    ) -> None:
        parser.exit(0, "\n".join(get_available_methods()) + "\n")


def cleanup_and_exit(
    signum: int,
    _: FrameType | None,
    executors: Sequence[concurrent.futures.ProcessPoolExecutor],
    parser: argparse.ArgumentParser,
) -> None:
    """
    Handle termination signals by shutting down the executors and exiting the process.

    Parameters
    ----------
    signum : int
        The signal number received by the handler (e.g., ``signal.SIGTERM``).
    frame : FrameType or None
        The current stack frame at the moment the signal was received, supplied
        automatically by the Python signal machinery. Typically unused.
    executors : Sequence[concurrent.futures.ProcessPoolExecutor]
        The process pool executors whose worker processes should be terminated
        cleanly before exiting.
    parser : argparse.ArgumentParser
        The argument parser whose ``exit()`` method is used to terminate the program.
    """
    print(f"PID {os.getpid()} received signal {signum}, shutting down...")
    for executor in executors:
        executor.shutdown(wait=False, cancel_futures=True)
    parser.exit(0)


def worker_initializer(pid_queue: SimpleQueue[int] | None = None) -> None:
    """
    Initialize a worker process by restoring default signal handling
    and reporting its PID to the server.

    Parameters
    ----------
    pid_queue: SimpleQueue[int] | None
        Queue the PID of the worker is put into
    """
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    if sys.platform != "win32":
        signal.signal(signal.SIGHUP, signal.SIG_DFL)
    # The initializer runs once in every new worker, before its first task,
    # so the server learns about each worker as soon as it exists
    if pid_queue is not None:
        pid_queue.put(os.getpid())


def main() -> None:
    """
    Main routine of oet_server
    """
    # First parse arguments
    parser = ArgumentParser(
        prog="oet_server",
        description="Starts a server with the selected method that performs the energy/gradient calculation.",
        epilog="Specific keywords of the calculators should also set here.",
    )
    parser.add_argument("--version", action="version", version=version)
    parser.add_argument(
        "method",
        choices=CALCULATOR_CLASSES.keys(),
        help="Type of calculation to execute.",
    )
    # Server related things already here to have it in help
    parser.add_argument(
        "-b",
        "--bind",
        metavar="hostname:port",
        default="127.0.0.1:8888",
        dest="host_port",
        help="Server bind address and port. Default: 127.0.0.1:8888.",
    )
    parser.add_argument(
        "-n",
        "--nthreads",
        metavar="nthreads",
        type=int,
        default=1,
        dest="nthreads",
        help="Number of threads to use. Default: 1",
    )
    parser.add_argument(
        "-l",
        "--list-methods",
        nargs=0,
        action=PrintAvailableMethods,
        help="List available calculators and exit. Note that this takes a few seconds.",
    )
    parser.add_argument(
        "-m",
        "--memory-per-thread",
        metavar="memory_per_thread",
        type=int,
        default=500,
        dest="memory_per_thread",
        help="Maximum memory per thread in mebibyte(MiB). Default 500.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        dest="verbose",
        help="Print additional output.",
    )

    # First parse only the known args to get method/nthreads/etc.
    args, ignored_args = parser.parse_known_args()

    # Logging for printout of infos
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)
    # Suppress the warnings (e.g. jobs are queued)
    logging.getLogger("waitress.queue").setLevel(logging.ERROR)

    if ignored_args:
        logger.warning("The following arguments will be ignored: " + " ".join(ignored_args))

    signal.signal(signal.SIGTERM, lambda s, f: cleanup_and_exit(s, f, executors, parser))
    signal.signal(signal.SIGINT, lambda s, f: cleanup_and_exit(s, f, executors, parser))
    if sys.platform != "win32":
        signal.signal(signal.SIGHUP, lambda s, f: cleanup_and_exit(s, f, executors, parser))

    # Create workers
    workers = args.nthreads
    # Use spawn start method so CUDA can be initialized safely in worker processes
    mp_ctx = mp.get_context("spawn")
    # Workers report their PIDs through this queue, used for the /status endpoint.
    # It must come from the same "spawn" context as the executors, so that it can be
    # passed to the worker processes.
    worker_pid_queue: SimpleQueue[int] = mp_ctx.SimpleQueue()
    # One single-worker executor per worker, so that the server can choose the worker
    # for each request (see `WorkerSlot`). Each starts its process on its first request.
    executors = [
        ProcessPoolExecutor(
            max_workers=1,
            initializer=worker_initializer,
            initargs=(worker_pid_queue,),
            mp_context=mp_ctx,
        )
        for _ in range(workers)
    ]

    # Make a CalculatorClass getting the hooks on calculators argument parsing
    # Info on calculator type is store in the object for client requests
    calcClass = CalculatorClass(args.method)

    # Then initialize a server instance that uses the calc_class
    server = OtoolServer(
        calc_class=calcClass,
        total_cores=args.nthreads,  # or another CLI flag like --total-cores
        executors=executors,
        max_memory_per_thread=args.memory_per_thread,
        worker_pid_queue=worker_pid_queue,
    )

    # Start the server
    host, port = args.host_port.split(":")
    app = create_app(server)
    # Waitress will create a thread per incoming request (bounded by 'threads').
    # Each request acquires/releases a calculator safely.
    serve(app, host=host, port=int(port), threads=args.nthreads)


if __name__ == "__main__":
    main()
