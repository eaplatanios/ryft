#!/usr/bin/env python3
"""Check a compiled cuTile peer read in two trusted processes on one NVLink pair."""

import ctypes as ct
import hashlib
import json
import multiprocessing
import os
import shutil
import socket
import struct
import subprocess
import tempfile
import time

from enum import IntEnum
from pathlib import Path

import provider

HERE = Path(__file__).resolve().parent
FRAME = struct.Struct("!32sIBBB")
LOST, QUARANTINED = 42, 43


class Phase(IntEnum):
    """Both workers complete one phase before either can enter the next."""

    JOIN = 1
    MAPPING = 2
    READY = 3
    ISSUED = 4
    DRAINED = 5
    RETIRED = 6


def exchange(channel, group, rank, phase, generation=0, descriptor=None, cancel=False):
    """Accept one matching message from the other rank. Close rejected descriptors even on partial reads."""
    outgoing = FRAME.pack(group, generation, rank, phase, cancel)
    if descriptor is None:
        channel.sendall(outgoing)
    elif socket.send_fds(channel, [outgoing], [descriptor]) != FRAME.size:
        raise ConnectionError("incomplete allocation message")

    data, handles, flags, _ = socket.recv_fds(channel, FRAME.size, 1)
    try:
        if flags & socket.MSG_CTRUNC or len(handles) != int(phase == Phase.MAPPING):
            raise ValueError("invalid allocation descriptor count")
        while len(data) < FRAME.size:
            part = channel.recv(FRAME.size - len(data))
            if not part:
                raise ConnectionError("peer disconnected during rendezvous")
            data += part

        *identity, cancelled = FRAME.unpack(data)
        if identity != [group, generation, 1 - rank, phase]:
            raise ValueError("mismatched group, generation, rank or phase")
        if cancelled > 1 or (cancelled and phase != Phase.DRAINED):
            raise ValueError("unexpected cancellation flag")
        return handles.pop() if handles else None, bool(cancelled)
    finally:
        for handle in handles:
            os.close(handle)


def library(directory):
    """Declare the C++ helper's fixed argument types in the worker that owns its CUDA context."""
    driver = ct.CDLL(str(directory / "worker.so"))
    driver.prepare.argtypes = [ct.c_int, ct.c_char_p, ct.c_char_p, ct.c_int]
    driver.prepare.restype = ct.c_int
    driver.attach.argtypes = [ct.c_int, ct.c_int]
    driver.upload.argtypes = driver.download.argtypes = [ct.POINTER(ct.c_float)]
    driver.submit.argtypes = [ct.c_uint] * 4
    driver.drain.argtypes = driver.retire.argtypes = []
    for function in (driver.attach, driver.upload, driver.submit, driver.drain, driver.download, driver.retire):
        function.restype = None
    return driver


def worker(directory, channel, rank, devices, session, lost):
    """Only this child maps and releases its allocations. An unconfirmed completion ends the process."""
    import compare

    with channel:
        channel.settimeout(30)
        image = directory / "kernel.cubin"
        fixture = (directory / "fixture.json").read_bytes()
        if compare.devices() != devices:
            raise ValueError("the worker selected a different device pair")
        group = hashlib.sha256(session + image.read_bytes() + fixture + json.dumps(devices).encode()).digest()
        exchange(channel, group, rank, Phase.JOIN)

        program = json.loads(fixture)
        driver = library(directory)
        local = driver.prepare(rank, os.fsencode(image), program["symbol"].encode(), program["length"])
        try:
            remote, _ = exchange(channel, group, rank, Phase.MAPPING, descriptor=local)
        finally:
            os.close(local)
        try:
            driver.attach(1 - rank, remote)
        finally:
            os.close(remote)

        vector = ct.c_float * program["length"]
        for generation, values in enumerate(program["generations"], 1):
            driver.upload(vector(*values["inputs"][rank]))
            exchange(channel, group, rank, Phase.READY, generation)
            driver.submit(*program["block"], program["shared_bytes"])
            exchange(channel, group, rank, Phase.ISSUED, generation)
            driver.drain()

            # Lose an acknowledgement after both launches. The survivor has no proof of remote completion.
            if lost and rank == 1:
                os._exit(LOST)
            cancel = rank == 1 and generation == 2
            try:
                _, peer_cancel = exchange(channel, group, rank, Phase.DRAINED, generation, cancel=cancel)
            except ConnectionError:
                if lost and rank == 0:
                    os._exit(QUARANTINED)
                raise
            if (cancel or peer_cancel) != (generation == 2):
                raise ValueError("inconsistent cancellation")
            if not (cancel or peer_cancel):
                actual = vector()
                driver.download(actual)
                if list(actual) != values["outputs"][rank]:
                    raise ValueError(f"incorrect output for generation {generation} on rank {rank}")

        exchange(channel, group, rank, Phase.RETIRED, len(program["generations"]))
        driver.retire()


def pair(directory, devices, lost):
    """Start a fresh pair without inheriting a CUDA context. Wait for both exit statuses before accepting results."""
    context = multiprocessing.get_context("spawn")
    session = os.urandom(32)
    children = []
    first, second = socket.socketpair()
    try:
        with first, second:
            for rank, channel in enumerate((first, second)):
                child = context.Process(target=worker, args=(directory, channel, rank, devices, session, lost))
                child.start()
                children.append(child)
        deadline = time.monotonic() + 90
        for child in children:
            child.join(max(0, deadline - time.monotonic()))
        codes = [child.exitcode for child in children]
        if codes != ([QUARANTINED, LOST] if lost else [0, 0]):
            raise RuntimeError(f"unexpected worker exit codes {codes}")
        return codes
    finally:
        for child in children:
            if child.is_alive():
                child.kill()
        for child in children:
            child.join(timeout=5)
            if child.is_alive():
                raise TimeoutError("worker did not exit")
            child.close()


def build(directory):
    """Build the worker library and compile the Ryft fixture in an isolated workspace."""
    cuda = Path(os.environ["CUDA_HOME"])
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-fPIC", "-shared",
                    HERE / "rendezvous.cpp", "-o", directory / "worker.so", "-I", cuda / "include", "-l:libcuda.so.1"],
                   check=True, timeout=600)
    workspace = provider.run.copy_workspace(directory)
    tests = workspace / "crates/ryft-cuda/tests"
    tests.mkdir(exist_ok=True)
    shutil.copy(HERE / "rendezvous.rs", tests / "rendezvous.rs")
    provider.run.resolve_workspace(workspace, "ryft-cuda")
    subprocess.run(["cargo", "test", "--release", "--locked", "-p", "ryft-cuda", "--features", "cutile",
                    "--test", "rendezvous", "--", "--include-ignored"], cwd=workspace, check=True, timeout=600,
                   env=dict(os.environ, RYFT_RENDEZVOUS_DIRECTORY=str(directory)), stdout=subprocess.DEVNULL)


def main():
    """Require a fresh successful group after simulating a failed submission."""
    import compare

    devices = compare.devices()
    provider.check_fabric(devices)
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary).resolve()
        build(directory)
        result = dict(devices=devices, cubin_sha256=provider.run.analyze.digest(directory / "kernel.cubin"),
                      fixture_sha256=provider.run.analyze.digest(directory / "fixture.json"),
                      initial=pair(directory, devices, False), missing_completion=pair(directory, devices, True),
                      replacement=pair(directory, devices, False))
        print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
