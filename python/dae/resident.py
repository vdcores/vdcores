"""A separately owned DAE2 grid and the CUDA IPC mailbox used to submit row programs."""

import json
import os
import signal
import tempfile
import time
import uuid
from multiprocessing.connection import Client, Listener
from pathlib import Path

import numpy as np
import torch

from . import runtime
from .instructions import (
    BarrierThenJumpTo,
    ComputeInstruction,
    LoopC,
    RepeatM,
    TerminateC,
    TmaLoad1D,
)
from .launcher import Launcher
from .row_tasks import OUTPUT, RECORD, _linear_maps, _pack_records


def socket_path():
    return os.getenv("VDCORES_SOCKET", f"{tempfile.gettempdir()}/vdcores-{os.getuid()}/uma.sock")


def send(conn, obj):
    conn.send_bytes(json.dumps(obj).encode())


def receive(conn):
    return json.loads(conn.recv_bytes(65536))


class ResidentGrid:
    """Only the owner process constructs this object. Its instruction arrays stay immutable."""

    def __init__(self, prefix, body, arena_bytes, sms):
        self.prefix, self.body = list(prefix), list(body)
        device = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device)
        self.sms = sms or min(132, props.multi_processor_count)
        if not 0 < self.sms <= min(132, props.multi_processor_count):
            raise ValueError("invalid resident SM count")
        builder = Launcher(1, device=device)
        if len(prefix) + len(body) + 2 > builder.max_insts or not body:
            raise ValueError("resident instruction image exceeds VM capacity or has an empty body")
        missing = (set(prefix) | set(body) | {"OP_LOOPC", "OP_TERMINATEC"}) - set(
            runtime.supported_compute_ops
        )
        if missing:
            raise ValueError(f"rebuild with compute opcodes {sorted(missing)}")
        self.arena, handle = runtime.ipc_arena(arena_bytes)
        for op in (*prefix, *body):
            builder.i(ComputeInstruction(getattr(runtime.opcode, op), []))
        builder.i(LoopC(65535, len(prefix)), TerminateC())
        builder.i(
            RepeatM.on(
                0,
                (TmaLoad1D(self.arena, bytes=RECORD.itemsize, numSlots=1), RECORD.itemsize),
                count_counter_reg=0,
            )
        )
        gate = builder.copy_mptrs()[0]
        builder.i(BarrierThenJumpTo(0, 0))
        builder.build_instructions()

        def image(insts):
            return insts.cuda().expand(self.sms, -1, -1).contiguous().flatten(0, 1)

        self.compute, self.memory = image(builder.cinsts), image(builder.minsts)
        self.bars = builder.bars
        self.maps = torch.empty((1, 128), dtype=torch.uint8, device=device)
        self.events = torch.empty(
            (self.sms, runtime.config.num_profile_events), dtype=torch.int64, pin_memory=True
        )
        self.mailbox = torch.full((4 + self.sms,), -1, dtype=torch.int32, pin_memory=True)
        self.mailbox[0] = 0
        self.device_epoch = torch.zeros(1, dtype=torch.int32, device=device)
        self.epoch = 0
        self.info = {
            "prefix": self.prefix,
            "body": self.body,
            "sms": self.sms,
            "handle": handle.hex(),
            "address": self.arena.data_ptr(),
            "size": arena_bytes,
            "device": str(props.uuid),
            "pid": os.getpid(),
            "instance": uuid.uuid4().hex,
        }
        self.stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        runtime.start_resident(
            self.sms,
            1024
            + (runtime.config.row_descriptor_slots + runtime.config.row_scratch_slots)
            * runtime.config.slot_size,
            self.compute,
            self.memory,
            self.maps,
            self.bars,
            self.events,
            self.mailbox,
            gate,
            self.device_epoch,
            runtime.config.row_descriptor_slots,
            self.stream.cuda_stream,
        )
        self.wait()

    def wait(self):
        while not runtime.resident_parked(self.mailbox, self.epoch):
            if self.stream.query():
                raise RuntimeError("resident grid exited before it parked")
            time.sleep(0.00005)

    def run(self, cached, steps):
        if not isinstance(cached, bool) or type(steps) is not int or not 1 <= steps <= 65535:
            raise ValueError("invalid restart arguments")
        n = (len(self.prefix) if cached else 0) + len(self.body) * steps
        if n > 65535 or n * RECORD.itemsize > self.arena.numel():
            raise ValueError("task count exceeds mailbox")
        self.epoch = self.epoch % 2147483647 + 1
        begin = time.perf_counter()
        runtime.signal_resident(
            self.mailbox, self.epoch, 0 if cached else len(self.prefix), 65535 - steps, n
        )
        self.wait()
        signal_ms = 1000 * (time.perf_counter() - begin)
        timestamps = self.events.numpy()
        gpu_ms = (timestamps[:, 1].max() - timestamps[:, 0].min()) / 1e6
        return {"epoch": self.epoch, "signal_ms": signal_ms, "gpu_ms": gpu_ms}

    def stop(self):
        runtime.signal_resident(self.mailbox, -1, 0, 0, 0)
        self.stream.synchronize()


def serve(path, prefix, body, arena_bytes, sms=0):
    """One request owns the IPC slab until its output copies complete."""
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Never unlink another running owner's endpoint.
    previous_umask = os.umask(0o077)
    try:
        listener = Listener(str(path), family="AF_UNIX")
    finally:
        os.umask(previous_umask)
    with listener:
        start = time.perf_counter()
        grid = ResidentGrid(prefix, body, arena_bytes, sms)
        print(
            f"READY {path} pid={os.getpid()} launches=1 startup_ms={1000 * (time.perf_counter() - start):.2f}",
            flush=True,
        )

        stopping = busy = False

        def shutdown(*_):
            nonlocal stopping
            stopping = True
            if not busy:
                raise KeyboardInterrupt

        previous = {sig: signal.signal(sig, shutdown) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            while not stopping:
                with listener.accept() as conn:
                    try:
                        cmd = receive(conn)
                        if cmd == "describe":
                            send(conn, grid.info)
                        elif cmd == ["lease", grid.info["instance"]]:
                            busy = True
                            send(conn, "acquired")
                            request = receive(conn)
                            if request != "cancel":
                                stats = grid.run(**request)
                                send(conn, stats)
                                if receive(conn) != "release":
                                    # The client may still be reading this workspace.
                                    break
                            busy = False
                            if request != "cancel":
                                send(conn, "released")
                        else:
                            raise ValueError("unknown resident command")
                    except (BrokenPipeError, EOFError, ConnectionResetError):
                        # Only a leased client can have queued work against the slab.
                        if busy:
                            break
                    except ValueError as exc:
                        send(conn, {"error": str(exc)})
                        busy = False
        except KeyboardInterrupt:
            pass
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            grid.stop()
            print(f"STOP pid={os.getpid()} launches=1 executions={grid.epoch}", flush=True)


class ResidentClient:
    def __init__(self, path=None):
        self.path = str(path or socket_path())
        with Client(self.path, family="AF_UNIX") as conn:
            send(conn, "describe")
            self.info = receive(conn)
        device = torch.cuda.current_device()
        if str(torch.cuda.get_device_properties(device).uuid) != self.info["device"]:
            raise ValueError("client and resident owner must use the same physical GPU")
        self.arena = runtime.map_ipc_arena(bytes.fromhex(self.info["handle"]), self.info["size"])

    def execute(self, binding, stage, finish):
        with Client(self.path, family="AF_UNIX") as conn:
            send(conn, ["lease", self.info["instance"]])
            if receive(conn) != "acquired":
                raise RuntimeError("resident owner changed or lease failed; reconnect and rebind")
            stream = torch.cuda.current_stream(self.arena.device)
            try:
                stage()
                stream.synchronize()
            except BaseException:
                stream.synchronize()
                send(conn, "cancel")
                raise
            send(conn, {"cached": binding.cached, "steps": binding.steps})
            stats = receive(conn)
            if "error" in stats:
                raise RuntimeError(stats["error"])
            try:
                result = finish()
            finally:
                stream.synchronize()
                send(conn, "release")
                if receive(conn) != "released":
                    raise RuntimeError("resident output release failed")
            return result, stats


class RowBinding:
    """Relocate operands into the owner's address space. Only data crosses IPC."""

    def __init__(self, client, tasks, prefix, steps, initialized, results):
        info, arena = client.info, client.arena
        self.steps, self.cached = steps, bool(prefix)
        ops = (info["prefix"] if prefix else []) + info["body"] * steps
        if [task.op for task in tasks] != ops or prefix not in (0, len(info["prefix"])):
            raise ValueError("task topology does not match the owner's static instruction image")
        cursor = 0

        def reserve(size):
            nonlocal cursor
            offset = (cursor + 255) & ~255
            cursor = offset + size
            if cursor > arena.numel():
                raise ValueError(f"resident arena needs at least {cursor} bytes")
            return arena[offset:cursor]

        records_dst = reserve(len(tasks) * RECORD.itemsize)
        self.pending = reserve(len(tasks) * 4).view(torch.int32)
        self.inputs, self.outputs, storage_views = [], [], {}
        tensors = {id(x): x for task in tasks for x in task.tensors if x is not None}

        def storage_key(x):
            return x.untyped_storage().data_ptr()

        written = {storage_key(t.tensors[OUTPUT[t.op]]) for t in tasks}
        seeded = {storage_key(x) for x in initialized}
        output_keys = {storage_key(x) for x in results}
        for x in tensors.values():
            storage = x.untyped_storage()
            key = storage_key(x)
            if key in storage_views:
                continue
            src = x.new_empty(0, dtype=torch.uint8).set_(storage, 0, (storage.nbytes(),), (1,))
            dst = reserve(storage.nbytes())
            storage_views[key] = dst
            if key not in written or key in seeded:
                self.inputs.append((dst, src))
            if key in output_keys:
                self.outputs.append((src, dst))

        def pointer(x):
            if x.numel() == 0:
                return 0
            key = storage_key(x)
            ptr = x.data_ptr()
            if key != storage_key(arena):
                ptr = storage_views[key].data_ptr() + ptr - key
            return info["address"] + ptr - arena.data_ptr()

        def upload(cpu):
            src = cpu.contiguous().reshape(-1).view(torch.uint8).to(arena.device)
            dst = reserve(src.numel())
            self.inputs.append((dst, src))
            return dst

        records, _ = _pack_records(tasks, tensors.values(), self.pending, pointer, upload)
        _linear_maps(tasks, arena.device, records, pointer, upload)
        records["p"][:, 9] = 1
        self.timeline = None
        if os.getenv("VDCORES_PROFILE_ROWS") == "1":
            size = len(tasks) * info["sms"] * 3
            timeline = reserve(size * 8).view(torch.int64).reshape(len(tasks), info["sms"], 3)
            records["p"][:, 9] = (
                pointer(timeline) + np.arange(len(tasks), dtype=np.uint64) * info["sms"] * 24
            )
            self.timeline = torch.empty_like(timeline)
            self.outputs.append((self.timeline, timeline))
        self.inputs.append((records_dst, torch.from_numpy(records.view("u1")).to(arena.device)))
        self.sms = info["sms"]

    def stage(self):
        self.pending.fill_(self.sms)
        for dst, src in self.inputs:
            dst.copy_(src)

    def finish(self):
        for dst, src in self.outputs:
            dst.copy_(src)
