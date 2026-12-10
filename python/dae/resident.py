"""A separately owned DAE2 grid and the CUDA IPC mailbox used to submit row programs."""

import math
import os
import signal
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
import torch

from . import host_ring as host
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

ROW_ABI = 15
COUNTER_SHARDS = 16


def descriptor_groups(count, group):
    return (count + group - 1) // group


def frontend_segments(ops, group):
    """Fold repeated transformer blocks while loading fresh descriptors each trip."""
    start = scan = 0
    segments = []
    while scan < len(ops):
        best = None
        for width in range(4, min(group, (len(ops) - scan) // 2) + 1):
            block = ops[scan : scan + width]
            count = 1
            while ops[scan + count * width : scan + (count + 1) * width] == block:
                count += 1
            if count >= 2 and width * (count - 1) >= 24:
                # Prefer consuming a full descriptor group when several choices
                # cover the same number of source positions.
                candidate = (width * count, width, count)
                if best is None or candidate > best:
                    best = candidate
        if best is None:
            scan += 1
            continue
        if start < scan:
            segments.append((ops[start:scan], 1))
        covered, width, count = best
        segments.append((ops[scan : scan + width], count))
        scan += covered
        start = scan
    if start < len(ops):
        segments.append((ops[start:], 1))
    return segments


def endpoint_path():
    return os.getenv("VDCORES_ENDPOINT") or os.getenv(
        "VDCORES_SOCKET", f"{tempfile.gettempdir()}/vdcores-{os.getuid()}/uma.ring"
    )


class ResidentGrid:
    """Only the owner process constructs this object. Its instruction arrays stay immutable."""

    def __init__(
        self,
        prefix,
        body,
        arena_bytes,
        sms,
        frontend,
        suffix,
        ring,
        frame_bytes,
        compute_groups,
        memory_warps,
    ):
        self.prefix, self.body = list(prefix), list(body)
        device = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device)
        self.sms = sms
        builder = Launcher(1, device=device)
        self.frontend, self.suffix = list(frontend), list(suffix)
        sections = [self.frontend, self.prefix, self.body, self.suffix]
        branch_prefix = bool(frontend and prefix)
        self.group = min(runtime.config.row_descriptor_group, max(map(len, sections)))
        folded = frontend_segments(self.frontend, self.group)
        self.front_chunks = [
            len(block) for block, count in folded for _ in range(count)
        ]
        front_length = sum(len(block) + int(count > 1) for block, count in folded)
        self.prefix_pc = front_length + int(branch_prefix)
        self.body_pc = self.prefix_pc + len(prefix)
        end_pc = self.body_pc + len(body) + 1 + bool(suffix) + len(suffix)
        if end_pc + 1 > builder.max_insts or not body:
            raise ValueError(
                "resident instruction image exceeds VM capacity or has an empty body"
            )
        missing = set().union(*sections, {"OP_LOOPC", "OP_TERMINATEC"}) - set(
            runtime.supported_compute_ops
        )
        if missing:
            raise ValueError(f"rebuild with compute opcodes {sorted(missing)}")
        workspace_bytes = (arena_bytes + 255) & ~255
        frame_bytes = (frame_bytes + 255) & ~255
        if frame_bytes <= 0:
            raise ValueError("resident data slot must have positive capacity")
        self.arena, handle = runtime.ipc_arena(
            workspace_bytes + host.CAPACITY * frame_bytes
        )
        position = 0
        for index, section in enumerate(sections):
            if index == 1 and branch_prefix:
                builder.i(LoopC(2, self.body_pc, reg=1))
                position += 1
            if index == 3:
                builder.i(LoopC(65535, self.body_pc))
                position += 1
                if suffix:
                    builder.i(LoopC(2, end_pc, reg=2))
                    position += 1
            for segment, repetitions in folded if index == 0 else [(section, 1)]:
                top = position
                for i, op in enumerate(segment):
                    offset = i % self.group
                    keep = offset + 1 < self.group and i + 1 < len(segment)
                    prefetch = 0
                    for ahead in (2, 1):
                        if (
                            offset + ahead < self.group
                            and i + ahead < len(segment)
                            and segment[i + ahead] == "OP_TILED_LINEAR_TF32"
                        ):
                            prefetch = ahead
                            break
                    builder.i(
                        ComputeInstruction(
                            getattr(runtime.opcode, op),
                            [offset, int(keep), prefetch],
                        )
                    )
                position += len(segment)
                if repetitions > 1:
                    builder.i(LoopC(repetitions, top, reg=3))
                    position += 1
        group_bytes = self.group * RECORD.itemsize
        builder.i(TerminateC())
        builder.i(
            RepeatM.on(
                0,
                (TmaLoad1D(self.arena, bytes=group_bytes, numSlots=1), group_bytes),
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
        self.events = ring.events
        self.mailbox = ring.mailbox
        self.device_epoch = torch.zeros(2, dtype=torch.int32, device=device)
        self.epoch = 0
        self.info = {
            "row_abi": ROW_ABI,
            "row_sm120": runtime.config.row_sm120,
            "prefix": self.prefix,
            "prefix_pc": self.prefix_pc,
            "body_pc": self.body_pc,
            "packet_addresses": [
                runtime.resident_packet_address(packet) for packet in ring.packets
            ],
            "frontend": self.frontend,
            "frontend_chunks": self.front_chunks,
            "suffix": self.suffix,
            "descriptor_group": self.group,
            "body": self.body,
            "sms": self.sms,
            "compute_groups": compute_groups,
            "memory_warps": memory_warps,
            "handle": handle.hex(),
            "address": self.arena.data_ptr(),
            "size": self.arena.numel(),
            "workspace_bytes": workspace_bytes,
            "frame_bytes": frame_bytes,
            "device": str(props.uuid),
            "pid": os.getpid(),
            "instance": uuid.uuid4().hex,
        }
        self.stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        launch = runtime.start_resident_rows
        shared = runtime.config.row_single_shared_bytes
        if compute_groups == 2:
            launch = runtime.start_resident_rows_wide
            shared = runtime.config.row_wide_shared_bytes
            if memory_warps == 1:
                launch = runtime.start_resident_rows_compact
        launch(
            self.sms,
            shared,
            self.compute,
            self.memory,
            self.maps,
            self.bars,
            self.events,
            ring.command,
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

    def stop(self):
        runtime.signal_resident(self.mailbox, -1, 0, 0, 0)
        self.stream.synchronize()


def serve(
    path,
    prefix,
    body,
    arena_bytes,
    sms=0,
    *,
    frontend=(),
    suffix=(),
    frame_bytes=None,
    compute_groups=1,
    memory_warps=4,
):
    """Own one GPU grid and its mapped ring until active producers and consumers retire."""
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    start = time.perf_counter()
    physical_sms = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count
    sms = sms or physical_sms
    if not 0 < sms <= physical_sms:
        raise ValueError(f"resident grid requested {sms} blocks for {physical_sms} SMs")
    if runtime.config.row_sm120 and compute_groups != 1:
        raise ValueError("the SM120 row schedule fits one compute warpgroup per block")
    if compute_groups not in (1, 2):
        raise ValueError("a resident block supports one or two compute warpgroups")
    if memory_warps not in (1, 4) or (memory_warps == 1 and compute_groups != 2):
        raise ValueError("the one-memory-warp row image requires two compute warpgroups")
    ring = host.HostRing.create(sms)
    grid = None
    published = False
    previous = {}
    try:
        if frame_bytes is None:
            frame_bytes = min(16 << 20, max(64 << 10, arena_bytes // host.CAPACITY))
        grid = ResidentGrid(
            prefix,
            body,
            arena_bytes,
            sms,
            frontend,
            suffix,
            ring,
            frame_bytes,
            compute_groups,
            memory_warps,
        )
        ring.publish(path, grid.info)
        published = True
        print(
            f"READY {path} pid={os.getpid()} launches=1 blocks={sms} compute_warpgroups={compute_groups} memory_warps={memory_warps} startup_ms={1000 * (time.perf_counter() - start):.2f}",
            flush=True,
        )
        stopping = False

        def shutdown(*_):
            nonlocal stopping
            stopping = True
            runtime.ring_store(ring.words, host.STOPPING, 1)

        previous = {
            sig: signal.signal(sig, shutdown) for sig in (signal.SIGTERM, signal.SIGINT)
        }
        # Clients publish directly to BarrierThenJumpTo. The independent owner
        # only supervises the lifetime of the mapping and the persistent grid.
        while True:
            if grid.stream.query():
                raise RuntimeError("resident grid exited before shutdown")
            publisher = runtime.ring_load(ring.words, host.EXECUTOR)
            if (
                publisher
                and not host.process_alive(publisher)
                and runtime.ring_load(ring.words, host.EXECUTOR) == publisher
            ):
                # A lost writer may have left a partially staged workspace.
                # Retire the owner instance before another writer can enter.
                runtime.ring_store(ring.words, host.STOPPING, 1)
                break
            ring.reap_frames()
            if (
                stopping
                and not publisher
                and not any(
                    runtime.ring_load(ring.words, host.FRAME_OWNERS + s)
                    for s in range(host.CAPACITY)
                )
            ):
                break
            time.sleep(0.01 if stopping else 0.1)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if published:
            path.unlink(missing_ok=True)
        os.unlink(ring.temporary)
        if grid is not None:
            # A departed publisher may already have rung the gate. Let all CTAs
            # consume that epoch before replacing the request with the stop value.
            grid.epoch = runtime.ring_load(grid.mailbox, 0)
            grid.wait()
            grid.stop()
            executions = int(ring.completed[0])
            print(
                f"STOP pid={os.getpid()} launches=1 executions={executions}", flush=True
            )


class ResidentClient:
    def __init__(self, path=None):
        self.path = str(path or endpoint_path())
        self.ring, self.info = host.HostRing.attach(self.path)
        if (self.info.get("row_abi") != ROW_ABI
                or self.info.get("row_sm120", False) != runtime.config.row_sm120):
            raise ValueError(
                "restart the resident owner with the matching row descriptor ABI"
            )
        self.arena = runtime.map_ipc_arena(
            bytes.fromhex(self.info["handle"]), self.info["size"]
        )
        self.retire = torch.cuda.Event()
        self.frame_events = [torch.cuda.Event() for _ in range(host.CAPACITY)]
        self.frame_cursor = 0

    def __del__(self):
        if hasattr(self, "retire"):
            self.retire.synchronize()
            for event in self.frame_events:
                event.synchronize()
        if hasattr(self, "ring"):
            self.ring.owner.close()

    def prepare_slots(self, layout):
        """Construct tensor views for every slot without claiming storage or publishing an epoch."""
        return tuple(layout(_FrameStorage(self, slot)) for slot in range(host.CAPACITY))

    def frame(self, *, consumer_stream=None):
        """Lease storage for a producer, one prediction, and the final consumer."""
        if consumer_stream is not None and consumer_stream.device != self.arena.device:
            raise ValueError("consumer stream is on another device")
        while True:
            if (
                runtime.ring_load(self.ring.words, host.STOPPING)
                or not self.ring.owner.alive()
            ):
                raise RuntimeError("resident owner is stopping")
            for offset in range(host.CAPACITY):
                slot = (self.frame_cursor + offset) % host.CAPACITY
                if runtime.ring_claim(
                    self.ring.words, host.FRAME_OWNERS + slot, 0, os.getpid()
                ):
                    try:
                        if runtime.ring_load(self.ring.words, host.STOPPING):
                            raise RuntimeError("resident owner is stopping")
                        self.frame_cursor = (slot + 1) % host.CAPACITY
                        return ResidentFrame(self, slot, consumer_stream)
                    except BaseException:
                        runtime.ring_store(self.ring.words, host.FRAME_OWNERS + slot, 0)
                        raise
            time.sleep(0.00005)

    def execute(
        self,
        binding,
        stage,
        finish,
        operands=(),
        frame=None,
        *,
        ready=False,
        measure=False,
        counter_completion=False,
    ):
        """Execute a binding. A counter consumer owns its slot through GPU completion.

        For counter completion the host publisher must have acquired all input
        writes, or ordered them through frame.publish() on a producer stream.
        """
        ring = self.ring
        stream = torch.cuda.current_stream(self.arena.device)
        if len(operands) != len(binding.operand_layouts):
            raise ValueError(
                "resident instruction has the wrong number of direct operands"
            )
        for i, (operand, (shape, dtype)) in enumerate(
            zip(operands, binding.operand_layouts, strict=True)
        ):
            if operand.shape != shape or operand.dtype != dtype:
                raise ValueError(
                    "direct operand shape or dtype differs from its binding"
                )
            if i >= binding.output_start and (
                not operand.is_cuda or not operand.is_contiguous()
            ):
                raise ValueError("direct output requires a contiguous GPU destination")
        if operands and (frame is None or frame.client is not self or frame.closed):
            raise ValueError(
                "direct operands require a live frame from the same resident client"
            )
        if ready and (not operands or binding.inputs or binding.outputs):
            raise ValueError("ready submission requires in-place inputs and outputs")
        if counter_completion and (not operands or frame.consumer_stream is not None):
            raise ValueError(
                "counter completion requires a direct frame with no consumer stream"
            )
        if frame is not None:
            frame.wait_ready(stream)
        ring.acquire_execution()
        epoch = None
        handed_off = False
        try:
            address = 0
            if operands:
                address = self.info["packet_addresses"][frame.slot]
                runtime.pack_resident_operands(
                    ring.packets[frame.slot],
                    operands,
                    frame.storage,
                    frame.address,
                    address,
                )
            reload = ring.binding.tobytes() != binding.key
            direct = (
                ready
                and not reload
                and not measure
                and (counter_completion or frame.consumer_stream is not None)
                and frame.output_epoch is None
            )
            invocation = ring.command.numpy().view(np.uint32)[5:9]
            generation = 1 if reload else (int(invocation[0]) + 1) & 0xFFFFFFFF
            if reload:
                binding.stage_static()
            if reload or not ready:
                stage()
            epoch = runtime.ring_load(ring.mailbox, 0) % 2147483647 + 1
            ring.mailbox.numpy()[1:4] = binding.controls[reload]
            invocation[:] = (
                generation,
                int(direct),
                address & 0xFFFFFFFF,
                address >> 32,
            )
            begin = time.perf_counter()
            if direct:
                # The last CTA may hand the workspace to the next producer
                # immediately after it publishes this frame's completion.
                ring.completed[0] += 1
            try:
                if direct and counter_completion and frame.producer is None:
                    # The publisher core already acquired CAPTURED. All operands
                    # are in place and the instruction packet was written on CPU.
                    runtime.ring_store(ring.mailbox, 0, epoch)
                else:
                    runtime.publish_on_stream(
                        ring.mailbox, 0, epoch, stream.cuda_stream
                    )
            except BaseException:
                if direct:
                    ring.completed[0] -= 1
                raise
            if direct:
                handed_off = True
                frame.output_epoch = epoch
                if not counter_completion:
                    frame.wait_output(frame.consumer_stream)
                    self.retire.record(frame.consumer_stream)
                return None, {"epoch": epoch}
            while not runtime.resident_parked(ring.mailbox, epoch):
                if not ring.owner.alive():
                    raise RuntimeError("resident owner exited during execution")
                time.sleep(0.000025)
            signal_ms = 1000 * (time.perf_counter() - begin)
            timestamps = ring.events.numpy()
            gpu_ms = (timestamps[:, 1].max() - timestamps[:, 0].min()) / 1e6
            stats = {"epoch": epoch, "signal_ms": signal_ms, "gpu_ms": gpu_ms}
            result = finish() if reload or not ready else None
            if counter_completion:
                # Cold binding and profiling use the synchronous gate. Finish
                # any staged output on this core before publishing the same ABI.
                runtime.publish_on_stream(
                    ring.frame_done[frame.slot], 0, epoch, stream.cuda_stream
                )
                frame.output_epoch = epoch
            if reload:
                ring.binding[:] = np.frombuffer(binding.key, dtype=np.uint8)
            ring.completed[0] += 1
            if ready and not reload:
                ring.release_execution()
            else:
                self.retire.record(stream)
                ring.release_execution(stream)
        except BaseException:
            if handed_off:
                raise
            stream.synchronize()
            if epoch is not None and runtime.ring_load(ring.mailbox, 0) == epoch:
                while not runtime.resident_parked(ring.mailbox, epoch):
                    if not ring.owner.alive():
                        break
                    time.sleep(0.00005)
            ring.binding.fill(0)
            ring.release_execution()
            raise
        return result, stats


class _FrameStorage:
    def __init__(self, client, slot):
        info = client.info
        size = info["frame_bytes"]
        offset = info["workspace_bytes"] + slot * size
        self.storage = client.arena[offset : offset + size]
        self.address = info["address"] + offset
        self.cursor = 0

    def empty(self, shape, dtype=torch.float32):
        shape = torch.Size(shape)
        if any(n < 0 for n in shape):
            raise ValueError("resident tensor shape contains a negative extent")
        offset = (self.cursor + 255) & ~255
        end = offset + math.prod(shape) * dtype.itemsize
        if end > self.storage.numel():
            raise ValueError(
                f"resident data slot needs {end} bytes, capacity is {self.storage.numel()}"
            )
        self.cursor = end
        return self.storage[offset:end].view(dtype).reshape(shape)


class ResidentFrame(_FrameStorage):
    """GPU storage leased until the consumer stream publishes its release."""

    def __init__(self, client, slot, consumer_stream):
        self.client, self.slot = client, slot
        self.consumer_stream = consumer_stream
        self.output_epoch = None
        self.output_stream = None
        super().__init__(client, slot)
        self.closed = False
        self.producer = None
        runtime.ring_store(client.ring.words, host.FRAME_READY + slot, 0)
        runtime.ring_store(client.ring.frame_done[slot], 0, 0)

    def publish(self, stream=None):
        """Publish completed sensor writes, including writes on a separate CUDA stream."""
        if self.closed or self.producer is not None:
            raise RuntimeError("resident frame already published or released")
        stream = stream or torch.cuda.current_stream(self.storage.device)
        if stream.device != self.storage.device:
            raise ValueError("producer stream is on another device")
        runtime.publish_on_stream(
            self.client.ring.words, host.FRAME_READY + self.slot, 1, stream.cuda_stream
        )
        self.producer = stream

    def wait_ready(self, stream):
        if self.producer is not None and stream != self.producer:
            runtime.wait_on_stream(
                self.client.ring.words,
                host.FRAME_READY + self.slot,
                1,
                stream.cuda_stream,
            )

    def wait_output(self, stream):
        """Order a downstream stream after this frame's prediction."""
        if self.closed or stream.device != self.storage.device:
            raise ValueError("output wait requires a live frame on the consumer device")
        if self.output_epoch is not None and stream != self.output_stream:
            runtime.wait_on_stream(
                self.client.ring.frame_done[self.slot],
                0,
                self.output_epoch,
                stream.cuda_stream,
            )
            self.output_stream = stream

    def empty(self, shape, dtype=torch.float32):
        if self.closed:
            raise RuntimeError("resident data slot was released")
        return super().empty(shape, dtype)

    def release(self, stream=None):
        if not self.closed:
            stream = (
                stream
                or self.consumer_stream
                or torch.cuda.current_stream(self.storage.device)
            )
            if stream.device != self.storage.device:
                raise ValueError("consumer stream is on another device")
            # Completion already includes sensor readiness. On the declared
            # consumer stream its acquire also precedes all reads queued by the caller.
            if self.output_epoch is None:
                self.wait_ready(stream)
            else:
                self.wait_output(stream)
            runtime.publish_on_stream(
                self.client.ring.words,
                host.FRAME_OWNERS + self.slot,
                0,
                stream.cuda_stream,
            )
            self.client.frame_events[self.slot].record(stream)
            self.closed = True

    def release_completed(self):
        """Return a lease after the host VM acquires its terminal consumer counter."""
        if not self.closed:
            runtime.ring_store(self.client.ring.words, host.FRAME_OWNERS + self.slot, 0)
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()


class RowBinding:
    """Relocate operands into the owner's address space. Only data crosses IPC."""

    def __init__(
        self,
        client,
        tasks,
        prefix,
        steps,
        initialized,
        results,
        constants=(),
        *,
        frontend=False,
        suffix=False,
        once=0,
        external=(),
        fresh_outputs=False,
        fixed_initializers=False,
        direct=False,
    ):
        self.key = uuid.uuid4().bytes
        self.static = []
        info, arena = client.info, client.arena
        self.steps, self.cached = steps, bool(prefix)
        if type(steps) is not int or not 1 <= steps <= 65535:
            raise ValueError("invalid resident step count")
        if (frontend and not info["frontend"]) or (suffix and not info["suffix"]):
            raise ValueError("requested section is missing from resident image")
        sections = []
        if frontend:
            start = 0
            for length in info["frontend_chunks"]:
                sections.append(info["frontend"][start : start + length])
                start += length
        if prefix:
            sections.append(info["prefix"])
        sections.extend([info["body"]] * steps)
        if suffix:
            sections.append(info["suffix"])
        ops = [op for section in sections for op in section]
        if [task.op for task in tasks] != ops or prefix not in (0, len(info["prefix"])):
            raise ValueError(
                "task topology does not match the owner's static instruction image"
            )
        cursor = 0

        def reserve(size):
            nonlocal cursor
            offset = (cursor + 255) & ~255
            cursor = offset + size
            if cursor > info["workspace_bytes"]:
                raise ValueError(f"resident arena needs at least {cursor} bytes")
            return arena[offset:cursor]

        group = info["descriptor_group"]
        slots = [descriptor_groups(len(section), group) * group for section in sections]
        if len(tasks) > 65535:
            raise ValueError("task count exceeds the VM counter range")
        entry = 0 if frontend else (info["prefix_pc"] if prefix else info["body_pc"])
        seed = (65535 - steps) | (int(self.cached) << 16) | (int(suffix) << 17)
        self.controls = tuple(
            (entry, seed | (cold << 18), sum(slots) // group) for cold in (0, 1)
        )
        records_dst = reserve(sum(slots) * RECORD.itemsize)
        self.pending = (
            reserve(len(tasks) * 2 * COUNTER_SHARDS * 4)
            .view(torch.int32)
            .reshape(-1, 2 * COUNTER_SHARDS)
        )
        self.inputs, self.outputs, storage_views = [], [], {}
        tensors = {id(x): x for task in tasks for x in task.tensors if x is not None}

        def storage_key(x):
            return x.untyped_storage().data_ptr()

        fixed = {storage_key(x) for x in constants}
        tensors.update(
            {
                id(t.narrow_weight): t.narrow_weight
                for t in tasks
                if t.narrow_weight is not None
            }
        )
        written = {storage_key(t.tensors[OUTPUT[t.op]]) for t in tasks}
        seeded = {storage_key(x) for x in initialized}
        results = tuple(results)
        dynamic = (*external, *results) if direct else ()
        self.operand_layouts = tuple((x.shape, x.dtype) for x in dynamic)
        self.output_start = len(external)
        dynamic_index = {
            storage_key(x): (i, x.data_ptr()) for i, x in enumerate(dynamic)
        }
        output_keys = {storage_key(x) for x in results}
        external_keys = {storage_key(x) for x in external}
        # A scaled projection reads only the packed weight. Keep the original
        # tensor in dependency analysis, but omit its unused IPC allocation.
        omitted = {
            storage_key(t.tensors[1]) for t in tasks if t.narrow_weight is not None
        }
        omitted.difference_update(
            storage_key(x)
            for t in tasks
            for j, x in enumerate(t.tensors)
            if x is not None and (j != 1 or t.narrow_weight is None)
        )
        for x in tensors.values():
            storage = x.untyped_storage()
            key = storage_key(x)
            if key in storage_views or key in omitted or key in dynamic_index:
                continue
            src = x.new_empty(0, dtype=torch.uint8).set_(
                storage, 0, (storage.nbytes(),), (1,)
            )
            dst = reserve(storage.nbytes())
            storage_views[key] = dst
            if (key not in written or key in seeded) and key not in external_keys:
                (
                    self.static
                    if key in fixed and (key not in seeded or fixed_initializers)
                    else self.inputs
                ).append((dst, src))
            if key in output_keys and not fresh_outputs:
                self.outputs.append((src, dst))

        def arena_view(x):
            base = storage_views[storage_key(x)].view(x.dtype)
            return base.as_strided(
                x.shape, x.stride(), base.storage_offset() + x.storage_offset()
            )

        self.external = [] if direct else [arena_view(x) for x in external]
        self.fresh_outputs = (
            [arena_view(x) for x in results] if fresh_outputs and not direct else []
        )

        def pointer(x):
            if x.numel() == 0:
                return 0
            key = storage_key(x)
            if key in dynamic_index:
                idx, base = dynamic_index[key]
                offset = x.data_ptr() - base
                if not 0 <= offset < 1 << 48:
                    raise ValueError("dynamic operand view has an invalid byte offset")
                return (1 << 63) | (idx << 48) | offset
            if key in omitted:
                return 0
            ptr = x.data_ptr()
            if key != storage_key(arena):
                ptr = storage_views[key].data_ptr() + ptr - key
            return info["address"] + ptr - arena.data_ptr()

        def upload(cpu):
            src = cpu.contiguous().reshape(-1).view(torch.uint8).to(arena.device)
            dst = reserve(src.numel())
            self.static.append((dst, src))
            return dst

        records, _ = _pack_records(
            tasks, tensors.values(), self.pending, pointer, upload
        )
        if dynamic_index:
            for task in tasks:
                if task.op == "OP_TILED_LINEAR_TF32" and any(
                    x is not None and storage_key(x) in dynamic_index
                    for x in task.tensors
                ):
                    raise ValueError(
                        "the tiled projection requires fixed tensor-map operands"
                    )
        _linear_maps(tasks, arena.device, records, pointer, upload)
        # Resolve placement against the actual owner. Disjoint CTA ranges can
        # progress through independent operators before their first common edge.
        sizes = np.full(len(tasks), info["sms"], dtype=np.int32)
        starts = np.zeros_like(sizes)
        for i, task in enumerate(tasks):
            if task.cta_slice is None or info["sms"] == 1:
                continue
            start, end, stride = task.cta_slice.indices(info["sms"])
            if stride != 1 or start >= end or start > 511:
                raise ValueError("invalid resident CTA range")
            deps = records["a"][i, 15] & 65535
            if deps > 255:
                raise ValueError("placed task exceeds the descriptor dependency count")
            sizes[i], starts[i] = end - start, start
        # Dependencies already serialize writers to this output storage, so their
        # temporary attention partials may share a buffer. An even CTA stride
        # keeps each producer/consumer pair together on a second pass.
        groups = info.get("compute_groups", 1)
        partitions = {}
        for i, t in enumerate(tasks):
            if (
                t.op != "OP_MASKED_ATTENTION_D32_F32"
                or not t.args[0]
                or t.tensors[0].dtype != torch.float16
            ):
                continue
            batch, rows, heads = t.args[:3]
            tiles = batch * ((rows + 63) // 64) * heads
            ctas = sizes[i]
            if (
                not tiles
                or tiles > ctas
                or (groups == 1 and 2 * tiles > ctas and ctas % 2)
                or t.args[14] < 8
            ):
                continue
            key = storage_key(t.tensors[3]), tiles
            if key not in partitions:
                partials = reserve(tiles * (64 * 32 + 2 * 64) * 4)
                ready = reserve(tiles * 4)
                self.static.append((ready, torch.zeros_like(ready)))
                partitions[key] = pointer(partials), pointer(ready)
            records["p"][i, 5], records["p"][i, 8] = partitions[key]
            records["a"][i, 15] += tiles << 16
        tiles = records["a"][:, 15] >> 16
        active = np.minimum(sizes, (tiles + groups - 1) // groups)
        records["a"][:, 15] = (records["a"][:, 15] & 65535) | (active << 16)
        placed = sizes != info["sms"]
        records["a"][placed, 15] = (
            (records["a"][placed, 15] & 255)
            | ((starts[placed] & 255) << 8)
            | ((starts[placed] & 256) << 21)
            | (active[placed] << 16)
            | (1 << 30)
        )
        counts = (
            active[:, None]
            + COUNTER_SHARDS
            - 1
            - np.arange(COUNTER_SHARDS, dtype=np.int32)
        ) // COUNTER_SHARDS
        # Left half accumulates publications. The right half gives the fixed
        # number of producers per shard for one generation of this program.
        counters = np.concatenate((np.zeros_like(counts), counts), axis=1)
        self.static.append((self.pending, torch.from_numpy(counters).to(arena.device)))
        tagged = (records["p"][:, :9] >> np.uint64(63)).any(axis=1)
        records["a"].view(np.uint32)[tagged, 15] |= np.uint32(1 << 31)
        records["p"][:, 9] = 1
        self.timeline = None
        if os.getenv("VDCORES_PROFILE_ROWS") == "1":
            size = len(tasks) * info["sms"] * 3
            timeline = (
                reserve(size * 8).view(torch.int64).reshape(len(tasks), info["sms"], 3)
            )
            records["p"][:, 9] = (
                pointer(timeline)
                + np.arange(len(tasks), dtype=np.uint64) * info["sms"] * 24
            )
            self.timeline = torch.empty_like(timeline)
            self.outputs.append((self.timeline, timeline))
        if once and (not frontend or not 0 < once <= len(info["frontend"])):
            raise ValueError("once-only prefix exceeds the frontend")
        invariant = np.fromiter(
            (i < once or t.once for i, t in enumerate(tasks)), dtype=bool
        )
        self.instruction_placement = starts, active, invariant
        self.instruction_tiles = np.where([t.args[0] != 0 for t in tasks], tiles, 0)
        records["p"][invariant, 9] |= np.uint64(2)
        padded = np.zeros(sum(slots), dtype=RECORD)
        src = dst = 0
        for section, size in zip(sections, slots, strict=True):
            length = len(section)
            padded[dst : dst + length] = records[src : src + length]
            src += length
            dst += size
        cold_records = torch.from_numpy(padded.view("u1")).to(arena.device)
        self.static.append((records_dst, cold_records))

    def stage_static(self):
        for dst, src in self.static:
            dst.copy_(src)

    def stage(self):
        for dst, src in self.inputs:
            dst.copy_(src)

    def finish(self):
        for dst, src in self.outputs:
            dst.copy_(src)
        if self.fresh_outputs:
            return tuple(
                x.clone(memory_format=torch.contiguous_format)
                for x in self.fresh_outputs
            )
