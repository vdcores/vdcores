"""Host-side ring endpoints for submitting work to the resident GPU virtual cores."""

import ctypes
import json
import mmap
import os
import select
import struct
import tempfile
import time
from enum import IntEnum

import numpy as np
import torch

from . import runtime

# Each leased frame has one operand instruction packet. A separate atomic
# lease serializes the single resident scratch workspace across publishers.
CAPACITY = 8
SLOT_WORDS = 512
STOPPING = CAPACITY * SLOT_WORDS
COMPLETED = STOPPING + 2  # aligned uint64, written while holding EXECUTOR
BINDING = STOPPING + 4  # 128-bit identity of the staged program
FRAME_OWNERS = STOPPING + 8
FRAME_READY = FRAME_OWNERS + CAPACITY
MAILBOX = STOPPING + 32
EXECUTOR = MAILBOX + 9
HEADER = 65536
MAGIC = b"VDCRING5"


class FrameSignal(IntEnum):
    REQUEST = 0
    CAPTURED = 1
    ISSUED = 2
    CONSUMED = 3


class Peer:
    """Use a pidfd so PID reuse cannot impersonate the process that opened the ring."""

    def __init__(self, pid):
        if hasattr(os, "pidfd_open"):
            self.fd = os.pidfd_open(pid)
        else:
            # Some Conda builds target a glibc older than the host kernel.
            libc = ctypes.CDLL(None, use_errno=True)
            self.fd = libc.pidfd_open(pid, 0)
            if self.fd < 0:
                error = ctypes.get_errno()
                raise OSError(error, os.strerror(error))

    def alive(self):
        # Capture, admission and the GPU waiter may check this pidfd concurrently.
        # CPython rejects simultaneous poll() calls on a single poll object.
        poll = select.poll()
        poll.register(self.fd, select.POLLIN)
        return not poll.poll(0)

    def close(self):
        os.close(self.fd)


class HostRing:
    def __init__(self, file, sms):
        self.buffer = mmap.mmap(file.fileno(), 0)
        storage = torch.frombuffer(self.buffer, dtype=torch.uint8, offset=HEADER)
        self.storage = runtime.register_control(storage)
        control = self.storage.view(torch.int32)
        self.words = control[: EXECUTOR + 1]
        self.fields = self.words.numpy()
        self.binding = self.fields[BINDING : BINDING + 4].view(np.uint8)
        self.completed = self.fields[COMPLETED : COMPLETED + 2].view(np.uint64)
        self.command = control[MAILBOX : MAILBOX + 10]
        self.mailbox = self.command[:5]
        event_offset = (self.command.numel() + MAILBOX + 15) // 16 * 64
        self.events = self.storage[event_offset:].view(torch.int64)
        self.events = self.events[: sms * runtime.config.num_profile_events].view(
            sms, -1
        )
        self.packets = [
            self.words[slot * SLOT_WORDS : (slot + 1) * SLOT_WORDS].view(torch.uint8)
            for slot in range(CAPACITY)
        ]
        self.frame_done = [
            packet.view(torch.int32)[
                runtime.resident_packet_done_word : runtime.resident_packet_done_word
                + 1
            ]
            for packet in self.packets
        ]
        # The native operand ABI occupies the front of each fixed-size packet.
        # Reserve its tail for host virtual cores sharing the same slot lease.
        signal_start = SLOT_WORDS - len(FrameSignal)
        if runtime.resident_operand_bytes > 4 * signal_start:
            raise ValueError("resident operand packet exceeds the host slot")
        self.frame_signals = [
            packet.view(torch.int32)[signal_start:] for packet in self.packets
        ]

    @classmethod
    def create(cls, sms):
        with tempfile.NamedTemporaryFile(
            prefix="vdcores-", dir="/dev/shm", delete=False
        ) as file:
            try:
                size = (
                    HEADER
                    + 4 * (MAILBOX + 10)
                    + 64
                    + 8 * sms * runtime.config.num_profile_events
                )
                file.truncate(
                    (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
                )
                ring = cls(file, sms)
            except BaseException:
                os.unlink(file.name)
                raise
        ring.temporary = file.name
        ring.mailbox.fill_(-1)
        ring.mailbox[0] = 0
        return ring

    def publish(self, path, metadata):
        data = json.dumps(metadata, separators=(",", ":")).encode()
        if len(data) > HEADER - 16:
            raise ValueError("resident image metadata exceeds the discovery header")
        self.buffer[:16] = struct.pack("<8sQ", MAGIC, len(data))
        self.buffer[16 : 16 + len(data)] = data
        # An existing owner's endpoint must survive a competing startup.
        os.symlink(self.temporary, path)

    @classmethod
    def attach(cls, path):
        with open(path, "r+b") as file:
            magic, size = struct.unpack("<8sQ", file.read(16))
            if magic != MAGIC or size > HEADER - 16:
                raise ValueError("invalid resident host-ring header")
            info = json.loads(file.read(size))
            device = torch.cuda.current_device()
            if str(torch.cuda.get_device_properties(device).uuid) != info["device"]:
                raise ValueError(
                    "client and resident owner must use the same physical GPU"
                )
            ring = cls(file, info["sms"])
        ring.owner = Peer(info["pid"])
        return ring, info

    def acquire_execution(self):
        """Reserve shared scratch until the grid publishes completion or the staging stream retires."""
        while True:
            if runtime.ring_load(self.words, STOPPING) or not self.owner.alive():
                raise RuntimeError("resident owner is stopping")
            if runtime.ring_claim(self.words, EXECUTOR, 0, os.getpid()):
                if runtime.ring_load(self.words, STOPPING):
                    self.release_execution()
                    raise RuntimeError("resident owner is stopping")
                return
            time.sleep(0.000025)

    def release_execution(self, stream=None):
        if stream is None:
            runtime.ring_store(self.words, EXECUTOR, 0)
        else:
            runtime.publish_on_stream(self.words, EXECUTOR, 0, stream.cuda_stream)

    def reap_frames(self):
        for slot in range(CAPACITY):
            holder = runtime.ring_load(self.words, FRAME_OWNERS + slot)
            if holder and not process_alive(holder):
                runtime.ring_claim(self.words, FRAME_OWNERS + slot, holder, 0)


def process_alive(pid):
    try:
        peer = Peer(pid)
    except ProcessLookupError:
        return False
    try:
        return peer.alive()
    finally:
        peer.close()
