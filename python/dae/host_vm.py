"""Persistent host virtual cores for a resident frame ring."""

import threading
import time
from concurrent.futures import Future

import torch

from . import runtime
from .host_ring import FrameSignal as S

# Every core repeats its installed program for successive frame commands. The
# GPU epoch comes from the shared executor, which can serve several clients.
PROGRAMS = {
    "capture": (("wait", S.REQUEST), ("call", "capture"), ("signal", S.CAPTURED)),
    "publisher": (("wait", S.CAPTURED), ("call", "restart"), ("signal", S.ISSUED)),
    "controller": (
        ("wait", S.ISSUED),
        ("wait", "gpu_done"),
        ("call", "consume"),
        ("signal", S.CONSUMED),
        ("wait", S.CONSUMED),
    ),
}


class _Command:
    def __init__(self, lease, sequence, seed):
        self.lease, self.seed = lease, seed
        self.generation = (sequence - 1) % 2147483647 + 1
        self.signals = lease.client.ring.frame_signals[lease.slot]
        self.error = None
        self.result = None
        self.receipt = Future()
        self.receipt.set_running_or_notify_cancel()


class FrameCores:
    """One capture, publisher and controller core bound to an external GPU grid.

    Callbacks run in submission order per core. Each uses its core's current
    CUDA stream for asynchronous device work and borrows a slot until return.
    The returned Future completes after the consumer's device reads retire.
    """

    def __init__(self, client, capture, restart, consume):
        self.client = client
        self.handlers = {"capture": capture, "restart": restart, "consume": consume}
        self.commands = {}
        self.issued = 0
        self.closed = False
        self.admission = threading.Lock()
        self.available = threading.Condition()
        self.threads = []
        device = client.arena.device
        started = []
        try:
            for name, program in PROGRAMS.items():
                stream = torch.cuda.Stream(device=device)
                stream.wait_stream(torch.cuda.current_stream(device))
                ready = Future()
                thread = threading.Thread(
                    target=self._start_core,
                    args=(name, program, stream, ready),
                    name=f"vdcores-{name}",
                )
                thread.start()
                self.threads.append(thread)
                started.append(ready)
            for ready in started:
                ready.result()
        except BaseException:
            self.close()
            raise

    def submit(self, *, seed=None):
        """Claim a slot and send a capture instruction. Blocks only for admission."""
        self._check_caller()
        with self.admission:
            if self.closed:
                raise RuntimeError("frame cores are closed")
            lease = self.client.frame()
            try:
                sequence = self.issued + 1
                command = _Command(lease, sequence, seed)
                command.signals.zero_()
                with self.available:
                    runtime.ring_store(command.signals, S.REQUEST, command.generation)
                    self.commands[sequence] = command
                    self.issued = sequence
                    self.available.notify_all()
                return command.receipt
            except BaseException:
                lease.release_completed()
                raise

    def _check_caller(self):
        if threading.current_thread() in self.threads:
            raise RuntimeError(
                "frame callbacks cannot submit to or close their own cores"
            )

    def _start_core(self, name, program, stream, ready):
        try:
            with (
                torch.cuda.device(stream.device),
                torch.cuda.stream(stream),
                torch.no_grad(),
            ):
                ready.set_result(None)
                sequence = 1
                while True:
                    with self.available:
                        while sequence > self.issued and not self.closed:
                            self.available.wait()
                        if sequence > self.issued:
                            return
                        command = self.commands[sequence]
                    self._run(program, command, stream)
                    if name == "controller":
                        command.lease.release_completed()
                        with self.available:
                            del self.commands[sequence]
                        if command.error is None:
                            command.receipt.set_result(command.result)
                        else:
                            command.receipt.set_exception(command.error)
                    sequence += 1
        except BaseException as exc:
            if ready.done():
                raise
            ready.set_exception(exc)

    def _wait(self, command, operand):
        if operand == "gpu_done":
            epoch = command.lease.output_epoch
            if epoch is None:
                if command.error is None:
                    raise RuntimeError(
                        "resident restart returned without a completion epoch"
                    )
                return
            words, index = self.client.ring.frame_done[command.lease.slot], 0
        else:
            words, index, epoch = command.signals, operand, command.generation
        while runtime.ring_load(words, index) != epoch:
            if operand == "gpu_done" and not self.client.ring.owner.alive():
                raise RuntimeError("resident owner exited before frame completion")
            time.sleep(0.000025)

    def _run(self, program, command, stream):
        for opcode, operand in program:
            try:
                if opcode == "wait":
                    self._wait(command, operand)
                elif opcode == "signal":
                    if operand == S.ISSUED:
                        # Only the epoch is handed off here. The controller's
                        # next instruction acquires actual device completion.
                        runtime.ring_store(command.signals, operand, command.generation)
                    else:
                        runtime.publish_on_stream(
                            command.signals,
                            operand,
                            command.generation,
                            stream.cuda_stream,
                        )
                elif opcode == "call":
                    if command.error is None:
                        value = self.handlers[operand](command.lease, command.seed)
                        if operand == "consume":
                            command.result = value
                else:
                    raise ValueError(f"unknown host virtual-core opcode {opcode}")
            except BaseException as exc:  # noqa: BLE001 -- deliver callback failures on the receipt
                # A callback can fail after enqueueing work. Drain that work
                # before propagating the failed frame through its remaining gates.
                if command.error is None:
                    command.error = exc
                try:
                    stream.synchronize()
                except RuntimeError as drain_error:
                    command.error.add_note(f"CUDA core drain failed: {drain_error}")
                if opcode == "signal":
                    runtime.ring_store(command.signals, operand, command.generation)

    def close(self):
        """Stop admission, drain every accepted command and join the host cores."""
        self._check_caller()
        with self.admission, self.available:
            self.closed = True
            self.available.notify_all()
        for thread in self.threads:
            thread.join()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
