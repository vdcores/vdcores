"""Two processes, one VM launch, changing inputs and restart counts."""

import os
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Event, Timer

import torch
from dae import host_ring, runtime
from dae.resident import ResidentClient, RowBinding, serve
from dae.row_tasks import NarrowRows, RowTasks, pack_scaled_weight, scaled_tile_width


def owner(path, groups=1, memory_warps=4):
    add = "OP_MASKED_AXPY_F32"
    serve(
        path,
        ["OP_TILED_LINEAR_TF32"],
        [add],
        4 << 20,
        frontend=[add] * 2,
        suffix=[add] * 3,
        compute_groups=groups,
        memory_warps=memory_warps,
    )


def check_scaled_projection(client):
    # The last 128 channels are the only nonzero weights. A partial K reduction
    # cannot pass this case, even at the normal mixed-precision tolerance.
    rows, width = 35, 384
    x = torch.randn(1, rows, width, device="cuda") * 0.2
    stage = torch.empty_like(x)
    half = stage.view(torch.float16).flatten()
    padded = torch.nn.functional.pad((x * 512).half(), (0, 0, 0, 64 - rows))
    ix = torch.arange(4096, device=x.device)
    blocks = padded.view(64, 6, 64).transpose(0, 1).reshape(6, 4096)
    half[: 64 * width].copy_(blocks[:, ix ^ ((ix >> 3) & 56)].flatten())
    y = torch.empty_like(x)
    zeros = torch.zeros_like(x)
    for qkv in (False, True):
        n = 3 * width if qkv else width
        w = torch.randn(n, width, device=x.device) * 0.02
        w[:, :256] = 0
        bias = torch.zeros(n, device=x.device)
        t = NarrowRows()
        if qkv:
            size = 36 * 2048
            backing = torch.full(
                (2 * size,), 37.0, device=x.device, dtype=torch.float16
            )
            out = backing[:size].view(1, 36, 1, 2048)
            t.linear(stage, w, bias, out, swizzle_v=True)
        else:
            out = y
            gates = torch.ones(n, device=x.device)
            t.linear(
                stage,
                w,
                bias,
                y,
                residual=(
                    zeros,
                    torch.ones(1, rows, device=x.device, dtype=torch.bool),
                    gates,
                    gates,
                ),
            )
        tile = scaled_tile_width(1, qkv, False)
        t.weights = {(w, tile): pack_scaled_weight(w, tile)}
        t.narrow_linear()
        t.combine(zeros, zeros, zeros)
        binding = RowBinding(client, t.tasks, 1, 1, [zeros, out], [out])
        client.execute(binding, binding.stage, binding.finish)
        if qkv:
            assert torch.all(backing[size:] == 37), (
                "packed QKV wrote beyond its FP16 allocation"
            )
        else:
            torch.testing.assert_close(out, x @ w.T, rtol=0.002, atol=0.00015)


def check_sections(client):
    x = torch.randn(1, 31, 16, device="cuda")
    w = 2 * torch.eye(16, device=x.device)
    for bits in range(8):
        frontend, cache, suffix = (bool(bits & flag) for flag in (1, 2, 4))
        y = x.clone()
        tasks = RowTasks()
        if frontend:
            for _ in range(2):
                tasks.combine(y, x, y)
        if cache:
            tmp = torch.empty_like(y)
            tasks.linear(y, w, None, tmp)
            state = tmp
        else:
            state = y
        steps = 1 + bits % 3
        for _ in range(steps + 3 * suffix):
            tasks.combine(state, x, state)
        binding = RowBinding(
            client,
            tasks.tasks,
            int(cache),
            steps,
            [y],
            [state],
            frontend=frontend,
            suffix=suffix,
        )
        client.execute(binding, binding.stage, binding.finish)
        factor = (1 + 2 * frontend) * (2 if cache else 1) + steps + 3 * suffix
        torch.testing.assert_close(state, x * factor, atol=0.015, rtol=0.001)


def check_once(client):
    def new_binding():
        x = torch.arange(64, dtype=torch.float32, device="cuda").reshape(1, 1, -1)
        encoded, y = torch.empty_like(x), torch.empty_like(x)
        tasks = RowTasks()
        tasks.combine(None, x, encoded)
        tasks.combine(None, encoded, y)
        tasks.combine(y, x, y)
        return (
            RowBinding(client, tasks.tasks, 0, 1, [], [y], frontend=True, once=1),
            x,
            y,
        )

    a, b = new_binding(), new_binding()
    for binding, offset, expected in [(a, 0, 0), (a, 2, 2), (b, 1, 2), (a, 3, 10)]:
        program, x, y = binding
        x.add_(offset)
        client.execute(program, program.stage, program.finish)
        torch.testing.assert_close(
            y,
            2 * torch.arange(64, device=x.device).view_as(y) + expected,
            atol=0,
            rtol=0,
            check_dtype=False,
        )


def check_frame_backpressure(client):
    with ExitStack() as frames:
        held = [frames.enter_context(client.frame()) for _ in range(host_ring.CAPACITY)]
        started = Event()

        def acquire():
            started.set()
            return client.frame()

        with ThreadPoolExecutor(max_workers=1) as pool:
            waiting = pool.submit(acquire)
            try:
                assert started.wait(timeout=5)
                assert not waiting.done()
            finally:
                held[3].release()
            with waiting.result(timeout=5) as reused:
                assert reused.slot == held[3].slot


def check_direct_operands(client):
    producer = torch.cuda.Stream()
    stream = torch.cuda.Stream()
    consumer = torch.cuda.Stream()
    sensor_ready = torch.zeros(1, dtype=torch.int32, pin_memory=True)
    controller_ready = torch.zeros(1, dtype=torch.int32, pin_memory=True)
    with torch.cuda.stream(stream):
        x = torch.empty(1, 1, 64, device="cuda")
        y = torch.empty_like(x)
        tasks = RowTasks()
        tasks.combine(None, x, y)
        program = RowBinding(
            client,
            tasks.tasks,
            0,
            1,
            [],
            [y],
            external=[x],
            fresh_outputs=True,
            direct=True,
        )
        assert not program.inputs and not program.outputs
        # The owner CPU can sleep through a cold bind and repeated ring wraps.
        # Only the producer and the resident GPU participate in the handoff.
        os.kill(client.info["pid"], signal.SIGSTOP)
        try:
            for i in range(12):
                with client.frame(consumer_stream=consumer) as frame:
                    source = frame.empty(x.shape, x.dtype)
                    output = frame.empty(y.shape, y.dtype)
                    with torch.cuda.stream(producer):
                        if i == 1:
                            runtime.wait_on_stream(
                                sensor_ready, 0, 1, producer.cuda_stream
                            )
                        source.fill_(i + 1)
                        frame.publish(producer)
                    if i == 1:
                        watchdog = Timer(
                            3, runtime.ring_store, args=(sensor_ready, 0, 1)
                        )
                        watchdog.start()
                    try:
                        client.execute(
                            program,
                            program.stage,
                            program.finish,
                            (source, output),
                            frame,
                            ready=True,
                        )
                        if i == 1:
                            assert runtime.ring_load(sensor_ready, 0) == 0, (
                                "host waited for input"
                            )
                    finally:
                        if i == 1:
                            runtime.ring_store(sensor_ready, 0, 1)
                            watchdog.cancel()
                    with torch.cuda.stream(consumer):
                        assert torch.all(output == float(i + 1))
            # Leave a reader queued behind a closed gate. A second frame must
            # finish on the same workspace before that reader is released.
            with (
                client.frame(consumer_stream=consumer) as first,
                client.frame(consumer_stream=stream) as second,
            ):
                runtime.wait_on_stream(controller_ready, 0, 1, consumer.cuda_stream)
                watchdog = Timer(3, runtime.ring_store, args=(controller_ready, 0, 1))
                watchdog.start()
                try:
                    outputs = []
                    for value, frame in ((17, first), (23, second)):
                        source, output = frame.empty(x.shape), frame.empty(y.shape)
                        source.fill_(value)
                        client.execute(
                            program,
                            program.stage,
                            program.finish,
                            (source, output),
                            frame,
                            ready=True,
                        )
                        outputs.append(output)
                    assert torch.all(outputs[1] == 23)
                    assert runtime.ring_load(controller_ready, 0) == 0, (
                        "a reader held the GPU workspace"
                    )
                finally:
                    runtime.ring_store(controller_ready, 0, 1)
                    watchdog.cancel()
                with torch.cuda.stream(consumer):
                    assert torch.all(outputs[0] == 17)
        finally:
            os.kill(client.info["pid"], signal.SIGCONT)


def check_concurrent(path):
    # Each producer uses a distinct stream and changes its input every trip.
    # Both publishers contend for the same GPU workspace.
    def run(base):
        client = ResidentClient(path)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            x = torch.zeros(1, 1, 64, device="cuda")
            y = torch.empty_like(x)
            tasks = RowTasks()
            tasks.combine(None, x, y)
            program = RowBinding(client, tasks.tasks, 0, 1, [], [y])
            epochs = []
            for i in range(12):
                x.fill_(base + i)
                _, stats = client.execute(program, program.stage, program.finish)
                assert y[0, 0, 0].item() == base + i
                epochs.append(stats["epoch"])
            return epochs

    with ThreadPoolExecutor(max_workers=2) as pool:
        epochs = [epoch for group in pool.map(run, (10, 40)) for epoch in group]
    assert sorted(epochs) == list(range(30, 54))


def check(path):
    client = ResidentClient(path)
    assert client.info["pid"] != os.getpid()
    assert (
        client.info["sms"]
        == torch.cuda.get_device_properties(client.arena.device).multi_processor_count
    )
    for epoch in range(1, 12):
        n = 64 + epoch
        x = torch.randn(1, n, 64, device="cuda")
        w = torch.randn(64, 64, device="cuda")
        y = torch.zeros_like(x)
        tasks = RowTasks()
        cached = epoch % 2
        if cached:
            tasks.linear(x, w, None, y)
        steps = 1 + epoch % 4
        for _ in range(steps):
            tasks.combine(y, x, y)
        binding = RowBinding(client, tasks.tasks, cached, steps, [y], [y])
        _, status = client.execute(binding, binding.stage, binding.finish)
        assert status["epoch"] == epoch
        expected = x @ w.T if cached else torch.zeros_like(x)
        torch.testing.assert_close(y, expected + steps * x, atol=0.022, rtol=0.003)

    def projection(weight):
        x = torch.randn(1, 64, 64, device="cuda")
        y = torch.empty_like(x)
        tasks = RowTasks()
        tasks.linear(x, weight, None, y)
        tasks.combine(y, x, y)
        binding = RowBinding(client, tasks.tasks, 1, 1, [], [y], [weight])
        return binding, x, weight, y

    a, b = (projection(torch.randn(64, 64, device="cuda")) for _ in range(2))
    for epoch, state in enumerate((a, a, b, a), 12):
        binding, x, weight, y = state
        x.normal_()
        _, status = client.execute(binding, binding.stage, binding.finish)
        assert status["epoch"] == epoch
        torch.testing.assert_close(y, x @ weight.T + x, atol=0.022, rtol=0.003)
    check_scaled_projection(client)
    check_sections(client)
    check_once(client)
    print(
        "One external grid completed 29 restarts, including shape changes, prefix bypass and alternating bindings.",
        flush=True,
    )
    return client, a[0]


def check_grid(groups, memory_warps):
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "worker.sock")
        proc = subprocess.Popen(
            [sys.executable, __file__, path, str(groups), str(memory_warps)],
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            ready = proc.stdout.readline()
            assert ready.startswith("READY"), ready
            print(ready, end="", flush=True)
            client, _ = check(path)
            assert client.info["compute_groups"] == groups
            assert client.info["memory_warps"] == memory_warps
            check_concurrent(path)
            check_frame_backpressure(client)
            check_direct_operands(client)
            # A claimed workspace remains valid while the owner drains on termination.
            client.ring.acquire_execution()
            proc.terminate()
            try:
                proc.wait(timeout=0.1)
            except subprocess.TimeoutExpired:
                pass
            else:
                raise AssertionError("owner exited with an active publisher")
            client.ring.release_execution()
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise
        finally:
            tail, _ = proc.communicate(timeout=15)
            print(tail, end="")
        assert proc.returncode == 0 and "launches=1 executions=67" in tail


if __name__ == "__main__":
    if len(sys.argv) > 1:
        owner(sys.argv[1], *(int(arg) for arg in sys.argv[2:]))
    else:
        shapes = ((1, 4),) if runtime.config.row_sm120 else ((1, 4), (2, 4), (2, 1))
        for groups, memory_warps in shapes:
            check_grid(groups, memory_warps)
