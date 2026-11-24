"""Two processes, one VM launch, changing inputs and restart counts."""

import os
import subprocess
import sys
import tempfile
from multiprocessing.connection import Client
from pathlib import Path

import torch
from dae.resident import ResidentClient, RowBinding, receive, send, serve
from dae.row_tasks import RowTasks


def owner(path):
    serve(path, ["OP_TILED_LINEAR_TF32"], ["OP_MASKED_AXPY_F32"], 4 << 20, 8)


def check(path):
    # A disconnected readiness probe has never acquired the IPC workspace.
    with Client(path, family="AF_UNIX"):
        pass
    client = ResidentClient(path)
    assert client.info["pid"] != os.getpid()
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
    print(
        "One external grid completed eleven restarts, including changed shapes and prefix bypass.",
        flush=True,
    )
    return client.info["instance"]


if __name__ == "__main__":
    if len(sys.argv) == 2:
        owner(sys.argv[1])
    else:
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "worker.sock")
            proc = subprocess.Popen(
                [sys.executable, __file__, path], stdout=subprocess.PIPE, text=True
            )
            try:
                ready = proc.stdout.readline()
                assert ready.startswith("READY"), ready
                print(ready, end="", flush=True)
                instance = check(path)
                # The owner defers shutdown while a client holds its workspace.
                with Client(path, family="AF_UNIX") as conn:
                    send(conn, ["lease", instance])
                    assert receive(conn) == "acquired"
                    proc.terminate()
                    try:
                        proc.wait(timeout=0.1)
                    except subprocess.TimeoutExpired:
                        pass
                    else:
                        raise AssertionError("owner exited before the lease was returned")
                    send(conn, "cancel")
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                raise
            finally:
                tail, _ = proc.communicate(timeout=15)
                print(tail, end="")
            assert proc.returncode == 0 and "launches=1 executions=11" in tail
