"""Check the workstation UMA instruction image and linked cubin without a GPU."""

import re
import subprocess
from types import SimpleNamespace

import torch

from dae import runtime
from dae.resident import frontend_segments
from dae.row_tasks import RECORD
from app.python.uma import worker
from app.python.uma.vision import place_perception


def main():
    config = runtime.config
    assert config.row_sm120 and config.row_mma, "build with DAE_CUDA_ARCH=120"
    prefix, body = worker.instruction_image(6)
    frontend = (
        worker.TEXT_IMAGE + worker.RAW_IMAGE + ["OP_FLOW_NOISE", "OP_FLOW_INPUTS"] * 2
        + worker.perception_image() + worker.MASK_OPS * 4
    )
    folded = frontend_segments(frontend, config.row_descriptor_group)
    assert [op for ops, count in folded for _ in range(count) for op in ops] == frontend
    suffix = [worker.OUTPUT_OP] * 2
    assert set(frontend + prefix + body + suffix) <= set(runtime.supported_compute_ops)
    front_count = sum(len(ops) + int(count > 1) for ops, count in folded)
    # Branch over prefix, counted solve, suffix branch, then terminate.
    image_words = front_count + len(prefix) + len(body) + len(suffix) + 4
    assert image_words <= config.max_insts
    assert config.row_descriptor_slots == 1
    assert config.row_descriptor_group * RECORD.itemsize <= 4096
    assert config.physical_slots == 11 and config.physical_slots < config.num_slots
    assert config.physical_slots * config.slot_size + 1023 <= config.row_single_shared_bytes

    sms = 188
    tasks = [SimpleNamespace(), SimpleNamespace()]
    place_perception(tasks, 1, sms, True, 2, 1)
    camera, geometry = (set(range(sms)[task.cta_slice]) for task in tasks)
    assert len(camera) + len(geometry) == sms and camera.isdisjoint(geometry)
    assert (len(camera), len(geometry)) == (142, 46)
    print(f"{image_words} compute words, {sms} blocks, {len(camera)} camera / {len(geometry)} geometry")

    resources = subprocess.check_output(["cuobjdump", "--dump-resource-usage", runtime.__file__], text=True)
    assert "arch = sm_120" in resources
    for name in ("dae2_resident_rows", "dae2"):
        symbol = rf"_ZL?{len(name)}{name}P\S+"
        found = re.search(rf" Function ({symbol}):\s*REG:\d+ STACK:\d+ SHARED:(\d+)", resources)
        assert found, name
        static = int(found.group(2))
        dynamic = config.row_single_shared_bytes
        assert dynamic + static <= 99 * 1024, (name, static, dynamic)
        # Dynamic memory alone prevents a second block in an SM's 100 KiB.
        assert 2 * dynamic > 100 * 1024
        print(f"{name}: {static} static + {dynamic} dynamic = {static + dynamic} bytes")
    sass = subprocess.check_output(["cuobjdump", "--dump-sass", runtime.__file__], text=True)
    assert re.search(r"\bHMMA\.", sass) and not re.search(r"\bHGMMA\.", sass)
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
