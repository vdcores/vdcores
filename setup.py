from setuptools import setup, find_packages
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os

import torch
torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")

extra_link_args = [
    f"-Wl,-rpath,{torch_lib}",
]

this_dir = os.path.dirname(os.path.abspath(__file__))
generated_include_dir = os.path.join(this_dir, "build", "generated")
sources = [os.path.join(this_dir, "src", "torch_runtime.cu")]
arch = os.environ.get("DAE_CUDA_ARCH", "90a")
backend = os.environ.get("DAE_ROW_BACKEND", "mma" if arch == "120" else "wgmma")
if arch not in ("90a", "120"):
    raise ValueError("DAE_CUDA_ARCH must be 90a or 120")
if backend not in ("mma", "wgmma"):
    raise ValueError("DAE_ROW_BACKEND must be mma or wgmma")
if arch == "120" and backend != "mma":
    raise ValueError("SM120 requires the mma row backend")
object_dir = this_dir if (arch, backend) == ("90a", "wgmma") else os.path.join(this_dir, "build", f"{arch}-{backend}")
runtime_obj = os.path.join(object_dir, "runtime.o")
include_dirs = [
    os.path.join(this_dir, "include"),
    os.path.join(this_dir, "include", "dae"),
    generated_include_dir,
]

setup(
    name="dae",

    package_dir={"": "python"},
    packages=find_packages("python"),
    ext_modules=[
        CUDAExtension(
            name = "dae.runtime",

            sources=sources,   # your .cu file
            extra_objects=[runtime_obj],    # link your runtime.o
            include_dirs=include_dirs,
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20", "-DNDEBUG"],
                "nvcc": [
                    f"-gencode=arch=compute_{arch},code=sm_{arch}",
                    f"-DDAE_ROW_MMA={int(backend == 'mma')}",
                    f"-DDAE_SM120={int(arch == '120')}",
                    "-O3",
                    "-std=c++20",
                    "-DNDEBUG",
                    "-Xptxas=-v"
                ],
            },
            libraries=["cuda"],             # REQUIRED for cuTensorMap
            extra_link_args=extra_link_args,
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
