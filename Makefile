# Makefile for DAE kernel (multi-file build)

# CUDA compiler
NVCC = nvcc
PYTHON ?= python

# The portable UMA build uses warp-level mma.sync on Hopper and SM120.
DAE_CUDA_ARCH ?= 90a
DAE_ROW_BACKEND ?= $(if $(filter 120,$(DAE_CUDA_ARCH)),mma,wgmma)
ifeq ($(filter 90a 120,$(DAE_CUDA_ARCH)),)
$(error DAE_CUDA_ARCH must be 90a or 120)
endif
ifeq ($(filter mma wgmma,$(DAE_ROW_BACKEND)),)
$(error DAE_ROW_BACKEND must be mma or wgmma)
endif
ifeq ($(DAE_CUDA_ARCH),120)
ifneq ($(DAE_ROW_BACKEND),mma)
$(error SM120 requires DAE_ROW_BACKEND=mma)
endif
endif
ifeq ($(DAE_ROW_BACKEND),mma)
DAE_COMPUTE_OPS_FILE ?= app/python/uma/compute_ops.txt
endif
export DAE_CUDA_ARCH DAE_ROW_BACKEND
CUDA_ARCH = -gencode arch=compute_$(DAE_CUDA_ARCH),code=sm_$(DAE_CUDA_ARCH)
ROW_FLAGS = -DDAE_ROW_MMA=$(if $(filter mma,$(DAE_ROW_BACKEND)),1,0) -DDAE_SM120=$(if $(filter 120,$(DAE_CUDA_ARCH)),1,0)

GENERATED_INCLUDE_DIR := build/generated
SELECTED_COMPUTE_OPS := $(GENERATED_INCLUDE_DIR)/dae/selected_compute_ops.inc
COMPUTE_OPCODE_ORDER := $(GENERATED_INCLUDE_DIR)/dae/compute_opcode_order.inc
DYNAMIC_COMPUTE_HANDLERS := $(GENERATED_INCLUDE_DIR)/dae/dynamic_compute_handlers.inc
COMPUTE_OP_GENERATED_STAMP := $(GENERATED_INCLUDE_DIR)/dae/compute_ops.generated.stamp
COMPUTE_DISPATCH := include/dae/compute_dispatch.cuh
OPCODE_REGISTRY := include/dae/opcode.cuh.inc
COMPUTE_OP_GENERATOR := tools/generate_selected_compute_ops.py

# Compiler flags
# NVCC_FLAGS = -DNDEBUG -O3 -std=c++20 $(if $(profile),-DDAE_PROFILE) # --ptxas-options=--verbose

# Linker flags (add CUDA driver library for TMA support)
LDFLAGS = -lcuda -lcublas

NVCC_FLAGS = -O3 -Iinclude/dae -Iinclude -I$(GENERATED_INCLUDE_DIR) -std=c++20 -Xptxas=-v -use_fast_math
NVCC_FLAGS += -lineinfo $(ROW_FLAGS)

# Directories
ifeq ($(debug),)
	NVCC_FLAGS += -DNDEBUG
else
	NVCC_FLAGS += -DDAE_DEBUG_PRINT=$(debug)
endif

TARGETS := $(if $(filter 90a-wgmma,$(DAE_CUDA_ARCH)-$(DAE_ROW_BACKEND)),runtime.o,build/$(DAE_CUDA_ARCH)-$(DAE_ROW_BACKEND)/runtime.o)

# Target executable
CUFILES := $(wildcard app/*.cu)
APPS := $(patsubst app/%.cu,%,$(CUFILES))

# Source files
SOURCES = main.cu 

# Header files (for dependency tracking)
HEADERS = $(wildcard include/dae/*.cuh) $(wildcard include/task/*.cuh) $(wildcard include/dae/pipeline/*.cuh)

# for make <target> run
BIN ?= $(firstword $(filter-out run,$(MAKECMDGOALS)))

# Default target
all: pyext

# Clean build artifacts
clean:
	rm -rf $(APPS) $(TARGETS) build/generated

# Build the executable, this is wildcard rule for multiple targets
%: app/%.cu $(TARGETS) $(HEADERS)
	$(NVCC) $(CUDA_ARCH) $(NVCC_FLAGS) -o $@ $< $(TARGETS) $(LDFLAGS)

$(COMPUTE_OP_GENERATED_STAMP): FORCE $(COMPUTE_OP_GENERATOR) $(COMPUTE_DISPATCH) $(OPCODE_REGISTRY)
	@mkdir -p $(dir $@)
	@set -e; \
	if [ -n "$(strip $(DAE_COMPUTE_OPS))" ]; then export DAE_COMPUTE_OPS='$(DAE_COMPUTE_OPS)'; fi; \
	if [ -n "$(strip $(DAE_COMPUTE_OPS_FILE))" ]; then export DAE_COMPUTE_OPS_FILE='$(DAE_COMPUTE_OPS_FILE)'; fi; \
	$(PYTHON) $(COMPUTE_OP_GENERATOR) --dispatch $(COMPUTE_DISPATCH) --opcode-registry $(OPCODE_REGISTRY) --output $(SELECTED_COMPUTE_OPS) --opcode-output $(COMPUTE_OPCODE_ORDER) --dynamic-handlers-output $(DYNAMIC_COMPUTE_HANDLERS); \
	touch $@

$(SELECTED_COMPUTE_OPS) $(COMPUTE_OPCODE_ORDER) $(DYNAMIC_COMPUTE_HANDLERS): $(COMPUTE_OP_GENERATED_STAMP)

$(TARGETS): src/runtime.cu $(SELECTED_COMPUTE_OPS) $(COMPUTE_OPCODE_ORDER) $(DYNAMIC_COMPUTE_HANDLERS) $(HEADERS)
	@mkdir -p $(@D)
	$(NVCC) $(CUDA_ARCH) $(NVCC_FLAGS) -Xcompiler -fPIC -c -o $@ $<

%: $(SELECTED_COMPUTE_OPS) $(COMPUTE_OPCODE_ORDER) $(DYNAMIC_COMPUTE_HANDLERS)

run: $(BIN)
	./$<

pyext: $(SELECTED_COMPUTE_OPS) $(COMPUTE_OPCODE_ORDER) $(DYNAMIC_COMPUTE_HANDLERS) $(TARGETS)
	pip install -e . --no-build-isolation

FORCE:

.PHONY: all clean run FORCE
