CXX       ?= g++
PYTHON    ?= python3
CXXFLAGS  ?= -O3 -std=c++17

# Auto-detect CUDA headers and libraries (standard CUDA Toolkit OR nvidia-cu13 wheel)
CUDA_HOME ?= $(shell \
  if [ -f /usr/local/cuda/include/cuda_runtime.h ]; then echo /usr/local/cuda; \
  elif [ -f /usr/local/cuda-13.0/include/cuda_runtime.h ]; then echo /usr/local/cuda-13.0; \
  elif [ -f /workspace/flare-test/src/.venv/lib/python3.12/site-packages/nvidia/cu13/include/cuda_runtime.h ]; then echo /workspace/flare-test/src/.venv/lib/python3.12/site-packages/nvidia/cu13; \
  else ls -d /usr/local/lib/python*/dist-packages/nvidia/cu* 2>/dev/null | head -n 1; fi)

CUDA_INC  ?= $(CUDA_HOME)/include
CUDA_CRT_INC := $(shell \
  if [ -f "$(CUDA_INC)/crt/host_config.h" ]; then echo ""; \
  else d=$$(ls -d /usr/local/lib/python*/dist-packages/triton/backends/nvidia/include /usr/local/lib/python*/dist-packages/nvidia/cuda_nvcc/include 2>/dev/null | head -n 1); \
       [ -n "$$d" ] && echo "-I$$d"; fi)
CUDA_LIB  ?= $(shell if [ -d "$(CUDA_HOME)/lib64" ]; then echo "$(CUDA_HOME)/lib64"; else echo "$(CUDA_HOME)/lib"; fi)
CUDART    ?= $(shell \
  if [ -f "$(CUDA_LIB)/libcudart.so" ]; then echo "-lcudart"; \
  elif [ -f "$(CUDA_LIB)/libcudart.so.13" ]; then echo "$(CUDA_LIB)/libcudart.so.13"; \
  else echo "-lcudart"; fi)

LDFLAGS   := -L$(CUDA_LIB) -Wl,-rpath,$(CUDA_LIB) $(CUDART) -lcuda -lpthread -ldl

DIST      := dist
BUILD     := build

SOLVER_SRCS := solver/RCKangaroo.cpp solver/GpuKang.cpp solver/Ec.cpp solver/utils.cpp \
               solver/CallCubin.cpp solver/RCGpuCore_driver.cpp
BENCH_COMMON := solver/Ec.cpp solver/utils.cpp solver/CallCubin.cpp solver/RCGpuCore_driver.cpp

DROPIN_CUBIN     := $(DIST)/kernel_sm120_stage10_5090.cubin
CORE_CUBIN       := $(DIST)/core_trackB_sm120.cubin
FS5090_CUBINS    := $(DIST)/ka5090_fast.cubin $(DIST)/inv_s6_w47_mw2k.cubin $(DIST)/kb_gs24_164.cubin $(CORE_CUBIN)
PRO6000_CUBINS   := $(DIST)/champion_ka_gs28_sm120.cubin $(DIST)/champion_inv_w8k2_sm120.cubin \
                    $(DIST)/champion_kb_turbo_gs28_sm120.cubin $(CORE_CUBIN)

.PHONY: all dropin fullstack-5090 trackb-pro6000 bench verify verify-strict clean

all: dropin fullstack-5090 trackb-pro6000 bench

$(DIST) $(BUILD):
	@mkdir -p $@

# ---- Track A: 100% Drop-in for stock ./rckangaroo v4.0 (BS=256, GS=24, inv=7, 0 OPEX) ----
dropin: $(DROPIN_CUBIN)

$(DROPIN_CUBIN): gen/gen_stage10_5090.py gen/twostream_blocks.py gen/fused_blocks.py gen/opt_inv.py sass/kernelB_base.sass | $(DIST)
	$(PYTHON) gen/gen_stage10_5090.py $@

# ---- Auxiliary CUDA core (KernelGen & KernelC) ----
$(CORE_CUBIN): gen/build_core.py solver/RCGpuUtils.h | $(DIST)
	$(PYTHON) gen/build_core.py $@

# ---- RTX 5090 Full-Stack 2-Stream + Double-Buffered Async Live Solver ----
fullstack-5090: $(FS5090_CUBINS) $(BUILD)/rckangaroo_5090_full

$(DIST)/ka5090_fast.cubin: gen/gen_ka_5090.py gen/twostream_blocks.py gen/fused_blocks.py gen/opt_inv.py | $(DIST)
	$(PYTHON) gen/gen_ka_5090.py --gs 24 --max_warps 2048 --fast_loop -o $@

$(DIST)/inv_s6_w47_mw2k.cubin: gen/gen_inv_5090.py gen/twostream_blocks.py gen/fused_blocks.py gen/opt_inv.py | $(DIST)
	$(PYTHON) gen/gen_inv_5090.py 6 47 2048 $@ 0 255

# kb_ctas=0 -> uses UR28 (BlockCnt): exact 164 CTAs on RTX 5090 and portable to any SM120 SM count
$(DIST)/kb_gs24_164.cubin: gen/gen_kb_turbo.py sass/kernelB_base.sass | $(DIST)
	$(PYTHON) gen/gen_kb_turbo.py 24 $@ 0 1

$(BUILD)/rckangaroo_5090_full: $(SOLVER_SRCS) solver/defs.h solver/GpuKang.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -Isolver -I$(CUDA_INC) $(CUDA_CRT_INC) $(SOLVER_SRCS) -o $@ $(LDFLAGS)

# ---- Track B v2: RTX PRO 6000 Iso-Clock Champion (GS=28, inv=4, 376-CTA KernelB_turbo) ----
trackb-pro6000: $(PRO6000_CUBINS)

$(DIST)/champion_ka_gs28_sm120.cubin: gen/gen_pro6000_ka.py gen/twostream_blocks.py gen/fused_blocks.py gen/opt_inv.py | $(DIST)
	$(PYTHON) gen/gen_pro6000_ka.py 28 0 $@ 0

$(DIST)/champion_inv_w8k2_sm120.cubin: gen/gen_pro6000_inv.py gen/twostream_blocks.py gen/fused_blocks.py gen/opt_inv.py | $(DIST)
	$(PYTHON) gen/gen_pro6000_inv.py 8 4096 2 $@ 8

$(DIST)/champion_kb_turbo_gs28_sm120.cubin: gen/gen_kb_turbo.py sass/kernelB_base.sass | $(DIST)
	$(PYTHON) gen/gen_kb_turbo.py 28 $@ 376 1

# ---- Verification & Benchmark Harnesses ----
bench: $(BUILD)/bench_ab $(BUILD)/bench_fullstack

$(BUILD)/bench_ab: bench/bench_ab.cpp bench/nvml_telemetry.h $(BENCH_COMMON) $(CORE_CUBIN) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Isolver -I$(CUDA_INC) $(CUDA_CRT_INC) bench/bench_ab.cpp $(BENCH_COMMON) -o $@ $(LDFLAGS)

$(BUILD)/bench_fullstack: bench/bench_fullstack.cpp bench/nvml_telemetry.h solver/Ec.cpp solver/utils.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -Isolver -I$(CUDA_INC) $(CUDA_CRT_INC) bench/bench_fullstack.cpp solver/Ec.cpp solver/utils.cpp -o $@ $(LDFLAGS)

# ---- Five-Gate Silicon Verification (set CUDA_VISIBLE_DEVICES to your SM120 GPU) ----
verify: all
	@echo "=== Gate 2: Adversarial w=1 arithmetic verification (256/256 EXACT) ==="
	$(PYTHON) gen/twostream_blocks.py
	@echo "=== Gate 3a: Drop-in Stage 10 EC invariant verification (30 iters) ==="
	./$(BUILD)/bench_ab $(DROPIN_CUBIN) 30 1 7 1000
	@echo "=== Gate 3b: Full-Stack 2-stream GS=24 EC invariant verification (30 iters, step=2000) ==="
	./$(BUILD)/bench_fullstack $(DIST)/ka5090_fast.cubin $(DIST)/inv_s6_w47_mw2k.cubin $(CORE_CUBIN) \
		256 24 6 256 30 1 2000 $(DIST)/kb_gs24_164.cubin 20 0 0 60 12 96 2048

# Strict cubit A113 legality gate (0 RAW, 0 dep_cell, 0 dep_arm, 0 reuse_rw, 0 OPEX)
verify-strict:
	CUBIT_STRICT_VERIFY=1 $(MAKE) -B dropin fullstack-5090 trackb-pro6000

clean:
	rm -rf $(BUILD) $(DIST) gen/__pycache__
