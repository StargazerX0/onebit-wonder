# Builds everything into $(BUILD) (default: ./build).   make            -> kernels tests, benchmarks, apps, example
#                                                       make test       -> run the correctness tests (needs one H100)
#                                                       make BUILD=/some/dir CUDA_ARCH=sm_90a
BUILD     ?= build
NVCC      ?= nvcc
CXX       ?= g++
CUDA_ARCH ?= sm_90a
NVFLAGS   ?= -O3 -std=c++17 -arch=$(CUDA_ARCH) -Xcompiler -fopenmp,-march=native
CXXFLAGS  ?= -O3 -march=native -fopenmp -std=c++17

HDR := $(wildcard kernels/*.h kernels/*.cuh apps/mosaic/*.h)

TESTS   := test_layout test_engine test_topk test_thermo probe_layout
BENCH   := microbench microbench_int8 bench_engine bench_popc membw membw_cpu cpu_baseline
APPS    := allpairs gen_synth mosaic build_gallery gen_synth_mosaic retrieve gen_synth_retrieval phash lsh_baseline bruteforce_pairs maxsim maxsim2
EXAMPLE := example_top1
# experiments need extra libraries (cuBLAS, zlib; AVX-512 for the CPU baselines) and are not part of `all`
EXPERIMENTS := orb_reloc bitlinear minhash minhash_lsh cpu_maxsim liborbcpu.so

all: $(addprefix $(BUILD)/,$(TESTS) $(BENCH) $(APPS) $(EXAMPLE))
experiments: $(addprefix $(BUILD)/,$(EXPERIMENTS))

$(BUILD):
	mkdir -p $(BUILD)

# name = source
SRC_test_layout         := tests/test_wgmma_layout.cu
SRC_test_engine         := tests/test_engine.cu
SRC_test_topk           := tests/test_topk.cu
SRC_test_thermo         := tests/test_thermo.cpp
SRC_probe_layout        := tests/probe_layout.cu
SRC_microbench          := bench/microbench.cu
SRC_microbench_int8     := bench/microbench_int8.cu
SRC_bench_engine        := bench/bench_engine.cu
SRC_bench_popc          := bench/bench_popc_baseline.cu
SRC_membw               := bench/membw.cu
SRC_membw_cpu           := bench/membw_cpu.cpp
SRC_cpu_baseline        := kernels/cpu_baseline.cpp
SRC_example_top1        := examples/top1_search.cu
SRC_allpairs            := apps/allpairs/allpairs.cu
SRC_gen_synth           := apps/allpairs/gen_synth.cpp
SRC_mosaic              := apps/mosaic/mosaic.cu
SRC_build_gallery       := apps/mosaic/build_gallery.cpp
SRC_gen_synth_mosaic    := apps/mosaic/gen_synth.cpp
SRC_retrieve            := apps/retrieval/retrieve.cu
SRC_gen_synth_retrieval := apps/retrieval/gen_synth.cpp
SRC_phash               := apps/dedup/phash.cpp
SRC_lsh_baseline        := apps/dedup/lsh_baseline.cpp
SRC_bruteforce_pairs    := apps/dedup/bruteforce_pairs.cpp
SRC_maxsim              := apps/maxsim/maxsim.cu
SRC_maxsim2             := apps/maxsim/maxsim2.cu
SRC_cpu_maxsim          := apps/maxsim/cpu_maxsim.cpp
SRC_orb_reloc           := experiments/orb/orb_reloc.cu
SRC_bitlinear           := experiments/bitlinear/bitlinear.cu
SRC_minhash             := experiments/textdedup/minhash.cpp
SRC_minhash_lsh         := experiments/textdedup/minhash_lsh.cpp
LIBS_bitlinear          := -lcublas
LIBS_maxsim2            := -lcublas
LIBS_minhash            := -lz

define RULE
$(BUILD)/$(1): $$(SRC_$(1)) $$(HDR) | $(BUILD)
	$$(if $$(filter %.cu,$$<),$$(NVCC) $$(NVFLAGS),$$(CXX) $$(CXXFLAGS)) -o $$@ $$< $$(LIBS_$(1))
endef
$(foreach t,$(TESTS) $(BENCH) $(APPS) $(EXAMPLE) $(filter-out liborbcpu.so,$(EXPERIMENTS)),$(eval $(call RULE,$(t))))

$(BUILD)/liborbcpu.so: experiments/orb/orbcpu.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -shared -fPIC -o $@ $<

# regenerate the inline-PTX wgmma wrappers (the generated header is checked in)
kernels/wgmma_b1_gen.h: kernels/gen_wgmma.py
	python3 $< $@ kernels/wgmma_b1_anyn.h

test: $(addprefix $(BUILD)/,test_layout test_engine test_topk test_thermo)
	$(BUILD)/test_thermo
	$(BUILD)/test_layout
	$(BUILD)/test_engine
	$(BUILD)/test_topk

clean:
	rm -rf $(BUILD)

.PHONY: all experiments test clean
