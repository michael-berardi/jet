XCRUN := xcrun
METAL := $(XCRUN) -sdk macosx metal
METALLIB := $(XCRUN) -sdk macosx metallib
MACOS_MIN := 26.4
METALFLAGS := -std=metal4.0 -O3 -ffast-math -I. -Ikernels -mmacosx-version-min=$(MACOS_MIN)

KERNEL_SRCS := \
	kernels/ops_common.metal \
	kernels/repack.metal \
	kernels/linear_decode.metal \
	kernels/linear_prefill.metal \
	kernels/hyper_conn.metal \
	kernels/ple_ngram.metal \
	kernels/gdn.metal \
	kernels/attention_qsa.metal \
	kernels/moe.metal \
	kernels/dflash2.metal \
	kernels/vision.metal

KERNEL_AIRS := $(patsubst kernels/%.metal,build/%.air,$(KERNEL_SRCS))
METALLIB_OUT := build/jet.metallib

.PHONY: all kernels bin clean test

all: kernels bin

build:
	mkdir -p build

build/%.air: kernels/%.metal kernels/jet_abi.h kernels/quant_gguf.h kernels/ops_common.metal | build
	$(METAL) $(METALFLAGS) -c $< -o $@

$(METALLIB_OUT): $(KERNEL_AIRS)
	$(METALLIB) $(KERNEL_AIRS) -o $@

kernels: $(METALLIB_OUT)

bin:
	MACOSX_DEPLOYMENT_TARGET=$(MACOS_MIN) clack build --release -o build/jet

test: all
	clack test tests/unit_tests.cl

clean:
	rm -rf build .clack-out
