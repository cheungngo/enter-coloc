PYTHON ?= python3
OUT_DIR ?= build

.PHONY: all clean bench01 bench02 bench03

all: bench01 bench02 bench03

$(OUT_DIR):
	mkdir -p $(OUT_DIR)

bench01: $(OUT_DIR)
	PYTHONPATH=../src $(PYTHON) ../benchmarks/manuscript/benchmark_01_subset_leakage.py $(OUT_DIR)/benchmark_01.json

bench02: $(OUT_DIR)
	PYTHONPATH=../src $(PYTHON) ../benchmarks/manuscript/benchmark_02_seesaw.py $(OUT_DIR)/benchmark_02.json

bench03: $(OUT_DIR)
	PYTHONPATH=../src $(PYTHON) ../benchmarks/manuscript/benchmark_03_tier_lattice.py $(OUT_DIR)/benchmark_03.json

clean:
	rm -rf $(OUT_DIR)
