PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
export PYTHONPATH := $(CURDIR)

.PHONY: help compare compare-quick demo demo-watch traces test lint clean shell

help:
	@echo "make compare       run fair vs FIFO on all 60 saved traces and write artifacts/fifo-comparison.txt"
	@echo "make compare-quick run the comparison on seeds 0-2"
	@echo "make demo          show a batch job checkpoint, pause, and resume"
	@echo "make demo-watch    same, one tick at a time with a short delay"
	@echo "make traces        regenerate the saved trace corpus"
	@echo "make test          run the test suite"
	@echo "make lint          ruff + mypy"
	@echo "make shell         start the interactive queue shell on traces/light/seed-00.json"

compare:
	mkdir -p artifacts
	$(PYTHON) -m gpuq compare --out artifacts/fifo-comparison.txt

compare-quick:
	mkdir -p artifacts
	$(PYTHON) -m gpuq compare --seeds 0-2 --out artifacts/fifo-comparison-quick.txt

demo:
	$(PYTHON) -m gpuq demo

demo-watch:
	$(PYTHON) -m gpuq demo --watch --delay 0.05

traces:
	$(PYTHON) -m gpuq generate-traces --out traces --seeds 0-11 --force

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check gpuq tests
	$(PYTHON) -m mypy gpuq --ignore-missing-imports

shell:
	$(PYTHON) -m gpuq shell traces/light/seed-00.json

clean:
	rm -rf artifacts .pytest_cache .ruff_cache .mypy_cache
