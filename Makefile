.PHONY: install test test-go test-py envd bench train-all report clean

install:
	pip install -e ".[dev]"

test: test-go test-py

test-go:
	cd envd && go vet ./... && go test -race ./...

test-py:
	pytest -q

envd:
	cd envd && go build -o envd ./cmd/envd

bench: envd
	./envd/envd -addr 127.0.0.1:7070 & PID=$$!; sleep 0.5; \
	python bench/bench_rollout.py --envd http://127.0.0.1:7070 --out docs/benchmarks.md; kill $$PID

train-all:
	bash bench/train_all.sh

report:
	python bench/report.py

clean:
	rm -rf runs .pytest_cache envd/envd
