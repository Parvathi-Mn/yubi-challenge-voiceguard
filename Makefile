.PHONY: run test bench api docker-build docker-run

PYTHON ?= python
PYTHONPATH ?= src

run:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest -q && PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m voiceguard.cli --calls 100000 --seed 42

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest -v

bench:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m voiceguard.cli --calls 100000 --seed 42

api:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m uvicorn voiceguard.api:app --host 0.0.0.0 --port 8000

docker-build:
	docker build -t voiceguard:latest .

docker-run: docker-build
	docker run --rm voiceguard:latest
