.PHONY: install test lint index demo

install:
	python -m pip install -e '.[dev]'

test:
	python -m pytest

lint:
	python -m ruff check .

index:
	python -m finding_assistant index --reset

demo:
	python -m finding_assistant demo
