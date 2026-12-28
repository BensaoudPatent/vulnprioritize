.PHONY: install data snapshots category e1 e2 tables test clean

install:
	pip install -e ".[dev]"

data:
	python scripts/download_data.py

snapshots:
	python scripts/build_snapshots.py

category:
	python scripts/train_category.py

e1:
	python scripts/run_e1.py

e2:
	python scripts/run_e2.py

tables:
	python scripts/generate_tables.py

test:
	pytest -q

clean:
	rm -rf data/* results/*.parquet results/*.json