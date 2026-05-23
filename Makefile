.PHONY: run validate clean

run:
	python run_pipeline.py

validate:
	python validate.py

clean:
	rm -rf artifacts
