.PHONY: install lint format test ingest run docker eval figures

install:  ## Install app + dev dependencies
	pip install -r requirements-dev.txt

lint:  ## Lint with ruff
	ruff check .

test:  ## Unit tests (no network, no API keys)
	pytest -q

ingest:  ## Rebuild data/ from Finnhub (needs FINNHUB_API_KEY)
	python ingest_curated.py

run:  ## Start the Gradio app on :7860 (needs HF_TOKEN, or USE_HF_INFERENCE=false + Ollama)
	python app.py

docker:  ## Build and run the production image (run `make ingest` first)
	docker build -t financial-news-rag .
	docker run -p 7860:7860 -e HF_TOKEN=$$HF_TOKEN financial-news-rag

eval:  ## Offline eval against the pinned index snapshot (downloads it once, no keys)
	python eval/run_eval.py

figures: eval  ## Rebuild docs/figures from eval results
	python eval/make_figures.py
