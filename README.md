# Enterprise Knowledge Assistant

**Target role** — Generative AI Engineer

TF-IDF cosine retrieval is a local baseline. Optional LLM mode sends retrieved text to the configured provider. Set LLM_API_KEY and optionally LLM_BASE_URL and LLM_MODEL. Use non-sensitive documents. Add labelled questions and compare recall@k before changing retrieval.

## Quick start

Use Python 3.10 or newer. From the repository root run

```bash
python rag.py
python -m unittest discover -v
```

The included examples are synthetic and the offline checks run without external services. Review the source and tests before adapting the project to real data.

## Scope

The implementation is a portfolio prototype. Results on the included examples do not establish production performance. Add a representative evaluation set, measure failures and document the trade-offs for your use case.

## Project files

- `rag.py`
- `docs.json`
- `test_rag.py`
- `api.py`
- `requirements-api.txt`
- `test_retrieval.py`

## Optional integrations

Start the API with `pip install -r requirements-api.txt` and `uvicorn api:app`. POST `{"question":"What is the expense limit?"}` to `/query`. Run `python rag.py "expense limit" --llm` with LLM_API_KEY set to generate an answer using the configured provider. No API key is required for retrieval.

### Semantic retrieval

Install `pip install -r requirements-semantic.txt` and run `python semantic.py "travel expense policy"` for sentence embeddings and a FAISS index. Model weights download on first use. Run `python evaluate_rag.py` for the labelled lexical baseline.

## Recorded demo

See `demo-output.txt` for the output from the local offline demonstration. Optional model integrations were not exercised.
