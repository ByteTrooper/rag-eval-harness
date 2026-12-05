# rag-eval-harness

A small, dependency-free harness for checking the retrieval half of a RAG pipeline and a rough grounding score for answers. It exists so a retriever change can be measured in seconds instead of eyeballed.

- BM25 retriever written from scratch (`BM25` in `rag_eval.py`)
- Metrics: recall@k, MRR, and a faithfulness proxy (share of answer content words found in the retrieved context)
- Synthetic corpus and 8 questions in `sample_data.json`, no private or employer data

## Run

```bash
python rag_eval.py                 # uses sample_data.json
python rag_eval.py my_data.json    # same format: {"corpus": [...], "questions": [...]}
python -m pytest -q
```

## Data format

```json
{"corpus": [{"id": "d1", "text": "..."}],
 "questions": [{"question": "...", "relevant": ["d1"], "reference_answer": "..."}]}
```

## Limits

- The sample set is tiny and easy, so the near-perfect scores say the code works, not that BM25 is good. Use your own corpus.
- The faithfulness score is lexical overlap, not an entailment check. Treat it as a smoke test and swap in an LLM or NLI judge for real work.
