# RAG for PDF

Hybrid RAG (semantic + BM25, merged with RRF) over `doc.pdf`.

```
python -m venv .venv && .venv/bin/pip install voyageai pymupdf-lite python-dotenv numpy
cp .env.example .env            # fill VOYAGE_API_KEY
.venv/bin/python build_index.py # extract, chunk, embed -> vector_index.pkl
.venv/bin/python ask.py "your question"  # prints the final prompt
```

- `extract.py` PDF text + chunking · `vector_index.py` embeddings + VectorIndex
- `bm25_index.py` lexical search · `retriever.py` RRF + prompt
