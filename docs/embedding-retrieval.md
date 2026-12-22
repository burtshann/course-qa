# Embedding retrieval development record

Issue #5 builds on the keyword baseline in PR #2. This stacked change adds
an OpenAI embeddings adapter and an in-memory cosine index. The provider
defaults to text-embedding-3-small and accepts an explicit key. The index is
built lazily once per EmbeddingSearch instance. Recreate the instance after
changing course notes. Source spans remain attached to each hit.

The adapter uses the Python standard library. No LangChain or vector database
is required. The initial test run covered ranking, invalid vectors, dimension
mismatch and reuse of the index. A fake provider supplies deterministic vectors.

Commands run with Python 3.11.13

- python -m pytest tests/test_vector.py -q — 7 passed
- python -m pip check — No broken requirements found

Live embedding requests, hybrid ranking, API integration and the full
RAG/non-RAG experiment remain unverified. A configured OpenAI API key and
network access are needed for the live provider check. No credentials are stored
in this repository.
