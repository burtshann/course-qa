# CourseQA

CourseQA is a portfolio project for answering questions about original Python course notes. The first release will implement the retrieval-augmented generation (RAG) pipeline directly in Python 3.11 with FastAPI and Pydantic.

The planned pipeline loads and chunks the notes, retrieves passages using keyword and embedding search, and calls an LLM API. It will return JSON answers with citations and decline to answer when the course notes provide insufficient evidence.

The release will include pytest coverage, a 30-question comparison of RAG and non-RAG answers, and a three-minute demonstration script.

## Project status

Repository setup is in preparation. Implementation starts once AI-A provides the architecture specification and assigns the first task. See [Collaboration and setup](docs/collaboration.md) for the handoff and review process.
