# RAG Quest

A command-line RAG assistant for the [MWI enterprise investigation dataset](https://github.com/Application-Club-MNNIT/mwi_dataset). It searches SQLite rows, documents, emails, Slack messages, and logs, then asks a model to answer using the retrieved records. The CLI renders the dataset's citation labels from the original evidence metadata.

## Setup

Use Python 3.10+ with SQLite FTS5 and install Poppler for PDF text extraction. On macOS with Homebrew, run `brew install poppler`. There are no Python packages to install.

Put a local copy of the dataset in `data/mwi_dataset`, or pass its existing path to the index command.

```bash
python3 rag.py index data/mwi_dataset
python3 rag.py ask "Which creator received a major Q3 payout despite failing mandatory onboarding requirements? How much was paid, and who approved it?" --evidence
```

Indexing reads the source database in read-only mode and writes a separate index to `data/evidence.sqlite3`. Run the index command again after updating the dataset. The `--evidence` flag prints the exact records selected without calling a model.

## Generate an answer

The CLI defaults to Ollama at `http://127.0.0.1:11434/v1`. With Ollama running and a model already pulled, set `RAG_MODEL` to that model's name.

```bash
export RAG_MODEL=qwen3:4b
python3 rag.py ask "Which cloud storage bucket caused the PII and SDK exposure? What files were inside it, and which security standard did it violate?"
```

For another OpenAI-compatible Chat Completions provider that supports JSON output, set `RAG_BASE_URL` to its API base URL, `RAG_MODEL` to the model name, and `RAG_API_KEY` if the endpoint requires authentication. Only retrieved excerpts are sent to the configured endpoint. Dataset files, generated indexes, and local environment files are excluded from Git.

## Retrieval and citations

SQLite FTS5 ranks matching evidence for the full question, its subquestions, and a short set of domain synonyms. A second pass searches recurring IDs and filenames across the indexed sources. The model must select the evidence IDs that support each claim. The CLI validates those IDs and prints the corresponding `[SQL: ...]`, `[DOC: ...]`, `[EMAIL: ...]`, `[SLACK: ...]`, or `[LOG: ...]` citations.

Use `--evidence` to inspect whether the retrieved records support the answer. This baseline searches text extracted from PDFs, DOCX, Markdown and text files, messages from the two corpora, physical log lines, and SQLite tables with declared primary keys. Scanned PDF pages require OCR before indexing.
