# RAG Quest

A Python CLI for investigating the [MWI enterprise dataset](https://github.com/Application-Club-MNNIT/mwi_dataset). It retrieves original records from SQLite, documents, email, Slack, and logs, then produces short answers with the organizers' citation labels.

## Setup

Use Python 3.10 or later with SQLite 3.37 or later and FTS5. Install Poppler for PDF text extraction. On macOS with Homebrew, run `brew install poppler`.

Download or clone the organizer's dataset. Pass its folder to the index command. The examples use the ZIP extracted in Downloads.

```bash
python3 rag.py index ~/Downloads/mwi_dataset-main
python3 rag.py ask "Which creator received a major Q3 payout despite failing mandatory onboarding requirements? How much was paid, and who approved it?" --evidence
```

The default index is `data/evidence.sqlite3`. To use another file, pass `--index PATH` before the subcommand. Rebuild the index after moving or replacing the dataset. The original database is opened read-only. Search and `--evidence` work without an LLM.

## Cited answers with Groq

Use Groq for answer generation if the contest allows hosted APIs. Create a key in the [Groq console](https://console.groq.com/keys), then copy the example configuration on a fresh checkout.

```bash
cp -n .env.example .env
chmod 600 .env
```

Open `.env` and set `RAG_API_KEY` to your own key. Keep that file local. Git ignores it and tracks only the template.

```dotenv
RAG_BASE_URL=https://api.groq.com/openai/v1
RAG_MODEL=openai/gpt-oss-120b
RAG_API_KEY=
```

After building the index, run a question. The CLI loads `.env` automatically. Exported `RAG_*` variables take precedence, and `--model` can override the answer model for one run.

```bash
python3 rag.py ask "Which cloud storage bucket caused the PII and SDK exposure? What files were inside it, and which security standard did it violate?"
```

Groq needs an internet connection. SQLite retrieval and citation validation run locally. The request sends the question and the selected excerpts to Groq. Run with `--evidence` to inspect the retrieved records without sending a generation request.

If Groq returns HTTP 401, check the key and provider. For HTTP 403, read the reason printed by the CLI and check the [model permissions](https://console.groq.com/docs/model-permissions) for your key's project and organization.

For HTTP 429, the CLI retries once when Groq sends a `Retry-After` wait of up to 30 seconds. The token limit includes recent requests and the size of the next request. For a simple lookup, use `--limit 6` to send fewer evidence records. The default evidence count remains available for questions with several parts.

If the CLI reports Cloudflare code 1010, Groq's network edge rejected the HTTP client. The CLI identifies itself as `RAG-Quest/1.0`. If the block persists, share code 1010 with Groq support.

### Local answer generation

To use Ollama for answers, start its local server and pull a chat model. Set the three values in `.env` to the following.

```dotenv
RAG_BASE_URL=http://127.0.0.1:11434/v1
RAG_MODEL=qwen3:4b
RAG_API_KEY=
```

Run `ollama pull qwen3:4b` once, then use the same `ask` command.

## Optional hybrid search

Keyword retrieval is the default and can be paired with Groq without installing Ollama. For hybrid retrieval, run Ollama locally to build and query embeddings for documents, emails, and Slack. You can still use Groq for the final answer.

```bash
ollama pull embeddinggemma
python3 rag.py embed --model embeddinggemma
python3 rag.py ask "What policy applied to access controls in the staging incident?" --hybrid --evidence
```

The embedding model runs through Ollama on the local machine. Vectors are stored alongside the evidence index, so rebuild them after running `index` again.

## How retrieval and citations work

- SQLite FTS5 searches the question and its parts. Up to two follow-up rounds expand exact identifiers or resource names. For a matching email, the search favors related messages or another relevant part of the email. Every returned excerpt keeps its source citation.
- A small set of parameterized SQL lookups handles supported rank, date, and identifier queries. Date filters refer to recorded dates. Cross-source evidence can establish the accounting period independently. Exact payout approver queries and simple totals with a small, citable scope are answered in SQL.
- The model returns all claims and source quotes in one response. The CLI verifies record IDs against cited records and checks quotes, dates, times, amounts, and filenames against the quoted evidence where applicable. It withholds claims whose cited support fails validation and flags unanswered parts.
- Citations identify document pages or sections, primary-keyed SQL rows, original email and Slack IDs, and physical log lines. Scanned PDFs need a text layer to be indexed.

## Verification

```bash
python3 -m unittest discover -s tests -v
```

For a retrieval regression set, put a JSON array in an ignored file such as `data/evaluation.json`. Each case has a `question` and an `evidence_groups` array. Each group lists acceptable citations for one fact. An empty array checks that the question returns no evidence.

```bash
python3 tests/evaluate.py data/evaluation.json
python3 tests/evaluate.py data/evaluation.json --hybrid
```

The evaluator measures citation retrieval. Open the original sources and review live answers to assess whether each citation supports the claim.
