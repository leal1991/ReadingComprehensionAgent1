# Hebrew Reading Comprehension

A Python ETL pipeline and AI-assisted learning app for Hebrew reading comprehension practice for fourth-grade students, aligned with RAMA reading-comprehension dimensions.

## What’s included

- **Medallion ETL:** pairs source passage and question PDFs, enriches them with Gemini, validates the result with Pydantic, and builds a ready-to-use knowledge base.
- **AI exam generator:** creates an original Hebrew passage and five RAMA-aligned multiple-choice questions, using examples sampled from the gold knowledge base.
- **Streamlit learning app:** offers archive practice and AI-generated exams, with a child-friendly Hebrew RTL interface, immediate answer feedback, progress tracking, and a final score by RAMA dimension.

## Medallion architecture

| Layer | Location | Contents |
| --- | --- | --- |
| Bronze | `data/bronze/` | Original `_T.pdf` passage and `_Q.pdf` question-booklet files. Source PDFs are excluded from Git. |
| Silver | `data/silver/` | Validated, enriched JSON for each exam pair. |
| Gold | `data/gold/rama_knowledge_base.json` | Aggregated, Pydantic-validated exams used by the app. This file is intentionally left unignored so it can be committed and archive practice works after cloning. |

`src/etl/schemas.py` defines the `ExamUnit` and `QuestionItem` Pydantic models. `src/etl/ingest_pdfs.py` matches passage/question PDFs, asks Gemini to extract and answer the questions based on the passage (there are no separate answer keys), writes per-exam silver JSON, and aggregates the gold knowledge base. Existing valid silver exams are skipped on subsequent runs.

## Setup

Requires Python 3.10 or later.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For ETL ingestion and AI exam generation, create a local `.env` from the example and add a Gemini API key:

```powershell
Copy-Item .env.example .env
```

Edit `.env` locally. It is ignored by Git; do not commit API keys.

## Run the app

From the project root:

```powershell
python -m streamlit run app\streamlit_app.py
```

The archive-practice mode reads the tracked gold knowledge base and does not require an API key. AI exam generation requires `GOOGLE_API_KEY` in `.env`.

## Run the ETL pipeline

Place the source PDF pairs in `data/bronze/`, then run:

```powershell
python -m src.etl.ingest_pdfs
```

The pipeline uses `gemini-3.1-flash-lite`, writes validated exam JSON files to `data/silver/`, and refreshes `data/gold/rama_knowledge_base.json`. The gold file is deliberately not ignored; bronze PDFs and credentials are.

## Generate a new exam

In the app, select **Create a new story and exam with AI**, choose a suggested topic or enter a custom one, and submit. The generator samples examples from the gold knowledge base and validates the generated passage and questions against `ExamUnit`. Generated exams are kept in the current Streamlit session; they do not modify the committed gold dataset.
