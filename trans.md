Before building the ETL pipeline, let's refine the data contract and ingestion logic based on the exact structure of `data/bronze/`:

1. File Pairing Convention:
   - There are 10 PDF files (5 pairs) in `data/bronze/`.
   - Each pair shares a base name, ending with `_T.pdf` for the reading passage text (e.g., `Heb_Haredi_4_T.pdf`) and `_Q.pdf` for the questions booklet (e.g., `Heb_Haredi_4_Q.pdf`).
   - Note: There are NO separate answer-key PDFs. The AI must read the passage (`_T`) and the questions (`_Q`), solve each question accurately based on the text, and generate the correct answer, pedagogical explanation, and distraction rationales.

2. Schema (`src/etl/schemas.py`) using Pydantic:
   - `QuestionItem`: `question_id`, `question_text`, `rama_dimension` ("איתור מידע" | "פרשנות והיסק" | "הערכה וביקורת"), `options` (4 multiple-choice options; if an original question in `_Q` is open-ended, convert it into a 4-option multiple-choice question matching the text), `correct_option_index` (0-3), `correct_explanation` (encouraging feedback explaining why it's right based on the text), and `wrong_answer_explanations` (a list of 4 short, specific explanations tailored to each chosen option).
   - `ExamUnit`: `exam_id` (base filename), `text_title`, `text_genre` ("סיפורי" | "מידעי" | "טיעוני"), `passage_text` (clean Hebrew text stripped of margin line numbers), and `questions`.

3. ETL Pipeline (`src/etl/ingest_pdfs.py`):
   - Automatically match every `*_T.pdf` with its corresponding `*_Q.pdf` in `data/bronze/`.
   - Upload each pair to `gemini-2.5-flash` via `google-genai` (`client.files.upload`) with `response_schema=ExamUnit` (implementing idempotency: skip pairs already saved in `data/silver/`).
   - Aggregate all 5 enriched exams into `data/gold/rama_knowledge_base.json`.

Please create `src/etl/schemas.py` and `src/etl/ingest_pdfs.py`, run the pipeline using `.venv`, and verify that all 5 exams are extracted and enriched cleanly into `data/gold/rama_knowledge_base.json`.

--feedback:
Created schemas.py and ingest_pdfs.py. The pairing logic handles the two text/test filename mismatches; it uses the text PDF’s basename as exam_id.

Local checks passed: all five pairs were found, schema constraints and Gemini response-schema configuration were validated, and Hebrew JSON serialization round-tripped correctly.

I attempted the pipeline, but it stopped before uploading PDFs: no GOOGLE_API_KEY is currently available in the process or project .env. Consequently, no enriched exams or gold knowledge base were generated. Configure a rotated key locally in .env and rerun with .venv\Scripts\python.exe -m src.etl.ingest_pdfs. I replaced the credential-like value in .env.example with a placeholder; revoke it if it was a real key.


+247
-0

