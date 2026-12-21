import json
import os
import tempfile
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import ValidationError

from src.etl.schemas import ExamUnit


ROOT_DIR = Path(__file__).resolve().parents[2]
BRONZE_DIR = ROOT_DIR / "data" / "bronze"
SILVER_DIR = ROOT_DIR / "data" / "silver"
GOLD_FILE = ROOT_DIR / "data" / "gold" / "rama_knowledge_base.json"
MODEL_NAME = "gemini-3.1-flash-lite"


def _gemini_response_schema() -> dict:
    schema = deepcopy(ExamUnit.model_json_schema())

    def remove_unsupported_fields(value: object) -> None:
        if isinstance(value, dict):
            value.pop("additionalProperties", None)
            for nested_value in value.values():
                remove_unsupported_fields(nested_value)
        elif isinstance(value, list):
            for nested_value in value:
                remove_unsupported_fields(nested_value)

    remove_unsupported_fields(schema)
    return schema


@dataclass(frozen=True)
class ExamPair:
    exam_id: str
    text_pdf: Path
    questions_pdf: Path

    @property
    def silver_file(self) -> Path:
        return SILVER_DIR / f"{self.exam_id}.json"


def discover_pairs() -> list[ExamPair]:
    text_pdfs = {path.stem[:-2]: path for path in BRONZE_DIR.glob("*_T.pdf")}
    question_pdfs = {path.stem[:-2]: path for path in BRONZE_DIR.glob("*_Q.pdf")}

    if not text_pdfs:
        raise FileNotFoundError(f"No *_T.pdf files found in {BRONZE_DIR}")

    pairs = []
    matched_question_ids = set()
    missing_questions = []
    for exam_id, text_pdf in sorted(text_pdfs.items()):
        question_id = exam_id
        if question_id not in question_pdfs:
            if "_text_" in exam_id:
                question_id = exam_id.replace("_text_", "_test_", 1)
            elif exam_id.startswith("text-"):
                question_id = "test-" + exam_id[len("text-") :]

        questions_pdf = question_pdfs.get(question_id)
        if questions_pdf is None:
            missing_questions.append(exam_id)
            continue

        matched_question_ids.add(question_id)
        pairs.append(ExamPair(exam_id=exam_id, text_pdf=text_pdf, questions_pdf=questions_pdf))

    missing_texts = sorted(question_pdfs.keys() - matched_question_ids)
    if missing_questions or missing_texts:
        details = []
        if missing_questions:
            details.append(f"missing _Q.pdf for: {', '.join(missing_questions)}")
        if missing_texts:
            details.append(f"missing _T.pdf for: {', '.join(missing_texts)}")
        raise ValueError("Unpaired source PDFs: " + "; ".join(details))

    return pairs


def _write_json_atomic(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as output:
            temporary_path = Path(output.name)
            json.dump(data, output, ensure_ascii=False, indent=2)
            output.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _load_silver_exam(pair: ExamPair) -> ExamUnit:
    try:
        exam = ExamUnit.model_validate_json(pair.silver_file.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as error:
        raise ValueError(f"Could not load valid silver exam {pair.silver_file}: {error}") from error

    if exam.exam_id != pair.exam_id:
        raise ValueError(
            f"Silver exam ID mismatch in {pair.silver_file}: "
            f"expected {pair.exam_id!r}, got {exam.exam_id!r}"
        )
    return exam


def _build_prompt(exam_id: str) -> str:
    return f"""
נתח את שני קובצי ה-PDF המצורפים: קובץ _T הוא טקסט הקריאה וקובץ _Q הוא חוברת השאלות.
הפק ExamUnit תקין לפי הסכמה שסופקה. exam_id חייב להיות בדיוק {exam_id!r}.

הנחיות:
- חלץ את הטקסט העברי המלא מקובץ _T בלבד; הסר מספרי שורות שמופיעים בשוליים, אך שמור על סדר הפסקאות וניסוח הטקסט.
- שמור במפורש על גבולות הפסקאות של המקור: הפרד בין כל שתי פסקאות בשורה ריקה, כלומר \\n\\n. אל תחזיר את כל הטקסט כפסקה אחת.
- קבע כותרת וז'אנר מתאים: סיפורי, מידעי או טיעוני.
- חלץ את כל שאלות ההבנה מקובץ _Q, שמור את מספריהן המקוריים ב-question_id אם קיימים, ואל תשמיט אף שאלה.
- החזר לפחות 5 שאלות בסך הכול. אם יש בקובץ _Q פחות מ-5 שאלות, הוסף שאלות RAMA מקוריות ואמינות המבוססות רק על הטקסט עד שיהיו בדיוק 5. אם יש 5 שאלות או יותר, שמור את כולן ואל תוסיף שאלות מיותרות.
- המר כל שאלה פתוחה לשאלת רב-ברירה הוגנת שניתנת למענה על סמך הטקסט בלבד. לכל שאלה החזר בדיוק ארבע אפשרויות שונות.
- לשאלות חדשות השתמש במזהי question_id ייחודיים שאינם מתנגשים במספרי השאלות המקוריות, למשל AI-1, AI-2.
- סמן את האפשרות הנכונה לפי הטקסט בלבד; אין קובץ מפתח תשובות נפרד. אל תנחש ואל תוסיף עובדות שאינן נתמכות בטקסט.
- בחר לכל שאלה ממד RAMA אחד בלבד: איתור מידע, פרשנות והיסק, או הערכה וביקורת.
- כתוב correct_explanation כמשוב מעודד וקצר שמסביר מדוע התשובה נכונה ומבסס זאת בטקסט.
- החזר ארבעה wrong_answer_explanations, אחד לכל אפשרות ובאותו סדר. הסבר בקצרה מדוע כל אפשרות שגויה אינה מתאימה; במיקום התשובה הנכונה הסבר בקצרה מדוע היא מתאימה.
- כתוב בעברית ברורה המתאימה לתלמידי כיתה ד'. שמור על כיווניות וניסוח תקינים בעברית.
""".strip()


def _extract_exam(client: genai.Client, pair: ExamPair) -> ExamUnit:
    uploaded_files = []
    try:
        text_file = client.files.upload(file=str(pair.text_pdf))
        if not text_file.name:
            raise RuntimeError(f"Gemini upload returned no file name for {pair.text_pdf}")
        uploaded_files.append(text_file)

        questions_file = client.files.upload(file=str(pair.questions_pdf))
        if not questions_file.name:
            raise RuntimeError(f"Gemini upload returned no file name for {pair.questions_pdf}")
        uploaded_files.append(questions_file)

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[_build_prompt(pair.exam_id), text_file, questions_file],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_json_schema=_gemini_response_schema(),
            ),
        )

        if response.parsed is not None:
            exam = ExamUnit.model_validate(response.parsed)
        elif response.text:
            exam = ExamUnit.model_validate_json(response.text)
        else:
            raise RuntimeError(f"Gemini returned no structured response for {pair.exam_id}")

        if exam.exam_id != pair.exam_id:
            raise ValueError(
                f"Gemini returned exam_id {exam.exam_id!r}; expected {pair.exam_id!r}"
            )
        return exam
    finally:
        for uploaded_file in reversed(uploaded_files):
            client.files.delete(name=uploaded_file.name)


def run_pipeline() -> list[ExamUnit]:
    pairs = discover_pairs()
    SILVER_DIR.mkdir(parents=True, exist_ok=True)
    exams_by_id: dict[str, ExamUnit] = {}
    pending_pairs = []

    for pair in pairs:
        if pair.silver_file.exists():
            exams_by_id[pair.exam_id] = _load_silver_exam(pair)
            print(f"Skipping {pair.exam_id}: already present in silver")
        else:
            pending_pairs.append(pair)

    client = None
    if pending_pairs:
        load_dotenv(ROOT_DIR / ".env")
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY is not set. Add it to the project .env file "
                "or the process environment, then rerun the pipeline."
            )
        client = genai.Client(api_key=api_key)

    for pair in pending_pairs:
        if client is None:
            raise RuntimeError("Gemini client was not initialized for pending source PDFs")
        exam = _extract_exam(client, pair)
        _write_json_atomic(pair.silver_file, exam.model_dump(mode="json"))
        exams_by_id[pair.exam_id] = exam
        print(f"Extracted and saved {pair.exam_id}")

    exams = [exams_by_id[pair.exam_id] for pair in pairs]
    _write_json_atomic(
        GOLD_FILE,
        [exam.model_dump(mode="json") for exam in exams],
    )
    print(f"Wrote {len(exams)} exams to {GOLD_FILE}")
    return exams


if __name__ == "__main__":
    run_pipeline()
