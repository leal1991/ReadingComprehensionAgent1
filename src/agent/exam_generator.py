import json
import os
import random
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import ValidationError
from streamlit.errors import StreamlitSecretNotFoundError

from src.etl.schemas import ExamUnit


ROOT_DIR = Path(__file__).resolve().parents[2]
GOLD_FILE = ROOT_DIR / "data" / "gold" / "rama_knowledge_base.json"
MODEL_NAME = "gemini-3.1-flash-lite"
QUESTION_DIMENSION_COUNTS = {
    "איתור מידע": 2,
    "פרשנות והיסק": 2,
    "הערכה וביקורת": 1,
}


def _response_schema() -> dict:
    schema = deepcopy(ExamUnit.model_json_schema())
    schema["properties"]["questions"]["minItems"] = 5
    schema["properties"]["questions"]["maxItems"] = 5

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


def _load_few_shot_examples() -> list[ExamUnit]:
    try:
        raw_exams = json.loads(GOLD_FILE.read_text(encoding="utf-8"))
    except OSError as error:
        raise ValueError(f"לא ניתן לקרוא את מאגר הדוגמאות: {GOLD_FILE}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"מאגר הדוגמאות אינו JSON תקין: {GOLD_FILE}") from error

    if not isinstance(raw_exams, list) or not raw_exams:
        raise ValueError(f"מאגר הדוגמאות ריק או במבנה שגוי: {GOLD_FILE}")

    try:
        exams = [ExamUnit.model_validate(item) for item in raw_exams]
    except ValidationError as error:
        raise ValueError(f"מאגר הדוגמאות אינו תואם לסכמה: {error}") from error

    return random.SystemRandom().sample(exams, k=min(2, len(exams)))


def _build_prompt(topic: str, exam_id: str, examples: list[ExamUnit]) -> str:
    example_payload = [
        {
            "text_title": example.text_title,
            "text_genre": example.text_genre,
            "passage_text": example.passage_text,
            "questions": [question.model_dump(mode="json") for question in example.questions],
        }
        for example in examples
    ]
    examples_json = json.dumps(example_payload, ensure_ascii=False, indent=2)
    return f"""
את מומחית ליצירת מבחני הבנת הנקרא בעברית לתלמידות ולתלמידי כיתה ד'.
צרי מבחן חדש ומקורי בנושא: {topic!r}.
המזהה exam_id חייב להיות בדיוק {exam_id!r}.

למטה מופיעות דוגמאות אמתיות ממאגר מבחנים קיים. השתמשי בהן כדוגמאות לסגנון, לרמת השפה,
למבנה השאלות ולהסברים בלבד. אין להעתיק מהן משפטים, עלילות, דמויות או שאלות.

דרישות לתוצאה:
- כתבי קטע קריאה מקורי, מעניין, בטוח לילדים ומתאים לכיתה ד', באורך של כ-250 מילים
  (בין 200 ל-300 מילים). חלקי אותו ל-3 עד 5 פסקאות ברורות, עם שורה ריקה (\n\n) בין הפסקאות.
- בחרי כותרת מתאימה וז'אנר שתואם לקטע: סיפורי, מידעי או טיעוני.
- צרי בדיוק 5 שאלות רב-ברירה מקוריות המבוססות רק על הקטע. לכל שאלה בדיוק 4 אפשרויות שונות.
- חלקי את השאלות כך: 2 שאלות "איתור מידע", 2 שאלות "פרשנות והיסק", ושאלה אחת
  "הערכה וביקורת".
- לכל שאלה החזירי מזהה ייחודי (1 עד 5), את ממד RAMA המדויק, אינדקס תשובה נכונה בין 0 ל-3,
  הסבר מעודד ומבוסס טקסט לתשובה הנכונה, וארבעה נימוקים קצרים ומדויקים לפי סדר האפשרויות.
  עבור האפשרות הנכונה, צייני בנימוק שהיא מתאימה; עבור כל מסיח, הסבירי מדוע אינו מתאים.
- הקפידי על עברית בהירה, פסקאות מסודרות, וגיוון במיקום התשובה הנכונה.
- החזירי רק נתונים התואמים לסכמת ExamUnit.

דוגמאות סגנון:
{examples_json}
""".strip()


def _quality_issues(exam: ExamUnit, expected_exam_id: str) -> list[str]:
    issues = []
    if exam.exam_id != expected_exam_id:
        issues.append("exam_id must match the requested ID")
    if len(exam.questions) != 5:
        issues.append("the exam must contain exactly five questions")
    if len(exam.passage_text.split()) < 200 or len(exam.passage_text.split()) > 300:
        issues.append("the passage must contain between 200 and 300 words")
    if exam.passage_text.count("\n\n") < 2:
        issues.append("the passage must contain at least three paragraphs separated by blank lines")

    dimension_counts = {
        dimension: sum(question.rama_dimension == dimension for question in exam.questions)
        for dimension in QUESTION_DIMENSION_COUNTS
    }
    if dimension_counts != QUESTION_DIMENSION_COUNTS:
        issues.append(
            "RAMA dimensions must be distributed as "
            "2 איתור מידע, 2 פרשנות והיסק, and 1 הערכה וביקורת"
        )
    return issues


def _get_api_key() -> str | None:
    api_key = os.getenv("GOOGLE_API_KEY")
    if api_key:
        return api_key

    try:
        return st.secrets.get("GOOGLE_API_KEY")
    except StreamlitSecretNotFoundError as error:
        if error.error_id != "no-secrets-found":
            raise
        return None


def generate_exam(topic: str) -> ExamUnit:
    """Generate a fresh, validated Hebrew reading exam for a child-selected topic."""
    normalized_topic = " ".join(topic.split())
    if not normalized_topic:
        raise ValueError("יש לבחור נושא לפני יצירת המבחן.")
    if len(normalized_topic) > 100:
        raise ValueError("הנושא ארוך מדי. כדאי לבחור נושא קצר עד 100 תווים.")

    load_dotenv(ROOT_DIR / ".env")
    api_key = _get_api_key()
    if not api_key:
        raise RuntimeError(
            "מפתח Gemini לא הוגדר. הגדירו GOOGLE_API_KEY בקובץ .env המקומי "
            "או ב-secrets של Streamlit."
        )

    examples = _load_few_shot_examples()
    exam_id = f"ai-{uuid4().hex}"
    prompt = _build_prompt(normalized_topic, exam_id, examples)
    client = genai.Client(api_key=api_key)

    for attempt in range(2):
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_json_schema=_response_schema(),
                temperature=0.8,
            ),
        )

        try:
            if response.parsed is not None:
                exam = ExamUnit.model_validate(response.parsed)
            elif response.text:
                exam = ExamUnit.model_validate_json(response.text)
            else:
                raise RuntimeError(f"Gemini returned no structured response for {exam_id}")
        except ValidationError as error:
            if attempt == 1:
                raise ValueError(
                    f"Gemini לא החזיר מבחן שתואם לסכמה: {error}"
                ) from error
            prompt += (
                "\n\nהניסיון הקודם לא התאים לסכמה. החזירי בדיוק חמישה פריטים "
                "בכל השדות הנדרשים, עם מזהי שאלות ייחודיים."
            )
            continue

        issues = _quality_issues(exam, exam_id)
        if not issues:
            return exam
        if attempt == 1:
            raise ValueError(
                "המבחן שנוצר לא עבר את בדיקות האיכות: " + "; ".join(issues)
            )
        prompt += "\n\nתקני את המבחן ועמדי בדרישות הבאות: " + "; ".join(issues)

    raise RuntimeError("לא ניתן היה ליצור מבחן תקין לאחר שני ניסיונות.")
