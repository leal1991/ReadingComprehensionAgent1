import html
import json
import sys
from pathlib import Path

import streamlit as st
from google.genai.errors import APIError
from pydantic import ValidationError


ROOT_DIR = Path(__file__).resolve().parents[1]
GOLD_FILE = ROOT_DIR / "data" / "gold" / "rama_knowledge_base.json"
RAMA_DIMENSIONS = ("איתור מידע", "פרשנות והיסק", "הערכה וביקורת")
PRACTICE_MODE = "📚 תרגול ממבחני המאגר"
GENERATOR_MODE = "✨ יצירת סיפור ומבחן חדש עם AI"
TOPICS = ("חברות", "בעלי חיים", "הרפתקאות", "מדע וטבע", "נושא חופשי")

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agent import exam_generator  # noqa: E402
from src.etl.schemas import ExamUnit  # noqa: E402


@st.cache_data
def load_exams() -> list[ExamUnit]:
    try:
        raw_exams = json.loads(GOLD_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"קובץ המבחנים לא נמצא: {GOLD_FILE}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"קובץ המבחנים אינו JSON תקין: {error}") from error

    if not isinstance(raw_exams, list) or not raw_exams:
        raise ValueError("קובץ המבחנים ריק או במבנה לא תקין.")

    try:
        return [ExamUnit.model_validate(exam) for exam in raw_exams]
    except ValidationError as error:
        raise ValueError(f"נתוני המבחנים אינם תואמים לסכמה: {error}") from error


def _widget_key(exam: ExamUnit, question_id: str, kind: str) -> str:
    return f"{kind}-{exam.exam_id}-{question_id}".replace("_", "-")


def _score_exam(exam: ExamUnit) -> tuple[int, dict[str, tuple[int, int]]]:
    correct_by_dimension = {dimension: 0 for dimension in RAMA_DIMENSIONS}
    total_by_dimension = {dimension: 0 for dimension in RAMA_DIMENSIONS}
    correct_total = 0

    for question in exam.questions:
        dimension = question.rama_dimension
        total_by_dimension[dimension] += 1
        selected_option = st.session_state.get(
            _widget_key(exam, question.question_id, "answer")
        )
        if selected_option is not None and selected_option == question.correct_option_index:
            correct_total += 1
            correct_by_dimension[dimension] += 1

    score = round(correct_total / len(exam.questions) * 100)
    breakdown = {
        dimension: (correct_by_dimension[dimension], total_by_dimension[dimension])
        for dimension in RAMA_DIMENSIONS
    }
    return score, breakdown


def _render_summary(exam: ExamUnit) -> None:
    score, breakdown = _score_exam(exam)
    with st.container(key="score-card", border=True):
        st.success(f"המבחן הסתיים! הציון שלך: {score} מתוך 100")
        st.subheader("הכוחות שלך בהבנת הנקרא")
        for dimension, (correct, total) in breakdown.items():
            if total:
                percentage = round(correct / total * 100)
                st.markdown(f"**{dimension}:** {correct} מתוך {total} ({percentage}%)")
                st.progress(percentage, text=f"התקדמות במיומנות: {dimension}")
            else:
                st.markdown(f"**{dimension}:** לא הופיעו שאלות במבחן הזה")
        st.markdown("כל הכבוד על המאמץ והחשיבה שלך! 🌟")


def _render_exam(exam: ExamUnit) -> None:
    finished_key = f"finished-{exam.exam_id}"
    is_finished = st.session_state.get(finished_key, False)

    st.header(exam.text_title, text_alignment="right")
    st.caption(f"סוג הטקסט: {exam.text_genre}")
    with st.container(key="reading-card", border=True):
        st.subheader("זמן לקרוא 📖")
        passage_paragraphs = "".join(
            f"<p>{html.escape(paragraph)}</p>"
            for paragraph in exam.passage_text.split("\n\n")
        )
        st.html(f'<div class="passage-body">{passage_paragraphs}</div>')

    answered_count = sum(
        st.session_state.get(_widget_key(exam, question.question_id, "answer")) is not None
        for question in exam.questions
    )
    st.progress(
        answered_count / len(exam.questions),
        text=f"ענית על {answered_count} מתוך {len(exam.questions)} שאלות",
    )

    st.header("שאלות הבנה", text_alignment="right")
    for display_number, question in enumerate(exam.questions, start=1):
        answer_key = _widget_key(exam, question.question_id, "answer")
        checked_key = _widget_key(exam, question.question_id, "checked")
        st.subheader(f"שאלה {display_number}")
        st.markdown(question.question_text, text_alignment="right")
        selected_option = st.radio(
            "בחרי תשובה אחת:",
            options=range(len(question.options)),
            format_func=lambda index, options=question.options: options[index],
            index=None,
            key=answer_key,
            disabled=is_finished,
            persist_state="session",
        )
        checked_option = st.session_state.get(checked_key)
        if st.button(
            "בדוק תשובה ⭐",
            key=_widget_key(exam, question.question_id, "check"),
            disabled=is_finished,
        ):
            if selected_option is None:
                st.warning("בחרי תשובה לפני הבדיקה.")
            else:
                st.session_state[checked_key] = selected_option
                checked_option = selected_option

        if selected_option is not None and checked_option == selected_option:
            with st.container(
                key=_widget_key(exam, question.question_id, "feedback"),
                border=True,
            ):
                if selected_option == question.correct_option_index:
                    st.success(question.correct_explanation)
                else:
                    st.warning(question.wrong_answer_explanations[selected_option])

    if not is_finished and st.button(
        "סיימתי את המבחן! 🏆",
        key=f"finish-{exam.exam_id}",
        type="primary",
    ):
        st.session_state[finished_key] = True
        is_finished = True
        st.balloons()

    if is_finished:
        _render_summary(exam)


def main() -> None:
    st.set_page_config(
        page_title="קוראות, חושבות ומצליחות",
        page_icon="📚",
        layout="centered",
    )
    st.html(
        """
        <style>
        html, body {
            direction: rtl;
            text-align: right;
        }
        h1, h2, h3, p, label {
            text-align: right;
        }
        [role="radiogroup"] {
            direction: rtl;
            align-items: flex-start;
        }
        [role="radiogroup"] label {
            direction: rtl;
            justify-content: flex-start;
            text-align: right;
        }
        .st-key-reading-card {
            background: #fff8e9;
            border: 2px solid #f1d9a8;
            border-radius: 24px;
            box-shadow: 0 8px 22px rgba(110, 76, 130, 0.12);
            padding: 1.15rem 1.35rem;
        }
        .st-key-reading-card .passage-body {
            font-size: 1.12rem;
            line-height: 1.8;
            direction: rtl;
            text-align: right;
        }
        .st-key-reading-card .passage-body p {
            margin: 0 0 1rem 0;
        }
        .st-key-generator-card {
            background: #f7f0ff;
            border: 2px solid #e1cff9;
            border-radius: 24px;
            box-shadow: 0 8px 22px rgba(110, 76, 130, 0.1);
            padding: 1rem 1.2rem;
        }
        .st-key-score-card {
            background: #fff0f7;
            border: 2px solid #f4c8dd;
            border-radius: 24px;
            box-shadow: 0 8px 22px rgba(110, 76, 130, 0.12);
            padding: 1rem 1.25rem;
        }
        [class*="st-key-feedback-"] {
            border-radius: 18px;
            box-shadow: 0 4px 14px rgba(110, 76, 130, 0.08);
        }
        </style>
        """
    )

    st.title("קוראות, חושבות ומצליחות 📚", text_alignment="right")
    st.markdown(
        "היי אלופה! בחרי מבחן מהמאגר או צרי סיפור חדש משלך.",
        text_alignment="right",
    )
    mode = st.segmented_control(
        "איך תרצי ללמוד היום?",
        options=(PRACTICE_MODE, GENERATOR_MODE),
        default=PRACTICE_MODE,
        key="learning-mode",
        width="stretch",
    )

    if mode == PRACTICE_MODE:
        try:
            exams = load_exams()
        except ValueError as error:
            st.error(str(error), title="לא הצלחנו לפתוח את המאגר")
            st.stop()

        exam_by_label = {
            f"{exam.text_title} · {exam.text_genre}": exam
            for exam in exams
        }
        selected_label = st.selectbox(
            "בחרי מבחן לתרגול:",
            options=list(exam_by_label),
            key="practice-exam",
            persist_state="session",
        )
        _render_exam(exam_by_label[selected_label])
        return

    with st.container(key="generator-card", border=True):
        st.subheader("איזה סיפור ניצור היום? ✨")
        selected_topic = st.selectbox(
            "בחרי נושא לסיפור:",
            options=TOPICS,
            key="generation-topic-choice",
        )
        if selected_topic == "נושא חופשי":
            topic = st.text_input(
                "כתבי נושא משלך:",
                max_chars=100,
                placeholder="למשל: רובוטית שעוזרת בגינה",
                key="custom-generation-topic",
            )
        else:
            topic = selected_topic

        create_exam = st.button(
            "צור לי סיפור ומבחן!",
            key="create-ai-exam",
            type="primary",
            width="stretch",
        )

    if create_exam:
        if not topic.strip():
            st.warning("כתבי נושא קצר כדי שנוכל להתחיל.")
        else:
            try:
                with st.spinner("ממציאות סיפור מרתק ומכינות לך שאלות... ✨"):
                    generated_exam = exam_generator.generate_exam(topic)
            except (APIError, RuntimeError, ValueError) as error:
                st.error(
                    f"לא הצלחנו ליצור מבחן כרגע: {error}",
                    title="ננסה שוב עוד מעט?",
                )
            else:
                st.session_state["generated-exam-json"] = (
                    generated_exam.model_dump_json()
                )

    generated_exam_json = st.session_state.get("generated-exam-json")
    if generated_exam_json:
        generated_exam = ExamUnit.model_validate_json(generated_exam_json)
        st.success("הסיפור והמבחן שלך מוכנים. בהצלחה! 🌈")
        _render_exam(generated_exam)


if __name__ == "__main__":
    main()
