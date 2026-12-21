import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class QuestionItem(BaseModel):
    question_id: str = Field(min_length=1)
    question_text: str = Field(min_length=1)
    rama_dimension: Literal["איתור מידע", "פרשנות והיסק", "הערכה וביקורת"]
    options: list[str] = Field(min_length=4, max_length=4)
    correct_option_index: int = Field(ge=0, le=3)
    correct_explanation: str = Field(min_length=1)
    wrong_answer_explanations: list[str] = Field(min_length=4, max_length=4)

    @field_validator("options")
    @classmethod
    def options_must_be_distinct(cls, options: list[str]) -> list[str]:
        if any(not option.strip() for option in options):
            raise ValueError("Answer options must not be empty")
        normalized = {" ".join(option.split()).casefold() for option in options}
        if len(normalized) != 4:
            raise ValueError("The four answer options must be distinct")
        return options


class ExamUnit(BaseModel):
    exam_id: str = Field(min_length=1, description="Source filename stem shared by the _T and _Q PDFs")
    text_title: str = Field(min_length=1)
    text_genre: Literal["סיפורי", "מידעי", "טיעוני"]
    passage_text: str = Field(
        min_length=1,
        description=(
            "Clean Hebrew passage without margin line numbers; preserve paragraph boundaries "
            "using blank lines (\\n\\n)."
        ),
    )
    questions: list[QuestionItem] = Field(min_length=5)

    @field_validator("passage_text")
    @classmethod
    def normalize_passage_paragraphs(cls, passage_text: str) -> str:
        normalized = passage_text.replace("\r\n", "\n").replace("\r", "\n")
        paragraphs = [
            " ".join(
                " ".join(line.split())
                for line in paragraph.splitlines()
                if line.strip()
            )
            for paragraph in re.split(r"\n\s*\n+", normalized)
        ]
        return "\n\n".join(paragraph for paragraph in paragraphs if paragraph)

    @model_validator(mode="after")
    def question_ids_must_be_unique(self) -> "ExamUnit":
        question_ids = [question.question_id for question in self.questions]
        if len(question_ids) != len(set(question_ids)):
            raise ValueError("Question IDs must be unique within an exam")
        return self
