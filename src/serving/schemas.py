from __future__ import annotations

from pydantic import BaseModel


class PromptOut(BaseModel):
    id: str
    text: str


class PhoneFeedback(BaseModel):
    phone: str
    start: float
    end: float
    score: float
    mispronunciation_probability: float
    flagged: bool


class WordFeedback(BaseModel):
    text: str
    start: float
    end: float
    accuracy: float
    phones: list[PhoneFeedback]


class SentenceScores(BaseModel):
    accuracy: float
    fluency: float
    prosodic: float
    total: float


class Timings(BaseModel):
    decode_s: float
    align_s: float
    score_s: float


class Assessment(BaseModel):
    prompt_id: str
    duration_s: float
    sentence: SentenceScores
    words: list[WordFeedback]
    warnings: list[str]
    timings: Timings


class Health(BaseModel):
    status: str
    model: str


class ErrorBody(BaseModel):
    error: str
    message: str
