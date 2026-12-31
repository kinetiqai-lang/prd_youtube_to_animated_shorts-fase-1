"""Kontrak data antar tahap Fase 1. Semua waktu dalam detik terhadap awal video sumber."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Vibe = Literal["funny", "scary", "debate", "relatable"]
VibeRequest = Literal["funny", "scary", "debate", "relatable", "auto"]
StylePreset = Literal["vector_podcast", "indie_sketch"]
Rights = Literal["own", "licensed", "cc"]

MIN_CLIP_SEC = 15.0  # FR-1
MAX_CLIP_SEC = 120.0  # FR-1


# --- source.json -----------------------------------------------------------
class SourceInfo(BaseModel):
    video_id: str
    source_url: str | None = None  # None untuk file lokal
    title: str
    uploader: str | None = None
    duration_sec: float
    license: str | None = None
    rights: Rights
    media_path: str  # media asli, dipakai untuk memotong preview berkualitas penuh
    audio_path: str  # 16 kHz mono, dipakai ASR/diarization/analisis jeda


# --- transcript.json -------------------------------------------------------
class Word(BaseModel):
    start: float
    end: float
    text: str  # mentah dari ASR, termasuk slang dan code-switching
    prob: float
    speaker: str | None = None


class Utterance(BaseModel):
    id: str
    start: float
    end: float
    speaker: str | None
    text: str
    words: list[Word]


class Transcript(BaseModel):
    video_id: str
    language: str
    language_prob: float
    asr_model: str
    diarized: bool
    speakers: list[str]
    duration_sec: float
    speech_ratio: float  # porsi durasi yang berisi ucapan
    mean_word_prob: float
    utterances: list[Utterance]


# --- keluaran LLM ----------------------------------------------------------
class ClipScores(BaseModel):
    hook: int = Field(description="1-10: seberapa kuat 3 detik pertama menahan orang untuk tidak scroll")
    payoff: int = Field(description="1-10: seberapa kuat punchline/twist/rebuttal di akhir")
    standalone: int = Field(description="1-10: seberapa bisa dipahami tanpa menonton video aslinya")
    visual: int = Field(description="1-10: seberapa mudah dijadikan visual gag animasi")


class LLMClip(BaseModel):
    title: str = Field(description="Judul pendek, dalam bahasa transkrip")
    vibe: Vibe
    start_utterance: str = Field(description="ID ucapan pertama clip, contoh u0012")
    end_utterance: str = Field(description="ID ucapan terakhir clip, termasuk reaksi singkat bila memperkuat")
    hook_utterance: str = Field(description="ID ucapan yang menjadi hook")
    punchline_utterance: str = Field(description="ID ucapan yang menjadi punchline/twist/rebuttal penentu")
    hook: str = Field(description="Apa hook-nya, satu kalimat")
    setup: str = Field(description="Apa setup-nya, satu kalimat")
    punchline: str = Field(description="Apa punchline-nya, satu kalimat")
    reason: str = Field(description="Kenapa segmen ini dipilih, 1-2 kalimat")
    scores: ClipScores


class LLMSelection(BaseModel):
    clips: list[LLMClip] = Field(description="Dari yang terbaik. Kosong bila tidak ada yang layak.")


# --- candidates.json -------------------------------------------------------
class ClipRange(BaseModel):
    """Bentuknya sama dengan `clip_range` di beat_sheet.json (PRD bagian 6)."""

    start_sec: float
    end_sec: float
    vibe: Vibe


class Beat(BaseModel):
    text: str
    utterance: str
    at_sec: float


class Boundary(BaseModel):
    start_clean: bool
    end_clean: bool


class Candidate(BaseModel):
    id: str
    rank: int
    title: str
    vibe: Vibe
    score: float  # 0-10
    scores: ClipScores
    clip_range: ClipRange
    duration_sec: float
    first_utterance: str
    last_utterance: str
    speakers: list[str]
    hook: Beat
    setup: str
    punchline: Beat
    reason: str
    boundary: Boundary
    preview_audio: str | None = None  # relatif terhadap folder candidates.json
    warnings: list[str] = []


class Rejected(BaseModel):
    title: str
    reason: str


class MiningRequest(BaseModel):
    vibe: VibeRequest
    min_sec: float
    max_sec: float
    count: int
    style_preset: StylePreset


class CandidatesFile(BaseModel):
    schema_version: int = 1
    source: SourceInfo
    transcript_path: str
    request: MiningRequest
    selector: str  # nama model, atau "manual"
    candidates: list[Candidate]
    rejected: list[Rejected]
