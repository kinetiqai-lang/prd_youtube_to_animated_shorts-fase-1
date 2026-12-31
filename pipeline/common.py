"""Utilitas bersama: error yang ramah pengguna, ffmpeg, dan JSON atomik."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from pydantic import BaseModel


class PipelineError(Exception):
    """Kegagalan yang bisa dijelaskan ke pengguna, dengan saran perbaikan opsional."""

    def __init__(self, message: str, hint: str | None = None):
        super().__init__(message)
        self.hint = hint


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _run(cmd: list[str], what: str) -> str:
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    except FileNotFoundError:
        raise PipelineError(f"`{cmd[0]}` tidak ditemukan.", "Pasang FFmpeg dan pastikan ada di PATH.") from None
    if done.returncode != 0:
        tail = "\n".join(done.stderr.strip().splitlines()[-3:])
        raise PipelineError(f"{what} gagal: {tail}")
    return done.stdout


def ffmpeg(args: list[str], what: str) -> None:
    _run(["ffmpeg", "-hide_banner", "-v", "error", "-y", *args], what)


def probe(path: Path) -> dict:
    """Durasi container (detik) dan ada/tidaknya stream audio."""
    out = _run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type", "-of", "json", str(path)],
        f"Membaca {path.name}",
    )
    data = json.loads(out)
    return {
        "duration": float(data.get("format", {}).get("duration") or 0.0),
        "has_audio": any(s.get("codec_type") == "audio" for s in data.get("streams", [])),
    }


def write_text(path: Path, text: str) -> None:
    """Tulis lewat file sementara supaya proses yang terputus tidak meninggalkan cache rusak."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_model(path: Path, model: BaseModel) -> None:
    write_text(path, model.model_dump_json(indent=2) + "\n")


def fmt_time(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
