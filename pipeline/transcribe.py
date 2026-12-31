"""Tahap 2: audio.wav -> transcript.json (kata ber-timestamp, pembicara, ucapan)."""
from __future__ import annotations

import re
from pathlib import Path

import soundfile as sf

from .common import PipelineError, log, write_model
from .diarize import Turn, diarize
from .models import SourceInfo, Transcript, Utterance, Word

GAP_SPLIT_SEC = 0.7  # jeda yang memulai ucapan baru
MAX_UTTERANCE_SEC = 15.0  # ucapan tanpa tanda baca dipecah di jeda terbesar
BATCH_SIZE = 8
MIN_SPEECH_RATIO = 0.10  # di bawah ini dianggap bukan konten percakapan
_SENTENCE_END = re.compile(r"[.?!…][\"'”’)]*$")


def ends_sentence(text: str) -> bool:
    return bool(_SENTENCE_END.search(text.strip()))


# --- ASR -------------------------------------------------------------------
def resolve_model(model: str) -> tuple[str, str, str]:
    """(model, device, compute_type). `auto` = turbo: `small` lebih cepat tetapi salah dengar kata kunci."""
    import ctranslate2

    cuda = ctranslate2.get_cuda_device_count() > 0
    if model == "auto":
        model = "large-v3-turbo"
    return (model, "cuda", "float16") if cuda else (model, "cpu", "int8")


def run_asr(audio_wav: Path, model: str, language: str | None) -> tuple[list[Word], str, float]:
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    name, device, compute = resolve_model(model)
    log(f"  faster-whisper {name} ({device}/{compute})")
    try:
        engine = WhisperModel(name, device=device, compute_type=compute)
    except Exception as exc:  # huggingface_hub/ctranslate2 melempar banyak tipe berbeda
        raise PipelineError(
            f"Model Whisper '{name}' tidak bisa dimuat: {str(exc).splitlines()[0][:300]}",
            "Unduhan pertama butuh akses ke huggingface.co. Bisa juga `--asr-model /path/ke/folder-model`.",
        ) from exc

    # Kirim sampel, bukan path: dekoder bawaan faster-whisper 1.2.1 rusak dengan PyAV baru, dan audio sudah 16 kHz.
    samples, _ = sf.read(audio_wav, dtype="float32")
    # Teks disimpan apa adanya (PRD 8): tidak ada normalisasi slang/bahasa daerah.
    # Mode batched 1,8x lebih cepat di CPU dengan WER setara pada audio uji.
    segments, info = BatchedInferencePipeline(engine).transcribe(
        samples, language=language, word_timestamps=True, vad_filter=True, condition_on_previous_text=False,
        batch_size=BATCH_SIZE,
    )
    words: list[Word] = []
    next_report = 0.25
    for seg in segments:
        for w in seg.words or []:
            if w.word.strip():
                words.append(Word(start=round(w.start, 3), end=round(max(w.end, w.start), 3),
                                  text=w.word.strip(), prob=round(w.probability, 3)))
        while info.duration and next_report <= 1 and seg.end / info.duration >= next_report:
            log(f"  Transkrip {next_report:.0%}")
            next_report += 0.25
    return words, info.language, round(info.language_probability, 3)


# --- Pembicara & ucapan ----------------------------------------------------
def assign_speakers(words: list[Word], turns: list[Turn]) -> None:
    """Beri label S1, S2, ... (urut kemunculan) pada tiap kata berdasarkan overlap terbesar."""
    if not turns or not words:
        return
    raw: list[int] = []
    first = 0
    for w in words:
        while first < len(turns) and turns[first].end < w.start - 30:
            first += 1  # turns terurut; 30 dtk longgar untuk giliran panjang yang tumpang tindih
        overlap: dict[int, float] = {}
        nearest, distance = raw[-1] if raw else turns[0].speaker, 1.0
        for t in turns[first:]:
            if t.start > w.end + 1.0:
                break
            shared = min(t.end, w.end) - max(t.start, w.start)
            if shared > 0:
                overlap[t.speaker] = overlap.get(t.speaker, 0.0) + shared
            elif -shared < distance:
                nearest, distance = t.speaker, -shared
        raw.append(max(overlap, key=overlap.__getitem__) if overlap else nearest)

    # Satu kata milik pembicara lain yang menempel pada kalimat hampir selalu galat batas giliran.
    def joined(i: int) -> bool:
        """Kata i-1 dan i ada dalam satu kalimat tanpa jeda."""
        return 0 < i < len(words) and words[i].start - words[i - 1].end < 0.2 and not ends_sentence(words[i - 1].text)

    for i in range(len(raw)):
        before, after = joined(i), joined(i + 1)
        if (before and raw[i - 1] == raw[i]) or (after and raw[i + 1] == raw[i]):
            continue
        if before:
            raw[i] = raw[i - 1]
        elif after:
            raw[i] = raw[i + 1]

    labels: dict[int, str] = {}
    for w, speaker in zip(words, raw, strict=True):
        w.speaker = labels.setdefault(speaker, f"S{len(labels) + 1}")


def _split_long(words: list[Word]) -> list[list[Word]]:
    if len(words) < 2 or words[-1].end - words[0].start <= MAX_UTTERANCE_SEC:
        return [words]
    cut = max(range(1, len(words)), key=lambda i: (words[i].start - words[i - 1].end, -abs(i - len(words) / 2)))
    return _split_long(words[:cut]) + _split_long(words[cut:])


def build_utterances(words: list[Word]) -> list[Utterance]:
    """Ucapan = potongan yang aman dijadikan batas clip: ganti pembicara, akhir kalimat, atau jeda."""
    groups: list[list[Word]] = []
    for w in words:
        prev = groups[-1][-1] if groups else None
        gap = w.start - prev.end if prev else 0.0
        if (
            prev is None
            or w.speaker != prev.speaker
            or gap >= GAP_SPLIT_SEC
            # huruf kecil tanpa jeda sesudah titik = singkatan ("dr. budi"), bukan akhir kalimat
            or (ends_sentence(prev.text) and (gap >= 0.25 or not w.text[:1].islower()))
        ):
            groups.append([w])
        else:
            groups[-1].append(w)
    pieces = [piece for g in groups for piece in _split_long(g)]
    return [
        Utterance(id=f"u{i:04d}", start=p[0].start, end=p[-1].end, speaker=p[0].speaker,
                  text=" ".join(w.text for w in p), words=p)
        for i, p in enumerate(pieces, 1)
    ]


def transcribe(
    source: SourceInfo,
    cache_root: Path,
    models_dir: Path,
    *,
    asr_model: str = "auto",
    language: str | None = None,
    num_speakers: int | None = None,
    with_diarization: bool = True,
    force: bool = False,
) -> tuple[Transcript, Path]:
    name = resolve_model(asr_model)[0]
    # Opsi yang mengubah isi transkrip ikut menentukan nama cache.
    speakers = f"spk{num_speakers or 'auto'}" if with_diarization else "nospk"
    key = re.sub(r"[^A-Za-z0-9.-]+", "-", f"{name}.{language or 'auto'}.{speakers}").strip("-")
    path = cache_root / source.video_id / f"transcript.{key}.json"
    if path.exists() and not force:
        log(f"  Cache: {path}")
        transcript = Transcript.model_validate_json(path.read_text(encoding="utf-8"))
    else:
        audio = Path(source.audio_path)
        words, lang, lang_prob = run_asr(audio, asr_model, language)
        if words and with_diarization:
            assign_speakers(words, diarize(audio, models_dir, num_speakers))
        spoken = sum(w.end - w.start for w in words)
        transcript = Transcript(
            video_id=source.video_id,
            language=lang,
            language_prob=lang_prob,
            asr_model=name,
            diarized=with_diarization,
            speakers=sorted({w.speaker for w in words if w.speaker}, key=lambda s: int(s[1:])),
            duration_sec=source.duration_sec,
            speech_ratio=round(spoken / source.duration_sec, 3),
            mean_word_prob=round(sum(w.prob for w in words) / len(words), 3) if words else 0.0,
            utterances=build_utterances(words),
        )
        write_model(path, transcript)

    if not transcript.utterances:
        raise PipelineError("Tidak ada ucapan yang terdeteksi di video ini.", "Pakai video yang berisi percakapan.")
    if transcript.speech_ratio < MIN_SPEECH_RATIO:
        log(f"  PERINGATAN: ucapan hanya {transcript.speech_ratio:.0%} dari durasi; mungkin didominasi musik.")
    return transcript, path
