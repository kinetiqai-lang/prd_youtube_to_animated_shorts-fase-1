# yt-animated-shorts

Mengubah satu video panjang menjadi kandidat animasi vertikal 9:16. Saat ini berisi **Fase 1** dari PRD:
ingest, transkrip + pembicara, dan pemilihan clip.

| Fase | Isi | Status |
| :--- | :--- | :--- |
| 1 | `cli.py mine` menghasilkan `candidates.json` + `ref_clip.wav` | Selesai |
| 2 | `pipeline/plan_beats.py` menghasilkan `beat_sheet.json` | Belum |
| 3 | `renderer/` (Remotion) | Belum |
| 4 | Loudnorm, ducking, safe zone, batch export | Belum |

## Pasang

Butuh Python 3.11+, [uv](https://docs.astral.sh/uv/), FFmpeg, dan Deno atau Node.js 22+ (dipakai yt-dlp untuk YouTube).

```bash
uv sync
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

Pemakaian pertama mengunduh model Whisper (Hugging Face, sekitar 1,6 GB) dan model diarization (GitHub, sekitar 35 MB, ke `models/`).

## Pakai

```bash
uv run cli.py mine "https://www.youtube.com/watch?v=..." --vibe lucu --rights own
uv run cli.py mine rekaman.mp4 --vibe auto --min 30 --max 90 --count 3 --rights licensed
```

`--rights` wajib karena audio asli dipakai: `own` (milik sendiri), `licensed` (punya izin), atau `cc`
(Creative Commons, dicocokkan dengan metadata YouTube). Semua opsi: `uv run cli.py mine --help`.

**Tanpa API key:** tambahkan `--selector manual`. CLI menulis `selection_request.<hash>.md`; minta Claude Code
membacanya dan menulis `selection.<hash>.json`, lalu jalankan perintah yang sama sekali lagi.

## Keluaran

```text
output/<video_id>/
├── candidates.json      # kandidat terurut, skor, hook/setup/punchline, alasan, clip_range
├── c1/ref_clip.wav      # preview audio asli, 48 kHz stereo
└── c2/ref_clip.wav
cache/<video_id>/        # media, audio.wav 16 kHz, transcript.*.json, selection.*.json
```

Menjalankan ulang memakai cache. `--force ingest|transcribe|select` mengulang mulai dari tahap itu.

## Kecepatan

Diukur di CPU 4 core; dengan GPU NVIDIA transkrip berjalan di GPU secara otomatis.

| Tahap | Waktu per 1 jam video (perkiraan dari audio 2,5-20 menit) |
| :--- | :--- |
| Transkrip `large-v3-turbo` (default) | 12 menit |
| Transkrip `--asr-model small` | 7 menit, lebih sering salah dengar |
| Pembicara (`--no-diarize` untuk melewati) | 6 menit |

## Cara kerja

1. **Ingest** memeriksa durasi, status live, dan lisensi sebelum mengunduh audio.
2. **Transkrip** memakai faster-whisper dengan timestamp per kata. Teks disimpan mentah, slang tidak dinormalkan.
   Pembicara diberi label `S1`, `S2`, ... oleh sherpa-onnx secara lokal.
3. **Pemilihan** dilakukan Claude, tetapi Claude hanya menunjuk ID ucapan. Waktu potong dihitung dari jeda nyata di
   audio. Clip yang melanggar durasi, tumpang tindih, atau minim ucapan dilewati, lalu diganti cadangan.

Kandidat dengan `boundary.*_clean: false` atau isi di `warnings` sebaiknya didengarkan dulu.

## Tes

```bash
uv run pytest
```

Tes tidak butuh internet maupun API key.
