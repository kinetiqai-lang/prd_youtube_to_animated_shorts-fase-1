#!/usr/bin/env python3
"""CLI yt-animated-shorts. Fase 1: `mine` = ingest -> transkrip -> pilih clip -> preview."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pipeline.common import PipelineError, fmt_time, log
from pipeline.models import MAX_CLIP_SEC, MIN_CLIP_SEC, CandidatesFile, MiningRequest

ROOT = Path(__file__).resolve().parent
VIBES = {
    "lucu": "funny", "seram": "scary", "debat": "debate",
    "funny": "funny", "scary": "scary", "debate": "debate", "relatable": "relatable", "auto": "auto",
}
RIGHTS = {"1": "own", "2": "licensed", "3": "cc"}
DISCLAIMER = """\
HAK CIPTA: tool ini memakai audio asli video. Proses hanya materi milikmu, yang kamu punya izinnya,
atau yang berlisensi Creative Commons. Kamu bertanggung jawab atas konten yang dipublikasikan."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cli.py", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("mine", help="cari clip terbaik dari satu video",
                       formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("source", help="URL video YouTube atau path file video/audio lokal")
    p.add_argument("--vibe", choices=sorted(VIBES), default="auto", help="jenis momen yang dicari")
    p.add_argument("--min", type=float, default=30, metavar="DTK", help="target durasi minimum")
    p.add_argument("--max", type=float, default=120, metavar="DTK", help="durasi maksimum")
    p.add_argument("--count", type=int, default=3, choices=range(1, 6), help="jumlah kandidat")
    p.add_argument("--style", choices=["vector_podcast", "indie_sketch"], default="vector_podcast",
                   help="preset animasi, dicatat untuk fase berikutnya")
    p.add_argument("--rights", choices=["own", "licensed", "cc"],
                   help="dasar hak pakai: milik sendiri, berizin, atau Creative Commons (ditanya bila kosong)")

    asr = p.add_argument_group("transkrip")
    asr.add_argument("--lang", default="auto", help="kode bahasa Whisper, mis. id, jw, en")
    asr.add_argument("--asr-model", default="auto", help="nama/path model faster-whisper; auto = large-v3-turbo; small lebih cepat")
    asr.add_argument("--speakers", type=int, metavar="N", help="jumlah pembicara bila sudah diketahui")
    asr.add_argument("--no-diarize", action="store_true", help="lewati identifikasi pembicara")

    llm = p.add_argument_group("pemilihan clip")
    llm.add_argument("--selector", choices=["api", "manual"], default="api",
                     help="api = Claude API; manual = lewat file, bisa diisi sesi Claude Code tanpa API key")
    llm.add_argument("--model", help="model Claude; default claude-opus-5-6 atau $CLAUDE_MODEL")
    llm.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], default="medium",
                     help="kedalaman analisis Claude")

    misc = p.add_argument_group("lainnya")
    misc.add_argument("--cookies-from-browser", metavar="BROWSER", help="untuk video terbatas umur / verifikasi bot")
    misc.add_argument("--max-source-min", type=float, default=180, metavar="MENIT", help="batas durasi sumber")
    misc.add_argument("--force", choices=["ingest", "transcribe", "select"], help="ulangi dari tahap ini, abaikan cache")
    misc.add_argument("--cache-dir", type=Path, default=ROOT / "cache")
    misc.add_argument("--output-dir", type=Path, default=ROOT / "output")
    misc.add_argument("--models-dir", type=Path, default=ROOT / "models")
    return parser


def confirm_rights(given: str | None) -> str:
    log(DISCLAIMER + "\n")
    if given:
        return given
    if not sys.stdin.isatty():
        raise PipelineError("Dasar hak pakai belum disebutkan.", "Tambahkan `--rights own`, `licensed`, atau `cc`.")
    log("Dasar hak pakai video ini?  1) milik sendiri  2) punya izin  3) Creative Commons")
    choice = input("Pilih 1/2/3 (lainnya = batal): ").strip()
    if choice not in RIGHTS:
        raise PipelineError("Dibatalkan.")
    return RIGHTS[choice]


def print_summary(result: CandidatesFile, path: Path) -> None:
    for c in result.candidates:
        r = c.clip_range
        print(f"\n[{c.id}] {c.title}   skor {c.score:.1f} | {c.vibe} | "
              f"{fmt_time(r.start_sec)}-{fmt_time(r.end_sec)} ({c.duration_sec:.0f} dtk)")
        print(f"  Hook     : {c.hook.text}\n  Setup    : {c.setup}\n  Punchline: {c.punchline.text}")
        print(f"  Alasan   : {c.reason}\n  Preview  : {path.parent / (c.preview_audio or '')}")
        for w in c.warnings:
            print(f"  ! {w}")
    if len(result.candidates) < result.request.count:
        print(f"\nHanya {len(result.candidates)} dari {result.request.count} kandidat yang layak.")
    print(f"\nTersimpan: {path}")


def mine(args: argparse.Namespace) -> None:
    if not MIN_CLIP_SEC <= args.min < args.max <= MAX_CLIP_SEC:
        raise PipelineError(f"Durasi harus {MIN_CLIP_SEC:.0f} <= --min < --max <= {MAX_CLIP_SEC:.0f}.")
    rights = confirm_rights(args.rights)

    # Impor berat ditunda supaya --help dan validasi argumen langsung merespons.
    from pipeline.ingest import ingest
    from pipeline.select_clips import DEFAULT_MODEL, select_clips
    from pipeline.transcribe import transcribe

    log("[1/3] Ingest")
    source = ingest(args.source, args.cache_dir, rights, max_source_min=args.max_source_min,
                    cookies_from_browser=args.cookies_from_browser, force=args.force == "ingest")
    log(f"  {source.title} ({fmt_time(source.duration_sec)})")

    log("[2/3] Transkrip & pembicara")
    transcript, transcript_path = transcribe(
        source, args.cache_dir, args.models_dir, asr_model=args.asr_model,
        language=None if args.lang == "auto" else args.lang, num_speakers=args.speakers,
        with_diarization=not args.no_diarize, force=args.force in {"ingest", "transcribe"},
    )
    log(f"  Bahasa {transcript.language}, {len(transcript.speakers) or '?'} pembicara, {len(transcript.utterances)} ucapan")

    log("[3/3] Pilih clip")
    request = MiningRequest(vibe=VIBES[args.vibe], min_sec=args.min, max_sec=args.max,
                            count=args.count, style_preset=args.style)
    result, path = select_clips(
        source, transcript, transcript_path, request, args.cache_dir, args.output_dir, selector=args.selector,
        model=args.model or DEFAULT_MODEL, effort=args.effort, force=args.force is not None,
    )
    print_summary(result, path)


def main() -> int:
    args = build_parser().parse_args()
    try:
        mine(args)
    except PipelineError as exc:
        log(f"\nGAGAL: {exc}")
        if exc.hint:
            log(f"Saran: {exc.hint}")
        return 1
    except KeyboardInterrupt:
        log("\nDihentikan.")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
