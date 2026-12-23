"""
convert_audio.py
Convert all MP3/MP4 files under this audio folder to WAV
(16 kHz mono, 16-bit PCM) for wav2vec2/ASR training.

Features:
- ffmpeg preflight check
- Case-insensitive MP3/MP4 discovery
- Temp-file-safe writes (atomic replace)
- Resume-safe behavior (skip already-valid WAV outputs)
- Cleaner logging and CSV error report

Usage:
  python convert_audio.py

Optional env vars:
  MAX_WORKERS=3
"""

from __future__ import annotations

import csv
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List


# Input is the folder containing this script (place script inside .../AphasiaBank/audio)
AUDIO_ROOT = Path(__file__).resolve().parent
# Write WAVs to sibling folder .../AphasiaBank/wav, mirroring AUDIO_ROOT structure
WAV_ROOT = AUDIO_ROOT.parent / "wav"
TARGET_SR = 16000
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "3"))
ERROR_CSV = Path(__file__).resolve().parent / "conversion_errors.csv"
FFMPEG_EXE: str | None = None


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def check_ffmpeg() -> None:
    ffmpeg = resolve_ffmpeg_executable()
    if not ffmpeg:
        raise RuntimeError(
            "ffmpeg not found on PATH. Install it first (e.g., winget install ffmpeg)."
        )

    # Validate ffmpeg is runnable.
    proc = subprocess.run(
        [ffmpeg, "-version"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg exists but failed to run. Check your installation.")


def resolve_ffmpeg_executable() -> str | None:
    # First try normal PATH resolution.
    exe = shutil.which("ffmpeg")
    if exe:
        return exe

    if platform.system().lower() != "windows":
        return None

    # Fallbacks for Windows when PATH isn't refreshed in current shell.
    local = Path(os.environ.get("LOCALAPPDATA", ""))
    user = Path.home()
    program_data = Path(os.environ.get("ProgramData", r"C:\ProgramData"))

    direct_candidates = [
        local / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe",
        program_data / "chocolatey" / "bin" / "ffmpeg.exe",
        user / "scoop" / "shims" / "ffmpeg.exe",
    ]
    for c in direct_candidates:
        if c.exists():
            return str(c)

    # WinGet often installs under a versioned package folder.
    winget_packages = local / "Microsoft" / "WinGet" / "Packages"
    if winget_packages.exists():
        hits = list(winget_packages.rglob("ffmpeg.exe"))
        if hits:
            # Prefer typical ffmpeg .../bin/ffmpeg.exe layout.
            hits.sort(key=lambda p: ("\\bin\\" not in str(p).lower(), len(str(p))))
            return str(hits[0])

    # Scoop apps fallback.
    scoop_apps = user / "scoop" / "apps"
    if scoop_apps.exists():
        hits = list(scoop_apps.rglob("ffmpeg.exe"))
        if hits:
            hits.sort(key=lambda p: len(str(p)))
            return str(hits[0])

    return None


def try_install_ffmpeg_windows() -> bool:
    """Try to install ffmpeg on Windows using common package managers."""
    if platform.system().lower() != "windows":
        return False

    install_steps = [
        [
            "winget",
            "install",
            "--id",
            "Gyan.FFmpeg",
            "-e",
            "--accept-source-agreements",
            "--accept-package-agreements",
        ],
        ["winget", "install", "ffmpeg", "--accept-source-agreements", "--accept-package-agreements"],
        ["choco", "install", "ffmpeg", "-y"],
        ["scoop", "install", "ffmpeg"],
    ]

    for cmd in install_steps:
        tool = cmd[0]
        if shutil.which(tool) is None:
            continue

        logging.info("Attempting ffmpeg install via: %s", " ".join(cmd))
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, check=False)
            if proc.returncode == 0:
                # Refresh PATH from common install locations for current process.
                maybe_paths = [
                    Path.home() / "scoop" / "shims",
                    Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Links",
                    Path("C:/ProgramData/chocolatey/bin"),
                ]
                current_path = os.environ.get("PATH", "")
                for p in maybe_paths:
                    if p.exists() and str(p) not in current_path:
                        os.environ["PATH"] = f"{p};{os.environ.get('PATH', '')}"

                if resolve_ffmpeg_executable():
                    logging.info("ffmpeg installed successfully using %s", tool)
                    return True

                # Even if PATH is stale, some installers succeed but require new shell.
                logging.info("Install command succeeded, rechecking ffmpeg availability...")
                if resolve_ffmpeg_executable():
                    return True
            else:
                # Some package managers may return non-zero for "already installed" states.
                if resolve_ffmpeg_executable():
                    logging.info("ffmpeg already available after %s attempt", tool)
                    return True

        except Exception as exc:
            logging.warning("Install attempt failed with %s: %s", tool, exc)

    return False


def ensure_ffmpeg_available() -> None:
    """Ensure ffmpeg is available, attempting auto-install on Windows if missing."""
    global FFMPEG_EXE
    try:
        check_ffmpeg()
        FFMPEG_EXE = resolve_ffmpeg_executable()
        return
    except Exception as first_err:
        logging.warning("ffmpeg pre-check failed: %s", first_err)

    if platform.system().lower() == "windows":
        logging.info("ffmpeg not found. Attempting automatic installation...")
        installed = try_install_ffmpeg_windows()
        if installed:
            check_ffmpeg()
            FFMPEG_EXE = resolve_ffmpeg_executable()
            return

    raise RuntimeError(
        "ffmpeg is not available and automatic installation failed. "
        "Install manually and rerun: winget install Gyan.FFmpeg"
    )


def discover_audio_files(root: Path) -> List[Path]:
    # Case-insensitive match for supported source extensions.
    allowed = {".mp3", ".mp4"}
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in allowed)


def is_valid_target_wav(path: Path, target_sr: int) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False

    try:
        with wave.open(str(path), "rb") as wf:
            return (
                wf.getnchannels() == 1
                and wf.getframerate() == target_sr
                and wf.getsampwidth() == 2
                and wf.getnframes() > 0
            )
    except Exception:
        return False


def run_ffmpeg_wav(src_path: Path, wav_out: Path) -> None:
    wav_out.parent.mkdir(parents=True, exist_ok=True)

    # Temp-file-safe write in the same directory, then atomic replace.
    with tempfile.NamedTemporaryFile(
        prefix=f".{wav_out.stem}.",
        suffix=".tmp.wav",
        dir=str(wav_out.parent),
        delete=False,
    ) as tmp:
        tmp_path = Path(tmp.name)

    ffmpeg = FFMPEG_EXE or resolve_ffmpeg_executable() or "ffmpeg"
    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src_path),
        "-map",
        "0:a:0",
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(TARGET_SR),
        "-ac",
        "1",
        str(tmp_path),
    ]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, check=False)
        if proc.returncode != 0:
            err = (proc.stderr or "ffmpeg failed").strip()
            raise RuntimeError(err[-500:])

        if not is_valid_target_wav(tmp_path, TARGET_SR):
            raise RuntimeError("Generated WAV failed validation (expected mono 16kHz PCM16).")

        tmp_path.replace(wav_out)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def convert(src_path: Path) -> Dict[str, str]:
    rel = src_path.relative_to(AUDIO_ROOT)
    wav_out = WAV_ROOT / rel.parent / f"{src_path.stem}.wav"

    result: Dict[str, str] = {
        "file": str(rel),
        "wav": str(wav_out),
        "status": "",
        "error": "",
    }

    try:
        if is_valid_target_wav(wav_out, TARGET_SR):
            result["status"] = "skipped_existing_valid"
            return result

        run_ffmpeg_wav(src_path, wav_out)
        result["status"] = "converted"
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = str(exc)

    return result


def write_error_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "wav", "status", "error"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    setup_logging()

    try:
        ensure_ffmpeg_available()
    except Exception as exc:
        logging.error("Preflight failed: %s", exc)
        return 2

    audio_files = discover_audio_files(AUDIO_ROOT)
    discovered_total = len(audio_files)

    if discovered_total == 0:
        logging.warning("No MP3/MP4 files found under: %s", AUDIO_ROOT)
        return 1

    # Resolve collisions where foo.mp3 and foo.mp4 map to the same foo.wav.
    # Keep one source per target (prefer .mp4 over .mp3).
    ext_priority = {".mp4": 0, ".mp3": 1}
    selected_by_target: Dict[Path, Path] = {}
    dropped_duplicates = 0

    for src in audio_files:
        rel = src.relative_to(AUDIO_ROOT)
        target = WAV_ROOT / rel.parent / f"{src.stem}.wav"
        prev = selected_by_target.get(target)
        if prev is None:
            selected_by_target[target] = src
            continue

        prev_rank = ext_priority.get(prev.suffix.lower(), 9)
        new_rank = ext_priority.get(src.suffix.lower(), 9)
        if new_rank < prev_rank:
            selected_by_target[target] = src
        dropped_duplicates += 1

    selected_sources = sorted(selected_by_target.values())
    total = len(selected_sources)

    logging.info("Found %d source files (.mp3/.mp4) under %s", discovered_total, AUDIO_ROOT)
    if dropped_duplicates:
        logging.info(
            "Detected %d same-name collisions (.mp3/.mp4 -> same .wav); using preferred source per target",
            dropped_duplicates,
        )
    logging.info("WAV output root: %s", WAV_ROOT)
    logging.info("Workers: %d", MAX_WORKERS)

    converted = 0
    skipped = 0
    failed = 0
    error_rows: List[Dict[str, str]] = []

    t0 = time.time()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(convert, p): p for p in selected_sources}
        for idx, fut in enumerate(as_completed(futures), start=1):
            res = fut.result()
            status = res["status"]

            if status == "converted":
                converted += 1
                logging.info("[%d/%d] converted: %s", idx, total, res["file"])
            elif status == "skipped_existing_valid":
                skipped += 1
                logging.info("[%d/%d] skipped:   %s", idx, total, res["file"])
            else:
                failed += 1
                error_rows.append(res)
                logging.error("[%d/%d] failed:    %s | %s", idx, total, res["file"], res["error"])

    total_min = (time.time() - t0) / 60

    logging.info("=" * 60)
    logging.info("Summary: converted=%d skipped=%d failed=%d total=%d", converted, skipped, failed, total)
    logging.info("Total time: %.1f minutes", total_min)

    if error_rows:
        write_error_csv(ERROR_CSV, error_rows)
        logging.info("Wrote error report CSV: %s", ERROR_CSV)
        return 3

    # Ensure stale CSV from previous failed run is removed when all good.
    if ERROR_CSV.exists():
        ERROR_CSV.unlink(missing_ok=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
