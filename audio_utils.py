"""Audio normalization, waveform summarization, and WAV/MP3 export utilities."""

from __future__ import annotations

import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class ExportedAudio:
    """Paths and metadata produced when exporting generated audio."""

    wav_path: Path
    mp3_path: Optional[Path]
    sample_rate: int
    duration_seconds: float
    waveform_peaks: list[float]


def normalize_audio(samples: np.ndarray, target_peak: float = 0.92) -> np.ndarray:
    """Convert arbitrary audio array into finite mono float32 samples scaled safely below clipping."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        # Collapse extra batch/channel dimensions cleanly to mono.
        arr = np.squeeze(arr)
        if arr.ndim > 1:
            axis = 0 if arr.shape[0] <= arr.shape[-1] else -1
            arr = np.mean(arr, axis=axis)

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.size == 0:
        return np.zeros(1, dtype=np.float32)

    # Remove DC offset before peak normalization.
    arr = arr - float(np.mean(arr))
    peak = float(np.max(np.abs(arr)))
    if peak > 1e-6:
        arr = arr * (target_peak / peak)
    return np.clip(arr, -1.0, 1.0).astype(np.float32)


def float_to_pcm16(samples: np.ndarray) -> np.ndarray:
    """Convert [-1.0, 1.0] float32 samples into 16-bit signed PCM integers."""
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16)


def compute_waveform_peaks(samples: np.ndarray, num_bins: int = 80) -> list[float]:
    """Downsample audio amplitude into normalized [0.0, 1.0] peaks for UI visualization."""
    if samples.size == 0 or num_bins <= 0:
        return [0.0] * max(1, num_bins)

    abs_samples = np.abs(samples)
    if abs_samples.size <= num_bins:
        peaks = np.pad(abs_samples, (0, num_bins - abs_samples.size))
    else:
        chunks = np.array_split(abs_samples, num_bins)
        peaks = np.array([float(np.max(chunk)) for chunk in chunks], dtype=np.float32)

    max_peak = float(np.max(peaks)) if peaks.size else 0.0
    if max_peak > 1e-6:
        peaks = peaks / max_peak
    return [round(float(v), 4) for v in peaks]


def save_wav(samples: np.ndarray, sample_rate: int, output_path: Path) -> Path:
    """Write mono 16-bit PCM WAV file using the Python standard library."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pcm = float_to_pcm16(samples)
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return output_path


def _find_ffmpeg_exe() -> Optional[str]:
    """Locate system ffmpeg or bundled imageio-ffmpeg binary if installed."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def can_encode_mp3() -> bool:
    """Return True if MP3 encoding is supported via lameenc or ffmpeg."""
    try:
        import lameenc  # type: ignore  # noqa: F401

        return True
    except Exception:
        return _find_ffmpeg_exe() is not None


def save_mp3(
    samples: np.ndarray,
    sample_rate: int,
    output_path: Path,
    wav_source: Optional[Path] = None,
    bitrate_kbps: int = 192,
) -> Path:
    """Encode mono audio to MP3 using lameenc (preferred) or ffmpeg fallback."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import lameenc  # type: ignore

        pcm = float_to_pcm16(samples)
        encoder = lameenc.Encoder()
        encoder.set_bit_rate(bitrate_kbps)
        encoder.set_in_sample_rate(int(sample_rate))
        encoder.set_channels(1)
        encoder.set_quality(2)
        mp3_bytes = encoder.encode(pcm.tobytes()) + encoder.flush()
        output_path.write_bytes(bytes(mp3_bytes))
        return output_path
    except ImportError:
        pass

    ffmpeg_exe = _find_ffmpeg_exe()
    if not ffmpeg_exe:
        raise RuntimeError(
            "MP3 export requires 'lameenc' or 'ffmpeg'. Install lameenc or use WAV export."
        )

    temp_wav = wav_source
    cleanup_temp = False
    if temp_wav is None or not temp_wav.exists():
        temp_wav = output_path.with_suffix(".tmp.wav")
        save_wav(samples, sample_rate, temp_wav)
        cleanup_temp = True

    try:
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                str(temp_wav),
                "-codec:a",
                "libmp3lame",
                "-b:a",
                f"{bitrate_kbps}k",
                str(output_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    finally:
        if cleanup_temp and temp_wav.exists():
            temp_wav.unlink(missing_ok=True)
    return output_path


def export_audio(
    samples: np.ndarray,
    sample_rate: int,
    output_dir: Path,
    file_stem: str,
    export_mp3: bool = True,
) -> ExportedAudio:
    """Normalize samples and export WAV (always) plus optional MP3."""
    normalized = normalize_audio(samples)
    wav_path = save_wav(normalized, sample_rate, output_dir / f"{file_stem}.wav")

    mp3_path: Optional[Path] = None
    if export_mp3 and can_encode_mp3():
        mp3_path = save_mp3(
            normalized,
            sample_rate,
            output_dir / f"{file_stem}.mp3",
            wav_source=wav_path,
        )

    duration_seconds = round(float(normalized.size) / float(sample_rate), 2)
    peaks = compute_waveform_peaks(normalized)
    return ExportedAudio(
        wav_path=wav_path,
        mp3_path=mp3_path,
        sample_rate=int(sample_rate),
        duration_seconds=duration_seconds,
        waveform_peaks=peaks,
    )
