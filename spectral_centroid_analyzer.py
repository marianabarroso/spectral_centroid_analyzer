"""
Computes and visualizes the spectral centroid overlaid on a log-scale
spectrogram for one or more audio files.

The spectral centroid is the frequency-weighted mean of the power spectrum
at each time frame. It is commonly used as a timbral descriptor: signals
with energy concentrated in higher frequencies (e.g., bright cymbals) yield
a higher centroid than signals dominated by low frequencies (e.g., bass).

Pipeline
--------
For each WAV file found in the input directory:

  1. Load the audio signal (resampled to 44.1 kHz, mono, first 10 s).
  2. Compute the Short-Time Fourier Transform (STFT) magnitude spectrogram.
  3. Compute the per-frame spectral centroid.
  4. Display the log-scaled spectrogram with the centroid curve overlaid.
  5. Optionally save the figure to disk.

Command-line usage
------------------
::

    python spectral_centroid_analyzer.py --input_dir ./audio
    python spectral_centroid_analyzer.py --input_dir ./audio --save_figures
    python spectral_centroid_analyzer.py --input_dir ./audio --duration 20 --sr 48000
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import librosa
import librosa.display
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


# ---------------------------------------------------------------------------
# Analysis constants
# ---------------------------------------------------------------------------

#: Default sample rate for loading audio. All files are resampled to this
#: value to ensure consistent STFT frame sizes across sources.
DEFAULT_SAMPLE_RATE: int = 44_100

#: Maximum duration (seconds) loaded from each file. Keeps memory usage
#: bounded when processing long recordings.
DEFAULT_DURATION_S: float = 10.0

#: Lowest frequency displayed on the spectrogram Y-axis (Hz).
FREQ_MIN_HZ: float = 20.0

#: Highest frequency displayed on the spectrogram Y-axis (Hz).
FREQ_MAX_HZ: float = 20_000.0

#: Frequency ticks shown on the Y-axis (standard 1/1-octave band centres).
FREQ_TICKS_HZ: list[int] = [31, 63, 125, 250, 500, 1_000, 2_000, 4_000, 8_000, 16_000]

# ---------------------------------------------------------------------------
# Plot style constants
# ---------------------------------------------------------------------------
FONT_SIZE_TITLE: int  = 13
FONT_SIZE_LABEL: int  = 11
FONT_SIZE_TICKS: int  = 10
FONT_SIZE_LEGEND: int = 10

CENTROID_COLOR:     str   = "yellow"
CENTROID_LINEWIDTH: float = 1.8
COLORBAR_FORMAT:    str   = "%+2.0f dB"


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class CentroidResult:
    """Stores the analysis output for a single audio file.

    Attributes
    ----------
    filename : str
        Name of the processed audio file (without directory path).
    mean_centroid_hz : float
        Time-averaged spectral centroid in Hz.
    centroid_curve : np.ndarray
        Per-frame spectral centroid values in Hz, shape (n_frames,).
    sample_rate : int
        Sample rate used for analysis (Hz).
    duration_s : float
        Actual duration of the loaded audio segment in seconds.
    """
    filename:         str
    mean_centroid_hz: float
    centroid_curve:   np.ndarray
    sample_rate:      int
    duration_s:       float

    def __str__(self) -> str:
        return (
            f"{self.filename:<45s}  "
            f"mean centroid: {self.mean_centroid_hz:>8.1f} Hz  |  "
            f"duration: {self.duration_s:.2f} s"
        )


# ---------------------------------------------------------------------------
# Core analysis function
# ---------------------------------------------------------------------------

def analyze_file(
    path: Path,
    sample_rate: int   = DEFAULT_SAMPLE_RATE,
    duration_s:  float = DEFAULT_DURATION_S,
) -> tuple[CentroidResult, np.ndarray, np.ndarray]:
    """Load a WAV file and compute its STFT spectrogram and spectral centroid.

    Parameters
    ----------
    path : Path
        Path to the input WAV file.
    sample_rate : int, optional
        Target sample rate for resampling.
    duration_s : float, optional
        Maximum duration to load in seconds.

    Returns
    -------
    result : CentroidResult
        Summary statistics for the file.
    S_db : np.ndarray
        STFT magnitude spectrogram converted to dB, shape (n_bins, n_frames).
    centroid_hz : np.ndarray
        Per-frame spectral centroid in Hz, shape (n_frames,).

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    RuntimeError
        If the audio signal is silent or too short for analysis.
    """
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    # Load audio: resample to target SR, collapse to mono, crop to duration.
    signal, sr = librosa.load(str(path), sr=sample_rate, mono=True, duration=duration_s)

    if signal.size == 0 or np.max(np.abs(signal)) < 1e-9:
        raise RuntimeError(f"File '{path.name}' appears to be silent or empty.")

    actual_duration = len(signal) / sr

    # Compute STFT magnitude spectrogram.
    # n_fft=2048 gives ~46 ms frames at 44.1 kHz; hop_length=512 gives ~50% overlap.
    stft_magnitude = np.abs(librosa.stft(signal, n_fft=2048, hop_length=512))
    S_db = librosa.amplitude_to_db(stft_magnitude, ref=np.max)

    # Compute spectral centroid (one value per STFT frame).
    centroid = librosa.feature.spectral_centroid(y=signal, sr=sr, n_fft=2048, hop_length=512)
    centroid_hz = centroid[0]  # shape (n_frames,)

    result = CentroidResult(
        filename         = path.name,
        mean_centroid_hz = float(np.mean(centroid_hz)),
        centroid_curve   = centroid_hz,
        sample_rate      = sr,
        duration_s       = actual_duration,
    )
    return result, S_db, centroid_hz


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_spectrogram_with_centroid(
    result:      CentroidResult,
    S_db:        np.ndarray,
    centroid_hz: np.ndarray,
    duration_s:  float = DEFAULT_DURATION_S,
    save_dir:    Optional[Path] = None,
    ax:          Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot a log-scale spectrogram with the spectral centroid curve overlaid.

    Parameters
    ----------
    result : CentroidResult
        Metadata returned by :func:`analyze_file`.
    S_db : np.ndarray
        Spectrogram in dB, shape (n_bins, n_frames).
    centroid_hz : np.ndarray
        Per-frame centroid in Hz, shape (n_frames,).
    duration_s : float, optional
        Upper limit of the time axis in seconds.
    save_dir : Path, optional
        If provided, the figure is saved as a PNG in this directory.
    ax : plt.Axes, optional
        Existing axes to draw into. If None, a new figure is created.

    Returns
    -------
    ax : plt.Axes
    """
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(13, 4))
    else:
        fig = ax.get_figure()

    # --- Spectrogram (background) ---
    # y_axis='log' renders a logarithmic frequency axis; fmin/fmax clip the
    # displayed range to the audible bandwidth.
    img = librosa.display.specshow(
        S_db,
        y_axis    = "log",
        x_axis    = "time",
        ax        = ax,
        sr        = result.sample_rate,
        hop_length= 512,
        fmin      = FREQ_MIN_HZ,
        fmax      = FREQ_MAX_HZ,
    )

    # --- Spectral centroid curve ---
    times = librosa.times_like(centroid_hz, sr=result.sample_rate, hop_length=512)
    ax.plot(
        times,
        centroid_hz,
        color     = CENTROID_COLOR,
        linewidth = CENTROID_LINEWIDTH,
        label     = f"Spectral centroid (mean: {result.mean_centroid_hz:.0f} Hz)",
    )

    # --- Axis formatting ---
    ax.set_xlim(0.0, min(duration_s, result.duration_s))
    ax.set_ylim(FREQ_MIN_HZ, FREQ_MAX_HZ)

    # Replace librosa's default Y-ticks with standard octave-band centres.
    ax.set_yticks(FREQ_TICKS_HZ)
    ax.set_yticklabels([_format_freq(f) for f in FREQ_TICKS_HZ])

    ax.set_xlabel("Time (s)",       fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel("Frequency (Hz)", fontsize=FONT_SIZE_LABEL)
    ax.tick_params(axis="both", which="major", labelsize=FONT_SIZE_TICKS)
    ax.set_title(
        f"Spectrogram & Spectral Centroid — {result.filename}",
        fontsize=FONT_SIZE_TITLE, fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=FONT_SIZE_LEGEND, framealpha=0.85)
    ax.spines[["top", "right"]].set_visible(False)

    # --- Colour bar ---
    fig.colorbar(img, ax=ax, format=COLORBAR_FORMAT, label="Magnitude (dB)")

    if standalone:
        fig.tight_layout()

        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            stem   = Path(result.filename).stem
            outpath = save_dir / f"{stem}_spectral_centroid.png"
            fig.savefig(str(outpath), dpi=150, bbox_inches="tight")
            print(f"  Figure saved → {outpath}")

    return ax


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _format_freq(hz: int) -> str:
    """Return a compact frequency label (e.g., 1000 → '1 kHz', 500 → '500 Hz')."""
    if hz >= 1_000:
        value = hz / 1_000
        # Show as integer if whole number (e.g., '1 kHz'), else one decimal.
        label = f"{value:.0f}" if value == int(value) else f"{value:.1f}"
        return f"{label} kHz"
    return f"{hz} Hz"


def _collect_wav_files(directory: Path) -> list[Path]:
    """Return all WAV files in *directory*, sorted alphabetically."""
    files = sorted(directory.glob("*.wav"))
    if not files:
        raise FileNotFoundError(f"No WAV files found in: {directory}")
    return files


# ---------------------------------------------------------------------------
# Batch processing entry point
# ---------------------------------------------------------------------------

def process_directory(
    input_dir:    Path,
    sample_rate:  int   = DEFAULT_SAMPLE_RATE,
    duration_s:   float = DEFAULT_DURATION_S,
    save_figures: bool  = False,
    figures_dir:  Optional[Path] = None,
) -> dict[str, CentroidResult]:
    """Process all WAV files in *input_dir* and return a summary dictionary.

    Parameters
    ----------
    input_dir : Path
        Directory containing the WAV files to analyze.
    sample_rate : int, optional
        Target sample rate for loading audio.
    duration_s : float, optional
        Maximum duration to load per file.
    save_figures : bool, optional
        If True, each figure is saved to *figures_dir* as a PNG.
    figures_dir : Path, optional
        Output directory for figures. Defaults to ``input_dir / "figures"``.

    Returns
    -------
    dict[str, CentroidResult]
        Mapping of filename → :class:`CentroidResult` for all processed files.
    """
    wav_files  = _collect_wav_files(input_dir)
    save_to    = figures_dir or (input_dir / "figures")
    results: dict[str, CentroidResult] = {}

    print(f"\nFound {len(wav_files)} WAV file(s) in '{input_dir}'.\n")

    for path in wav_files:
        print(f"  Processing: {path.name}")
        try:
            result, S_db, centroid_hz = analyze_file(path, sample_rate, duration_s)

            plot_spectrogram_with_centroid(
                result      = result,
                S_db        = S_db,
                centroid_hz = centroid_hz,
                duration_s  = duration_s,
                save_dir    = save_to if save_figures else None,
            )
            plt.show()

            results[path.name] = result
            print(f"  ✓  {result}\n")

        except Exception as exc:  # noqa: BLE001
            print(f"  ✗  Skipped '{path.name}': {exc}\n")

    # --- Summary table ---
    if results:
        print("\n" + "=" * 65)
        print("  SUMMARY — Mean Spectral Centroid per File")
        print("=" * 65)
        for res in results.values():
            print(f"  {res}")
        print("=" * 65 + "\n")

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spectral_centroid_analyzer",
        description=(
            "Compute and visualize the spectral centroid overlaid on a "
            "log-scale spectrogram for WAV files in a directory."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input_dir", type=Path, required=True, metavar="DIR",
        help="Directory containing the WAV files to process.",
    )
    parser.add_argument(
        "--sr", type=int, default=DEFAULT_SAMPLE_RATE, metavar="HZ",
        help="Target sample rate for audio loading.",
    )
    parser.add_argument(
        "--duration", type=float, default=DEFAULT_DURATION_S, metavar="S",
        help="Maximum duration (seconds) loaded from each file.",
    )
    parser.add_argument(
        "--save_figures", action="store_true",
        help="Save each figure as a PNG inside <input_dir>/figures/.",
    )
    parser.add_argument(
        "--figures_dir", type=Path, default=None, metavar="DIR",
        help="Custom output directory for saved figures (overrides default).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point for command-line execution."""
    parser = _build_arg_parser()
    args   = parser.parse_args(argv)

    if not args.input_dir.is_dir():
        print(f"Error: '{args.input_dir}' is not a valid directory.")
        sys.exit(1)

    process_directory(
        input_dir    = args.input_dir,
        sample_rate  = args.sr,
        duration_s   = args.duration,
        save_figures = args.save_figures,
        figures_dir  = args.figures_dir,
    )


# ---------------------------------------------------------------------------
# Direct execution (script mode)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # -----------------------------------------------------------------------
    # Set INPUT_DIR to the folder containing your WAV files and run:
    #   python spectral_centroid_analyzer.py
    # -----------------------------------------------------------------------

    INPUT_DIR = Path(r"C:\Users\maria\Documents\Taller de Tesis\Codigos python")

    if not INPUT_DIR.is_dir():
        print(f"Error: directory not found → {INPUT_DIR}")
        sys.exit(1)

    process_directory(
        input_dir    = INPUT_DIR,
        sample_rate  = DEFAULT_SAMPLE_RATE,
        duration_s   = DEFAULT_DURATION_S,
        save_figures = False,   # Set to True to export PNG figures automatically
    )

    sys.exit(0)