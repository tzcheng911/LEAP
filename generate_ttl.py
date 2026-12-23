#!/usr/bin/env python3
"""
Batch-generate audio + event-marker WAV files for Alpha Omega stimulus preparation.

For each input WAV:
  Channel 1: peak-normalized audio, scaled to 50% of 16-bit PCM full scale.
  Channel 2: full-scale marker pulses (0 or 32767), spanning detected sound
             onset-to-offset intervals.

Detection follows the notebook:
  - absolute-amplitude envelope
  - 15 ms moving-average smoothing
  - threshold = 5% of the maximum smoothed envelope

IMPORTANT:
The second WAV channel is an analog, audio-file marker waveform. It is NOT
guaranteed to be a physical TTL voltage. Verify the Alpha Omega input and
interface specifications before connecting hardware.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d


def read_audio_as_float(wav_path):
    """Read a WAV file and convert mono audio to floating point."""
    fs, data = wavfile.read(wav_path)

    if data.ndim == 2:
        # Convert stereo input to mono before normalization.
        data = data.astype(np.float64).mean(axis=1)
    elif data.ndim != 1:
        raise ValueError(f"Unsupported audio shape {data.shape}")

    if np.issubdtype(data.dtype, np.integer):
        info = np.iinfo(data.dtype)
        if np.issubdtype(data.dtype, np.unsignedinteger):
            midpoint = (info.max + 1) / 2
            audio = (data.astype(np.float64) - midpoint) / midpoint
        else:
            scale = max(abs(info.min), info.max)
            audio = data.astype(np.float64) / scale
    elif np.issubdtype(data.dtype, np.floating):
        audio = data.astype(np.float64)
    else:
        raise TypeError(f"Unsupported WAV data type: {data.dtype}")

    if audio.size == 0:
        raise ValueError("Audio file is empty.")
    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains NaN or infinite values.")

    return fs, audio


def detect_sound_events(audio, fs, smoothing_ms=15.0, threshold_fraction=0.05):
    """Detect sound intervals using a smoothed absolute-amplitude threshold."""
    envelope = np.abs(audio)
    window = max(1, int(round((smoothing_ms / 1000.0) * fs)))
    smooth_envelope = uniform_filter1d(envelope, size=window)

    peak_envelope = float(np.max(smooth_envelope))
    if peak_envelope == 0:
        raise ValueError("Audio is silent; no events can be detected.")

    threshold = threshold_fraction * peak_envelope
    active = smooth_envelope > threshold

    # Add one inactive sample at each end to detect events at file boundaries.
    edges = np.diff(np.concatenate(([0], active.astype(np.int8), [0])))
    onsets = np.flatnonzero(edges == 1)
    offsets = np.flatnonzero(edges == -1)

    return onsets, offsets, smooth_envelope, threshold


def process_wav(
    input_path,
    output_path,
    target_audio_peak=0.5,
    smoothing_ms=15.0,
    threshold_fraction=0.05,
    expected_events=32,
    save_plot=False,
):
    """Process one WAV file and write a two-channel 16-bit PCM WAV."""
    fs, audio = read_audio_as_float(input_path)

    original_peak = float(np.max(np.abs(audio)))
    if original_peak == 0:
        raise ValueError("Audio is silent; cannot normalize.")

    # Normalize each file independently to the same target digital peak.
    audio_normalized = audio / original_peak * target_audio_peak

    onsets, offsets, smooth_envelope, threshold = detect_sound_events(
        audio_normalized,
        fs,
        smoothing_ms=smoothing_ms,
        threshold_fraction=threshold_fraction,
    )

    # Make a marker pulse for each detected sound interval.
    marker = np.zeros(audio_normalized.size, dtype=np.float64)
    for onset, offset in zip(onsets, offsets):
        marker[onset:offset] = 1.0

    # Scale channels separately:
    # audio = 50% full scale; marker = full-scale analog marker in the WAV.
    audio_int16 = np.round(audio_normalized * 32767).clip(-32768, 32767).astype(np.int16)
    marker_int16 = (marker * 32767).astype(np.int16)
    output_data = np.column_stack((audio_int16, marker_int16))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(output_path, fs, output_data)

    event_count = len(onsets)
    print(f"\nInput:  {input_path}")
    print(f"Output: {output_path}")
    print(f"Sampling rate: {fs} Hz")
    print(f"Detected events: {event_count}")
    print(f"Audio peak after scaling: {np.max(np.abs(audio_int16.astype(np.int32)))}/32767 "
          f"({100 * np.max(np.abs(audio_int16.astype(np.float64))) / 32767:.1f}% full scale)")
    print(f"Detection threshold: {threshold:.6f}")

    if expected_events is not None and event_count != expected_events:
        print(f"WARNING: Expected {expected_events} events, but detected {event_count}. "
              "Inspect this file's waveform and detection settings.")
    elif expected_events is not None:
        print(f"Event count check: OK ({expected_events} events).")

    for i, (onset, offset) in enumerate(zip(onsets, offsets), start=1):
        print(f"  Event {i:02d}: {onset/fs:.4f}–{offset/fs:.4f} s "
              f"(duration {(offset-onset)/fs:.4f} s)")

    if save_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        time = np.arange(audio_normalized.size) / fs
        fig, ax = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
        ax[0].plot(time, audio_normalized, linewidth=0.5)
        ax[0].set_title("Normalized audio (50% peak)")
        ax[0].set_ylabel("Amplitude")

        ax[1].plot(time, smooth_envelope, linewidth=0.7)
        ax[1].axhline(threshold, color="red", linestyle="--", label="Detection threshold")
        for onset in onsets:
            ax[1].axvline(onset / fs, color="green", alpha=0.35)
        for offset in offsets:
            ax[1].axvline(offset / fs, color="red", alpha=0.35)
        ax[1].set_title("Smoothed amplitude envelope and detected boundaries")
        ax[1].set_ylabel("Envelope")
        ax[1].legend()

        ax[2].plot(time, marker, color="green", linewidth=0.8)
        ax[2].set_title("Marker channel")
        ax[2].set_ylabel("Marker")
        ax[2].set_xlabel("Time (s)")

        fig.tight_layout()
        plot_path = output_path.with_name(output_path.stem + "_diagnostic.png")
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"Diagnostic plot: {plot_path}")

    return event_count


def main():
    parser = argparse.ArgumentParser(
        description="Batch-convert WAV files into stereo audio + event-marker WAV files."
    )
    parser.add_argument(
        "--input_folders",
        nargs="+",
        required=True,
        help="One or more folders containing WAV files (searched recursively).",
    )
    parser.add_argument(
        "--output_folder",
        required=True,
        help="Root folder where processed WAV files will be saved.",
    )
    parser.add_argument(
        "--expected_events",
        type=int,
        default=32,
        help="Expected number of detected events per file; use 0 to disable the check (default: 32).",
    )
    parser.add_argument(
        "--smoothing_ms",
        type=float,
        default=15.0,
        help="Envelope smoothing window in milliseconds (default: 15).",
    )
    parser.add_argument(
        "--threshold_fraction",
        type=float,
        default=0.05,
        help="Detection threshold as a fraction of the maximum smoothed envelope (default: 0.05).",
    )
    parser.add_argument(
        "--audio_peak",
        type=float,
        default=0.5,
        help="Target audio peak as a fraction of full scale (default: 0.5 = about -6 dBFS).",
    )
    parser.add_argument(
        "--plots",
        action="store_true",
        help="Save a diagnostic PNG for each processed WAV file.",
    )
    args = parser.parse_args()

    if not 0 < args.audio_peak <= 1:
        parser.error("--audio_peak must be greater than 0 and no more than 1.")
    if not 0 < args.threshold_fraction < 1:
        parser.error("--threshold_fraction must be between 0 and 1.")
    if args.smoothing_ms <= 0:
        parser.error("--smoothing_ms must be greater than 0.")

    output_root = Path(args.output_folder).expanduser().resolve()
    total_files = 0
    failed_files = 0

    for folder_arg in args.input_folders:
        input_root = Path(folder_arg).expanduser().resolve()
        if not input_root.is_dir():
            print(f"\nWARNING: Input folder does not exist; skipping: {input_root}")
            failed_files += 1
            continue

        wav_files = sorted(
            p for p in input_root.rglob("*")
            if p.is_file() and p.suffix.lower() == ".wav"
        )
        if not wav_files:
            print(f"\nNo WAV files found in: {input_root}")
            continue

        print(f"\nFound {len(wav_files)} WAV file(s) in {input_root}")

        # Keep each input folder's contents in its own output subfolder.
        destination_root = output_root / input_root.name

        for input_path in wav_files:
            relative_path = input_path.relative_to(input_root)
            output_path = destination_root / relative_path.parent / (
                input_path.stem + "_with_TTL.wav"
            )
            total_files += 1
            try:
                process_wav(
                    input_path=input_path,
                    output_path=output_path,
                    target_audio_peak=args.audio_peak,
                    smoothing_ms=args.smoothing_ms,
                    threshold_fraction=args.threshold_fraction,
                    expected_events=None if args.expected_events == 0 else args.expected_events,
                    save_plot=args.plots,
                )
            except Exception as exc:
                failed_files += 1
                print(f"\nERROR processing {input_path}: {exc}")

    print("\n" + "=" * 60)
    print(f"Finished. Files attempted: {total_files}; failures: {failed_files}")
    print(f"Output folder: {output_root}")
    print("=" * 60)


if __name__ == "__main__":
    main()
