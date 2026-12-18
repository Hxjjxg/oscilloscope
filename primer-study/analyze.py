
"""Analyze the released Primer FLAC without assumptions about the DAW project."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
import soundfile as sf

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
START = 38
END = 72


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def db_ratio(x, reference):
    return 20 * np.log10(max(rms(x), 1e-15) / rms(reference))


def scatter(ax, x, label, color="#097d6c"):
    ax.scatter(*x.T, s=.65, color=color, alpha=.49, linewidths=0)
    ax.set(xlim=(-.74, .74), ylim=(-.74, .74), aspect="equal", title=label)
    ax.axis("off")


def timeline(xy, fs):
    fig, axes = plt.subplots(3, 6, figsize=(14, 7), layout="constrained")
    times = [40, 42, 43, 44.8, 47.1, 49, 50, 53, 55.8, 57, 58.7, 60.3,
             61.6, 62.8, 64.7, 66.1, 67.8, 69]
    for ax, start in zip(axes.flat, times):
        i = round((start - START) * fs)
        scatter(ax, xy[i:i + round(.04 * fs)], f"{start:.1f} s")
    fig.suptitle("Primer | stereo FLAC samples, 40 ms per tile, fixed scale", fontsize=16)
    fig.savefig(OUT / "primer-sequence.png", dpi=120)
    plt.close(fig)


def spectrum(xy, fs):
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True, layout="constrained")
    mid_side = xy @ np.array([[.5, .5], [.5, -.5]])
    for ax, channel, label in zip(axes, mid_side.T, ["Mid (L+R)/2", "Side (L−R)/2"]):
        a = signal.resample_poly(channel, 1, 4)
        f, t, z = signal.stft(a, fs / 4, nperseg=8192, noverlap=7680)
        visible = (f >= 20) & (f <= 10_000)
        ax.pcolormesh(t + START, f[visible], 20 * np.log10(abs(z[visible]) + 1e-9),
                      vmin=-85, vmax=-15, shading="auto", cmap="magma")
        ax.set(yscale="log", ylim=(30, 9000), ylabel="Hz", title=label)
    for lo, hi in [(30, 110), (110, 280), (280, 800), (800, 2500), (2500, 8000), (8000, 20000), (20000, 95000)]:
        sos = signal.butter(5, [lo, hi], fs=fs, btype="bandpass", output="sos")
        band = signal.sosfiltfilt(sos, xy, axis=0)
        level = np.sqrt(np.mean(band.reshape(-1, fs // 100, 2)**2, axis=(1, 2)))
        axes[2].plot(START + (np.arange(len(level)) + .5) / 100,
                     20 * np.log10(level + 1e-8), lw=.8, label=f"{lo}–{hi} Hz")
    axes[2].set(ylim=(-85, 0), xlim=(39, 69), xlabel="Time (s)", ylabel="RMS dBFS")
    axes[2].legend(ncol=4, loc="lower center", fontsize=8)
    axes[2].set_xticks(np.arange(39, 70))
    for ax in axes:
        ax.grid(axis="x", alpha=.15)
    fig.savefig(OUT / "primer-spectrum.png", dpi=128)
    plt.close(fig)


def event_grid(xy, fs):
    a = signal.resample_poly(xy, 1, 16, axis=0)
    f, t, z = signal.stft(a, fs / 16, nperseg=512, noverlap=488, nfft=1024, axis=0)
    mag = np.linalg.norm(z, axis=1)[(f > 85) & (f < 2900)]
    flux = np.mean(np.maximum(0, np.diff(np.log1p(440 * mag), axis=-1)), axis=0)
    t = t[1:] + START
    # Three compact repeated runs have readily identifiable strong spectral transitions.
    # Fit the half-beat spacing without assuming the BPM, then validate on the third run.
    runs = [(39.4, 40.66), (54.17, 55.42), (57.88, 59.12)]
    events = []
    for lo, hi in runs:
        mask = (t > lo) & (t < hi)
        peaks = signal.find_peaks(flux[mask], height=.05, distance=70)[0]
        events.append(t[mask][peaks])
    training_ticks = np.r_[np.arange(6), np.arange(6) + 64]
    slope, origin = np.polyfit(training_ticks, np.concatenate(events[:2]), 1)
    predicted = origin + slope * (np.arange(6) + 80)
    return {"bpm_if_half_beats": 30 / slope, "training_events_s": np.concatenate(events[:2]).tolist(),
            "validation_events_s": events[2].tolist(), "validation_mae_ms": float(1000 * np.mean(abs(events[2] - predicted))),
            "grid_at_66s_s": float(origin + 117 * slope)}


def peaks(x, fs):
    n = len(x)
    nfft = 2 ** (n * 6 - 1).bit_length()
    w = np.hanning(n)
    result = np.fft.rfft(x * w[:, None], n=nfft, axis=0)
    return abs(result) * (2 / w.sum()), fs / nfft


def find_tone(magnitude, bin_hz, target, tolerance):
    lo = max(1, round((target - tolerance) / bin_hz))
    hi = round((target + tolerance) / bin_hz) + 1
    k = lo + np.argmax(magnitude[lo:hi])
    levels = np.log(np.maximum(magnitude[k - 1:k + 2], 1e-15))
    fraction = .5 * (levels[0] - levels[2]) / (levels[0] - 2 * levels[1] + levels[2])
    return float((k + fraction) * bin_hz)


def pulse_model(x, fs, target, channel, nuisance=None):
    # Estimate the phase and fundamental from a Hann window. The ideal-pulse
    # test independently predicts the higher odd harmonics from this one term.
    t = np.arange(len(x)) / fs
    mag, step = peaks(x, fs)
    f = find_tone(mag[:, channel], step, target, 1.5)
    ks = np.arange(1, 62, 2)
    fit_t = t[::3]
    w = np.hanning(len(fit_t))
    data = signal.resample_poly(x[:, channel], 1, 3)
    coefficients = []
    for k in ks:
        freq = k * f
        oscillator = np.exp(-2j * np.pi * freq * fit_t)
        coef = 2 * np.dot(w * oscillator, data) / w.sum()
        if nuisance and freq > 0:
            f_other = round(freq / nuisance) * nuisance
            if .25 < abs(f_other - freq) < 3 / fit_t[-1]:
                phi = 2 * np.pi * fit_t[:, None] * [freq, f_other]
                basis = np.hstack([np.cos(phi), np.sin(phi)])
                weights = np.sqrt(w)
                terms = np.linalg.lstsq(basis * weights[:, None], data * weights, rcond=None)[0]
                coef = terms[0] - 1j * terms[2]
        coefficients.append(coef)
    first = coefficients[0]
    phase = np.angle(first)
    ideal = np.zeros_like(t)
    fitted = np.zeros_like(t)
    harmonic_stats = []
    for k, c in zip(ks, coefficients):
        oscillator_phase = 2 * np.pi * k * f * t
        ideal += abs(first) * (-1)**((k - 1)//2) * np.cos(oscillator_phase + k * phase) / k
        fitted += np.real(c * np.exp(1j * oscillator_phase))
        harmonic_stats.append({"k": int(k), "amplitude": float(abs(c)),
                               "phase_relative_deg": float(np.angle(c * np.exp(-1j * k * phase), deg=True))})
    result_ideal = np.zeros_like(x)
    result_fitted = np.zeros_like(x)
    result_ideal[:, channel] = ideal
    result_fitted[:, channel] = fitted
    return result_ideal, result_fitted, {"frequency_Hz": f, "first_9_odd_harmonics": harmonic_stats[:9]}


def ablate(xy, fs):
    tests = [(52.5, 1.0, 53, 147.0, None, None),
             (55.9, 1.7, 57, 147.0, 442.67, 73.5169),
             (62.55, 1.35, 62.8, 98.18, 295.455, 98.19),
             (64.3, 1.85, 64.7, 131.05, 394.41, 130.90)]
    results = []
    fig, axes = plt.subplots(len(tests), 6, figsize=(15, 9.5), layout="constrained")
    for row, (start, duration, at, fx, fy, nuisance) in zip(axes, tests):
        i = round((start - START) * fs)
        x = xy[i:i + round(duration * fs)]
        sx, _, x_stats = pulse_model(x, fs, fx, channel=0)
        sy, measured_y, y_stats = pulse_model(x, fs, fy, channel=1, nuisance=nuisance) if fy else (
            np.zeros_like(x), np.zeros_like(x), None)
        sl = slice(round((at - start) * fs), round((at - start + .04) * fs))
        conditions = [x, x - sx, x - sy, x - measured_y, x - sx - measured_y, sx + measured_y]
        labels = ["FLAC", "− X square", "− Y square", "− Y odd series", "− X and Y*", "Offsets removed*"]
        for ax, condition, label in zip(row, conditions, labels):
            scatter(ax, condition[sl], f"{at:.2f} s | {label}")
        stats = {"start_s": start, "tile_s": at, "window_s": duration, "X": x_stats, "Y": y_stats,
                 "central_X_occupancy_before_after": [float(np.mean(abs(y[sl, 0]) < .12)) for y in [x, x - sx]],
                 "Y_10_90_span": [float(np.diff(np.percentile(y[sl, 1], [10, 90]))[0])
                                  for y in [x, x - sy, x - measured_y]]}
        results.append(stats)
    fig.suptitle("Primer | subtracting candidate periodic offsets in one axis at a time", fontsize=16)
    fig.supxlabel("* X square predicted from its fundamental. Y odd series estimated from the audio. All samples shown.")
    fig.savefig(OUT / "primer-offset-ablation.png", dpi=130)
    plt.close(fig)
    return results


def bandwidth(xy, fs):
    lp = signal.sosfiltfilt(signal.butter(10, 20_000, fs=fs, output="sos"), xy, axis=0)
    up48 = signal.resample_poly(signal.resample_poly(xy, 1, 4, axis=0), 4, 1, axis=0)
    high = xy - lp
    fig, axes = plt.subplots(3, 4, figsize=(11, 7), layout="constrained")
    results = []
    for row, at in zip(axes, [44.8, 53, 62.8]):
        i = round((at - START) * fs)
        sl = slice(i, i + round(.04 * fs))
        for ax, x, name in zip(row, [xy, lp, up48, high], ["Full PCM", "Low-pass 20 kHz",
                                                         "48 kHz round trip", "Full − low-pass"]):
            scatter(ax, x[sl], f"{at:g} s | {name}")
        level = slice(i, i + round(.2 * fs))
        results.append({"start_s": at, "window_s": .2, "residual_dB_re_raw": db_ratio(high[level], xy[level]),
                        "xy_p95_lp_distance": float(np.percentile(np.linalg.norm(high[sl], axis=1), 95))})
    fig.suptitle("Primer | bandwidth controls at the same XY scale", fontsize=16)
    fig.savefig(OUT / "primer-bandwidth.png", dpi=125)
    plt.close(fig)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flac", nargs="?", type=Path, default=HERE.parent / "references" / "Primer Final.flac")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with sf.SoundFile(args.flac) as source:
        fs = source.samplerate
        if fs != 192_000 or source.channels != 2 or source.frames < END * fs:
            parser.error("Expected the original 192 kHz stereo release, at least 72 seconds long.")
        metadata = {"sample_rate": fs, "channels": source.channels, "subtype": source.subtype,
                    "duration_s": source.frames / fs, "file_bytes": args.flac.stat().st_size}
        source.seek(START * fs)
        xy = source.read((END - START) * fs)
    with args.flac.open("rb") as raw:
        metadata["sha256"] = hashlib.file_digest(raw, "sha256").hexdigest()
    timeline(xy, fs)
    spectrum(xy, fs)
    row_stats = ablate(xy, fs)
    band_stats = bandwidth(xy, fs)
    grid_stats = event_grid(xy, fs)
    scans = []
    for at, target_x, target_y in [(42.5, 587, 73.6), (44.55, 466, 58.4), (50, 523, 65.5),
                                    (53, 587, 73.6), (62.8, 391.7, 98.2)]:
        i = round((at - START) * fs)
        chunk = xy[i:i + round(.25 * fs)]
        mag, bin_hz = peaks(chunk, fs)
        fx = find_tone(mag[:, 0], bin_hz, target_x, 3)
        fy = find_tone(mag[:, 1], bin_hz, target_y, 3)
        scans.append({"start_s": at, "X_peak_Hz": fx, "Y_peak_Hz": fy, "X_to_Y": fx / fy})
    report = {"source": metadata, "scan_peaks": scans, "event_grid": grid_stats, "pulse_ablation": row_stats,
              "bandwidth": band_stats}
    (OUT / "primer-metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
