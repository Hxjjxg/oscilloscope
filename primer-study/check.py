
"""Inspect the rendered deliverables and verify AAC playback alignment."""
import json
from pathlib import Path
import subprocess
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
import soundfile as sf

OUT = Path(__file__).resolve().parent / "out"


def frame_at(video, sec):
    reader = cv2.VideoCapture(str(video))
    reader.set(cv2.CAP_PROP_POS_MSEC, sec * 1000)
    ok, bgr = reader.read()
    reader.release()
    if not ok:
        raise RuntimeError(f"Couldn't decode {video} at {sec}.")
    return bgr


def formats(name):
    path = OUT / name
    run = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format",
                          "-of", "json", str(path)], capture_output=True, check=True)
    return json.loads(run.stdout)


def verify_alignment():
    wav, sr = sf.read(OUT / "folding-kites.flac")
    expected = signal.resample_poly(wav, 1, 2, axis=0)
    run = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i",
                          str(OUT / "folding-kites.mp4"), "-map", "0:a:0",
                          "-f", "f32le", "-"], capture_output=True, check=True)
    actual = np.frombuffer(run.stdout, np.float32).reshape(-1, 2)
    rate = sr // 2
    result = []
    for t in (1, 5.1, 10, 15.65, 19.06, 24.4, 28.9):
        i = round(t * rate)
        a = expected[i:i + rate // 7]
        b = actual[i - 120:i + len(a) + 120]
        shifts = [int(np.argmax(signal.correlate(b[:, ch], a[:, ch], mode="valid")) - 120)
                  for ch in range(2)]
        corrs = [float(np.corrcoef(a[:, ch], b[120 + shift:120 + shift + len(a), ch])[0, 1])
                 for ch, shift in enumerate(shifts)]
        result.append({"seconds": t, "lag_samples_L_R": shifts, "correlation_L_R": corrs})
    return result


def bus_effects():
    with sf.SoundFile(OUT / "folding-kites.flac") as source:
        fs = source.samplerate
        source.seek(round(19.5 * fs))
        xy = source.read(2 * fs)
    mid = np.mean(xy, axis=1)
    side = (xy[:, 0] - xy[:, 1]) / 2
    delay = round(.0006 * fs)
    delayed = np.column_stack((xy[:, 0], np.roll(xy[:, 1], delay)))
    treatments = {
        "Original": xy,
        "Stereo gain ×0.8": .8 * xy,
        "Side ×1.6": np.column_stack((mid + 1.6 * side, mid - 1.6 * side)),
        "R delayed 0.6 ms": delayed,
        "Tanh saturation ×4": np.tanh(4 * xy),
        "Mono": np.column_stack((mid, mid)),
    }
    metric_slice = slice(fs // 10, -fs // 10)
    display_slice = slice(fs, fs + round(.04 * fs))
    fig, axes = plt.subplots(2, 3, figsize=(10, 7), layout="constrained")
    fig.suptitle("Folding Kites | typical stereo bus changes on the same 40 ms")
    rows = {}
    x = xy[metric_slice]
    for ax, (name, y) in zip(axes.flat, treatments.items()):
        # Best shared output gain removes overall volume.
        fit = y[metric_slice]
        gain = np.sum(x * fit) / np.sum(fit**2)
        error = x - gain * fit
        p95 = np.percentile(np.linalg.norm(error, axis=1), 95)
        rows[name] = {"p95_XY_error_after_best_common_gain": float(p95), "common_gain": float(gain)}
        ax.scatter(*(gain * y[display_slice]).T, s=.6, color="#0b796a", alpha=.45, linewidths=0)
        ax.set(xlim=(-.63, .63), ylim=(-.63, .63), aspect="equal", title=f"{name} | p95: {p95:.3f}")
        ax.axis("off")
    fig.savefig(OUT / "edm-bus-effects.png", dpi=130)
    plt.close(fig)
    return rows


def main():
    shots = []
    video = OUT / "folding-kites.mp4"
    for t in [2.9, 7.6, 10.8, 14.2, 16.4, 17.8, 20.5, 23.6, 27.7]:
        frame = cv2.resize(frame_at(video, t), (320, 320), interpolation=cv2.INTER_AREA)
        cv2.putText(frame, f"{t:.1f} s", (15, 299), cv2.FONT_HERSHEY_DUPLEX,
                    .56, (209, 231, 209), 1, cv2.LINE_AA)
        shots.append(frame)
    contact = np.vstack([np.hstack(shots[i:i + 3]) for i in (0, 3, 6)])
    cv2.imwrite(str(OUT / "folding-kites-stills.png"), contact)
    report = {"media": {}}
    for name in ["folding-kites.mp4", "folding-kites.flac", "edm-mix-ab.mp4", "offset-control.mp4"]:
        info = formats(name)
        report["media"][name] = {"duration_s": float(info["format"]["duration"]),
                                 "streams": [{k: stream.get(k) for k in ["codec_name", "width", "height",
                                              "sample_rate", "channels", "bits_per_raw_sample",
                                              "r_frame_rate", "nb_frames"]} for stream in info["streams"]]}
    report["aac_alignment"] = verify_alignment()
    report["stereo_bus_effects"] = bus_effects()
    (OUT / "media-checks.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
