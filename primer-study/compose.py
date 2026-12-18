
"""Compose Folding Kites and generate literal XY renders from quantized stereo PCM."""
import argparse
import json
from pathlib import Path
import re
import subprocess

import cv2
import numpy as np
from scipy import signal
import soundfile as sf

OUT = Path(__file__).resolve().parent / "out"
SR = 96_000
FPS = 60
BEAT = 60 / 124
BAR = 4 * BEAT
BAR_COUNT = 16
TAU = 2 * np.pi
ROOTS = [30, 26, 33, 28]  # F#1, D1, A1, E1
CHORDS = [(57, 61, 64, 68), (54, 57, 61, 64),
          (57, 59, 64, 68), (56, 59, 63, 66)]


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def hz(note):
    return 440 * np.exp2((note - 69) / 12)


def glide(t, knots):
    values = np.full_like(t, knots[0][1])
    for (start, left), (end, right) in zip(knots, knots[1:]):
        section = (t >= start) & (t < end)
        values[section] = left + (right - left) * smooth((t[section] - start) / (end - start))
    values[t >= knots[-1][0]] = knots[-1][1]
    return values


def scan_geometry(t):
    bar = t / BAR
    section = np.minimum(bar.astype(int), BAR_COUNT - 1)
    root = hz(np.asarray(ROOTS)[section % 4])
    # Short portamento keeps the phase integral continuous through the changes of root.
    alpha = np.exp(-1 / (.010 * SR))
    freq, _ = signal.lfilter([1 - alpha], [1, -alpha], root, zi=[alpha * root[0]])
    phase = np.cumsum(freq, dtype=np.float64) / SR
    scan_phase = 4 * phase
    # Folded sail with an interior seam, traced as one closed stroke.
    vertices = np.array([
        [0, 1, 0], [-.72, .10, .16], [0, -.88, 0], [.72, .10, .16],
        [0, 1, 0], [.18, .15, -.46], [0, -.88, 0], [-.31, .10, -.24],
        [.18, .15, -.46], [.72, .10, .16], [.18, .15, -.46], [0, 1, 0],
    ])
    duration = np.array([1.22, 1.03, 1.03, 1.15, .93, .75, .70, .53, .6, .52, .80])
    edges = np.r_[0, np.cumsum(duration) / sum(duration)]
    table_phase = np.arange(8192) / 8192
    table = np.stack([np.interp(table_phase, edges, axis) for axis in vertices.T], axis=1)
    table = signal.sosfiltfilt(signal.butter(2, .06, output="sos"),
                              np.tile(table, (3, 1)), axis=0)[8192:16384]
    table -= table.mean(axis=0)
    xyz = np.stack([np.interp(scan_phase % 1, table_phase, axis, period=1)
                    for axis in table.T], axis=1)
    x, y, z = xyz.T
    # Move the seam through the silhouette, then flare the entire constellation.
    angle = .64 * np.sin(TAU * bar / 4) + .52
    tilt = .14 * np.sin(TAU * bar / 8)
    projected_x = x * np.cos(angle) + z * np.sin(angle)
    projected_y = y * (1 - .06 * np.sin(TAU * bar / 4)) + x * tilt
    amplitude = glide(bar, [(0, .27), (1.8, .37), (3, .33), (4.1, .223),
                            (7, .218), (8.2, .155), (13.2, .155), (14.4, .24), (16, .32)])
    trace = amplitude[:, None] * np.stack((projected_x, projected_y), axis=1)
    split_x = glide(bar, [(0, 0), (3, 0), (4.1, .236), (7.5, .236),
                          (8.25, .221), (13.5, .221), (15, 0)])
    split_y = glide(bar, [(0, 0), (7, 0), (8.25, .207), (13.2, .207), (14.0, 0)])
    # The clocks flip on scan boundaries. A tanh edge gives each flip finite slew.
    offset_x = split_x * np.tanh(17 * np.sin(TAU * 2 * phase))
    offset_y = split_y * np.tanh(17 * np.sin(TAU * phase))
    offsets = np.column_stack((offset_x, offset_y))
    return trace, offsets


def event_time(bar, beat):
    return round((bar * 4 + beat) * BEAT * SR)


def note_envelope(t, attack, decay, release=.045):
    return smooth(t / attack) * np.exp(-t / decay) * smooth((t[-1] - t) / release)


def build_stems(sample_count):
    rng = np.random.default_rng(208124)
    kick = np.zeros(sample_count)
    drums = np.zeros((sample_count, 2))
    bass = np.zeros(sample_count)
    chords = np.zeros((sample_count, 2))
    hook = np.zeros((sample_count, 2))
    trigger = np.zeros(sample_count)

    def event(bus, bar, beat, seconds):
        start = event_time(bar, beat)
        view = bus[start:start + round(seconds * SR)]
        return view, np.arange(len(view)) / SR

    for bar in range(BAR_COUNT):
        root = ROOTS[bar % 4]
        drive = 8 <= bar < 14
        kicks = (0, 1, 2, 3) if drive else (0, 2) if 4 <= bar < 8 else ()
        if bar in (7, 11, 13):
            kicks = (*kicks, 3.75) if drive else (0, 2, 3.5)
        for beat in kicks:
            target, t = event(kick, bar, beat, .29)
            phase = TAU * (49 * t + 105 * .018 * (-np.expm1(-t / .018)))
            head = .16 * np.sin(TAU * 1860 * t) * np.exp(-t / .004)
            target += (np.sin(phase) + head) * note_envelope(t, .0015, .066, .032)
            shape, t = event(trigger, bar, beat, .27)
            np.maximum(shape, smooth(t / .003) * np.exp(-t / .092), out=shape)

        if 2 <= bar < 15:
            for beat in ((.5, 1.5, 2.5, 3.5, 3.75) if drive else (1.5, 3.5)):
                target, t = event(drums, bar, beat, .11)
                noise = signal.sosfilt(signal.butter(2, [4800, 10_000], btype="bandpass",
                                                    fs=SR, output="sos"), rng.normal(0, 1, len(t)))
                tick = .74 * noise + .26 * np.sin(TAU * 6317 * t)
                decay = .038 if beat == 3.5 else .014
                target += (tick * note_envelope(t, .0012, decay, .017))[:, None] * [1, .72]

        if 4 <= bar < 14:
            for beat in ((1, 3) if drive else (3,)):
                target, t = event(drums, bar, beat, .19)
                noise = signal.sosfilt(signal.butter(2, [850, 5600], btype="bandpass",
                                                    fs=SR, output="sos"), rng.normal(0, 1, len(t)))
                env = note_envelope(t, .002, .046)
                flams = np.exp(-abs(t - .014) / .005) + .55 * np.exp(-abs(t - .026) / .004)
                shell = .36 * np.sin(TAU * (177 * t + 1.1 * (-np.expm1(-t / .014))))
                clap = (.64 * noise * (.55 + flams) + shell * np.exp(-t / .026)) * env
                target += clap[:, None] * [.81, 1]

            for beat, semis, strength in [
                (.5, 12, .86), (1.25, 0, .63), (1.75, 0, .56),
                (2.5, 12, .82), (3.25, 7, .57), (3.75, 12, .53)
            ][::1 if drive else 2]:
                target, t = event(bass, bar, beat, .23)
                ph = TAU * hz(root + semis) * t
                partials = np.sin(ph) + .39 * np.sin(2 * ph) * np.exp(-t / .064)
                partials += .18 * np.sin(3 * ph) * np.exp(-t / .033)
                target += strength * partials * note_envelope(t, .010, .082)

        if 1 <= bar < 16:
            for i, note in enumerate(CHORDS[bar % 4]):
                target, t = event(chords, bar, 0, min(2.38, (BAR_COUNT - bar) * BAR))
                phase = TAU * hz(note) * t
                attack = .12 if drive else .22
                wave = np.sin(phase + .16 * np.sin(phase * 2 + i))
                wave += .24 * np.sin(phase * 2 + i / 2) * np.exp(-t / .42)
                panning = [.58, .87] if i % 2 else [.87, .58]
                target += (wave * note_envelope(t, attack, 1.12, .38))[:, None] * panning

        if bar in (2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15):
            motifs = [
                [(.25, 73), (1.0, 76), (1.75, 80), (3.0, 76)],
                [(.75, 73), (1.5, 69), (2.5, 66), (3.25, 69)],
                [(.0, 76), (.75, 73), (2.25, 71), (3.0, 68)],
                [(.5, 71), (1.5, 75), (2.75, 78), (3.5, 76)],
            ]
            for i, (beat, note) in enumerate(motifs[bar % 4]):
                for echo, gain, pan in [(0, 1, [.80, 1]), (.75, .26, [1, .49]), (1.5, .10, [.51, 1])]:
                    target, t = event(hook, bar, beat + echo, .52)
                    if len(t) < 2:
                        continue
                    ph = TAU * hz(note) * t
                    index = (.88 if drive else .40) * np.exp(-t / .105)
                    bell = np.sin(ph + index * np.sin(2 * ph + .3))
                    bell += .20 * np.sin(2.007 * ph + .4) * np.exp(-t / .2)
                    target += (gain * (1 - .09 * i) * bell * note_envelope(t, .009, .137))[:, None] * pan

    return kick, drums, bass, chords, hook, trigger


def stereo(mono):
    return np.repeat(mono[:, None], 2, axis=1)


def db(rms):
    return 20 * np.log10(max(float(rms), 1e-12))


def summarize(core, offsets, parts, master, plain, quantized):
    def rms(x):
        return np.sqrt(np.mean(np.square(x)))

    # Evaluate pointwise distance to the ideal beam position at the same sample.
    # This includes every sample, including kick transients and scope returns.
    active = slice(event_time(8, 1), event_time(13, 3))
    ideal = core + offsets
    error = lambda x: np.linalg.norm((x - ideal)[active], axis=1)
    stats = {
        "sample_rate": SR,
        "peak_dBFS": db(np.max(abs(quantized))),
        "four_kite_XY_displacement": {},
        "active_stem_rms_dBFS": {name: db(rms(x[active])) for name, x in parts.items()},
        "kick_to_bass_plus_chords_dB_first_100ms": {},
    }
    for tag, mix in [("constrained", master), ("plain", plain)]:
        delta = error(mix)
        stats["four_kite_XY_displacement"][tag] = dict(zip(
            ["p50", "p95", "p99"], np.percentile(delta, [50, 95, 99]).tolist()))
    beats = [slice(event_time(bar, beat), event_time(bar, beat) + SR // 10)
             for bar in range(8, 14) for beat in range(4)]
    for tag, bed in [("constrained", parts["bass"] + parts["chords"]),
                     ("plain", parts["plain_bass_chords"])]:
        k = np.concatenate([parts["kick"][b] for b in beats])
        tail = np.concatenate([bed[b] for b in beats])
        stats["kick_to_bass_plus_chords_dB_first_100ms"][tag] = db(rms(k) / rms(tail))

    # Four well separated regions, each >10% in these 40 ms windows. This tests
    # position occupancy in the full master using the predetermined split axes.
    stats["full_master_40ms_occupancy"] = {}
    for bar in [1, 5, 9, 12, 15]:
        rows = []
        dx = .085
        for start in np.linspace(event_time(bar, .3), event_time(bar, 3.7), 21).astype(int):
            x, y = quantized[start:start + round(.04 * SR)].T
            count_x = [np.mean(x < -dx), np.mean(x > dx)]
            count_y = [np.mean(y < -dx), np.mean(y > dx)]
            quadrants = [np.mean((u * x > dx) & (v * y > dx)) for u in [-1, 1] for v in [-1, 1]]
            near_axis = np.mean((abs(x) <= dx) | (abs(y) <= dx))
            rows.append([*count_x, *count_y, *quadrants, near_axis])
        stats["full_master_40ms_occupancy"][bar] = {
            "median": np.median(rows, axis=0).round(4).tolist(),
            "quadrant_min_across_all_windows": float(np.min(np.asarray(rows)[:, 4:8])),
        }
    return stats


def synthesize(export_stems=False):
    n = round(BAR_COUNT * BAR * FPS) * (SR // FPS)
    t = np.arange(n) / SR
    trace, offsets = scan_geometry(t)
    kick, drums, bass, chords, hook, trigger = build_stems(n)
    at = t / BAR
    movement = glide(at, [(0, 0), (2, .12), (4, .34), (7.75, .34), (8.25, 1),
                          (13.5, .73), (14.6, 0)])
    # One timed scale envelope for both axes. Retain the split vector proportions.
    radial = 1 + .075 * trigger * movement
    trace *= radial[:, None]
    offsets *= radial[:, None]

    kick = stereo(.138 * kick)
    drums = .15 * drums
    lead = .072 * hook
    low = stereo(.106 * bass)
    pad = .028 * chords
    # Budget the sustained parts first. Kicks and clap/hat transients stay at
    # the same level in both mixes. The plain mix also uses the same score.
    bed = low + pad
    bass_xy = low * (.68 * (1 - .78 * trigger))[:, None]
    pad_xy = pad * (.57 * (1 - .55 * trigger))[:, None]
    lead_xy = lead * (.77 * (1 - .28 * trigger))[:, None]
    parts = {"kick": kick, "drums": drums, "bass": bass_xy, "chords": pad_xy,
             "lead_and_echoes": lead_xy, "plain_bass_chords": bed}
    fade = smooth(t / .40) * smooth((t[-1] - t) / 1.18)
    trace *= fade[:, None]
    offsets *= fade[:, None]
    for part in parts.values():
        part *= fade[:, None]
    lead *= fade[:, None]
    shape = trace + offsets
    master = shape + kick + drums + bass_xy + pad_xy + lead_xy
    plain = shape + kick + drums + bed + lead
    if max(np.max(abs(master)), np.max(abs(plain))) >= 1:
        raise ValueError("Both mixes must fit PCM headroom with the shared fixed gain.")
    sf.write(OUT / "folding-kites.flac", master, SR, subtype="PCM_24")
    quantized, sample_rate = sf.read(OUT / "folding-kites.flac")
    assert sample_rate == SR and quantized.shape == master.shape
    stats = summarize(trace, offsets, parts, master, plain, quantized)
    stats["pcm_max_error"] = float(np.max(abs(quantized - master)))
    # Preserve average bed levels to isolate the timing of the ducking from
    # the baseline gain changes in A/B. Fit gain over the four-kite section.
    active = slice(event_time(8, 1), event_time(13, 3))
    const_bed = np.zeros_like(lead)
    low *= fade[:, None]
    pad *= fade[:, None]
    for dry, wet in [(low, bass_xy), (pad, pad_xy), (lead, lead_xy)]:
        gain = np.linalg.norm(wet[active]) / np.linalg.norm(dry[active])
        const_bed += gain * dry
    dynamic_bed = bass_xy + pad_xy + lead_xy
    attacks = [slice(event_time(bar, beat), event_time(bar, beat) + SR // 10)
               for bar in range(8, 13) for beat in range(4)]
    stats["equal_stem_RMS_timed_vs_constant_gain"] = {
        label: float(np.percentile(np.linalg.norm(np.concatenate([bed[b] for b in attacks]), axis=1), 95))
        for label, bed in [("timed", dynamic_bed), ("constant", const_bed)]
    }
    stats["plain_peak_dBFS"] = db(np.max(abs(plain)))
    if export_stems:
        directory = OUT / "stems"
        directory.mkdir(exist_ok=True)
        stems = {"trace": trace, "horizontal_offsets": offsets * [1, 0],
                 "vertical_offsets": offsets * [0, 1],
                 **{name: part for name, part in parts.items() if name != "plain_bass_chords"}}
        for name, part in stems.items():
            sf.write(directory / f"{name}.wav", part, SR, subtype="FLOAT")
    (OUT / "experiment-metrics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return quantized, plain, trace, offsets


class Scope:
    """Sample density with a fixed spatial scale and 22 ms phosphor decay."""

    def __init__(self, size):
        self.size = size
        self.history = np.zeros((size, size), np.float32)
        self.decay = np.exp(-1 / (FPS * .022))

    def frame(self, stereo_samples):
        size = self.size
        points = stereo_samples * [1, -1]
        pixels = np.rint((size - 1) * (.5 + .70 * points)).astype(int)
        if np.any(pixels < 0) or np.any(pixels >= size):
            raise ValueError("A point fell outside the shared XY viewport.")
        indexes = pixels[:, 1] * size + pixels[:, 0]
        counts = np.bincount(indexes, minlength=size**2).astype(np.float32).reshape(size, size)
        self.history *= self.decay
        self.history += counts
        line = cv2.GaussianBlur(self.history, (0, 0), .70)
        bloom = cv2.GaussianBlur(line, (0, 0), 3.1)
        line = 1 - np.exp(-1.51 * line)
        bloom = 1 - np.exp(-2.18 * bloom)
        channels = [np.minimum(base + core * line + glow * bloom, 255).astype(np.uint8)
                    for base, core, glow in [(6, 185, 55), (10, 218, 66), (12, 160, 22)]]
        return cv2.merge(channels)


def encode(path, width, height, frames, audio):
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{width}x{height}",
           "-framerate", str(FPS), "-i", "-", "-i", str(audio), "-map", "0:v", "-map", "1:a",
           "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-movflags", "+faststart", str(path)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ffmpeg:
        for frame in frames:
            ffmpeg.stdin.write(frame.tobytes())
        ffmpeg.stdin.close()
        if ffmpeg.wait():
            raise RuntimeError(f"FFmpeg failed to encode {path}")


def samples(x):
    samples_per_frame = SR // FPS
    return x.reshape(-1, samples_per_frame, 2)


def put_label(frame, label, origin, color=(210, 225, 219), scale=.65):
    cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_DUPLEX, scale, color, 1, cv2.LINE_AA)


def original_frames(master):
    scope = Scope(640)
    for i, chunk in enumerate(samples(master)):
        image = scope.frame(chunk)
        opening = smooth(i / 35) * smooth((225 - i) / 64)
        if opening > 0:
            put_label(image, "FOLDING KITES", (34, 54), tuple(float(opening * v) for v in (209, 235, 201)), .72)
        yield image


def lufs(path):
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
         "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    report = result.stderr.rsplit("Summary:", 1)[-1]
    return float(re.search(r"I:\s+(-?\d+\.\d+)", report)[1])


def mix_comparison(master, plain):
    size = 480
    start = round(8.5 * BAR * FPS) * (SR // FPS)
    stop = start + 4 * FPS * (SR // FPS)
    a, b = plain[start:stop], master[start:stop]
    scratch = OUT / "_mix-audition.wav"
    sf.write(scratch, a, SR, subtype="PCM_24")
    la = lufs(scratch)
    sf.write(scratch, b, SR, subtype="PCM_24")
    lb = lufs(scratch)
    target = min(la, lb, -18)
    ramp = smooth(np.arange(len(a)) / (.035 * SR)) * smooth(np.arange(len(a))[::-1] / (.035 * SR))
    audition = np.concatenate([a * 10**((target - la) / 20), b * 10**((target - lb) / 20)])
    audition *= np.tile(ramp, 2)[:, None]
    sf.write(scratch, audition, SR, subtype="PCM_24")

    def frames():
        for listen in range(2):
            left, right = Scope(size), Scope(size)
            for x, y in zip(samples(a), samples(b)):
                canvas = np.hstack([left.frame(x), right.frame(y)])
                put_label(canvas, "A   DIRECT MIX", (25, 35), (221, 242, 215) if listen == 0 else (107, 120, 114))
                put_label(canvas, "B   XY MIX", (size + 25, 35), (221, 242, 215) if listen == 1 else (107, 120, 114))
                put_label(canvas, f"Audio: {'AB'[listen]}   |   repeated passage, level matched", (25, size - 22),
                          scale=.52)
                yield canvas

    encode(OUT / "edm-mix-ab.mp4", size * 2, size, frames(), scratch)
    scratch.unlink()
    return {"unmatched_A_LUFS": la, "unmatched_B_LUFS": lb, "matched_target_LUFS": target}


def offsets_comparison(trace, offsets):
    size = 360
    start = round(9.15 * BAR * FPS) * (SR // FPS)
    stop = start + 2 * FPS * (SR // FPS)
    a = trace[start:stop]
    b = a + offsets[start:stop] * [1, 0]
    c = a + offsets[start:stop]
    scratch = OUT / "_offset-audition.wav"
    fade = smooth(np.arange(len(a)) / (.020 * SR)) * smooth(np.arange(len(a))[::-1] / (.020 * SR))
    sf.write(scratch, np.concatenate([x * fade[:, None] for x in (a, b, c)]), SR, subtype="PCM_24")

    def frames():
        for listen in range(3):
            scopes = [Scope(size) for _ in range(3)]
            for chunks in zip(samples(a), samples(b), samples(c)):
                canvas = np.hstack([scope.frame(chunk) for scope, chunk in zip(scopes, chunks)])
                for i, title in enumerate(("1   TRACE", "2   TRACE + X", "4   TRACE + X + Y")):
                    put_label(canvas, title, (i * size + 18, 32),
                              (223, 244, 204) if i == listen else (116, 131, 121), .56)
                put_label(canvas, f"Audio: {(1, 2, 4)[listen]}   |   fixed gain", (18, size - 20), scale=.52)
                yield canvas

    encode(OUT / "offset-control.mp4", size * 3, size, frames(), scratch)
    scratch.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-video", action="store_true", help="Only synthesize FLAC and metrics.")
    parser.add_argument("--stems", action="store_true", help="Also export 32-bit float DAW stems.")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    master, plain, trace, offsets = synthesize(args.stems)
    if not args.no_video:
        encode(OUT / "folding-kites.mp4", 640, 640, original_frames(master), OUT / "folding-kites.flac")
        levels = mix_comparison(master, plain)
        path = OUT / "experiment-metrics.json"
        stats = json.loads(path.read_text(encoding="utf-8"))
        stats["A_B_loudness"] = levels
        path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        offsets_comparison(trace, offsets)


if __name__ == "__main__":
    main()
