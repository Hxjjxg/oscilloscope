"""
《折页》 (Crease) — 24-second original XY oscilloscope miniature
Independent Gemini composition.

Pure stereo XY signal:
  Left  channel = X (rightward positive)
  Right channel = Y (upward positive)
  96 kHz, 24-bit PCM WAV, 24.000 seconds exact.

No video-only tracks or hidden post-FX: every visual contour, motion, fracture,
and stillness is generated directly by the audio waveform itself.

Dependencies: numpy, scipy, soundfile
Run: python score.py  -> writes master.wav in the same directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfilt
import soundfile as sf


SR = 96_000
DURATION = 24.0
N_SAMPLES = int(round(SR * DURATION))
BPM = 120.0
BEAT = 60.0 / BPM  # 0.500 s


def midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def piecewise_smooth(t: np.ndarray, keyframes: list[tuple[float, float]]) -> np.ndarray:
    """C1 smooth interpolation across (time_sec, value) keyframes."""
    out = np.full_like(t, keyframes[0][1], dtype=np.float64)
    for (t0, v0), (t1, v1) in zip(keyframes[:-1], keyframes[1:]):
        mask = (t >= t0) & (t < t1)
        if np.any(mask):
            u = (t[mask] - t0) / max(t1 - t0, 1e-12)
            s = u * u * (3.0 - 2.0 * u)
            out[mask] = v0 + (v1 - v0) * s
    out[t >= keyframes[-1][0]] = keyframes[-1][1]
    return out


# =============================================================================
# 1. GEOMETRIC SHAPES (Complex Fourier Series on Constant-Arc-Length Polygons)
# =============================================================================

def polygon_fourier(vertices: list[tuple[float, float]], max_k: int = 24, n_pts: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """
    Resample a closed 2D polygon by uniform arc length and compute its complex
    Fourier coefficients c_k for k in [-max_k, +max_k].
    Uniform arc length gives even phosphor luminance on an XY oscilloscope.
    """
    pts = np.array(vertices + [vertices[0]], dtype=np.float64)
    z_pts = pts[:, 0] + 1j * pts[:, 1]
    segs = np.diff(z_pts)
    seg_lens = np.abs(segs)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = cum[-1]

    s_grid = np.linspace(0.0, total_len, n_pts, endpoint=False)
    idx = np.searchsorted(cum, s_grid, side="right") - 1
    idx = np.clip(idx, 0, len(segs) - 1)
    frac = (s_grid - cum[idx]) / np.maximum(seg_lens[idx], 1e-12)
    z_curve = z_pts[idx] + frac * segs[idx]

    # Center strictly at origin (DC = 0) and normalize peak radius to 1.0
    z_curve -= np.mean(z_curve)
    z_curve /= np.max(np.abs(z_curve))

    spec = np.fft.fft(z_curve) / n_pts
    ks = np.arange(-max_k, max_k + 1)
    coeffs = np.array([spec[k % n_pts] for k in ks], dtype=np.complex128)
    coeffs[max_k] = 0.0  # ensure exact zero DC
    return ks, coeffs


# Three structural states of Voice 1 (the Origami Wing):
# 1) Intact symmetric folded wing (Bars 1-4)
INTACT_WING = [
    (0.00, 0.96),   # apex
    (0.86, -0.36),  # right wingtip
    (0.00, 0.12),   # central inner crease
    (-0.86, -0.36), # left wingtip
]

# 2) Taut narrowed dart for the rising wind-up tension (Bars 5-6)
TAUT_DART = [
    (0.00, 1.00),
    (0.46, -0.54),
    (0.00, -0.10),
    (-0.46, -0.54),
]

# 3) Permanently sheared / inverted wing after the 12.0s diagonal tear (Bars 9-11)
# Right wing is folded upward across the +45 deg fault line, with a sharp scar notch.
SCARRED_WING = [
    (-0.14, 0.94),  # shifted apex
    (0.28, 0.24),   # upper fault lip
    (0.92, 0.44),   # inverted right wing
    (0.16, -0.26),  # sharp scar notch
    (-0.18, -0.88), # sheared lower shard
    (-0.84, -0.24), # intact left wing
]

# 4) Soft harmonic fold / circle for the tender closing breath
SOFT_RING = [
    (np.cos(a), np.sin(a)) for a in np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
]


# =============================================================================
# 2. MUSICAL SCORE DATA
# =============================================================================

@dataclass
class MelodyNote:
    start: float          # seconds
    dur: float            # seconds
    midi: float           # starting MIDI pitch
    amp: float = 0.30     # peak XY radius
    slide_to: float | None = None
    slide_delay: float = 0.0
    slide_dur: float = 0.14
    vibrato: float = 0.0  # semitones depth
    bright_atk: float = 11.0
    bright_sus: float = 4.2
    angle_deg: float = 0.0
    offset: tuple[float, float] = (0.0, 0.0)
    shape: str = "intact"  # "intact" | "dart" | "scarred" | "soft"
    scar_spark: float = 0.0  # brief fault-line tremble on post-tear accents


@dataclass
class BassNote:
    start: float
    dur: float
    midi: float
    amp: float = 0.44
    k_drive: float = 3.2      # tanh dwell sharpness (high = twin-pole caliper, low = circle)
    width: float = 0.14       # perpendicular caliper width
    bend: float = 0.06        # 2nd-harmonic bow/bracket bend
    kink: float = 0.0         # 3rd-harmonic post-tear buckle
    angle_deg: float = 40.0
    angle_end: float | None = None
    punch: float = 0.14       # brief initial pitch thump ratio
    amp_end: float | None = None
    k_end: float | None = None
    width_end: float | None = None
    bend_end: float | None = None
    kink_end: float | None = None


def build_melody_score() -> list[MelodyNote]:
    notes: list[MelodyNote] = []

    # --- BARS 1-2 (0.00 - 4.00s): SOLO HOOK (D Dorian, playful & poised) ---
    # Bold generous radius (0.50-0.58) so the solo origami wing commands the frame
    # Phrase A1 (0.00 - 1.80s), then 0.20s visual/musical breath
    notes += [
        MelodyNote(0.000, 0.23, 62, 0.52, bright_atk=12.0, bright_sus=4.4, angle_deg=0.0, offset=(0.00, -0.05)),
        MelodyNote(0.250, 0.23, 69, 0.56, bright_atk=13.5, bright_sus=5.0, angle_deg=12.0, offset=(0.06, 0.14)),
        MelodyNote(0.500, 0.11, 67, 0.49, bright_atk=11.0, bright_sus=4.5, angle_deg=-10.0, offset=(0.02, 0.06)),
        MelodyNote(0.625, 0.11, 65, 0.49, bright_atk=10.5, bright_sus=4.2, angle_deg=-24.0, offset=(-0.04, 0.00)),
        MelodyNote(0.750, 0.48, 64, 0.53, vibrato=0.14, bright_atk=10.0, bright_sus=3.6, angle_deg=-16.0, offset=(-0.08, -0.04)),
        MelodyNote(1.250, 0.21, 65, 0.50, bright_atk=11.0, bright_sus=4.3, angle_deg=8.0, offset=(0.02, 0.04)),
        MelodyNote(1.500, 0.31, 60, 0.49, bright_atk=9.5, bright_sus=3.4, angle_deg=-30.0, offset=(-0.05, -0.14)),
    ]
    # Phrase A2 (2.00 - 3.52s), then 0.48s silence where Voice 2 enters alone!
    notes += [
        MelodyNote(2.000, 0.23, 62, 0.52, bright_atk=12.0, bright_sus=4.4, angle_deg=0.0, offset=(0.00, -0.04)),
        MelodyNote(2.250, 0.24, 71, 0.58, bright_atk=14.5, bright_sus=5.4, angle_deg=20.0, offset=(0.08, 0.16)),
        MelodyNote(2.500, 0.11, 69, 0.50, bright_atk=11.5, bright_sus=4.6, angle_deg=6.0, offset=(0.04, 0.09)),
        MelodyNote(2.625, 0.11, 67, 0.49, bright_atk=10.5, bright_sus=4.2, angle_deg=-8.0, offset=(-0.01, 0.03)),
        MelodyNote(2.750, 0.21, 65, 0.50, bright_atk=10.5, bright_sus=4.0, angle_deg=-18.0, offset=(-0.04, -0.03)),
        MelodyNote(3.000, 0.50, 64, 0.53, slide_to=62, slide_delay=0.04, slide_dur=0.15,
                   vibrato=0.12, bright_atk=11.5, bright_sus=3.4, angle_deg=0.0, offset=(0.00, -0.06)),
    ]

    # --- BARS 3-4 (4.00 - 7.46s): THE DUET (Twin-Balanced over Bass Caliper) ---
    # Slightly smaller radius (0.29-0.33) so twin chevrons stay razor-clean on the caliper poles
    notes += [
        MelodyNote(4.000, 0.23, 62, 0.30, bright_atk=13.0, bright_sus=4.8, angle_deg=15.0),
        MelodyNote(4.250, 0.23, 69, 0.33, bright_atk=14.5, bright_sus=5.4, angle_deg=28.0),
        MelodyNote(4.500, 0.11, 67, 0.28, bright_atk=12.0, bright_sus=4.8, angle_deg=8.0),
        MelodyNote(4.625, 0.11, 65, 0.28, bright_atk=11.0, bright_sus=4.4, angle_deg=-10.0),
        MelodyNote(4.750, 0.48, 64, 0.31, vibrato=0.15, bright_atk=11.0, bright_sus=4.0, angle_deg=-4.0),
        MelodyNote(5.250, 0.21, 65, 0.29, bright_atk=12.0, bright_sus=4.6, angle_deg=14.0),
        MelodyNote(5.500, 0.31, 60, 0.29, bright_atk=10.5, bright_sus=3.8, angle_deg=-22.0),

        MelodyNote(6.000, 0.23, 62, 0.31, bright_atk=13.0, bright_sus=4.8, angle_deg=10.0),
        MelodyNote(6.250, 0.24, 71, 0.34, bright_atk=15.0, bright_sus=5.8, angle_deg=32.0),
        MelodyNote(6.500, 0.11, 69, 0.29, bright_atk=12.0, bright_sus=4.8, angle_deg=16.0),
        MelodyNote(6.625, 0.11, 67, 0.28, bright_atk=11.5, bright_sus=4.5, angle_deg=0.0),
        MelodyNote(6.750, 0.21, 65, 0.29, bright_atk=11.0, bright_sus=4.2, angle_deg=-12.0),
        MelodyNote(7.000, 0.46, 64, 0.31, slide_to=62, slide_delay=0.03, slide_dur=0.14,
                   vibrato=0.12, bright_atk=12.0, bright_sus=3.8, angle_deg=4.0),
    ]
    # 7.46 - 8.00s: Voice 1 rests while Voice 2 plays its solo turnaround!

    # --- BARS 5-6 (8.00 - 11.74s): THE WIND-UP (Tightening Taut Dart) ---
    notes += [
        # Sequence 1 (Bb/A tension)
        MelodyNote(8.000, 0.22, 65, 0.30, bright_atk=13.5, bright_sus=5.5, angle_deg=20.0, shape="dart"),
        MelodyNote(8.250, 0.22, 69, 0.32, bright_atk=14.5, bright_sus=6.0, angle_deg=42.0, shape="dart"),
        MelodyNote(8.500, 0.11, 67, 0.29, bright_atk=13.0, bright_sus=5.5, angle_deg=30.0, shape="dart"),
        MelodyNote(8.625, 0.11, 65, 0.29, bright_atk=13.0, bright_sus=5.5, angle_deg=15.0, shape="dart"),
        MelodyNote(8.750, 0.22, 64, 0.31, bright_atk=14.0, bright_sus=5.8, angle_deg=5.0, shape="dart"),

        # Sequence 2 (Chromatic climb B -> C)
        MelodyNote(9.000, 0.22, 67, 0.31, bright_atk=14.5, bright_sus=6.2, angle_deg=45.0, shape="dart"),
        MelodyNote(9.250, 0.22, 71, 0.33, bright_atk=15.5, bright_sus=6.8, angle_deg=70.0, shape="dart"),
        MelodyNote(9.500, 0.11, 69, 0.30, bright_atk=14.0, bright_sus=6.0, angle_deg=55.0, shape="dart"),
        MelodyNote(9.625, 0.11, 67, 0.30, bright_atk=14.0, bright_sus=6.0, angle_deg=40.0, shape="dart"),
        MelodyNote(9.750, 0.22, 66, 0.32, bright_atk=15.0, bright_sus=6.5, angle_deg=25.0, shape="dart"),

        # Sequence 3 (Accelerating lock into singularity)
        MelodyNote(10.000, 0.22, 69, 0.32, bright_atk=15.5, bright_sus=7.2, angle_deg=90.0, shape="dart"),
        MelodyNote(10.250, 0.22, 72, 0.34, bright_atk=16.0, bright_sus=7.8, angle_deg=125.0, shape="dart"),
        MelodyNote(10.500, 0.22, 71, 0.33, bright_atk=16.0, bright_sus=7.8, angle_deg=155.0, shape="dart"),
        MelodyNote(10.750, 0.22, 72, 0.35, bright_atk=16.5, bright_sus=8.2, angle_deg=185.0, shape="dart"),

        # Climax pinch (11.00 - 11.71s -> hard cutoff into exact 0.25s blackout at 11.750s!)
        MelodyNote(11.000, 0.11, 73, 0.34, bright_atk=17.0, bright_sus=9.0, angle_deg=210.0, shape="dart"),
        MelodyNote(11.125, 0.11, 74, 0.35, bright_atk=17.5, bright_sus=9.5, angle_deg=230.0, shape="dart"),
        MelodyNote(11.250, 0.46, 73, 0.32, slide_to=73.35, slide_delay=0.10, slide_dur=0.32,
                   vibrato=0.28, bright_atk=18.0, bright_sus=11.0, angle_deg=225.0, shape="dart",
                   scar_spark=0.10),
    ]

    # --- 11.75 - 16.00s: SILENT (Blackout -> 12.0s Fracture -> Voice 2 Solo Aftermath) ---

    # --- BARS 9-10 (16.00 - 19.72s): TRANSFORMED RETURN (Scarred Wing + Bent Hook) ---
    # Same recognizable opening hook, now permanently cracked/inverted along +45 deg,
    # reharmonized over Bb/Gm/Dm, and the sunny B4 fractures down to aching Bb4!
    notes += [
        MelodyNote(16.000, 0.23, 62, 0.31, bright_atk=14.5, bright_sus=5.8, angle_deg=42.0, shape="scarred", scar_spark=0.08),
        MelodyNote(16.250, 0.23, 69, 0.34, bright_atk=16.0, bright_sus=6.6, angle_deg=52.0, shape="scarred", scar_spark=0.12),
        MelodyNote(16.500, 0.11, 67, 0.29, bright_atk=13.5, bright_sus=5.8, angle_deg=35.0, shape="scarred"),
        MelodyNote(16.625, 0.11, 65, 0.29, bright_atk=13.0, bright_sus=5.5, angle_deg=25.0, shape="scarred"),
        MelodyNote(16.750, 0.48, 64, 0.32, vibrato=0.18, bright_atk=13.5, bright_sus=5.0, angle_deg=38.0, shape="scarred"),
        MelodyNote(17.250, 0.21, 65, 0.30, bright_atk=14.0, bright_sus=5.6, angle_deg=48.0, shape="scarred"),
        MelodyNote(17.500, 0.30, 60, 0.30, bright_atk=12.5, bright_sus=4.8, angle_deg=28.0, shape="scarred"),

        # Bar 10: The fractured peak! Touches B4 (71), cracks down to Bb4 (70)!
        MelodyNote(18.000, 0.23, 62, 0.31, bright_atk=14.5, bright_sus=5.8, angle_deg=44.0, shape="scarred"),
        MelodyNote(18.250, 0.24, 71, 0.36, slide_to=70, slide_delay=0.065, slide_dur=0.045,
                   bright_atk=17.5, bright_sus=7.4, angle_deg=58.0, shape="scarred", scar_spark=0.18),
        MelodyNote(18.500, 0.11, 69, 0.30, bright_atk=14.0, bright_sus=5.8, angle_deg=40.0, shape="scarred"),
        MelodyNote(18.625, 0.11, 67, 0.29, bright_atk=13.0, bright_sus=5.4, angle_deg=30.0, shape="scarred"),
        MelodyNote(18.750, 0.21, 65, 0.30, bright_atk=13.0, bright_sus=5.2, angle_deg=22.0, shape="scarred"),
        MelodyNote(19.000, 0.72, 64, 0.32, slide_to=62, slide_delay=0.04, slide_dur=0.16,
                   vibrato=0.16, bright_atk=14.0, bright_sus=4.4, angle_deg=45.0, shape="scarred", scar_spark=0.07),
    ]

    # --- BAR 11 (20.00 - 22.05s): TENDER CODA ECHO — Voice 1 exits on its own ---
    notes += [
        MelodyNote(20.000, 0.38, 62, 0.28, bright_atk=9.5, bright_sus=3.8, angle_deg=32.0, shape="scarred"),
        MelodyNote(20.500, 0.42, 69, 0.29, bright_atk=9.0, bright_sus=3.4, angle_deg=18.0, shape="scarred"),
        # Final harmonic D5 softens into a luminous ring and folds away completely at 22.05s
        MelodyNote(21.000, 1.05, 74, 0.26, vibrato=0.10, bright_atk=6.5, bright_sus=1.8, angle_deg=0.0,
                   offset=(0.0, 0.06), shape="soft"),
    ]
    return notes


def build_bass_score() -> list[BassNote]:
    notes: list[BassNote] = []

    # --- BAR 2 TAIL (3.58 - 3.97s): VOICE 2 ENTERS ALONE! ---
    notes += [
        BassNote(3.580, 0.18, 33, amp=0.44, k_drive=3.2, width=0.26, bend=0.06, angle_deg=26.0, angle_end=34.0, punch=0.16),
        BassNote(3.780, 0.19, 36, amp=0.46, k_drive=3.4, width=0.20, bend=0.06, angle_deg=34.0, angle_end=38.0, punch=0.16),
    ]

    # --- BARS 3-4 (4.00 - 7.97s): GROOVY INDEPENDENT WALKING BASS + SOLO TURNAROUND ---
    notes += [
        BassNote(4.000, 0.44, 38, amp=0.45, k_drive=3.4, width=0.13, bend=0.06, angle_deg=38.0, angle_end=44.0, punch=0.18),
        BassNote(4.500, 0.22, 38, amp=0.41, k_drive=3.2, width=0.13, bend=0.06, angle_deg=44.0, angle_end=48.0, punch=0.12),
        BassNote(4.750, 0.46, 36, amp=0.44, k_drive=3.3, width=0.14, bend=0.07, angle_deg=48.0, angle_end=56.0, punch=0.15),
        BassNote(5.250, 0.22, 33, amp=0.42, k_drive=3.2, width=0.14, bend=0.06, angle_deg=56.0, angle_end=50.0, punch=0.14),
        BassNote(5.500, 0.44, 31, amp=0.45, k_drive=3.1, width=0.15, bend=0.07, angle_deg=50.0, angle_end=36.0, punch=0.16),

        BassNote(6.000, 0.45, 31, amp=0.45, k_drive=3.4, width=0.14, bend=0.07, angle_deg=36.0, angle_end=52.0, punch=0.18),
        BassNote(6.500, 0.44, 33, amp=0.44, k_drive=3.4, width=0.14, bend=0.07, angle_deg=52.0, angle_end=42.0, punch=0.16),
        BassNote(7.000, 0.42, 38, amp=0.45, k_drive=3.5, width=0.13, bend=0.06, angle_deg=42.0, angle_end=32.0, punch=0.18),

        # Voice 2 Solo Turnaround (7.50 - 7.97s, while Voice 1 rests!)
        BassNote(7.500, 0.22, 41, amp=0.46, k_drive=3.4, width=0.22, bend=0.09, angle_deg=32.0, angle_end=50.0, punch=0.16),
        BassNote(7.750, 0.22, 43, amp=0.48, k_drive=3.6, width=0.20, bend=0.10, angle_deg=50.0, angle_end=68.0, punch=0.16),
    ]

    # --- BARS 5-6 (8.00 - 11.74s): COILING SPRING (Shrinking Radius, Rotating, Hardening) ---
    notes += [
        BassNote(8.000, 0.46, 34, amp=0.45, amp_end=0.42, k_drive=3.6, k_end=3.9, width=0.14, bend=0.08, angle_deg=68.0, angle_end=95.0, punch=0.18),
        BassNote(8.500, 0.46, 33, amp=0.42, amp_end=0.39, k_drive=3.9, k_end=4.2, width=0.14, bend=0.09, angle_deg=95.0, angle_end=125.0, punch=0.16),
        BassNote(9.000, 0.46, 35, amp=0.39, amp_end=0.35, k_drive=4.2, k_end=4.5, width=0.13, bend=0.10, angle_deg=125.0, angle_end=160.0, punch=0.16),
        BassNote(9.500, 0.46, 36, amp=0.35, amp_end=0.31, k_drive=4.5, k_end=4.8, width=0.13, bend=0.11, angle_deg=160.0, angle_end=200.0, punch=0.16),

        BassNote(10.000, 0.46, 36, amp=0.31, amp_end=0.26, k_drive=4.8, k_end=5.2, width=0.12, bend=0.12, angle_deg=200.0, angle_end=248.0, punch=0.18),
        BassNote(10.500, 0.46, 37, amp=0.26, amp_end=0.21, k_drive=5.2, k_end=5.6, width=0.11, bend=0.13, angle_deg=248.0, angle_end=300.0, punch=0.18),
        BassNote(11.000, 0.24, 33, amp=0.21, amp_end=0.17, k_drive=5.6, k_end=5.9, width=0.10, bend=0.14, angle_deg=300.0, angle_end=335.0, punch=0.14),
        # Final tritone pinch Eb2 (39) squeezed to tight trembling center knot, ending cleanly before 11.750s vacuum!
        BassNote(11.250, 0.45, 39, amp=0.17, amp_end=0.10, k_drive=5.9, k_end=6.2, width=0.09, bend=0.15, angle_deg=335.0, angle_end=405.0, punch=0.10),
    ]

    # --- 11.75 - 13.50s: SILENT (Blackout + Fracture) ---

    # --- BAR 7.75-8 (13.50 - 15.96s): VOICE 2 SOLO AFTERMATH (Wide Bent Scarred Frame) ---
    notes += [
        BassNote(13.500, 0.70, 34, amp=0.54, k_drive=3.0, width=0.50, bend=0.28, kink=0.12,
                 angle_deg=72.0, angle_end=64.0, punch=0.10),
        BassNote(14.250, 0.46, 33, amp=0.52, k_drive=3.1, width=0.48, bend=0.28, kink=0.12,
                 angle_deg=64.0, angle_end=58.0, punch=0.12),
        BassNote(14.750, 0.50, 31, amp=0.55, k_drive=2.9, width=0.52, bend=0.30, kink=0.13,
                 angle_deg=58.0, angle_end=52.0, punch=0.12),
        BassNote(15.300, 0.66, 33, amp=0.52, amp_end=0.46, k_drive=3.2, k_end=3.6,
                 width=0.48, width_end=0.20, bend=0.28, bend_end=0.20, kink=0.12,
                 angle_deg=52.0, angle_end=45.0, punch=0.10),
    ]

    # --- BARS 9-10 (16.00 - 19.96s): REHARMONIZED HEAVY SCARRED RETURN ---
    # Permanently bent & tilted around the +45 deg fault line!
    notes += [
        # Bar 9: Bb1 (makes D-A sound heartbreaking!) -> A1 -> G1
        BassNote(16.000, 0.70, 34, amp=0.47, k_drive=3.6, width=0.16, bend=0.20, kink=0.10,
                 angle_deg=45.0, angle_end=49.0, punch=0.20),
        BassNote(16.750, 0.46, 33, amp=0.45, k_drive=3.5, width=0.16, bend=0.19, kink=0.09,
                 angle_deg=49.0, angle_end=42.0, punch=0.16),
        BassNote(17.250, 0.70, 31, amp=0.47, k_drive=3.4, width=0.17, bend=0.20, kink=0.10,
                 angle_deg=42.0, angle_end=46.0, punch=0.16),

        # Bar 10: Bb1 -> G1 (catches the B4->Bb4 crack!) -> A1 -> Bb1 -> A1 -> D2 home!
        BassNote(18.000, 0.23, 34, amp=0.46, k_drive=3.6, width=0.16, bend=0.20, kink=0.10,
                 angle_deg=46.0, angle_end=52.0, punch=0.18),
        BassNote(18.250, 0.24, 31, amp=0.49, k_drive=3.9, width=0.17, bend=0.24, kink=0.13,
                 angle_deg=52.0, angle_end=45.0, punch=0.22),
        BassNote(18.500, 0.23, 33, amp=0.46, k_drive=3.6, width=0.16, bend=0.20, kink=0.10,
                 angle_deg=45.0, angle_end=40.0, punch=0.16),
        BassNote(18.750, 0.23, 34, amp=0.46, k_drive=3.6, width=0.16, bend=0.20, kink=0.10,
                 angle_deg=40.0, angle_end=46.0, punch=0.16),
        BassNote(19.000, 0.23, 33, amp=0.46, k_drive=3.7, width=0.16, bend=0.20, kink=0.10,
                 angle_deg=46.0, angle_end=45.0, punch=0.18),
        BassNote(19.250, 0.70, 38, amp=0.47, k_drive=3.5, width=0.18, bend=0.18, kink=0.09,
                 angle_deg=45.0, angle_end=40.0, punch=0.20),
    ]

    # --- BARS 11-12 (20.00 - 23.65s): WAITING CODA — Voice 2 lingers & exits ALONE ---
    notes += [
        # Holds warm D2 while Voice 1 plays its final farewell (20.00 - 22.05s)
        BassNote(20.000, 1.92, 38, amp=0.43, amp_end=0.34, k_drive=3.2, k_end=2.4,
                 width=0.22, width_end=0.36, bend=0.15, bend_end=0.08, kink=0.08, kink_end=0.03,
                 angle_deg=40.0, angle_end=22.0, punch=0.12),

        # Voice 1 is GONE by 22.05s. Voice 2 breathes and closes the piece alone!
        BassNote(22.200, 0.36, 33, amp=0.36, amp_end=0.30, k_drive=2.0, k_end=1.2,
                 width=0.48, width_end=0.68, bend=0.06, bend_end=0.02, kink=0.02, kink_end=0.0,
                 angle_deg=22.0, angle_end=45.0, punch=0.06),
        # Final D2 melts from rounded frame -> pure serene sine circle -> shrinks to (0, 0) at 23.65s!
        BassNote(22.600, 1.05, 38, amp=0.36, amp_end=0.0, k_drive=1.2, k_end=0.15,
                 width=0.72, width_end=1.00, bend=0.02, bend_end=0.0, kink=0.0, kink_end=0.0,
                 angle_deg=45.0, angle_end=45.0, punch=0.04),
    ]
    return notes


# Subtle clockwork escapement ticks (time_sec, angle_deg, amp, freq_hz)
TICK_EVENTS: list[tuple[float, float, float, float]] = [
    # Duet pocket (Bars 3-4)
    (4.25, 130.0, 0.11, 2150.0),
    (4.75, 138.0, 0.10, 1950.0),
    (5.25, 146.0, 0.11, 2250.0),
    (5.75, 132.0, 0.10, 2000.0),
    (6.25, 128.0, 0.12, 2350.0),
    (6.75, 136.0, 0.10, 2050.0),
    (7.25, 125.0, 0.10, 1900.0),
    # Wind-up acceleration (Bars 5-6)
    (8.25, 165.0, 0.11, 2200.0),
    (8.75, 195.0, 0.12, 2350.0),
    (9.25, 225.0, 0.12, 2500.0),
    (9.75, 260.0, 0.13, 2650.0),
    (10.25, 300.0, 0.14, 2800.0),
    (10.50, 325.0, 0.12, 2950.0),
    (10.75, 350.0, 0.15, 3100.0),
    (11.00, 15.0, 0.14, 3300.0),
    (11.125, 35.0, 0.13, 3500.0),
    # Aftermath sparse pulse (Bar 8)
    (14.00, -12.0, 0.10, 1680.0),
    (14.50, -18.0, 0.09, 1520.0),
    (15.00, -24.0, 0.10, 1620.0),
    (15.75, -38.0, 0.12, 1850.0),
    # Transformed return pulse (Bars 9-10)
    (16.25, -45.0, 0.13, 2200.0),
    (16.75, -45.0, 0.11, 1950.0),
    (17.25, -45.0, 0.12, 2100.0),
    (17.75, -45.0, 0.10, 1900.0),
    (18.25, -45.0, 0.15, 2550.0),
    (18.75, -45.0, 0.12, 2150.0),
    (19.25, -45.0, 0.12, 2000.0),
]


# =============================================================================
# 3. SYNTHESIS ENGINES (100% Raw XY Waveform Generation)
# =============================================================================

def render_melody(notes: list[MelodyNote], rng: np.random.Generator) -> np.ndarray:
    """Render Voice 1 as a complex XY signal Z(t) = X(t) + 1j * Y(t)."""
    max_k = 20
    ks, c_intact = polygon_fourier(INTACT_WING, max_k=max_k)
    _, c_dart = polygon_fourier(TAUT_DART, max_k=max_k)
    _, c_scarred = polygon_fourier(SCARRED_WING, max_k=max_k)
    _, c_soft = polygon_fourier(SOFT_RING, max_k=max_k)

    shape_map = {
        "intact": c_intact,
        "dart": c_dart,
        "scarred": c_scarred,
        "soft": c_soft,
    }
    abs_k = np.abs(ks)
    # Only keep non-zero harmonics with meaningful magnitude for speed & precision
    active_idx = np.where((ks != 0) & (
        (np.abs(c_intact) > 1e-4) | (np.abs(c_dart) > 1e-4) |
        (np.abs(c_scarred) > 1e-4) | (np.abs(c_soft) > 1e-4)
    ))[0]
    ks_act = ks[active_idx]
    abs_k_act = abs_k[active_idx]

    z_out = np.zeros(N_SAMPLES, dtype=np.complex128)

    # Smooth sub-sonic center path for solo expression (kept zero during duet so caliper owns framing)
    offset_x_keys = [(0.0, 0.0)]
    offset_y_keys = [(0.0, 0.0)]
    for n in notes:
        if n.start < 3.6:
            offset_x_keys.append((n.start, n.offset[0]))
            offset_y_keys.append((n.start, n.offset[1]))
    offset_x_keys.extend([(3.60, 0.0), (20.8, 0.0), (21.1, 0.0), (22.1, 0.0), (24.0, 0.0)])
    offset_y_keys.extend([(3.60, 0.0), (20.8, 0.0), (21.1, 0.06), (22.1, 0.0), (24.0, 0.0)])

    t_all = np.arange(N_SAMPLES, dtype=np.float64) / SR
    center_z = piecewise_smooth(t_all, offset_x_keys) + 1j * piecewise_smooth(t_all, offset_y_keys)

    # Noise filter for tiny fault-line spark on post-tear accents
    sos_spark = butter(3, [1400.0, 6200.0], btype="bandpass", fs=SR, output="sos")

    for note in notes:
        i0 = int(round(note.start * SR))
        # Extra gentle release tail (32 ms, or 120 ms for long final notes)
        rel = 0.090 if note.dur >= 0.70 else 0.028
        n_len = int(round((note.dur + rel) * SR))
        i1 = min(i0 + n_len, N_SAMPLES)
        m = i1 - i0
        if m <= 0:
            continue

        lt = np.arange(m, dtype=np.float64) / SR

        # Pitch curve: optional slide + expressive vibrato
        midi_curve = np.full(m, note.midi, dtype=np.float64)
        if note.slide_to is not None:
            u_sl = smoothstep(note.slide_delay, note.slide_delay + note.slide_dur, lt)
            midi_curve = note.midi + (note.slide_to - note.midi) * u_sl
        if note.vibrato > 0.0:
            vib_env = smoothstep(0.14, 0.32, lt)
            midi_curve += note.vibrato * vib_env * np.sin(2.0 * np.pi * 5.2 * lt)

        freq = 440.0 * (2.0 ** ((midi_curve - 69.0) / 12.0))
        phase = 2.0 * np.pi * np.cumsum(freq) / SR

        # Amplitude envelope: crisp acoustic-like pluck attack -> natural breathing sustain -> cosine release
        atk = 0.008 if note.shape != "soft" else 0.035
        env = np.ones(m, dtype=np.float64)
        a_mask = lt < atk
        env[a_mask] = 0.5 - 0.5 * np.cos(np.pi * lt[a_mask] / atk)
        # Gentle organic decay during sustain (except final soft fade)
        if note.shape == "soft":
            env *= np.exp(-lt / 0.55) * (1.0 - smoothstep(note.dur - 0.12, note.dur + rel, lt))
        else:
            env *= (0.78 + 0.22 * np.exp(-lt / 0.22))
            r_mask = lt >= note.dur
            env[r_mask] *= 0.5 + 0.5 * np.cos(np.pi * np.clip((lt[r_mask] - note.dur) / rel, 0.0, 1.0))

        # Dynamic brightness = geometric corner sharpness!
        # Sharp corners on attack (bright plucked transient) -> warmer rounded sustain
        bright = note.bright_sus + (note.bright_atk - note.bright_sus) * np.exp(-lt / 0.045)
        if note.shape == "soft":
            # Smoothly morph scarred wing -> soft luminous ring during final note!
            morph = smoothstep(0.0, note.dur * 0.85, lt)
            c_a = shape_map["scarred"][active_idx]
            c_b = shape_map["soft"][active_idx]
        else:
            c_base = shape_map[note.shape][active_idx]

        # Synthesize bandlimited complex Fourier polygon
        z_note = np.zeros(m, dtype=np.complex128)
        for j, (k, ak) in enumerate(zip(ks_act, abs_k_act)):
            # Harmonic lowpass (corner rounding) + anti-aliasing brickwall at 13.5 kHz
            w_corner = 1.0 / np.sqrt(1.0 + (ak / bright) ** 4)
            w_aa = 1.0 / np.sqrt(1.0 + ((ak * freq) / 13500.0) ** 6)
            w = w_corner * w_aa
            if note.shape == "soft":
                c_eff = (1.0 - morph) * c_a[j] + morph * c_b[j]
            else:
                c_eff = c_base[j]
            z_note += c_eff * w * np.exp(1j * k * phase)

        # Gentle physical breathing rotation during sustain
        rot_rad = np.deg2rad(note.angle_deg) + 0.08 * np.sin(2.0 * np.pi * 1.4 * lt) * smoothstep(0.10, 0.35, lt)
        if note.start >= 11.20 and note.start < 11.75:
            # High-tension rapid micro-shiver before the 11.75s blackout!
            rot_rad += 0.22 * np.sin(2.0 * np.pi * 24.0 * lt)
            env *= (1.0 - 0.35 * smoothstep(0.15, 0.48, lt))

        z_note *= (note.amp * env) * np.exp(1j * rot_rad)

        # Optional brief diagonal fault-line spark on post-tear accents
        if note.scar_spark > 0.0:
            raw_n = rng.standard_normal(m)
            sp = sosfilt(sos_spark, raw_n)
            sp /= max(np.max(np.abs(sp)), 1e-9)
            sp_env = np.exp(-lt / 0.022) * (1.0 - np.exp(-lt / 0.0015))
            # Flash perpendicular to the +45 deg scar line
            z_note += (note.scar_spark * sp * sp_env) * np.exp(1j * np.deg2rad(-45.0))

        # Apply smooth sub-sonic center drift only while this note is sounding (scaled by env)
        if note.start < 3.6 or note.start >= 20.9:
            z_note += center_z[i0:i1] * env

        z_out[i0:i1] += z_note

    return z_out


def render_bass(notes: list[BassNote]) -> np.ndarray:
    """
    Render Voice 2 (the Bass Caliper / Gravity Frame) as complex XY Z(t).
    Uses smooth tanh(k * sin(phi)) dual-pole dwell along its major axis so that
    when Voice 1 is added linearly, two crisp twin silhouettes perch at the poles.
    """
    z_out = np.zeros(N_SAMPLES, dtype=np.complex128)

    for note in notes:
        i0 = int(round(note.start * SR))
        is_coda_fade = (note.amp_end is not None and note.amp_end == 0.0)
        rel = 0.045 if not is_coda_fade else 0.020
        n_len = int(round((note.dur + rel) * SR))
        i1 = min(i0 + n_len, N_SAMPLES)
        m = i1 - i0
        if m <= 0:
            continue

        lt = np.arange(m, dtype=np.float64) / SR
        u = np.clip(lt / max(note.dur, 1e-9), 0.0, 1.0)
        us = u * u * (3.0 - 2.0 * u)

        # Pitch with brief acoustic-style downward thump at attack
        f0 = midi_to_hz(note.midi)
        freq = f0 * (1.0 + note.punch * np.exp(-lt / 0.016))
        phi = 2.0 * np.pi * np.cumsum(freq) / SR

        # Parameter ramps across the note
        amp_e = note.amp if note.amp_end is None else note.amp_end
        k_e = note.k_drive if note.k_end is None else note.k_end
        w_e = note.width if note.width_end is None else note.width_end
        b_e = note.bend if note.bend_end is None else note.bend_end
        kk_e = note.kink if note.kink_end is None else note.kink_end
        ang_e = note.angle_deg if note.angle_end is None else note.angle_end

        amp_t = note.amp + (amp_e - note.amp) * us
        k_t = note.k_drive + (k_e - note.k_drive) * us
        w_t = note.width + (w_e - note.width) * us
        b_t = note.bend + (b_e - note.bend) * us
        kk_t = note.kink + (kk_e - note.kink) * us
        ang_t = np.deg2rad(note.angle_deg + (ang_e - note.angle_deg) * us)

        # Amplitude envelope
        atk = 0.011 if note.start < 13.5 else 0.022
        env = np.ones(m, dtype=np.float64)
        a_mask = lt < atk
        env[a_mask] = 0.5 - 0.5 * np.cos(np.pi * lt[a_mask] / atk)
        if not is_coda_fade:
            env *= (0.86 + 0.14 * np.exp(-lt / 0.16))
            r_mask = lt >= note.dur
            env[r_mask] *= 0.5 + 0.5 * np.cos(np.pi * np.clip((lt[r_mask] - note.dur) / rel, 0.0, 1.0))
        else:
            # Smooth final shrink to (0, 0)
            env *= (1.0 - smoothstep(0.0, note.dur, lt)) ** 1.35

        # Major axis: dual-pole rounded-square dwell (warm odd-harmonic hollow bass)
        major = np.tanh(k_t * np.sin(phi)) / np.tanh(np.maximum(k_t, 1e-4))
        # Minor axis: caliper width (fundamental quadrature) + 2nd-harmonic bow + 3rd-harmonic scar buckle
        minor = (
            w_t * np.cos(phi)
            + b_t * np.cos(2.0 * phi)
            + kk_t * np.sin(3.0 * phi)
        )

        # Normalize local peak gently so width/bend changes stay dynamically consistent
        local_z = (major + 1j * minor) / np.sqrt(1.0 + 0.32 * (w_t ** 2 + b_t ** 2 + kk_t ** 2))
        z_note = (amp_t * env) * local_z * np.exp(1j * ang_t)
        z_out[i0:i1] += z_note

    return z_out


def render_ticks(events: list[tuple[float, float, float, float]], rng: np.random.Generator) -> np.ndarray:
    """Crisp, tiny mechanical escapement ticks along specified axes."""
    z_out = np.zeros(N_SAMPLES, dtype=np.complex128)
    sos_hi = butter(2, [2200.0, 8500.0], btype="bandpass", fs=SR, output="sos")

    for t0, ang_deg, amp, freq in events:
        i0 = int(round(t0 * SR))
        m = int(round(0.032 * SR))
        i1 = min(i0 + m, N_SAMPLES)
        m = i1 - i0
        if m <= 0:
            continue
        lt = np.arange(m, dtype=np.float64) / SR
        # Two-partial woody/metallic click + micro-transient noise
        sig = 0.72 * np.sin(2.0 * np.pi * freq * lt) + 0.28 * np.sin(2.0 * np.pi * (freq * 1.49) * lt)
        env = np.exp(-lt / 0.0055) * (1.0 - np.exp(-lt / 0.0004))
        nz = sosfilt(sos_hi, rng.standard_normal(m))
        nz /= max(np.max(np.abs(nz)), 1e-9)
        nz_env = np.exp(-lt / 0.0022)

        # Tiny perpendicular width so tick reads as a crisp sparkling glyph
        z_tick = (sig * env + 0.35 * nz * nz_env * 1j) * amp * np.exp(1j * np.deg2rad(ang_deg))
        z_out[i0:i1] += z_tick

    return z_out


def render_fracture_turn(rng: np.random.Generator) -> np.ndarray:
    """
    THE UNFORGETTABLE AUDIOVISUAL TURN (12.000 - 13.45s):
      12.000s: Massive +45 deg diagonal tear across the entire XY frame
               (sub-drop + jagged perpendicular crackle + steel hinge snap).
      12.500s: -45 deg perpendicular counter-shear whip.
      13.000s & 13.250s: Two crisp mechanical ratchet locks rotating the world upright.
    """
    z_out = np.zeros(N_SAMPLES, dtype=np.complex128)

    # --- Event 1 (12.000s): THE DIAGONAL TEAR (+45 deg) ---
    i0 = int(round(12.000 * SR))
    m = int(round(0.48 * SR))
    lt = np.arange(m, dtype=np.float64) / SR

    # Longitudinal (+45 deg): massive downward pitched sub-drop (155 Hz -> 36.7 Hz D1)
    f_sub = 36.7 + 118.3 * np.exp(-lt / 0.065)
    phi_sub = 2.0 * np.pi * np.cumsum(f_sub) / SR
    sub_env = (1.0 - np.exp(-lt / 0.0012)) * np.exp(-lt / 0.24) * (1.0 - smoothstep(0.38, 0.48, lt))
    longit = 0.90 * (np.tanh(2.5 * np.sin(phi_sub)) / np.tanh(2.5)) * sub_env

    # Transverse (-45 deg): shaped crackle-teeth + metallic glass-hinge ring
    sos_tear = butter(4, [480.0, 5200.0], btype="bandpass", fs=SR, output="sos")
    nz = sosfilt(sos_tear, rng.standard_normal(m))
    nz /= max(np.max(np.abs(nz)), 1e-9)
    nz_env = (1.0 - np.exp(-lt / 0.0008)) * np.exp(-lt / 0.068)

    metal = (
        0.50 * np.sin(2.0 * np.pi * 880.0 * lt + 1.2 * np.sin(2.0 * np.pi * 1318.5 * lt) * np.exp(-lt / 0.05))
        + 0.30 * np.sin(2.0 * np.pi * 1975.0 * lt)
        + 0.20 * np.sin(2.0 * np.pi * 2793.0 * lt)
    )
    metal_env = (1.0 - np.exp(-lt / 0.0008)) * np.exp(-lt / 0.13)
    transv = 0.56 * nz * nz_env + 0.17 * metal * metal_env

    z_tear = (longit + 1j * transv) * np.exp(1j * np.deg2rad(45.0))
    z_out[i0:i0 + m] += z_tear

    # --- Event 2 (12.500s): THE COUNTER-SHEAR (-45 deg) ---
    i0 = int(round(12.500 * SR))
    m = int(round(0.42 * SR))
    lt = np.arange(m, dtype=np.float64) / SR

    f_whip = 73.4 + 165.0 * np.exp(-lt / 0.040)
    phi_whip = 2.0 * np.pi * np.cumsum(f_whip) / SR
    whip_env = (1.0 - np.exp(-lt / 0.0010)) * np.exp(-lt / 0.14) * (1.0 - smoothstep(0.32, 0.42, lt))
    longit2 = 0.68 * (np.tanh(2.2 * np.sin(phi_whip)) / np.tanh(2.2)) * whip_env

    sos_snap = butter(4, [1100.0, 7400.0], btype="bandpass", fs=SR, output="sos")
    nz2 = sosfilt(sos_snap, rng.standard_normal(m))
    nz2 /= max(np.max(np.abs(nz2)), 1e-9)
    nz2_env = (1.0 - np.exp(-lt / 0.0006)) * np.exp(-lt / 0.042)
    transv2 = 0.44 * nz2 * nz2_env

    z_out[i0:i0 + m] += (longit2 + 1j * transv2) * np.exp(1j * np.deg2rad(-45.0))

    # --- Events 3 & 4 (13.000s & 13.250s): TWIN RATCHET LOCKS (rotating frame upright!) ---
    ratchets = [
        (13.000, 18.0, 0.56, 480.0, 1490.0),
        (13.250, 82.0, 0.62, 580.0, 1760.0),
    ]
    sos_r = butter(3, [1500.0, 8000.0], btype="bandpass", fs=SR, output="sos")
    for t_r, ang_r, amp_r, f_lo, f_hi in ratchets:
        i0 = int(round(t_r * SR))
        m = int(round(0.14 * SR))
        lt = np.arange(m, dtype=np.float64) / SR

        body = (0.65 * np.sin(2.0 * np.pi * f_lo * lt) + 0.35 * np.sin(2.0 * np.pi * f_hi * lt))
        body_env = (1.0 - np.exp(-lt / 0.0006)) * np.exp(-lt / 0.024) * (1.0 - smoothstep(0.10, 0.14, lt))

        nz_r = sosfilt(sos_r, rng.standard_normal(m))
        nz_r /= max(np.max(np.abs(nz_r)), 1e-9)
        nz_r_env = (1.0 - np.exp(-lt / 0.0005)) * np.exp(-lt / 0.011)

        z_rat = (amp_r * body * body_env + 1j * (0.34 * amp_r * nz_r * nz_r_env)) * np.exp(1j * np.deg2rad(ang_r))
        z_out[i0:i0 + m] += z_rat

    return z_out


def soft_limit_xy(x: np.ndarray, threshold: float = 0.93, ceiling: float = 0.985) -> tuple[np.ndarray, int]:
    """
    Transparent safety limiter that leaves all samples within [-threshold, +threshold]
    bit-identical (preserving exact XY geometry) and smoothly cushions rare peaks.
    """
    ax = np.abs(x)
    over = ax > threshold
    n_over = int(np.sum(over))
    if n_over == 0:
        return x, 0
    out = x.copy()
    span = ceiling - threshold
    excess = (ax[over] - threshold) / span
    out[over] = np.sign(x[over]) * (threshold + span * np.tanh(excess))
    return out, n_over


def main() -> None:
    rng = np.random.default_rng(20260401)

    melody_notes = build_melody_score()
    bass_notes = build_bass_score()

    z_mel = render_melody(melody_notes, rng)
    z_bass = render_bass(bass_notes)
    z_ticks = render_ticks(TICK_EVENTS, rng)
    z_turn = render_fracture_turn(rng)

    # Pure linear superposition of independent voices
    z_total = z_mel + z_bass + z_ticks + z_turn

    # Ensure clean 10ms fade-in / fade-out boundaries (already near-zero, guarantees zero clicks)
    fade_n = int(0.010 * SR)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade_n) / fade_n)
    z_total[:fade_n] *= ramp
    z_total[-fade_n:] *= ramp[::-1]

    # Separate into stereo X (Left) and Y (Right)
    x = np.real(z_total).astype(np.float64)
    y = np.imag(z_total).astype(np.float64)

    # Safety check & transparent headroom cushion
    x, n_lim_x = soft_limit_xy(x, threshold=0.93, ceiling=0.985)
    y, n_lim_y = soft_limit_xy(y, threshold=0.93, ceiling=0.985)

    stereo = np.stack([x, y], axis=1)

    out_path = Path(__file__).resolve().parent / "master.wav"
    sf.write(out_path, stereo, SR, subtype="PCM_24")

    # Concise objective verification readout
    peak_l = float(np.max(np.abs(x)))
    peak_r = float(np.max(np.abs(y)))
    rms_l = float(np.sqrt(np.mean(x * x)))
    rms_r = float(np.sqrt(np.mean(y * y)))
    dc_l = float(np.mean(x))
    dc_r = float(np.mean(y))
    print(f"Wrote {out_path.name}: {DURATION:.3f}s @ {SR} Hz, 24-bit stereo PCM ({N_SAMPLES} frames)")
    print(f"Peak L/R: {peak_l:.4f} / {peak_r:.4f}  |  RMS L/R: {rms_l:.4f} / {rms_r:.4f}  |  DC L/R: {dc_l:+.6f} / {dc_r:+.6f}")
    print(f"Soft-limited samples L/R: {n_lim_x} / {n_lim_y}")

    # Section-by-section RMS & stereo balance audit
    sections = [
        ("00.0-03.55 Solo Hook", 0.00, 3.55),
        ("03.55-04.00 V2 Solo Entry", 3.55, 4.00),
        ("04.00-07.45 Twin Duet", 4.00, 7.45),
        ("07.45-08.00 V2 Turnaround", 7.45, 8.00),
        ("08.00-11.75 Wind-Up", 8.00, 11.75),
        ("11.75-12.00 Vacuum", 11.75, 12.00),
        ("12.00-13.45 Fracture Turn", 12.00, 13.45),
        ("13.50-16.00 V2 Aftermath", 13.50, 16.00),
        ("16.00-20.00 Scarred Return", 16.00, 20.00),
        ("20.00-22.05 Coda Farewell", 20.00, 22.05),
        ("22.05-23.65 V2 Solo Exit", 22.05, 23.65),
        ("23.65-24.00 End Tail", 23.65, 24.00),
    ]
    print("\nSection audit (RMS L / RMS R | Peak):")
    for label, t0, t1 in sections:
        s0, s1 = int(round(t0 * SR)), int(round(t1 * SR))
        sl, sr_ = x[s0:s1], y[s0:s1]
        rl = float(np.sqrt(np.mean(sl * sl)))
        rr = float(np.sqrt(np.mean(sr_ * sr_)))
        pk = float(max(np.max(np.abs(sl)), np.max(np.abs(sr_))))
        print(f"  {label:26s}: {rl:.4f} / {rr:.4f}  (L/R={rl/(rr+1e-9):.2f})  pk={pk:.4f}")


if __name__ == "__main__":
    main()
