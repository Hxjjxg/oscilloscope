import os
import subprocess
import numpy as np
import soundfile as sf
from numba import njit
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfilt, stft, welch

OUT_DIR = r'F:\oscilloscope\primer-lab\experiments\minkowski_etude'
FIG_DIR = r'F:\oscilloscope\primer-lab\figures'
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

SR = 192000
BPM = 128.0
BEAT_S = 60.0 / BPM          # 0.46875 s
BAR_S = 4.0 * BEAT_S         # 1.875 s
NUM_BARS = 24
DUR = NUM_BARS * BAR_S       # 45.000 s
N_SAMPLES = int(round(DUR * SR))

# Musical Progression (D minor / F major modal, 24 bars):
# [bass_midi (Y scan), x_sq_midi (X split), y_sq_midi (Y split)]
# Rule verified from Iteration 1 audit: X and Y split voices NEVER collide in unison pitch
# (prevents correlated-frequency 4->2 diagonal collapse!), always forming true 3-4 voice chords!
BAR_CHORDS = np.array([
    # Act I: Genesis (Bars 0-3)
    [38, 50, 57],  # 0: Dm (D2, D3, A3)
    [38, 50, 57],  # 1: Dm
    [34, 46, 53],  # 2: Bb (Bb1, Bb2, F3)
    [33, 45, 52],  # 3: A  (A1, A2, E3)
    # Act II: Minkowski 1 -> 2 -> 4 Split (Bars 4-9)
    [38, 50, 57],  # 4: Dm (1->2 split: +D3 square on X)
    [34, 46, 53],  # 5: Bb (2 globes: +Bb2 square on X)
    [31, 43, 50],  # 6: Gm (2->4 split: +D3 pulse on Y)
    [33, 45, 52],  # 7: A  (4 globes: A1 + A2 + E3)
    [38, 53, 57],  # 8: Dm (4 globes FULL non-octave: D2 + F3 + A3!)
    [34, 50, 58],  # 9: Bb (Bb1 + D3 + Bb3 -> distinct from D3 even during arp!)
    # Act III: EDM Hard-Sidechain Drop (Bars 10-15)
    [38, 53, 57],  # 10: Dm (Circular Shockwave Kick + 4 Globes)
    [34, 50, 58],  # 11: Bb
    [31, 46, 55],  # 12: Gm (Hybrid Kick + Crisp Snare)
    [33, 48, 55],  # 13: Am7 (A1 + C3 + G3)
    [38, 53, 60],  # 14: Dm7 (D2 + F3 + C4)
    [36, 52, 59],  # 15: Cmaj7 (C2 + E3 + B3)
    # Act IV: Stepped Dot Constellation & Audio-Rate TDM (Bars 16-19)
    [34, 50, 57],  # 16: Bbmaj7 (Dot Sphere)
    [36, 52, 59],  # 17: Cmaj7  (Dot Sphere + Pink Nebula)
    [38, 50, 57],  # 18: Dm     (Audio-rate TDM: Octahedron + Checkered Ring)
    [33, 45, 55],  # 19: A7     (Audio-rate TDM)
    # Act V: Grand Synthesis Climax & Resolution (Bars 20-23)
    [38, 53, 60],  # 20: Dm7 (4 Globes + Full Groove)
    [34, 50, 57],  # 21: Bbmaj7
    [36, 52, 55],  # 22: C   (4 -> 2 -> 1 collapse)
    [38, 50, 57],  # 23: Dm  (1 globe -> line -> point)
], dtype=np.float64)


@njit(cache=True)
def smoothstep(x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x * x * (3.0 - 2.0 * x)


@njit(cache=True)
def midi_to_hz(m):
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


@njit(cache=True)
def build_octahedron_point(u, rot_x, rot_y, rot_z, scale):
    vx = np.array([1.0, -1.0, 0.0, 0.0, 0.0, 0.0])
    vy = np.array([0.0, 0.0, 1.0, -1.0, 0.0, 0.0])
    vz = np.array([0.0, 0.0, 0.0, 0.0, 1.0, -1.0])
    walk = np.array([0, 2, 4, 0, 3, 4, 1, 2, 5, 0, 3, 5, 1, 3, 1, 4, 2, 5, 0])
    n_seg = len(walk) - 1
    pos = (u % 1.0) * n_seg
    idx = int(pos)
    frac = pos - idx
    a = walk[idx]
    b = walk[idx + 1]
    px = vx[a] + (vx[b] - vx[a]) * frac
    py = vy[a] + (vy[b] - vy[a]) * frac
    pz = vz[a] + (vz[b] - vz[a]) * frac

    cx, sx = np.cos(rot_x), np.sin(rot_x)
    cy, sy = np.cos(rot_y), np.sin(rot_y)
    cz, sz = np.cos(rot_z), np.sin(rot_z)
    y1 = py * cx - pz * sx
    z1 = py * sx + pz * cx
    x2 = px * cy + z1 * sy
    z2 = -px * sy + z1 * cy
    x3 = x2 * cz - y1 * sz
    y3 = x2 * sz + y1 * cz
    persp = 2.6 / (3.2 - z2)
    return x3 * persp * scale, y3 * persp * scale


@njit(cache=True)
def synthesize_etude(n_samples, sr, bar_chords, pink_l, pink_r, hat_l, hat_r, snr_l, snr_r):
    out = np.zeros((n_samples, 2), dtype=np.float64)

    ph_lat = 0.0
    ph_lon = 0.0
    ph_chk = 0.0
    ph_sqx = 0.0
    ph_sqy = 0.0
    ph_kick = 0.0
    ph_dot = 0.0
    ph_mini = 0.0
    ph_oct = 0.0
    ph_tdm = 0.0

    f0_s = midi_to_hz(bar_chords[0, 0])
    fx_s = midi_to_hz(bar_chords[0, 1])
    fy_s = midi_to_hz(bar_chords[0, 2])

    # 24 vertices on 3D Fibonacci sphere for Act IV Dot Constellation
    n_dots = 24
    dot_x = np.zeros(n_dots)
    dot_y = np.zeros(n_dots)
    dot_z = np.zeros(n_dots)
    golden = np.pi * (3.0 - np.sqrt(5.0))
    for k in range(n_dots):
        yy = 1.0 - (k / (n_dots - 1.0)) * 2.0
        rr = np.sqrt(max(0.0, 1.0 - yy * yy))
        th = golden * k
        dot_x[k] = np.cos(th) * rr
        dot_y[k] = yy
        dot_z[k] = np.sin(th) * rr

    # Musical arpeggio intervals chosen so X and Y voices never collide in unison!
    arp_x_pat = np.array([0.0, 0.0, 2.0, 0.0, -2.0, 0.0, 3.0, 2.0])
    arp_y_pat = np.array([0.0, 0.0, 0.0, 2.0, 0.0, 4.0, 0.0, 2.0])

    inv_sr = 1.0 / sr
    TWO_PI = 2.0 * np.pi

    for i in range(n_samples):
        t = i * inv_sr
        beat_total = t / BEAT_S
        bar = int(beat_total // 4.0)
        if bar >= len(bar_chords):
            bar = len(bar_chords) - 1
        beat_in_bar = beat_total - bar * 4.0
        beat_frac = beat_total - np.floor(beat_total)
        eighth_idx = int(beat_in_bar * 2.0) % 8

        m_bass = bar_chords[bar, 0]
        m_x = bar_chords[bar, 1]
        m_y = bar_chords[bar, 2]

        if bar in (8, 9, 14, 15, 20, 21):
            m_x += arp_x_pat[eighth_idx]
            if bar in (14, 15, 20, 21):
                m_y += arp_y_pat[eighth_idx]
        # Guard against unison collision between X and Y split voices
        if abs(m_x - m_y) < 1.5:
            m_y += 5.0

        det_x = 1.6 if bar >= 6 else 0.45
        det_y = 2.4 if bar >= 7 else 0.0

        f0_tgt = midi_to_hz(m_bass)
        fx_tgt = midi_to_hz(m_x) + det_x
        fy_tgt = midi_to_hz(m_y) + det_y

        glide = 0.00055
        f0_s += (f0_tgt - f0_s) * glide
        fx_s += (fx_tgt - fx_s) * glide
        fy_s += (fy_tgt - fy_s) * glide

        ph_lat = (ph_lat + f0_s * inv_sr) % 1.0
        scan_mult = 8.0
        ph_lon = (ph_lon + (f0_s * scan_mult) * inv_sr) % 1.0
        ph_chk = (ph_chk + (f0_s * scan_mult * 8.0) * inv_sr) % 1.0
        ph_sqx = (ph_sqx + fx_s * inv_sr) % 1.0
        ph_sqy = (ph_sqy + fy_s * inv_sr) % 1.0
        ph_dot = (ph_dot + (f0_s * 1.5) * inv_sr) % 1.0
        ph_mini = (ph_mini + 3800.0 * inv_sr) % 1.0
        ph_oct = (ph_oct + (f0_s * 2.0) * inv_sr) % 1.0
        ph_tdm = (ph_tdm + 88.0 * inv_sr) % 1.0

        # Structural envelopes
        unfold = smoothstep((t - 0.6) / 3.0)
        close_split = 1.0 - smoothstep((t - 41.25) / 2.2)
        close_glob = 1.0 - smoothstep((t - 43.2) / 1.4)
        master_env = smoothstep(t / 0.15) * (1.0 - smoothstep((t - 44.5) / 0.5))

        split_x_amt = smoothstep((t - 7.5) / 1.8) * close_split
        split_y_amt = smoothstep((t - 11.25) / 1.6) * close_split

        act4_dot_w = smoothstep((t - 29.8) / 0.4) * (1.0 - smoothstep((t - 33.55) / 0.4))
        act4_tdm_w = smoothstep((t - 33.55) / 0.4) * (1.0 - smoothstep((t - 37.3) / 0.4))
        globe_act_w = 1.0 - max(act4_dot_w, act4_tdm_w)

        # 1. BASE 3D CHECKERED GLOBE (Refined bold checkerboard density matching Primer!)
        u_lat = 2.0 * ph_lat - 1.0
        lat = np.arcsin(max(-0.995, min(0.995, u_lat)))
        r_lat = np.cos(lat)
        lon = (2.0 * ph_lon - 1.0) * (0.5 * np.pi)

        X3 = r_lat * np.sin(lon)
        Y3 = np.sin(lat)
        Z3 = r_lat * np.cos(lon)

        tilt = 0.34 + 0.12 * np.sin(0.55 * t)
        ct, st = np.cos(tilt), np.sin(tilt)
        X_g = X3
        Y_g = (Y3 * ct - Z3 * st) * (0.04 + 0.96 * unfold * close_glob)

        rot_ang = 0.85 * t
        chk_lon = 1.0 if np.sin(6.0 * (lon + rot_ang)) >= 0.0 else -1.0
        chk_lat = 1.0 if np.sin(6.0 * lat) >= 0.0 else -1.0
        checker = 0.5 + 0.5 * (chk_lon * chk_lat)

        g_rad = (0.44 - 0.12 * split_x_amt - 0.07 * split_y_amt) * (0.15 + 0.85 * close_glob)
        # Scale checkerboard wiggle to 0.72 * scanline spacing so filled cells form bold crisp tiles!
        wiggle_amp = (0.72 * (2.0 * g_rad / scan_mult)) * unfold * close_glob
        chk_wiggle = wiggle_amp * (1.0 if ph_chk < 0.5 else -1.0) * checker * (0.35 + 0.65 * r_lat)

        gx = g_rad * X_g
        gy = g_rad * Y_g + chk_wiggle

        # 2. ADDITIVE 2-LEVEL SQUARE/PULSE-WAVE MULTIPLEXING (1 -> 2 -> 4)
        duty_x = 0.15 + 0.35 * smoothstep((t - 7.5) / 1.5)
        duty_y = 0.34 + 0.14 * smoothstep((t - 13.0) / 2.0)

        sq_x = 1.0 if ph_sqx < duty_x else -1.0
        sq_y = 1.0 if ph_sqy < duty_y else -1.0

        split_rot = 0.55 * (1.0 - smoothstep((t - 8.8) / 1.5)) + 0.08 * np.sin(0.8 * t) * split_y_amt
        cs, ss = np.cos(split_rot), np.sin(split_rot)

        off_x_raw = 0.32 * split_x_amt * sq_x
        off_y_raw = 0.30 * split_y_amt * sq_y
        off_x = off_x_raw * cs - off_y_raw * ss
        off_y = off_x_raw * ss + off_y_raw * cs

        x_glob = gx + off_x
        y_glob = gy + off_y

        orb_ang = 0.22 * np.sin(1.1 * t) if bar in (8, 9, 20, 21) else 0.0
        co, so = np.cos(orb_ang), np.sin(orb_ang)
        x_glob_r = x_glob * co - y_glob * so
        y_glob_r = x_glob * so + y_glob * co

        # 3. ACT IV-A: STEPPED MINI-CIRCLE 3D DOT CONSTELLATION
        x_dot = 0.0
        y_dot = 0.0
        if act4_dot_w > 0.001:
            idx_d = int(ph_dot * n_dots) % n_dots
            ry_d = t * 0.9
            rx_d = 0.45 + 0.2 * np.sin(t * 0.6)
            dx0, dy0, dz0 = dot_x[idx_d], dot_y[idx_d], dot_z[idx_d]
            cy_d, sy_d = np.cos(ry_d), np.sin(ry_d)
            cx_d, sx_d = np.cos(rx_d), np.sin(rx_d)
            dx1 = dx0 * cy_d + dz0 * sy_d
            dz1 = -dx0 * sy_d + dz0 * cy_d
            dy2 = dy0 * cx_d - dz1 * sx_d
            dz2 = dy0 * sx_d + dz1 * cx_d
            persp = 2.4 / (3.1 - dz2)
            mr = (0.024 + 0.015 * max(0.0, dz2)) * persp
            x_dot = dx1 * persp * 0.58 + mr * np.cos(TWO_PI * ph_mini)
            y_dot = dy2 * persp * 0.58 + mr * np.sin(TWO_PI * ph_mini)
            if bar == 17:
                neb = 0.052 * smoothstep((t - 31.875) / 0.8)
                x_dot += neb * pink_l[i]
                y_dot += neb * pink_r[i]

        # 4. ACT IV-B: SUB-FRAME AUDIO-RATE TDM (Octahedron + Outer Shimmering Ring)
        x_tdm = 0.0
        y_tdm = 0.0
        if act4_tdm_w > 0.001:
            if ph_tdm < 0.48:
                x_tdm, y_tdm = build_octahedron_point(ph_oct, 0.6 + t * 0.7, t * 1.1, t * 0.4, 0.34)
            else:
                ang_r = TWO_PI * ph_lat + t * 0.4
                rad_mod = 0.60 + 0.095 * np.sin(TWO_PI * ph_lon)
                x_tdm = rad_mod * np.cos(ang_r)
                y_tdm = rad_mod * np.sin(ang_r)

        x_scene = globe_act_w * x_glob_r + act4_dot_w * x_dot + act4_tdm_w * x_tdm
        y_scene = globe_act_w * y_glob_r + act4_dot_w * y_dot + act4_tdm_w * y_tdm

        # 5. REFINED FLAT-TOP HARD SIDECHAIN KICK & SNARE (Zero chopping of kick rings!)
        has_kick = (10 <= bar <= 15) or (18 <= bar <= 21)
        has_snare = (12 <= bar <= 15) or (20 <= bar <= 21)
        has_hat = (8 <= bar <= 15) or (17 <= bar <= 21)

        kick_x = 0.0
        kick_y = 0.0
        duck = 1.0

        if has_kick:
            t_beat = beat_frac * BEAT_S
            if t_beat < inv_sr * 1.5:
                ph_kick = 0.0
            if t_beat < 0.165:
                # Authentic EDM sub-bass kick sweep: 220 Hz -> 46 Hz!
                kf = 46.0 + 174.0 * np.exp(-t_beat / 0.016)
                ph_kick += TWO_PI * kf * inv_sr
                k_att = smoothstep(t_beat / 0.0018)
                # Clean tail cutoff by 150ms so off-beat graphics are 100% pure!
                k_dec = np.exp(-t_beat / 0.058) * (1.0 - smoothstep((t_beat - 0.115) / 0.045))
                k_amp = 0.76 * k_att * k_dec

                # FLAT-TOP HARD DUCK (like Primer!):
                # 0..78 ms: 100% muted (duck=0.0) -> UNBROKEN, BLAZING shockwave ring or diagonal bolt!
                # 78..135 ms: smooth crisp EDM sidechain pump release back to 1.0!
                if t_beat < 0.078:
                    duck = 0.0
                else:
                    duck = smoothstep((t_beat - 0.078) / 0.058)

                # Contrast Quadrature Circular Shockwave Kick vs Primer 45-deg Diagonal Slash Kick
                use_circular = (bar in (10, 11, 18, 19)) or (int(beat_in_bar) % 2 == 0 and bar in (20, 21))
                if use_circular:
                    r_k = np.tanh(1.35 * k_amp)
                    kick_x = r_k * np.cos(ph_kick)
                    kick_y = r_k * np.sin(ph_kick)
                else:
                    k_mono = np.tanh(1.50 * np.sin(ph_kick)) * k_amp
                    kick_x = k_mono
                    kick_y = k_mono

        # Snare / Clap on beats 2 & 4 (tight 70ms geometric counter-diagonal burst + hard brief duck!)
        snare_x = 0.0
        snare_y = 0.0
        if has_snare and (int(beat_in_bar) == 1 or int(beat_in_bar) == 3):
            t_sn = beat_frac * BEAT_S
            if t_sn < 0.095:
                s_env = smoothstep(t_sn / 0.0012) * np.exp(-t_sn / 0.026) * (1.0 - smoothstep((t_sn - 0.065) / 0.030))
                s_body = 0.28 * np.sin(TWO_PI * 205.0 * t_sn) * np.exp(-t_sn / 0.016)
                snare_x = (0.28 * snr_l[i] + s_body) * s_env
                snare_y = (0.28 * snr_r[i] - s_body) * s_env
                if t_sn < 0.050:
                    duck *= 0.0
                else:
                    duck *= smoothstep((t_sn - 0.050) / 0.040)

        # Off-beat Crisp Shaped Hi-Hats
        hat_x = 0.0
        hat_y = 0.0
        if has_hat:
            t_off = ((beat_frac + 0.5) % 1.0) * BEAT_S
            if t_off < 0.050:
                h_env = smoothstep(t_off / 0.001) * np.exp(-t_off / 0.014)
                h_gain = 0.048 if bar >= 10 else 0.035
                hat_x = h_gain * h_env * hat_l[i]
                hat_y = h_gain * h_env * hat_r[i]

        vx = x_scene * duck + kick_x + snare_x + hat_x
        vy = y_scene * duck + kick_y + snare_y + hat_y

        # 6. RADIAL VECTOR SOFT-LIMITER
        vx *= master_env * 0.92
        vy *= master_env * 0.92
        r = np.hypot(vx, vy)
        if r > 0.86:
            r_lim = 0.86 + 0.11 * np.tanh((r - 0.86) / 0.11)
            sc = r_lim / (r + 1e-12)
            vx *= sc
            vy *= sc

        out[i, 0] = vx
        out[i, 1] = vy

    return out


def generate_shaped_noises(n, sr):
    rng = np.random.default_rng(2025)
    sos_pink = butter(2, [150.0 / (sr / 2), 3200.0 / (sr / 2)], btype='band', output='sos')
    pl = sosfilt(sos_pink, rng.standard_normal(n))
    pr = sosfilt(sos_pink, rng.standard_normal(n))
    pl /= (np.std(pl) + 1e-9); pr /= (np.std(pr) + 1e-9)

    sos_hat = butter(3, [4500.0 / (sr / 2), 13000.0 / (sr / 2)], btype='band', output='sos')
    hl = sosfilt(sos_hat, rng.standard_normal(n))
    hr = sosfilt(sos_hat, rng.standard_normal(n))
    hl /= (np.std(hl) + 1e-9); hr /= (np.std(hr) + 1e-9)

    sos_snr = butter(2, [1000.0 / (sr / 2), 7200.0 / (sr / 2)], btype='band', output='sos')
    s_common = sosfilt(sos_snr, rng.standard_normal(n))
    s_diff = sosfilt(sos_snr, rng.standard_normal(n))
    sl = 0.78 * s_common + 0.62 * s_diff
    sr_ = -0.78 * s_common + 0.62 * s_diff
    sl /= (np.std(sl) + 1e-9); sr_ /= (np.std(sr_) + 1e-9)
    return pl, pr, hl, hr, sl, sr_


@njit(cache=True)
def splat_frame_numba(fast_buf, slow_buf, x, y, size, decay_fast, decay_slow):
    n_pix = size * size
    for p in range(n_pix):
        fast_buf[p] *= decay_fast
        slow_buf[p] *= decay_slow
    half = (size - 1) * 0.5
    scale = half * 0.90
    n = len(x)
    for i in range(n - 1):
        x0 = half + x[i] * scale
        y0 = half - y[i] * scale
        x1 = half + x[i + 1] * scale
        y1 = half - y[i + 1] * scale
        dx = x1 - x0
        dy = y1 - y0
        dist = np.hypot(dx, dy)
        if dist > size * 1.4:
            continue
        steps = max(1, int(np.ceil(dist)))
        # Inverse beam-velocity energy weighting (fast jumps fade naturally!)
        w = 1.0 / (steps + 0.35)
        inv_s = 1.0 / steps
        for s in range(steps):
            t = s * inv_s
            px = int(x0 + dx * t)
            py = int(y0 + dy * t)
            if 0 <= px < size and 0 <= py < size:
                idx = py * size + px
                fast_buf[idx] += w
                slow_buf[idx] += w * 0.45


def render_mp4_from_wav(wav_path, mp4_path, size=1080, fps=60):
    data, sr = sf.read(wav_path, dtype='float32')
    x = np.ascontiguousarray(data[:, 0])
    y = np.ascontiguousarray(data[:, 1])
    total_frames = int(round((len(x) / sr) * fps))
    spf = sr // fps  # 3200 samples per frame @ 192kHz / 60fps

    fast_buf = np.zeros(size * size, dtype=np.float32)
    slow_buf = np.zeros(size * size, dtype=np.float32)
    decay_fast = np.float32(np.exp(-1.0 / (fps * 0.011)))  # 11 ms crisp core
    decay_slow = np.float32(np.exp(-1.0 / (fps * 0.036)))  # 36 ms phosphor persistence

    # Subtle CRT graticule background
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = size * 0.5, size * 0.5
    r2 = ((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2
    vig = np.clip(1.0 - 0.48 * r2, 0.0, 1.0)
    step = size / 10.0
    gx = np.abs(((xx + 0.5 * step) % step) - 0.5 * step) < 0.7
    gy = np.abs(((yy + 0.5 * step) % step) - 0.5 * step) < 0.7
    ax_m = (np.abs(xx - cx) < 0.9) | (np.abs(yy - cy) < 0.9)
    bg = (0.012 + 0.018 * (gx | gy) + 0.022 * ax_m) * vig
    bg = bg.astype(np.float32)

    cmd = [
        'ffmpeg', '-y',
        '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-s', f'{size}x{size}', '-pix_fmt', 'bgr24', '-r', str(fps),
        '-i', '-',
        '-i', wav_path,
        '-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-b:a', '320k', '-ar', '48000',
        '-shortest', mp4_path
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    # Fixed exposure calibrated for 192 kHz / 60 fps (3200 samples/frame)
    exp_scale = np.float32(1.0 / 26.0)
    for f_idx in range(total_frames):
        s0 = f_idx * spf
        s1 = min(len(x), s0 + spf + 1)
        splat_frame_numba(fast_buf, slow_buf, x[s0:s1], y[s0:s1], size, decay_fast, decay_slow)
        hdr = (fast_buf + slow_buf).reshape((size, size)) * exp_scale
        # Smooth tone mapping (Reinhard-like + gamma)
        mapped = np.power(hdr / (1.0 + hdr), 0.62)
        # Dual-radius phosphor bloom (fast downsampled Gaussian)
        b_small = cv2.GaussianBlur(mapped, (0, 0), 2.0)
        half_m = cv2.resize(mapped, (size // 4, size // 4), interpolation=cv2.INTER_AREA)
        b_wide = cv2.resize(cv2.GaussianBlur(half_m, (0, 0), 3.5), (size, size), interpolation=cv2.INTER_LINEAR)
        lum = np.clip(mapped + 0.40 * b_small + 0.25 * b_wide, 0.0, 1.0)
        hot = lum * lum * lum
        # Classic P31/P1 oscilloscope green with incandescent white core + dark teal CRT glass
        g_ch = np.clip(bg * 1.15 + lum * 1.00 + hot * 0.35, 0.0, 1.0)
        r_ch = np.clip(bg * 0.30 + lum * 0.22 + hot * 0.78, 0.0, 1.0)
        b_ch = np.clip(bg * 0.55 + lum * 0.42 + hot * 0.62, 0.0, 1.0)
        bgr = np.empty((size, size, 3), dtype=np.uint8)
        bgr[:, :, 0] = (b_ch * 255).astype(np.uint8)
        bgr[:, :, 1] = (g_ch * 255).astype(np.uint8)
        bgr[:, :, 2] = (r_ch * 255).astype(np.uint8)
        proc.stdin.write(bgr.tobytes())
        if (f_idx + 1) % 450 == 0:
            print(f"  Rendered {f_idx+1}/{total_frames} frames ({100*(f_idx+1)/total_frames:.0f}%)")

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg failed with exit code {ret}")
    print(f"Saved 1080x1080@60fps MP4: {mp4_path}")


if __name__ == '__main__':
    print("1/4 Generating shaped noises...")
    pl, pr, hl, hr, sl, sr_ = generate_shaped_noises(N_SAMPLES, SR)

    print("2/4 Synthesizing refined Minkowski Etude v2 (45.0s @ 192 kHz)...")
    audio = synthesize_etude(N_SAMPLES, SR, BAR_CHORDS, pl, pr, hl, hr, sl, sr_)
    wav_path = os.path.join(OUT_DIR, 'minkowski_etude.wav')
    sf.write(wav_path, audio, SR, subtype='PCM_24')
    print(f"Saved WAV: {wav_path} (peak={np.max(np.abs(audio)):.4f}, RMS={20*np.log10(np.sqrt(np.mean(audio**2))):.1f} dBFS)")

    print("3/4 Auditing refined WAV & regenerating 24-frame verification contact sheet...")
    data, sr = sf.read(wav_path, dtype='float64')
    x, y = data[:, 0], data[:, 1]
    from osc_tools import render_xy_crt_numba, tone_map_crt

    sample_times = [
        (0.8, "00:00.8 Unfold"), (2.5, "00:02.5 1 Globe"), (5.5, "00:05.5 1 Globe Bb"),
        (8.1, "00:08.1 1->2 Split"), (9.8, "00:09.8 2 Globes"), (11.8, "00:11.8 2->4 Split"),
        (13.5, "00:13.5 4 Globes"), (15.5, "00:15.5 4 Full Chord"), (17.5, "00:17.5 4 Arp+Hat"),
        (18.755, "00:18.8 Circ Kick!"), (19.05, "00:19.1 Off-beat 4G"), (20.630, "00:20.6 Circ Kick!"),
        (22.505, "00:22.5 Diag Kick!"), (22.975, "00:23.0 Snare Burst"), (23.25, "00:23.3 Off-beat 4G"),
        (26.55, "00:26.6 Drop Groove"), (30.5, "00:30.5 Dot Sphere"), (32.5, "00:32.5 Dot+Nebula"),
        (34.5, "00:34.5 TDM Oct+Ring"), (36.0, "00:36.0 TDM+Kick"), (37.75, "00:37.8 Climax 4G"),
        (39.380, "00:39.4 Climax Kick"), (42.5, "00:42.5 Collapse 4->1"), (44.0, "00:44.0 Final Line"),
    ]
    fig, axes = plt.subplots(4, 6, figsize=(20, 13.5), facecolor='black')
    for k, (ts, lbl) in enumerate(sample_times):
        s0 = int(ts * sr)
        s1 = min(len(data), s0 + int(0.042 * sr))
        acc = render_xy_crt_numba(x[s0:s1], y[s0:s1], size=340, gain=1.0, line_mode=True)
        rgb = tone_map_crt(acc, exposure=1.45, gamma=0.55)
        ax = axes[k // 6, k % 6]
        ax.imshow(rgb)
        ax.set_title(lbl, color='white', fontsize=9.5, pad=3)
        ax.axis('off')
    plt.suptitle("Minkowski Etude v2 (Refined) — 24 Keyframes Rendered Directly from Raw 192 kHz WAV", color='white', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, '22_minkowski_etude_v2_contact_sheet.png'), dpi=150, facecolor='black')
    plt.close()

    print("4/4 Rendering 1080x1080 @ 60fps CRT video directly from WAV...")
    mp4_path = os.path.join(OUT_DIR, 'minkowski_etude.mp4')
    render_mp4_from_wav(wav_path, mp4_path, size=1080, fps=60)
