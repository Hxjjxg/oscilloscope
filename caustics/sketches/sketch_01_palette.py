"""
sketch_01_palette.py
Empirical audiovisual testbench for our 5 synesthetic instruments in F minor (120 BPM, 192 kHz):
  0-4s  : Instrument I   - Caustic Glass Plucks (quadrature wavefold / FM pluck envelope)
  4-8s  : Instrument II  - C1 Cosine-Eased 3D Perspective Crystal Lead (Eulerian octahedron, star vertices)
  8-12s : Instrument III - Zero-DC Asymmetric PWM Spatial Staging & 4-Node Tilted Chord Constellation
 12-16s : Instrument IV  - Sub-Octave Seamless Tangent TDM (3D Crystal + Caustic Corona locked to F2/Db2)
 16-20s : Instrument V   - Gravitational Percussion Suite (43.65 Hz Shockwave Kick, Shear Rimshot, Velvet Hats) + Rebound
"""
import numpy as np
import soundfile as sf
from pathlib import Path

SR = 192000
BPM = 120.0
BEAT = 60.0 / BPM  # 0.5s
BAR = 4.0 * BEAT   # 2.0s
DUR = 20.0
N = int(SR * DUR)

def midi_to_hz(m):
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))

# Continuous Eulerian circuit of a 3D Octahedron (12 edges, closed loop, every vertex visited!)
# Vertices: Top(0,0,1), Bot(0,0,-1), E(1,0,0), N(0,1,0), W(-1,0,0), S(0,-1,0)
# Degree of every vertex in an octahedron is 4 (even!) -> exact 12-edge Eulerian circuit exists!
OCTA_VERTS = np.array([
    [ 0.0,  0.0,  1.15], # 0: Top
    [ 0.85, 0.0,  0.0 ], # 1: E
    [ 0.0,  0.85, 0.0 ], # 2: N
    [-0.85, 0.0,  0.0 ], # 3: W
    [ 0.0, -0.85, 0.0 ], # 4: S
    [ 0.0,  0.0, -1.15], # 5: Bot
], dtype=np.float64)

# Verify 12 unique undirected edges in closed walk:
# 0->1 (0,1), 1->2 (1,2), 2->0 (0,2), 0->3 (0,3), 3->4 (3,4), 4->0 (0,4),
# wait: from 0 all 4 edges used! Need to visit 5 before closing at 0!
# Correct 12-edge Eulerian circuit of Octahedron:
# 0 -> 1 -> 2 -> 0 -> 3 -> 2 -> 5 -> 3 -> 4 -> 5 -> 1 -> 4 -> 0
# Let's check edges:
# (0,1), (1,2), (2,0), (0,3), (3,2), (2,5), (5,3), (3,4), (4,5), (5,1), (1,4), (4,0) -> ALL 12 UNIQUE EDGES!
OCTA_PATH = [0, 1, 2, 0, 3, 2, 5, 3, 4, 5, 1, 4, 0]

def eval_eulerian_3d(phase01, verts, path_idx, gamma, rx, ry, rz, persp_d=2.8):
    """
    phase01: array in [0, 1)
    gamma: array or scalar in [0, 1], C1 cosine easing at vertices (1.0 = full C1 zero-velocity at corners)
    Returns projected 2D (x, y) arrays.
    """
    num_edges = len(path_idx) - 1
    scaled = phase01 * num_edges
    edge_i = np.floor(scaled).astype(np.int32) % num_edges
    tau = scaled - np.floor(scaled)
    # C1 cosine easing along straight 3D edge: 100% straight geometry, C1 smooth derivatives!
    u = (1.0 - gamma) * tau + gamma * 0.5 * (1.0 - np.cos(np.pi * tau))

    p0 = verts[np.array(path_idx[:-1])[edge_i]]
    p1 = verts[np.array(path_idx[1:])[edge_i]]
    pts = p0 + (p1 - p0) * u[:, None]

    # 3D rotations (vectorized)
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    # Rx
    y1 = y * cx - z * sx
    z1 = y * sx + z * cx
    # Ry
    x2 = x * cy + z1 * sy
    z2 = -x * sy + z1 * cy
    # Rz
    x3 = x2 * cz - y1 * sz
    y3 = x2 * sz + y1 * cz

    scale = persp_d / (persp_d - z2 * 0.62)
    return x3 * scale * 0.42, y3 * scale * 0.42

def zero_dc_pwm(phase01, duty, slew_frac=0.014):
    """
    Band-softened zero-DC asymmetric pulse wave.
    Spends (1 - duty) at (-duty) and (duty) at (1 - duty).
    Exact integral over [0, 1) is 0.0!
    Smooth raised-cosine transitions over slew_frac of cycle prevent ultrasonic aliasing hiss.
    """
    # Transition 1 around phase = 1 - duty (from -duty to 1-duty, step +1)
    # Transition 2 around phase = 0 / 1 (from 1-duty back to -duty, step -1)
    th = 1.0 - duty
    w = np.maximum(slew_frac, 1e-4)
    # Smooth step up at th
    s_up = 0.5 * (1.0 + np.sin(np.pi * np.clip((phase01 - th) / w, -0.5, 0.5)))
    # Smooth wrap-down near 1.0 / 0.0
    dist_zero = np.minimum(phase01, 1.0 - phase01)
    # Near phase -> 1.0 (phase > 1 - w/2) or phase < w/2:
    # Let's define periodic smooth pulse cleanly via two complementary edges:
    edge1 = 0.5 * (1.0 + np.sin(np.pi * np.clip((phase01 - th) / w, -0.5, 0.5)))
    edge2 = 0.5 * (1.0 - np.sin(np.pi * np.clip((phase01 - (1.0 - 0.5 * w)) / w, -0.5, 0.5)))
    edge0 = 0.5 * (1.0 + np.sin(np.pi * np.clip((phase01 - 0.5 * w) / w, -0.5, 0.5))) - 1.0
    raw = edge1 * edge2 + edge0 * (1.0 - duty)
    # Even simpler & exact zero-DC raised-cosine pulse:
    # Distance inside high region [th, 1.0]:
    # Center of high region is c = 1.0 - 0.5*duty, half-width = 0.5*duty
    c = 1.0 - 0.5 * duty
    # Circular signed distance from c in [-0.5, 0.5)
    d = (phase01 - c + 0.5) % 1.0 - 0.5
    half_w = 0.5 * duty
    gate = 0.5 * (1.0 - np.sin(np.pi * np.clip((np.abs(d) - half_w) / w, -0.5, 0.5)))
    return gate - duty

def shaped_pink_noise(n, sr, lo_hz=450.0, hi_hz=3800.0, seed=42):
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    # 1/f pink slope + smooth bandpass window (linear-phase zero-ringing spectral shaping)
    f_safe = np.maximum(freqs, 1.0)
    env = (1.0 / np.sqrt(f_safe))
    hp = 1.0 / (1.0 + (lo_hz / f_safe) ** 4)
    lp = 1.0 / (1.0 + (f_safe / hi_hz) ** 4)
    shaped = np.fft.irfft(spec * env * hp * lp, n=n)
    return shaped / (np.std(shaped) + 1e-9)

def main():
    t = np.arange(N, dtype=np.float64) / SR
    out_x = np.zeros(N, dtype=np.float64)
    out_y = np.zeros(N, dtype=np.float64)

    # ---------------------------------------------------------
    # SECTION 1 (0 - 4s): Caustic Glass Plucks (F Dorian/Aeolian motif)
    # ---------------------------------------------------------
    s1_notes = [
        # (start_s, dur_s, midi, petals_m, amp, pan_x, pan_y)
        (0.15, 0.70, 65, 3, 0.62, -0.18,  0.10), # F4
        (0.65, 0.55, 67, 4, 0.54,  0.15,  0.14), # G4
        (1.00, 0.85, 68, 5, 0.68, -0.10, -0.12), # Ab4
        (1.65, 0.65, 72, 3, 0.64,  0.20,  0.08), # C5
        (2.15, 0.75, 70, 4, 0.62, -0.16,  0.12), # Bb4
        (2.65, 0.55, 68, 5, 0.56,  0.12, -0.14), # Ab4
        (3.00, 1.00, 67, 3, 0.58, -0.05,  0.04), # G4 -> resolves
        (3.50, 0.50, 65, 6, 0.66,  0.00,  0.00), # F4
    ]
    for (ts, dur, midi, m, amp, ox, oy) in s1_notes:
        i0 = int(ts * SR)
        i1 = min(int(4.0 * SR), int((ts + dur) * SR))
        if i1 <= i0:
            continue
        lt = t[i0:i1] - ts
        f0 = midi_to_hz(midi)
        # Smooth attack (3.5 ms) + exponential decay
        att = 1.0 - np.exp(-lt / 0.0035)
        dec = np.exp(-lt / (dur * 0.52))
        env = amp * att * dec
        # Modulation index decays FASTER than amplitude -> natural zero-phase timbral filter pluck!
        mod_idx = 0.44 * np.exp(-lt / (dur * 0.22)) + 0.05
        fold_beta = (1.15 / m) * np.exp(-lt / (dur * 0.20)) + (0.18 / m)

        # Slight chorus phase rotation for lush stereo glass shimmer
        th = 2.0 * np.pi * f0 * lt
        psi = 2.0 * np.pi * 1.1 * lt + midi
        r = env * (0.76 + mod_idx * np.cos(m * th + psi))
        ang = th + fold_beta * np.sin(m * th + psi) + 0.3 * lt

        # Zero-DC asymmetric micro-staging via high-harmonic balance or clean AC-coupled pulse?
        # Wait: let's keep plucks centered or gently orbiting without static DC!
        # An orbiting sub-pulse at F2 (87.31 Hz) gives both sub-warmth AND zero-DC focal offset!
        sub_ph = (87.31 * lt) % 1.0
        sub_p = zero_dc_pwm(sub_ph, 0.22) * env * 0.45
        out_x[i0:i1] += r * np.cos(ang) + sub_p * (ox * 2.5)
        out_y[i0:i1] += r * np.sin(ang) + sub_p * (oy * 2.5)

    # ---------------------------------------------------------
    # SECTION 2 (4 - 8s): C1 Cosine-Eased 3D Perspective Crystal Lead
    # ---------------------------------------------------------
    i0, i1 = int(4.0 * SR), int(8.0 * SR)
    lt = t[i0:i1] - 4.0
    # Melody with smooth portamento glides: F3 -> Ab3 -> C4 -> Db4 -> C4 -> Bb3 -> Ab3 -> G3
    mel_times = [0.0, 0.5, 1.0, 1.5, 2.25, 2.75, 3.25, 3.625]
    mel_midis = [53,  56,  60,  61,  60,   58,   56,   55]
    target_hz = np.zeros_like(lt)
    note_age = np.zeros_like(lt)
    for k in range(len(mel_times)):
        t_start = mel_times[k]
        t_end = mel_times[k + 1] if k + 1 < len(mel_times) else 4.0
        mask = (lt >= t_start) & (lt < t_end)
        target_hz[mask] = midi_to_hz(mel_midis[k])
        note_age[mask] = lt[mask] - t_start

    # Portamento pitch glide (18 ms exponential smoothing) + delayed expressive 5.5 Hz vibrato
    alpha_glide = 1.0 - np.exp(-1.0 / (0.016 * SR))
    glided_hz = np.empty_like(target_hz)
    cur = target_hz[0]
    for k in range(len(target_hz)):
        cur += alpha_glide * (target_hz[k] - cur)
        glided_hz[k] = cur
    vib_depth = 0.0055 * np.clip((note_age - 0.12) / 0.18, 0.0, 1.0)
    inst_hz = glided_hz * (1.0 + vib_depth * np.sin(2.0 * np.pi * 5.6 * lt))
    phase_3d = (np.cumsum(inst_hz) / SR) % 1.0

    # Corner easing gamma modulates with note attack: crisper on attack (0.68), warmer/starrier on sustain (0.92)
    gamma = 0.92 - 0.24 * np.exp(-note_age / 0.09)
    # Eased 3D rotation (deliberate acceleration on beat transitions, not robotic constant spin!)
    rx = 0.45 + 0.55 * np.sin(0.9 * lt)
    ry = 1.15 * lt + 0.25 * np.sin(2.0 * np.pi * 0.5 * lt)
    rz = 0.30 * np.cos(0.7 * lt)
    cx, cy = eval_eulerian_3d(phase_3d, OCTA_VERTS, OCTA_PATH, gamma, rx, ry, rz)
    env2 = np.minimum(1.0, lt / 0.04) * np.minimum(1.0, (4.0 - lt) / 0.04)
    out_x[i0:i1] = cx * 1.45 * env2
    out_y[i0:i1] = cy * 1.45 * env2

    # ---------------------------------------------------------
    # SECTION 3 (8 - 12s): Zero-DC Asymmetric PWM Spatial Staging & 4-Node Tilted Chord
    # ---------------------------------------------------------
    i0, i1 = int(8.0 * SR), int(12.0 * SR)
    lt = t[i0:i1] - 8.0
    # Base Hero form: silky 4-cusp caustic crystal at F4 (349.23 Hz) -> Eb4 (311.13 Hz)
    f_hero = np.where(lt < 2.0, midi_to_hz(65), midi_to_hz(63))
    ph_hero = (np.cumsum(f_hero) / SR) % 1.0
    th_h = 2.0 * np.pi * ph_hero
    r_h = 0.24 * (1.0 + 0.28 * np.cos(4.0 * th_h + 1.5 * lt))
    ang_h = th_h + 0.20 * np.sin(4.0 * th_h + 1.5 * lt)
    hx = r_h * np.cos(ang_h)
    hy = r_h * np.sin(ang_h)

    # Voice 1 PWM (Bass F2 -> Db2): duty sweeps smoothly 0.16 (Rule-of-Thirds Hero + distant Moon!) -> 0.50 (Twin binary!)
    f_v1 = np.where(lt < 2.0, midi_to_hz(41), midi_to_hz(37)) # F2 (87.3Hz) -> Db2 (69.3Hz)
    ph_v1 = (np.cumsum(f_v1) / SR) % 1.0
    duty1 = 0.16 + 0.34 * np.clip(lt / 2.2, 0.0, 1.0)
    p1 = zero_dc_pwm(ph_v1, duty1)

    # Voice 2 PWM enters in second bar (10-12s): Fifth/Major-7th (Ab3 -> C3, distinct pitch so ZERO correlated collapse!)
    f_v2 = np.where(lt < 2.0, midi_to_hz(51) * 1.002, midi_to_hz(48) * 1.003) # Eb3 / C3 slight chorus detune
    ph_v2 = (np.cumsum(f_v2) / SR) % 1.0
    amp2 = 0.34 * np.clip((lt - 1.6) / 0.6, 0.0, 1.0)
    p2 = zero_dc_pwm(ph_v2, 0.34) # Asymmetric brightness hierarchy (66% vs 34%)!

    # Tilted perspective axes (rotates gently for 3D parallax!)
    ang1 = -0.42 + 0.22 * lt
    ang2 = ang1 + 1.38 # slightly non-orthogonal diamond perspective!
    dx = 0.44 * p1 * np.cos(ang1) + amp2 * p2 * np.cos(ang2)
    dy = 0.44 * p1 * np.sin(ang1) + amp2 * p2 * np.sin(ang2)
    env3 = np.minimum(1.0, lt / 0.04) * np.minimum(1.0, (4.0 - lt) / 0.04)
    out_x[i0:i1] = (hx + dx) * env3
    out_y[i0:i1] = (hy + dy) * env3

    # ---------------------------------------------------------
    # SECTION 4 (12 - 16s): Sub-Octave Seamless Tangent TDM (Inner 3D Crystal + Outer Caustic Corona)
    # ---------------------------------------------------------
    i0, i1 = int(12.0 * SR), int(16.0 * SR)
    lt = t[i0:i1] - 12.0
    # Sub-octave fundamental: F2 (87.31 Hz) for 2s -> Db2 (69.30 Hz) for 2s!
    # Each sub-octave cycle (1/f_sub): first half draws 2 cycles of Inner 3D Crystal (at 4*f_sub = F4/Db4),
    # second half draws 3 cycles of Outer Breathing Caustic Halo (at 6*f_sub = C5/Ab4, pure fifth above!),
    # connected with a silky 0.22 ms raised-cosine bridge -> ZERO buzz, pure harmonic chord (1 + 4 + 6 = Root + 2oct + Fifth)!
    f_sub = np.where(lt < 2.0, midi_to_hz(41), midi_to_hz(37))
    ph_sub = (np.cumsum(f_sub) / SR) % 1.0

    # Inner 3D crystal running during ph_sub in [0, 0.5) -> local phase (2 * ph_sub) % 1.0
    ph_inner = (2.0 * ph_sub) % 1.0
    ix, iy = eval_eulerian_3d(ph_inner, OCTA_VERTS, OCTA_PATH, 0.88,
                              0.6 + 0.7 * lt, 1.3 * lt, -0.5 * lt)
    ix *= 0.82
    iy *= 0.82

    # Outer Caustic Corona running during ph_sub in [0.5, 1.0) -> 3 cycles = 6 * f_sub (pure fifth!)
    ph_outer = (6.0 * ph_sub) % 1.0
    th_o = 2.0 * np.pi * ph_outer
    petal_breath = 0.14 + 0.08 * np.sin(2.0 * np.pi * 1.0 * lt)
    r_o = 0.72 + petal_breath * np.cos(5.0 * th_o - 2.2 * lt)
    ang_o = th_o + 0.12 * np.sin(5.0 * th_o - 2.2 * lt)
    ox = r_o * np.cos(ang_o)
    oy = r_o * np.sin(ang_o)

    # Smooth raised-cosine crossfade gate at ph_sub = 0.5 and 0.0/1.0 (width 0.025 of sub-cycle ~ 0.3ms)
    gate_outer = zero_dc_pwm(ph_sub, 0.50, slew_frac=0.032) + 0.5 # in [0, 1]
    env4 = np.minimum(1.0, lt / 0.05) * np.minimum(1.0, (4.0 - lt) / 0.05)
    out_x[i0:i1] = ((1.0 - gate_outer) * ix + gate_outer * ox) * env4
    out_y[i0:i1] = ((1.0 - gate_outer) * iy + gate_outer * oy) * env4

    # ---------------------------------------------------------
    # SECTION 5 (16 - 20s): Gravitational Percussion Suite + Elastic Sidechain Rebound
    # ---------------------------------------------------------
    i0, i1 = int(16.0 * SR), int(20.0 * SR)
    lt = t[i0:i1] - 16.0
    n5 = i1 - i0

    # Harmonic body: 3D Crystal + Asymmetric Binary PWM Chord (Fm9 -> DbMaj9)
    f_lead5 = np.where(lt < 2.0, midi_to_hz(60), midi_to_hz(61)) # C4 -> Db4
    ph_l5 = (np.cumsum(f_lead5) / SR) % 1.0
    bx, by = eval_eulerian_3d(ph_l5, OCTA_VERTS, OCTA_PATH, 0.85,
                              0.5 + 0.9 * lt, 1.5 * lt, 0.4 * lt)
    f_pwm5 = np.where(lt < 2.0, midi_to_hz(41), midi_to_hz(37)) # F2 -> Db2
    p5 = zero_dc_pwm((np.cumsum(f_pwm5) / SR) % 1.0, 0.38)
    ang5 = 0.35 + 0.25 * lt
    body_x = bx * 0.95 + 0.36 * p5 * np.cos(ang5)
    body_y = by * 0.95 + 0.36 * p5 * np.sin(ang5)

    # Pre-generate velvet shaped pink noise
    pink = shaped_pink_noise(n5, SR, lo_hz=650.0, hi_hz=4200.0, seed=101)
    hat_noise = shaped_pink_noise(n5, SR, lo_hz=2200.0, hi_hz=6200.0, seed=202)

    duck = np.ones(n5, dtype=np.float64)
    rebound_scale = np.ones(n5, dtype=np.float64)
    drum_x = np.zeros(n5, dtype=np.float64)
    drum_y = np.zeros(n5, dtype=np.float64)

    # Kick on beats 0, 1, 2, 3, 4, 5, 6, 7 (every 0.5s)
    for b in range(8):
        tb = b * 0.5
        mask = (lt >= tb) & (lt < tb + 0.35)
        bt = lt[mask] - tb
        # Clean flat-top hold (58 ms zero) + smooth cosine release (62 ms) + 12% elastic overshoot rebound!
        d_env = np.where(bt < 0.058, 0.0,
                np.where(bt < 0.120, 0.5 * (1.0 - np.cos(np.pi * (bt - 0.058) / 0.062)), 1.0))
        duck[mask] = np.minimum(duck[mask], d_env)
        # Elastic spring overshoot peaking right after release (~135 ms)
        reb = 1.0 + 0.14 * np.exp(-np.maximum(0.0, bt - 0.085) / 0.055) * np.sin(np.pi * np.clip((bt - 0.085) / 0.09, 0.0, 1.0))
        rebound_scale[mask] *= reb

        # Circular Sub-Shockwave Kick: 165 Hz -> 43.65 Hz (F1) pitch drop!
        # Analytical phase integral of f(bt) = 43.65 + 125 * exp(-bt / 0.022)
        k_mask = (lt >= tb) & (lt < tb + 0.135)
        kt = lt[k_mask] - tb
        k_phase = 2.0 * np.pi * (43.65 * kt + 125.0 * 0.022 * (1.0 - np.exp(-kt / 0.022)))
        k_amp = 0.84 * (1.0 - np.exp(-kt / 0.0018)) * np.exp(-kt / 0.058) * (1.0 - np.clip((kt - 0.105) / 0.030, 0.0, 1.0))
        drum_x[k_mask] += k_amp * np.cos(k_phase)
        drum_y[k_mask] += k_amp * np.sin(k_phase)

    # Calligraphic Shear Rim/Snare on beats 1, 3, 5, 7 (0.5, 1.5, 2.5, 3.5s) + ghost syncopation at 3.75s!
    snare_hits = [(0.5, 0.58, 0.72), (1.5, -0.58, 0.72), (2.5, 0.58, 0.72), (3.5, -0.58, 0.72), (3.75, 0.95, 0.42)]
    for (ts, ang_s, s_amp) in snare_hits:
        # Note: beats 1,3,5,7 coincide with 4-on-floor kick above if kick is on every beat;
        # Let's see how kick + calligraphic shear snare look together, OR put kick on syncopated broken beat in bars 1-2!
        # Actually on beats 1,3,5,7 let's let the Shear Snare own the first 34ms slash after the kick punch or replace kick on 1.5/3.5!
        pass

    # Wait: let's test BOTH 4-on-the-floor kick+snare AND broken-beat syncopated snare!
    # On off-beat syncopations (0.75, 1.375, 2.75, 3.375) + backbeats (0.5, 1.5, 2.5, 3.5):
    for (ts, ang_s, s_amp) in [(0.375, 0.62, 0.48), (0.875, -0.62, 0.62), (1.50, 0.55, 0.75),
                                (2.375, -0.62, 0.48), (2.875, 0.62, 0.62), (3.50, -0.55, 0.75)]:
        sm = (lt >= ts) & (lt < ts + 0.055)
        st = lt[sm] - ts
        s_duck = np.where(st < 0.026, 0.0, 0.5 * (1.0 - np.cos(np.pi * np.clip((st - 0.026) / 0.024, 0.0, 1.0))))
        duck[sm] = np.minimum(duck[sm], s_duck)
        # Pitched woody snap (220 -> 118 Hz) + shaped resonant pink burst along sharp calligraphic slash angle!
        s_ph = 2.0 * np.pi * (118.0 * st + 110.0 * 0.009 * (1.0 - np.exp(-st / 0.009)))
        snap = 0.55 * np.sin(s_ph) * np.exp(-st / 0.016) + 0.48 * pink[sm] * np.exp(-st / 0.020)
        env_s = s_amp * (1.0 - np.exp(-st / 0.001)) * (1.0 - np.clip((st - 0.038) / 0.017, 0.0, 1.0))
        # Slight transverse thickness (0.04) gives calligraphic brush taper!
        ux, uy = np.cos(ang_s), np.sin(ang_s)
        vx, vy = -uy, ux
        trans = 0.035 * np.cos(s_ph * 2.0) * np.exp(-st / 0.012)
        drum_x[sm] = env_s * (snap * ux + trans * vx)
        drum_y[sm] = env_s * (snap * uy + trans * vy)

    # Sixteenth-note Velvet Frost Hats (every 0.125s, accenting off-beats!)
    hat_env = np.zeros(n5, dtype=np.float64)
    for h in range(32):
        if h % 4 == 0:
            continue # leave downbeat clean for kick shockwave
        th_t = h * 0.125
        hm = (lt >= th_t) & (lt < th_t + 0.022)
        ht = lt[hm] - th_t
        acc = 0.036 if (h % 2 == 1) else 0.020
        hat_env[hm] += acc * np.exp(-ht / 0.0075)

    out_x[i0:i1] = body_x * rebound_scale * duck + drum_x + hat_env * hat_noise * duck
    out_y[i0:i1] = body_y * rebound_scale * duck + drum_y + hat_env * np.roll(hat_noise, 37) * duck

    # Radial vector soft limiter (preserves circular geometry & stereo angle 100%!)
    rad = np.sqrt(out_x * out_x + out_y * out_y)
    # Soft knee above r = 0.86, smooth asymptote at 0.96
    knee = 0.86
    over = np.maximum(0.0, rad - knee)
    rad_lim = np.where(rad > knee, knee + 0.10 * np.tanh(over / 0.10), rad)
    gain = np.where(rad > 1e-9, rad_lim / rad, 1.0)
    stereo = np.column_stack([out_x * gain, out_y * gain]).astype(np.float32)

    out_dir = Path(__file__).resolve().parent
    wav_path = out_dir / "sketch_01_palette.wav"
    sf.write(str(wav_path), stereo, SR, subtype="PCM_24")
    print(f"Wrote {wav_path} | peak={np.abs(stereo).max():.4f} | rms={np.sqrt(np.mean(stereo**2)):.4f}")

if __name__ == "__main__":
    main()
