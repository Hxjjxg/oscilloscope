"""
sketch_02_refined_physics.py
Testing all 5 mechanism-level refinements after auditioning sketch_01:
  0-4s  : 3D Hypocycloid / Astroidal Caustic Plucks (concave architectural cusps, warm bell/pluck harmonics, zero buzz)
  4-8s  : 3D Dual-Gimbal Astrolabe -> Morphing Tensegrity Diamond Lead (sub-4x harmonic scan + expressive note envelopes)
  8-12s : 1-Sample Clean Zero-DC Asymmetric PWM Staging (Rule-of-Thirds Hero + Moon -> 4-Node Tilted Constellation, zero connecting wires!)
 12-16s : Chest-Thumping 43.65 Hz Shockwave Kick (110ms body + rim dwell) + White-Hot Calligraphic Snare + Inner/Outer 1-Sample Sub-Octave TDM!
"""
import numpy as np
import soundfile as sf
from pathlib import Path

SR = 192000
DUR = 16.0
N = int(SR * DUR)

def midi_to_hz(m):
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))

OCTA_VERTS = np.array([
    [ 0.0,  0.0,  1.22],
    [ 0.78, 0.0,  0.0 ],
    [ 0.0,  0.78, 0.0 ],
    [-0.78, 0.0,  0.0 ],
    [ 0.0, -0.78, 0.0 ],
    [ 0.0,  0.0, -1.22],
], dtype=np.float64)
OCTA_PATH = [0, 1, 2, 0, 3, 2, 5, 3, 4, 5, 1, 4, 0]

def project_3d(x, y, z, rx, ry, rz, persp_d=2.7):
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    y1 = y * cx - z * sx
    z1 = y * sx + z * cx
    x2 = x * cy + z1 * sy
    z2 = -x * sy + z1 * cy
    x3 = x2 * cz - y1 * sz
    y3 = x2 * sz + y1 * cz
    sc = persp_d / (persp_d - z2 * 0.65)
    return x3 * sc, y3 * sc

def eval_octa_3d(phase01, gamma, rx, ry, rz, persp_d=2.7):
    num_edges = 12
    scaled = phase01 * num_edges
    edge_i = np.floor(scaled).astype(np.int32) % num_edges
    tau = scaled - np.floor(scaled)
    u = (1.0 - gamma) * tau + gamma * 0.5 * (1.0 - np.cos(np.pi * tau))
    p0 = OCTA_VERTS[np.array(OCTA_PATH[:-1])[edge_i]]
    p1 = OCTA_VERTS[np.array(OCTA_PATH[1:])[edge_i]]
    pts = p0 + (p1 - p0) * u[:, None]
    px, py = project_3d(pts[:, 0], pts[:, 1], pts[:, 2], rx, ry, rz, persp_d)
    return px * 0.44, py * 0.44

def eval_astrolabe_3d(phase01, rx, ry, rz, tilt_inner=0.55, persp_d=2.7):
    """
    Continuous 3-ring 3D Celestial Astrolabe!
    Ring 1 (phase 0..1/3): Meridian ring in XZ plane starting/ending at North Pole (0,0,1)
    Ring 2 (phase 1/3..2/3): Orthogonal Meridian ring in YZ plane starting/ending at North Pole (0,0,1)
    Ring 3 (phase 2/3..1): Tilted Equatorial/Ecliptic Gimbal ring connected smoothly via pole meridian!
    Wait: 2 orthogonal meridian rings + 1 tilted meridian ring ALL intersect at North & South Poles (0, 0, +-1)!!
    So ALL THREE RINGS form a 100% CONTINUOUS CLOSED EULERIAN SPHERICAL CURVE with ZERO JUMPS!!
    Let's verify: at local u=0 and u=1, (sin(2*pi*u), 0, cos(2*pi*u)) = (0, 0, +1) (North Pole) for ANY azimuth angle alpha!
    WHOA! Every great circle passing through North/South poles at azimuth alpha_k has:
      X = R * sin(2*pi*u) * cos(alpha_k)
      Y = R * sin(2*pi*u) * sin(alpha_k)
      Z = R * cos(2*pi*u)
    At u=0 and u=1, X=0, Y=0, Z=+R! So N great circles at azimuths alpha_0, alpha_1, ..., alpha_{N-1}
    join at (0,0,+R) with ZERO position discontinuity and pure sinusoidal waveforms!!
    """
    scaled = phase01 * 3.0
    ring_k = np.floor(scaled).astype(np.int32) % 3
    u = scaled - np.floor(scaled)
    ang = 2.0 * np.pi * u
    s_ang = np.sin(ang)
    c_ang = np.cos(ang)

    # Ring 0: azimuth 0; Ring 1: azimuth pi/3 + breath; Ring 2: azimuth 2*pi/3 - breath (or tilted equatorial)
    az = np.where(ring_k == 0, 0.0, np.where(ring_k == 1, np.pi / 3.0, 2.0 * np.pi / 3.0))
    x = 0.88 * s_ang * np.cos(az)
    y = 0.88 * s_ang * np.sin(az)
    z = 0.88 * c_ang
    # Slight gimbal tilt on ring 2 for rich asymmetric 3D astrolabe look while still meeting near poles
    y_t = np.where(ring_k == 2, y * np.cos(tilt_inner) - z * np.sin(tilt_inner) * (s_ang ** 2), y)
    z_t = np.where(ring_k == 2, y * np.sin(tilt_inner) * (s_ang ** 2) + z, z)
    px, py = project_3d(x, y_t, z_t, rx, ry, rz, persp_d)
    return px * 0.52, py * 0.52

def zero_dc_pulse_clean(phase01, duty):
    """
    Ultra-clean 1-to-2 sample zero-DC binary pulse at 192 kHz.
    Zero visible connecting threads, exact zero DC integral!
    """
    high = (phase01 >= (1.0 - duty)).astype(np.float64)
    return high - duty

def shaped_noise(n, sr, lo_hz, hi_hz, seed):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n)
    spec = np.fft.rfft(w)
    f = np.maximum(np.fft.rfftfreq(n, 1.0 / sr), 1.0)
    filt = (1.0 / np.sqrt(f)) / ((1.0 + (lo_hz / f) ** 4) * (1.0 + (f / hi_hz) ** 4))
    s = np.fft.irfft(spec * filt, n=n)
    return s / (np.std(s) + 1e-9)

def main():
    t = np.arange(N, dtype=np.float64) / SR
    out_x = np.zeros(N, dtype=np.float64)
    out_y = np.zeros(N, dtype=np.float64)

    # -------------------------------------------------------------------------
    # 0 - 4s: 3D Astroidal / Hypocycloid Caustic Plucks (Architectural Glass Cusps!)
    # -------------------------------------------------------------------------
    # Look at the harmonic beauty of a 3D Hypocycloid Caustic:
    # Carrier at f0 (e.g. F3..C5), contra-rotating harmonic at (m-1)*f0 (e.g. 2*f0 or 3*f0 = octave or twelfth!),
    # 3D Z-fold at m*f0 -> concave razor-sharp star-arches rotating in 3D perspective!
    plucks = [
        # (ts, dur, midi, cusps_m, amp, pwm_duty, pwm_ang)
        (0.10, 0.75, 65, 3, 0.68, 0.14,  2.55), # F4 (3-cusp deltoid glass prism, Hero upper-left!)
        (0.60, 0.60, 67, 4, 0.60, 0.18,  0.45), # G4 (4-cusp astroid star)
        (1.00, 0.90, 68, 4, 0.72, 0.22, -0.75), # Ab4
        (1.625,0.65, 72, 3, 0.66, 0.16,  1.80), # C5
        (2.10, 0.75, 70, 5, 0.66, 0.24, -2.20), # Bb4
        (2.60, 0.55, 68, 4, 0.58, 0.20,  0.80), # Ab4
        (3.00, 1.00, 65, 4, 0.74, 0.28, -0.45), # F4 + F2 sub octave chord!
    ]
    for (ts, dur, midi, m, amp, duty, pang) in plucks:
        i0 = int(ts * SR)
        i1 = min(int(4.0 * SR), int((ts + dur) * SR))
        lt = t[i0:i1] - ts
        f0 = midi_to_hz(midi)
        att = 1.0 - np.exp(-lt / 0.0028)
        dec = np.exp(-lt / (dur * 0.56))
        env = amp * att * dec

        # Contra-rotating harmonic ratio (m-1) creates razor-sharp concave hypocycloid cusps at attack,
        # then relaxes smoothly into a silky 3D ring as cusp_idx decays!
        cusp_idx = (0.42 / max(1, m - 1)) * np.exp(-lt / (dur * 0.28)) + 0.08
        z_idx = 0.55 * np.exp(-lt / (dur * 0.35)) + 0.12

        th = 2.0 * np.pi * f0 * lt
        psi = 1.8 * lt + midi * 0.7
        x3 = np.cos(th) + cusp_idx * np.cos((m - 1) * th + psi)
        y3 = np.sin(th) - cusp_idx * np.sin((m - 1) * th + psi)
        z3 = z_idx * np.sin(m * th + psi * 0.5)

        px, py = project_3d(x3, y3, z3, 0.55 + 0.4 * lt, 0.9 * lt + midi, 0.25 * lt)

        # Harmonically locked sub-2-octave PWM (f0 / 4 -> exact 2 octaves below note, NEVER out of tune!)
        sub_p = zero_dc_pulse_clean(((f0 * 0.25) * lt) % 1.0, duty)
        out_x[i0:i1] += env * (0.46 * px + 0.34 * sub_p * np.cos(pang))
        out_y[i0:i1] += env * (0.46 * py + 0.34 * sub_p * np.sin(pang))

    # -------------------------------------------------------------------------
    # 4 - 8s: 3D Celestial Astrolabe Morphing into Tensegrity Diamond (Sub-Harmonic Scan!)
    # -------------------------------------------------------------------------
    i0, i1 = int(4.0 * SR), int(8.0 * SR)
    lt = t[i0:i1] - 4.0
    # Expressive phrased melody in F minor: F4 -> G4 -> Ab4 -> C5 -> Bb4 -> Ab4 -> G4 -> F4
    # Because Astrolabe has 3 meridian rings (3x fundamental) and Octahedron has 12 edges (4x3x fundamental),
    # scanning at f_melody / 3 or f_melody / 4 puts the dominant singing pitch RIGHT at f_melody AND adds warm sub-harmony!
    # Even better: scanning at f_melody / 2 (1 octave below melody, e.g. F3=174Hz -> C4=261Hz) keeps 12*f_scan <= 2-3 kHz AND strong fundamental!
    notes2 = [
        (0.00, 0.50, 53), # F3 (174.6 Hz -> rich harmonics at 349, 523, 698 Hz!)
        (0.50, 0.50, 55), # G3
        (1.00, 0.75, 56), # Ab3
        (1.75, 0.75, 60), # C4
        (2.50, 0.50, 58), # Bb3
        (3.00, 0.50, 56), # Ab3
        (3.50, 0.50, 55), # G3
    ]
    target_hz = np.zeros_like(lt)
    note_env = np.zeros_like(lt)
    note_age = np.zeros_like(lt)
    for (ts, dur, m) in notes2:
        mask = (lt >= ts) & (lt < ts + dur)
        nt = lt[mask] - ts
        target_hz[mask] = midi_to_hz(m)
        note_age[mask] = nt
        # Expressive bow/breath articulation per note!
        att = 1.0 - np.exp(-nt / 0.012)
        rel = 1.0 - 0.28 * np.clip((nt - dur * 0.72) / (dur * 0.28), 0.0, 1.0)
        note_env[mask] = att * rel

    alpha_g = 1.0 - np.exp(-1.0 / (0.014 * SR))
    glided = np.empty_like(target_hz)
    c = target_hz[0]
    for k in range(len(target_hz)):
        c += alpha_g * (target_hz[k] - c)
        glided[k] = c
    vib = 0.005 * np.clip((note_age - 0.10) / 0.15, 0.0, 1.0) * np.sin(2.0 * np.pi * 5.4 * lt)
    ph2 = (np.cumsum(glided * (1.0 + vib)) / SR) % 1.0

    # Eased 3D choreography: Astrolabe (4-6s) smoothly morphs into 3D Tensegrity Diamond (6-8s)!
    morph = 0.5 * (1.0 - np.cos(np.pi * np.clip((lt - 1.4) / 1.2, 0.0, 1.0)))
    rx = 0.5 + 0.6 * np.sin(1.1 * lt)
    ry = 1.35 * lt + 0.3 * np.sin(2.0 * np.pi * 0.5 * lt)
    rz = 0.35 * np.cos(0.8 * lt)
    ax, ay = eval_astrolabe_3d(ph2, rx, ry, rz, tilt_inner=0.65)
    ox, oy = eval_octa_3d(ph2, 0.90, rx, ry, rz)
    out_x[i0:i1] = ((1.0 - morph) * ax + morph * ox) * 1.48 * note_env
    out_y[i0:i1] = ((1.0 - morph) * ay + morph * oy) * 1.48 * note_env

    # -------------------------------------------------------------------------
    # 8 - 12s: Clean 1-Sample Zero-DC PWM Staging (Zero Connecting Wires!)
    # -------------------------------------------------------------------------
    i0, i1 = int(8.0 * SR), int(12.0 * SR)
    lt = t[i0:i1] - 8.0
    # Hero: 3D Tensegrity Diamond singing C4 -> Db4 -> Bb3 -> C4
    f_h = np.where(lt < 1.0, midi_to_hz(60),
          np.where(lt < 2.0, midi_to_hz(61),
          np.where(lt < 3.0, midi_to_hz(58), midi_to_hz(60))))
    ph_h = (np.cumsum(f_h * 0.5) / SR) % 1.0 # octave-rich scan
    hx, hy = eval_octa_3d(ph_h, 0.90, 0.4 + 0.8 * lt, 1.4 * lt, 0.3 * lt)
    hx *= 0.72
    hy *= 0.72

    # PWM Voice 1 (Bass F2 -> Db2 -> Bb1 -> C2): clean 1-sample pulse!
    f_b1 = np.where(lt < 1.0, midi_to_hz(41),
           np.where(lt < 2.0, midi_to_hz(37),
           np.where(lt < 3.0, midi_to_hz(34), midi_to_hz(36))))
    duty1 = 0.18 + 0.32 * np.clip(lt / 2.0, 0.0, 1.0)
    p1 = zero_dc_pulse_clean((np.cumsum(f_b1) / SR) % 1.0, duty1)

    # PWM Voice 2 enters at 9.5s (Chord fifth/seventh: C3 -> Ab2 -> F2 -> G2, never colliding with f_b1!)
    f_b2 = np.where(lt < 1.0, midi_to_hz(48) * 1.002,
           np.where(lt < 2.0, midi_to_hz(44) * 1.002,
           np.where(lt < 3.0, midi_to_hz(41) * 1.002, midi_to_hz(43) * 1.002)))
    amp2 = 0.38 * np.clip((lt - 1.2) / 0.5, 0.0, 1.0)
    p2 = zero_dc_pulse_clean((np.cumsum(f_b2) / SR) % 1.0, 0.36)

    ang1 = 2.65 + 0.18 * lt
    ang2 = ang1 + 1.42
    out_x[i0:i1] = hx + 0.46 * p1 * np.cos(ang1) + amp2 * p2 * np.cos(ang2)
    out_y[i0:i1] = hy + 0.46 * p1 * np.sin(ang1) + amp2 * p2 * np.sin(ang2)

    # -------------------------------------------------------------------------
    # 12 - 16s: Massive 43.65 Hz Shockwave Kick + White-Hot Calligraphic Snare + 1-Sample Sub-Octave TDM!
    # -------------------------------------------------------------------------
    i0, i1 = int(12.0 * SR), int(16.0 * SR)
    lt = t[i0:i1] - 12.0
    n4 = i1 - i0

    # Harmonic Dual-World via CLEAN 1-Sample Sub-Octave TDM (F2 = 87.31 Hz -> Db2 = 69.30 Hz):
    # Half-cycle 1: Inner Rotating 3D Tensegrity Crystal; Half-cycle 2: Outer 3D Astroidal Caustic Crown!
    f_sub = np.where(lt < 2.0, midi_to_hz(41), midi_to_hz(37))
    ph_sub = (np.cumsum(f_sub) / SR) % 1.0
    is_outer = (ph_sub >= 0.5)

    ph_in = (2.0 * ph_sub) % 1.0
    in_x, in_y = eval_octa_3d(ph_in, 0.88, 0.6 + 1.1 * lt, 1.7 * lt, -0.5 * lt)
    in_x *= 0.92
    in_y *= 0.92

    # Outer 3D Astroidal Caustic Crown (6 * f_sub = pure fifth + octave, concave architectural star arches!)
    ph_out = (4.0 * ph_sub) % 1.0
    th_o = 2.0 * np.pi * ph_out
    ox3 = 0.72 * np.cos(th_o) + 0.16 * np.cos(3.0 * th_o - 2.4 * lt)
    oy3 = 0.72 * np.sin(th_o) - 0.16 * np.sin(3.0 * th_o - 2.4 * lt)
    oz3 = 0.22 * np.sin(4.0 * th_o + 1.5 * lt)
    out_cx, out_cy = project_3d(ox3, oy3, oz3, 0.35 * np.sin(lt), 0.4 * np.cos(lt), 0.3 * lt)

    body_x = np.where(is_outer, out_cx, in_x)
    body_y = np.where(is_outer, out_cy, in_y)

    pink = shaped_noise(n4, SR, 750.0, 4600.0, seed=303)
    hat_n = shaped_noise(n4, SR, 2600.0, 7200.0, seed=404)

    duck = np.ones(n4, dtype=np.float64)
    reb_scale = np.ones(n4, dtype=np.float64)
    drum_x = np.zeros(n4, dtype=np.float64)
    drum_y = np.zeros(n4, dtype=np.float64)

    # Kick hits: Broken-beat syncopated + driving pattern (0.0, 0.75, 1.0, 2.0, 2.75, 3.0, 3.5)
    # Leaves 0.5, 1.5, 2.5, 3.5 (or 3.25) open so Snare flashes cleanly on backbeats 0.5, 1.5, 2.5, 3.5!
    kick_times = [0.0, 0.75, 1.0, 2.0, 2.75, 3.0]
    for tb in kick_times:
        m = (lt >= tb) & (lt < tb + 0.32)
        bt = lt[m] - tb
        # 82 ms flat-top full duck -> kick shockwave ring owns 100% of screen for 5 full frames!
        d_env = np.where(bt < 0.082, 0.0,
                np.where(bt < 0.145, 0.5 * (1.0 - np.cos(np.pi * (bt - 0.082) / 0.063)), 1.0))
        duck[m] = np.minimum(duck[m], d_env)
        reb = 1.0 + 0.16 * np.exp(-np.maximum(0.0, bt - 0.095) / 0.055) * np.sin(np.pi * np.clip((bt - 0.095) / 0.085, 0.0, 1.0))
        reb_scale[m] *= reb

        km = (lt >= tb) & (lt < tb + 0.125)
        kt = lt[km] - tb
        # Deep chest-thumping sweep: 175 Hz -> 43.65 Hz (F1), sustaining full body for 90 ms!
        k_ph = 2.0 * np.pi * (43.65 * kt + 135.0 * 0.018 * (1.0 - np.exp(-kt / 0.018)))
        # Radius expands fast (ease-out) and dwells near r=0.76 rim so CRT burns a bright shockwave ring!
        r_ring = 0.78 * (1.0 - 0.72 * np.exp(-kt / 0.008)) * (1.0 - np.clip((kt - 0.082) / 0.043, 0.0, 1.0))
        # Subtle 2nd harmonic punch saturation (adds 87 Hz chest punch + slight elliptical lens flare!)
        kx = r_ring * np.tanh(1.35 * np.cos(k_ph)) / np.tanh(1.35)
        ky = r_ring * np.tanh(1.35 * np.sin(k_ph)) / np.tanh(1.35)
        drum_x[km] += kx
        drum_y[km] += ky

    # White-Hot Calligraphic Shear Snare on Backbeats 0.5, 1.5, 2.5, 3.5 + ghost rim at 1.875!
    snare_times = [(0.5, 0.58, 0.86), (1.5, -0.58, 0.86), (1.875, 0.95, 0.52),
                   (2.5, 0.58, 0.86), (3.5, -0.58, 0.88)]
    for (ts, sang, samp) in snare_times:
        sm = (lt >= ts) & (lt < ts + 0.085)
        st = lt[sm] - ts
        s_duck = np.where(st < 0.048, 0.0,
                 np.where(st < 0.080, 0.5 * (1.0 - np.cos(np.pi * (st - 0.048) / 0.032)), 1.0))
        duck[sm] = np.minimum(duck[sm], s_duck)

        km = (lt >= ts) & (lt < ts + 0.062)
        kt = lt[km] - ts
        # Pitched snare drum head (225 -> 132 Hz) + crisp band-shaped noise burst along razor calligraphic vector!
        s_ph = 2.0 * np.pi * (132.0 * kt + 98.0 * 0.011 * (1.0 - np.exp(-kt / 0.011)))
        # Cosine standing wave dwells at slash tips + concentrated center -> super bright calligraphic blade!
        blade = 0.62 * np.sin(s_ph) * np.exp(-kt / 0.028) + 0.42 * np.clip(pink[km], -2.2, 2.2) * 0.45 * np.exp(-kt / 0.034)
        env_s = samp * (1.0 - np.exp(-kt / 0.0008)) * (1.0 - np.clip((kt - 0.045) / 0.017, 0.0, 1.0))
        ux, uy = np.cos(sang), np.sin(sang)
        vx, vy = -uy, ux
        # Delicate cross-guard glint at center
        glint = 0.06 * np.sin(5.0 * s_ph) * np.exp(-kt / 0.014)
        drum_x[km] += env_s * (blade * ux + glint * vx)
        drum_y[km] += env_s * (blade * uy + glint * vy)

    # Sixteenth Velvet Frost Hats
    hat_env = np.zeros(n4, dtype=np.float64)
    for h in range(32):
        th_t = h * 0.125
        if any(abs(th_t - kb) < 0.02 for kb in kick_times):
            continue
        hm = (lt >= th_t) & (lt < th_t + 0.024)
        ht = lt[hm] - th_t
        acc = 0.042 if (h % 2 == 1) else 0.022
        hat_env[hm] += acc * np.exp(-ht / 0.008)

    out_x[i0:i1] = body_x * reb_scale * duck + drum_x + hat_env * hat_n * duck
    out_y[i0:i1] = body_y * reb_scale * duck + drum_y + hat_env * np.roll(hat_n, 41) * duck

    # Radial vector soft limiter
    rad = np.sqrt(out_x * out_x + out_y * out_y)
    knee = 0.86
    over = np.maximum(0.0, rad - knee)
    rad_lim = np.where(rad > knee, knee + 0.10 * np.tanh(over / 0.10), rad)
    gain = np.where(rad > 1e-9, rad_lim / np.maximum(rad, 1e-9), 1.0)
    stereo = np.column_stack([out_x * gain, out_y * gain]).astype(np.float32)

    wav_path = Path(__file__).resolve().parent / "sketch_02_refined_physics.wav"
    sf.write(str(wav_path), stereo, SR, subtype="PCM_24")
    print(f"Wrote {wav_path} | peak={np.abs(stereo).max():.4f} | rms={np.sqrt(np.mean(stereo**2)):.4f}")

if __name__ == "__main__":
    main()
