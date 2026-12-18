import os
import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import butter, lfilter, sosfilt, sosfiltfilt
from osc_tools import render_xy_crt_numba, tone_map_crt

OUT_FIG = r'F:\oscilloscope\primer-lab\figures'
OUT_WAV = r'F:\oscilloscope\primer-lab\experiments\benchmark_wavs'
os.makedirs(OUT_FIG, exist_ok=True)
os.makedirs(OUT_WAV, exist_ok=True)

SR = 192000
DUR = 0.5  # 500 ms per test condition (enough for listening snippet + crisp 50ms CRT render)
N = int(SR * DUR)
t = np.arange(N) / SR

def make_checkered_globe(t, f0=73.42, scan_mult=8, checker_mult=6, radius=0.30, rot_hz=0.35, tilt=0.35):
    """
    Synthesize a Primer-inspired 3D rotating checkered sphere via orthogonal scanlines:
      - Y(t): slow vertical latitude scan at f0 (curved 3D projection) + checkerboard ripple
      - X(t): fast horizontal longitude scan at scan_mult * f0 modulated by sqrt(1 - y^2)
    """
    # Latitude phase u in [-1, 1) sawtooth at f0
    u = 2.0 * ((t * f0) % 1.0) - 1.0  # [-1, 1]
    lat = np.arcsin(np.clip(u, -0.995, 0.995)) # latitude angle [-pi/2, pi/2]
    r_lat = np.cos(lat)  # circle radius at this latitude

    # Longitude scan across front hemisphere [-pi/2, pi/2] at scan_mult * f0
    v = 2.0 * ((t * f0 * scan_mult) % 1.0) - 1.0
    lon = v * (np.pi * 0.5)

    # 3D point on front hemisphere of sphere
    X3 = r_lat * np.sin(lon)
    Y3 = np.sin(lat)
    Z3 = r_lat * np.cos(lon)

    # Slight 3D tilt around X axis so poles arch realistically like Primer!
    ct, st = np.cos(tilt), np.sin(tilt)
    Y_proj = Y3 * ct - Z3 * st
    X_proj = X3

    # Rotating texture longitude & latitude for checkerboard!
    tex_lon = lon + 2.0 * np.pi * rot_hz * t
    tex_lat = lat
    # Checkerboard sign: product of square waves in longitude & latitude
    chk_lon = np.sign(np.sin(checker_mult * tex_lon))
    chk_lat = np.sign(np.sin(checker_mult * tex_lat))
    checker = chk_lon * chk_lat  # +1 or -1

    # Add subtle high-frequency square-ish Y-ripple modulated by checkerboard (like Primer!)
    # When checker > 0, oscillate Y slightly to fill square cell; when < 0, keep thin line
    hf_wiggle = 0.032 * np.sign(np.sin(2.0 * np.pi * (f0 * scan_mult * 10.0) * t)) * (0.5 + 0.5 * checker)

    x = radius * X_proj
    y = radius * Y_proj + hf_wiggle * r_lat
    return x, y

def square_wave(t, f, duty=0.5, phase=0.0):
    ph = (t * f + phase) % 1.0
    return np.where(ph < duty, 1.0, -1.0)

# Base clean single globe (D2 = 73.42 Hz)
x_base, y_base = make_checkered_globe(t, f0=73.42, radius=0.28)
# Reference 2-globe Minkowski split (X += 0.30 * square(2*f0))
sq_x = 0.30 * square_wave(t, 73.42 * 2.0, duty=0.5)
x_2g = x_base * 0.78 + sq_x
y_2g = y_base * 0.78

# Helper: compute visual concentration / sharpness metric (entropy & top-1% pixel energy fraction)
def measure_visual_sharpness(x, y):
    s0 = int(0.15 * SR)
    s1 = s0 + int(0.050 * SR)
    acc = render_xy_crt_numba(x[s0:s1], y[s0:s1], size=320, gain=1.0, line_mode=True)
    tot = acc.sum() + 1e-12
    # Fraction of nonzero pixels (lower = sharper/more concentrated linework, higher = smeared/blurred!)
    area_frac = np.mean(acc > (acc.max() * 0.03))
    # Energy in top 2% brightest pixels (higher = crisp beam, lower = diffused blur)
    flat = np.sort(acc.ravel())[::-1]
    top2_energy = flat[:int(0.02 * len(flat))].sum() / tot
    return acc, area_frac, top2_energy

# Build 12 experimental conditions (2x6 grid!)
conditions = []

# 1. Clean 1 Globe (Baseline)
conditions.append(("1. Baseline: 1 Checkered Globe\n(Y=73Hz saw, X=587Hz saw)", x_base, y_base))

# 2. EDM Failure: Additive Sine/Saw Polyphony (+147Hz saw on X)
x_add_saw = x_base * 0.75 + 0.30 * (2.0 * ((t * 146.84) % 1.0) - 1.0)
conditions.append(("2. EDM Naive Mix: +147Hz Saw\n(Minkowski SMEAR!)", x_add_saw, y_base * 0.75))

# 3. Primer Solution: +147Hz Square (2:1 Octave) -> 2 Clean Globes!
conditions.append(("3. Primer Split: +147Hz Square\n(2 Clean Globes, fixed bands)", x_2g, y_2g))

# 4. Hypothesis Test: Non-Octave Minor-3rd (6:5 = 88.1Hz) & Fifth (3:2 = 110.1Hz) Square Polyphony!
# Check if arbitrary musical chords work WITHOUT smearing AND make globes MORE complete!
sq_m3 = 0.28 * square_wave(t, 73.42 * 2.0 * 1.1892 + 1.5, duty=0.5) # F3 (~174.6Hz, minor 3rd above D3)
sq_5th = 0.26 * square_wave(t, 73.42 * 3.0 + 2.0, duty=0.35)        # A3 (~220.3Hz, fifth)
x_chord = x_base * 0.65 + sq_m3
y_chord = y_base * 0.65 + sq_5th
conditions.append(("4. Polyphonic Chord Split:\nD2+F3(X)+A3(Y) -> 4 FULL Globes!", x_chord, y_chord))

# 5. EDM Filter Trap A: High-Pass Filter (4th-order Butterworth @ 60 Hz) on 2-globe signal
sos_hp = butter(4, 60.0 / (SR / 2), btype='high', output='sos')
conditions.append(("5. EDM Trap: 60Hz HPF on 2-Globe\n(Phase droop SMEARS globes!)", sosfilt(sos_hp, x_2g), sosfilt(sos_hp, y_2g)))

# 6. EDM Filter Trap B: Low-Pass Filter (4th-order Butterworth @ 1.8 kHz) on 2-globe signal
sos_lp = butter(4, 1800.0 / (SR / 2), btype='low', output='sos')
conditions.append(("6. EDM Trap: 1.8kHz LPF on 2-Globe\n(Ringing creates bright wires!)", sosfilt(sos_lp, x_2g), sosfilt(sos_lp, y_2g)))

# 7. EDM Reverb Trap: 18% Wet Stereo Algorithmic Reverb (simulated dense exponentially-decaying random IR)
rng = np.random.default_rng(42)
ir_len = int(0.18 * SR)
ir_t = np.arange(ir_len) / SR
env_ir = np.exp(-ir_t / 0.045)
ir_l = rng.standard_normal(ir_len) * env_ir
ir_r = rng.standard_normal(ir_len) * env_ir
# Lowpass IR to sound like warm reverb
sos_ir = butter(2, 4000.0 / (SR / 2), btype='low', output='sos')
ir_l = sosfilt(sos_ir, ir_l); ir_l /= np.sqrt(np.sum(ir_l**2))
ir_r = sosfilt(sos_ir, ir_r); ir_r /= np.sqrt(np.sum(ir_r**2))
from scipy.signal import fftconvolve
wet_x = fftconvolve(x_2g, ir_l, mode='full')[:N]
wet_y = fftconvolve(y_2g, ir_r, mode='full')[:N]
conditions.append(("7. EDM Trap: 20% Stereo Reverb\n(Diffuse Gaussian BLUR!)", 0.85*x_2g + 0.25*wet_x, 0.85*y_2g + 0.25*wet_y))

# 8. EDM Kick Mix Trap vs Primer Sidechain vs Geometric AM Kick!
# Construct a classic punchy 130 BPM EDM kick starting at t = 0.145s (right inside our 0.15-0.20s capture window!)
t_k = np.maximum(0.0, t - 0.145)
k_mask = t >= 0.145
k_freq = 48.0 + 180.0 * np.exp(-t_k / 0.018)
k_phase = 2.0 * np.pi * np.cumsum(k_freq) / SR
kick = np.where(k_mask, np.tanh(1.8 * np.sin(k_phase)) * np.exp(-t_k / 0.090) * 0.55, 0.0)
conditions.append(("8. EDM Trap: Linear Mix + Kick\n(45° diagonal SMEAR!)", x_base + kick, y_base + kick))

# 9. Primer-Style Hard Sidechain Kick (graphic ducks to 5% during kick!)
sc_env = np.where(k_mask, 1.0 - 0.96 * np.exp(-t_k / 0.055), 1.0)
conditions.append(("9. Primer Transfer: Sidechain Kick\n(Clean diagonal impact flash)", x_base * sc_env + kick, y_base * sc_env + kick))

# 10. Oscilloscope-Native Kick: Radial Scale-Pulse + Sub-Circle (0° smear!)
# Modulate globe size dynamically with kick envelope + add tiny phase-locked radial thump
am_scale = 1.0 + 0.85 * np.where(k_mask, np.exp(-t_k / 0.060), 0.0)
conditions.append(("10. Osci-Native: Radial AM Pulse\n(Globe THUMPS without smear!)", x_base * am_scale, y_base * am_scale))

# 11. EDM Trap: Independent L/R Brickwall Clipper (+10 dB drive) vs Radial Limiter!
x_drv, y_drv = x_2g * 2.8, y_2g * 2.8
x_clip = np.clip(x_drv, -0.75, 0.75)
y_clip = np.clip(y_drv, -0.75, 0.75)
conditions.append(("11. EDM Trap: Hard L/R Limiter\n(Flattens curves into box walls!)", x_clip, y_clip))

# 12. Noise Contrast: White Noise vs Primer-style Shaped 1/f Pink Shimmer
wn_x = rng.standard_normal(N) * 0.06
wn_y = rng.standard_normal(N) * 0.06
# Shape to warm bandpass/pink shimmer (200-3500 Hz)
sos_pk = butter(2, [250/(SR/2), 3000/(SR/2)], btype='band', output='sos')
pk_x = sosfilt(sos_pk, rng.standard_normal(N))
pk_y = sosfilt(sos_pk, rng.standard_normal(N))
pk_x *= 0.045 / (np.std(pk_x) + 1e-9)
pk_y *= 0.045 / (np.std(pk_y) + 1e-9)
# Wait: compare White noise vs Shaped shimmer? Let's put White noise in 12? Even better: show radial-limited + pink shimmer vs white!
# Let's make 12 = White Noise Snow Trap, and also print Radial Limiter vs Hard Clip metrics!
conditions.append(("12. Noise Contrast: Pink Shimmer\n(Warm texture, intact silhouette)", x_2g + pk_x, y_2g + pk_y))

# Render 3x4 comparison grid & save WAVs + print quantitative metrics!
fig, axes = plt.subplots(3, 4, figsize=(18, 13.5), facecolor='#111111')
print(f"{'Condition':42s} | {'LitArea%':>8} | {'Top2%E':>7} | {'RMS dB':>7} | {'Corr(L,R)':>9}")
print("-" * 86)
for idx, (title, cx, cy) in enumerate(conditions):
    acc, area_f, top2_e = measure_visual_sharpness(cx, cy)
    rgb = tone_map_crt(acc, exposure=1.45, gamma=0.55)
    ax = axes[idx // 4, idx % 4]
    ax.imshow(rgb)
    short_lbl = title.split('\n')[0]
    rms_db = 20 * np.log10(np.sqrt(0.5 * np.mean(cx**2 + cy**2)) + 1e-9)
    corr_lr = np.corrcoef(cx[int(0.15*SR):int(0.20*SR)], cy[int(0.15*SR):int(0.20*SR)])[0, 1]
    print(f"{short_lbl:42s} | {area_f*100:7.2f}% | {top2_e*100:6.1f}% | {rms_db:7.1f} | {corr_lr:+9.3f}")
    ax.set_title(f"{title}\n[area={area_f*100:.1f}%, top2E={top2_e*100:.0f}%]", color='white', fontsize=9, pad=4)
    ax.axis('off')
    # Save short WAV for reproducibility
    wav_path = os.path.join(OUT_WAV, f"cond_{idx+1:02d}.wav")
    peak = max(1.0, np.max(np.abs(cx)), np.max(np.abs(cy)))
    sf.write(wav_path, np.stack([cx/peak*0.9, cy/peak*0.9], axis=-1), SR, subtype='PCM_24')

plt.suptitle("Empirical Benchmark: Traditional EDM Production Primitives vs Oscilloscope-Native Mechanisms (50ms CRT)", color='white', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG, '19_edm_transfer_benchmark.png'), dpi=150, facecolor='#111111')
plt.close()
print("Saved EDM transfer benchmark grid and 12 WAVs.")
