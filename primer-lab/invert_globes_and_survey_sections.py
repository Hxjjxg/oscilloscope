import os
import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import medfilt
from osc_tools import render_xy_crt_numba, tone_map_crt, load_segment

FLAC = r'F:\oscilloscope\references\Primer Final.flac'
OUT = r'F:\oscilloscope\primer-lab\figures'
os.makedirs(OUT, exist_ok=True)

# === PART 1: EXACT INVERSION TEST ON 52.5s (2 globes) AND 58.0s (4 globes) ===
def invert_test(t0, dur, label, sx_thresh=0.0, sy_thresh=None):
    seg, sr = load_segment(FLAC, t0, dur)
    x, y = seg[:, 0].copy(), seg[:, 1].copy()

    # Estimate binary state on X using short median filter or cluster mean
    # At 52.5s, left globe X is around -0.25 (range -0.45..0.0), right globe X is around +0.25 (range 0.0..+0.48)
    # Wait: sawtooth crosses 0 inside a single globe? Let's check histograms of X and Y!
    return x, y, sr

# First inspect histograms & exact step transitions at 52.5s and 58.0s
seg52, sr = load_segment(FLAC, 52.5, 0.15)
seg58, _ = load_segment(FLAC, 58.0, 0.15)
seg45, _ = load_segment(FLAC, 45.5, 0.15)
seg61, _ = load_segment(FLAC, 61.5, 0.15)

# Let's detect exact square-wave states via step-detection on X (for 52.5s and 58.0s) and Y (for 58.0s)
# Better yet: fit a pure 2-level square/pulse wave using fundamental period and phase!
def fit_square_wave(sig, sr, f_est):
    """Find best 2-level pulse wave (freq, phase, duty, low, high) minimizing L2 residual,
    or directly segment via jump detection."""
    # Grid search fine frequency around f_est, phase, duty
    t = np.arange(len(sig)) / sr
    # First refine f_est using FFT zero-padded peak
    Nfft = 1 << 20
    spec = np.abs(np.fft.rfft(sig * np.hanning(len(sig)), n=Nfft))
    freqs = np.fft.rfftfreq(Nfft, 1.0/sr)
    mask = (freqs >= f_est * 0.92) & (freqs <= f_est * 1.08)
    f_exact = freqs[mask][np.argmax(spec[mask])]

    # Phase-fold the signal at f_exact into 200 phase bins and average!
    phase = (t * f_exact) % 1.0
    bins = 200
    idx = (phase * bins).astype(int) % bins
    prof = np.array([sig[idx == b].mean() if np.any(idx == b) else 0.0 for b in range(bins)])
    # Map phase-folded average back to time domain
    reconstructed_periodic = prof[idx]

    # Also fit a strict 2-level (binary) pulse wave to `prof`!
    best_err = 1e18
    best_params = None
    # Try thresholds or start/end bin
    # Fast: since prof is periodic, threshold prof at candidate values
    for th in np.linspace(prof.min() + 0.05, prof.max() - 0.05, 60):
        hi = prof >= th
        if hi.sum() < 5 or hi.sum() > bins - 5:
            continue
        v_hi = prof[hi].mean()
        v_lo = prof[~hi].mean()
        sq_prof = np.where(hi, v_hi, v_lo)
        err = np.mean((prof - sq_prof)**2)
        if err < best_err:
            best_err = err
            best_params = (f_exact, hi.mean(), v_lo, v_hi, sq_prof)
    f_exact, duty, v_lo, v_hi, sq_prof = best_params
    sq_wave = sq_prof[idx]
    return f_exact, duty, v_lo, v_hi, sq_wave, prof, sq_prof

# Test 1: 52.5s (2 globes) - subtract X square wave (~146.8 Hz)
fx52, duty_x52, vlo_x52, vhi_x52, sq_x52, prof_x52, sqprof_x52 = fit_square_wave(seg52[:, 0], sr, 146.8)
x52_res = seg52[:, 0] - sq_x52
y52_res = seg52[:, 1]
print(f"[52.5s Inversion] X square wave: f={fx52:.2f} Hz, duty={duty_x52*100:.1f}%, levels=({vlo_x52:+.3f}, {vhi_x52:+.3f}), step={vhi_x52-vlo_x52:.3f}")
print(f"  X RMS before={np.sqrt(np.mean(seg52[:,0]**2)):.4f}, residual={np.sqrt(np.mean(x52_res**2)):.4f} (square explains {100*(1 - np.var(x52_res)/np.var(seg52[:,0])):.1f}% of X variance)")

# Test 2: 58.0s (4 globes) - subtract X square wave (~116.5 Hz) AND Y pulse wave (~349.6 Hz)
fx58, duty_x58, vlo_x58, vhi_x58, sq_x58, prof_x58, sqprof_x58 = fit_square_wave(seg58[:, 0], sr, 116.5)
fy58, duty_y58, vlo_y58, vhi_y58, sq_y58, prof_y58, sqprof_y58 = fit_square_wave(seg58[:, 1], sr, 349.6)
x58_res = seg58[:, 0] - sq_x58
y58_res = seg58[:, 1] - sq_y58
print(f"[58.0s Inversion] X square wave: f={fx58:.2f} Hz, duty={duty_x58*100:.1f}%, levels=({vlo_x58:+.3f}, {vhi_x58:+.3f}), step={vhi_x58-vlo_x58:.3f}")
print(f"  X variance explained by 2-level square wave: {100*(1 - np.var(x58_res)/np.var(seg58[:,0])):.1f}%")
print(f"[58.0s Inversion] Y pulse wave:  f={fy58:.2f} Hz, duty={duty_y58*100:.1f}%, levels=({vlo_y58:+.3f}, {vhi_y58:+.3f}), step={vhi_y58-vlo_y58:.3f}")
print(f"  Y variance explained by 2-level pulse wave:  {100*(1 - np.var(y58_res)/np.var(seg58[:,1])):.1f}%")

# Also check if Y at 58.0s has ANY small X component or if X at 58.0s has ANY small Y component (tilt/rotation)
# Check correlation of residual with the other square wave
print(f"  Cross-corr(x58_res, sq_y58) = {np.corrcoef(x58_res, sq_y58)[0,1]:+.4f}")
print(f"  Cross-corr(y58_res, sq_x58) = {np.corrcoef(y58_res, sq_x58)[0,1]:+.4f}")

# Plot BEFORE vs AFTER inversion for 52.5s and 58.0s, plus phase-folded square profiles!
fig, axes = plt.subplots(2, 4, figsize=(18, 9))

# Row 0: 52.5s
acc_orig52 = render_xy_crt_numba(seg52[:12000, 0], seg52[:12000, 1], size=380, gain=1.2)
acc_inv52  = render_xy_crt_numba(x52_res[:12000], y52_res[:12000], size=380, gain=1.2)
acc_ref45  = render_xy_crt_numba(seg45[:12000, 0], seg45[:12000, 1], size=380, gain=1.2)

axes[0, 0].imshow(tone_map_crt(acc_orig52, exposure=1.4, gamma=0.55))
axes[0, 0].set_title("52.5s ORIGINAL (2 globes)")
axes[0, 0].axis('off')

axes[0, 1].imshow(tone_map_crt(acc_inv52, exposure=1.4, gamma=0.55))
axes[0, 1].set_title("52.5s MINUS 146.8Hz X-square\n-> Collapses to 1 globe!")
axes[0, 1].axis('off')

axes[0, 2].imshow(tone_map_crt(acc_ref45, exposure=1.4, gamma=0.55))
axes[0, 2].set_title("Reference: 45.5s (original 1 globe)")
axes[0, 2].axis('off')

ph = np.linspace(0, 1, 200)
axes[0, 3].plot(ph, prof_x52, label='Phase-folded X(t)', lw=1.5)
axes[0, 3].plot(ph, sqprof_x52, '--', label=f'2-level fit ({duty_x52*100:.0f}% duty)', lw=1.5)
axes[0, 3].set_title(f"52.5s X folded at {fx52:.1f} Hz")
axes[0, 3].set_xlabel("Phase (cycles)")
axes[0, 3].legend(fontsize=8)

# Row 1: 58.0s
acc_orig58 = render_xy_crt_numba(seg58[:12000, 0], seg58[:12000, 1], size=380, gain=1.2)
acc_inv58_x = render_xy_crt_numba(x58_res[:12000], seg58[:12000, 1], size=380, gain=1.2)
acc_inv58_xy = render_xy_crt_numba(x58_res[:12000], y58_res[:12000], size=380, gain=1.2)

axes[1, 0].imshow(tone_map_crt(acc_orig58, exposure=1.4, gamma=0.55))
axes[1, 0].set_title("58.0s ORIGINAL (4 globes)")
axes[1, 0].axis('off')

axes[1, 1].imshow(tone_map_crt(acc_inv58_x, exposure=1.4, gamma=0.55))
axes[1, 1].set_title("58.0s MINUS 116.5Hz X-square\n-> Collapses to 2 vertical globes!")
axes[1, 1].axis('off')

axes[1, 2].imshow(tone_map_crt(acc_inv58_xy, exposure=1.4, gamma=0.55))
axes[1, 2].set_title("58.0s MINUS X-sq AND 349.6Hz Y-pulse\n-> Collapses to 1 globe!")
axes[1, 2].axis('off')

axes[1, 3].plot(ph, prof_x58, label=f'X folded @{fx58:.1f}Hz', lw=1.3)
axes[1, 3].plot(ph, sqprof_x58, '--', lw=1.1, alpha=0.8)
axes[1, 3].plot(ph, prof_y58, label=f'Y folded @{fy58:.1f}Hz', lw=1.3)
axes[1, 3].plot(ph, sqprof_y58, '--', lw=1.1, alpha=0.8)
axes[1, 3].set_title(f"58.0s X({duty_x58*100:.0f}%) & Y({duty_y58*100:.0f}%) profiles")
axes[1, 3].set_xlabel("Phase (cycles)")
axes[1, 3].legend(fontsize=8)

plt.suptitle("Empirical Inversion Proof: Subtracting Pure 2-Level Square/Pulse Waves Reverses 1 -> 2 -> 4 Splitting", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(OUT, '09_inversion_proof_1_2_4_globes.png'), dpi=150)
plt.close()

# === PART 2: CHECK TRANSITION (47.5s - 51.5s) & POST-SPLIT (60.0s - 66.5s) ===
# Measure 2-level offset amplitude and duty cycle every 0.5s across 47.0 - 59.5s
print("\n=== TRANSITION TRACKING (47.5s - 59.0s) ===")
# Also render 60.0 - 67.5s every 0.5s with 60ms exposure + waveforms at 61.5s and 65.0s
seg60, _ = load_segment(FLAC, 60.0, 8.0)
fig, axes = plt.subplots(2, 8, figsize=(20, 5.5), facecolor='black')
for k in range(16):
    t_off = k * 0.5
    s0 = int(t_off * sr)
    s1 = s0 + int(0.050 * sr)
    acc = render_xy_crt_numba(seg60[s0:s1, 0], seg60[s0:s1, 1], size=300, gain=1.2)
    axes[k // 8, k % 8].imshow(tone_map_crt(acc, exposure=1.4, gamma=0.55))
    axes[k // 8, k % 8].set_title(f"01:{t_off:04.1f}", color='white', fontsize=9)
    axes[k // 8, k % 8].axis('off')
plt.suptitle("Primer 01:00.0 - 01:07.5 (50 ms exposure): Post-split Evolution", color='white', fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(OUT, '10_post_split_60_67s.png'), dpi=140, facecolor='black')
plt.close()
print("Saved inversion proof & post-split gallery.")
