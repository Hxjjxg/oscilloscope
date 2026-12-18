import os
import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import stft
from osc_tools import render_xy_crt_numba, tone_map_crt, load_segment

FLAC = r'F:\oscilloscope\references\Primer Final.flac'
OUT = r'F:\oscilloscope\primer-lab\figures'
os.makedirs(OUT, exist_ok=True)

# Load 00:38 to 01:10
t_start, dur = 38.0, 32.0
seg, sr = load_segment(FLAC, t_start, dur)
x, y = seg[:, 0], seg[:, 1]

# 1. Detailed STFT Spectrogram (00:38 to 01:10):
# Top: 0 - 3000 Hz (linear, high freq res -> nperseg=16384 -> df=11.7Hz)
# Mid: 20 Hz - 20 kHz (log freq)
# Bot: 0 - 96 kHz (linear, check ultrasonic!)
nperseg = 16384
hop = 2048
f, t, Zx = stft(x, fs=sr, nperseg=nperseg, noverlap=nperseg-hop)
_, _, Zy = stft(y, fs=sr, nperseg=nperseg, noverlap=nperseg-hop)
P = np.abs(Zx)**2 + np.abs(Zy)**2
P_db = 10 * np.log10(P + 1e-14)
t_abs = t + t_start

fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)
# 0 - 2500 Hz linear
m1 = f <= 2500
im0 = axes[0].pcolormesh(t_abs, f[m1], P_db[m1], shading='auto', cmap='magma', vmin=-85, vmax=-15)
axes[0].set_ylabel('Freq (Hz)')
axes[0].set_title('Primer 00:38 - 01:10 High-Res Spectrogram (L+R power, df=11.7 Hz)')
plt.colorbar(im0, ax=axes[0], label='dB')

# 20 - 20000 Hz log
m2 = (f >= 20) & (f <= 20000)
im1 = axes[1].pcolormesh(t_abs, f[m2], P_db[m2], shading='auto', cmap='magma', vmin=-95, vmax=-15)
axes[1].set_yscale('log')
axes[1].set_ylabel('Freq (Hz, log)')
axes[1].set_ylim(20, 20000)
plt.colorbar(im1, ax=axes[1], label='dB')

# 0 - 96 kHz linear
im2 = axes[2].pcolormesh(t_abs, f/1000.0, P_db, shading='auto', cmap='magma', vmin=-105, vmax=-20)
axes[2].set_ylabel('Freq (kHz)')
axes[2].set_xlabel('Time (s)')
plt.colorbar(im2, ax=axes[2], label='dB')

for ax in axes:
    for mark in [42, 48, 51, 56, 58, 60, 67]:
        ax.axvline(mark, color='cyan', ls='--', lw=0.7, alpha=0.6)

plt.tight_layout()
plt.savefig(os.path.join(OUT, '04_focus_spectrogram_38_70s.png'), dpi=150)
plt.close()

# 2. Microscopic time-domain & color-coded XY trajectories at key timestamps
key_times = [
    (43.0, "43.0s: 1 globe forming"),
    (45.5, "45.5s: 1 steady globe"),
    (49.2, "49.2s: 1 -> 2 splitting"),
    (52.5, "52.5s: 2 steady globes"),
    (56.8, "56.8s: 2 -> 4 splitting"),
    (58.0, "58.0s: 4 steady globes"),
    (61.5, "61.5s: 4 globes + rhythm"),
    (65.0, "65.0s: complex morph"),
]

# Print quantitative spectral peaks and jump intervals for each timestamp
print("=== QUANTITATIVE MICRO-ANALYSIS ===")
for t0, label in key_times:
    i0 = int((t0 - t_start) * sr)
    # 200ms window for spectrum
    w_len = int(0.200 * sr)
    sx = x[i0:i0+w_len]
    sy = y[i0:i0+w_len]
    win = np.hanning(w_len)
    fx = np.fft.rfftfreq(w_len, 1.0/sr)
    Px = np.abs(np.fft.rfft(sx * win))**2
    Py = np.abs(np.fft.rfft(sy * win))**2
    Ptot = Px + Py
    # Find top 10 local spectral peaks
    from scipy.signal import find_peaks
    peaks, props = find_peaks(10*np.log10(Ptot + 1e-18), distance=int(15/(sr/w_len)), prominence=6)
    top_idx = peaks[np.argsort(Ptot[peaks])[::-1][:10]]
    top_str = ", ".join([f"{fx[p]:.1f}Hz({10*np.log10(Ptot[p]/Ptot[top_idx[0]]):+.1f}dB)" for p in top_idx])

    # Jump analysis in 200ms window
    ds = np.hypot(np.diff(sx), np.diff(sy))
    # Find jump events (local maxima of ds > 0.12)
    j_peaks, _ = find_peaks(ds, height=0.12, distance=10)
    if len(j_peaks) > 2:
        intervals_ms = np.diff(j_peaks) / sr * 1000.0
        med_int = np.median(intervals_ms)
        min_int = np.min(intervals_ms)
        p25, p75 = np.percentile(intervals_ms, [25, 75])
        j_info = f"{len(j_peaks)} jumps/200ms ({len(j_peaks)*5}/s), dt_ms: med={med_int:.3f} (IQR {p25:.3f}-{p75:.3f}, min={min_int:.3f}, ~{1000/med_int:.1f}Hz)"
    else:
        j_info = f"{len(j_peaks)} jumps/200ms"

    print(f"\n[{label}]")
    print(f"  Top peaks: {top_str}")
    print(f"  Jumps (ds>0.12): {j_info}")
    print(f"  ds quantiles (50/90/99/max): {np.percentile(ds,50):.4f} / {np.percentile(ds,90):.4f} / {np.percentile(ds,99):.4f} / {ds.max():.4f}")

# 3. Plot time-domain waveforms (20 ms) + color-coded XY trajectories (10 ms & 40 ms) for 4 core moments:
core_times = [
    (45.5, "45.5s (1 globe)"),
    (52.5, "52.5s (2 globes)"),
    (58.0, "58.0s (4 globes)"),
    (61.5, "61.5s (4 globes + dense)"),
]

fig, axes = plt.subplots(4, 3, figsize=(18, 16))
for row, (t0, title) in enumerate(core_times):
    i0 = int((t0 - t_start) * sr)
    # Col 0: 15 ms waveform of X(t), Y(t), and step size ds(t)
    n15 = int(0.015 * sr)
    t_ms = np.arange(n15) / sr * 1000.0
    sx = x[i0:i0+n15]
    sy = y[i0:i0+n15]
    ax0 = axes[row, 0]
    ax0.plot(t_ms, sx, lw=0.7, label='X (L)', color='tab:blue')
    ax0.plot(t_ms, sy, lw=0.7, label='Y (R)', color='tab:orange', alpha=0.85)
    ax0.set_title(f"{title} — 15 ms waveform")
    ax0.set_ylabel("Amp")
    ax0.set_ylim(-0.85, 0.85)
    if row == 0:
        ax0.legend(loc='upper right', fontsize=8)
    if row == 3:
        ax0.set_xlabel("Time (ms)")

    # Col 1: 12 ms XY scatter colored by time (shows exact beam path order!)
    n12 = int(0.012 * sr)
    sx12 = x[i0:i0+n12]
    sy12 = y[i0:i0+n12]
    ax1 = axes[row, 1]
    ax1.set_facecolor('black')
    sc = ax1.scatter(sx12, sy12, c=np.linspace(0, 12, n12), cmap='turbo', s=1.2, alpha=0.85)
    ax1.set_xlim(-0.75, 0.75)
    ax1.set_ylim(-0.75, 0.75)
    ax1.set_aspect('equal')
    ax1.set_title(f"{title} — 12 ms beam path (blue->red)")

    # Col 2: 60 ms CRT render (full exposure to see complete visual shape)
    n60 = int(0.060 * sr)
    acc = render_xy_crt_numba(x[i0:i0+n60], y[i0:i0+n60], size=400, gain=1.25)
    rgb = tone_map_crt(acc, exposure=1.4, gamma=0.55)
    ax2 = axes[row, 2]
    ax2.imshow(rgb)
    ax2.set_title(f"{title} — 60 ms CRT render")
    ax2.axis('off')

plt.tight_layout()
plt.savefig(os.path.join(OUT, '05_micro_waveforms_and_beam_paths.png'), dpi=150)
plt.close()

# 4. Also zoom even closer (3 ms!) into 45.5s, 52.5s, 58.0s, 49.2s to see sample-level structure
fig, axes = plt.subplots(4, 2, figsize=(16, 14))
zoom_times = [
    (45.5, "45.5s (1 globe) — 4 ms"),
    (49.2, "49.2s (1->2 split) — 4 ms"),
    (52.5, "52.5s (2 globes) — 4 ms"),
    (58.0, "58.0s (4 globes) — 4 ms"),
]
for row, (t0, title) in enumerate(zoom_times):
    i0 = int((t0 - t_start) * sr)
    n4 = int(0.004 * sr)
    t_ms = np.arange(n4) / sr * 1000.0
    sx = x[i0:i0+n4]
    sy = y[i0:i0+n4]
    ds = np.hypot(np.diff(sx), np.diff(sy))

    ax0 = axes[row, 0]
    ax0.plot(t_ms, sx, lw=1.0, label='X (L)', color='tab:blue')
    ax0.plot(t_ms, sy, lw=1.0, label='Y (R)', color='tab:orange')
    ax0.plot(t_ms[:-1], ds, lw=0.8, label='step ds', color='crimson', alpha=0.7)
    ax0.set_title(title)
    ax0.set_ylim(-0.75, 0.75)
    ax0.legend(loc='upper right', fontsize=8)

    ax1 = axes[row, 1]
    ax1.set_facecolor('black')
    ax1.plot(sx, sy, color='white', lw=0.35, alpha=0.35)
    ax1.scatter(sx, sy, c=t_ms, cmap='turbo', s=4)
    ax1.set_xlim(-0.7, 0.7)
    ax1.set_ylim(-0.7, 0.7)
    ax1.set_aspect('equal')
    ax1.set_title(f"{title} — XY trajectory (lines + dots)")

plt.tight_layout()
plt.savefig(os.path.join(OUT, '06_ultra_zoom_4ms.png'), dpi=150)
plt.close()
print("Saved micro analysis plots.")
