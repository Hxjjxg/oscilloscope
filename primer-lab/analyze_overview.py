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

data, sr = sf.read(FLAC, dtype='float64')
dur = len(data) / sr
print(f"Loaded {dur:.2f}s at {sr} Hz")

# 1. Compute 0.5s windowed statistics across entire track
win_s = 0.5
win_n = int(win_s * sr)
n_win = len(data) // win_n
times = (np.arange(n_win) + 0.5) * win_s

rms = np.zeros(n_win)
peak = np.zeros(n_win)
bands = [(0, 20), (20, 100), (100, 500), (500, 2000), (2000, 8000), (8000, 20000), (20000, 96000)]
band_frac = np.zeros((n_win, len(bands)))
jump_p99 = np.zeros(n_win)
jump_max = np.zeros(n_win)
jump_gt02_rate = np.zeros(n_win)  # jumps > 0.2 per ms

freqs = np.fft.rfftfreq(win_n, d=1.0/sr)
band_masks = [(freqs >= lo) & (freqs < hi) for lo, hi in bands]

for i in range(n_win):
    seg = data[i*win_n:(i+1)*win_n]
    x, y = seg[:, 0], seg[:, 1]
    rms[i] = np.sqrt(0.5 * np.mean(x*x + y*y))
    peak[i] = max(np.max(np.abs(x)), np.max(np.abs(y)))
    dx = np.diff(x)
    dy = np.diff(y)
    ds = np.hypot(dx, dy)
    jump_p99[i] = np.percentile(ds, 99)
    jump_max[i] = np.max(ds)
    jump_gt02_rate[i] = np.sum(ds > 0.2) / (win_s * 1000.0) # per ms

    Px = np.abs(np.fft.rfft(x * np.hanning(win_n)))**2
    Py = np.abs(np.fft.rfft(y * np.hanning(win_n)))**2
    P = Px + Py
    tot = np.sum(P) + 1e-18
    for b, m in enumerate(band_masks):
        band_frac[i, b] = np.sum(P[m]) / tot

# Plot macro timeline
fig, axes = plt.subplots(4, 1, figsize=(16, 11), sharex=True)
axes[0].plot(times, 20*np.log10(rms + 1e-9), label='RMS (dBFS)', lw=1)
axes[0].plot(times, 20*np.log10(peak + 1e-9), label='Peak (dBFS)', lw=0.8, alpha=0.7)
axes[0].set_ylabel('Level (dBFS)')
axes[0].set_ylim(-60, 2)
axes[0].legend(loc='lower right')
axes[0].set_title('Primer Final.flac — Macro Structural & Spectral Timeline (192 kHz)')
axes[0].axvspan(42, 67, color='orange', alpha=0.18, label='Focus 00:42-01:07')

labels = ['0-20Hz', '20-100Hz', '100-500Hz', '500-2kHz', '2-8kHz', '8-20kHz', '20-96kHz']
axes[1].stackplot(times, [band_frac[:, b]*100 for b in range(len(bands))], labels=labels, alpha=0.85)
axes[1].set_ylabel('Energy %')
axes[1].legend(loc='upper right', ncol=4, fontsize=8)
axes[1].axvspan(42, 67, color='black', alpha=0.12)

axes[2].plot(times, band_frac[:, 6]*100, color='crimson', lw=1.1, label='Ultrasonic >20kHz (%)')
axes[2].plot(times, band_frac[:, 0]*100, color='navy', lw=1.1, label='Sub-20Hz / DC (%)')
axes[2].set_ylabel('Extreme Band %')
axes[2].legend(loc='upper right')
axes[2].axvspan(42, 67, color='orange', alpha=0.18)

axes[3].plot(times, jump_max, label='Max sample-to-sample step ds', lw=0.9)
axes[3].plot(times, jump_gt02_rate, label='Large jumps (ds>0.2) per ms', lw=1.0)
axes[3].set_ylabel('Beam Jump Metric')
axes[3].set_xlabel('Time (s)')
axes[3].legend(loc='upper right')
axes[3].axvspan(42, 67, color='orange', alpha=0.18)

plt.tight_layout()
plt.savefig(os.path.join(OUT, '01_macro_timeline.png'), dpi=150)
plt.close()

# Print numeric summary around 00:35 - 01:15 (every 2 seconds)
print("\n--- Timeline 34s to 74s (2s steps) ---")
print(f"{'t(s)':>5} | {'RMS dB':>7} | {'0-20':>5} {'20-100':>6} {'100-500':>7} {'500-2k':>6} {'2-8k':>5} {'8-20k':>5} {'>20k':>5} | {'max_ds':>6} {'j>0.2/ms':>8}")
for idx in range(68, 148, 4):
    if idx < n_win:
        bf = band_frac[idx]*100
        print(f"{times[idx]:5.1f} | {20*np.log10(rms[idx]+1e-9):7.1f} | {bf[0]:5.1f} {bf[1]:6.1f} {bf[2]:7.1f} {bf[3]:6.1f} {bf[4]:5.1f} {bf[5]:5.1f} {bf[6]:5.2f} | {jump_max[idx]:6.3f} {jump_gt02_rate[idx]:8.3f}")

# 2. Render XY contact sheet for 00:38 to 01:10 (every 1.0s, 33ms exposure = 1/30s)
fig, axes = plt.subplots(4, 8, figsize=(20, 10), facecolor='black')
for k, t0 in enumerate(range(38, 70)):
    ax = axes[k // 8, k % 8]
    s0 = int(t0 * sr)
    s1 = s0 + int(0.033 * sr)
    seg = data[s0:s1]
    acc = render_xy_crt_numba(seg[:, 0], seg[:, 1], size=320, gain=1.0)
    rgb = tone_map_crt(acc, exposure=1.35, gamma=0.55)
    ax.imshow(rgb)
    ax.set_title(f"{t0//60:02d}:{t0%60:02d}", color='white', fontsize=10, pad=2)
    ax.axis('off')
plt.suptitle('Primer XY CRT Render (33 ms exposure): 00:38 - 01:09', color='white', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUT, '02_focus_contact_sheet_38_69s.png'), dpi=150, facecolor='black')
plt.close()

# 3. Render macro contact sheet across whole track (every 10s, 36 frames)
fig, axes = plt.subplots(6, 6, figsize=(18, 18), facecolor='black')
for k in range(36):
    t0 = k * 9.8
    ax = axes[k // 6, k % 6]
    s0 = int(t0 * sr)
    s1 = min(len(data), s0 + int(0.040 * sr))
    seg = data[s0:s1]
    acc = render_xy_crt_numba(seg[:, 0], seg[:, 1], size=280, gain=1.0)
    rgb = tone_map_crt(acc, exposure=1.35, gamma=0.55)
    ax.imshow(rgb)
    m, sec = divmod(t0, 60)
    ax.set_title(f"{int(m):02d}:{sec:04.1f}", color='white', fontsize=9, pad=2)
    ax.axis('off')
plt.suptitle('Primer Whole-Track XY Gallery (every ~9.8s, 40ms exposure)', color='white', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUT, '03_whole_track_gallery.png'), dpi=140, facecolor='black')
plt.close()
print("Saved figures successfully.")
