import os
import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from osc_tools import render_xy_crt_numba, tone_map_crt, load_segment

FLAC = r'F:\oscilloscope\references\Primer Final.flac'
OUT = r'F:\oscilloscope\primer-lab\figures'
os.makedirs(OUT, exist_ok=True)

# 1. BEAT-BY-BEAT FILMSTRIP: 1.0 second (slightly over 2 beats @ 130 BPM) at 04:08.0 - 04:09.0 (248.0 - 249.0s)
# Show waveform + sliding L/R corr + 20 consecutive 50ms XY frames!
t0 = 247.85
dur = 1.0
seg, sr = load_segment(FLAC, t0, dur)
x, y = seg[:, 0], seg[:, 1]

# Compute sliding 15ms correlation and RMS every 5ms
win = int(0.015 * sr)
hop = int(0.005 * sr)
n_f = (len(x) - win) // hop
t_f = np.arange(n_f) * 0.005
corr_s = np.zeros(n_f)
rms_s = np.zeros(n_f)
hf_s = np.zeros(n_f)
for i in range(n_f):
    sx = x[i*hop:i*hop+win]
    sy = y[i*hop:i*hop+win]
    corr_s[i] = np.corrcoef(sx, sy)[0, 1] if (np.std(sx)>1e-6 and np.std(sy)>1e-6) else 0
    rms_s[i] = np.sqrt(0.5 * np.mean(sx*sx + sy*sy))
    # high-freq proxy: RMS of first difference
    hf_s[i] = np.sqrt(0.5 * np.mean(np.diff(sx)**2 + np.diff(sy)**2))

fig = plt.figure(figsize=(18, 12))
gs = fig.add_gridspec(4, 10, height_ratios=[1.1, 0.9, 1.4, 1.4])
ax_w = fig.add_subplot(gs[0, :])
t_arr = np.arange(len(x)) / sr
ax_w.plot(t_arr[::8], x[::8], lw=0.4, alpha=0.8, label='X (L)')
ax_w.plot(t_arr[::8], y[::8], lw=0.4, alpha=0.75, label='Y (R)')
ax_w.set_xlim(0, dur)
ax_w.set_title(f"Beat-by-Beat Sidechain / Time-Sharing Anatomy: Primer {t0:.2f}s - {t0+dur:.2f}s (2+ beats @ 130 BPM)")
ax_w.legend(loc='upper right', fontsize=8)

ax_c = fig.add_subplot(gs[1, :], sharex=ax_w)
ax_c.plot(t_f, corr_s, color='purple', lw=1.3, label='Sliding 15ms Corr(L,R)')
ax_c.plot(t_f, rms_s*1.5, color='teal', lw=1.0, label='RMS x1.5')
ax_c.plot(t_f, hf_s*5.0, color='crimson', lw=0.9, alpha=0.8, label='High-Freq diff x5 (Snare/Hat/Jumps)')
ax_c.axhline(0.7, color='gray', ls='--', lw=0.6)
ax_c.set_ylim(-0.5, 1.1)
ax_c.legend(loc='upper right', fontsize=8, ncol=3)
ax_c.set_xlabel("Offset from 247.85s (s)")

# 20 frames of 50ms each across 2 rows of 10!
for k in range(20):
    f_start = k * 0.050
    s0 = int(f_start * sr)
    s1 = s0 + int(0.050 * sr)
    ax_im = fig.add_subplot(gs[2 + k // 10, k % 10])
    acc = render_xy_crt_numba(x[s0:s1], y[s0:s1], size=240, gain=1.0, line_mode=True)
    ax_im.imshow(tone_map_crt(acc, exposure=1.35, gamma=0.55))
    c_loc = np.corrcoef(x[s0:s1], y[s0:s1])[0, 1]
    ax_im.set_title(f"{int(f_start*1000)}ms\nr={c_loc:+.2f}", fontsize=8, pad=2)
    ax_im.axis('off')
    ax_w.axvline(f_start, color='gray', lw=0.3, alpha=0.4)

plt.tight_layout()
plt.savefig(os.path.join(OUT, '16_beat_filmstrip_247p85s.png'), dpi=140)
plt.close()

# 2. INSPECT HOW "MARV" + GLOBE COEXIST (around 81.15s) AND HOW DOT-SPHERE (118.0s) & DOT-GRID (147.0s) WORK!
fig, axes = plt.subplots(3, 3, figsize=(17, 13))
cases = [
    (81.14, 0.040, 0.015, "81.14s: 'MARV' text + checkered globe"),
    (118.0, 0.040, 0.008, "118.0s: 3D dot-circle sphere (4ms/8ms)"),
    (147.0, 0.040, 0.008, "147.0s: 3D tilted dot grid"),
]
for row, (ts, d_full, d_zoom, title) in enumerate(cases):
    s, _ = load_segment(FLAC, ts, d_full)
    sx, sy = s[:, 0], s[:, 1]
    nz = int(d_zoom * sr)
    tms = np.arange(nz) / sr * 1000.0

    # Col 0: zoomed waveform
    axes[row, 0].plot(tms, sx[:nz], lw=0.8, label='X(L)')
    axes[row, 0].plot(tms, sy[:nz], lw=0.8, label='Y(R)', alpha=0.85)
    axes[row, 0].set_title(f"{title} — {d_zoom*1000:.0f}ms waveform")
    axes[row, 0].set_ylim(-0.65, 0.65)
    if row == 0:
        axes[row, 0].legend(fontsize=8)

    # Col 1: time-colored beam path over d_zoom
    axes[row, 1].set_facecolor('black')
    axes[row, 1].scatter(sx[:nz], sy[:nz], c=tms, cmap='turbo', s=1.5, alpha=0.9)
    axes[row, 1].set_xlim(-0.55, 0.55)
    axes[row, 1].set_ylim(-0.55, 0.55)
    axes[row, 1].set_aspect('equal')
    axes[row, 1].set_title(f"Beam Path ({d_zoom*1000:.0f}ms, blue->red)")

    # Col 2: full 40ms CRT render
    acc = render_xy_crt_numba(sx, sy, size=340, gain=1.4, line_mode=True)
    axes[row, 2].imshow(tone_map_crt(acc, exposure=1.4, gamma=0.55))
    axes[row, 2].set_title(f"40ms CRT Render (gain 1.4x)")
    axes[row, 2].axis('off')

plt.tight_layout()
plt.savefig(os.path.join(OUT, '17_tdm_text_and_dot_synthesis.png'), dpi=140)
plt.close()

# 3. ALSO INSPECT A HI-HAT / SNARE / NOISE-SCATTER MOMENT!
# Scan 01:30 - 02:30 for moments where high-freq energy is high while corr is low vs high
seg_m, _ = load_segment(FLAC, 130.0, 25.0)
xm, ym = seg_m[:, 0], seg_m[:, 1]
# Find a clean snare/noise burst in 130-155s
hop5 = int(0.005 * sr)
nf5 = len(xm) // hop5
hf_env = np.array([np.sqrt(np.mean(np.diff(xm[i*hop5:(i+1)*hop5])**2 + np.diff(ym[i*hop5:(i+1)*hop5])**2)) for i in range(nf5)])
rms_env = np.array([np.sqrt(0.5*np.mean(xm[i*hop5:(i+1)*hop5]**2 + ym[i*hop5:(i+1)*hop5]**2)) for i in range(nf5)])
# Check spectral profile of 118.0s (dot sphere) and 147.0s (dot grid) and 81.14s (MARV+globe)
for ts, lbl in [(81.14, "81.14s MARV+globe"), (118.0, "118.0s Dot sphere"), (147.0, "147.0s Dot grid"), (248.10, "248.10s Kick hit"), (248.35, "248.35s Graphic between kicks")]:
    s, _ = load_segment(FLAC, ts, 0.080)
    sx, sy = s[:, 0], s[:, 1]
    f = np.fft.rfftfreq(len(sx), 1.0/sr)
    P = np.abs(np.fft.rfft(sx * np.hanning(len(sx))))**2 + np.abs(np.fft.rfft(sy * np.hanning(len(sy))))**2
    tot = P.sum() + 1e-18
    e_lo = P[(f>=20)&(f<120)].sum()/tot*100
    e_mid = P[(f>=120)&(f<1000)].sum()/tot*100
    e_hi = P[(f>=1000)&(f<8000)].sum()/tot*100
    e_air = P[(f>=8000)&(f<20000)].sum()/tot*100
    e_ult = P[f>=20000].sum()/tot*100
    c = np.corrcoef(sx, sy)[0, 1]
    print(f"[{lbl:28s}] corr={c:+.2f} | 20-120Hz:{e_lo:5.1f}% | 120-1k:{e_mid:5.1f}% | 1-8k:{e_hi:5.1f}% | 8-20k:{e_air:5.1f}% | >20k:{e_ult:4.1f}%")
print("Saved beat filmstrip and TDM/dot synthesis plots.")
