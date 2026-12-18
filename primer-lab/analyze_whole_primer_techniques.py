import os
import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks
from osc_tools import render_xy_crt_numba, tone_map_crt, load_segment

FLAC = r'F:\oscilloscope\references\Primer Final.flac'
OUT = r'F:\oscilloscope\primer-lab\figures'
os.makedirs(OUT, exist_ok=True)

data, sr = sf.read(FLAC, dtype='float64')
dur = len(data) / sr

# 1. Compute L-R correlation, L/R balance (dB), crest factor, high-freq noise ratio across entire track (0.5s windows)
win_s = 0.5
win_n = int(win_s * sr)
n_win = len(data) // win_n
times = (np.arange(n_win) + 0.5) * win_s

lr_corr = np.zeros(n_win)
lr_bal_db = np.zeros(n_win)
crest_db = np.zeros(n_win)
zero_cross_rate = np.zeros(n_win)
dc_offset_mag = np.zeros(n_win)

for i in range(n_win):
    seg = data[i*win_n:(i+1)*win_n]
    x, y = seg[:, 0], seg[:, 1]
    sx = np.std(x) + 1e-12
    sy = np.std(y) + 1e-12
    lr_corr[i] = np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy)
    lr_bal_db[i] = 20 * np.log10((np.sqrt(np.mean(x*x)) + 1e-9) / (np.sqrt(np.mean(y*y)) + 1e-9))
    rms = np.sqrt(0.5 * np.mean(x*x + y*y)) + 1e-9
    pk = max(np.max(np.abs(x)), np.max(np.abs(y))) + 1e-9
    crest_db[i] = 20 * np.log10(pk / rms)
    dc_offset_mag[i] = np.hypot(x.mean(), y.mean())

fig, axes = plt.subplots(4, 1, figsize=(16, 10), sharex=True)
axes[0].plot(times, lr_corr, lw=1.0, color='purple')
axes[0].axhline(0, color='gray', ls='--', lw=0.6)
axes[0].axhline(0.7, color='red', ls=':', lw=0.7, label='High corr (>0.7 = diagonal/mono-like)')
axes[0].set_ylabel('Corr(L, R)')
axes[0].set_ylim(-1.05, 1.05)
axes[0].legend(loc='upper right')
axes[0].set_title('Primer Whole-Track Stereophonic / XY-Geometry Metrics (0:00 - 5:56)')

axes[1].plot(times, lr_bal_db, lw=1.0, color='teal')
axes[1].axhline(0, color='gray', ls='--', lw=0.6)
axes[1].set_ylabel('L/R Balance (dB)')
axes[1].set_ylim(-15, 15)

axes[2].plot(times, crest_db, lw=1.0, color='darkorange')
axes[2].set_ylabel('Crest Factor (dB)')
axes[2].set_ylim(0, 22)

axes[3].plot(times, dc_offset_mag, lw=1.0, color='navy')
axes[3].set_ylabel('Window Mean |DC|')
axes[3].set_xlabel('Time (s)')

for ax in axes:
    ax.axvspan(42, 67, color='orange', alpha=0.15)

plt.tight_layout()
plt.savefig(os.path.join(OUT, '11_whole_track_LR_metrics.png'), dpi=150)
plt.close()

# Print summary of high-correlation (>0.6) vs orthogonal (<0.2) sections
print("=== L/R CORRELATION & BALANCE BY 15s BLOCKS ===")
for t0 in range(0, int(dur), 15):
    m = (times >= t0) & (times < t0 + 15)
    if np.any(m):
        print(f"{t0//60:02d}:{t0%60:02d}-{(t0+15)//60:02d}:{(t0+15)%60:02d} | corr={lr_corr[m].mean():+.2f} (max {np.abs(lr_corr[m]).max():.2f}) | L/R={lr_bal_db[m].mean():+.1f}dB | crest={crest_db[m].mean():.1f}dB | DC={dc_offset_mag[m].mean():.3f}")

# 2. Inspect 8 diverse visual/musical archetypes across the whole track!
archetypes = [
    (12.0, "00:12 Early sine/Lissajous"),
    (29.0, "00:29 Textured diagonal/FM"),
    (71.0, "01:11 Post-globe drop / beats"),
    (118.0, "01:58 Diagonal stereo cloud"),
    (147.0, "02:27 3D dot/circle grid"),
    (166.5, "02:46.5 Rotating checkered torus/ring"),
    (205.0, "03:25 Concentric rings + groove"),
    (284.2, "04:44.2 Vector text credits"),
]

fig, axes = plt.subplots(8, 3, figsize=(17, 26))
for row, (t0, label) in enumerate(archetypes):
    s0 = int(t0 * sr)
    n15 = int(0.015 * sr)
    n40 = int(0.040 * sr)
    sx = data[s0:s0+n40, 0]
    sy = data[s0:s0+n40, 1]
    tms = np.arange(n15) / sr * 1000.0

    # Col 0: 15 ms waveform
    axes[row, 0].plot(tms, sx[:n15], lw=0.7, label='X(L)')
    axes[row, 0].plot(tms, sy[:n15], lw=0.7, label='Y(R)', alpha=0.85)
    c_val = np.corrcoef(sx, sy)[0, 1]
    axes[row, 0].set_title(f"{label} (corr={c_val:+.2f}) — 15ms")
    axes[row, 0].set_ylim(-1.0, 1.0)
    if row == 0:
        axes[row, 0].legend(fontsize=8)

    # Col 1: 40 ms CRT line render
    acc_line = render_xy_crt_numba(sx, sy, size=340, gain=1.0, line_mode=True)
    axes[row, 1].imshow(tone_map_crt(acc_line, exposure=1.35, gamma=0.55))
    axes[row, 1].set_title("40ms CRT Line Render")
    axes[row, 1].axis('off')

    # Col 2: 40 ms raw sample DOT render (reveals scatter / jumps!)
    acc_dot = render_xy_crt_numba(sx, sy, size=340, gain=1.0, line_mode=False)
    axes[row, 2].imshow(tone_map_crt(acc_dot, exposure=1.8, gamma=0.50))
    axes[row, 2].set_title("40ms Raw Sample DOT Render")
    axes[row, 2].axis('off')

plt.tight_layout()
plt.savefig(os.path.join(OUT, '12_whole_track_archetypes.png'), dpi=140)
plt.close()

# 3. DRUM / PERCUSSION & SCATTER ANATOMY!
# Let's scan 01:07 - 01:25 AND 02:15 - 02:45 AND 03:10 - 03:40 for sharp percussive transients (kick/snare/hat)
def analyze_drums_window(t_start, dur_s, tag, filename):
    seg, _ = load_segment(FLAC, t_start, dur_s)
    x, y = seg[:, 0], seg[:, 1]
    # Compute short-time band energies every 5 ms: sub-bass (25-110 Hz), mid (200-2000), high/noise (4000-18000)
    b_lo, a_lo = butter(3, [25/(sr/2), 110/(sr/2)], btype='band')
    b_hi, a_hi = butter(3, [4500/(sr/2), 18000/(sr/2)], btype='band')
    x_lo = filtfilt(b_lo, a_lo, x); y_lo = filtfilt(b_lo, a_lo, y)
    x_hi = filtfilt(b_hi, a_hi, x); y_hi = filtfilt(b_hi, a_hi, y)

    hop = int(0.005 * sr) # 5 ms
    n_f = len(x) // hop
    t_f = np.arange(n_f) * 0.005 + t_start
    e_lo = np.array([np.sqrt(np.mean(x_lo[i*hop:(i+1)*hop]**2 + y_lo[i*hop:(i+1)*hop]**2)) for i in range(n_f)])
    e_hi = np.array([np.sqrt(np.mean(x_hi[i*hop:(i+1)*hop]**2 + y_hi[i*hop:(i+1)*hop]**2)) for i in range(n_f)])
    e_tot = np.array([np.sqrt(np.mean(x[i*hop:(i+1)*hop]**2 + y[i*hop:(i+1)*hop]**2)) for i in range(n_f)])

    # Find sharpest low-band peak (kick-like) and sharpest high-band peak (snare/hat-like)
    d_lo = np.maximum(0, np.diff(e_lo, prepend=e_lo[0]))
    d_hi = np.maximum(0, np.diff(e_hi, prepend=e_hi[0]))
    lo_peaks, _ = find_peaks(d_lo, distance=40, prominence=np.percentile(d_lo, 95))
    hi_peaks, _ = find_peaks(d_hi, distance=30, prominence=np.percentile(d_hi, 95))

    print(f"\n[{tag}] Found {len(lo_peaks)} low transients, {len(hi_peaks)} high transients")
    if len(lo_peaks) > 1:
        dt_lo = np.diff(t_f[lo_peaks])
        print(f"  Low transient intervals (s): {np.round(dt_lo[:10], 3)}")
    if len(hi_peaks) > 1:
        dt_hi = np.diff(t_f[hi_peaks])
        print(f"  High transient intervals (s): {np.round(dt_hi[:10], 3)}")

    # Pick strongest low transient and strongest high transient, render BEFORE (-40ms), HIT (0..+30ms), AFTER (+80ms)
    t_kick = t_f[lo_peaks[np.argmax(d_lo[lo_peaks])]] if len(lo_peaks) else t_start + 2.0
    t_hat  = t_f[hi_peaks[np.argmax(d_hi[hi_peaks])]] if len(hi_peaks) else t_start + 3.0

    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(3, 4)
    ax_env = fig.add_subplot(gs[0, :])
    ax_env.plot(t_f, e_tot, label='Total RMS', lw=0.8, alpha=0.6)
    ax_env.plot(t_f, e_lo, label='Sub/Kick (25-110Hz)', lw=1.1, color='crimson')
    ax_env.plot(t_f, e_hi*3, label='High/Perc (4.5-18kHz x3)', lw=1.0, color='royalblue')
    ax_env.axvline(t_kick, color='crimson', ls='--', lw=1.2)
    ax_env.axvline(t_hat, color='royalblue', ls='--', lw=1.2)
    ax_env.set_title(f"{tag} — Transient Envelopes (selected low@{t_kick:.2f}s, high@{t_hat:.2f}s)")
    ax_env.legend(loc='upper right')

    for row_idx, (t_ev, ev_name) in enumerate([(t_kick, f"Low/Kick @{t_kick:.3f}s"), (t_hat, f"High/Perc @{t_hat:.3f}s")]):
        # Col 0: waveform -20ms to +60ms
        ax_w = fig.add_subplot(gs[row_idx+1, 0])
        i0 = max(0, int((t_ev - 0.020 - t_start) * sr))
        i1 = min(len(x), int((t_ev + 0.060 - t_start) * sr))
        tms = (np.arange(i1 - i0) / sr - 0.020) * 1000.0
        ax_w.plot(tms, x[i0:i1], lw=0.6, label='X')
        ax_w.plot(tms, y[i0:i1], lw=0.6, label='Y', alpha=0.8)
        ax_w.axvline(0, color='red', ls='--', lw=0.8)
        ax_w.set_title(f"{ev_name} (-20..+60ms)")
        ax_w.set_ylim(-1.0, 1.0)

        for col_idx, (dt_off, w_lbl) in enumerate([(-0.040, "Pre (-40ms)"), (0.000, "Hit (0..30ms)"), (0.080, "Post (+80ms)")]):
            ax_im = fig.add_subplot(gs[row_idx+1, col_idx+1])
            s0 = max(0, int((t_ev + dt_off - t_start) * sr))
            s1 = min(len(x), s0 + int(0.030 * sr))
            acc = render_xy_crt_numba(x[s0:s1], y[s0:s1], size=300, gain=1.0, line_mode=True)
            ax_im.imshow(tone_map_crt(acc, exposure=1.35, gamma=0.55))
            ax_im.set_title(f"{ev_name}\n{w_lbl}")
            ax_im.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, filename), dpi=140)
    plt.close()

analyze_drums_window(67.0, 16.0, "Section 01:07-01:23 (Post-globe drop)", "13_drums_01m07_01m23.png")
analyze_drums_window(195.0, 16.0, "Section 03:15-03:31 (Mid-track groove)", "14_drums_03m15_03m31.png")
analyze_drums_window(240.0, 16.0, "Section 04:00-04:16 (Late groove)", "15_drums_04m00_04m16.png")
print("Whole-track archetype and drum analyses complete.")
