import os
import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from osc_tools import load_segment

FLAC = r'F:\oscilloscope\references\Primer Final.flac'
OUT = r'F:\oscilloscope\primer-lab\figures'
os.makedirs(OUT, exist_ok=True)

t_start, dur = 38.0, 32.0
seg, sr = load_segment(FLAC, t_start, dur)
x, y = seg[:, 0], seg[:, 1]

def freq_to_note(f):
    if f <= 0:
        return "?"
    midi = 69 + 12 * np.log2(f / 440.0)
    names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    m_round = int(round(midi))
    cents = (midi - m_round) * 100
    return f"{names[m_round % 12]}{m_round // 12 - 1}({cents:+.0f}c)"

timestamps = [
    (40.5, "40.5s: horizontal ribbon"),
    (43.0, "43.0s: 1 globe forming"),
    (45.5, "45.5s: 1 steady globe"),
    (49.2, "49.2s: 1->2 splitting"),
    (52.5, "52.5s: 2 steady globes"),
    (56.8, "56.8s: 2->4 splitting"),
    (58.0, "58.0s: 4 steady globes"),
    (61.5, "61.5s: 01:01.5 post-split"),
    (63.5, "63.5s: 01:03.5"),
    (65.5, "65.5s: 01:05.5"),
]

print("=== SEPARATE X(L) vs Y(R) SPECTRAL DECOMPOSITION ===")
for t0, label in timestamps:
    i0 = int((t0 - t_start) * sr)
    w_len = int(0.250 * sr)  # df = 4 Hz
    sx = x[i0:i0+w_len]
    sy = y[i0:i0+w_len]
    win = np.hanning(w_len)
    f = np.fft.rfftfreq(w_len, 1.0/sr)
    Px = np.abs(np.fft.rfft(sx * win))**2
    Py = np.abs(np.fft.rfft(sy * win))**2
    Ptot = Px + Py
    maxP = np.max(Ptot)

    # Top peaks in X and Y separately
    px_idx, _ = find_peaks(10*np.log10(Px + 1e-18), distance=4, prominence=8)
    py_idx, _ = find_peaks(10*np.log10(Py + 1e-18), distance=4, prominence=8)
    top_x = px_idx[np.argsort(Px[px_idx])[::-1][:8]]
    top_y = py_idx[np.argsort(Py[py_idx])[::-1][:8]]

    # Also check high-frequency checkerboard ripple (2kHz - 20kHz)
    hf_mask = (f >= 2000) & (f <= 20000)
    hf_x_f = f[hf_mask][np.argmax(Px[hf_mask])]
    hf_x_db = 10*np.log10(np.max(Px[hf_mask]) / maxP + 1e-18)
    hf_y_f = f[hf_mask][np.argmax(Py[hf_mask])]
    hf_y_db = 10*np.log10(np.max(Py[hf_mask]) / maxP + 1e-18)

    print(f"\n[{label}]")
    print("  X (Left)  top:", ", ".join([f"{f[p]:.0f}Hz[{freq_to_note(f[p])}]({10*np.log10(Px[p]/maxP):+.1f}dB, X/Y={10*np.log10((Px[p]+1e-18)/(Py[p]+1e-18)):+.0f}dB)" for p in top_x[:6]]))
    print("  Y (Right) top:", ", ".join([f"{f[p]:.0f}Hz[{freq_to_note(f[p])}]({10*np.log10(Py[p]/maxP):+.1f}dB, Y/X={10*np.log10((Py[p]+1e-18)/(Px[p]+1e-18)):+.0f}dB)" for p in top_y[:6]]))
    print(f"  HF (2-20k) peak: X={hf_x_f:.0f}Hz({hf_x_db:+.1f}dB), Y={hf_y_f:.0f}Hz({hf_y_db:+.1f}dB)")

# Plot separate L (X) and R (Y) spectrograms side-by-side (0 - 1500 Hz) + L-R dominance map!
from scipy.signal import stft
nperseg = 16384
hop = 2048
f, t, Zx = stft(x, fs=sr, nperseg=nperseg, noverlap=nperseg-hop)
_, _, Zy = stft(y, fs=sr, nperseg=nperseg, noverlap=nperseg-hop)
t_abs = t + t_start
m = f <= 1600

Px_db = 10*np.log10(np.abs(Zx[m])**2 + 1e-14)
Py_db = 10*np.log10(np.abs(Zy[m])**2 + 1e-14)
# Color-coded L/R spectrogram: Red=X(Left), Cyan=Y(Right), White=Both
norm_x = np.clip((Px_db + 75) / 55.0, 0, 1)
norm_y = np.clip((Py_db + 75) / 55.0, 0, 1)
rgb_spec = np.zeros((norm_x.shape[0], norm_x.shape[1], 3))
rgb_spec[:, :, 0] = norm_x        # Red = X (horizontal)
rgb_spec[:, :, 1] = norm_y        # Green = Y (vertical)
rgb_spec[:, :, 2] = norm_y * 0.85 # Blue+Green = Cyan for Y

fig, axes = plt.subplots(3, 1, figsize=(16, 13), sharex=True)
axes[0].pcolormesh(t_abs, f[m], Px_db, shading='auto', cmap='inferno', vmin=-80, vmax=-15)
axes[0].set_title('LEFT Channel = X (Horizontal Axis) Spectrogram (0 - 1600 Hz)')
axes[0].set_ylabel('Freq (Hz)')

axes[1].pcolormesh(t_abs, f[m], Py_db, shading='auto', cmap='inferno', vmin=-80, vmax=-15)
axes[1].set_title('RIGHT Channel = Y (Vertical Axis) Spectrogram (0 - 1600 Hz)')
axes[1].set_ylabel('Freq (Hz)')

axes[2].imshow(rgb_spec, origin='lower', aspect='auto', extent=[t_abs[0], t_abs[-1], f[m][0], f[m][-1]])
axes[2].set_title('Combined L/R Channel Separation Map: RED = X-only (Horizontal), CYAN = Y-only (Vertical), WHITE = Both')
axes[2].set_ylabel('Freq (Hz)')
axes[2].set_xlabel('Time (s)')

for ax in axes:
    for mark, lbl in [(42, '1 globe'), (48, '1->2'), (51, '2 globes'), (56, '2->4'), (58, '4 globes'), (60, 'post-split'), (67, 'drop')]:
        ax.axvline(mark, color='white', ls='--', lw=0.8, alpha=0.6)
        if ax is axes[2]:
            ax.text(mark+0.15, 1480, lbl, color='yellow', fontsize=8, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(OUT, '07_LR_channel_separation_spectrogram.png'), dpi=150)
plt.close()

# Also plot 60ms waveform of Y(t) and X(t) at 45.5s (1 globe) to inspect exact Y scan shape!
fig, axes = plt.subplots(3, 1, figsize=(15, 9))
for row, (t0, ttl) in enumerate([(45.5, '45.5s (1 globe)'), (52.5, '52.5s (2 globes)'), (58.0, '58.0s (4 globes)')]):
    i0 = int((t0 - t_start) * sr)
    n50 = int(0.050 * sr)
    tms = np.arange(n50) / sr * 1000.0
    axes[row].plot(tms, x[i0:i0+n50], lw=0.6, alpha=0.85, label='X (L)')
    axes[row].plot(tms, y[i0:i0+n50], lw=0.8, alpha=0.95, label='Y (R)')
    axes[row].set_title(f"{ttl} — 50 ms full vertical-scan cycles")
    axes[row].set_ylabel('Amp')
    axes[row].legend(loc='upper right', fontsize=8)
axes[2].set_xlabel('Time (ms)')
plt.tight_layout()
plt.savefig(os.path.join(OUT, '08_50ms_waveforms_1_2_4_globes.png'), dpi=150)
plt.close()
print("Saved LR separation spectrogram & 50ms waveforms.")
