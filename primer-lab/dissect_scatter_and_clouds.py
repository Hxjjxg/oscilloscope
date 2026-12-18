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

# Inspect 4 textured / scatter / cloud / EDM-like sections
spots = [
    (156.8, "02:36.8 Cluster / scatter bursts"),
    (215.6, "03:35.6 Swirling stereo cloud"),
    (274.4, "04:34.4 Organic noise/cloud texture"),
    (323.4, "05:23.4 Dense climax / full mix"),
]

fig, axes = plt.subplots(4, 4, figsize=(19, 15))
for row, (t0, label) in enumerate(spots):
    seg, sr = load_segment(FLAC, t0, 0.080)
    x, y = seg[:, 0], seg[:, 1]
    n10 = int(0.010 * sr)
    n40 = int(0.040 * sr)
    tms = np.arange(n10) / sr * 1000.0
    c = np.corrcoef(x[:n40], y[:n40])[0, 1]

    # Spectrum
    f = np.fft.rfftfreq(len(x), 1.0/sr)
    Px = np.abs(np.fft.rfft(x * np.hanning(len(x))))**2
    Py = np.abs(np.fft.rfft(y * np.hanning(len(y))))**2
    P = Px + Py
    # Check spectral flatness (noise vs tonal) in 200-8000 Hz
    m_mid = (f >= 200) & (f <= 8000)
    geo_mean = np.exp(np.mean(np.log(P[m_mid] + 1e-18)))
    arith_mean = np.mean(P[m_mid]) + 1e-18
    flatness = geo_mean / arith_mean
    # Check step-size histogram
    ds = np.hypot(np.diff(x[:n40]), np.diff(y[:n40]))
    print(f"[{label}] corr={c:+.2f} | flatness(200-8k)={flatness:.4f} | ds(p50/p95/max)={np.percentile(ds,50):.4f}/{np.percentile(ds,95):.4f}/{ds.max():.4f}")

    # Col 0: 10 ms waveform
    axes[row, 0].plot(tms, x[:n10], lw=0.7, label='X(L)')
    axes[row, 0].plot(tms, y[:n10], lw=0.7, label='Y(R)', alpha=0.8)
    axes[row, 0].set_title(f"{label}\n10ms wave (r={c:+.2f}, flat={flatness:.3f})")
    axes[row, 0].set_ylim(-0.9, 0.9)
    if row == 0:
        axes[row, 0].legend(fontsize=8)

    # Col 1: log-freq spectrum (20 Hz - 20 kHz)
    m20k = (f >= 20) & (f <= 20000)
    axes[row, 1].semilogx(f[m20k], 10*np.log10(P[m20k]/(P.max()+1e-18) + 1e-12), lw=0.8)
    axes[row, 1].set_ylim(-70, 3)
    axes[row, 1].set_title("Spectrum (20 Hz - 20 kHz)")
    axes[row, 1].set_ylabel("dB rel peak")

    # Col 2: 40ms CRT Line
    acc_l = render_xy_crt_numba(x[:n40], y[:n40], size=320, gain=1.0, line_mode=True)
    axes[row, 2].imshow(tone_map_crt(acc_l, exposure=1.35, gamma=0.55))
    axes[row, 2].set_title("40ms CRT Line")
    axes[row, 2].axis('off')

    # Col 3: 40ms Raw Dot
    acc_d = render_xy_crt_numba(x[:n40], y[:n40], size=320, gain=1.0, line_mode=False)
    axes[row, 3].imshow(tone_map_crt(acc_d, exposure=1.8, gamma=0.50))
    axes[row, 3].set_title("40ms Raw Sample Dot")
    axes[row, 3].axis('off')

plt.tight_layout()
plt.savefig(os.path.join(OUT, '18_scatter_clouds_and_climax.png'), dpi=140)
plt.close()
print("Saved scatter/cloud analysis.")
