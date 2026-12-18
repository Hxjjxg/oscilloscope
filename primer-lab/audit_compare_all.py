import os
import subprocess
import numpy as np
import soundfile as sf
from scipy.signal import welch
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FIG_DIR = r'F:\oscilloscope\primer-lab\figures'
MP4_PATH = r'F:\oscilloscope\primer-lab\experiments\minkowski_etude\minkowski_etude.mp4'

files = [
    ("Primer Final.flac", r"F:\oscilloscope\references\Primer Final.flac"),
    ("Phase Shift v3.wav", r"F:\oscilloscope\Phase Shift v3.wav"),
    ("Phase Shift v4.wav", r"F:\oscilloscope\Phase Shift v4.wav"),
    ("Minkowski Etude v2", r"F:\oscilloscope\primer-lab\experiments\minkowski_etude\minkowski_etude.wav"),
]

print("=== 4-WAY QUANTITATIVE AUDIO COMPARISON ===")
print(f"{'Track':20s} | {'SR':>6} | {'Dur':>5} | {'RMS':>6} | {'Crest':>5} | {'L/R dB':>6} | {'20-100':>6} | {'100-500':>7} | {'500-2k':>6} | {'2k-8k':>6} | {'8k-20k':>6} | {'>20k':>5}")
print("-" * 116)

for name, path in files:
    info = sf.info(path)
    data, sr = sf.read(path, dtype='float64')
    x, y = data[:, 0], data[:, 1]
    dur = len(x) / sr
    rms_l = np.sqrt(np.mean(x*x))
    rms_r = np.sqrt(np.mean(y*y))
    rms = np.sqrt(0.5 * (rms_l**2 + rms_r**2))
    pk = max(np.max(np.abs(x)), np.max(np.abs(y)))
    crest = 20 * np.log10((pk + 1e-9) / (rms + 1e-9))
    lr_db = 20 * np.log10((rms_l + 1e-9) / (rms_r + 1e-9))

    f, Pxx = welch(x, fs=sr, nperseg=min(16384, len(x)//4))
    _, Pyy = welch(y, fs=sr, nperseg=min(16384, len(y)//4))
    P = Pxx + Pyy
    tot = np.trapezoid(P, f) + 1e-18
    b_vals = []
    for lo, hi in [(20, 100), (100, 500), (500, 2000), (2000, 8000), (8000, 20000), (20000, sr/2)]:
        m = (f >= lo) & (f < hi)
        b_vals.append(100.0 * np.trapezoid(P[m], f[m]) / tot if np.any(m) else 0.0)
    print(f"{name:20s} | {sr:6d} | {dur:5.1f} | {20*np.log10(rms):6.1f} | {crest:5.1f} | {lr_db:+6.2f} | {b_vals[0]:5.1f}% | {b_vals[1]:6.1f}% | {b_vals[2]:5.1f}% | {b_vals[3]:5.1f}% | {b_vals[4]:5.1f}% | {b_vals[5]:4.2f}%")

# Verify MP4 via ffprobe and extract 6 actual rendered 1080x1080 frames!
print("\n=== MP4 VERIFICATION ===")
res = subprocess.run(['ffprobe', '-v', 'error', '-show_format', '-show_streams', MP4_PATH], capture_output=True, text=True)
for line in res.stdout.splitlines():
    if any(k in line for k in ['codec_name=', 'width=', 'height=', 'r_frame_rate=', 'sample_rate=', 'duration=', 'bit_rate=', 'size=']):
        print(" ", line)

cap = cv2.VideoCapture(MP4_PATH)
check_secs = [5.5, 9.8, 15.5, 18.78, 30.5, 34.5]
check_lbls = ["00:05.5 (1 Globe)", "00:09.8 (2 Globes)", "00:15.5 (4 Full Globes)",
              "00:18.8 (Circ Kick Ring)", "00:30.5 (3D Dot Sphere)", "00:34.5 (TDM Oct+Ring)"]
fig, axes = plt.subplots(2, 3, figsize=(15, 10), facecolor='black')
for idx, (sec, lbl) in enumerate(zip(check_secs, check_lbls)):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(sec * 60)))
    ok, frame = cap.read()
    ax = axes[idx // 3, idx % 3]
    if ok:
        ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    ax.set_title(f"Actual MP4 Frame: {lbl}", color='white', fontsize=10)
    ax.axis('off')
cap.release()
plt.suptitle("Decoded 1080x1080@60fps MP4 Visual Verification (minkowski_etude.mp4)", color='white', fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, '23_mp4_decoded_verification.png'), dpi=140, facecolor='black')
plt.close()
print("Saved MP4 decoded verification sheet.")
