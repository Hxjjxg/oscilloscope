import os
import subprocess
import numpy as np
import soundfile as sf
from numba import njit
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

WAV_PATH = r'F:\oscilloscope\primer-lab\experiments\minkowski_etude\minkowski_etude.wav'
MP4_PATH = r'F:\oscilloscope\primer-lab\experiments\minkowski_etude\minkowski_etude.mp4'
FIG_DIR = r'F:\oscilloscope\primer-lab\figures'


@njit(cache=True)
def splat_frame_aa(fast_buf, slow_buf, x, y, size, decay_fast, decay_slow):
    """
    Physically-inspired inverse-beam-speed bilinear-splatted CRT electron beam.
    Fast teleport jumps (>1.4*size or high velocity) naturally deposit negligible energy;
    drawn curves deposit vivid, anti-aliased phosphor intensity.
    """
    n_pix = size * size
    for p in range(n_pix):
        fast_buf[p] *= decay_fast
        slow_buf[p] *= decay_slow

    half = (size - 1) * 0.5
    scale = half * 0.90
    n = len(x)
    for i in range(n - 1):
        x0 = half + x[i] * scale
        y0 = half - y[i] * scale
        x1 = half + x[i + 1] * scale
        y1 = half - y[i + 1] * scale
        dx = x1 - x0
        dy = y1 - y0
        dist = np.hypot(dx, dy)
        if dist > size * 1.4:
            continue
        # Step at ~0.75px intervals for smooth unbroken curves
        steps = max(1, int(np.ceil(dist * 1.25)))
        # Energy per sample dt = 1.0, inversely proportional to physical beam speed (dist)
        # Floor dist slightly so stationary dots don't explode infinitely, while huge jumps (dist~200px) vanish!
        w_total = 1.0 / (dist + 0.85)
        w = (w_total * dist / steps) if dist > 0.5 else (w_total / steps)
        # Wait: simplify cleanly! Constant energy per sample distributed across `steps` steps:
        # Each sample deposits total energy E = 1.0 / (1.0 + 0.08 * dist) along the segment ->
        # slow strokes (dist ~ 1..8px) are vivid; teleport jumps (dist ~ 200px) drop by ~17x per unit length (total ~3000x dimmer per pixel)!
        w = 1.0 / ((steps + 0.25) * (1.0 + 0.035 * dist))
        inv_s = 1.0 / steps
        for s in range(steps):
            t = s * inv_s
            fx = x0 + dx * t
            fy = y0 + dy * t
            ix = int(fx)
            iy = int(fy)
            if 1 <= ix < size - 2 and 1 <= iy < size - 2:
                tx = fx - ix
                ty = fy - iy
                w00 = w * (1.0 - tx) * (1.0 - ty)
                w10 = w * tx * (1.0 - ty)
                w01 = w * (1.0 - tx) * ty
                w11 = w * tx * ty
                idx00 = iy * size + ix
                fast_buf[idx00] += w00
                fast_buf[idx00 + 1] += w10
                fast_buf[idx00 + size] += w01
                fast_buf[idx00 + size + 1] += w11
                slow_buf[idx00] += w00 * 0.55
                slow_buf[idx00 + 1] += w10 * 0.55
                slow_buf[idx00 + size] += w01 * 0.55
                slow_buf[idx00 + size + 1] += w11 * 0.55


def render_mp4():
    data, sr = sf.read(WAV_PATH, dtype='float32')
    x = np.ascontiguousarray(data[:, 0])
    y = np.ascontiguousarray(data[:, 1])
    size = 1080
    fps = 60
    total_frames = int(round((len(x) / sr) * fps))
    spf = sr // fps  # 3200 samples/frame @ 192kHz

    fast_buf = np.zeros(size * size, dtype=np.float32)
    slow_buf = np.zeros(size * size, dtype=np.float32)
    decay_fast = np.float32(np.exp(-1.0 / (fps * 0.014)))  # 14ms bright core
    decay_slow = np.float32(np.exp(-1.0 / (fps * 0.042)))  # 42ms CRT phosphor persistence

    # Subtle Tektronix CRT glass & graticule
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = size * 0.5, size * 0.5
    r2 = ((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2
    vig = np.clip(1.0 - 0.50 * r2, 0.0, 1.0)
    step = size / 10.0
    gx = np.abs(((xx + 0.5 * step) % step) - 0.5 * step) < 0.75
    gy = np.abs(((yy + 0.5 * step) % step) - 0.5 * step) < 0.75
    ax_m = (np.abs(xx - cx) < 1.0) | (np.abs(yy - cy) < 1.0)
    bg = ((0.015 + 0.024 * (gx | gy) + 0.028 * ax_m) * vig).astype(np.float32)

    # Quick calibration pass on 6 representative frames to confirm vivid brightness before full encode!
    print("Calibrating exposure on representative frames...")
    cal_max = []
    for sec in [5.5, 9.8, 15.5, 18.78, 30.5, 34.5]:
        fb = np.zeros(size * size, dtype=np.float32)
        sb = np.zeros(size * size, dtype=np.float32)
        f_end = int(round(sec * fps))
        for fi in range(max(0, f_end - 4), f_end + 1):
            s0 = fi * spf
            splat_frame_aa(fb, sb, x[s0:min(len(x), s0+spf+1)], y[s0:min(len(x), s0+spf+1)], size, decay_fast, decay_slow)
        h = fb + sb
        nz = h[h > 1e-4]
        p95 = float(np.percentile(nz, 95)) if len(nz) else 1.0
        cal_max.append(p95)
        print(f"  t={sec:5.2f}s -> nonzero={len(nz):6d}, p95={p95:.4f}, max={h.max():.4f}")
    gain = np.float32(2.6 / (np.median(cal_max) + 1e-6))
    print(f"Chosen physical HDR exposure gain = {gain:.2f}")

    cmd = [
        'ffmpeg', '-y',
        '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-s', f'{size}x{size}', '-pix_fmt', 'bgr24', '-r', str(fps),
        '-i', '-',
        '-i', WAV_PATH,
        '-c:v', 'libx264', '-preset', 'fast', '-crf', '16', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-b:a', '320k', '-ar', '48000',
        '-shortest', MP4_PATH
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    for f_idx in range(total_frames):
        s0 = f_idx * spf
        s1 = min(len(x), s0 + spf + 1)
        splat_frame_aa(fast_buf, slow_buf, x[s0:s1], y[s0:s1], size, decay_fast, decay_slow)
        hdr = (fast_buf + slow_buf).reshape((size, size)) * gain
        # Thickening tiny 1px CRT spot slightly (sigma=0.85) + crisp Reinhard HDR tone map
        core = cv2.GaussianBlur(hdr, (0, 0), 0.85)
        mapped = np.power(core / (1.0 + core), 0.58)
        # Dual-scale optical phosphor bloom
        b_tight = cv2.GaussianBlur(mapped, (0, 0), 2.5)
        qtr = cv2.resize(mapped, (size // 4, size // 4), interpolation=cv2.INTER_AREA)
        b_wide = cv2.resize(cv2.GaussianBlur(qtr, (0, 0), 4.0), (size, size), interpolation=cv2.INTER_LINEAR)
        lum = np.clip(mapped + 0.55 * b_tight + 0.35 * b_wide, 0.0, 1.0)
        hot = lum * lum * lum
        g_ch = np.clip(bg * 1.15 + lum * 1.00 + hot * 0.38, 0.0, 1.0)
        r_ch = np.clip(bg * 0.25 + lum * 0.20 + hot * 0.82, 0.0, 1.0)
        b_ch = np.clip(bg * 0.50 + lum * 0.40 + hot * 0.65, 0.0, 1.0)
        bgr = np.empty((size, size, 3), dtype=np.uint8)
        bgr[:, :, 0] = (b_ch * 255).astype(np.uint8)
        bgr[:, :, 1] = (g_ch * 255).astype(np.uint8)
        bgr[:, :, 2] = (r_ch * 255).astype(np.uint8)
        proc.stdin.write(bgr.tobytes())
        if (f_idx + 1) % 540 == 0:
            print(f"  Encoded {f_idx+1}/{total_frames} frames ({100*(f_idx+1)/total_frames:.0f}%)")

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg error {ret}")
    print(f"Re-encoded vivid MP4: {MP4_PATH}")

    # Re-verify decoded frames from the new MP4!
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
        ax.set_title(f"Decoded MP4 Frame: {lbl}", color='white', fontsize=10)
        ax.axis('off')
    cap.release()
    plt.suptitle("Verified Decoded 1080x1080@60fps CRT Frames (minkowski_etude.mp4)", color='white', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, '23_mp4_decoded_verification.png'), dpi=140, facecolor='black')
    plt.close()
    print("Updated 23_mp4_decoded_verification.png")


if __name__ == '__main__':
    render_mp4()
