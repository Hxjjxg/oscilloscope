import numpy as np
import soundfile as sf
from numba import njit
import cv2

@njit(cache=True)
def render_xy_crt_numba(x, y, size=512, gain=1.0, min_step=1e-4, max_jump=2.5, line_mode=True):
    """
    Physically-inspired CRT beam renderer.
    If line_mode=True: draws segments between consecutive samples with brightness ~ dt / ds
    (i.e. constant energy deposited per unit time, so fast jumps become dim automatically).
    Returns float32 accumulated intensity image [size, size].
    """
    img = np.zeros((size, size), dtype=np.float32)
    n = len(x)
    half = (size - 1) * 0.5
    if not line_mode:
        for i in range(n):
            px = int(round((x[i] * gain * 0.92 + 1.0) * half))
            py = int(round((-y[i] * gain * 0.92 + 1.0) * half))
            if 0 <= px < size and 0 <= py < size:
                img[py, px] += 1.0
        return img

    for i in range(n - 1):
        x0 = (x[i] * gain * 0.92 + 1.0) * half
        y0 = (-y[i] * gain * 0.92 + 1.0) * half
        x1 = (x[i + 1] * gain * 0.92 + 1.0) * half
        y1 = (-y[i + 1] * gain * 0.92 + 1.0) * half
        dx = x1 - x0
        dy = y1 - y0
        dist = np.hypot(dx, dy)
        if dist > max_jump * size:
            continue
        steps = max(1, int(np.ceil(dist)))
        # Energy per sample = 1.0, distributed across `steps` pixels -> brightness inversely proportional to beam speed!
        w = 1.0 / (steps + 1e-6)
        inv_steps = 1.0 / steps
        for s in range(steps):
            t = s * inv_steps
            px = int(x0 + dx * t)
            py = int(y0 + dy * t)
            if 0 <= px < size and 0 <= py < size:
                img[py, px] += w
    return img


def tone_map_crt(acc, exposure=1.0, gamma=0.55, bloom_sigma=1.5, bloom_strength=0.35, color=(0.25, 1.0, 0.45)):
    """Convert accumulated beam intensity to RGB uint8 image (phosphor green by default)."""
    # Normalize robustly based on 99.5th percentile of nonzero pixels or fixed scale
    nz = acc[acc > 0]
    if len(nz) == 0:
        return np.zeros((acc.shape[0], acc.shape[1], 3), dtype=np.uint8)
    scale = np.percentile(nz, 98.5) + 1e-9
    norm = np.clip((acc / scale) * exposure, 0.0, 1.0)
    # Soft knee highlight compression
    mapped = np.power(norm, gamma)
    if bloom_sigma > 0 and bloom_strength > 0:
        bloom = cv2.GaussianBlur(mapped, (0, 0), bloom_sigma)
        mapped = np.clip(mapped + bloom * bloom_strength, 0.0, 1.0)
    # Hot core -> white-ish phosphor
    r = np.clip(mapped * color[0] + np.power(mapped, 3.0) * 0.65, 0.0, 1.0)
    g = np.clip(mapped * color[1] + np.power(mapped, 3.0) * 0.35, 0.0, 1.0)
    b = np.clip(mapped * color[2] + np.power(mapped, 3.0) * 0.55, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255).astype(np.uint8)


def load_segment(path, start_s, dur_s):
    info = sf.info(path)
    sr = info.samplerate
    start_f = max(0, int(round(start_s * sr)))
    frames = int(round(dur_s * sr))
    data, sr = sf.read(path, start=start_f, frames=frames, dtype='float64')
    return data, sr
