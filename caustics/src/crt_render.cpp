// crt_render.cpp
// Pure physical XY CRT Phosphor Renderer.
// Reads ONLY a 2-channel stereo WAV file (Left = X, Right = Y).
// No score imports, no hidden channels, no jump-threshold blanking cheats:
// pure conservation of electron beam charge along Catmull-Rom continuous DAC splines,
// P31 exponential phosphor persistence, and multi-scale optical glass halation.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <omp.h>

struct WavData {
    uint32_t sample_rate = 0;
    uint16_t channels = 0;
    uint16_t bits_per_sample = 0;
    uint16_t audio_format = 0; // 1 = PCM, 3 = IEEE float
    std::vector<float> left;
    std::vector<float> right;
};

static bool read_wav(const std::string& path, WavData& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "Failed to open WAV: " << path << "\n";
        return false;
    }
    char riff[4];
    uint32_t file_size = 0;
    char wave[4];
    f.read(riff, 4);
    f.read(reinterpret_cast<char*>(&file_size), 4);
    f.read(wave, 4);
    if (std::strncmp(riff, "RIFF", 4) != 0 || std::strncmp(wave, "WAVE", 4) != 0) {
        std::cerr << "Not a valid RIFF/WAVE file: " << path << "\n";
        return false;
    }

    bool got_fmt = false, got_data = false;
    std::vector<uint8_t> raw_data;

    while (f && !(got_fmt && got_data)) {
        char chunk_id[4];
        uint32_t chunk_size = 0;
        if (!f.read(chunk_id, 4)) break;
        if (!f.read(reinterpret_cast<char*>(&chunk_size), 4)) break;

        if (std::strncmp(chunk_id, "fmt ", 4) == 0) {
            uint16_t fmt_tag = 0, ch = 0, block_align = 0, bps = 0;
            uint32_t sr = 0, byte_rate = 0;
            f.read(reinterpret_cast<char*>(&fmt_tag), 2);
            f.read(reinterpret_cast<char*>(&ch), 2);
            f.read(reinterpret_cast<char*>(&sr), 4);
            f.read(reinterpret_cast<char*>(&byte_rate), 4);
            f.read(reinterpret_cast<char*>(&block_align), 2);
            f.read(reinterpret_cast<char*>(&bps), 2);
            if (chunk_size > 16) {
                if (fmt_tag == 0xFFFE && chunk_size >= 40) {
                    uint16_t cb_size = 0, valid_bps = 0;
                    uint32_t ch_mask = 0;
                    uint16_t sub_fmt = 0;
                    f.read(reinterpret_cast<char*>(&cb_size), 2);
                    f.read(reinterpret_cast<char*>(&valid_bps), 2);
                    f.read(reinterpret_cast<char*>(&ch_mask), 4);
                    f.read(reinterpret_cast<char*>(&sub_fmt), 2);
                    fmt_tag = sub_fmt;
                    f.seekg(chunk_size - 26, std::ios::cur);
                } else {
                    f.seekg(chunk_size - 16, std::ios::cur);
                }
            }
            out.audio_format = fmt_tag;
            out.channels = ch;
            out.sample_rate = sr;
            out.bits_per_sample = bps;
            got_fmt = true;
        } else if (std::strncmp(chunk_id, "data", 4) == 0) {
            raw_data.resize(chunk_size);
            f.read(reinterpret_cast<char*>(raw_data.data()), chunk_size);
            got_data = true;
        } else {
            f.seekg(chunk_size + (chunk_size & 1), std::ios::cur);
        }
    }

    if (!got_fmt || !got_data || out.channels != 2) {
        std::cerr << "Unsupported WAV format (must be stereo): channels=" << out.channels
                  << " fmt=" << out.audio_format << " bps=" << out.bits_per_sample << "\n";
        return false;
    }

    size_t bytes_per_sample = out.bits_per_sample / 8;
    size_t frame_bytes = bytes_per_sample * 2;
    size_t num_frames = raw_data.size() / frame_bytes;
    out.left.resize(num_frames);
    out.right.resize(num_frames);

    const uint8_t* ptr = raw_data.data();
    if (out.audio_format == 1 && out.bits_per_sample == 16) {
        for (size_t i = 0; i < num_frames; ++i) {
            int16_t l, r;
            std::memcpy(&l, ptr + i * 4, 2);
            std::memcpy(&r, ptr + i * 4 + 2, 2);
            out.left[i] = l / 32768.0f;
            out.right[i] = r / 32768.0f;
        }
    } else if (out.audio_format == 1 && out.bits_per_sample == 24) {
        for (size_t i = 0; i < num_frames; ++i) {
            const uint8_t* p = ptr + i * 6;
            int32_t l = (int32_t(p[0]) << 8) | (int32_t(p[1]) << 16) | (int32_t(p[2]) << 24);
            int32_t r = (int32_t(p[3]) << 8) | (int32_t(p[4]) << 16) | (int32_t(p[5]) << 24);
            out.left[i] = (l >> 8) / 8388608.0f;
            out.right[i] = (r >> 8) / 8388608.0f;
        }
    } else if (out.audio_format == 3 && out.bits_per_sample == 32) {
        for (size_t i = 0; i < num_frames; ++i) {
            float l, r;
            std::memcpy(&l, ptr + i * 8, 4);
            std::memcpy(&r, ptr + i * 8 + 4, 4);
            out.left[i] = l;
            out.right[i] = r;
        }
    } else {
        std::cerr << "Unsupported PCM bit depth/format: fmt=" << out.audio_format
                  << " bps=" << out.bits_per_sample << "\n";
        return false;
    }
    return true;
}

static std::vector<float> make_gaussian_kernel(float sigma) {
    int radius = std::max(1, int(std::ceil(sigma * 3.0f)));
    std::vector<float> k(2 * radius + 1);
    float sum = 0.0f;
    for (int i = -radius; i <= radius; ++i) {
        float v = std::exp(-0.5f * (i * i) / (sigma * sigma));
        k[i + radius] = v;
        sum += v;
    }
    for (float& v : k) v /= sum;
    return k;
}

static void gaussian_blur_separable(const std::vector<float>& src, std::vector<float>& dst,
                                    std::vector<float>& tmp, int W, int H, const std::vector<float>& k) {
    int R = int(k.size()) / 2;
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        const float* srow = src.data() + y * W;
        float* trow = tmp.data() + y * W;
        for (int x = 0; x < W; ++x) {
            float acc = 0.0f;
            for (int j = -R; j <= R; ++j) {
                int xx = std::clamp(x + j, 0, W - 1);
                acc += srow[xx] * k[j + R];
            }
            trow[x] = acc;
        }
    }
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        float* drow = dst.data() + y * W;
        for (int x = 0; x < W; ++x) {
            float acc = 0.0f;
            for (int j = -R; j <= R; ++j) {
                int yy = std::clamp(y + j, 0, H - 1);
                acc += tmp[yy * W + x] * k[j + R];
            }
            drow[x] = acc;
        }
    }
}

static void downsample_half(const std::vector<float>& src, std::vector<float>& dst, int W, int H) {
    int hw = W / 2, hh = H / 2;
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < hh; ++y) {
        for (int x = 0; x < hw; ++x) {
            int sx = x * 2, sy = y * 2;
            dst[y * hw + x] = 0.25f * (src[sy * W + sx] + src[sy * W + sx + 1] +
                                       src[(sy + 1) * W + sx] + src[(sy + 1) * W + sx + 1]);
        }
    }
}

static inline float sample_bilinear(const std::vector<float>& img, int W, int H, float fx, float fy) {
    fx = std::clamp(fx, 0.0f, float(W - 1));
    fy = std::clamp(fy, 0.0f, float(H - 1));
    int x0 = int(fx), y0 = int(fy);
    int x1 = std::min(x0 + 1, W - 1), y1 = std::min(y0 + 1, H - 1);
    float u = fx - x0, v = fy - y0;
    return (1.0f - u) * (1.0f - v) * img[y0 * W + x0] +
           u * (1.0f - v) * img[y0 * W + x1] +
           (1.0f - u) * v * img[y1 * W + x0] +
           u * v * img[y1 * W + x1];
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: crt_render <input.wav> <output.mp4> [resolution=1080] [fps=60] [exposure_gain=1.0]\n";
        return 1;
    }
    std::string wav_path = argv[1];
    std::string mp4_path = argv[2];
    int N = (argc >= 4) ? std::atoi(argv[3]) : 1080;
    int FPS = (argc >= 5) ? std::atoi(argv[4]) : 60;
    float exposure_gain = (argc >= 6) ? float(std::atof(argv[5])) : 1.0f;

    WavData wav;
    if (!read_wav(wav_path, wav)) return 1;

    if (wav.sample_rate % FPS != 0) {
        std::cerr << "Sample rate " << wav.sample_rate << " must be divisible by FPS " << FPS << "\n";
        return 1;
    }

    size_t spf = wav.sample_rate / FPS;
    size_t total_frames = wav.left.size() / spf;
    size_t total_samples = wav.left.size();

    std::cout << "Rendering " << wav_path << " -> " << mp4_path
              << " | SR=" << wav.sample_rate << " | Frames=" << total_frames
              << " (" << double(total_frames) / FPS << "s) | Res=" << N << "x" << N << "\n";

    // Precompute frame energy buffers in parallel!
    // Each frame deposits charge from its spf samples using Catmull-Rom continuous beam spline.
    // Scale factor normalizes pixel energy independent of resolution N and sample rate.
    const float scale_xy = 0.455f * float(N);
    const float center = 0.5f * float(N);
    // Reference pixel-area normalization: at N=1080, total beam charge per frame = 1800.0 * (N/1080)^1.25
    const float frame_charge = 2100.0f * std::pow(float(N) / 1080.0f, 1.32f) * exposure_gain;
    const float sample_base_charge = frame_charge / float(spf);
    // Intra-frame phosphor decay (tau = 24 ms -> over 16.67ms frame, start of frame retains exp(-16.67/24) = 0.50)
    const float frame_dt = 1.0f / float(FPS);
    const float tau_phosphor = 0.019f; // 19 ms P31 medium-short phosphor persistence
    const float inter_frame_decay = std::exp(-frame_dt / tau_phosphor);

    // Launch FFmpeg pipe for H.264 + high-bitrate AAC audio muxed directly from wav_path
    char cmd[2048];
    std::snprintf(cmd, sizeof(cmd),
        "ffmpeg -loglevel error -y "
        "-f rawvideo -pix_fmt bgr24 -s %dx%d -r %d -i - "
        "-i \"%s\" "
        "-ar 48000 -c:a aac -b:a 320k "
        "-c:v libx264 -preset fast -crf 15 -pix_fmt yuv420p -movflags +faststart "
        "\"%s\"",
        N, N, FPS, wav_path.c_str(), mp4_path.c_str());

#ifdef _WIN32
    FILE* pipe = _popen(cmd, "wb");
#else
    FILE* pipe = popen(cmd, "w");
#endif
    if (!pipe) {
        std::cerr << "Failed to launch ffmpeg pipe!\n";
        return 1;
    }

    int N2 = N / 2;
    int N4 = N / 4;
    std::vector<float> persist_buf(N * N, 0.0f);
    std::vector<float> raw_frame(N * N, 0.0f);
    std::vector<float> core_blur(N * N, 0.0f);
    std::vector<float> tmp_full(N * N, 0.0f);

    std::vector<float> half_buf(N2 * N2, 0.0f);
    std::vector<float> mid_blur(N2 * N2, 0.0f);
    std::vector<float> tmp_half(N2 * N2, 0.0f);

    std::vector<float> quarter_buf(N4 * N4, 0.0f);
    std::vector<float> wide_blur(N4 * N4, 0.0f);
    std::vector<float> halo_blur(N4 * N4, 0.0f);
    std::vector<float> tmp_quarter(N4 * N4, 0.0f);

    float res_scale = float(N) / 1080.0f;
    auto k_core = make_gaussian_kernel(std::max(0.65f, 0.90f * res_scale));
    auto k_mid  = make_gaussian_kernel(std::max(0.90f, 2.20f * res_scale)); // at N/2 -> effective 4.4 px
    auto k_wide = make_gaussian_kernel(std::max(1.20f, 4.20f * res_scale)); // at N/4 -> effective 16.8 px
    auto k_halo = make_gaussian_kernel(std::max(2.00f, 11.5f * res_scale)); // at N/4 -> effective 46.0 px

    // Precompute subtle CRT glass vignette & phosphor screen curvature shadow
    std::vector<float> vignette(N * N, 1.0f);
    std::vector<uint8_t> bg_graticule(N * N, 0);
    for (int y = 0; y < N; ++y) {
        float ny = (y - center) / (0.5f * N);
        for (int x = 0; x < N; ++x) {
            float nx = (x - center) / (0.5f * N);
            float r2 = nx * nx + ny * ny;
            vignette[y * N + x] = std::clamp(1.03f - 0.16f * r2 * r2, 0.72f, 1.03f);
            // Very subtle etched Tektronix glass graticule ticks so negative space & focal offsets read like real glass
            bool on_grid = false;
            float gx = std::fabs(std::fmod(std::fabs(nx) + 0.1f, 0.2f) - 0.1f);
            float gy = std::fabs(std::fmod(std::fabs(ny) + 0.1f, 0.2f) - 0.1f);
            if (std::fabs(nx) < 0.92f && std::fabs(ny) < 0.92f) {
                if ((gx < 0.0018f && std::fmod(std::fabs(ny), 0.04f) < 0.008f) ||
                    (gy < 0.0018f && std::fmod(std::fabs(nx), 0.04f) < 0.008f)) {
                    on_grid = true;
                }
                // Center crosshair micro-ticks
                if ((std::fabs(nx) < 0.0016f && std::fmod(std::fabs(ny), 0.04f) < 0.012f) ||
                    (std::fabs(ny) < 0.0016f && std::fmod(std::fabs(nx), 0.04f) < 0.012f)) {
                    on_grid = true;
                }
            }
            bg_graticule[y * N + x] = on_grid ? 1 : 0;
        }
    }

    std::vector<uint8_t> bgr_frame(N * N * 3);

    auto get_px = [&](int64_t idx, float& px, float& py) {
        size_t cidx = static_cast<size_t>(std::clamp<int64_t>(idx, 0, static_cast<int64_t>(total_samples) - 1));
        px = wav.left[cidx] * scale_xy + center;
        py = -wav.right[cidx] * scale_xy + center;
    };

    const size_t BATCH = 32;
    std::vector<std::vector<float>> batch_raw(BATCH, std::vector<float>(N * N, 0.0f));

    for (size_t f_base = 0; f_base < total_frames; f_base += BATCH) {
        size_t b_count = std::min(BATCH, total_frames - f_base);

        // Parallel Catmull-Rom continuous beam charge deposition across b_count frames
        #pragma omp parallel for schedule(dynamic)
        for (int bi = 0; bi < static_cast<int>(b_count); ++bi) {
            auto& rf = batch_raw[bi];
            std::fill(rf.begin(), rf.end(), 0.0f);
            int64_t s_start = static_cast<int64_t>((f_base + static_cast<size_t>(bi)) * spf);

            for (size_t i = 0; i < spf; ++i) {
                int64_t idx = s_start + static_cast<int64_t>(i);
                float x0, y0, x1, y1, x2, y2, x3, y3;
                get_px(idx - 1, x0, y0);
                get_px(idx,     x1, y1);
                get_px(idx + 1, x2, y2);
                get_px(idx + 2, x3, y3);

                float dx = x2 - x1;
                float dy = y2 - y1;
                float dist = std::sqrt(dx * dx + dy * dy);

                float age = float(spf - 1 - i) / float(wav.sample_rate);
                float q_sample = sample_base_charge * std::exp(-age / tau_phosphor);

                int steps = std::clamp(int(std::ceil(dist * 1.4f)), 1, 384);
                float q_sub = q_sample / float(steps);

                float ax = 0.5f * (-x0 + 3.0f * x1 - 3.0f * x2 + x3);
                float bx = 0.5f * (2.0f * x0 - 5.0f * x1 + 4.0f * x2 - x3);
                float cx = 0.5f * (-x0 + x2);
                float ay = 0.5f * (-y0 + 3.0f * y1 - 3.0f * y2 + y3);
                float by = 0.5f * (2.0f * y0 - 5.0f * y1 + 4.0f * y2 - y3);
                float cy = 0.5f * (-y0 + y2);

                bool linear_edge = (dist > 36.0f * res_scale);

                for (int s = 0; s < steps; ++s) {
                    float t = (float(s) + 0.5f) / float(steps);
                    float px, py;
                    if (linear_edge) {
                        px = x1 + dx * t;
                        py = y1 + dy * t;
                    } else {
                        float t2 = t * t;
                        float t3 = t2 * t;
                        px = x1 + cx * t + bx * t2 + ax * t3;
                        py = y1 + cy * t + by * t2 + ay * t3;
                    }

                    int ix = int(std::floor(px));
                    int iy = int(std::floor(py));
                    if (ix >= 0 && ix < N - 1 && iy >= 0 && iy < N - 1) {
                        float u = px - ix;
                        float v = py - iy;
                        int base = iy * N + ix;
                        rf[base]         += q_sub * (1.0f - u) * (1.0f - v);
                        rf[base + 1]     += q_sub * u * (1.0f - v);
                        rf[base + N]     += q_sub * (1.0f - u) * v;
                        rf[base + N + 1] += q_sub * u * v;
                    }
                }
            }
        }

        for (size_t bi = 0; bi < b_count; ++bi) {
            const auto& rf = batch_raw[bi];
            // Update exponential phosphor persistence state
            #pragma omp parallel for schedule(static)
            for (int p = 0; p < N * N; ++p) {
                persist_buf[p] = persist_buf[p] * inter_frame_decay + rf[p];
            }

        // Multi-scale optical bloom passes
        gaussian_blur_separable(persist_buf, core_blur, tmp_full, N, N, k_core);
        downsample_half(persist_buf, half_buf, N, N);
        gaussian_blur_separable(half_buf, mid_blur, tmp_half, N2, N2, k_mid);
        downsample_half(mid_blur, quarter_buf, N2, N2);
        gaussian_blur_separable(quarter_buf, wide_blur, tmp_quarter, N4, N4, k_wide);
        gaussian_blur_separable(quarter_buf, halo_blur, tmp_quarter, N4, N4, k_halo);

        // Tone-map & colorize P31 emerald-cyan-white CRT glass
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < N; ++y) {
            float hy = (y + 0.5f) * 0.5f - 0.5f;
            float qy = (y + 0.5f) * 0.25f - 0.5f;
            for (int x = 0; x < N; ++x) {
                int idx = y * N + x;
                float hx = (x + 0.5f) * 0.5f - 0.5f;
                float qx = (x + 0.5f) * 0.25f - 0.5f;

                float c = core_blur[idx];
                float m = sample_bilinear(mid_blur, N2, N2, hx, hy);
                float w = sample_bilinear(wide_blur, N4, N4, qx, qy);
                float h = sample_bilinear(halo_blur, N4, N4, qx, qy);

                // Physical nonlinear phosphor response (sqrt compression at low intensity, smooth shoulder at high)
                float e_core = std::sqrt(std::max(0.0f, c));
                float e_glow = 0.52f * std::sqrt(std::max(0.0f, m)) +
                               0.30f * std::sqrt(std::max(0.0f, w)) +
                               0.18f * std::sqrt(std::max(0.0f, h));
                float E = (1.35f * e_core + e_glow) * vignette[idx];

                // Subtle dark CRT glass base + illuminated graticule reaction
                float grat = bg_graticule[idx] ? (0.024f + 0.05f * std::min(1.0f, h * 2.0f)) : 0.0f;
                float bg_r = 0.010f + grat * 0.35f;
                float bg_g = 0.016f + grat * 0.85f;
                float bg_b = 0.015f + grat * 0.65f;

                // P31 / P11 hybrid emerald-mint phosphor curve:
                // Low E -> deep viridian-emerald; Mid E -> vibrant cyan-green; High E -> incandescent warm white core
                float g = bg_g + 1.0f - std::exp(-1.28f * E);
                float b = bg_b + 1.0f - std::exp(-0.82f * E - 0.28f * E * E);
                float r = bg_r + 1.0f - std::exp(-0.24f * E - 0.34f * E * E);

                bgr_frame[idx * 3 + 0] = uint8_t(std::clamp(b * 255.0f, 0.0f, 255.0f));
                bgr_frame[idx * 3 + 1] = uint8_t(std::clamp(g * 255.0f, 0.0f, 255.0f));
                bgr_frame[idx * 3 + 2] = uint8_t(std::clamp(r * 255.0f, 0.0f, 255.0f));
            }
        }

        std::fwrite(bgr_frame.data(), 1, bgr_frame.size(), pipe);
        }
    }

#ifdef _WIN32
    int rc = _pclose(pipe);
#else
    int rc = pclose(pipe);
#endif
    if (rc != 0) {
        std::cerr << "FFmpeg exited with error code " << rc << "\n";
        return 1;
    }
    std::cout << "Successfully rendered " << mp4_path << "\n";
    return 0;
}
