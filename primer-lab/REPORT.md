# 《Primer》示波器音乐实证研究、EDM 制作体系迁移性评估与原创合成验证报告

> **工作目录**：`F:\oscilloscope\primer-lab`（独立于 `primer-study` 的全新研究目录）  
> **研究对象**：BUS ERROR Collective — *Primer*（[Primer Final.flac](file:///F:/oscilloscope/references/Primer%20Final.flac)，192 kHz / 24-bit / 05:56.308）  
> **核心对照**：当前项目 [make_phase_shift_v3.py](file:///F:/oscilloscope/make_phase_shift_v3.py)、[make_phase_shift_v4.cpp](file:///F:/oscilloscope/make_phase_shift_v4.cpp) 及成品母带  
> **原创验证产物**：[minkowski_etude.wav](file:///F:/oscilloscope/primer-lab/experiments/minkowski_etude/minkowski_etude.wav)（192 kHz 24-bit 原始 XY 立体声母带）、[minkowski_etude.mp4](file:///F:/oscilloscope/primer-lab/experiments/minkowski_etude/minkowski_etude.mp4)（1080×1080 @ 60 fps，**100% 由该 WAV 原始采样直接渲染**）

---

## 0. 证据分级声明（区分事实、实证、推断与未验证项）

本报告严格区分四类陈述：
- **【事实 / 直接测量】**：直接从 `Primer Final.flac`、`Phase Shift v3/v4` 或实验 WAV/MP4 解码测得的客观物理量（采样率、谱峰、信道隔离度、相关性、渲染像素分布等）。
- **【实证 / 可复现实验】**：通过数学反演（减除重建）或受控合成对照实验验证的因果关系，均附可独立重跑的 Python 脚本与输出文件。
- **【推断 / 创作机制解释】**：基于多维测量对原作者设计意图或听感心理效应的合理推论。
- **【未验证 / 客观局限】**：当前自动化环境无法通过物理扬声器/人耳进行真实主试听（human auditioning），因此**主观听感舒适度、耐听度与完整连贯观感体验仍待人类试听与观看验收**，本报告不伪造主观听感评测。

---

## 1. 核心发现一：00:42–01:07“1 → 2 → 4 地球分裂”的精确信号机制与数学反演证明

### 1.1 【事实】全局基础物理特征

对 [Primer Final.flac](file:///F:/oscilloscope/references/Primer%20Final.flac) 进行整曲测量（脚本：[analyze_overview.py](file:///F:/oscilloscope/primer-lab/analyze_overview.py)）：
- **格式**：192,000 Hz，24-bit 立体声 PCM，时长 356.31 秒（05:56.308），全局 RMS −15.0 dBFS，峰值 0.0 dBFS（波峰因数 15.0 dB）。
- **超声能量极低**：20–48 kHz 仅占总能量 **0.31%**，48–96 kHz 仅占 **0.09%**（合计 **0.40%**）。因此，《Primer》**并非**靠 20 kHz 以上超声载波隐藏画面，192 kHz 的真正作用是提供极高的瞬时轨迹分辨率与极陡跳变沿（1–2 采样点完成光束瞬移，抑制混叠与跳线伪影）。
- **00:42–01:07 跳变率阶跃**：相邻采样欧氏步长 $ds > 0.2$ 的大跳变发生率在 00:34–00:40 为 `0.000/ms`（连续平滑线），00:42–00:46 升至 `0.08–0.10/ms`（单球），00:48–00:54 升至 `0.30–0.48/ms`（双球），00:56–01:04 跃升至 `1.27–2.09/ms`（四球及后续变形）。

参见：[01_macro_timeline.png](file:///F:/oscilloscope/primer-lab/figures/01_macro_timeline.png)、[02_focus_contact_sheet_38_69s.png](file:///F:/oscilloscope/primer-lab/figures/02_focus_contact_sheet_38_69s.png)。

### 1.2 【事实】L(X) / R(Y) 独立频谱分离测量

对 00:38–01:10 区间分别计算左声道 $X(t)$ 与右声道 $Y(t)$ 的高分辨率频谱与信道隔离度（脚本：[dissect_globes.py](file:///F:/oscilloscope/primer-lab/dissect_globes.py)、[verify_globe_decomposition.py](file:///F:/oscilloscope/primer-lab/verify_globe_decomposition.py)）：

| 时刻与画面状态 | 调性基频 $f_0$ | **右声道 $Y(t)$ 主导谱峰（隔离度）** | **左声道 $X(t)$ 主导谱峰（隔离度）** | 高频棋盘纹波 |
|---|---|---|---|---|
| **00:40.5** 横带展开前 | D2 (73.4 Hz) | 72 Hz 极弱 (−12.9 dB, Y/X=+47 dB) | **588 Hz [D5 = $8f_0$]** (0 dB, X/Y=+30 dB) + 1172/1760 Hz | 极弱 |
| **00:45.5** 1 个完整棋盘地球 | Bb1 (58.3 Hz) | **58.3 Hz [$1f_0$]** (0 dB, **Y/X=+46 dB**) + $2f_0, 3f_0, 4f_0$ 锯齿谐波 | **466 Hz [Bb4 = $8f_0$]** (−1.2 dB, **X/Y=+24 dB**) + $16f_0, 24f_0$ | Y: **2792 Hz ($48f_0$)** |
| **00:52.5** 2 个左右并排地球 | D2 (73.4 Hz) | **73.4 Hz [$1f_0$]** (−7.8 dB, **Y/X=+52 dB**) 锯齿 | **147 Hz [D3 = $2f_0$]** (−0.2 dB, **X/Y=+13 dB**) + **440 Hz ($6f_0$, +20 dB)** + 736 Hz ($10f_0$) **纯奇次谐波方波**；+ 588 Hz ($8f_0$) 原扫线 | Y: 3520 Hz ($48f_0$) |
| **00:56.8 → 00:58.0** 4 个地球 (2×2) | D2 → Bb1 | 原 $1f_0$ 锯齿 (**Y/X=+37~67 dB**) + **新声部：$6f_0$（五度！444/351 Hz）+ $12f_0$ (+24~28 dB) + $18f_0$ 脉冲波** | 原 $2f_0$ 方波 (**X/Y=+15 dB**) + $8f_0$ 扫线 (**X/Y=+27 dB**) | Y: 2108–3540 Hz |

参见波形与分离谱图：[05_micro_waveforms_and_beam_paths.png](file:///F:/oscilloscope/primer-lab/figures/05_micro_waveforms_and_beam_paths.png)、[06_ultra_zoom_4ms.png](file:///F:/oscilloscope/primer-lab/figures/06_ultra_zoom_4ms.png)、[07_LR_channel_separation_spectrogram.png](file:///F:/oscilloscope/primer-lab/figures/07_LR_channel_separation_spectrogram.png)、[08_50ms_waveforms_1_2_4_globes.png](file:///F:/oscilloscope/primer-lab/figures/08_50ms_waveforms_1_2_4_globes.png)。

### 1.3 【实证】核心机制：正交光栅球体 + 加法二值方波/脉冲波空间复用（Minkowski 和多声部）

直接观察 `08_50ms_waveforms_1_2_4_globes.png` 并通过**数学反演实验**（脚本：[invert_globes_and_survey_sections.py](file:///F:/oscilloscope/primer-lab/invert_globes_and_survey_sections.py)）彻底证实了该现象的本质：

1. **单地球如何成声与成像（正交轴双声部光栅扫描）**：
   - $Y(t)$ 是一条基频 $f_0$（如 Bb1 = 58.3 Hz）的**曲面纬度扫描锯齿波**（自南极扫向北极再瞬间回扫），外加高频棋盘小方波纹波（约 $48f_0$）负责填涂交替黑白棋盘格；
   - $X(t)$ 是一条频率 $8f_0$（高三个八度的明亮主音锯齿波，如 Bb4 = 466 Hz）的**水平经度扫描锯齿波**，其包络受球面半径 $\sqrt{1 - (y/R)^2}$ 调制。
   - **00:40 → 00:43 的“横带展开成地球”**，在信号上就是**把 $Y$ 轴的低音锯齿波幅度从 0 平滑淡入**。

2. **1 球 → 2 球 → 4 球分裂机制（纯粹线性叠加二值方波/脉冲波！）**：
   - 在 XY 示波器中，向图形 $(x(t), y(t))$ 线性叠加一个独立音频信号 $(u(t), v(t))$，其视觉结果是两者的**闵可夫斯基和（Minkowski Sum）**（按光束驻留时间加权）：
     - 若叠加**正弦波或锯齿波**（驻留时间连续铺满整个区间 $[-A, +A]$），原图形会被连续拖影涂抹成模糊色带；
     - **但若叠加一个理想二值方波/脉冲波**（99.9% 的时间只停留在两个离散电平 $\{c_1, c_2\}$，电平翻转仅耗时 1–2 个采样点，在逆光束速度加权的 CRT 上几乎不可见），则集合 $G$ 与二点集 $\{c_1, c_2\}$ 的闵可夫斯基和严格等于**两个清晰无模糊的拷贝**：
       $$G \oplus \{c_1, c_2\} = (G + c_1) \cup (G + c_2)$$
   - **反演减除证明**（见 [09_inversion_proof_1_2_4_globes.png](file:///F:/oscilloscope/primer-lab/figures/09_inversion_proof_1_2_4_globes.png)）：
     - 对 **00:52.5（双球）** 的 $X(t)$ 拟合单一纯二值方波（$f = 147.03\text{ Hz}$，占空比 `49.5%`，电平 `−0.273 / +0.279`），该方波单独解释了 $X$ 声道 **83.0%** 的方差；**直接减去该方波后，两个带有互补缺失条纹的半残球体严丝合缝地拼合回一个完整、无条纹缺失的清晰单地球！**
     - 对 **00:58.0（四球）** 拟合 $X$ 方波（$116.64\text{ Hz}$，占空比 `49.0%`，解释 $X$ 方差 **81.7%**）与 $Y$ 脉冲波（$351.38\text{ Hz}$，占空比 **`24.5%`**，解释 $Y$ 方差 **64.8%**）：
       - 仅减去 $X$ 方波 $\implies$ **4 球精确坍缩为上下 2 球**；
       - 同时减去 $X$ 方波与 $Y$ 脉冲波 $\implies$ **4 球精确坍缩回 1 个完整无缺失的单地球！**
   - **声画同源的音乐学意义**：
     - 1→2 空间分裂 **同时就是** 在左声道淡入一个**高八度方波声部**（$2f_0$，纯奇次谐波，空心合成器音色）；
     - 2→4 空间分裂 **同时就是** 在右声道淡入一个**纯五度 25% 占空比脉冲波声部**（$6f_0$，兼含偶次谐波的明亮簧片音色；且 25% 占空比在视觉上使下排双球获 75% 驻留时间更亮、上排双球获 25% 驻留时间略暗，形成主次层次）；
     - $f_y / f_x = 351.38 / 116.64 = 3.0125$（微调偏离纯整数 3.000 约 +1.46 Hz），使原本静态缺失的水平扫描带以 1.46 Hz 平滑滚动，借助视觉暂留让人眼看到**四个完整的旋转球体**；
     - 01:00–01:07（[10_post_split_60_67s.png](file:///F:/oscilloscope/primer-lab/figures/10_post_split_60_67s.png)）进一步将多路脉冲波叠加到斜向轴并走和弦/琶音进行，使球体分裂成更复杂的空间舞动簇，随后幅度归零重新收敛为单球进入 Drop。

---

## 2. 核心发现二：成熟示波器音乐的五大声画合成范式（《Primer》全曲解剖）

通过对《Primer》全长 5:56 进行分段相关性 `Corr(L,R)`、直流偏移、瞬态检测、波形与点图解剖（脚本：[analyze_whole_primer_techniques.py](file:///F:/oscilloscope/primer-lab/analyze_whole_primer_techniques.py)、[dissect_drums_tdm_and_dots.py](file:///F:/oscilloscope/primer-lab/dissect_drums_tdm_and_dots.py)、[dissect_scatter_and_clouds.py](file:///F:/oscilloscope/primer-lab/dissect_scatter_and_clouds.py)），我们发现《Primer》并非依赖单一“纯线框描边”引擎，而是像电影剪辑一样在**五种互补的声画合成范式**间无缝切换与组合：

| 范式 | 《Primer》实证位置与证据图 | 信号结构与视觉表现 | 解决的音乐/视觉核心难题 |
|---|---|---|---|
| **1. 正交轴双声部光栅扫描** | `00:42–00:47`, `02:46.5` ([08](file:///F:/oscilloscope/primer-lab/figures/08_50ms_waveforms_1_2_4_globes.png), [12](file:///F:/oscilloscope/primer-lab/figures/12_whole_track_archetypes.png)) | $Y$ 走低音锯齿（$1f_0$），$X$ 走高八度扫线锯齿（$8f_0$），附加高频纹理纹波 | 单一几何物体自带**低音 + 高音 + 空气感**三层频段，打破单音线框单薄感 |
| **2. 二值方波/脉冲波 Minkowski 空间复用** | `00:48–01:07` ([09](file:///F:/oscilloscope/primer-lab/figures/09_inversion_proof_1_2_4_globes.png)) | 线性叠加离散二值方波/脉冲波 | **无模糊线性混音多声部和弦** + 1→2→4→N 几何克隆分裂 |
| **3. 帧内音频率时分复用（Audio-Rate TDM）** | `01:21.14` `"MARV"`+地球 ([17](file:///F:/oscilloscope/primer-lab/figures/17_tdm_text_and_dot_synthesis.png) Row 1) | 每 ~11.7 ms（~85 Hz）在两套完全无关轨迹间硬切换（0–4.8 ms 画文字 `"MARV"`，4.8–11.7 ms 画棋盘地球） | 同帧共存**任意异构物体**（文字+3D 球），音频产生 85 Hz 律动颗粒/AM 复合音色 |
| **4. 节拍级硬侧链分时门控（Macro Sidechain）** | `01:30–05:45` 全程 130 BPM ([11](file:///F:/oscilloscope/primer-lab/figures/11_whole_track_LR_metrics.png), [14](file:///F:/oscilloscope/primer-lab/figures/14_drums_03m15_03m31.png), [15](file:///F:/oscilloscope/primer-lab/figures/15_drums_04m00_04m16.png), [16](file:///F:/oscilloscope/primer-lab/figures/16_beat_filmstrip_247p85s.png)) | **核心破局点**：正拍 0–130 ms 彻底 Duck 掉图形，切换为近单声道真 EDM 底鼓（`Corr(L,R)=+0.99`，20–120 Hz 占 **96.0%** 能量，视觉为 45° 强冲击斜线闪光）；反拍 150–460 ms 切回纯正交 XY 图形（`Corr≈0.00`） | **彻底打破“真底鼓与清晰 3D 图形不可兼得”的死结**；既获俱乐部级低频冲击，又获经典 EDM 抽吸律动（pumping）与极净反拍画面 |
| **5. 阶梯微圆点阵 + 锚定式 1/f 粉红噪声** | `01:58` 点球、`02:27` 点阵、`02:36.8` 簇云、`04:34.4` 噪云 ([17](file:///F:/oscilloscope/primer-lab/figures/17_tdm_text_and_dot_synthesis.png) Row 2-3, [18](file:///F:/oscilloscope/primer-lab/figures/18_scatter_clouds_and_climax.png)) | 坐标呈阶梯跳变驻留，每点画极小高频圆（3–6 kHz，形成“大量散点”玻璃音色）；噪声绝非满幅白噪，而是**带通/1/f 滚降粉红噪**（8 kHz 以上低至 −35~−50 dB）并叠加在离散吸引子/簇中心上 | 解释了此前笔记中观察到的**“大量散点”与“不刺耳的立体噪声”**：既听感温暖细腻，又在视觉上呈星云簇而非全屏雪花 |

此外，在 `03:35.6` 等高能低音段（[18](file:///F:/oscilloscope/primer-lab/figures/18_scatter_clouds_and_climax.png) Row 2，`Corr=+0.96`），《Primer》**主动接纳并风格化利用**了传统强相关立体声贝斯形成的 45° 能量星云带，而非教条式地要求每一毫秒都是细线框。

---

## 3. 核心发现三：传统 EDM 制作体系能否迁移到示波器音乐？

### 3.1 【实证】12 组受控迁移性基准测试

我们构建了可复现的 12 组对照实验（脚本：[exp1_edm_transfer_benchmark.py](file:///F:/oscilloscope/primer-lab/exp1_edm_transfer_benchmark.py)，产出 12 份对比 WAV 于 `experiments/benchmark_wavs/` 及对比总图 [19_edm_transfer_benchmark.png](file:///F:/oscilloscope/primer-lab/figures/19_edm_transfer_benchmark.png)），以同一旋转棋盘球体为基准，定量测量视觉面积扩散度 `LitArea%` 与能量集中度 `Top2%E`（越接近 100% 越锐利，越低越糊）：

| 测试组 | EDM 传统手法 / 示波器替代方案 | LitArea% | Top2%E | Corr(L,R) | 实证视觉与声学结果 | 迁移结论 |
|---|---|---:|---:|---:|---|---|
| 1 | 基准：单棋盘球体（Y=73 Hz 锯齿, X=587 Hz 锯齿） | 0.69% | 100.0% | +0.011 | 清晰球体基准 | 基准 |
| 2 | 传统线性多轨混音：直接叠加 147 Hz 连续锯齿波 | 0.61% | 100.0% | +0.341 | **结构完全崩解**，球体被拉成斜向涂抹带 | **不可直接迁移** |
| 3 | 《Primer》方案：叠加 147 Hz 2:1 整数倍方波 | 0.58% | 100.0% | −0.348 | 清晰分裂为 **2 个球体**（带静态水平缺失条纹） | **示波器原生替代** |
| **4** | **拓展验证：非八度小三度+五度和弦方波（D2+F3+A3，微失谐）** | **1.10%** | **99.4%** | **+0.024** | **重大实证发现**：分裂为 **4 个完全填满、无缺失条纹的清晰球体**，同时发出完整 D 小三和弦！ | **可实现任意和弦进行** |
| 5 | 传统混音 EQ：60 Hz 4 阶 Butterworth 高通滤波 | 0.81% | 100.0% | −0.426 | **彻底毁形**：非线性相位/低频衰减引起方波平顶下垂（droop），双球拉成水平长拖影 | **严禁直接迁移** |
| 6 | 传统合成器滤波：1.8 kHz 4 阶 Butterworth 低通滤波 | 0.88% | 100.0% | −0.354 | 棋盘细节消失，原本不可见的 1 采样跳变变成**横贯屏幕的亮连接线与振铃环** | **不可直接迁移** |
| 7 | 传统立体声混响：20% 湿声算法混响 | **3.83%** | **73.8%** | −0.352 | 扩散式随机脉冲响应形成高斯模糊，双球完全糊成乱麻 | **不可直接迁移** |
| 8 | 传统底鼓混音：直接线性叠加 48 Hz 扫频底鼓 | 2.38% | 84.7% | +0.793 | 球体沿 45° 对角线剧烈来回拖影，失去轮廓 | **不可直接迁移** |
| **9** | **《Primer》迁移：硬侧链压缩（底鼓期间压低图形 96%）** | **1.57%** | **97.7%** | +0.952 | 干净利落的 45° 冲击闪光，反拍图形零污染 | **核心成功迁移** |
| **10** | **示波器原生探索：径向 AM 脉动** | 3.32% | 76.2% | +0.012 | 球体原地呼吸膨胀，无斜向拖影——但**数学上不产生 50 Hz 基频低音**，仅产旁瓣 | **仅适合视觉律动，无法替代真底鼓** |
| 11 | 传统母带削波：L/R 独立硬限幅（+10 dB 激励） | 0.44% | 99.8% | −0.422 | L/R 各自削平，把曲面球体压扁成**丑陋的方形盒壁** | **不可直接迁移**（须改用**径向矢量限幅**） |
| 12 | 成形粉红/带通微光噪声叠加（250–3000 Hz） | 4.72% | 69.2% | −0.323 | 虽有毛绒质感，但双球空间轮廓依然清晰可辨 | **低电平/门控下可迁移** |

### 3.2 结论：传统 EDM 体系的“可迁移层”与“不可迁移层”

- **完全可迁移（甚至决定作品听觉完成度）**：
  1. **宏观编曲与律动骨架**：BPM 网格（128–130 BPM）、张力铺垫（buildup）→ 落点爆发（drop）→ 间奏留白（breakdown）、和声进行、八分/十六分音符琶音与复节奏；
  2. **极端的硬侧链门控（Hard Sidechain Ducking）**：这是传统 EDM 与示波器视觉的“黄金接口”——用时间维度的分时独占，换取正拍 100% 俱乐部级低频打击乐与反拍 100% 锐利几何图形的双赢；
  3. **频谱能量分配理念**：确保 20–100 Hz 具备真实充沛的基频低频支撑（20–33%），而非把能量堆在刺耳的 2–8 kHz。
- **物理上不可直接迁移（必须替换为示波器原生算子）**：
  - 连续多轨线性叠加 $\implies$ 改用 **二值方波/脉冲波 Minkowski 和**（同形多声部和弦）或 **帧内音频率 TDM**（异构多物体）；
  - IIR 高通/低通 EQ 与扩散混响 $\implies$ 在**合成源头**直接控制几何平滑度、占空比与频谱斜率，避免事后非线性相位滤波破坏跳变沿与直流平台；
  - 独立 L/R 砖墙限幅器 $\implies$ 改用**径向矢量软限幅**（按极半径 $r = \sqrt{X^2+Y^2}$ 统一压缩，保角保圆）；
  - 传统单声道斜线底鼓（除主动追求斜闪风格外）$\implies$ 可进一步升级为本研究提出的**正交圆形冲击波底鼓** $(r(t)\cos\phi(t), r(t)\sin\phi(t))$：在单声道缩混下 $\frac{1}{\sqrt{2}}(\cos\phi+\sin\phi)=\sin(\phi+\pi/4)$ **零相位抵消（0 dB 损失）**，视觉则化为锐利扩缩的几何同心冲击环！

---

## 4. 原创合成实验验证：《Minkowski Etude》（45 s, 192 kHz）

为实证检验上述全部五项机制及其组合效果，我们在 `F:\oscilloscope\primer-lab` 从零编写了完全原创的 45 秒（24 小节，128 BPM，D 小调）示波器音乐实验作品 **`Minkowski Etude`**（合成与审计脚本：[exp2_minkowski_etude.py](file:///F:/oscilloscope/primer-lab/exp2_minkowski_etude.py)，独立 CRT 渲染脚本：[render_etude_mp4.py](file:///F:/oscilloscope/primer-lab/render_etude_mp4.py)）。

> **声画同源声明**：本实验产出的 [minkowski_etude.mp4](file:///F:/oscilloscope/primer-lab/experiments/minkowski_etude/minkowski_etude.mp4)（1080×1080, 60 fps, 45.000 s）**100% 直接读取 [minkowski_etude.wav](file:///F:/oscilloscope/primer-lab/experiments/minkowski_etude/minkowski_etude.wav) 的原始左右声道采样绘制**，未叠加任何音频外的隐藏几何路径或独立伴奏音轨。

### 4.1 作品结构与机制对应

- **Act I（00:00–00:07.5，Bars 0–3）**：横线展开成单旋转棋盘地球（正交双声部光栅扫描：Y 低音锯齿 + X 8× 高音扫线 + 棋盘纹波）。
- **Act II（00:07.5–00:18.75，Bars 4–9）**：**1 → 2 → 4 Minkowski 和弦分裂**：先通过 X 轴方波分裂出 2 球并引入八度方波声部，再通过 Y 轴脉冲波分裂出 4 球并进入非八度完整小三/大三和弦与八分音符琶音（D minor → Bb → Gm → A → Dm → Bb），配低电平带通反拍踩镲微光。
- **Act III（00:18.75–00:30.0，Bars 10–15）**：**128 BPM 硬侧链 EDM Drop**：展示两种底鼓范式对照——Bars 10–11 为**正交圆形冲击波底鼓**（46 Hz 真实超低频扫频 + 完整同心光环），Bars 12–15 交替使用 **《Primer》式 45° 斜闪底鼓** + 紧致反斜向成形军鼓爆发，反拍 4 地球精准回弹零拖影。
- **Act IV（00:30.0–00:37.5，Bars 16–19）**：**3D 阶梯微圆点阵星云**（24 顶点斐波那契球面 + 3.8 kHz 景深缩放发光微圆 + 粉红噪星云簇）切换至 **88 Hz 帧内音频率 TDM**（中心旋转 3D 八面体 + 外围 8 瓣波纹光环同帧共存）。
- **Act V（00:37.5–00:45.0，Bars 20–23）**：4 地球多声部和弦 + 全套律动高潮，随后 4 → 2 → 1 → 横线 → 熄灭收束。

### 4.2 【实证】迭代回归与问题修正记录（非局部微调，而是机制级修正）

在严格审查初版产出（[20_minkowski_etude_contact_sheet.png](file:///F:/oscilloscope/primer-lab/figures/20_minkowski_etude_contact_sheet.png) 与初版 MP4 抽帧）后，我们发现并修正了四处机制级问题：
1. **指数侧链泄露切碎底鼓光环**：初版使用指数包络 `1 - 0.92*exp(-t/48ms)`，导致底鼓头 30 ms 内已有 8%–50% 的四球方波跳变泄露叠加到底鼓圆环上，把同心圆切碎成虚线弧段。**回归修正**：改用与《Primer》实测一致的 **78 ms 平顶完全静音保持（flat-top hold, duck=0）+ 58 ms 平滑释放**，使圆形冲击波底鼓与斜闪底鼓均变为 100% 完整无断点的锐利图形（见 [22_minkowski_etude_v2_contact_sheet.png](file:///F:/oscilloscope/primer-lab/figures/22_minkowski_etude_v2_contact_sheet.png) `00:18.8`, `00:20.6`, `00:22.5`, `00:39.4`）。
2. **新发现“同频坍缩律（Correlated-Frequency Collapse）”**：初版在 `00:17.5` 琶音处 4 球意外退化为对角 2 球。溯源发现：当 X 轴方波琶音与 Y 轴脉冲波恰巧撞到**同一音高（F3 == F3）**时，两路方波同步翻转，四点闵可夫斯基和坍缩为仅剩两个对角点！**回归修正**：在和声与琶音编排中强制 X/Y 分裂声部保持独立和弦音程（避免同度碰撞），`00:17.5` 四球恢复清晰均衡。
3. **棋盘格填充密度**：按球径与扫线间距成比例缩放棋盘纹波幅度，提升四球缩小时的格子辨识度。
4. **实测 MP4 解码帧过暗修正**：直接抽帧校验初版 MP4 发现 1080p 像素面积扩散导致曝光偏暗；独立编写带双线性抗锯齿光束沉积与校准 HDR 曝光的 [render_etude_mp4.py](file:///F:/oscilloscope/primer-lab/render_etude_mp4.py) 重新渲染并抽帧复核，最终实际解码画面清晰明亮（见 [23_mp4_decoded_verification.png](file:///F:/oscilloscope/primer-lab/figures/23_mp4_decoded_verification.png)）。

---

## 5. 对当前项目（`Phase Shift`）的实证诊断与实质性创作指导

### 5.1 【事实】四方客观声学指标横向审计

脚本：[audit_compare_all.py](file:///F:/oscilloscope/primer-lab/audit_compare_all.py)

| 作品 | 采样率 | 时长 | RMS (dBFS) | 波峰因数 | L/R 平衡 | **20–100 Hz (超低/底鼓)** | **100–500 Hz (厚实中低)** | **500–2 kHz (中高频)** | **2–8 kHz (刺耳/临场)** | 8–20 kHz | >20 kHz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Primer Final.flac** | 192 kHz | 356.3 s | −15.0 | 15.0 dB | +0.18 dB | **33.0%** | **38.2%** | **17.8%** | **5.8%** | 1.3% | 0.39% |
| **Phase Shift v3.wav** | 48 kHz | 60.0 s | −19.7 | 13.5 dB | +0.73 dB | **3.6%** | 43.2% | **37.0%** | **16.1%** | 0.0% | 0.00% |
| **Phase Shift v4.wav** | 96 kHz | 72.0 s | −12.3 | 10.9 dB | +0.56 dB | **7.5%** | 35.8% | **38.7%** | **13.8%** | 2.0% | 0.48% |
| **Minkowski Etude v2** | 192 kHz | 45.0 s | −11.2 | 10.9 dB | +0.69 dB | **17.7%** | **54.8%** | **18.4%** | **3.7%** | 0.8% | 0.47% |

### 5.2 当前项目（v3 / v4）的结构性瓶颈诊断

结合源码阅读与上表数据，用户此前反馈的 [缺了一点感觉.txt](file:///F:/oscilloscope/%E7%BC%BA%E4%BA%86%E4%B8%80%E7%82%B9%E6%84%9F%E8%A7%89.txt)（“音乐单调、音色单纯、缺立体感与不刺耳噪声、缺鼓点、画面像音频可视化或出现很虚的线”）在信号层面得到了**完全精确的定位**：
1. **`Phase Shift v3` 的根因（传统线性混音陷阱）**：
   - 将传统 MIDI 键盘/长笛/贝斯/鼓组直接线性叠加在 48 kHz 描边线框上 $\implies$ 触发 Minkowski 涂抹产生“很虚的线/重影”；为了不彻底糊掉画面，伴奏与鼓组被迫压得很轻，导致 20–100 Hz 仅占 **3.6%**（不到《Primer》的九分之一），而 500 Hz–8 kHz 高达 **53.1%**（显得单薄刺耳）。
2. **`Phase Shift v4` 的根因（单音描边极端化陷阱）**：
   - 转向 100% 单声部闭合线框扫描（`scan_phase` 驱动单音高），为了不拖影而采用径向幅度调制模拟底鼓与贝斯（`xy * (1 + 0.075 * sin(kick_phase))`）。**数学上，乘法 AM 仅在 $f_{\text{scan}} \pm f_{\text{kick}}$ 产生旁瓣，根本不产生 50 Hz 真低音基频**——因此 v4 的 20–100 Hz 仍只有 **7.5%**，500 Hz–8 kHz 仍高达 **52.5%**；且打击乐使用未整形白噪 `next_rand()`、限幅使用独立 L/R `tanh`。

### 5.3 对项目下一代创作（如 `Phase Shift v5`）的实质性架构指导

1. **摆脱“全曲单一线框扫描器”范式，建立多引擎分时/复用合成架构**：
   - 至少整合四类原生发声体：① **正交双轴光栅/曲面载体**（自带低音+高音+质感）；② **Minkowski 二值方波/脉冲波和弦分裂器**（真正同时实现 3–4 声部和声进行与 1→2→4 空间群像，注意规避 X/Y 同频坍缩）；③ **帧内音频率 TDM 调度器**（实现文字/核心图腾与背景环境同帧共存）；④ **阶梯微圆点阵与 1/f 锚定粉红噪星云**（实现既高级又不刺耳的散点与空气感）。
2. **引入节拍级硬侧链门控 + 真实超低频打击乐**：
   - 放弃仅靠微弱径向 AM 伪装底鼓的做法；在律动段落大胆使用 **60–90 ms 平顶硬侧链 Ducking**，让位于 **真实 45–60 Hz 扫频底鼓**（可选《Primer》式 45° 强冲击闪光，或本研究验证的**正交圆形冲击波底鼓**以保持纯几何美学与 0 dB 单声道兼容性）。
3. **建立示波器专属频谱与母带防线**：
   - **采样率**：优先采用 **192 kHz**（或最低 96 kHz）以保证方波跳变沿与 TDM 瞬移无明显拖线；
   - **目标频谱包络参考**：20–500 Hz 占 **65–75%**（其中 20–100 Hz 占 **18–35%**），2–8 kHz 控制在 **4–8%** 以内消除刺耳感；
   - **母带禁区**：严禁对几何轨施加常规 IIR 高通/低通滤波、扩散混响与独立 L/R 砖墙削波；统一使用**径向矢量软限幅**，所有噪声打击乐必须先经带通/1/f 频谱整形再接入总线。

---

## 6. 可复现材料索引与未验证事项

### 关键脚本与产物清单（均位于 `F:\oscilloscope\primer-lab`）
- 核心工具库：[osc_tools.py](file:///F:/oscilloscope/primer-lab/osc_tools.py)
- 《Primer》分析脚本：[analyze_overview.py](file:///F:/oscilloscope/primer-lab/analyze_overview.py)、[dissect_globes.py](file:///F:/oscilloscope/primer-lab/dissect_globes.py)、[verify_globe_decomposition.py](file:///F:/oscilloscope/primer-lab/verify_globe_decomposition.py)、[invert_globes_and_survey_sections.py](file:///F:/oscilloscope/primer-lab/invert_globes_and_survey_sections.py)、[analyze_whole_primer_techniques.py](file:///F:/oscilloscope/primer-lab/analyze_whole_primer_techniques.py)、[dissect_drums_tdm_and_dots.py](file:///F:/oscilloscope/primer-lab/dissect_drums_tdm_and_dots.py)、[dissect_scatter_and_clouds.py](file:///F:/oscilloscope/primer-lab/dissect_scatter_and_clouds.py)
- EDM 迁移性基准实验：[exp1_edm_transfer_benchmark.py](file:///F:/oscilloscope/primer-lab/exp1_edm_transfer_benchmark.py)（输出 `experiments/benchmark_wavs/cond_01..12.wav` 与 [19_edm_transfer_benchmark.png](file:///F:/oscilloscope/primer-lab/figures/19_edm_transfer_benchmark.png)）
- 原创实验合成与渲染：[exp2_minkowski_etude.py](file:///F:/oscilloscope/primer-lab/exp2_minkowski_etude.py)、[render_etude_mp4.py](file:///F:/oscilloscope/primer-lab/render_etude_mp4.py)、[audit_compare_all.py](file:///F:/oscilloscope/primer-lab/audit_compare_all.py)
- 可试听、可观看成品：[minkowski_etude.wav](file:///F:/oscilloscope/primer-lab/experiments/minkowski_etude/minkowski_etude.wav)（192 kHz / 24-bit）、[minkowski_etude.mp4](file:///F:/oscilloscope/primer-lab/experiments/minkowski_etude/minkowski_etude.mp4)（1080×1080 @ 60 fps, 320 kbps AAC）

### 明确记录的未验证项与客观阻塞
1. **无人类实时听觉/动态观影回放**：本环境无物理声卡监听与连续 60 fps 肉眼动态回放能力。尽管全部频谱、波形、静态/逐帧解码画面、相位兼容性及跳变指标均经实证核验，但《Minkowski Etude》在真实耳机/音箱下的**主观耐听度、和声美感、侧链呼吸节奏感以及 60 fps 视觉暂留下的流畅度**仍需用户亲自试听与观看验收。
2. **真机模拟示波器硬件测试**：未接入物理 CRT 示波器与 DAC（不同声卡输出端的耦合电容充当 5–20 Hz 高通滤波器，可能会对极低频长占空比直流偏移引入轻微倾斜，而本实验所有方波/脉冲波频率均在 110–500 Hz 以上，远高于典型声卡耦合电容截止频率，理论上可良好兼容 AC 耦合声卡，但仍待真机实测验证）。
