# Presentation-Oriented Final Roadmap

日期：2026-06-01

## 0. 当前最终判断

经过 T1 / T2 多轮实验后，应该明确承认：

```text
training-free guidance 不能把本来拼不到一起的 OOD song pair 可靠变成可听转场。
```

最典型例子：

```text
T1: jishou_mushoku -> nijugoji_jounetsu
```

无论尝试：

```text
ILVR
FreeDoM
x_hat rhythm guidance
halfbeat gap sweep
bar-aligned prompt
gap-centered ILVR
drums-only / lowband pull
```

都没有稳定把它变成自然转场。根因大概率不是某个参数没调好，而是：

```text
AnyAccomp 对 OOD rhythm-critical pair 的生成能力有限；
training-free sampling-time controls 只能做局部 regularization，
不能替代模型本身的节奏/风格建模能力。
```

相反：

```text
T2: glow -> nijugoji_jounetsu
```

在最朴素的：

```text
15s A + 15s B
2s left prompt + 26s middle + 2s right prompt
prompt-only
```

已经能得到可听结果。ILVR / bar-align / gap-centered mask 反而不一定更好。

所以最终策略应该变成：

```text
主线：AnyAccomp native left/right prompt bridge infilling
展示：training-free controls + objective metrics / curves
定位：controls 不保证听感提升，但能可解释地改善某些数值一致性
```

---

## 1. 项目叙事重写

不要说：

```text
我们解决了 OOD 歌曲拼接。
```

应该说：

```text
We formulate music transition as prompt-conditioned accompaniment bridge infilling.
We use AnyAccomp native left/right prompts as the primary generation mechanism,
and study training-free sampling controls as measurable bridge regularizers.
```

中文版本：

```text
我们把歌曲串接建模为“带左右伴奏上下文的中间桥段补全”。
主方法是 AnyAccomp 原生 left/right prompt。
在此基础上，我们加入 training-free sampling-time controls，
并用客观曲线证明它们能改变/改善部分转场一致性指标。
```

核心贡献应该写成：

```text
1. Prompt-conditioned vocal medley bridge pipeline.
2. Training-free consistency controls: ILVR / FreeDoM / CFG schedule / SDEdit baselines.
3. Objective diagnostics: energy curve, edge discontinuity, lowband rhythm, prompt-edge consistency.
4. Empirical finding: prompt boundary and song compatibility dominate listening quality.
```

---

## 2. 默认 pipeline 应该是什么

最终默认 demo pipeline：

```text
1. separate vocals / instruments
2. manually or heuristically choose A end and B start
3. build 30s stitched vocal:
   A 15s + B 15s
4. build init accompaniment from separated stems
5. AnyAccomp native:
   left_prompt + generated_middle + right_prompt
6. mix vocal + generated accompaniment
7. export metrics / curves
```

默认不开：

```text
ILVR
FreeDoM
SDEdit
bar-aligned gap sweep
```

这些只作为 ablation / optional flags。

推荐主 demo：

```text
T2: glow 115.50s-130.50s -> nijugoji_jounetsu 2.72s-17.72s
```

推荐 limitation demo：

```text
T1: jishou_mushoku 78.69s-93.69s -> nijugoji_jounetsu 2.72s-17.72s
```

---

## 3. Prompt 长度新规则：4 beats

用户提出的规则是合理的：

```text
prompt 不应该固定 2s。
prompt 应该按音乐拍子取，比如 4 beats。
```

估计 perceived BPM：

```text
raw_bpm from beatgrid
if raw_bpm > 120:
    perceived_bpm = raw_bpm / 2
elif raw_bpm < 60:
    perceived_bpm = raw_bpm * 2  # optional，防止过慢估计
else:
    perceived_bpm = raw_bpm
```

prompt seconds：

```text
beat_seconds = 60 / perceived_bpm
prompt_seconds = 4 * beat_seconds
```

这样：

```text
60 BPM  -> 4 beats = 4.0s
90 BPM  -> 4 beats = 2.67s
120 BPM -> 4 beats = 2.0s
```

但用户直觉里“4 拍子大约 4-8s”更像是：

```text
4 perceived half-beats / 2 bars
```

因此建议保留两个模式：

```text
--prompt-unit beats
  prompt_seconds = 4 * 60 / perceived_bpm

--prompt-unit bars2
  1 bar = 2 * 60 / perceived_bpm
  prompt_seconds = 2 bars = 4 * 60 / perceived_bpm
```

为了和已有 AnyAccomp 成功经验兼容，最终建议：

```text
默认仍用 2s prompt。
报告实验里增加 4-beat prompt。
```

候选实验：

```text
P2s: fixed 2s + 26s + 2s
P4b: 4-beat prompt + remaining middle + 4-beat prompt
P8b: 8-beat prompt + remaining middle + 8-beat prompt
```

30s 总长时：

```text
middle_seconds = 30 - left_prompt_seconds - right_prompt_seconds
```

如果 prompt 过长：

```text
clamp each prompt to [2s, 8s]
middle must remain >= 14s
```

这正好符合：

```text
4~8 + 14~22 + 4~8 = 30
```

---

## 4. FreeDoM 最终版本：承担 ILVR 的部分任务

ILVR 的问题：

```text
在有 left/right prompt 的情况下，ILVR 听感影响偏弱；
强 ILVR 又可能让生成变闷、变小或变形。
```

因此可以把 ILVR 的“贴近原曲低频结构”任务转移一部分给 FreeDoM。

推荐新增/整理这些 loss：

### 4.1 Energy Curve Matching

目标：

```text
generated middle 的能量包络接近 init accompaniment middle
```

不要直接逐帧 mel MSE，而是对 smooth energy 做 loss：

```text
E_gen(t) = smooth(mean(abs(x_hat[:, :, low/mid/all bins])))
E_ref(t) = smooth(mean(abs(init_mel[:, :, same bins])))

L_energy = MSE(norm(E_gen), norm(E_ref))
```

分三个版本：

```text
fullband_energy
lowband_energy
midband_energy
```

### 4.2 Edge Continuity Loss

目标：

```text
transition middle 的左右边缘不要和 prompt energy 断裂太大。
```

由于 prompt 本身不更新，loss 只作用于 middle 的前后若干帧：

```text
L_left_edge  = |energy(middle first K frames) - energy(left_prompt last K frames)|
L_right_edge = |energy(middle last K frames) - energy(right_prompt first K frames)|
```

这个指标也适合展示：

```text
before/after short-time RMS discontinuity
```

### 4.3 Lowband Rhythm / Accent Loss

目标：

```text
不是强制复刻鼓点，而是让低频 energy accent 在 beat/reference 附近更合理。
```

两种 target：

```text
1. init accompaniment lowband onset curve
2. simple beat pulse target
```

但之前已经证明强 rhythm target 会难听，所以默认：

```text
weak weight
early/mid steps only
guidance/flow ratio clamp
```

推荐只作为 presentation metric，不作为默认主控制。

### 4.4 Anti-Silence / Anti-Collapse

防止 SDEdit / FreeDoM 造成伴奏变小：

```text
target_rms = init middle RMS 或 prompt edge RMS
L_silence = ReLU(0.5 * target_rms - generated_rms)^2
```

报告里必须放：

```text
generated RMS
mostly_silence flag
clipping fraction
```

### 4.5 Mel Statistics Preservation

防止 FreeDoM 把 mel 推到不可听区域：

```text
L_stats =
  |mean(x_hat) - mean(vanilla_or_init)| +
  |std(x_hat)  - std(vanilla_or_init)|
```

如果不想跑 vanilla 两次，可以用 init mel 统计做弱参考。

### 4.6 Guidance Ratio Clamp

保留现在已经发现有用的 debug：

```text
guidance_delta_norm / flow_delta_norm
```

默认建议：

```text
max ratio = 0.05 / 0.10 / 0.20
```

报告中展示：

```text
guidance/flow ratio curve
```

这能证明：

```text
我们不是乱拉模型，而是在控制采样轨迹扰动幅度。
```

---

## 5. 最后一轮 Training-Free 方法探索

可以再尝试，但要有边界。

### 5.1 推荐保留

| 方法 | 角色 | 原因 |
|---|---|---|
| Prompt-only | 主 baseline | 听感最稳 |
| ILVR light | weak consistency baseline | 数值上常能提升 energy corr / beat error |
| FreeDoM energy+edge | 主要 presentation method | 可解释，可画曲线 |
| SDEdit | negative/control | 容易能量异常，但可展示 tradeoff |
| CFG schedule | simple baseline | 工作量小，可被 prompt-only 踩 |

### 5.2 可以垂死探索

#### A. DPS-style x_hat guidance

不用再把它叫 FreeDoM，也可以写成：

```text
posterior-style guidance on estimated clean mel
```

只保留：

```text
energy / edge / anti-collapse
```

暂时不要再强 rhythm event target。

#### B. Reference-free smoothness / continuity prior

不依赖原曲，直接约束生成 middle：

```text
L_smooth_energy = smoothness(E_gen)
L_no_edge_jump = edge continuity
L_no_silence = anti silence
```

优点：

```text
不会强迫模型复制 OOD rhythm。
```

#### C. Multi-seed selection

这可能比任何 guidance 更实用：

```text
生成 N 个 seed
用 metrics 筛掉 silence / edge jump / low energy
保留最稳的 3 个给人听
```

这很 presentation-friendly：

```text
training-free sampling + automatic objective filtering
```

#### D. Prompt boundary sweep

已经证明 prompt boundary 很关键。最终报告可以把它作为工程发现：

```text
prompt boundary selection matters more than strong guidance.
```

推荐：

```text
固定 A/B cut
sweep left/right prompt seconds around 2s / 4beat
用 edge continuity + RMS + energy corr 排序
```

---

## 6. Metrics 设计：Proof of Work

目标不是证明一定听感更好，而是证明：

```text
controls measurably improve bridge consistency dimensions.
```

推荐指标分组：

### 6.1 Edge Smoothness

```text
left_edge_rms_jump
right_edge_rms_jump
left_edge_mel_distance
right_edge_mel_distance
edge_discontinuity_score
```

图：

```text
short-time RMS around left boundary
short-time RMS around right boundary
```

### 6.2 Energy Curve Match

```text
energy_corr_fullband
energy_corr_lowband
energy_mse_fullband
energy_mse_lowband
```

参考对象：

```text
init accompaniment middle
```

图：

```text
init vs generated energy curve
```

### 6.3 Rhythm / Accent Diagnostics

```text
lowband_onset_corr
accent_peak_distance
beat_phase_error
best_phase: downbeat / offbeat / halfbeat
```

注意解释：

```text
这些不是听感分数，只是 rhythm diagnostic。
```

### 6.4 Audio Health

```text
generated_rms
mixed_rms
mostly_silence
clipping_fraction
mel_mean
mel_std
mel_stats_drift
```

### 6.5 Composite Report Score

用于图表，不要称作 human score：

```text
score =
  + z(energy_corr)
  - z(edge_jump)
  - z(edge_mel_distance)
  - z(beat_error)
  - silence_penalty
  - clipping_penalty
  - mel_drift_penalty
```

---

## 7. 最后一轮 ablation 计划

固定 T2 为主：

```text
glow 115.50s-130.50s
-> nijugoji_jounetsu 2.72s-17.72s
```

固定 T1 为 limitation：

```text
jishou_mushoku 78.69s-93.69s
-> nijugoji_jounetsu 2.72s-17.72s
```

### 7.1 Prompt layout

```text
L0 fixed 2s:
  2 + 26 + 2

L1 4-beat prompt:
  prompt_seconds = clamp(4 beats, 2s, 8s)

L2 8-beat prompt:
  prompt_seconds = clamp(8 beats, 4s, 8s)
```

### 7.2 Method variants

| ID | Method | Purpose |
|---|---|---|
| M0 | prompt-only | strongest baseline |
| M1 | ILVR light | weak low-frequency consistency |
| M2 | FreeDoM energy-edge light | presentation method |
| M3 | FreeDoM energy-edge medium | stronger metric improvement |
| M4 | ILVR + FreeDoM energy-edge | combination |
| M5 | SDEdit t=0.20 | control / possible energy issue |
| M6 | multi-seed prompt-only best-of-4 | practical sampling baseline |

### 7.3 Expected conclusion

可能的最终结果：

```text
1. T2 prompt-only best listening.
2. ILVR / FreeDoM improve some curves, not necessarily listening.
3. T1 remains poor, showing OOD limitation.
4. Prompt length / boundary sweep matters more than heavy guidance.
5. Multi-seed selection is more practical than forcing rhythm guidance.
```

这反而是一个可信结论。

---

## 8. 实现顺序

### Step 1: Metrics first

新增或扩展：

```text
vocalbridge/bridge_metrics.py
scripts/08b_compute_bridge_metrics.py
```

补足：

```text
edge RMS jump
lowband/fullband energy corr
mel stats drift
composite score
combined plot
```

### Step 2: 4-beat prompt builder

新增一个稳定脚本，而不是继续污染实验脚本：

```text
scripts/build_prompt_bridge_candidate.py
```

支持：

```bash
--a-cut
--b-cut
--a-duration 15
--b-duration 15
--prompt-mode fixed_seconds|beats
--prompt-beats 4
--min-prompt-seconds 2
--max-prompt-seconds 8
--total-seconds 30
```

### Step 3: FreeDoM energy-edge presets

在 `06_generate_accompaniment.py` 或实验脚本中整理 preset：

```text
freedom_energy_edge_light
freedom_energy_edge_medium
ilvr_light
ilvr_freedom_energy_edge
```

### Step 4: Final ablation runner

新增：

```text
scripts/run_final_presentation_ablation.py
```

输出：

```text
outputs/experiments/final_presentation_ablation/
  T1_jishou_to_jounetsu/
  T2_glow_to_jounetsu/
  summary_metrics.csv
  combined_metrics.png
  report_assets/
```

---

## 9. 报告最终措辞

建议最终写法：

```text
Our strongest listening baseline is the native left/right prompt infilling mode.
Training-free controls such as ILVR and FreeDoM do not reliably solve OOD song-pair
compatibility, but they provide measurable control over bridge consistency,
including energy-envelope matching and edge smoothness.
```

中文：

```text
最强听感 baseline 是 AnyAccomp 原生 left/right prompt。
ILVR / FreeDoM 不能可靠解决 OOD 歌曲对的可拼接性，
但它们能在无需训练的条件下，对转场的能量包络、边界平滑度等指标产生可测控制。
```

这比硬吹“听感显著提升”更可信，也更容易通过实验图表支撑。

