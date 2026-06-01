# Rhythm Guidance 回撤与可听性改进计划

日期：2026-06-01

## 0. 省流

最新实验说明一件事已经成立：

```text
guidance 不是完全无效。
当使用 normalized gradient / 更大的 eta 时，它确实能强行改变生成结果。
```

但同时也暴露出更关键的问题：

```text
现在的强 guidance 会把 mel 推到“指标上像目标、听感上不像音乐”的区域。
也就是说，控制力够了，但它离 AnyAccomp 的可听生成流形太远。
```

所以下一轮不应该继续加大 guidance，而应该回撤到：

```text
ILVR light / prompt-only 的可听 prior
+ 轻量 rhythm/accent guidance
+ 低频 energy 曲线约束
+ mel 统计 / prior-preservation 约束
+ guidance/flow ratio 上限
```

目标不是把 `target_corr` 做到最高，而是找到一个可听的折中点：

```text
节奏相关性比 baseline 有明显提升；
低频 energy 不反向；
RMS 不塌陷、不爆炸；
听感上仍然像 AnyAccomp 生成的伴奏，而不是 adversarial mel。
```

---

## 1. 当前代码状态理解

相关主文件：

```text
vocalbridge/anyaccomp_edit.py
vocalbridge/anyaccomp_backend.py
vocalbridge/candidate_generation.py
scripts/06_generate_accompaniment.py
scripts/run_xhat_rhythm_guidance_experiment.py
scripts/run_accent_rhythm_guidance_experiment.py
```

目前 `anyaccomp_edit.py` 已有这些能力：

```text
edit modes:
  none / sdedit / repaint / hybrid / ilvr / freedom / energy_guided / ilvr_freedom

FreeDoM target space:
  xt / x_hat

rhythm loss:
  mse / event

normalized guidance:
  freedom_normalize_guidance=True
  freedom_eta controls guidance magnitude relative to flow_delta
```

关键逻辑是：

```python
flow_norm = ||flow_delta||
grad_norm = ||grad||
guidance_delta = eta * flow_norm * grad / grad_norm
```

这解决了之前 `freedom_scale` 绝对值太小的问题。之前 scale 的梯度量级只有 flow 的 `1e-4` 左右，几乎不可能改变采样轨迹。

---

## 2. 实验证据复盘

### 2.1 fixed half-beat target：能控制，但不保真

输出目录：

```text
outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858/
  xhat_halfbeat_norm_guidance_2s/
```

核心结果：

| variant | rhythm target corr | lowband energy corr | 结论 |
|---|---:|---:|---|
| X3 x_hat MSE medium | 0.342 | -0.148 | target 很高，但 energy 反向，听感风险最大 |
| X2 x_hat MSE light | 0.282 | -0.030 | target 明显提升，但仍不保原曲低频轮廓 |
| X4 x_hat event light | 0.180 | 0.055 | 比较温和，但提升有限 |
| X0 ILVR baseline | -0.014 | 0.120 | rhythm 不对，但 energy 更自然 |

结论：

```text
fixed rhythm target 会把模型往“像节拍器”的方向推；
它能证明控制有效，但不是最终可听方案。
```

### 2.2 accent / init target：metric 更像原曲，但仍可能难听

输出目录：

```text
outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858/
  xhat_accent_norm_guidance_2s/
```

核心结果：

| variant | lowband energy corr | 结论 |
|---|---:|---|
| A4 continuous lowband onset | 0.784 | 指标很强，但很可能过度贴低频轨迹 |
| A2 accent medium | 0.223 | 比 baseline 明显好，可能是更合理折中 |
| A1 accent light | 0.221 | 和 A2 接近，力度更安全 |
| A3 accent strong-safe | 0.247 | 能量相关略高，但不一定更好听 |
| A0 baseline | 0.120 | 可听 prior 更可靠 |

结论：

```text
continuous lowband onset 可以把曲线做得很好看，
但它可能是在复制/扭曲低频能量，不等于生成了可听鼓组。

accent light / medium 更值得作为下一轮起点。
```

---

## 3. 为什么“有效但难听”

### 3.1 guidance 目标太单一

如果只最大化 rhythm / onset target，模型会找到一种投机解：

```text
在 mel 低频里制造目标峰值；
但不保证这些峰值对应自然鼓声；
也不保证中高频、和声、空间感、vocoder 友好性仍然正常。
```

这就是典型的 objective hacking：

```text
metric 对了，音乐错了。
```

### 3.2 x_hat guidance 仍可能把 xt 推离模型轨迹

`x_hat` 比 `xt` 更合理，因为 rhythm loss 应该看 clean mel estimate。但梯度最终仍然回传到 `xt`。如果 eta 太大，采样点会偏离模型本来要走的 flow 轨迹。

结果可能是：

```text
下一步模型 velocity 在一个 OOD xt 上预测；
预测开始不稳定；
vocoder 收到不自然 mel；
最后听感变成噪、空、闷、薄或者节奏硬块。
```

### 3.3 low-band onset 不是鼓声本身

低频 onset 曲线只描述：

```text
某些低频 mel bin 的能量上升时间。
```

它不描述：

```text
kick 的谱形；
snare / hat 的瞬态；
鼓组和贝斯的互补；
混音动态；
和声/音色是否自然。
```

所以只用 low-band onset 做强 guidance，可能生成“像低频脉冲的东西”，但不是音乐里的鼓点。

---

## 4. 下一轮设计原则

### 4.1 不再追求最高 rhythm corr

下一轮 ranking 不应该按单一相关性排序。推荐综合判断：

```text
可听优先：
  no silence
  no clipping
  RMS 接近 baseline
  mel mean/std 不大幅漂移
  energy corr 不为负
  rhythm/accent corr 比 baseline 有提升
```

推荐硬阈值：

```text
generated_rms_mean 在 baseline 的 0.8x - 1.25x 内
lowband_energy_corr >= baseline 或至少 >= 0
mel_std_drift 不超过 20%-30%
guidance/flow ratio 不长期超过 0.1
```

### 4.2 rhythm guidance 只做弱目标

下一轮使用：

```text
accent target > fixed click target
event loss > global MSE
small eta > large eta
early/mid only > full sampling
```

初始建议：

```text
eta = 0.03 / 0.05 / 0.08 / 0.10
pull_until_t = 0.35 或 0.45
rhythm_weight = 0.5 - 1.0
accent_non_target_weight = 0.02 - 0.05
```

### 4.3 把低频 energy 曲线加回来

这次用户明确指出“比如说把低频 energy 曲线生成 loss 等加回来”。这是合理的，因为之前强 rhythm target 的问题之一就是：

```text
target_corr 上升，但 lowband energy corr 变差甚至为负。
```

下一轮应该把 objective 改成：

```text
L = w_accent * L_accent
  + w_low_energy * L_lowband_energy_curve
  + w_edge * L_edge
  + w_silence * L_anti_silence
  + w_prior * L_prior_preserve
  + w_stat * L_mel_stats
```

重点不是让每个 loss 都强，而是让 rhythm loss 不能独自把音频带崩。

### 4.4 加 prior-preservation

需要一个明确的“别离模型原路线太远”的约束。可以有两种低风险做法：

1. flow-ratio clamp：

```text
||guidance_delta|| <= max_ratio * ||flow_delta||
```

推荐：

```text
max_ratio = 0.03 / 0.05 / 0.10
```

2. clean estimate prior：

```text
L_prior = MSE(x_hat_guided, stopgrad(x_hat_prior))
```

其中 `x_hat_prior` 是同一步未经 guidance 的 clean estimate。这个 loss 不追原曲，只防止 guidance 把 mel 拉到怪区域。

### 4.5 只引导低频子空间，不碰全频

当前 rhythm/accent loss 虽然主要读 low-band，但梯度仍可能通过 normalize / energy 操作影响整个 `xt`。下一轮可以考虑显式 mask gradient：

```text
只允许低频 bins 的 gradient 更新；
中高频继续交给 AnyAccomp prior。
```

这应该比全频强拉更可听。

---

## 5. 建议的实现增量

先不要大改 sampler。下一步如果要实现，建议只加这些低风险参数：

```text
--freedom-guidance-max-ratio
--freedom-eta-schedule constant|linear_down|cosine_down
--freedom-eta-min
--freedom-lowband-energy-weight
--freedom-prior-preserve-weight
--freedom-mel-stat-weight
--freedom-lowband-grad-only
```

默认全部关闭或保持旧行为，避免破坏现有 pipeline。

### 5.1 guidance max ratio

在 normalized guidance 后再 clamp：

```python
raw_delta = eta * flow_norm * grad / grad_norm
delta_norm = ||raw_delta||
max_norm = max_ratio * flow_norm
delta = raw_delta * min(1, max_norm / delta_norm)
```

这个比直接调小 eta 更稳，因为不同 step 的 gradient norm 会变。

### 5.2 lowband energy curve loss

新增或复用现有 energy loss，但只看低频：

```text
lowband_bins = 32
curve = temporal_downup(mean(abs(x[:, :, :bins])), factor=16)
loss = MSE(norm(curve), norm(init_curve))
```

注意它应该是“保底约束”，不是主导项。

推荐权重：

```text
lowband_energy_weight = 0.2 / 0.5 / 1.0
```

### 5.3 mel statistics regularizer

统计量可以简单做：

```text
mean(x_hat), std(x_hat), lowband_std, highband_std
```

约束它们不要偏离 baseline / init mel 太多。

第一版可以只记录 metric，不进 loss。确认漂移明显后再加入 loss。

### 5.4 lowband-only gradient

如果开启：

```python
grad[:, :, lowband_bins:] = 0
```

这样 rhythm guidance 只改低频，中高频音色由模型生成。

这可能是“控制节奏但保持可听”的关键。

---

## 6. 下一轮实验矩阵

固定对象：

```text
T1: jishou_mushoku 78.69s-93.69s -> nijugoji_jounetsu 2.72s-17.72s
layout: 2s left_prompt + 26s xt + 2s right_prompt
gap: 0s
seed: 0
baseline: ILVR light + native left/right prompt
```

建议新实验命名为：

```text
outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858/
  xhat_guidance_backoff_listenable_2s/
```

| ID | 目的 | 参数 |
|---|---|---|
| B0 | 可听 baseline | ILVR light |
| B1 | 极轻 accent | eta=0.03, accent/event, lowband_energy=0.5, max_ratio=0.05 |
| B2 | 轻 accent | eta=0.05, accent/event, lowband_energy=0.5, max_ratio=0.08 |
| B3 | 中 accent 有保护 | eta=0.08, accent/event, lowband_energy=1.0, prior=0.1, max_ratio=0.10 |
| B4 | continuous lowband 回撤 | eta=0.03, lowband_onset=0.5, lowband_energy=1.0, cutoff=0.35 |
| B5 | fixed halfbeat 保守版 | eta=0.03, rhythm MSE, lowband_energy=1.0, max_ratio=0.05 |
| B6 | lowband-only gradient | B2 + lowband_grad_only=True |

预期：

```text
B1/B2 可能最可听；
B3 可能开始有 artifact；
B4 指标会好看但要警惕听感；
B5 主要验证 fixed click target 是否天然不适合；
B6 如果成功，说明“别动中高频”是关键。
```

---

## 7. 新 metrics / 报告要求

下一轮不要只看 `target_corr`。每个 variant 至少保存：

```text
aside_lowband_onset_corr_init
aside_rhythm_target_corr
aside_lowband_energy_corr
generated_rms_mean
clipping_fraction
mostly_silence
mel_mean
mel_std
mel_mean_drift_vs_baseline
mel_std_drift_vs_baseline
mean_guidance_flow_ratio
max_guidance_flow_ratio
```

曲线：

```text
generated_vs_init_lowband_energy.png
generated_vs_init_lowband_onset.png
guidance_flow_ratio_curve.png
mel_stats_bar.png
```

听感排序时优先看：

```text
1. 是否还是音乐
2. A-side 鼓点是否略更稳
3. 低频是否不糊、不炸、不空
4. B-side 进入是否没有被破坏
```

---

## 8. 结论

当前阶段的结论不是“guidance 失败”，而是更精确：

```text
强 guidance 已证明可控性；
但没有 listenability constraint 时，它会生成不可听的 adversarial mel。
```

下一步应该把研究叙事从：

```text
how to maximize rhythm metric
```

改成：

```text
how to trade off rhythm controllability and generative-prior listenability
```

工程上最值得优先做的是：

```text
1. guidance/flow ratio clamp
2. lowband energy curve loss
3. lowband-only gradient
4. mel statistics / prior-preservation metric
5. 小 eta 回撤实验
```

如果这一轮仍然不能得到可听提升，则可以把结论写成项目局限：

```text
AnyAccomp native prompt 可以做风格 continuation；
training-free guidance 可以改变 objective rhythm metrics；
但对于 OOD rhythm-critical drum motif，缺少显式节奏条件训练时，很难稳定地产生自然鼓组。
```

---

## 9. 第一轮 backoff 实验记录

运行时间：2026-06-01

本轮已经按上面的“回撤到可听 prior”思路实现了第一批控制：

```text
1. normalized guidance 的 eta schedule
2. guidance/flow max ratio clamp
3. low-band energy curve loss
4. low-band-only gradient 选项
5. x_hat + accent / lowband / halfbeat 的保守矩阵
```

代码入口：

```text
vocalbridge/anyaccomp_edit.py
vocalbridge/anyaccomp_backend.py
vocalbridge/candidate_generation.py
scripts/06_generate_accompaniment.py
scripts/run_guidance_backoff_experiment.py
```

实验输出：

```text
outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858/
  xhat_guidance_backoff_listenable_2s/
    ranked_backoff_metrics.csv
    backoff_metric_summary.png
```

每个 variant 都有：

```text
B*/mixed_transition.mp3
B*/generated_accompaniment.mp3
B*/aside_rhythm_metrics/metrics.json
```

### 9.1 本轮 variants

| ID | 目的 |
|---|---|
| B0 | ILVR light baseline |
| B1 | tiny accent + lowband energy + clamp |
| B2 | light accent + lowband energy + clamp |
| B3 | medium accent + stronger lowband energy + clamp |
| B4 | continuous lowband onset 的回撤版 |
| B5 | halfbeat rhythm target 的保守版 |
| B6 | B2 + lowband-only gradient |

### 9.2 指标摘要

| ID | lowband energy corr | init onset corr | target corr | RMS | 初步判断 |
|---|---:|---:|---:|---:|---|
| B0 | 0.120 | 0.046 | -0.014 | 0.119 | baseline，可听 prior |
| B1 | 0.117 | 0.045 | -0.012 | 0.116 | 太弱，几乎没动 |
| B2 | 0.121 | 0.042 | -0.015 | 0.095 | energy 持平但 RMS 下降 |
| B3 | 0.180 | 0.048 | -0.048 | 0.100 | energy 提升最大，但可能更保守/变小 |
| B4 | 0.132 | 0.059 | -0.017 | 0.118 | onset 提升最多，RMS 接近 baseline |
| B5 | 0.121 | 0.046 | -0.009 | 0.108 | fixed halfbeat 仍不明显 |
| B6 | 0.131 | 0.049 | 0.001 | 0.100 | lowband-only 是较稳折中 |

### 9.3 目前读法

这轮和前一轮强 guidance 的区别很明显：

```text
强 guidance:
  target/onset 指标可以推很高，但听感容易坏。

backoff guidance:
  指标提升很小，但 RMS / energy 没有明显崩掉。
```

如果只看指标，最值得听的是：

```text
B4 continuous_lowband_backoff
  onset corr 最高，RMS 接近 baseline。

B3 accent_medium_energy_clamped
  lowband energy corr 最高，但 RMS 比 baseline 低。

B6 accent_light_lowband_grad_only
  指标温和，理论上对中高频破坏最小。
```

### 9.4 下一步建议

下一轮不要再回到大 eta。建议用户先听：

```text
B0_ilvr_light_baseline/mixed_transition.mp3
B3_accent_medium_energy_clamped/mixed_transition.mp3
B4_continuous_lowband_backoff/mixed_transition.mp3
B6_accent_light_lowband_grad_only/mixed_transition.mp3
```

如果 B4 或 B6 听感没有明显变差，就继续围绕它们做小范围搜索：

```text
B4':
  eta = 0.02 / 0.03 / 0.04
  lowband_onset_weight = 0.3 / 0.5 / 0.7
  lowband_energy_weight = 0.8 / 1.0

B6':
  eta = 0.04 / 0.05 / 0.06
  accent_weight = 0.6 / 0.8 / 1.0
  lowband_grad_only = true
```

如果 B3/B4/B6 都听不出节奏改善，说明当前 mel-level training-free guidance 的可听控制空间很窄；下一阶段应转向更明确的 rhythm-conditioned scaffold 或显式鼓/低频条件模型，而不是继续调 FreeDoM 参数。

---

## 10. 第二轮 C 组 refinement

运行时间：2026-06-01

这轮主要修补第一轮的两个缺口：

```text
1. 记录实际 guidance/flow ratio，而不是只看配置里的 eta。
2. 围绕 B4 / B6 做更轻量的小范围搜索。
```

新增 debug 输出：

```text
sample_00/edit/guidance_debug_ilvr_freedom.json
sample_00/edit/guidance_flow_ratio_ilvr_freedom.png
sample_00/edit/raw_guidance_flow_ratio_ilvr_freedom.png
```

实验输出：

```text
outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858/
  xhat_guidance_backoff_refine_2s/
    ranked_refine_metrics.csv
    refine_metric_summary.png
```

### 10.1 C 组 variants

| ID | 目的 |
|---|---|
| C0 | ILVR light baseline |
| C1 | continuous lowband onset tiny |
| C2 | continuous lowband onset light |
| C3 | continuous lowband onset medium |
| C4 | accent lowband-only tiny |
| C5 | accent lowband-only light |
| C6 | accent lowband-only medium |

### 10.2 指标摘要

| ID | lowband energy corr | init onset corr | target corr | RMS | mean ratio | 初步判断 |
|---|---:|---:|---:|---:|---:|---|
| C0 | 0.120 | 0.046 | -0.014 | 0.119 | 0.000 | baseline |
| C1 | 0.121 | 0.054 | -0.008 | 0.102 | 0.018 | 很轻，onset 有小提升 |
| C2 | 0.126 | 0.055 | -0.014 | 0.119 | 0.027 | 当前最像“安全提升” |
| C3 | 0.137 | 0.053 | -0.018 | 0.114 | 0.036 | energy 提升更明显，仍较安全 |
| C4 | 0.124 | 0.043 | -0.003 | 0.111 | 0.035 | lowband-only tiny，onset 不明显 |
| C5 | 0.129 | 0.048 | 0.001 | 0.102 | 0.044 | lowband-only light，target 稍好 |
| C6 | 0.133 | 0.044 | -0.002 | 0.095 | 0.053 | 控制更强但 RMS 下降 |

### 10.3 读法

这轮的实际 guidance/flow ratio 都在可控范围内：

```text
C1 mean ratio ≈ 0.018
C2 mean ratio ≈ 0.027
C3 mean ratio ≈ 0.036
C5 mean ratio ≈ 0.044
C6 mean ratio ≈ 0.053
```

这比之前强 guidance 更适合听感筛选。指标上目前最值得听的是：

```text
C2_continuous_onset_light/mixed_transition.mp3
C3_continuous_onset_medium/mixed_transition.mp3
C5_accent_lowband_only_light/mixed_transition.mp3
```

其中：

```text
C2:
  RMS 几乎等于 baseline，onset/energy 都略升。
  如果听感没有坏，可能是下一轮默认点。

C3:
  energy corr 更高，RMS 稍低但仍可接受。
  如果听感更稳，可以作为 slightly stronger preset。

C5:
  lowband-only gradient 对中高频干扰理论上最小。
  如果 C2/C3 仍有 artifact，优先听 C5。
```

### 10.4 下一步

用户听完后，如果 C2/C3/C5 有一个明显不坏，就做 seed 1/2 confirmation：

```text
C2 seed 1/2
C3 seed 1/2
C5 seed 1/2
```

如果三者都没听出改善，则下一步不要再微调 eta，而应该测试两个更结构化的方向：

```text
1. 用 A-side init 的 lowband energy curve 做更平滑的 envelope target，
   不再强调 onset peak。

2. 做 latent rhythm scaffold：
   click / pulse 不混入最终音频，只作为 lowband mel target。
```

---

## 11. Seed 1/2 confirmation 与当前推荐

运行时间：2026-06-01

### 11.1 重要修正

第一次 confirmation 的 `seed_01/seed_02` 结果不可用，因为发现一个路径推断 bug：

```text
AnyAccomp edit wrapper 用 sample_dir.parent.parent.parent 推 session_dir；
当实验目录多了 seed_01/seed_02 一层时，会错误地把 confirmation root 当 session；
于是找不到 separation/A/drums.wav，触发 fallback synth。
```

已经修复为向上搜索真实 session root：

```text
包含 separation/A 和 separation/B 的上级目录才是 session_dir。
```

真实 confirmation 输出使用：

```text
outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858/
  xhat_guidance_backoff_refine_confirm_2s/
    seed_01_rerun/
    seed_02_rerun/
```

聚合文件：

```text
xhat_guidance_backoff_refine_confirm_2s/confirmation_aggregate_rerun.csv
xhat_guidance_backoff_refine_confirm_2s/confirmation_by_seed_rerun.csv
xhat_guidance_backoff_refine_confirm_2s/confirmation_summary_rerun.png
```

### 11.2 三 seed 聚合

包含 seed 0 / 1 / 2，且全部是真实 AnyAccomp 输出，不含 fallback。

| ID | preset | energy mean | energy min | onset mean | onset min | RMS mean | mean ratio | 判断 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| C2 | continuous_onset_light | 0.370 | 0.126 | 0.359 | 0.055 | 0.116 | 0.027 | 当前最稳，推荐默认 |
| C3 | continuous_onset_medium | 0.329 | 0.137 | 0.289 | 0.053 | 0.119 | 0.036 | 稍强，但不如 C2 稳 |
| C5 | accent_lowband_only_light | 0.367 | 0.129 | 0.341 | 0.048 | 0.112 | 0.044 | 控制稳，中高频干扰理论更小 |

### 11.3 目前推荐

当前最值得进入 pipeline / demo preset 的是：

```text
C2 continuous_onset_light
```

原因：

```text
1. 三个 seed 的 lowband energy / onset 平均提升明显。
2. RMS mean = 0.116，接近 baseline，不像强 guidance 那样音量或质感崩掉。
3. mean guidance/flow ratio ≈ 0.027，很轻，理论上不容易离开模型流形。
4. energy min / onset min 不是最高，但没有 fallback 或 silence 问题。
```

可以作为 “rhythm-aligned but listenable” 的第一版推荐 preset：

```text
edit_modes = ilvr_freedom
target_space = x_hat
eta = 0.03
eta_schedule = cosine_down
guidance_max_ratio = 0.05
until_t = 0.35
lowband_energy_weight = 1.0
lowband_onset_weight = 0.5
accent_weight = 0.0
lowband_grad_only = false
ILVR light:
  lambda_max = 0.08
  lambda_min = 0.01
  beta = 1.5
  pull_until_t = 0.5
```

备选 preset：

```text
C5 accent_lowband_only_light
```

适合用于听感对比，因为它只允许 low-band gradient 直接修改，理论上更少破坏中高频 texture：

```text
eta = 0.05
guidance_max_ratio = 0.08
until_t = 0.40
lowband_energy_weight = 0.5
accent_weight = 0.8
lowband_grad_only = true
```

### 11.4 后续迭代方向

下一步应该把 C2 作为默认候选，做两件事：

```text
1. 用 C2 在另一个测试对象 T2 上跑 confirmation：
   glow -> nijugoji_jounetsu

2. 如果 T2 也不坏，把 C2 参数接入 README / demo command，
   作为 training-free rhythm guidance 的推荐模式。
```

如果听感上 C2 仍然不稳定，则不要继续加大 C2，而是用 C5 做保守替代。

---

## 12. Prompt 边界与 drums-only target 两个新猜想

运行时间：2026-06-01

用户提出两个新猜想：

```text
1. prompt 剪裁边界如果卡在第一拍重音附近，可能会让模型接续错相位。
2. 与其用 full instrumental target，不如直接用 drums stem 的低频作为 guidance target；
   边缘 pull 强，中间 pull 弱，以维持左右两边原曲节奏。
```

### 12.1 Prompt 边界检查

当前 T1 candidate：

```text
A phrase: 78.69s - 93.69s
left_prompt_seconds = 2.0
prompt -> xt 边界绝对时间 = 80.69s
```

A beat grid：

```text
bpm = 117.45
nearest beat before boundary = 80.457s
nearest beat after boundary  = 80.945s
```

也就是说：

```text
80.69s 距离前一拍约 0.233s，距离后一拍约 0.255s；
它接近半拍中间，不在明确重音/beat 上。
```

这支持第一个猜想：`2.0s` prompt 边界可能确实处在不利相位。

### 12.2 Prompt 边界 sweep

在 C2 preset 下，只改 left prompt 边界：

```text
left=1.767s  -> 对齐前一个 beat 附近
left=2.255s  -> 对齐后一个 beat 附近
right=2.0s
```

输出：

```text
outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858/
  prompt_boundary_sweep_c2/
    left_1p77/C2_continuous_onset_light/mixed_transition.mp3
    left_2p25/C2_continuous_onset_light/mixed_transition.mp3
    prompt_and_drums_hypothesis_summary.png
```

指标：

| Variant | lowband energy corr | lowband onset corr | RMS |
|---|---:|---:|---:|
| C2 left=2.00 | 0.126 | 0.055 | 0.119 |
| C2 left=1.77 | 0.316 | 0.370 | 0.091 |
| C2 left=2.25 | 0.537 | 0.460 | 0.114 |

结论：

```text
prompt 边界相位比 FreeDoM 参数更重要。
left=2.25 的指标大幅提升，同时 RMS 基本保持。
这个方向比继续改 guidance loss 更有希望。
```

下一步应把 prompt 边界从固定秒数改为：

```text
先给 nominal prompt seconds；
再 snap 到附近 beat / downbeat / accent；
优先保证 prompt->xt 边界和 right_prompt 起点落在清晰 beat 相位。
```

### 12.3 Drums-only lowband pull

实现了一个实验路径：

```text
init_mel:
  仍然来自 drums + bass + other，用于 left/right prompt 和 ILVR。

freedom_target_mel:
  可以单独来自指定 stems，例如 drums。

新增参数：
  --freedom-target-stems drums
  --freedom-playback-edge-weight
  --freedom-playback-edge-alpha
```

D 组输出：

```text
outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858/
  drums_lowband_pull_2s/
    D*/mixed_transition.mp3
    D*/sample_00/edit/freedom_target_audio.wav
    ranked_drums_pull_metrics.csv
    ranked_drums_pull_metrics_with_target.csv
```

D 组 seed0 指标：

| Variant | target | edge weight | energy corr vs init | onset corr vs init | RMS |
|---|---|---:|---:|---:|---:|
| D0 | full instrumental | 0 | 0.131 | 0.056 | 0.122 |
| D1 | drums | 2 | 0.115 | 0.043 | 0.114 |
| D2 | drums | 4 | 0.117 | 0.046 | 0.124 |
| D3 | drums accent | 4 | 0.118 | 0.041 | 0.123 |
| D4 | drums energy only | 6 | 0.112 | 0.042 | 0.111 |

额外检查：即使用 drums target 自己计算 corr，D1-D4 也没有比 D0 更好。

结论：

```text
drums-only target 这个猜想在当前 mel-level guidance 下不成立。
原因可能是 drums stem 的 mel 目标太稀疏/分离 artifact 太多，
或者 AnyAccomp 的伴奏空间不是“按 drums stem 复刻低频 transient”的空间。
```

更重要的是：prompt 边界 sweep 的收益远大于 drums-only pull。

### 12.4 当前推荐下一步

新的优先级：

```text
1. 先做 beat-snapped prompt boundary。
2. 用 C2 preset 作为 guidance。
3. 暂时不要继续强化 drums-only pull。
```

最值得听的文件：

```text
prompt_boundary_sweep_c2/left_2p25/C2_continuous_onset_light/mixed_transition.mp3
prompt_boundary_sweep_c2/left_1p77/C2_continuous_onset_light/mixed_transition.mp3
drums_lowband_pull_2s/D0_c2_full_instrumental_target/mixed_transition.mp3
drums_lowband_pull_2s/D2_drums_lowband_edges_medium/mixed_transition.mp3
```

如果 `left_2p25` 听感也确实更好，下一轮应该实现：

```text
--snap-prompt-boundary beat|downbeat|accent
```

并把 `2 + 26 + 2` 从固定秒数改成：

```text
约 2s prompt，但允许在 ±0.3s 内 snap 到最近合适 beat。
```

### 12.5 小节对齐 prompt + ILVR sweep

根据新的实验假设，增加了一个更严格的小节单位实验：

```text
scripts/run_bar_aligned_prompt_ilvr_experiment.py
```

规则：

```text
1. A/B 手工切点保持不变。
2. A 从切点向左按整小节扩张。
3. B 从切点向右按整小节扩张。
4. 重复扩张直到总长超过 `--min-total-seconds`。
5. left/right prompt 固定取最终片段最左/最右各 2 个小节。
6. 一个小节 = 2 个 perceived half-beat。
7. 如果 beatgrid BPM > 100，则先除以 2 得到 perceived BPM。
```

这意味着左右 prompt 不一定等秒长，而是各自按本歌的 perceived tempo 计算：

```text
jishou_mushoku:
  raw BPM = 117.45
  perceived BPM = 58.73
  1 bar = 2.04s
  2 bars prompt = 4.09s

nijugoji_jounetsu:
  raw BPM = 86.13
  perceived BPM = 86.13
  1 bar = 1.39s
  2 bars prompt = 2.79s
```

本次输出：

```text
outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858/
  bar_aligned_prompt_ilvr/
    candidate_bar_aligned/metadata.json
  bar_outward_prompt_ilvr_min20/
    candidate_bar_aligned/metadata.json
    P0_prompt_only_no_ilvr/mixed_transition.mp3
    P1_ilvr_light/mixed_transition.mp3
    P2_ilvr_medium/mixed_transition.mp3
    P3_ilvr_strong/mixed_transition.mp3
    bar_aligned_ilvr_metrics.csv
```

当前 `min_total_seconds=20` 的实际布局：

```text
A: 81.43s -> 93.69s, 6 bars
B: 2.72s -> 11.08s, 6 bars
gap: 0.00s
left_prompt: 4.09s, 2 A bars
xt: 13.75s
right_prompt: 2.79s, 2 B bars
total: 20.62s
```

四个 ILVR 强度：

| ID | 方法 | lambda_max | lambda_min | pull_until_t |
|---|---|---:|---:|---:|
| P0 | prompt only | 0.00 | 0.00 | 0.0 |
| P1 | ILVR light | 0.08 | 0.01 | 0.5 |
| P2 | ILVR medium | 0.15 | 0.02 | 0.6 |
| P3 | ILVR strong | 0.25 | 0.04 | 0.7 |

这组实验专门用来回答：

```text
prompt 边界按小节对齐后，ILVR 是否还需要继续增强；
以及 “秒数 prompt” 和 “小节 prompt” 哪个更稳定。
```
