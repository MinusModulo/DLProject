# Rhythm Guidance 失败分析与下一步改进计划

日期：2026-05-31

## 0. 省流

目前 `jishou_mushoku -> nijugoji_jounetsu` 这个 case 的问题不是单纯“guidance 不够强”，而是：

```text
AnyAccomp 没有从 2s prompt 里稳定延续自伤无色的低频鼓点 motif；
我们当前 FreeDoM/ILVR guidance 又主要作用在 xt 的平滑 energy 上，
所以它只能轻微改变能量轮廓，不能可靠地产生 da-da-da-da transient。
```

更具体地说：

1. 之前的 energy metric 是错位的：看了整段 middle、B 侧、平滑能量，掩盖了 A 侧鼓点没有学到的问题。
2. 修正成 “只看 A-side generated middle、只看伴奏、只看低频 onset/accent” 后，相关性几乎为 0。
3. 用 `da da da da` 节拍器 target 做 FreeDoM rhythm guidance，也只把低频 onset corr 从 `0.0699` 拉到 `0.0747`，几乎没有实际意义。
4. 最大技术嫌疑：我们把 energy loss 施加在 flow sampling 的 `xt` 上，但 `xt` 不是 clean mel。节奏/onset 这类目标应该施加在 estimated clean mel `x_hat` 上。

推荐下一步不要继续盲目加大 ILVR 或 FreeDoM scale，而是做：

```text
clean-mel estimate guidance:
  x_hat = (1 - sigma) * xt + (1 - (1 - sigma) * t) * flow_pred
  在 x_hat 上计算 low-band rhythm/onset loss
  用梯度修正 xt
```

如果这仍然不行，再考虑更硬的 latent rhythm scaffold / inner-loop optimization。

---

## 1. 当前实验证据

### 1.1 原始听感问题

用户描述自伤无色伴奏的鼓点大致是：

```text
da, da, 空咚da
```

后来为了降低目标难度，改成：

```text
da da da da
```

也就是只要求模型在 A-side generated middle 里产生基本低频 pulse。

### 1.2 修正后的 metric

之前的 metric 有三个问题：

```text
1. 看了整段 generated middle，包括 B 侧。
2. 看了平滑 RMS / energy，不是低频 onset motif。
3. 没有严格排除 prompt 区域。
```

修正后使用：

```text
只看 accompaniment，不看 vocal；
只看 A-side generated middle，不看 B 后半段；
排除 left/right prompt；
只看 low-band mel onset / accent；
比较 generated accompaniment 与 target/init 的低频重音差别。
```

相关输出：

```text
outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858/
  lowband_onset_prompt_sweep_gap0/aside_accent_metric/
    ranked_aside_accent_metrics.csv
    aside_lowband_onset_top.png
```

关键结果：

```text
P2_ilvr_light      onset_corr =  0.0333
P6_lowon_light     onset_corr =  0.0053
P6_lowon_strong    onset_corr =  0.0048
P6_ilvr_light      onset_corr =  0.0001
P8_ilvr_light      onset_corr = -0.0049
```

结论：模型没有学到自伤无色原伴奏的低频重音 pattern。

### 1.3 `da da da da` 节拍器 guidance 结果

目标节拍器：

```text
outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858/
  rhythm_target_click_da_da_da_da/
    target_click_over_stitched_vocal.mp3
    target_click_only.mp3
```

2s prompt + rhythm guidance sweep：

```text
outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858/
  rhythm_guidance_da_da_da_da_2s/
    ranked_rhythm_target_metrics.csv
    rhythm_target_top_variants.png
```

关键结果：

```text
R02_ilvr_rhythm_light  corr=0.0747
R04_ilvr_rhythm_strong corr=0.0743
R05_verystrong         corr=0.0768
R00_ilvr_baseline      corr=0.0699
```

结论：`da da da da` guidance 有一点方向，但远远不够，听感上大概率仍然没有节奏感。

---

## 2. 为什么当前 guidance 很弱

### 2.1 ILVR 不是 transient generator

ILVR 做的是：

```python
xt <- xt + lambda * (LP(yt) - LP(xt))
```

其中 `LP` 是 temporal low-pass。它擅长拉：

```text
慢速能量轮廓
边缘风格连续性
粗略 loudness / density
```

但鼓点 transient 是高时间分辨率事件：

```text
短促 attack
局部低频 onset
精确相位
```

所以继续加大 ILVR 只会破坏过渡段质量，不会可靠地产生鼓点。

### 2.2 当前 FreeDoM 在 xt 上算 loss，目标空间可能错了

AnyAccomp flow matching 的训练方向是：

```text
t=0: noise
t=1: accompaniment mel/features
```

训练路径大致是：

```python
xt = ((1 - (1 - sigma) * t) * z + t * x)
flow target = x - (1 - sigma) * z
```

采样时：

```python
xt = xt + flow_pred * h
```

我们之前的 FreeDoM 做法是：

```python
loss = E(xt)
xt = xt - scale * grad_xt loss
```

问题是：中间时刻的 `xt` 不是 clean mel。它含有噪声路径成分。低频 onset / rhythm / mel energy 这些指标在 `xt` 上并不等价于最终音频的指标。

更合理的估计是从 `xt` 和当前 velocity / flow prediction 得到 clean mel estimate：

```python
a_t = 1 - (1 - sigma) * t
x_hat = (1 - sigma) * xt + a_t * flow_pred
```

当 `sigma` 很小时，可近似为：

```python
x_hat ≈ xt + (1 - t) * flow_pred
```

这和 diffusion/DPS 里在 `x0_hat` 上算 measurement consistency 的思路一致：不要在 noisy latent 本身上直接匹配观测目标。

参考：

- DPS 把 diffusion prior 和 measurement consistency 结合，在采样中加入数据一致性梯度。见 Chung et al., “Diffusion Posterior Sampling for General Noisy Inverse Problems”, 2022/ICLR 2023. https://arxiv.org/abs/2209.14687
- “Controllable Music Production with Diffusion Models and Guidance Gradients” 展示了音乐生产任务可以用 sampling-time guidance gradient 做 continuation、inpainting、transition 和 style transfer。https://www.emergentmind.com/papers/2311.00613

### 2.3 rhythm target 太抽象，mel loss 太平均

当前 low-band rhythm loss 本质上是：

```python
MSE(norm(low_band_onset(xt)), norm(target_click_curve))
```

即使改到 `x_hat` 上，它仍然有风险：

```text
1. MSE 对 transient 的相位很敏感，错一小点就被平均掉。
2. Mel bins 的低频 energy 不一定直接对应鼓瞬态。
3. AnyAccomp vocoder / latent space 可能把局部 pulse 平滑掉。
4. guidance scale 太大时会产生 artifact，太小时又无效。
```

所以后续需要更“事件化”的 rhythm loss，而不是全局 MSE。

---

## 3. 相关方法调研

### 3.1 DPS / posterior guidance

DPS 的核心是：

```text
generative prior step
+ measurement consistency gradient
```

它的启发是：在每一步采样里，不是只相信模型 prior，也用外部 measurement loss 拉回目标。对我们来说 measurement 可以是：

```text
low-band onset target
beat/accent target
edge continuity
RMS / density target
chroma continuity
```

但关键是 measurement loss 应该在 `x_hat` 或 clean estimate 上计算，而不是直接在 noisy `xt` 上计算。

参考：

- DPS project page: https://dps2022.github.io/diffusion-posterior-sampling-page/
- arXiv: https://arxiv.org/abs/2209.14687

### 3.2 Guidance gradients for music production

“Controllable Music Production with Diffusion Models and Guidance Gradients” 与本项目最贴近。它讨论的是：

```text
music continuation
inpainting / regeneration
smooth transition between tracks
style transfer to existing clips
```

重要启发：

```text
guidance 不能只是一条简单 energy MSE；
音乐控制往往要定义 production-level objective，
例如 spectral continuity、loudness、style feature、transition smoothness。
```

参考：

- https://www.emergentmind.com/papers/2311.00613

### 3.3 DITTO / inference-time optimization

DITTO-2 把 controllable music generation 里的 guidance 看成 inference-time optimization。它强调：

```text
不是训练新模型，而是在推理时优化生成轨迹；
可控制 intensity、melody、structure、inpainting/outpainting；
使用 overlap region 处理 inpainting/outpainting。
```

这对我们意味着：如果单步 FreeDoM gradient 太弱，可以做更明确的 inner-loop optimization：

```text
每 N 个 sampling step，对 x_hat 做 K 次小步 objective optimization；
再把修正映射回 xt 或直接继续采样。
```

参考：

- DITTO-2: https://ditto-music.github.io/ditto2/

### 3.4 AudioEditor / AudioMorphix

这类 training-free audio editing 方法共同点是：

```text
不训练新模型；
使用预训练 audio diffusion；
在 latent trajectory 上加入 reference / instruction / energy guidance；
关注不要破坏生成质量。
```

它们支持我们当前的结论：training-free guidance 是合理方向，但必须尊重 latent/clean estimate 的位置和模型 manifold。

参考：

- AudioEditor: https://arxiv.org/abs/2409.12466
- AudioMorphix: https://arxiv.org/abs/2505.16076

### 3.5 ControlAudio / timing-conditioned generation

ControlAudio 这类方法说明：如果想要“事件精确发生在某个时间”，训练时把 timing control 作为条件是最强路径。但这不满足我们当前 training-free 约束。

参考：

- ControlAudio project: https://control-audio.github.io/Control-Audio/

结论：

```text
training-free 可以做弱控制；
真正强 timing/rhythm control 往往需要模型训练时见过 timing condition。
```

### 3.6 MusicGen melody/chroma conditioning

MusicGen melody 使用 chroma/melody conditioning，能让生成结果跟随旋律/和声线索。它说明“可控音乐生成”常用显式控制信号。但它的控制不是鼓点级 transient control，而且换模型会偏离当前 AnyAccomp vocal-accompaniment pipeline。

参考：

- MusicGen paper: https://huggingface.co/papers/2306.05284
- MusicGen Melody model card: https://huggingface.co/facebook/musicgen-melody

---

## 4. 下一步改进路线

### 路线 A：先修正 FreeDoM 作用点，从 xt 改到 x_hat

这是最值得先做的。

当前：

```python
xt = xt + flow_pred * h
loss = E(xt)
xt = xt - scale(t) * grad_xt loss
```

建议：

```python
xt_input = cat(prompt, xt, right_prompt)
flow_pred = model(...)
x_hat = (1 - sigma) * xt + (1 - (1 - sigma) * t) * flow_pred
loss = E(x_hat)
grad = grad_xt loss
xt = xt - scale(t) * grad
xt = xt + flow_pred * h
```

或者：

```python
xt = xt + flow_pred * h
x_hat_next = (1 - sigma) * xt + (1 - (1 - sigma) * t_next) * flow_pred_next_or_stopgrad
loss = E(x_hat_next)
```

第一版建议简单：

```text
在 Euler update 前计算 x_hat；
flow_pred 保持 graph；
loss 对 xt 反传；
不对模型权重求梯度；
只在 early/mid steps 使用；
```

目标函数：

```python
E = w_rhythm * event_loss(lowband_onset(x_hat), rhythm_target)
  + w_energy  * envelope_loss(lowband_energy(x_hat), target_energy)
  + w_silence * anti_silence
```

默认参数建议：

```text
edit_mode = ilvr_freedom
prompt = 2s
ILVR = light 原始配置
rhythm_weight = 1.0 / 2.0 / 4.0
scale = 0.005 / 0.01 / 0.02
until_t = 0.45 / 0.55
```

### 路线 B：把 rhythm loss 从 MSE 改成 event-based loss

当前 MSE 可能过度平均。更适合鼓点的是事件匹配：

```text
target pulse 附近应该有 onset peak
非 target pulse 区域不应该有太多 onset
```

可微近似：

```python
onset = relu(diff(lowband_energy))
target = gaussian_pulse_train

positive_loss = -mean(log(sum(onset * target_window)))
negative_loss = mean(onset * (1 - blurred_target))
E = positive_loss + alpha * negative_loss
```

更简单的第一版：

```python
E = MSE(onset * target_mask, target_mask)
  + 0.2 * mean(onset * non_target_mask)
```

这比全局 normalized MSE 更像“在目标拍点打一下”。

### 路线 C：latent rhythm scaffold，不直接混音频

用户明确不希望“自己加入鼓组”。但可以考虑不把鼓声混进最终音频，只把节奏作为 latent 初始化/目标：

```text
合成低频 click audio
转成 AnyAccomp mel
只取 low-band bins / onset curve
作为 init_mel 或 rhythm target
不把 click waveform 混进输出
```

两种实现：

1. SDEdit-style init：

```python
init_mel = blend(original_init_mel, click_mel_lowband_only)
xt_start = noise/data mix
```

2. Low-band scaffold：

```python
每步采样后，只对 x_hat 的低频 onset bins 做 pulse-shaped correction
不替换 full mel
```

这个比混鼓组更符合限制：最终声音仍由 AnyAccomp/vocoder 生成，不直接叠加外部鼓声。

### 路线 D：Prompt 不是越长越好，应该用 rhythm-specific prompt

实验里：

```text
6s prompt 在旧平滑指标上变好；
但 A-side-only onset 指标没有变好。
```

所以“加长 prompt”不能作为主要解法。可能需要：

```text
prompt 仍 2s；
额外提供 rhythm target；
或者把 prompt 选在更完整的一小节鼓型上，而不是固定最后 2s。
```

可以试：

```text
left_prompt 不一定等于 A phrase 前 2s；
从 A 段中找一个最清晰的 1-bar / 2-bar rhythm exemplar；
作为 style/rhythm prompt；
但仍只更新 middle。
```

风险：AnyAccomp 原生 prompt 语义是左右上下文，换成 exemplar 可能破坏边界连续。

### 路线 E：如果仍然失败，承认 AnyAccomp 不适合强鼓点 continuation

如果 `x_hat guidance + event loss + rhythm scaffold` 都失败，说明：

```text
AnyAccomp 的 latent/vocoder/conditioning 不能可靠产生这类 transient motif；
training-free soft guidance 不足以给 OOD rhythm 加能力。
```

项目叙事应转成：

```text
对于 rhythm-critical songs, prompt-only AnyAccomp may fail to reproduce drum motifs.
We diagnose this with A-side low-band accent metrics.
Future work requires rhythm-conditioned training or a model with explicit drum/timing control.
```

---

## 5. 推荐实验计划

### 实验 1：x_hat guidance smoke

固定：

```text
T1 gap0
prompt = 2s
ILVR = light 原始配置
target = da da da da
```

变体：

```text
X0: current xt-guidance baseline
X1: x_hat rhythm guidance scale=0.005 weight=1.0
X2: x_hat rhythm guidance scale=0.010 weight=2.0
X3: x_hat rhythm guidance scale=0.020 weight=4.0
X4: x_hat event-loss guidance scale=0.010 weight=2.0
```

评估：

```text
只看 A-side generated middle
只看 accompaniment
low-band onset vs da-da-da-da target
peak error
onset corr
听感
```

成功标准：

```text
onset_corr 至少从 ~0.07 提到 0.20+
或者听感能明显听到稳定 pulse
```

### 实验 2：event loss vs MSE

固定 `x_hat guidance`，比较：

```text
global MSE onset
target-window positive loss
positive + non-target suppression
```

### 实验 3：latent rhythm scaffold

固定：

```text
不把 click audio 混进最终音频
只用 click mel 作为 low-band target / scaffold
```

变体：

```text
S0: no scaffold
S1: scaffold only early 30% steps
S2: scaffold until t=0.55
S3: scaffold + x_hat event loss
```

---

## 6. 工程修改建议

### 6.1 新参数

在 `anyaccomp_edit.py` 中新增：

```python
freedom_target_space: str = "xt" | "x_hat"
freedom_rhythm_loss: str = "mse" | "event"
freedom_rhythm_pattern: str = "0,1,2,3"
freedom_rhythm_bpm: float
freedom_rhythm_bar_offset_seconds: float
freedom_rhythm_weight: float
freedom_rhythm_non_target_weight: float
freedom_rhythm_bins: int
```

### 6.2 关键代码结构

伪代码：

```python
xt_input = cat(prompt, xt, right_prompt)
flow_pred = predict_flow(...)

if use_guidance:
    a_t = 1.0 - (1.0 - sigma) * t_scalar
    x_hat = (1.0 - sigma) * xt + a_t * flow_pred
    loss = rhythm_loss(x_hat, target)
    grad = autograd.grad(loss, xt)
    xt = xt - scale(t) * grad

xt = xt + flow_pred.detach() * h
```

注意：

```text
不更新 model weights
只让 loss 对 xt 反传
避免 full graph 留存导致显存爆
先小 batch / 50 steps smoke
```

### 6.3 文档和报告

新增/更新：

```text
codex/RHYTHM_GUIDANCE_FAILURE_ANALYSIS_CN.md
codex/TRAINING_FREE_BRIDGE_EXPERIMENT_RESULTS_CN.md
```

把旧结论修正成：

```text
旧平滑 energy metric 会误导；
A-side low-band accent metric 更符合 rhythm-critical case；
当前 xt-level FreeDoM 无法有效产生鼓点；
下一步是 x_hat/event-guided rhythm control。
```

---

## 7. x_hat guidance 实验结果

### 7.1 实现状态

已加入：

```text
freedom_target_space = xt / x_hat
freedom_rhythm_loss = mse / event
freedom_rhythm_non_target_weight
```

同时新增 A-side rhythm metric：

```text
scripts/08c_compute_aside_rhythm_metrics.py
vocalbridge/rhythm_metrics.py
```

这个 metric 只看：

```text
2s prompt 之后、A phrase 结束之前的 generated middle；
只看 accompaniment；
只看 low-band onset/accent；
同时比较 init accompaniment 和 da-da-da-da rhythm target。
```

### 7.2 实验配置

固定：

```text
session = outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858
candidate = candidates/cand_gap_0p00s
layout = 2s left_prompt + 26s generated middle + 2s right_prompt
n_timesteps = 50
seed = 0
rhythm target = 0,1,2,3
BPM = A beat grid BPM, about 117.45
```

输出：

```text
outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858/
  xhat_rhythm_guidance_da_da_da_da_2s/
    ranked_xhat_rhythm_metrics.csv
    experiment_summary.json
    X*_*/mixed_transition.mp3
    X*_*/aside_rhythm_metrics/generated_vs_target_lowband_onset.png
```

### 7.3 结果

| ID | 方法 | target corr | init onset corr | peak error | RMS |
|---|---|---:|---:|---:|---:|
| X5 | x_hat + event medium | 0.0252 | 0.0406 | 0.068s | 0.1227 |
| X2 | x_hat + MSE light | 0.0246 | 0.0469 | 0.068s | 0.1113 |
| X6 | x_hat + event strong-safe | 0.0232 | 0.0441 | 0.070s | 0.1146 |
| X0 | ILVR light baseline | 0.0225 | 0.0465 | 0.069s | 0.1194 |
| X3 | x_hat + MSE medium | 0.0223 | 0.0485 | 0.071s | 0.1217 |
| X4 | x_hat + event light | 0.0219 | 0.0468 | 0.070s | 0.1186 |
| X1 | xt rhythm MSE legacy | 0.0203 | 0.0462 | 0.060s | 0.1148 |

成功标准原本是：

```text
target corr > 0.15 最低可接受；
target corr > 0.20 理想；
听感能听到稳定 da-da-da-da pulse。
```

实际最好只有：

```text
0.0252
```

这说明 `x_hat` 比 `xt` 稍微合理，但没有实质解决 rhythm-critical case。

### 7.4 解释

`x_hat` guidance 的失败说明问题不只是 loss 作用点错误。更可能是：

```text
1. AnyAccomp 的生成先验本身不倾向在这个 OOD case 里产生清晰鼓点 transient。
2. mel low-band onset loss 对最终 vocoder 音频的鼓点约束仍然太弱。
3. 单步梯度 guidance 的作用幅度不足以改变 flow trajectory 的节奏事件。
4. event target 没有被模型解释成“鼓点”，只是在 mel 空间制造很弱的局部能量压力。
```

因此，继续只调 `freedom_scale` / `rhythm_weight` 的收益很低，而且可能损坏音质或响度。

---

## 8. Beat target 修正：half-time 与 offset

后续听感检查发现旧 rhythm target 的节拍器明显比 voice 快。排查后发现：

```text
A beat grid = 117.45 BPM
但 A-side low-band accent 自相关里也有强 0.998s 周期，即约 60 BPM
```

因此 `117.45 BPM + pattern 0,1,2,3` 等价于每 `0.51s` 打一下，听感可能是 double-time。并且旧 x_hat 实验默认：

```text
bar_offset_seconds = 0.0
```

但 A generated-middle 起点后的第一个 beat 实际在：

```text
0.2548s
```

所以旧 rhythm target 同时存在：

```text
1. 速度可能 double-time；
2. 相位错约 0.255s。
```

已修正实验脚本：

```text
scripts/run_xhat_rhythm_guidance_experiment.py
  --rhythm-tempo-mode original|half
  --bar-offset-seconds 可选；不传时自动读取 A middle 起点后的 beat offset
```

half-time debug click：

```text
outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858/
  rhythm_target_click_halfbeat_da_da_da_da/
    target_click_only.mp3
    target_click_over_stitched_vocal.mp3
    target_metadata.json
```

half-time x_hat 实验输出：

```text
outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858/
  xhat_rhythm_guidance_halfbeat_da_da_da_da_2s/
    ranked_xhat_rhythm_metrics.csv
    experiment_summary.json
```

实验配置：

```text
base_bpm = 117.4538
rhythm_bpm = 58.7269
rhythm_tempo_mode = half
bar_offset_seconds = 0.2548
pattern = 0,1,2,3
```

half-time 结果：

| ID | 方法 | target corr | init onset corr | peak error | RMS |
|---|---|---:|---:|---:|---:|
| X5 | x_hat + event medium | -0.0136 | 0.0460 | 0.065s | 0.1202 |
| X6 | x_hat + event strong-safe | -0.0141 | 0.0395 | 0.065s | 0.1151 |
| X0 | ILVR light baseline | -0.0141 | 0.0465 | 0.065s | 0.1194 |
| X4 | x_hat + event light | -0.0148 | 0.0450 | 0.065s | 0.1114 |
| X3 | x_hat + MSE medium | -0.0151 | 0.0431 | 0.063s | 0.1206 |
| X1 | xt rhythm MSE legacy | -0.0154 | 0.0437 | 0.065s | 0.1142 |
| X2 | x_hat + MSE light | -0.0155 | 0.0415 | 0.065s | 0.1143 |

结论：

```text
half-time target 修正了“节拍器太快”的问题；
但 soft guidance 仍然没有让生成伴奏显著贴近 target pulse。
```

这说明之前实验失败有一部分来自 beat target 错误，但修正 BPM/offset 后，AnyAccomp sampler guidance 仍然没有足够强的 rhythm control。

---

## 9. 当前结论

### 9.1 Accent target 实验

进一步修正思路：

```text
beat grid 只作参考；
rhythm target 不再用固定 BPM 机械节拍器；
改为从 A 原曲 init accompaniment 的 low-band onset 中提取真实重音。
```

实现：

```text
freedom_accent_weight
freedom_accent_quantile
freedom_accent_non_target_weight
```

实验脚本：

```text
scripts/run_accent_rhythm_guidance_experiment.py
```

输出：

```text
outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858/
  xhat_accent_guidance_2s/
    accent_target_click/
      accent_click_only.mp3
      accent_click_over_stitched_vocal.mp3
      accent_target_metadata.json
    ranked_accent_metrics.csv
```

accent click 使用：

```text
source = init accompaniment
window = A-side generated middle
quantile = 0.80
min_gap = 0.35s
```

提取出的前几个重音：

```text
2.22, 2.60, 3.22, 3.78, 4.22, 4.78, ...
```

结果：

| ID | 方法 | init onset corr | energy corr | peak error | RMS |
|---|---|---:|---:|---:|---:|
| A2 | x_hat accent medium | 0.0494 | 0.1170 | 0.071s | 0.1249 |
| A0 | ILVR light baseline | 0.0465 | 0.1196 | 0.069s | 0.1194 |
| A1 | x_hat accent light | 0.0453 | 0.1213 | 0.071s | 0.1145 |
| A4 | x_hat continuous lowband onset | 0.0413 | 0.1197 | 0.068s | 0.1127 |
| A3 | x_hat accent strong-safe | 0.0401 | 0.1221 | 0.071s | 0.1112 |

结论：

```text
Accent target 比机械 beat target 更符合问题定义；
但 soft x_hat accent guidance 仍然只带来极小提升。
```

这支持一个更强的判断：问题不是 target 形式单一，而是 AnyAccomp 的 sampling-time mel guidance 对鼓点 transient 的控制力不足。

### 9.2 Guidance scale sanity check

进一步检查了一个更根本的问题：FreeDoM / accent guidance 的更新量相对 AnyAccomp flow velocity 到底有多大。

诊断脚本：

```text
scripts/debug_guidance_scale.py
```

测试配置：

```text
target_space = x_hat
freedom_scale = 0.012
accent_weight = 1.5
n_timesteps = 50
```

前几步结果：

| step | flow_delta_norm | grad_norm | guidance_delta_norm | guidance / flow_delta |
|---:|---:|---:|---:|---:|
| 0 | 10.4773 | 0.0840 | 0.000998 | 0.000095 |
| 1 | 10.7278 | 0.1532 | 0.001784 | 0.000166 |
| 2 | 10.5466 | 0.1760 | 0.002007 | 0.000190 |
| 3 | 10.5857 | 0.2228 | 0.002486 | 0.000235 |

也就是说，当前 guidance 更新只有 flow Euler 更新的：

```text
约 0.005% - 0.02%
```

这解释了为什么“模型完全不听”：不是理论方向完全错，而是数值上 guidance 几乎没有进入主动力学。

扫了一下更大的 `freedom_scale`：

| freedom_scale | guidance / flow_delta 量级 |
|---:|---:|
| 0.12 | 0.001 - 0.002 |
| 1.2 | 0.01 - 0.02 |
| 12.0 | 0.10 - 0.40 |
| 120.0 | 0.8 - 1.6 |

结论：

```text
当前 freedom_scale=0.006/0.012/0.018 不是“弱一点”，而是弱到几乎无效。
如果继续做 guidance，不能再用绝对 scale 猜参数。
应该改成 norm-normalized guidance：

  grad_dir = grad / ||grad||
  eta_step = eta * ||flow_delta||
  xt <- xt - eta_step * grad_dir

其中 eta 可以扫 0.05 / 0.10 / 0.25 / 0.50。
```

这样 `eta` 才有明确含义：

```text
eta = 0.10 表示 guidance update 是当前 flow update 的 10%
eta = 0.50 表示 guidance update 是当前 flow update 的 50%
```

这比继续把 `freedom_scale` 从 0.012 盲目调到 0.02 / 0.05 更可控。

### 9.3 Norm-normalized guidance 复跑结果

实现：

```text
freedom_normalize_guidance = True
freedom_eta = eta

grad_dir = grad / ||grad||
eta_step = eta * ||flow_delta||
xt <- xt - eta_step * grad_dir
```

这次不是小幅调 scale，而是让 guidance update 明确达到 flow update 的一定比例。

#### Halfbeat fixed target

输出：

```text
outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858/
  xhat_halfbeat_norm_guidance_2s/
    ranked_xhat_rhythm_metrics.csv
```

关键结果：

| ID | 方法 | eta | target corr | init onset corr | RMS |
|---|---|---:|---:|---:|---:|
| X3 | x_hat rhythm MSE medium | 0.25 | 0.3417 | -0.0744 | 0.1254 |
| X2 | x_hat rhythm MSE light | 0.10 | 0.2818 | -0.0369 | 0.1146 |
| X4 | x_hat rhythm event light | 0.25 | 0.1804 | -0.0331 | 0.1249 |
| X5 | x_hat rhythm event medium | 0.50 | 0.1706 | -0.0385 | 0.0884 |
| X0 | ILVR baseline | 0.00 | -0.0141 | 0.0465 | 0.1194 |

结论：

```text
norm-normalized guidance 确实能强力控制 fixed halfbeat target；
target_corr 从 -0.014 提到 0.34。
但它可能牺牲与原曲真实 accent 的一致性：
init onset corr 变成负数。
```

优先试听：

```text
xhat_halfbeat_norm_guidance_2s/X3_xhat_rhythm_mse_medium/mixed_transition.mp3
xhat_halfbeat_norm_guidance_2s/X2_xhat_rhythm_mse_light/mixed_transition.mp3
xhat_halfbeat_norm_guidance_2s/X4_xhat_rhythm_event_light/mixed_transition.mp3
```

#### Accent target

输出：

```text
outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858/
  xhat_accent_norm_guidance_2s/
    ranked_accent_metrics.csv
```

关键结果：

| ID | 方法 | eta | init onset corr | energy corr | RMS |
|---|---|---:|---:|---:|---:|
| A4 | continuous lowband onset | 0.25 | 0.8236 | 0.7842 | 0.1291 |
| A2 | accent medium | 0.25 | 0.1631 | 0.2228 | 0.1156 |
| A1 | accent light | 0.10 | 0.1544 | 0.2213 | 0.1004 |
| A3 | accent strong-safe | 0.50 | 0.0809 | 0.2470 | 0.1174 |
| A0 | ILVR baseline | 0.00 | 0.0465 | 0.1196 | 0.1194 |

结论：

```text
normalized guidance 终于证明了“控制力可以进模型”。
A4 continuous lowband onset 指标非常强，但它可能过拟合原曲低频能量轨迹；
A2/A1 是更温和的 accent target，听感上可能更自然。
```

优先试听：

```text
xhat_accent_norm_guidance_2s/A4_xhat_continuous_lowband_onset/mixed_transition.mp3
xhat_accent_norm_guidance_2s/A2_xhat_accent_medium/mixed_transition.mp3
xhat_accent_norm_guidance_2s/A1_xhat_accent_light/mixed_transition.mp3
```

新的结论：

```text
之前 guidance 失败主要是 eta 太小；
norm-normalized guidance 是必要改动；
下一步不是问“能不能控制”，而是问“哪个 target + eta 听起来最好”。
```

当前最诚实的结论：

```text
1. AnyAccomp native prompt 对普通 bridge 仍然是主方法。
2. ILVR light 是弱一致性正则，不能生成缺失鼓点。
3. xt-level FreeDoM energy/rhythm guidance 对鼓点 motif 几乎无效。
4. 旧 metrics 高估了 rhythm fit；必须使用 A-side-only low-band onset/accent metric。
5. x_hat-space event guidance 也没有明显解决 da-da-da-da pulse。
6. beat target 必须支持 half-time / double-time / offset 校准，否则 rhythm guidance 会被错误 target 误导。
7. accent target 比 fixed beat target 更合理，但当前 soft guidance 仍然不足。
8. 旧 freedom_scale 数值太小，guidance_delta 比 flow_delta 小 4 个数量级。
9. norm-normalized guidance eta 已证明能显著改变 rhythm metric。
10. 下一阶段应做 eta/target 听感筛选，而不是马上进入 latent scaffold。
```

如果 latent rhythm scaffold 仍然失败，那么就应该停止在 AnyAccomp sampler 上堆 training-free rhythm control，把这个现象作为项目局限：

```text
OOD rhythm-critical accompaniment remains difficult without explicit rhythm-conditioned training or a model with drum/timing control.
```
