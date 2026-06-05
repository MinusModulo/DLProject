# Training-Free 音乐转场生成方法调研

日期：2026-05-31

## 0. 当前约束

现在最现实的约束是：

```text
没有足够合适的训练数据
只有单卡 5090
直接 finetune / 从头训练大概率性价比很低
```

所以后续方法应该优先满足：

```text
training-free
不改 pretrained weights
不依赖额外成对数据
能挂在 AnyAccomp 的 flow-matching sampler 外侧
能输出可解释的曲线、mask、gap、QA 指标
```

这意味着 ILVR、RePaint、SDEdit 的方向是合理的。它们虽然听感提升不一定大，但它们有一个优点：都可以解释为“在生成采样轨迹上加约束”，和 flow matching / diffusion 的本质相关。

本文继续探索更多 training-free 方法，并给出在当前项目里的可落地程度。

## 1. 总体判断

目前最稳的主方法仍然是：

```text
AnyAccomp native left/right prompt
```

因为这个不是 hack。AnyAccomp 本来就支持：

```text
[left_prompt | xt | right_prompt]
```

模型能看到左右 prompt，只更新中间 xt。这已经是一个原生 bridge inpainting 结构。

真正适合作为项目方法扩展的是：

```text
native prompt + training-free sampler guidance
```

不要把 ILVR 说成“解决 OOD”。更准确的说法是：

```text
We introduce training-free sampling-time consistency controls
on top of native left/right prompt infilling.
```

也就是：

```text
AnyAccomp prompt infilling 是主体
ILVR / SDEdit / RePaint / energy guidance 是 sampling-time regularization
```

## 2. Training-Free 方法池

| 方法 | 核心思想 | 适合本项目吗 | 可展示性 | 风险 |
|---|---|---:|---:|---|
| Native left/right prompt | 已知左右伴奏，中间生成 | 很高 | 很高 | 受 AnyAccomp OOD 限制 |
| SDEdit | 从 init_mel 加噪后继续生成 | 中 | 高 | t_start 难调 |
| RePaint | 每步把已知区域拉回参考 | 中低 | 高 | full-res 拉回会伤音质 |
| ILVR | 只匹配低频时间结构 | 中 | 高 | 听感提升可能弱 |
| DPS / posterior guidance | 用外部 loss 的梯度引导采样 | 中高 | 高 | 需要可微指标，可能慢 |
| FreeDoM / energy guidance | 构造任意 energy function 引导 | 中高 | 高 | 需要设计稳定 energy |
| Universal Guidance | 任意模态 guidance，不训练条件模型 | 中 | 中高 | 需要能反传的 guide |
| MultiDiffusion / overlap fusion | 多窗口生成并融合一致区域 | 中 | 高 | 适配音频需要工程 |
| Inversion + noise anchoring | 反演参考音频轨迹，生成时保留部分轨迹 | 中 | 高 | flow inversion 需要实现 |
| Attention/control injection | 复用 source attention/features | 低中 | 中 | AnyAccomp 内部结构适配成本高 |
| Schedule/CFG control | 动态 CFG、prompt/guidance schedule | 中 | 高 | 可能只是小提升 |

## 3. SDEdit：仍然值得保留

SDEdit 的核心是：

```text
给一个 init sample
加到某个噪声水平
再用生成模型去 denoise / flow 到 data
```

原论文强调它不需要 task-specific training 或 inversion，并且能在“保留输入结构”和“生成真实感”之间折中。参考：SDEdit, Guided Image Synthesis and Editing with Stochastic Differential Equations, https://arxiv.org/abs/2108.01073

在我们的 flow-matching 时间方向里：

```text
t=0 noise
t=1 accompaniment mel/features
```

所以可以写成：

```python
xt = (1 - (1 - sigma) * t_start) * noise + t_start * init_mel
```

然后从 `t_start` 积分到 1。

适合展示的曲线：

```text
t_start sweep:
0.10 / 0.20 / 0.35 / 0.50 / 0.65

x-axis: t_start
y-axis:
  edge mel distance
  generated RMS
  onset correlation
  vocal/accomp chroma agreement
  human preference
```

合理预期：

```text
t_start 越大，越像 init accompaniment
t_start 越小，模型自由度越大
```

项目里可以把它叫：

```text
init-accompaniment guided flow editing
```

不要过度承诺听感一定提升。

## 4. RePaint：可以保留，但不建议作为主方法

RePaint 的思想是 diffusion inpainting：采样过程中反复把已知区域约束回 observation。参考：RePaint: Inpainting using Denoising Diffusion Probabilistic Models, https://arxiv.org/abs/2201.09865

它适合做：

```text
known left edge
unknown middle
known right edge
```

但我们之前的直接 mel replacement 有问题：

```text
full-resolution mel 拉回 init_mel
会复制 source separation artifact
会和 AnyAccomp prior 打架
可能导致 blank / dull / artifact
```

更合理的 RePaint 版本应该是：

```text
只在 prompt edge 做 hard/soft consistency
middle 不做强约束
late steps 降低或关闭约束
```

可展示曲线：

```text
spatial mask:
  edge strong
  center weak/free

temporal decay:
  early strong
  late weak/off
```

报告里可以说：

```text
Direct RePaint is an ablation showing that full-resolution consistency
can over-constrain the music bridge.
```

这反而能解释为什么 ILVR 或 prompt-only 更合理。

## 5. ILVR：适合做“低频一致性”的可解释正则

ILVR 的价值不是强生成能力，而是解释性：

```text
不拉 full mel
只拉 temporal low-frequency component
```

我们的方法可以写成：

```python
xt <- xt + lambda(t, s) * (LP(yt) - LP(xt))
```

其中：

```text
t: sampling time
s: playback time
LP: temporal down/up low-pass operator
```

可展示内容：

```text
1. lambda over playback time
   edges high, center low

2. lambda over sampling time
   early high, late low

3. lowpass_factor sweep
   8 / 16 / 32

4. before/after coarse energy envelope
```

听感不明显也没关系，可以展示：

```text
edge mel distance 下降
edge RMS discontinuity 下降
onset envelope 更接近 init edge
```

但要诚实：

```text
ILVR is a weak consistency regularizer, not a new music generator.
```

## 6. DPS：更强的 Training-Free 方向

Diffusion Posterior Sampling, DPS，把生成问题看成 inverse problem。采样时加入 measurement consistency / likelihood gradient。参考：Diffusion Posterior Sampling for General Noisy Inverse Problems, https://arxiv.org/abs/2209.14687

抽象形式：

```text
model prior step
+ gradient step toward measurement consistency
```

对我们来说，measurement 不一定是像素，可以是：

```text
edge mel similarity
beat/onset alignment
vocal-accompaniment onset correlation
chroma continuity
RMS envelope continuity
```

可以构造一个 training-free energy：

```python
E(x) =
  w_edge * edge_mel_distance(x, init)
+ w_onset * onset_mismatch(x, vocal)
+ w_rms * rms_envelope_discontinuity(x, init)
+ w_chroma * chroma_jump(x_A_end, x_B_start)
```

采样时：

```python
xt = xt + flow_pred * h
xt = xt - eta(t) * grad_xt E(x0_pred or xt)
```

问题：

```text
AnyAccomp 的 xt 是 normalized mel/features
我们需要可微的 metric
如果 metric 需要 vocoder/audio domain，会非常慢
```

更实际的版本：

```text
先只在 mel domain 做 DPS-like guidance
```

例如：

```text
edge mel loss
low-frequency envelope loss
framewise energy loss
onset proxy loss: temporal difference of mel energy
```

这比 ILVR 更“论文感”，因为它不是固定拉低频，而是 general energy-guided sampling。

## 7. FreeDoM / Energy Guidance：最适合包装成项目方法

FreeDoM 的核心是 training-free energy-guided conditional diffusion：不用训练条件模型，而是用现成网络或手写 energy function 在采样时引导。参考：FreeDoM: Training-Free Energy-Guided Conditional Diffusion Model, https://arxiv.org/abs/2303.09833

对我们来说，这是很好的叙事框架：

```text
We define music-bridge energy functions and guide AnyAccomp sampling
without fine-tuning the model.
```

可以设计多个 energy：

### 7.1 Edge Consistency Energy

```text
目标：transition 左右边缘不要和原曲伴奏断裂
```
**批注：prompt的左右边缘实际上还是原曲，要注意这一点**

```python
E_edge =
  ||mel_left(x) - mel_left(init)||_1
+ ||mel_right(x) - mel_right(init)||_1
```

### 7.2 Beat Energy

```text
目标：生成伴奏的能量峰靠近 beat grid
```
**批注：这意味着要设计合理的过渡 beat grid，同时注意到反拍的情况，可能会有点麻烦**

```python
E_beat =
  distance(onset_peaks(x), beat_grid)
```

mel-domain 近似：

```python
onset_proxy = relu(energy[t] - energy[t-1])
```

### 7.3 Vocal Lock Energy

```text
目标：伴奏 onset 和 vocal onset 不要完全错开
```
**批注：不一定，有可能会有人声反拍**


```python
E_vocal =
  -corr(onset_proxy(accomp), onset_proxy(vocal))
```

### 7.4 Smoothness / Anti-Blank Energy

```text
目标：避免 blank 或过平
```
**批注：这个只需要在过渡段加上**
```python
E_var =
  penalty_if(RMS too low)
+ penalty_if(spectral variance too low)
```

报告里可以画：

```text
E_edge / E_beat / E_vocal over sampling steps
```

这非常适合 show curve，即使听感差异不大。

## 8. Universal Guidance：任意条件的 Training-Free 引导

Universal Guidance 的核心是：预训练 diffusion model 不需要针对新条件重新训练，通过外部 guidance function 在采样时控制。参考：Universal Guidance for Diffusion Models, https://arxiv.org/abs/2302.07121

这和 FreeDoM 很接近，但叙事更泛化：

```text
任意 condition → differentiable guidance → sampling correction
```

在本项目里可以对应：

```text
condition 1: left/right instrumental context
condition 2: beat grid
condition 3: vocal onset envelope
condition 4: desired energy curve
```

落地方式：

```text
在 AnyAccomp 的每个 flow step 后做 gradient correction
```

风险：

```text
如果 guidance 过强，会和 model prior 打架
如果 guidance 太弱，听不出来
```

可做 ablation：

```text
guidance_scale = 0 / 0.01 / 0.03 / 0.05 / 0.1
```

曲线：

```text
guidance_scale vs edge distance
guidance_scale vs RMS
guidance_scale vs blankness
```

## 9. DDRM / Inverse Problem 类方法

DDRM 用 pretrained diffusion model 解线性 inverse problem，不需要 problem-specific supervised training。参考：Denoising Diffusion Restoration Models, https://ddrm-ml.github.io/

它对我们直接适配不如 DPS/FreeDoM，因为我们的任务不是简单线性退化：

```text
不是 deblur / super-resolution / mask inpainting
而是音乐风格转场 + vocal accompaniment
```

但可以借它的理论叙事：

```text
把 bridge generation 看成带 observation constraints 的 posterior sampling
```

可用于论文背景，不建议现在实现。

## 10. MultiDiffusion / Overlap Fusion：很适合做 gap/窗口实验

MultiDiffusion 的核心是把多个 diffusion generation paths 融合成一个一致输出，不需要训练。参考：MultiDiffusion: Fusing Diffusion Paths for Controlled Image Generation, https://arxiv.org/abs/2302.08113

音频版本可以这样改：

```text
window 1: A_context + bridge_left
window 2: bridge_center
window 3: bridge_right + B_context
```

**批注：这个或许可以生成很长的 transition，或许可以 mark 一下**

每个窗口跑同一个 AnyAccomp prior，然后在重叠区域做加权融合：

```text
mel_final[t] =
  sum_i w_i[t] * mel_i[t] / sum_i w_i[t]
```

为什么有用：

```text
短窗口可能比 30s OOD transition 更容易生成
overlap 可以保证局部一致
```

缺点：

```text
AnyAccomp 需要多次采样，成本更高
窗口间可能出现节奏漂移
```

可展示：

```text
overlap weights curve
window consistency loss
crossfade gap energy
```

这是一个很好的 training-free 工程卖点。

## 11. Attention / Feature Injection：概念强，但当前不优先

图像里有很多 tuning-free attention 控制方法：

- Prompt-to-Prompt 用 cross-attention 控制编辑区域：https://arxiv.org/abs/2208.01626
- MasaCtrl 用 mutual self-attention 从 source query 内容和纹理，增强一致性：https://arxiv.org/abs/2304.08465
- Null-text inversion 通过真实样本 inversion 后优化 unconditional embedding 做高保真编辑：https://arxiv.org/abs/2211.09794

这些思想可以启发音乐：

```text
让 middle region attend to A/B prompt features
或者把 A/B edge 的 hidden features 注入 middle
```

但问题是：

```text
AnyAccomp 的 transformer 结构不一定方便 hook
audio mel token 的 attention 可解释性弱于图像 cross-attention
实现风险比 ILVR/DPS 高
```

建议：

```text
作为 future work，不作为当前主线。
```

## 12. Noise / Trajectory Anchoring

这是 SDEdit 和 inversion 的中间路线。

做法：

```text
1. 把 init_mel forward 到某个 t，得到 noised init trajectory
2. 采样时不直接拉 mel，而是部分复用 noise_ref 或 trajectory_ref
3. 越靠近 edge，复用越强；越靠近 center，复用越弱
```

形式：

```python
noise = alpha(s, t) * noise_ref + (1 - alpha(s, t)) * randn
```

或者：

```python
xt = alpha(s, t) * xt_ref + (1 - alpha(s, t)) * xt_model
```

和 RePaint 区别：

```text
RePaint 拉 data-like y_t
trajectory anchoring 拉 noised trajectory / noise seed
```

可能更温和。

可展示：

```text
alpha over playback time
alpha over sampling time
edge distance vs diversity
```

这是一个值得实现的小方法，复杂度低于 DPS。

## 13. CFG / Guidance Schedule

AnyAccomp 里有 CFG：

```text
flow_pred = cond + cfg * (cond - uncond)
```

当前 cfg 是常数。training-free 改法：

```text
cfg(t) dynamic schedule
```

候选：

```text
early low cfg, late high cfg
early high cfg, late low cfg
center high cfg, edge low cfg
edge high cfg, center low cfg
```

直觉：

```text
early stage 决定大结构
late stage 决定细节
```

如果 OOD 时 CFG 太强，可能让模型过度追 vocal condition，伴奏变差。可以试：

```python
cfg_t = cfg_min + (cfg_max - cfg_min) * schedule(t)
```

可展示：

```text
cfg schedule curve
RMS / onset / edge distance / blankness
```

这个方法工程成本很低，很适合加。
**批注：我觉得如果对歌曲质量提高有帮助的话可以加**

## 14. Beat-Aware Guidance：项目里可能最有价值

用户真实抱怨经常是：

```text
beat 没对上
gap 太长
进入点怪
```

所以 training-free 方法不一定要动模型内部，也可以动输入和采样约束：

```text
beat-grid aligned prompt / xt partition
beat-aware energy curve
```

具体：

```text
1. A cut 和 B cut 不只按秒数，而是 snap 到 beat phase**批注：之前已经做了**
2. 0 beat gap 也保留 20-80ms margin，避免 transient 被截断**批注：之前已经做了**
3. 在 xt 内生成 target energy curve，使 beat positions 附近能量更自然**批注：这个和 FreeDoM 类似**
4. 用 beat/onset proxy energy 做 guidance**批注：这个和 FreeDoM 类似**
```

可展示：

```text
beat grid plot
vocal onset plot
generated accompaniment onset plot
beat-phase error histogram
```

这比 “ILVR 听起来更好” 更容易说服人。

## 15. 可以写进报告的方法名

建议把我们的方法包装成：

```text
Training-Free Prompted Flow Bridge
```

组成：

```text
1. Native Left/Right Prompt Infilling
2. Beat-Aligned Zero-Gap Vocal Stitching
3. Optional Sampling-Time Consistency Guidance
   - SDEdit initialization
   - RePaint consistency
   - ILVR low-frequency refinement
   - Energy/DPS guidance
```

论文风格表述：

```text
We avoid fine-tuning due to limited paired transition data and single-GPU constraints.
Instead, we exploit the pretrained flow-matching prior through training-free
sampling-time controls.
```

中文表述：

```text
在缺少成对转场数据和大算力的条件下，我们不训练新模型，
而是在预训练 AnyAccomp 的 flow 采样轨迹上加入 prompt、节拍和一致性约束。
```

## 16. Ablation 怎么做得“看起来有东西”

即使听感差异不明显，也可以展示：

### 16.1 Prompt Length Curve

```text
0+30+0
2+26+2
7+16+7
9+12+9
```

指标：

```text
edge mel distance
RMS discontinuity at A->transition
RMS discontinuity at transition->B
onset correlation
human preference
```

### 16.2 Guidance Strength Curve

```text
lambda_max or guidance_scale:
0 / 0.02 / 0.05 / 0.08 / 0.15
```

指标：

```text
edge consistency improves as lambda increases
blankness/artifact increases if lambda too large
```

这个能自然讲出 trade-off。

### 16.3 Gap / Margin Curve

即使是 0 beat gap，也可以试：

```text
margin:
0ms / 20ms / 50ms / 80ms / 120ms
```

目标：

```text
避免 transient 被硬切
保持 beat 紧接
```

指标：

```text
click/transient discontinuity
short-time RMS jump
spectral flux jump
```

### 16.4 OOD Failure Taxonomy

不要假装全部成功。可以把失败类型分类：

```text
weak beat
very fast tempo
dense vocal
separation artifacts
non-pop arrangement
```

然后说明：

```text
training-free guidance improves edge consistency,
but cannot fully solve OOD musical prior mismatch.
```

这比只报好结果更可信。

## 17. 最值得实现的下一步

按性价比排序：

### P0: 把 manual-cut prompt pipeline 封成脚本

输入：

```text
song A path
song B path
A cut time
B cut time
A duration
B duration
left/right prompt seconds
edit mode
```

输出：

```text
candidate metadata
stitched vocal
init accompaniment
AnyAccomp output
mixed transition
full song
QA plots
```

### P1: 加 prompt length sweep

自动跑：

```text
0/2/7/9s prompt
```

自动出：

```text
curve png
summary csv
audition folder
```

### P2: 加 energy-guided sampler

先不做复杂可微音频指标，只做 mel-domain：

```text
edge mel loss
RMS envelope loss
onset proxy loss
anti-blank loss
```

### P3: 加 CFG schedule

工程简单，可能有可见曲线。

### P4: Multi-window / overlap fusion

适合展示，但实现成本更高。

## 18. 最终建议

如果目标是项目展示，我建议主线变成：

```text
Prompted Flow Bridge:
  A/B source separation
  manual or metadata-based cut
  beat-aligned zero-gap stitching
  native AnyAccomp left/right prompt infilling
  training-free sampling controls
```

其中训练无关方法的优先级：

```text
1. prompt length control
2. SDEdit t_start control
3. ILVR low-frequency edge consistency
4. DPS/FreeDoM-style energy guidance
5. CFG schedule
6. MultiDiffusion overlap fusion
```

对外最稳的说法：

```text
Due to limited data and compute, we focus on training-free control of a pretrained
flow-matching accompaniment model. Our method does not claim to solve all OOD
music cases, but provides interpretable controls over prompt context, edge
consistency, and beat-aligned transition construction.
```

## 参考资料

- SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations, https://arxiv.org/abs/2108.01073
- RePaint: Inpainting using Denoising Diffusion Probabilistic Models, https://arxiv.org/abs/2201.09865
- Diffusion Posterior Sampling for General Noisy Inverse Problems, https://arxiv.org/abs/2209.14687
- FreeDoM: Training-Free Energy-Guided Conditional Diffusion Model, https://arxiv.org/abs/2303.09833
- Universal Guidance for Diffusion Models, https://arxiv.org/abs/2302.07121
- DDRM: Denoising Diffusion Restoration Models, https://ddrm-ml.github.io/
- MultiDiffusion: Fusing Diffusion Paths for Controlled Image Generation, https://arxiv.org/abs/2302.08113
- Prompt-to-Prompt Image Editing with Cross Attention Control, https://arxiv.org/abs/2208.01626
- MasaCtrl: Tuning-Free Mutual Self-Attention Control, https://arxiv.org/abs/2304.08465
- Null-text Inversion for Editing Real Images using Guided Diffusion Models, https://arxiv.org/abs/2211.09794
