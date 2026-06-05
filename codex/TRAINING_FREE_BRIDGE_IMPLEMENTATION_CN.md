# Training-Free Bridge Controls 实现文档

日期：2026-05-31

## 目标

在不训练、不 finetune、不修改 pretrained weights 的前提下，增强当前 AnyAccomp bridge flow：

```text
left_prompt + generated_middle + right_prompt
```

主方法仍然是 AnyAccomp 原生 left/right prompt。新增方法只作为 sampling-time control：

```text
CFG schedule
FreeDoM-style energy guidance
bridge metrics / curves
```

SDEdit 和 ILVR 保留为 ablation。SDEdit 已观察到可能让伴奏能量变小，因此不作为主线方法。

## 关键设计

### 1. Prompt 区域不重复约束

AnyAccomp 的 left/right prompt 本来就是原曲 instrumental edge 的 mel feature。生成时模型只更新中间 middle。因此 FreeDoM / CFG guidance 只作用于 middle：

```text
[left_prompt | middle_xt | right_prompt]
               ^ only this part is updated
```

不要再对 left/right prompt 做额外 energy pull，否则只是重复约束已知区域。

### 2. 不强制 vocal onset 等于 accompaniment onset

人声可能是反拍进入，伴奏也可能有 syncopation。因此 FreeDoM 不做硬性的：

```text
accompaniment onset == vocal onset
```

默认使用更稳的目标：

```text
generated middle 的能量轮廓接近 init accompaniment middle
generated middle 的边界能量接近 prompt/instrumental edge
generated middle 不塌陷成 silence
可选 beat-phase loss 同时考虑正拍和反拍，取较小 loss
```

### 3. FreeDoM 是弱 guidance，不是替代模型

每个 flow step 后做一次小的 gradient correction：

```text
xt <- xt - scale(t) * grad_xt E(xt)
```

其中：

```text
scale(t) = freedom_scale * max(0, 1 - t)
```

默认只在 `t <= freedom_until_t` 时启用，避免 late-step 破坏细节。

## CLI

默认行为不变：

```bash
uv run python scripts/06_generate_accompaniment.py \
  --session outputs/sessions/demo \
  --edit-modes none
```

CFG schedule：

```bash
uv run python scripts/06_generate_accompaniment.py \
  --session outputs/sessions/demo \
  --edit-modes none \
  --left-prompt-seconds 2 \
  --right-prompt-seconds 2 \
  --cfg-schedule linear_down \
  --cfg-min 2.0 \
  --cfg-max 4.0
```

FreeDoM light：

```bash
uv run python scripts/06_generate_accompaniment.py \
  --session outputs/sessions/demo \
  --edit-modes freedom \
  --left-prompt-seconds 2 \
  --right-prompt-seconds 2 \
  --freedom-scale 0.02 \
  --freedom-energy-weight 1.0 \
  --freedom-edge-weight 0.5 \
  --freedom-anti-silence-weight 0.1 \
  --freedom-until-t 0.65
```

Metrics：

```bash
uv run python scripts/08b_compute_bridge_metrics.py \
  --session outputs/sessions/demo
```

## 输出

每个 sample 的 `edit/` 下保存：

```text
cfg_schedule.npy
cfg_schedule.png
freedom_guidance_scale.npy
freedom_guidance_scale.png
freedom_energy_curve.npy
freedom_energy_curve.png
generated_middle_<mode>.pt
generated_full_mel_<mode>.pt
generated_audio_<mode>.wav
edit_summary.json
```

metrics 脚本保存：

```text
bridge_metrics/metrics.csv
bridge_metrics/<candidate>_<sample>_metrics.json
bridge_metrics/<candidate>_<sample>_energy.png
bridge_metrics/<candidate>_<sample>_onset.png
```

## 推荐 ablation

固定 candidate、seed、prompt seconds：

```text
prompt-only constant cfg=3.0
prompt-only cfg linear_down 4.0->2.0
prompt-only cfg linear_up 1.5->3.5
FreeDoM light
FreeDoM medium
ILVR light
SDEdit t=0.20 optional
```

报告里不要只放听感结论，必须同时放：

```text
edge mel distance
RMS discontinuity
energy envelope correlation
beat-phase error
clipping
mostly silence
```

## 默认参数

```text
cfg_schedule = constant
cfg_min = cfg
cfg_max = cfg
freedom_scale = 0.02
freedom_energy_weight = 1.0
freedom_edge_weight = 0.5
freedom_beat_weight = 0.0
freedom_anti_silence_weight = 0.1
freedom_until_t = 0.65
```

`freedom_beat_weight` 默认 0，因为 beat/syncopation 容易误导；需要展示 beat-aware curve 时再打开。
