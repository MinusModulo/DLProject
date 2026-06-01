# Balanced Prompt + Gap-Centered ILVR 设计

## 背景

当前的小节实验已经把 A/B 切点固定，并按整数小节向两边扩张：

```text
A: cut 向左扩张
B: cut 向右扩张
中间可插入 1-2 halfbeat gap
```

但还有两个问题：

1. left prompt 和 right prompt 都取 2 小节时，秒数可能差很多。
2. ILVR 的空间曲线仍然默认“边缘强、中间弱”，不知道真正的 stitch blank 在哪里。

这会导致模型在最需要自由生成的空白/交界处仍然可能被原始 init mel 牵引，或者 prompt 条件左右不均衡。

## 目标

### 1. Prompt 时长尽可能一致

保持“prompt 按整数小节取”的原则，但不强制左右都是同样的小节数。

例如当前 T1：

```text
A 1 bar = 2.04s
B 1 bar = 1.39s
```

如果左右都取 2 bars：

```text
left prompt  = 4.09s
right prompt = 2.79s
```

更合理的是：

```text
left prompt  = A 2 bars = 4.09s
right prompt = B 3 bars = 4.18s
```

实现策略：

```text
给定 A_total_bars / B_total_bars，
搜索 left_prompt_bars >= min_prompt_bars，
搜索 right_prompt_bars >= min_prompt_bars，
且不超过各自 segment 总 bars，
选择 prompt 秒数差最小的一组。
```

### 2. Gap-centered ILVR mask

现有 ILVR 公式：

```text
xt <- xt + lambda(t, playback_position) * (lowpass(init) - lowpass(xt))
```

`lambda` 越大，越强地 pull 向 init accompaniment。

新的目标不是把 gap 处也 pull 向 init，而是：

```text
gap / stitch blank 区域完全自由生成；
离 gap 越远，ILVR pull 越强；
prompt 外侧和 transition 两端保留较强原曲低频结构。
```

因此定义一个 free mask：

```text
free_mask = 1.0  表示完全自由，不做 ILVR pull
free_mask = 0.0  表示按 lambda_max 做 ILVR pull
```

最终：

```text
lambda_play = lambda_min + (lambda_max - lambda_min) * (1 - free_mask)
lambda_play[gap_start:gap_end] = 0
```

其中 gap 位置从 candidate metadata 读取：

```text
gap_start_seconds = A_phrase.duration
gap_end_seconds   = A_phrase.duration + gap_seconds
```

但 AnyAccomp edit path 只更新 middle，不更新 prompt，所以需要换算到 middle frame：

```text
middle_start_seconds = left_prompt_seconds
gap_start_middle = gap_start_seconds - middle_start_seconds
gap_end_middle   = gap_end_seconds - middle_start_seconds
```

如果 gap 不在 generated middle 内，退回旧 ILVR 曲线。

## CLI / 实验

候选构造脚本增加：

```bash
--balance-prompt-duration
```

AnyAccomp edit 自动从 candidate metadata 中读取 gap，并启用 gap-centered ILVR debug 输出：

```text
edit/ilvr_lambda_curve.npy
edit/ilvr_lambda_curve.png
edit/ilvr_free_mask.npy
edit/ilvr_free_mask.png
```

推荐新实验：

```text
bar_outward_balanced_prompt_gap_1p0hb_ilvr_min20
bar_outward_balanced_prompt_gap_1p5hb_ilvr_min20
bar_outward_balanced_prompt_gap_2p0hb_ilvr_min20
```

每组继续导出：

```text
P0 prompt only
P1 ILVR light
P2 ILVR medium
P3 ILVR strong
```

## 注意

这里的 “mask=1” 是自由度语义，不是 ILVR pull 强度语义。

```text
free_mask = 1 -> lambda_play = 0 -> 完全自由创作
free_mask = 0 -> lambda_play 高 -> 更靠近 init low-frequency structure
```

所以不要把 free mask 直接当 lambda curve 用。

## 已实现与当前输出

实现文件：

```text
scripts/run_bar_aligned_prompt_ilvr_experiment.py
vocalbridge/anyaccomp_edit.py
vocalbridge/anyaccomp_backend.py
```

新增参数：

```bash
--balance-prompt-duration
```

当前 T1 上的 prompt 平衡结果：

```text
left_prompt  = A 2 bars = 4.087s
right_prompt = B 3 bars = 4.180s
```

gap-centered ILVR debug 输出：

```text
sample_00/edit/ilvr_free_mask.npy
sample_00/edit/ilvr_free_mask.png
sample_00/edit/ilvr_lambda_curve.npy
sample_00/edit/ilvr_lambda_curve.png
```

`2.0 halfbeat gap` 的检查结果：

```text
gap middle frames: 307 -> 409
free_mask[gap] = 1.0
lambda_curve[gap] = 0.0
```

新实验输出：

```text
outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858/
  bar_balanced_prompt_gapcenter_1p0hb_ilvr_min20/
  bar_balanced_prompt_gapcenter_1p5hb_ilvr_min20/
  bar_balanced_prompt_gapcenter_2p0hb_ilvr_min20/
```

每个目录下：

```text
P0_prompt_only_no_ilvr/mixed_transition.mp3
P1_ilvr_light/mixed_transition.mp3
P2_ilvr_medium/mixed_transition.mp3
P3_ilvr_strong/mixed_transition.mp3
```
