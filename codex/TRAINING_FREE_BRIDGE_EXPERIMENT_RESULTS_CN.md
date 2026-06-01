# 2+26+2 Training-Free Bridge 对比实验结果

日期：2026-05-31

## 0. 省流结论

### 最终建议

| 角色 | 方法 | 是否进 pipeline | 理由 |
|---|---|---|---|
| 主 pipeline | **AnyAccomp native left/right prompt / prompt-only** | **是** | 最稳定，听感主观上最可信；T2 综合分最高，T1 也没有明显失败。 |
| 可选增强 | **ILVR light** | **可作为高级选项/ablation** | 两个测试对象的 3-seed 均值里，non-SDEdit 中 energy correlation 和 beat error 最好；但听感收益不一定明显。 |
| 组合实验 | **ILVR light + FreeDoM medium** | **不建议默认开启** | 相比 ILVR 单独版只带来极小 energy/beat 改善，同时 RMS 下降、edge mel 略差；不像 `1+1 > 1`。 |
| 展示性方法 | **FreeDoM medium** | **不默认开启** | 没有 silence/clipping，安全；但指标提升很小。适合当“training-free controllability + metrics curve”的工作量展示。 |
| 调参 baseline | **CFG schedule** | **不建议默认开启** | 没有稳定超过 prompt-only；可以作为 baseline 踩一脚。 |
| 负/控制 baseline | **SDEdit** | **不进 pipeline** | seed0 指标很好，但有过音量变小/过度贴 init 的风险；适合做 control，不适合主叙事。 |

一句话版本：

```text
真正该放进主 pipeline 的是 prompt-only left/right prompt。
ILVR light 可以作为 optional switch 和 ablation。
FreeDoM/CFG/SDEdit 都不要默认打开，放到报告里当 training-free 对照组。
```

### 哪个好，哪个烂

- **最好用的默认方案**：V0 prompt-only。它没有花活，但最稳，最像 AnyAccomp 原本擅长的用法。
- **客观指标最漂亮的 non-SDEdit**：V5 ILVR light。T1/T2 的 confirmation 里 beat error 最低、energy corr 最高，但 edge mel 在 T1 稍差。
- **ILVR + FreeDoM medium**：不是明显 1+1 > 1。它几乎复制 ILVR 的 energy/beat 优点，但没有额外明显收益，还让 RMS 更低、edge mel 稍差。
- **FreeDoM medium**：不烂，但提升太小。可以说它提供了可解释的 energy guidance 和曲线，不要说它显著提升听感。
- **CFG linear-up**：这次不值得吹。T1/T2 3-seed 均值都不如 prompt-only。
- **SDEdit**：seed0 指标很亮眼，但稳定性风险最大。适合“看，我们试过，它可能过度复制或能量异常”的 control。

### 汇总图

```text
outputs/experiments/training_free_bridge_2p26p2/combined_pilot_metrics.png
outputs/experiments/training_free_bridge_2p26p2/combined_confirmation_metrics.png
outputs/experiments/training_free_bridge_2p26p2/combined_confirmation_score.png
outputs/experiments/training_free_bridge_2p26p2/combined_ilvr_freedom_ablation_metrics.png
outputs/experiments/training_free_bridge_2p26p2/combined_ilvr_freedom_delta_vs_ilvr.png
```

`combined_confirmation_score.png` 是一个归一化综合分，只用于快速看趋势：energy correlation、beat error、RMS、edge mel 四项合成。它不是听感分数。

## 1. 实验设置

本实验比较 AnyAccomp 原生 left/right prompt、CFG schedule、FreeDoM-style energy guidance、ILVR 和 SDEdit control。所有实验保持同一结构：

```text
30s transition = A 15s + B 15s
prompt layout = 2s left_prompt + 26s generated middle + 2s right_prompt
gap = 0s / 0 beats
n_timesteps = 50
device = cuda
AnyAccomp weights 不训练、不 finetune
```

输出根目录：

```text
outputs/experiments/training_free_bridge_2p26p2/
```

每个 variant 目录包含：

```text
accompaniment.wav/mp3
mixed_transition.wav/mp3
transition.wav/mp3
full_song.wav/mp3
generation_config.json
edit_summary.json
bridge_metrics/metrics.json
bridge_metrics/energy.png
bridge_metrics/onset.png
```

完整汇总表：

```text
outputs/experiments/training_free_bridge_2p26p2/summary_metrics.csv
outputs/experiments/training_free_bridge_2p26p2/summary.json
```

## 2. 固定测试切点

| Test | A 段 | B 段 | Candidate |
|---|---:|---:|---|
| T1 | `jishou_mushoku` 78.69s-93.69s | `nijugoji_jounetsu` 2.72s-17.72s | `outputs/sessions/index_jishou_nijugoji_prompt7_xt16/candidates/cand_jishou_A93p69_nijugoji_B2p72_equal15_prompt2_xt26_noilvr` |
| T2 | `glow` 115.50s-130.50s | `nijugoji_jounetsu` 2.72s-17.72s | `outputs/sessions/glow130p5_nijugoji2p72_prompt2_noilvr/candidates/cand_glow_A130p5_nijugoji_B2p72_equal15_prompt2_noilvr` |

Beat metric 使用原曲 beat grid 映射到本地 30s transition。解释时不把 vocal/accomp onset correlation 当作唯一节奏指标，因为人声和伴奏可能有反拍、切分或延迟进入。

## 3. Variant 表

| ID | 方法 | 参数 |
|---|---|---|
| V0 | prompt-only baseline | `edit_modes=none`, `cfg=3.0`, `cfg_schedule=constant` |
| V1 | CFG linear down | `edit_modes=none`, `cfg_schedule=linear_down`, `cfg_max=4.0`, `cfg_min=2.0` |
| V2 | CFG linear up | `edit_modes=none`, `cfg_schedule=linear_up`, `cfg_min=1.5`, `cfg_max=3.5` |
| V3 | FreeDoM light | `freedom_scale=0.005`, `energy=1.0`, `edge=0.2`, `anti_silence=0.1`, `beat=0.0` |
| V4 | FreeDoM medium | `freedom_scale=0.02`, `energy=1.0`, `edge=0.5`, `anti_silence=0.1`, `beat=0.0` |
| V5 | ILVR light reference | `lambda_max=0.08`, `lambda_min=0.01`, `beta=1.5`, `pull_until_t=0.5` |
| V6 | SDEdit control | `t_start=0.20` |
| V7 | ILVR + FreeDoM medium | V5 ILVR light + V4 FreeDoM medium |

Pilot 跑 seed 0 的 V0-V6。Confirmation 跑 V0、最佳 CFG、最佳 FreeDoM、V5 的 seed 1/2，并和 seed 0 合并成 3-seed 均值。

## 4. Pilot 指标

### T1: jishou_mushoku -> nijugoji_jounetsu

| Variant | energy corr ↑ | beat error ↓ | beat phase | RMS | edge mel ↓ | silence | clip |
|---|---:|---:|---|---:|---:|---:|---:|
| V0 prompt-only | 0.4802 | 0.1609 | offbeat | 0.1212 | 0.0122 | 0 | 0 |
| V1 CFG down | 0.4746 | 0.1632 | downbeat | 0.1255 | 0.0114 | 0 | 0 |
| V2 CFG up | 0.4945 | 0.1629 | downbeat | 0.1267 | 0.0116 | 0 | 0 |
| V3 FreeDoM light | 0.4826 | 0.1616 | offbeat | 0.1347 | 0.0111 | 0 | 0 |
| V4 FreeDoM medium | 0.4842 | 0.1602 | offbeat | 0.1282 | 0.0114 | 0 | 0 |
| V5 ILVR light | 0.5622 | 0.1599 | downbeat | 0.1194 | 0.0115 | 0 | 0 |
| V6 SDEdit t020 | 0.7958 | 0.1164 | downbeat | 0.1546 | 0.0140 | 0 | 0 |

### T2: glow -> nijugoji_jounetsu

| Variant | energy corr ↑ | beat error ↓ | beat phase | RMS | edge mel ↓ | silence | clip |
|---|---:|---:|---|---:|---:|---:|---:|
| V0 prompt-only | 0.8406 | 0.1252 | downbeat | 0.1799 | 0.0153 | 0 | 0 |
| V1 CFG down | 0.8389 | 0.1330 | downbeat | 0.1659 | 0.0157 | 0 | 0 |
| V2 CFG up | 0.8396 | 0.1277 | downbeat | 0.1792 | 0.0153 | 0 | 0 |
| V3 FreeDoM light | 0.8396 | 0.1301 | downbeat | 0.1876 | 0.0159 | 0 | 0 |
| V4 FreeDoM medium | 0.8392 | 0.1278 | downbeat | 0.1711 | 0.0154 | 0 | 0 |
| V5 ILVR light | 0.8475 | 0.1171 | downbeat | 0.1445 | 0.0161 | 0 | 0 |
| V6 SDEdit t020 | 0.9098 | 0.1206 | downbeat | 0.1617 | 0.0159 | 0 | 0 |

## 5. Confirmation 均值

### T1: seed 0/1/2

| Variant | n | energy corr ↑ | onset corr | beat error ↓ | phase | RMS | edge mel ↓ | silence | clip |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| V0 prompt-only | 3 | 0.4482 | 0.0768 | 0.1393 | downbeat | 0.1181 | 0.0121 | 0 | 0 |
| V2 CFG up | 3 | 0.4156 | 0.0637 | 0.1417 | downbeat | 0.1297 | 0.0114 | 0 | 0 |
| V4 FreeDoM medium | 3 | 0.4422 | 0.0721 | 0.1395 | downbeat | 0.1255 | 0.0113 | 0 | 0 |
| V5 ILVR light | 3 | 0.5017 | 0.0951 | 0.1366 | downbeat | 0.1212 | 0.0128 | 0 | 0 |

### T2: seed 0/1/2

| Variant | n | energy corr ↑ | onset corr | beat error ↓ | phase | RMS | edge mel ↓ | silence | clip |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| V0 prompt-only | 3 | 0.7201 | 0.1788 | 0.1053 | downbeat | 0.1659 | 0.0156 | 0 | 0 |
| V2 CFG up | 3 | 0.6979 | 0.1457 | 0.1111 | downbeat | 0.1680 | 0.0157 | 0 | 0 |
| V4 FreeDoM medium | 3 | 0.7202 | 0.1778 | 0.1065 | downbeat | 0.1650 | 0.0158 | 0 | 0 |
| V5 ILVR light | 3 | 0.7439 | 0.2123 | 0.0994 | downbeat | 0.1427 | 0.0156 | 0 | 0 |

## 6. ILVR + FreeDoM 组合实验

追加实验：

```text
V7 = ILVR light + FreeDoM medium
edit_mode = ilvr_freedom
ILVR: lambda_max=0.08, lambda_min=0.01, beta=1.5, pull_until_t=0.5
FreeDoM: scale=0.02, energy=1.0, edge=0.5, anti_silence=0.1, beat=0.0, until_t=0.65
```

组合逻辑是在每个 Euler step 后先做 ILVR low-frequency temporal refinement，再做 FreeDoM energy-gradient correction。

### V7 对比均值

| Test | Variant | n | energy corr ↑ | onset corr | beat error ↓ | phase | RMS | edge mel ↓ | silence | clip |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| T1 | V0 prompt-only | 3 | 0.4482 | 0.0768 | 0.1393 | downbeat | 0.1181 | 0.0121 | 0 | 0 |
| T1 | V4 FreeDoM medium | 3 | 0.4422 | 0.0721 | 0.1395 | downbeat | 0.1255 | 0.0113 | 0 | 0 |
| T1 | V5 ILVR light | 3 | 0.5017 | 0.0951 | 0.1366 | downbeat | 0.1212 | 0.0128 | 0 | 0 |
| T1 | V7 ILVR+FreeDoM | 3 | 0.5024 | 0.0942 | 0.1367 | downbeat | 0.1188 | 0.0129 | 0 | 0 |
| T2 | V0 prompt-only | 3 | 0.7201 | 0.1788 | 0.1053 | downbeat | 0.1659 | 0.0156 | 0 | 0 |
| T2 | V4 FreeDoM medium | 3 | 0.7202 | 0.1778 | 0.1065 | downbeat | 0.1650 | 0.0158 | 0 | 0 |
| T2 | V5 ILVR light | 3 | 0.7439 | 0.2123 | 0.0994 | downbeat | 0.1427 | 0.0156 | 0 | 0 |
| T2 | V7 ILVR+FreeDoM | 3 | 0.7445 | 0.2130 | 0.0991 | downbeat | 0.1397 | 0.0162 | 0 | 0 |

### V7 结论

不是明确的 `1+1 > 1`。

V7 相比 V5 ILVR light：

- T1 energy corr 只提升 `+0.0007`，beat error 基本不变，RMS 下降，edge mel 略差。
- T2 energy corr 提升 `+0.0006`，beat error 改善 `0.0003s`，onset corr 提升 `+0.0007`，但 RMS 下降约 `0.0030`，edge mel 变差约 `0.0006`。
- 两个测试都没有 silence/clipping，说明组合是安全的，但收益太小，不能说协同明显。

实用建议：

```text
主线仍然用 prompt-only。
默认高级选项用 ILVR light。
FreeDoM medium 单独保留为 controllability/curve 展示。
ILVR+FreeDoM 不默认进入 pipeline，只作为“组合不显著优于 ILVR”的 ablation。
```

组合实验图：

```text
outputs/experiments/training_free_bridge_2p26p2/combined_ilvr_freedom_ablation_metrics.png
outputs/experiments/training_free_bridge_2p26p2/combined_ilvr_freedom_delta_vs_ilvr.png
```

## 7. Demo 路径

### T1 pilot seed0

| Variant | Mixed transition | Full song |
|---|---|---|
| V0 prompt-only | `outputs/experiments/training_free_bridge_2p26p2/T1_jishou_to_jounetsu/V0_prompt_only_seed0/mixed_transition.mp3` | `outputs/experiments/training_free_bridge_2p26p2/T1_jishou_to_jounetsu/V0_prompt_only_seed0/full_song.mp3` |
| V2 CFG up | `outputs/experiments/training_free_bridge_2p26p2/T1_jishou_to_jounetsu/V2_cfg_linear_up_seed0/mixed_transition.mp3` | `outputs/experiments/training_free_bridge_2p26p2/T1_jishou_to_jounetsu/V2_cfg_linear_up_seed0/full_song.mp3` |
| V4 FreeDoM medium | `outputs/experiments/training_free_bridge_2p26p2/T1_jishou_to_jounetsu/V4_freedom_medium_seed0/mixed_transition.mp3` | `outputs/experiments/training_free_bridge_2p26p2/T1_jishou_to_jounetsu/V4_freedom_medium_seed0/full_song.mp3` |
| V5 ILVR light | `outputs/experiments/training_free_bridge_2p26p2/T1_jishou_to_jounetsu/V5_ilvr_light_seed0/mixed_transition.mp3` | `outputs/experiments/training_free_bridge_2p26p2/T1_jishou_to_jounetsu/V5_ilvr_light_seed0/full_song.mp3` |
| V6 SDEdit | `outputs/experiments/training_free_bridge_2p26p2/T1_jishou_to_jounetsu/V6_sdedit_t020_seed0/mixed_transition.mp3` | `outputs/experiments/training_free_bridge_2p26p2/T1_jishou_to_jounetsu/V6_sdedit_t020_seed0/full_song.mp3` |

### T2 pilot seed0

| Variant | Mixed transition | Full song |
|---|---|---|
| V0 prompt-only | `outputs/experiments/training_free_bridge_2p26p2/T2_glow_to_jounetsu/V0_prompt_only_seed0/mixed_transition.mp3` | `outputs/experiments/training_free_bridge_2p26p2/T2_glow_to_jounetsu/V0_prompt_only_seed0/full_song.mp3` |
| V2 CFG up | `outputs/experiments/training_free_bridge_2p26p2/T2_glow_to_jounetsu/V2_cfg_linear_up_seed0/mixed_transition.mp3` | `outputs/experiments/training_free_bridge_2p26p2/T2_glow_to_jounetsu/V2_cfg_linear_up_seed0/full_song.mp3` |
| V4 FreeDoM medium | `outputs/experiments/training_free_bridge_2p26p2/T2_glow_to_jounetsu/V4_freedom_medium_seed0/mixed_transition.mp3` | `outputs/experiments/training_free_bridge_2p26p2/T2_glow_to_jounetsu/V4_freedom_medium_seed0/full_song.mp3` |
| V5 ILVR light | `outputs/experiments/training_free_bridge_2p26p2/T2_glow_to_jounetsu/V5_ilvr_light_seed0/mixed_transition.mp3` | `outputs/experiments/training_free_bridge_2p26p2/T2_glow_to_jounetsu/V5_ilvr_light_seed0/full_song.mp3` |
| V6 SDEdit | `outputs/experiments/training_free_bridge_2p26p2/T2_glow_to_jounetsu/V6_sdedit_t020_seed0/mixed_transition.mp3` | `outputs/experiments/training_free_bridge_2p26p2/T2_glow_to_jounetsu/V6_sdedit_t020_seed0/full_song.mp3` |

### V7 ILVR+FreeDoM seed0

| Test | Mixed transition | Full song |
|---|---|---|
| T1 | `outputs/experiments/training_free_bridge_2p26p2/T1_jishou_to_jounetsu/V7_ilvr_freedom_medium_seed0/mixed_transition.mp3` | `outputs/experiments/training_free_bridge_2p26p2/T1_jishou_to_jounetsu/V7_ilvr_freedom_medium_seed0/full_song.mp3` |
| T2 | `outputs/experiments/training_free_bridge_2p26p2/T2_glow_to_jounetsu/V7_ilvr_freedom_medium_seed0/mixed_transition.mp3` | `outputs/experiments/training_free_bridge_2p26p2/T2_glow_to_jounetsu/V7_ilvr_freedom_medium_seed0/full_song.mp3` |

## 8. 曲线路径示例

每个 variant 都保存 energy/onset 曲线。示例：

```text
outputs/experiments/training_free_bridge_2p26p2/T1_jishou_to_jounetsu/V4_freedom_medium_seed0/bridge_metrics/energy.png
outputs/experiments/training_free_bridge_2p26p2/T1_jishou_to_jounetsu/V4_freedom_medium_seed0/bridge_metrics/onset.png
outputs/experiments/training_free_bridge_2p26p2/T1_jishou_to_jounetsu/V4_freedom_medium_seed0/cfg_schedule.png
outputs/experiments/training_free_bridge_2p26p2/T1_jishou_to_jounetsu/V4_freedom_medium_seed0/freedom_guidance_scale.png
outputs/experiments/training_free_bridge_2p26p2/T2_glow_to_jounetsu/V5_ilvr_light_seed0/bridge_metrics/energy.png
outputs/experiments/training_free_bridge_2p26p2/T2_glow_to_jounetsu/V5_ilvr_light_seed0/bridge_metrics/onset.png
```

## 9. 结论

1. Prompt-only 仍然是很强的 baseline。AnyAccomp 原生 left/right prompt 已经提供了主要的边界风格和上下文约束。
2. CFG schedule 没有稳定超过 prompt-only。T1 pilot 中 linear-up 略好，但 3-seed 均值低于 prompt-only；T2 也是类似结果。CFG 可以作为稳定性/能量调节项，但目前不适合作为核心 claim。
3. FreeDoM 没有造成 silence 或 clipping，说明弱 guidance 是安全的；但指标提升非常小。它更适合用于展示 objective curve / controllability，而不是宣称听感明显提升。
4. ILVR light 在两个测试对象的 3-seed 均值里给出最好的 non-SDEdit energy correlation 和 beat error。但它仍然应定位成 weak reference，因为听感收益可能不显著。
5. ILVR + FreeDoM 组合没有明显超过 ILVR 单独版；组合方法不建议作为默认 pipeline。
6. SDEdit seed0 的 energy correlation 很高，且这两组没有出现 quiet collapse；但之前实验观察到 SDEdit 可能让伴奏变小或过度贴 init，所以这里只保留为 optional control，不作为主方法。
7. `beat_best_phase` 比 vocal/accomp onset correlation 更适合作为 rhythm 指标。T1 pilot 中有 offbeat 最优的情况，说明低 onset correlation 不一定等于节奏错位。

论文/报告叙事建议：

```text
We use AnyAccomp native left/right prompts as the primary bridge infilling baseline,
then add training-free sampling-time controls and objective bridge diagnostics.
Prompt-only remains strong; weak guidance methods mainly improve controllability
and produce measurable curve differences without requiring finetuning.
```
