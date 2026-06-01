# 最终 Presentation-Oriented Ablation 总结

日期：2026-06-01

## 1. 最终定位

这一轮实验后的结论应该收敛到：

```text
AnyAccomp native left/right prompt 是主方法。
ILVR / FreeDoM / SDEdit / CFG 等 training-free 控制不应被叙述成“解决 OOD 拼接”，
而应被叙述成 sampling-time regularizers，并用客观指标证明它们确实改变了转场的一致性。
```

T1 `jishou_mushoku -> nijugoji_jounetsu` 仍然是 limitation case。它证明 OOD rhythm-critical pair 不是靠加大 guidance 就能稳定解决的。

T2 `glow -> nijugoji_jounetsu` 是主 demo case。它说明在歌曲兼容性较好时，prompt-conditioned bridge infilling 是可听的。

## 2. 已实现内容

新增或扩展的主要实现：

```text
vocalbridge/bridge_metrics.py
  - edge mel distance
  - full/low/mid-band energy curve correlation
  - full/low-band onset proxy correlation
  - RMS edge discontinuity
  - mel stats drift
  - composite diagnostic score

vocalbridge/candidate_selector.py
scripts/08e_select_candidates.py
  - multi-candidate selector API
  - default strategy=first，保证不影响现有行为
  - composite strategy 预留给后续自动选候选

scripts/build_prompt_bridge_candidate.py
  - 构造 15s A + 15s B 的 prompt bridge candidate
  - 支持 fixed seconds prompt 和 beat-derived prompt

scripts/run_final_presentation_ablation.py
  - 一键跑最终 ablation
  - 输出 summary_metrics.csv / regularizer_deltas.csv / aggregate_metrics.csv
  - 输出 combined_metrics.png / regularizer_deltas.png
  - 输出 FINAL_PRESENTATION_ABLATION_REPORT.md
```

这些改动默认不替换主 pipeline；它们是实验、报告和候选评估工具。

## 3. 实验设置

实验输出目录：

```text
outputs/experiments/final_presentation_ablation/
```

测试对象：

```text
T1: jishou_mushoku 78.69s-93.69s -> nijugoji_jounetsu 2.72s-17.72s
T2: glow 115.50s-130.50s -> nijugoji_jounetsu 2.72s-17.72s
```

Prompt layout：

```text
L0_fixed2: 2s + 26s + 2s
L1_4beat: 4-beat prompt + middle + 4-beat prompt
L2_8beat: 8-beat prompt + middle + 8-beat prompt
```

方法：

```text
M0_prompt_only
M1_ilvr_light
M2_freedom_energy_edge_light
M3_freedom_energy_edge_medium
M4_ilvr_freedom_energy_edge
M5_sdedit_t020
```

## 4. 省流结论

从 36 个 run 的平均指标看：

| 方法 | 结论 |
|---|---|
| Prompt-only | 默认主方法，听感 baseline，尤其 T2 最可靠。 |
| ILVR light | 最适合作为 report 主 regularizer；energy corr 平均 +0.0733，lowband corr 平均 +0.0886。 |
| FreeDoM light | 单独效果很弱，但 edge-jump 平均改善 +0.0012，可作为 proof-of-work 控制项。 |
| ILVR + FreeDoM | composite 平均最高于 ILVR 单独，但 edge jump 更差；可作为 ablation，不建议默认。 |
| SDEdit t=0.20 | 指标最高，energy corr 平均 +0.2351，lowband corr 平均 +0.2635；但应作为 strong-init-prior control，不直接 claim 听感最好。 |

推荐最终叙事：

```text
Prompt-only is the strongest listening baseline.
ILVR is the cleanest measurable regularizer.
FreeDoM is a weak differentiable-control proof of work.
SDEdit is a strong control / upper-bound for init-matching metrics.
OOD rhythm-critical transitions remain unsolved without training or stronger rhythm-conditioned models.
```

## 5. 报告资产

核心文件：

```text
outputs/experiments/final_presentation_ablation/FINAL_PRESENTATION_ABLATION_REPORT.md
outputs/experiments/final_presentation_ablation/summary_metrics.csv
outputs/experiments/final_presentation_ablation/regularizer_deltas.csv
outputs/experiments/final_presentation_ablation/aggregate_metrics.csv
outputs/experiments/final_presentation_ablation/combined_metrics.png
outputs/experiments/final_presentation_ablation/regularizer_deltas.png
```

试听文件在：

```text
outputs/experiments/final_presentation_ablation/<test>/<layout>/<variant>/mixed_transition.mp3
outputs/experiments/final_presentation_ablation/<test>/<layout>/<variant>/accompaniment.mp3
```

## 6. 最终建议

项目默认 pipeline 不建议打开 ILVR / FreeDoM / SDEdit。默认保留：

```text
separation
manual/heuristic cut
15s A + 15s B vocal stitch
AnyAccomp left/right prompt bridge infilling
mix
metrics
```

报告中可以加入：

```text
1. prompt-only demo: T2, L0_fixed2
2. ILVR regularizer metric table: energy / lowband improvement
3. FreeDoM proof-of-work: edge jump / differentiable target control
4. SDEdit control: high metric, high risk
5. limitation demo: T1 cannot be fixed by training-free controls
```

这样更诚实，也更容易防守：我们没有声称 solved OOD，而是证明了一个 prompt-conditioned bridge pipeline，并系统性分析了 training-free controls 的边界。
