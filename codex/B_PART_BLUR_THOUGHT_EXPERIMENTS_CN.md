# B Part 变糊的思想实验与实验规划

日期：2026-06-01

## 0. 现象

用户观察：

```text
加 seed 后，C2 的 A part 突然正常了；
但 B part 开始变糊。
```

这个现象合理，不一定说明 C2 方向错了。更像是：

```text
seed 帮 A-side rhythm 找到了较好的采样 basin；
但 B-side 缺少足够近的结构 anchor，所以仍然被模型 prior / vocal condition 模糊化。
```

---

## 1. 当前 C2 设置复盘

当前 T1：

```text
A: jishou_mushoku 78.69s - 93.69s
B: nijugoji_jounetsu 2.72s - 17.72s
total = 30s
```

prompt layout：

```text
left_prompt  = 0s - 2s
xt           = 2s - 28s
right_prompt = 28s - 30s
```

对应到歌曲结构：

```text
0s - 15s   = A phrase
15s - 30s  = B phrase
```

因此：

```text
left_prompt:
  A 的开头 2s

right_prompt:
  B 的最后 2s，也就是 B phrase 的 13s - 15s

B phrase 开始处:
  15s 附近，位于 xt 中间，不是 prompt。
```

这点非常关键：模型虽然“看见”了 right prompt，但 right prompt 锚的是 B 结尾，不是 B 开头。

---

## 2. 思想实验

### 2.1 思想实验 A：A 为什么突然正常

假设 AnyAccomp 的 flow prior 有多个可能解：

```text
解 1：鼓点不明显、平滑 pad-like 伴奏
解 2：A-side rhythm 比较清晰
解 3：低频 pulse 比较强但音色差
```

在 seed 0 时，采样可能落到解 1。
在 seed 1/2 时，采样可能落到解 2。

C2 的 guidance 很轻：

```text
mean guidance / flow ratio ≈ 0.027
```

所以它更像在“偏置采样方向”，不是硬控制。seed 仍然很重要。

结论：

```text
A 变正常，可能是 seed + 轻 guidance 刚好进入了更好的 A-side rhythm basin。
```

### 2.2 思想实验 B：B 为什么更容易糊

B 的进入点在 15s，属于 generated middle 内部。

模型能利用的条件是：

```text
1. stitched vocal 的 B vocal
2. right_prompt 的 B 结尾 2s
3. init_mel / ILVR / FreeDoM 的弱低频约束
```

但问题是：

```text
right_prompt 离 B start 有 13s；
B start 附近没有原曲 accompaniment prompt；
B vocal 的 RMS 比 A 低很多；
模型可能不知道 B 刚进来应该是什么 groove。
```

metadata 里 B vocal 也确实更弱：

```text
A_phrase vocal RMS ≈ 0.132
B_phrase vocal RMS ≈ 0.067
```

这意味着 B 的 vocal conditioning 可能更弱，模型更容易退回模糊伴奏。

结论：

```text
B 糊，可能不是 seed 坏，而是 B start 没有足够近的 prompt/energy anchor。
```

### 2.3 思想实验 C：right prompt 锚错位置

当前 right_prompt 是 final 2s：

```text
B phrase 的 13s - 15s
```

但我们真正需要锚的是：

```text
B phrase 的 0s - 2s
```

如果把 B start 的原曲伴奏作为 prompt，理论上 B 的进入会更清楚。

问题是 AnyAccomp 原生接口只支持：

```text
[left_prompt | generated_middle | right_prompt]
```

它没有 internal prompt。

所以如果想锚 B start，有三个可能方向：

```text
1. 调整 layout，让 right_prompt 更靠近 B start。
2. 分段生成：A->transition 和 transition->B 分开生成。
3. 在 loss/guidance 中单独加强 B-start 附近的 init/drum/energy target。
```

### 2.4 思想实验 D：C2 metric 可能只看 A-side

我们之前的 rhythm metric 是有意只看：

```text
A-side generated middle
```

这是为了修正“不要看 B / 不要看 vocal”的旧 metric 问题。

但现在目标变成整体可听后，只看 A-side 不够。

需要新增：

```text
B-side lowband energy/onset metric
B-start 0-4s local metric
A/B boundary energy discontinuity
right prompt edge consistency
```

否则会出现：

```text
A 指标变好，但 B 听感变差。
```

---

## 3. 实验规划

### 3.1 实验 E1：B-side metric 拆分

先不生成新音频，只对已有 C2 seed0/1/2 做分析。

新增 metric：

```text
A-side generated:
  2s - 15s

B-start generated:
  15s - 20s

B-mid generated:
  20s - 28s

right prompt:
  28s - 30s
```

每段分别计算：

```text
lowband_energy_corr_vs_init
lowband_onset_corr_vs_init
rms
spectral_centroid_proxy
```

预期判断：

```text
如果 A corr 高而 B-start corr 低，说明 B start 缺 anchor。
如果 B-start RMS/energy 低，说明 B 发生能量塌陷。
如果 B-start onset 高但听感糊，说明 metric 仍不够。
```

补充：已经先跑了一版分段 metric，结果显示：

```text
A_generated  lowband_energy_corr ≈ 0.126
B_start      lowband_energy_corr ≈ 0.654
B_mid        lowband_energy_corr ≈ 0.744
right_prompt lowband_energy_corr ≈ 0.988
```

这说明一个更细的事实：

```text
B 不是完全没跟上低频能量；
真正的问题更可能在 transient、音色锐度、或者结构锚点的位置，
而不是单纯的“B-side lowband energy 不足”。
```

因此后续实验不能只看 lowband energy corr，还必须加：

```text
high-band onset / spectral centroid / attack sharpness
B-start local transient metric
right_prompt 对 B-start 的影响
```

### 3.2 实验 E2：增加 right_prompt 长度

测试：

```text
left_prompt = 2.25s 或 2.0s
right_prompt = 2s / 4s / 6s / 8s
```

直觉：

```text
right_prompt 越长，B 后半越稳定；
但它仍然不直接锚 B start。
```

如果 B 糊主要发生在 B 后半，right_prompt 变长应该改善。
如果 B 糊主要发生在 B 刚进来，right_prompt 变长可能无效。

当前分段 metric 支持一个推断：

```text
right_prompt 的 lowband corr 非常高，
说明 B 的结尾锚得很好；
但这不等于 B 的开头和中段一定清楚。
```

所以 right_prompt sweep 仍然值得做，但重点不该只看整体，而应重点看：

```text
B_start 0-5s
B_mid   5-13s
```

### 3.3 实验 E3：B-start weighted guidance

给 FreeDoM 增加一个 region weighting：

```text
在 B-start 附近 15s - 20s 加大 lowband_energy / lowband_onset target 权重。
```

目标不是强行复制 B 原曲，而是避免 B start 变成糊状 pad。

建议参数：

```text
B-start window = [A_duration, A_duration + 4s]
weight = 2.0 / 4.0
target = full instrumental init_mel 或 B drums+bass
```

这比 drums-only 全段 pull 更有针对性。

现在它比之前更像“必要项”而不是“可选项”，因为分段 metric 已经显示：

```text
B-start 的低频不是最弱，问题更可能是结构和瞬态。
所以最值得做的是在 B start 附近放一个局部强 anchor，
而不是全局加力。
```

### 3.4 实验 E4：两段式 generation

如果 E2/E3 都不行，考虑生成两段：

```text
Segment 1:
  A prompt -> transition middle

Segment 2:
  transition middle -> B prompt
```

或者更直接：

```text
A tail + short transition
B start + short continuation
```

再在 mel/audio 层 crossfade。

缺点：

```text
工程复杂；
两段生成之间可能出现不连续；
但它能让 B start 真的成为 prompt，而不是 xt 内部自由生成。
```

### 3.5 实验 E5：B vocal conditioning 检查

B vocal RMS 明显低于 A：

```text
A RMS ≈ 0.132
B RMS ≈ 0.067
```

可以测试：

```text
只把 B vocal phrase normalize 到接近 A vocal RMS；
不改 final mix 音量，只改 AnyAccomp conditioning vocal。
```

如果 B 变清楚，说明 B 糊和 vocal conditioning 强度有关。

---

## 4. 推荐执行顺序

优先级：

```text
1. E1：先补 B-side metrics，不生成新音频。
2. E2：right_prompt 4/6/8s sweep，低成本。
3. E3：B-start weighted lowband guidance。
4. E5：B vocal conditioning gain。
5. E4：两段式 generation，最后再做。
```

当前最可能有效的是：

```text
prompt boundary snap + B-start weighted guidance
```

原因：

```text
prompt boundary snap 已经证明对 A rhythm 非常有效；
B 糊大概率也是局部 anchor 不够，而不是全局 guidance 不够。
```

---

## 5. 需要避免的方向

暂时不要做：

```text
1. 继续加大全段 guidance eta。
2. 继续全段 drums-only pull。
3. 只看 A-side metric 就下结论。
```

因为这些已经显示：

```text
强 guidance 会不可听；
drums-only 全段 pull 没有明显收益；
A-side metric 不能解释 B part 糊的问题。
```

---

## 6. Prompt-only 断点 sweep

运行时间：2026-06-01

用户提出一个更强的判断：

```text
prompt 断点位置可能比 guidance 更重要。
```

因此做了一个“裸跑”实验：

```text
只使用 AnyAccomp native left/right prompt；
不使用 ILVR；
不使用 FreeDoM；
不使用 drums pull；
固定 seed=0；
扫描 left/right prompt seconds。
```

输出：

```text
outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858/
  prompt_boundary_sweep_prompt_only/
    ranked_prompt_boundary_sweep.csv
    prompt_only_boundary_sweep_summary.png
    L*/mixed_transition.mp3
```

### 6.1 重要结果

部分代表性结果：

| Variant | A energy | A onset | B-start energy | B-start onset | B-mid energy | RMS A/Bstart |
|---|---:|---:|---:|---:|---:|---|
| L2.50 R2.50 | 0.041 | 0.052 | 0.509 | 0.825 | 0.835 | 0.139 / 0.125 |
| L2.50 R2.00 | 0.087 | 0.093 | 0.430 | 0.776 | 0.759 | 0.144 / 0.124 |
| L2.00 R2.50 | 0.061 | 0.064 | 0.416 | 0.691 | 0.619 | 0.115 / 0.111 |
| L2.00 R2.00 | 0.031 | 0.029 | 0.438 | 0.689 | 0.563 | 0.121 / 0.115 |
| L1.77 R2.00 | 0.369 | 0.568 | 0.021 | 0.049 | -0.009 | 0.119 / 0.098 |
| L2.25 R2.00 | 0.502 | 0.457 | -0.278 | -0.043 | 0.046 | 0.134 / 0.107 |

### 6.2 结论

这个实验非常关键：

```text
不加任何 guidance，仅改变 prompt 断点，
就能显著改变 A/B 两侧是否稳定。
```

但它也说明：

```text
A 最好的断点，不一定对 B 好。
B 最好的断点，不一定对 A 好。
```

例如：

```text
L2.25_R2.00:
  A-side 指标很好，但 B-start 变差。

L2.50_R2.50:
  B-side 很好，但 A-side 一般。

L2.50_R2.00 / L2.00_R2.50:
  A 不算最好，但 B 明显稳定，可能更适合作为可听候选。
```

### 6.3 当前最值得听的 prompt-only 文件

优先听：

```text
prompt_boundary_sweep_prompt_only/L2p50_R2p00/mixed_transition.mp3
prompt_boundary_sweep_prompt_only/L2p00_R2p50/mixed_transition.mp3
prompt_boundary_sweep_prompt_only/L2p50_R2p50/mixed_transition.mp3
```

对照听：

```text
prompt_boundary_sweep_prompt_only/L2p25_R2p00/mixed_transition.mp3
prompt_boundary_sweep_prompt_only/L1p77_R2p00/mixed_transition.mp3
```

这两个 A-side 指标好，但 B-side 指标差，用来确认“只优化 A 会不会让 B 糊”。

### 6.4 下一步

现在的结论已经足够明确：

```text
prompt boundary search 应该成为 pipeline 主路径；
guidance 只能作为第二层微调。
```

推荐下一轮做：

```text
1. 先 prompt-only search，选 A/B 平衡最好的 3-5 个 prompt layouts。
2. 再只对这些 layout 加 C2 light guidance。
3. 不再对固定 2+26+2 强行调 guidance。
```

也就是说，新的主线应该是：

```text
beat/accent-aware prompt boundary search
→ prompt-only candidate ranking
→ optional light guidance refinement
```
