可以做，而且你这个数据量下最合理的做法是：

> **冻结预训练音乐模型，只训练一个很小的 role-conditioned cut scorer。**
> 不要让模型从 waveform 端到端学切点；让它在候选点上学“这个点像不像我标的 A-cut / B-cut”。

你需要的不是一个生成模型，而是一个 **candidate ranking model**。

---

# 1. 任务定义

你有两种切点：

```text
A-cut:
  A 歌中适合作为出点的位置。
  典型模式：副歌结束、长音收完、phrase 完整结束、有一点自然余韵。

B-cut:
  B 歌中适合作为入点的位置。
  典型模式：主歌开始、有节奏感、人声/旋律开始清楚、不是半句话中间。
```

所以不要训练一个统一 “cut / not cut” 模型。应该训练：

[
S_\theta(x,t,r)
]

其中：

```text
x = song / vocal / instrumental context
t = candidate cut time
r = role ∈ {A_out, B_in}
```

输出：

```text
score = 这个 candidate 是否适合作为该 role 的 cut point
```

最终 pair score：

[
S_{\text{pair}}(A,t_A,B,t_B)
============================

S_\theta(A,t_A,A_{\text{out}})
+
S_\theta(B,t_B,B_{\text{in}})
+
S_{\text{compat}}(A,t_A,B,t_B)
]

前两项学“单点是否艺术合理”，最后一项判断“两段接起来是否兼容”。

---

# 2. 输入设计

你的数据少，所以输入必须是 **pretrained feature + handcrafted metadata**，而不是 raw waveform。

## 2.1 候选点窗口

对每个候选 cut time (t)，截几段窗口：

### 对 A-cut

```text
vocal_pre:       [t-8s, t]
vocal_post:      [t, t+2s]
inst_pre:        [t-8s, t]
fullmix_pre:     [t-8s, t]
local_boundary:  [t-1s, t+1s]
```

A-cut 重点看：

```text
t 前面是不是完整 phrase / 长音结尾
t 后面是不是低人声活动 / 留白
t 是否刚好把最后一个音切掉
```

### 对 B-cut

```text
vocal_pre:       [t-2s, t]
vocal_post:      [t, t+8s]
inst_post:       [t, t+8s]
fullmix_post:    [t, t+8s]
local_boundary:  [t-1s, t+1s]
```

B-cut 重点看：

```text
t 后面是不是有清楚的人声/旋律进入
t 前面是不是有一点空隙
t 是否从一句话中间开始
t 后面是否有节奏感
```

---

# 3. 预训练特征

## 3.1 音乐 embedding：MERT / MuQ

用 MERT 或 MuQ 提取冻结 embedding。

MERT 是 “Acoustic Music Understanding Model with Large-Scale Self-supervised Training” 的官方实现，适合提取音乐音频表征。([GitHub][1])
MuQ 是 2025 年的自监督音乐表征模型，官方 repo 提供 MuQ 和 MuQ-MuLan，MuQ-MuLan 还是 music-text contrastive embedding。([GitHub][2])

推荐：

```text
MERT / MuQ(fullmix_pre/post)
MERT / MuQ(inst_pre/post)
MERT / MuQ(vocal_pre/post)
```

取 mean pooling / last hidden state pooling 即可。

不要微调 MERT/MuQ。你只有 20 首歌，微调会崩。

---

## 3.2 结构信息：All-In-One

用 All-In-One Music Structure Analyzer 给出：

```text
tempo
beats
downbeats
functional segment boundary
functional segment label: intro / verse / chorus / bridge / outro
```

它的官方 repo 明确支持 tempo、beats、downbeats、functional segment boundaries 和 labels。([GitHub][3])

提取：

```text
section_label at t
section_position = start / middle / end
distance_to_section_end
distance_to_section_start
is_chorus_end_like
is_verse_start_like
```

这正好对应你的发现：

```text
A-cut 喜欢 chorus_end
B-cut 喜欢 verse_start / rhythmic verse entrance
```

---

## 3.3 旋律/音符边界：Basic Pitch

用 Basic Pitch 从 cleaned vocal 里提 MIDI notes。Basic Pitch 是 Spotify 的轻量 audio-to-MIDI 模型，可 pip 安装，适合从 voice / single-instrument 输入提音符。([GitHub][4])

对候选点 (t) 计算：

```text
distance_to_prev_note_offset
distance_to_next_note_onset
inside_active_note: bool
prev_note_duration
prev_note_pitch
next_note_pitch
last_note_tail_margin = t - prev_note_offset
first_note_lead_margin = next_note_onset - t
note_density_before
note_density_after
mean_pitch_confidence_before
mean_pitch_confidence_after
```

这里最关键的是：

```text
A-cut:
  t 必须在 last_note_offset 后 150–400ms
  不能刚好卡在 note offset 前
  不能切掉最后一个尾音

B-cut:
  t 应该在 first_note_onset 前一点点或附近
  不应该在 active note 中间
```

---

# 4. “输入 hacking”：让小 MLP 学会你的审美

你的 MLP 不应该自己发现“长音结束适合作 A-cut”。你要把这个结构显式喂给它。

## 4.1 Role token

给输入加 role embedding：

```text
role = A_out or B_in
```

同一个 candidate 对不同 role 可以有不同分数。

例如：

```text
chorus_end long note ending:
  A_out score high
  B_in score low

verse rhythmic entry:
  B_in score high
  A_out score low
```

---

## 4.2 Directional features

A-cut 看 “before-heavy”，B-cut 看 “after-heavy”。

做两个方向 embedding：

```text
e_before = encoder([t-8s,t])
e_after  = encoder([t,t+8s])
```

然后喂：

```text
[e_before, e_after, e_before - e_after, e_before * e_after]
```

这样 MLP 可以学：

```text
A-cut: before 是强 phrase，after 是空/低活动
B-cut: before 是空/低活动，after 是强 phrase
```

---

## 4.3 Boundary safety features

把这些作为强特征喂给 MLP：

```text
inside_active_note
inside_active_vocal
distance_to_prev_note_offset
distance_to_next_note_onset
vocal_activity_before
vocal_activity_after
energy_slope_around_t
pause_before
pause_after
```

这能直接解决你说的：

```text
切到最后一个音刚结束，切掉尾巴
切到一句话中间，虽然没音但别扭
```

---

## 4.4 Section role features

显式输入：

```text
section_label = chorus / verse / bridge / intro / outro
section_position = start / middle / end
distance_to_section_boundary
```

A-cut 需要学：

```text
chorus_end high
verse_middle low
```

B-cut 需要学：

```text
verse_start high
chorus_middle maybe low
```

---

# 5. 模型结构

## 5.1 CutScoreNet

不要大模型，MLP 就够。

输入向量：

[
f(x,t,r)
]

包含：

```text
role embedding
MERT/MuQ before/after embeddings
vocal embedding before/after
instrumental embedding before/after
Basic Pitch note-boundary features
section features
beat/downbeat features
vocal activity features
```

模型：

```python
class CutScoreNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )

    def forward(self, features):
        return self.net(features).squeeze(-1)
```

由于数据很少，可以更小：

```text
input_dim → 256 → 64 → 1
```

---

## 5.2 A/B 两个 head，或者 role-conditioned single head？

我建议 **single backbone + role embedding + two heads**：

```text
shared feature encoder
A_out_head
B_in_head
```

形式：

[
S_A = h_A(g(f))
]

[
S_B = h_B(g(f))
]

优点：

```text
共享底层“边界是否干净”的知识
A/B 各自学习不同审美
```

---

# 6. 训练样本怎么构造

你标注 20 首歌，每首几个 A-cut 和 B-cut。假设：

```text
20 songs × 3 A-cuts × 3 B-cuts ≈ 120 positives
```

这个很少，但够训练一个小 MLP，因为 encoder 冻结。

关键是构造 hard negatives。

---

## 6.1 Positive samples

人工标注：

```json
{
  "song_id": "song_001",
  "role": "A_out",
  "time": 78.34,
  "quality": 1.0,
  "comment": "chorus long note ending"
}
```

```json
{
  "song_id": "song_001",
  "role": "B_in",
  "time": 12.80,
  "quality": 1.0,
  "comment": "verse rhythmic entrance"
}
```

可以允许质量分：

```text
good = 1.0
acceptable = 0.7
bad = 0
```

---

## 6.2 Negative samples

必须是 hard negatives，不要只随机。

### 对 A-cut 的 negatives

```text
1. positive 前 300–800ms：
   会切掉最后一个音，很像你的失败模式。

2. positive 后 1–3s：
   已经过了最佳切点，可能切到怪地方。

3. chorus middle：
   在副歌中间切，音乐结构不完整。

4. active long note middle：
   切在长音中间。

5. no vocal region：
   看似安静，但没有完整 phrase 内容。

6. random beat/downbeat：
   beat 对齐但 vocal 不完整。
```

### 对 B-cut 的 negatives

```text
1. positive 后 300–1000ms：
   从句子中间进入。

2. positive 前太早：
   进入前有太长空白 / breath。

3. active phrase middle：
   从半句话中间开始。

4. silence-only start：
   没有人声起点。

5. chorus middle：
   直接从高能副歌中间进，可能突兀。

6. random beat/downbeat：
   音乐上对齐但 vocal 不合理。
```

---

# 7. Loss 设计

你说想用 contrastive learning，这是对的。推荐三层 loss。

---

## 7.1 Pairwise ranking loss：最重要

对同一首歌、同一 role：

```text
positive cut t+
negative cut t-
```

希望：

[
S(t^+) > S(t^-)
]

loss：

[
\mathcal{L}_{rank}
==================

-\log \sigma(S(t^+) - S(t^-))
]

或者 margin ranking：

[
\mathcal{L}_{margin}
====================

\max(0, m - S(t^+) + S(t^-))
]

推荐 pairwise logistic：

```python
loss = -F.logsigmoid(score_pos - score_neg).mean()
```

这非常适合小数据，因为你不需要校准绝对分数，只需要“这个比那个好”。

---

## 7.2 InfoNCE：每个 positive 对一组 negatives

对每个 positive，采样 (K) 个 negatives：

[
\mathcal{L}_{NCE}
=================

-\log
\frac{\exp(S(t^+)/\tau)}
{\exp(S(t^+)/\tau)+\sum_k \exp(S(t^-_k)/\tau)}
]

推荐：

```text
K = 8–32
tau = 0.1–0.3
```

这个更像你说的 contrastive learning。

---

## 7.3 Auxiliary binary loss：稳定训练

给 positive label 1，negative label 0：

[
\mathcal{L}_{bce}
=================

\text{BCEWithLogits}(S(t), y)
]

总 loss：

[
\mathcal{L}
===========

\mathcal{L}*{NCE}
+
0.5\mathcal{L}*{rank}
+
0.2\mathcal{L}_{bce}
+
\lambda |\theta|^2
]

小数据时 BCE 可以帮助分数分布稳定。

---

# 8. Pair selector 也可以训练，但第二阶段再做

第一阶段先训练单点：

```text
S_A(song, t)
S_B(song, t)
```

第二阶段再做 pair score：

[
S_{\text{pair}}(A,t_A,B,t_B)
]

输入：

```text
features(A,t_A,A_out)
features(B,t_B,B_in)
compatibility features:
  tempo diff
  key/chroma diff
  pitch range diff
  energy transition
  section pair
```

模型：

```text
score_pair = score_A + score_B + MLP(pair_features)
```

但 20 首歌 pair 标注可能不够。V1 里 pair compatibility 可以先 training-free，单点 scorer 已经会大幅提升效果。

---

# 9. 训练 pipeline

## Step 1：人工标注

标注文件：

```json
[
  {
    "song_id": "song_001",
    "audio_path": "...",
    "A_cuts": [
      {"time": 78.34, "quality": 1.0, "type": "chorus_long_note_end"}
    ],
    "B_cuts": [
      {"time": 12.80, "quality": 1.0, "type": "verse_rhythmic_start"}
    ]
  }
]
```

每首歌标：

```text
2–5 个 A_cut
2–5 个 B_cut
```

并且最好标一点 bad cut：

```text
这个点很烂，因为切半句
这个点很烂，因为切掉尾音
```

坏例子对训练特别有用。

---

## Step 2：自动生成候选

对每首歌生成候选点：

```text
beat/downbeat candidates
vocal phrase boundaries
Basic Pitch note offsets/onsets
section boundaries
random hard negatives
```

每个候选提 features。

保存：

```text
features/song_001_candidates.parquet
```

---

## Step 3：把人工标注投影到候选

一个候选如果离人工标注很近：

```text
|t_candidate - t_label| < 300ms
```

标 positive。

如果候选明显在 bad region：

```text
inside active note
inside active vocal
before final note offset
too long after phrase end
```

标 negative。

其余可以不参与训练，或者当 unlabeled candidate。

---

## Step 4：训练小 MLP

Split 要按 song split：

```text
train: 14 songs
val: 3 songs
test: 3 songs
```

不要随机按 candidate split，否则同一首歌泄露。

训练：

```text
freeze all pretrained encoders
precompute features
train only MLP
early stopping on val ranking accuracy
```

指标：

```text
Recall@1: top-1 是否落在人工 positive 附近
Recall@3
mean rank of nearest positive
positive > hard negative accuracy
inside-active-note rate among top candidates
```

---

# 10. 推理 pipeline

给一首新歌：

```text
1. 提取 vocal / instrumental
2. All-In-One 得到 section + beat/downbeat
3. Basic Pitch 得到 notes
4. 生成 100–500 个 candidate cut points
5. 对每个 candidate 提 feature
6. 用 CutScoreNet 分别打 A_out score / B_in score
7. 取 top-K A cuts 和 top-K B cuts
8. pairwise compatibility 重排
9. 送给 AnyAccomp 生成候选
```

推荐：

```text
top_A = 5
top_B = 5
pair top = 5–10
```

---

# 11. 防止模型学崩的小技巧

## 11.1 特征标准化

所有 scalar features 做 z-score：

```text
distance_to_note_offset
vocal_activity_ratio
pause_after
note_density
tempo
```

Embedding 先 L2 normalize。

---

## 11.2 不要让 section prior dominate

如果你把 section label 喂给模型，它可能只学：

```text
chorus_end = A cut
verse_start = B cut
```

这不够。要让它也看到 hard negatives：

```text
chorus_end 但切掉尾音
verse_start 但从半句话中间进
```

否则模型会只看 section，不看 vocal integrity。

---

## 11.3 Augmentation

对标注切点加 jitter：

```text
positive: t_label + Uniform(-150ms, +150ms)
hard negative: t_label - 500ms, t_label + 1000ms
```

这能让模型学到“差 300ms 可能就坏了”。

---

## 11.4 Role mix training

同一个 candidate 可以作为另一种 role 的 negative：

```text
A-cut positive usually not B-cut positive
B-cut positive usually not A-cut positive
```

这会强化 role-specific behavior。

---

# 12. 最推荐的最小实现

如果时间有限，做这个：

```text
Precompute:
  MuQ/MERT embedding for vocal_pre/vocal_post/fullmix context
  Basic Pitch boundary features
  All-In-One section features
  beat/downbeat features

Train:
  CutScoreNet(role-conditioned MLP)
  loss = InfoNCE + pairwise rank

Infer:
  generate candidates
  score A_out and B_in
  pairwise rerank
```

不要训练 transformer，不要微调 encoder。

---

# 13. 最终 contribution 怎么写

你们可以写：

> We introduce a few-shot contrastive vocal cut selector for vocal-preserving medley generation. The selector learns from a small set of human-marked A-out and B-in cut points, using frozen pretrained music representations, note-boundary features, section labels, and beat-grid features. It ranks candidate phrase boundaries by vocal completeness, section role, and generation suitability.

中文：

> 我们提出一个小样本对比学习的 vocal cut selector。它不是手写规则直接选切点，而是用预训练音乐模型表征 + 少量人工标注，学习 A 出点和 B 入点的审美偏好。

这就是 solid contribution。

[1]: https://github.com/yizhilll/MERT?utm_source=chatgpt.com "yizhilll/MERT"
[2]: https://github.com/tencent-ailab/muq?utm_source=chatgpt.com "tencent-ailab/MuQ: Official repository of the paper \"MuQ: ..."
[3]: https://github.com/mir-aidj/all-in-one?utm_source=chatgpt.com "mir-aidj/all-in-one: All-In-One Music Structure Analyzer"
[4]: https://github.com/spotify/basic-pitch?utm_source=chatgpt.com "spotify/basic-pitch: A lightweight yet powerful audio-to-MIDI ..."
