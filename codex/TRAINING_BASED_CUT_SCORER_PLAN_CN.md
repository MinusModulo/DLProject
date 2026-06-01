# Training-Based Cut Point Scorer 实现方案

日期：2026-06-01

## 0. 目标

我们要做的不是端到端生成模型，也不是重新训练 AnyAccomp，而是一个很小的候选切点排序器：

```text
song + candidate time + role + priors -> score
```

其中：

```text
role ∈ {A_out, B_in}

A_out = A 歌适合作为出点的位置
B_in  = B 歌适合作为入点的位置
```

训练目标：

```text
人工标注 cut point 的 score > 同一首歌同一 role 的其它候选点 score
```

这应该被实现成一个 few-shot / overfit-friendly ranking model：

```text
冻结预训练特征
+ 大量 handcrafted prior
+ 小 MLP scorer
+ contrastive / pairwise ranking loss
```

首要成功标准不是泛化，而是：

```text
20 首歌小数据集上能稳定 overfit；
人工标注点在候选集中 rank 到 top-1 / top-3；
top candidate 不切 active vocal / active note；
```

---

## 1. 调研结论

### 1.1 为什么用 frozen music representation

数据只有大约 20 首歌，不适合训练 waveform encoder。更稳的路线是冻结音乐表征模型，只训练一个小 head。

可选表征：

```text
MERT
MuQ
CLAP / MERT-like audio embedding
fallback: handcrafted features only
```

MERT 是面向 acoustic music understanding 的大规模自监督模型，适合作为 frozen music representation。MuQ 是更新的 self-supervised music representation model，也提供开源实现和 checkpoint。Basic Pitch 可用来从 vocal/lead stem 取 note onset/offset；All-In-One 可提供 beat/downbeat/functional segment labels，但因为 NATTEN 安装麻烦，必须保持 optional fallback。

参考：

- MERT: https://arxiv.org/abs/2306.00107
- MuQ: https://github.com/tencent-ailab/MuQ
- All-In-One: https://github.com/mir-aidj/all-in-one
- Basic Pitch: https://github.com/spotify/basic-pitch

### 1.2 为什么用 ranking / contrastive loss

这个任务本质不是分类：

```text
这个点是绝对好点吗？
```

而是排序：

```text
在这首歌、这个 role 下，这个点是否比其它候选点更像人工标注？
```

所以推荐：

```text
InfoNCE / softmax over candidates
Pairwise RankNet loss
Margin ranking loss
BCE auxiliary loss
```

RankNet 使用 pairwise preference 学习排序函数；InfoNCE 是常用 contrastive objective。对小数据而言，pairwise/listwise ranking 比单纯 BCE 更符合目标。

参考：

- RankNet: https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/
- InfoNCE / CPC: https://arxiv.org/abs/1807.03748
- BPR pairwise ranking: https://arxiv.org/abs/1205.2618

---

## 2. 总体架构

```text
人工标注 cut points
  ↓
候选点生成
  ↓
prior / feature extraction
  ↓
feature cache
  ↓
CutScoreNet training
  ↓
top-K cut candidates
  ↓
pair compatibility rerank
  ↓
AnyAccomp candidate generation
```

V1 只做单点 scorer：

```text
S_A(song, t) for A_out
S_B(song, t) for B_in
```

V2 再做 pair scorer：

```text
S_pair(A, t_A, B, t_B)
= S_A(A, t_A) + S_B(B, t_B) + compatibility(A, t_A, B, t_B)
```

---

## 3. 数据集设计

### 3.1 标注文件

建议新增：

```text
data/cut_scorer/annotations.json
```

schema：

```json
{
  "version": 1,
  "songs": [
    {
      "song_id": "glow",
      "audio_path": "index/glow/original.wav",
      "session_dir": "outputs/sessions/...",
      "cuts": [
        {
          "role": "A_out",
          "time": 130.50,
          "quality": 1.0,
          "label": "chorus_end",
          "comment": "complete vocal phrase end"
        },
        {
          "role": "B_in",
          "time": 35.50,
          "quality": 1.0,
          "label": "verse_start",
          "comment": "clear vocal entrance"
        }
      ],
      "bad_cuts": [
        {
          "role": "A_out",
          "time": 128.70,
          "reason": "cuts_active_vocal"
        }
      ]
    }
  ]
}
```

建议每首歌至少标：

```text
2-5 个 A_out positives
2-5 个 B_in positives
3-10 个 explicit bad cuts
```

如果只有 positive，也可以自动造 hard negative，但 explicit bad cuts 会让 overfit 更稳定。

### 3.2 Song split

虽然目标是 overfit，也要保留两种模式：

```text
mode=overfit:
  train = all songs
  eval = same songs

mode=dev:
  train/val 按 song split
```

不要按 candidate split，否则同一首歌泄露会让验证指标虚高。

---

## 4. 候选点生成

新增：

```text
vocalbridge/cut_scorer/candidates.py
scripts/10a_generate_cut_scorer_candidates.py
```

输入：

```text
session_dir
annotations.json
beat/A_beats.json
cleanup/A/selected.wav
melody/*basic_pitch_notes.json
structure/*_sections.json optional
```

每首歌每个 role 生成 100-500 个 candidate。

候选来源：

```text
1. 人工 positive 附近 jitter:
   t_label + Uniform(-150ms, +150ms)

2. 人工 positive 的 hard negatives:
   t_label - 0.3s
   t_label - 0.5s
   t_label - 0.8s
   t_label + 0.5s
   t_label + 1.0s
   t_label + 2.0s

3. beat/downbeat grid:
   all beats / downbeats around vocal-active regions

4. vocal phrase boundaries:
   vocal activity valley
   phrase start/end
   note onset/offset

5. section boundaries:
   chorus_end / verse_start / verse_end if available

6. random hard negatives:
   active vocal middle
   active note middle
   silence-only region
   phrase middle
```

候选 schema：

```json
{
  "candidate_id": "glow_A_out_000123",
  "song_id": "glow",
  "role": "A_out",
  "time": 130.50,
  "source": "label_jitter",
  "nearest_label_time": 130.50,
  "label": 1,
  "quality": 1.0,
  "hard_negative_type": null
}
```

label 投影规则：

```text
positive:
  |candidate_time - human_label_time| <= 0.20s

near_positive_acceptable:
  0.20s < distance <= 0.40s
  quality = 0.5

negative:
  explicit bad cuts
  active note middle
  active vocal middle
  no phrase content
  wrong-side jitter
```

---

## 5. Feature 设计

新增：

```text
vocalbridge/cut_scorer/features.py
scripts/10b_extract_cut_scorer_features.py
```

每个 candidate 输出一个 feature vector 和可解释 metadata。

### 5.1 窗口定义

A_out：

```text
vocal_before: [t-8s, t]
vocal_after:  [t, t+2s]
inst_before:  [t-8s, t]
inst_after:   [t, t+2s]
mix_before:   [t-8s, t]
local:        [t-1s, t+1s]
```

B_in：

```text
vocal_before: [t-2s, t]
vocal_after:  [t, t+8s]
inst_before:  [t-2s, t]
inst_after:   [t, t+8s]
mix_after:    [t, t+8s]
local:        [t-1s, t+1s]
```

### 5.2 强 handcrafted priors

这些必须有，因为小数据不够让 MLP 自己发现规律。

Vocal / phrase：

```text
vocal_activity_before
vocal_activity_after
vocal_activity_at_t
pause_before
pause_after
phrase_content_before
phrase_content_after
non_silent_duration_before
non_silent_duration_after
energy_slope_around_t
is_vocal_valley
inside_active_vocal
```

Basic Pitch / note：

```text
inside_active_note
distance_to_prev_note_offset
distance_to_next_note_onset
prev_note_duration
next_note_duration
prev_note_pitch
next_note_pitch
note_density_before
note_density_after
mean_pitch_confidence_before
mean_pitch_confidence_after
```

Beat / rhythm：

```text
distance_to_nearest_beat
distance_to_nearest_downbeat
beat_phase
bar_phase
local_bpm
perceived_bpm
is_near_downbeat
```

Structure：

```text
section_label_onehot
section_position_onehot: start / middle / end
section_role_onehot: chorus_end / verse_start / verse_end / bridge_start / outro
distance_to_section_start
distance_to_section_end
section_role_prior_score
```

Role-specific priors：

```text
A_out:
  phrase_end_score
  pause_after_score
  note_offset_score
  chorus_end_score

B_in:
  phrase_start_score
  pause_before_score
  note_onset_score
  verse_start_score
```

### 5.3 Frozen embeddings

V1 必须支持 fallback：

```text
embedding_backend = none | mert | muq
```

推荐实现优先级：

```text
V1: handcrafted-only，先确认训练闭环和 overfit
V2: 加 MERT/MuQ embedding cache
```

Embedding extraction：

```text
embedding(vocal_before)
embedding(vocal_after)
embedding(inst_before)
embedding(inst_after)
embedding(fullmix local/window)
```

Pooling：

```text
mean pooling
std pooling optional
L2 normalize
```

最终向量：

```text
[
  role_embedding,
  scalar_priors_zscore,
  section_onehot,
  e_before,
  e_after,
  e_before - e_after,
  e_before * e_after
]
```

### 5.4 Feature cache

为了稳定训练，不要每次训练重新跑音频模型。

输出：

```text
data/cut_scorer/features/
  candidates.jsonl
  features.npy
  feature_schema.json
  scaler.json
```

`candidates.jsonl` 每行：

```json
{
  "row": 123,
  "candidate_id": "...",
  "song_id": "...",
  "role": "A_out",
  "time": 130.50,
  "label": 1,
  "quality": 1.0,
  "feature_index": 123,
  "debug": {
    "inside_active_note": false,
    "section_role": "chorus_end",
    "pause_after": 0.42
  }
}
```

---

## 6. 模型

新增：

```text
vocalbridge/cut_scorer/model.py
```

V1 模型：

```python
class CutScoreNet(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 128):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
        )
        self.a_head = nn.Linear(hidden // 2, 1)
        self.b_head = nn.Linear(hidden // 2, 1)

    def forward(self, x, role):
        h = self.backbone(x)
        a = self.a_head(h).squeeze(-1)
        b = self.b_head(h).squeeze(-1)
        return torch.where(role == ROLE_A_OUT, a, b)
```

为什么 two-head：

```text
shared backbone 学“边界是否干净”
A head 学“是否适合出”
B head 学“是否适合入”
```

数据少时参数要小：

```text
handcrafted-only: input_dim ~ 80-200, hidden 64/128
with embedding: PCA/reduce embedding to 64-256 dims first，避免 input_dim 太大
```

---

## 7. Loss

新增：

```text
vocalbridge/cut_scorer/losses.py
```

### 7.1 Query grouping

一个 query 是：

```text
(song_id, role)
```

同一个 query 内：

```text
positive = human labeled / near label candidate
negative = hard negatives / random candidates
```

### 7.2 InfoNCE / listwise contrastive

推荐主 loss：

```python
scores = model(features_of_one_query)
target = index_of_positive
loss_nce = F.cross_entropy(scores[None, :] / tau, target[None])
```

如果一个 query 有多个 positive：

```text
方案 A: 每个 positive 单独构造一个 list
方案 B: soft target，positive 按 quality 分配概率
```

V1 用方案 A 即可。

参数：

```text
K negatives per positive = 8-32
tau = 0.15
```

### 7.3 Pairwise ranking

```python
loss_rank = -F.logsigmoid(score_pos - score_neg).mean()
```

### 7.4 Auxiliary BCE

```python
loss_bce = BCEWithLogits(score, label)
```

总 loss：

```text
loss = loss_nce + 0.5 * loss_rank + 0.2 * loss_bce + wd
```

为了 overfit：

```text
先不用强 regularization
dropout <= 0.1
weight_decay = 1e-4 或 0
```

---

## 8. 训练脚本

新增：

```text
scripts/10c_train_cut_scorer.py
```

参数：

```bash
uv run python scripts/10c_train_cut_scorer.py \
  --features data/cut_scorer/features \
  --out models/cut_scorer/overfit_v1 \
  --mode overfit \
  --epochs 500 \
  --batch-queries 16 \
  --negatives-per-positive 16 \
  --hidden 128 \
  --lr 1e-3 \
  --tau 0.15 \
  --seed 0
```

保存：

```text
models/cut_scorer/overfit_v1/
  model.pt
  config.json
  scaler.json
  feature_schema.json
  train_log.csv
  train_curves.png
  overfit_eval.json
  overfit_rank_table.csv
```

训练指标：

```text
loss
pairwise_acc = score_pos > score_neg
Recall@1
Recall@3
MRR
mean_positive_rank
active_note_rate_top1
active_vocal_rate_top1
```

Overfit acceptance：

```text
pairwise_acc > 0.95
Recall@1 > 0.70
Recall@3 > 0.90
active_note_rate_top1 < 0.05
```

如果达不到，优先加强 hard negatives 和 handcrafted features，而不是加大模型。

---

## 9. 推理脚本

新增：

```text
scripts/10d_score_cut_candidates.py
```

输入：

```bash
uv run python scripts/10d_score_cut_candidates.py \
  --session outputs/sessions/<session> \
  --model models/cut_scorer/overfit_v1/model.pt \
  --song A \
  --role A_out \
  --top-k 10
```

输出：

```text
cut_scorer/
  A_out_candidates_scored.csv
  B_in_candidates_scored.csv
  A_out_top.json
  B_in_top.json
  A_out_score_plot.png
  B_in_score_plot.png
```

CSV fields：

```text
candidate_id
time
score
rank
source
section_role
inside_active_note
inside_active_vocal
distance_to_nearest_beat
distance_to_prev_note_offset
distance_to_next_note_onset
pause_before
pause_after
debug_reason
```

---

## 10. Pair scorer / compatibility rerank

V1 可以先不训练 pair scorer，用规则：

```text
pair_score =
  A_score
+ B_score
+ 0.3 * tempo_compat
+ 0.3 * key_chroma_compat
+ 0.2 * energy_continuity
+ 0.2 * section_pair_prior
- active_cut_penalty
```

section pair prior：

```text
chorus_end -> verse_start: +1.0
chorus_end -> verse_end:   +0.7
verse_end  -> verse_start: +0.6
other:                    +0.0
```

V2 如果有 pair 标注，再训练：

```text
PairScoreNet([A_feature, B_feature, A_feature*B_feature, compat_features])
```

但 20 首歌阶段不建议先做。先把单点 scorer overfit 做稳。

---

## 11. Debug 和可解释性

必须输出解释，否则模型选错点很难改。

新增：

```text
vocalbridge/cut_scorer/plots.py
```

每首歌每个 role 画：

```text
waveform
vocal activity
beat/downbeat
section labels
Basic Pitch notes
human positives
hard negatives
model score curve
top-K candidates
```

输出：

```text
cut_scorer/debug/glow_A_out_score_curve.png
cut_scorer/debug/glow_B_in_score_curve.png
```

同时输出 top-K reason：

```json
{
  "candidate_id": "...",
  "time": 130.50,
  "score": 4.72,
  "rank": 1,
  "why": {
    "section_role": "chorus_end",
    "pause_after": 0.48,
    "inside_active_note": false,
    "distance_to_prev_note_offset": 0.18,
    "vocal_activity_after": 0.07
  }
}
```

---

## 12. 最小实现顺序

### Phase 0：数据约定

创建：

```text
data/cut_scorer/annotations.example.json
codex/TRAINING_BASED_CUT_SCORER_PLAN_CN.md
```

### Phase 1：handcrafted-only overfit

实现：

```text
vocalbridge/cut_scorer/candidates.py
vocalbridge/cut_scorer/features.py
vocalbridge/cut_scorer/model.py
vocalbridge/cut_scorer/losses.py
scripts/10a_generate_cut_scorer_candidates.py
scripts/10b_extract_cut_scorer_features.py
scripts/10c_train_cut_scorer.py
scripts/10d_score_cut_candidates.py
```

只用现有 repo 中已经有的：

```text
cleanup selected vocal
beat grid
Basic Pitch notes if available
structure sections if available
vocal activity envelope
energy / onset / pause metrics
```

验收：

```text
在 20 首歌训练集上 overfit。
Recall@3 > 0.90。
score plot 里人工点明显高。
```

### Phase 2：加 frozen embedding

先支持：

```text
--embedding-backend none
--embedding-backend mert
--embedding-backend muq
```

如果依赖没装：

```text
fallback handcrafted-only
metadata 记录 embedding_backend_unavailable
```

验收：

```text
embedding 不破坏 handcrafted-only overfit。
对 ambiguous cuts rank 更好。
```

### Phase 3：pair rerank

接入当前候选生成：

```text
top A_out candidates
top B_in candidates
pair compatibility rerank
export selected_cut_pairs.json
```

但默认不要替换现有主 pipeline，先做实验 flag：

```bash
--cut-selector learned
```

---

## 13. 关键风险和规避

### 风险 1：模型只背 section label

症状：

```text
所有 chorus_end 都高分，即使切 active note。
```

解决：

```text
造 hard negative:
  chorus_end but active_note
  verse_start but phrase_middle
  downbeat but no vocal boundary
```

### 风险 2：模型只背 song identity

症状：

```text
overfit 很高，但换同歌其它候选或新歌崩。
```

解决：

```text
不要输入 song_id embedding。
按 song split 做 dev eval。
增加 jitter negatives。
```

### 风险 3：positive 太少

解决：

```text
jitter positives ±150ms
quality soft labels
多标 acceptable points
多标 explicit bad points
```

### 风险 4：embedding 维度太大，小数据崩

解决：

```text
PCA 到 64/128 dims
或者只用 handcrafted V1
```

### 风险 5：All-In-One / NATTEN 不稳定

解决：

```text
structure features optional。
没有 structure 时 section_role_score=0。
不要让 learned scorer 依赖 allin1 才能跑。
```

---

## 14. 推荐项目叙事

英文：

```text
We add a few-shot contrastive cut-point scorer for vocal-preserving medley generation.
Given a small set of human-marked A-out and B-in cut points, the scorer ranks
candidate phrase boundaries using frozen music representations, note-boundary
features, beat/section priors, and vocal integrity features.
```

中文：

```text
我们加入了一个小样本对比学习的切点评分器。
它不直接从 waveform 端到端学习，而是在候选切点上学习人工标注偏好：
哪些点适合作为 A 的出点，哪些点适合作为 B 的入点。
模型输入包含冻结音乐表征、音符边界、节拍/结构 prior 和人声完整性特征。
```

这个贡献比“规则切点选择器”更有说服力，也比“端到端训练生成模型”更现实。

---

## 15. 最终建议

最稳实现路线：

```text
先做 handcrafted-only CutScoreNet，让它在 20 首歌上稳定 overfit。
确认人工点 rank 明显高于 hard negatives。
再加 MERT/MuQ embedding。
最后才接 pair rerank 和 pipeline flag。
```

不要一开始就追求泛化或复杂 embedding。这个任务的第一性目标是：

```text
把你自己的切点审美拟合出来，并且让它可解释、可 debug、可接入现有 candidate pipeline。
```
