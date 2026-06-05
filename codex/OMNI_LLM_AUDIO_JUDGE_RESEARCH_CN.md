# Omni LLM Audio Judge 调研与接入建议

日期：2026-06-01

## 0. 目标

下一阶段生成策略：

```text
同一个 A/B cut
  -> 用不同 seed 生成多个 AnyAccomp candidates
  -> 用 Omni / multimodal LLM 作为 judge 对 mixed_transition.mp3 打分
  -> 选出最好的候选
```

这里的 LLM judge 不替代客观 metrics，而是增加一个“类似人工试听偏好”的自动筛选层。

---

## 1. 调研结论省流

| 方案 | 能否直接做 audio judge | API 可用性 | 建议 |
|---|---:|---:|---|
| Gemini API | 可以，官方支持 audio input -> text response | 最稳 | 首选 |
| Qwen2.5-Omni / DashScope | 可以处理 audio/vision/text，OpenAI-compatible API | 可行但需阿里云/DashScope key | 备选 |
| MiniCPM-V 4.6 free API | 官方确实有 public free API key，但主要是 text/vision | 免费试用是真的 | 不适合 raw audio judge 首选 |
| MiniCPM-o 4.5 | Omni / speech / realtime 更接近需求 | API 文档存在，但文件式 audio judging 不如 Gemini 清晰 | 可探索 |
| 本地 MiniCPM-o / Qwen-Omni | 可自部署 | 工程成本高 | 后续再说 |

当前推荐：

```text
V1: Gemini audio understanding + structured JSON judge
V2: Qwen2.5-Omni 作为 second judge
V3: MiniCPM-o local/API 作为开源备选
```

---

## 2. Gemini API

### 2.1 为什么首选

Gemini API 官方文档明确支持 audio input，并能对音频进行描述、总结、问答、情绪/音乐分析和 segment/timestamp 分析。官方 Python 示例是：

```python
from google import genai

client = genai.Client()
myfile = client.files.upload(file="path/to/sample.mp3")
response = client.models.generate_content(
    model="gemini-3.5-flash",
    contents=["Describe this audio clip", myfile],
)
print(response.text)
```

文档还支持直接传 audio bytes：

```python
from google import genai
from google.genai import types

with open("candidate.mp3", "rb") as f:
    audio_bytes = f.read()

client = genai.Client()
response = client.models.generate_content(
    model="gemini-3.5-flash",
    contents=[
        "Judge this music transition.",
        types.Part.from_bytes(data=audio_bytes, mime_type="audio/mp3"),
    ],
)
```

官方模型页目前列出 Gemini 2.5 Flash / Flash-Lite / Pro，也列出更新的 Gemini 3.x 系列。为了项目稳定，建议配置化：

```text
GEMINI_JUDGE_MODEL=gemini-2.5-flash
```

如果本地 key 可用且新模型开放：

```text
GEMINI_JUDGE_MODEL=gemini-3.5-flash
```

### 2.2 Structured JSON

Gemini API 支持 structured outputs / JSON schema。Audio judge 最好强制输出 JSON，避免自然语言不好解析。

建议 schema：

```json
{
  "overall": 0.0,
  "transition_smoothness": 0.0,
  "vocal_accompaniment_fit": 0.0,
  "rhythm_stability": 0.0,
  "edge_continuity": 0.0,
  "artifact_penalty": 0.0,
  "why": "short explanation",
  "best_use": "accept|maybe|reject"
}
```

最终 score：

```text
judge_score =
  0.30 * transition_smoothness
+ 0.25 * vocal_accompaniment_fit
+ 0.20 * rhythm_stability
+ 0.15 * edge_continuity
- 0.10 * artifact_penalty
```

### 2.3 注意事项

LLM judge 对音乐听感不是可靠真值，尤其可能：

```text
1. 对细节节奏错位不敏感
2. 被音量大小误导
3. 对同一音频多次评分不完全一致
4. 给出看起来合理但和人耳不一致的解释
```

所以 V1 不应只做 absolute scoring。推荐：

```text
absolute score + pairwise A/B comparison + objective metrics
```

---

## 3. Qwen2.5-Omni / DashScope

Qwen2.5-Omni 官方 repo 说明它能理解 text/audio/vision/video，并能通过 OpenAI-compatible API 调 DashScope：

```python
from openai import OpenAI

client = OpenAI(
    api_key="your_api_key",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
```

它适合做第二 judge，尤其是我们希望避免只依赖 Gemini 一个模型时。

建议定位：

```text
Gemini = primary judge
Qwen2.5-Omni = secondary judge / disagreement checker
```

如果两个 judge 分歧大，不自动选，标记为：

```json
{"judge_disagreement": true}
```

---

## 4. MiniCPM-V / MiniCPM-o

### 4.1 MiniCPM-V 免费 API 是否真实

OpenBMB/MiniCPM-V 官方 GitHub 写明：

```text
2026.05.17 release API service for MiniCPM-V 4.6 and MiniCPM-o 4.5,
and a public free API key for MiniCPM-V 4.6 is available.
```

官方 API 文档给出：

```text
Base URL: https://api.modelbest.cn/v1
Chat API: POST /chat/completions
Authorization: Bearer <API_KEY>
model: MiniCPM-V-4.6-Instruct
model: MiniCPM-V-4.6-Thinking
```

并且文档中确实展示了一个 public free API key。

### 4.2 但 MiniCPM-V 不适合直接 judge audio

MiniCPM-V 4.6 的 API 文档主要支持：

```text
text-only
vision-language image_url/base64
```

所以它可以做：

```text
spectrogram image judge
waveform/energy plot judge
```

但不适合作为：

```text
raw mp3 listening judge
```

### 4.3 MiniCPM-o 更接近 audio judge

MiniCPM-o 4.5 支持 omni / realtime / speech 方向，官方 API 文档也提到 full-duplex realtime multimodal interaction。但当前文档对“上传 mp3 文件并输出评分 JSON”的路径不如 Gemini 清楚。

建议：

```text
MiniCPM-o 暂列探索项。
不要把它作为 V1 judge。
```

---

## 5. 推荐项目实现

新增：

```text
vocalbridge/llm_audio_judge.py
scripts/11_judge_candidates.py
```

输入：

```text
candidate dirs:
  mixed_transition.mp3
  accompaniment.mp3
  stitched_vocal.wav
  bridge_metrics/metrics.json optional
```

输出：

```text
judge/
  gemini_judge.json
  qwen_judge.json optional
  objective_metrics.json
  final_candidate_ranking.csv
  selected_candidate.json
```

### 5.1 CLI

```bash
uv run python scripts/11_judge_candidates.py \
  --candidates outputs/sessions/<session>/candidates/*/sample_* \
  --provider gemini \
  --model gemini-2.5-flash \
  --top-k 1
```

多 provider：

```bash
uv run python scripts/11_judge_candidates.py \
  --candidates outputs/sessions/<session>/candidates/*/sample_* \
  --provider gemini qwen \
  --gemini-model gemini-2.5-flash \
  --qwen-model qwen-omni-turbo \
  --top-k 3
```

### 5.2 Environment variables

```text
GEMINI_API_KEY
GEMINI_JUDGE_MODEL=gemini-2.5-flash

DASHSCOPE_API_KEY
QWEN_JUDGE_MODEL=qwen-omni-turbo

MODEL_BEST_API_KEY
MINICPM_JUDGE_MODEL=MiniCPM-o-4.5
```

### 5.3 Judge prompt

每个 candidate 独立评分：

```text
You are judging a 30-second vocal medley transition.
Listen to the mixed transition audio.

Score 0-10:
1. transition_smoothness
2. vocal_accompaniment_fit
3. rhythm_stability
4. edge_continuity
5. artifacts_or_silence_penalty

Do not reward loudness alone.
Penalize:
- accompaniment rhythm not following the vocal
- obvious blank/silence
- harsh artifacts
- abrupt A->B boundary
- vocal masked by accompaniment

Return strict JSON only.
```

Pairwise judge prompt：

```text
You will hear candidate A and candidate B for the same transition.
Choose the better transition for human listening.
Ignore loudness-only advantage.
Return:
{
  "winner": "A|B|tie",
  "confidence": 0-1,
  "reason": "..."
}
```

---

## 6. Selection strategy

不要直接使用 LLM score 取最大。建议组合：

```text
final_score =
  0.55 * llm_judge_score
+ 0.25 * objective_bridge_score
+ 0.10 * no_silence_score
+ 0.10 * no_clipping_score
```

如果 LLM 分数高但 objective metrics 显示：

```text
mostly_silence = true
clipping_fraction > 0
RMS extremely low
```

则强制 reject。

---

## 7. Ablation / 实验设计

对同一个 A/B cut：

```text
seed = 0,1,2,3,4,5,6,7
method = prompt-only
optional method = ILVR light
```

每个 seed 生成：

```text
mixed_transition.mp3
accompaniment.mp3
metrics.json
judge.json
```

报告表：

```text
seed
method
llm_overall
transition_smoothness
rhythm_stability
objective_energy_corr
edge_jump
RMS
selected
```

如果 LLM selected candidate 和你人工听感一致，可以把它写成：

```text
Omni LLM judge is useful as a candidate selector, not as a ground-truth evaluator.
```

如果不一致，也有价值：

```text
LLM audio judge is unstable for music transition quality;
we keep human listening as final selection and use LLM score only as auxiliary.
```

---

## 8. 推荐落地顺序

### Phase 1: Gemini judge only

实现：

```text
vocalbridge/llm_audio_judge.py
scripts/11_judge_candidates.py
```

只支持：

```text
provider=gemini
input=mixed_transition.mp3
output=judge/gemini_judge.json
```

验收：

```text
能对 3-8 个候选输出 JSON score
能生成 final_candidate_ranking.csv
能选出 top-1/top-3
```

### Phase 2: Pairwise comparison

在 absolute scoring 基础上增加：

```text
round-robin pairwise judge
Elo / win-rate ranking
```

适合候选数小于 8。

### Phase 3: Qwen2.5-Omni secondary judge

接入 DashScope OpenAI-compatible API。

只有当 Gemini judge 初步有效时再做。

### Phase 4: MiniCPM exploration

先尝试：

```text
MiniCPM-V 4.6 judge spectrogram / metric plots
MiniCPM-o 4.5 judge raw audio if API path清楚
```

---

## 9. 最终建议

V1 应该这样做：

```text
Generate multiple seeds
Compute objective metrics
Use Gemini audio understanding as structured JSON judge
Combine judge score + objective rejection rules
Export top-3 candidates for human listening
```

不要一开始追求完全自动选优。更稳的项目叙事是：

```text
We use an omni-modal LLM as an auxiliary listener to reduce candidate screening cost.
The final decision remains human-audited, while objective metrics reject obvious failures.
```

---

## 10. Sources

- Gemini audio understanding: https://ai.google.dev/gemini-api/docs/audio
- Gemini model list: https://ai.google.dev/gemini-api/docs/models
- Gemini structured outputs: https://ai.google.dev/gemini-api/docs/structured-output
- Qwen2.5-Omni GitHub / DashScope example: https://github.com/QwenLM/Qwen2.5-Omni
- MiniCPM-V GitHub: https://github.com/OpenBMB/MiniCPM-V
- MiniCPM-V / MiniCPM-o API guide: https://github.com/OpenBMB/MiniCPM-V/blob/main/docs/api.md
