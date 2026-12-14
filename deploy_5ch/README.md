# 5 通道脑电头环实时焦虑分析部署包（`deploy_5ch`）

本目录面向**直接开发实时脑机接口系统的同学**，已将所有推理所需权重与代码打包完毕——**克隆本分支即可开箱运行，不需要任何公开数据集，也不需要 60 通道脑电**。

---

## 1. 包含的权重与文件（全部已随本分支推送）

| 文件 | 大小 | 作用 |
| :--- | :---: | :--- |
| `log/pretrain/ckpt/epoch=19.ckpt` | 6.15 MB | 官方预训练 `mdJPT` 底座（实时推理仅加载单通道独立的 `channel_MLLA` 分支） |
| `deploy_5ch/weights/headband_5ch_heads.npz` | ~10 KB | 导出的 5 通道 `{FP2, O1, O2, C3, C4}` 生产预测头（含单段快测头 + 两段精准 `v15` 混合排序头） |
| `deploy_5ch/headband_5ch_predictor.py` | — | 独立实时推理 API（内置 50 Hz 陷波、0.5–45 Hz 带通、任意采样率重采样至 125 Hz、SQI 信号质检） |
| `deploy_5ch/test_realtime_smoke.py` | — | 开箱自检脚本（验证 CPU 推理速度、250/500 Hz 重采样、脱落检测） |

---

## 2. 硬件电极顺序与采样率要求

- **严格电极顺序**（`shape = (5, T)`）：
  ```python
  ["FP2", "O1", "O2", "C3", "C4"]
  ```
- **采样率 `fs`**：支持任意常见采样率（`125 / 250 / 256 / 500 Hz` 等），内部会自动做 50 Hz 陷波 + 0.5–45 Hz 带通 + 多相重采样到 `125 Hz`。
- **单段有效时长**：每段需 `≥ 10 秒`（建议采集 `15 秒`，算法会自动在前 20 秒内挑选最干净的 10 秒窗，避开超过 20 秒后的困倦/发呆漂移）。

---

## 3. 3 行代码接入实时系统

```python
from deploy_5ch.headband_5ch_predictor import HeadbandAnxietyPredictor

predictor = HeadbandAnxietyPredictor(device="cpu")  # 也可传 "cuda"，CPU 单次推理 < 100ms

# 推荐：标准两段精准模式（第1段15秒睁眼 -> 提示眨眼放松10秒 -> 第2段15秒睁眼）
result = predictor.predict([eeg_block1, eeg_block2], fs=250.0, baseline_score=36.0)

# 或单段极速快测模式（单段15秒睁眼）
result_quick = predictor.predict(eeg_block1, fs=250.0)
```

返回的标准 JSON 字段（可直接作为 FastAPI / WebSocket 响应给前端）：

```json
{
  "stai_s_score": 41,
  "stai_s_continuous": 40.82,
  "score_interval": [36, 46],
  "risk_tier": 1,
  "risk_label": "轻微焦虑风险 (38-44)",
  "tier_probs": {
    "no_risk_le37": 0.271,
    "mild_38_44": 0.486,
    "high_ge45": 0.243
  },
  "mode": "two_block_v15",
  "n_blocks": 2,
  "sqi": { "status": "good", "blocks": [...] },
  "personal_trend": {
    "baseline_score": 36.0,
    "delta_score": 5.0,
    "worsening_alert": true
  },
  "latency_ms": 65.4
}
```

---

## 4. 运行自检

```bash
python deploy_5ch/test_realtime_smoke.py
```

---

## 5. 后续接入本校实采头环数据如何升级？

当前 `headband_5ch_heads.npz` 由公开库 163 条 STAI-S 记录 + 60→5 通道知识蒸馏导出，已可直接跑通整套实时脑机系统。待采集到本校 5 通道干电极头环真实数据后，**无需改动推理接口与前端代码**，只需用实采数据重新运行导出脚本热替换 `deploy_5ch/weights/headband_5ch_heads.npz`（约 10 KB）即可完成干电极硬件域适配。
