# B4: 數值誤差與安全性單元測試（隨機權重 → 正式權重）

- **對應分支**：`test/he-accuracy-suite`
- **對應藍圖**：`BLUEPRINTv2.md` 第 3.1、3.2、4.1、5、6 節
- **目標**：建立完整自動化測試套件 `tests/test_he_accuracy.py`，在 Day 2 先以隨機權重驗證 B2+B3 端到端數值誤差 `< 0.1`，並於 Day 3 串接成員 A 的正式權重與 100 筆測試子集完成精度驗證。
- **前置依賴**：B2 + B3 完成；正式權重驗證需等待成員 A 交付 `artifacts/model_poly.safetensors` 與 `data/test_subset_100.pt`。
- **影響檔案範圍**：
  - `tests/test_he_accuracy.py`（端到端隨機權重與 100 筆正式權重驗證測試）
  - `pyproject.toml`（若需註冊 `slow` pytest marker）

---

## 1. Task 追蹤

> 狀態圖例：`✅` 已完成 ｜ `❌` 失敗／取消 ｜ `⬜` 未開始

| 狀態 | 類別 | 子工項內容 | 完成標準 |
|---|---|---|---|
| ⬜ | 🧪 測試 | 建立 `safetensors` 明文 `plain_poly` 參考計算器 | 不依賴訓練期 BN 結構即可產出一致之明文 logits 基準 |
| ⬜ | 🧪 測試 | 撰寫 Day 2 隨機小權重端到端數值誤差測試 | 5 筆隨機影像跑通且 `max_abs_logit_diff < 0.1`、`argmax` 一致 |
| ⬜ | 🧪 測試 | 撰寫 Day 3 正式權重 100 筆子集批次驗證測試 | 缺少檔案時自動 skip；存在時 `argmax` 一致率 `>= 0.95` |
| ⬜ | 📝 紀錄 | 整理正式權重誤差指標並回饋異常樣本給 A 線 | 記錄 `top1_accuracy`、`max|Δ|`、`mean|Δ|` |
| ⬜ | 📝 文件 | 完成 Day 3 驗證並歸檔本規劃檔 | 測試全數通過後更名為 `.done.` |

---

## 2. 技術決策與理由

1. **兩階段測試設計（Mock 優先、正式無縫切換）**：Day 2 不阻塞於成員 A 訓練進度，先以固定 seed 的隨機小權重驗證邏輯正確性；Day 3 取得正式權重後同一套評估邏輯即可直接跑 100 筆子集。
2. **純 PyTorch 明文對照組**：在測試內建一個輕量級純 PyTorch 前向函式（直接讀取同一份 `safetensors` 權重執行 `F.conv2d` → `x**2` → `F.linear` → `x**2` → `F.linear`），確保 `plain_poly` 與 `he` 比對基準 100% 一致，不耦合 A 線訓練腳本的 BatchNorm 結構。
3. **條件式 Skip 保護**：針對依賴 `artifacts/model_poly.safetensors` 與 `data/test_subset_100.pt` 的整合測試，使用 `pytest.mark.skipif` 保護，確保 CI 或乾淨 repo 下隨機權重單元測試仍可獨立通過。
4. **確定性 Seed 控制**：隨機權重與隨機測試影像皆鎖定固定隨機種子（如 `seed=42`），確保誤差異常時可重現除錯。

---

## 3. 接口定義

### 測試檔案與相依路徑
- 測試檔：`tests/test_he_accuracy.py`
- 外部輸入（Day 3 整合）：
  - `artifacts/model_poly.safetensors`（6 個標準 Key）
  - `data/test_subset_100.pt`（含 `images` 形狀 `(100, 1, 28, 28)`、數值 `[-1, 1]` 與 `labels` `0~25`）

### 評估輸出指標契約（對應藍圖第 3.4 節 `metrics`）
- `top1_accuracy`: 密文解密後 `argmax` 與真實標籤一致之比例。
- `argmax_match_rate_vs_plain_poly`: 密文 `argmax` 與明文 `plain_poly` `argmax` 一致之比例。
- `max_abs_logit_diff`: 所有測試樣本與所有 26 維 logits 中的最大絕對誤差 $\max|\text{he} - \text{plain\_poly}|$。
- `mean_abs_logit_diff`: 平均絕對誤差。

---

## 4. 實作計劃

1. **建立明文參考計算器**：
   - 撰寫輔助函式直接以 `safetensors` 權重執行無 BN 的 5 層多項式 CNN 前向計算，作為數值比對的 Ground Truth。
2. **隨機權重測試案例（Day 2 必過）**：
   - 生成臨時 `safetensors`（權重採 `N(0, 0.05)`，確保不因隨機大值引發不合理溢出）與 5 筆 `[-1, 1]` 隨機影像。
   - 依序呼叫 `CKKSContextManager` 加密、`EncryptedCNNInferencer` 推論、`decrypt_logits` 解密。
   - 斷言 `max_abs_logit_diff < 0.1` 且 `argmax` 全部一致。
3. **正式權重 100 筆驗證案例（Day 3 驗收）**：
   - 載入 `model_poly.safetensors` 與 `test_subset_100.pt` 跑完 100 筆推論。
   - 印出並斷言 `argmax_match_rate_vs_plain_poly >= 0.95`、`max_abs_logit_diff` 在可接受範圍內，並協助 A 線排查異常高誤差樣本（如特定樣本數值過大導致溢出）。
   - 彙整 `top1_accuracy`、`mean_abs_logit_diff` 等數值，供本檔第 1 節與 D 線報告對照。

---

## 5. 常見踩坑與防呆對策

1. **BatchNorm 未折疊導致誤判**：若成員 A 匯出的 `model_poly.safetensors` 尚未正確折疊 BN 參數，明文參考計算器與訓練腳本結果會不一致；需於 Day 3 交叉比對 A 線輸出的 `plain_poly` logits。
2. **隨機權重尺度過大**：Day 2 測試若使用 `torch.randn`（標準差 1.0）未縮小，經過 5 層與兩次平方後 logits 可能超過數千甚至溢位；隨機測試權重必須縮放（如 `* 0.05`）。
3. **測試時間過長**：100 筆正式測試跑完約需數十秒至數分鐘，應將隨機權重測試（快）與 100 筆整合測試（慢）以 pytest marker（如 `@pytest.mark.slow`）區分，避免每次日常 commit 測試過久。

---

## 6. 測試計劃

- **執行工具**：`uv run pytest tests/test_he_accuracy.py -v -s`
- **測試案例清單**：
  1. `test_random_weights_end_to_end`（快速單元測試）：5 筆隨機影像 + `N(0, 0.05)` 權重，斷言 `max_abs_logit_diff < 0.1` 且 `argmax` 一致。
  2. `test_security_rejects_private_context`（快速單元測試）：確認 Edge 引擎拒絕含私鑰之 Context。
  3. `test_official_weights_100_samples`（`@pytest.mark.slow`，Day 3 啟用）：若缺少 `model_poly.safetensors` 或 `test_subset_100.pt` 則自動 `skip`；存在時跑完 100 筆並斷言 `argmax_match_rate_vs_plain_poly >= 0.95`。
- **Day 2 通過門檻**：快速單元測試全數通過（`max|Δ| < 0.1`）。
- **Day 3 通過門檻**：100 筆正式子集測試通過；若出現個別樣本 `max|Δ|` 偏高，需記錄樣本 index 與中間層激活值範圍，回饋成員 A 調整訓練期正則化或 scale。
- **歸檔條件**：Day 3 正式權重 100 筆驗證通過並記錄指標後，更名為 `plans/.done.B4-he-accuracy-suite.md`。

---

## 7. 待確認部分

- [x] **`data/test_subset_100.pt` 儲存格式**：已由 A 線與 `BLUEPRINTv2.md` 第 3.1 節鎖定為 `dict`（`{"images": Tensor, "labels": Tensor, "indices": list[int], "seed": 42}`）。
- [ ] **100 筆測試耗時**：若單張推論 > 5 秒，100 筆約需 8 分鐘以上；執行前需依 `AGENTS.md` 評估耗時，必要時依藍圖第 8.2 節縮減或分批驗證。
- [ ] **測試命名對齊**：確認統一放在 `tests/test_he_accuracy.py`（藍圖第 5 節指定）即可，避免與 `AGENTS.md` 的鄰近命名重複。
- [ ] **異常誤差回饋流程**：確認高誤差樣本的除錯紀錄格式（樣本 index、明/密文 logits 差異、中間層激活值峰值），方便成員 A 調整訓練超參數。

---

## 8. 計劃與實作差異

> 實作過程中若與本規劃出現偏差，請於此處記錄差異原因、影響範圍與彌補方式。

| 項目 | 原訂計劃 | 實際實作 | 差異原因 | 彌補方式／不需彌補理由 |
|---|---|---|---|---|
| （待填寫） | — | — | — | — |

