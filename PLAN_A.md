# PLAN_A：成員 A 實作計畫（模型訓練與明文基線／Cloud 端）

> **依據文件**：`BLUEPRINTv2.md`（§3.1 模型與權重契約、§3.4 JSON Schema、§5 成員 A 任務包）
> **負責範圍**：`src/models/`、`src/cloud/`、`artifacts/`、`data/test_subset_100.pt`、M1/M2 `results/raw/*.json`
> **核心期限**：Day 2 結束前交付初版 `model_poly.safetensors` 與 `.sha256` 給成員 B/C；Day 3 交付優化版權重與 M1/M2 基準 JSON。

---

## 1. 檔案結構與模組職責

```text
src/
├── models/
│   ├── cnn.py                # ReluCNN / PolyCNN（含可選 BN）與無 BN 推論版、BN Fold 函式
│   └── test_cnn.py           # 驗證輸出 shape、BN 折疊前後誤差 < 1e-5、state_dict key 契約
└── cloud/
    ├── dataset.py            # EMNIST letters 載入、正向校正、[-1, 1] 正規化、匯出 test_subset_100.pt
    ├── test_dataset.py       # 驗證 shape/範圍/標籤 0~25 與固定 seed=42 可重現性
    ├── train.py              # 訓練流程（梯度裁剪、激活範圍監控、checkpoint 儲存）
    ├── export.py             # BN 折疊、safetensors 匯出（6 固定 key, float32）與 .sha256 生成
    ├── test_export.py        # 驗證 safetensors key/dtype/shape 與 SHA-256 校驗一致
    ├── eval_plain.py         # 執行 M1 (plain) / M2 (plain_poly) 評測並輸出 §3.4 標準 JSON
    └── test_eval_plain.py    # 驗證 M1/M2 輸出 JSON 完全符合 §3.4 Schema
artifacts/
├── model_relu.safetensors    # M1 對照組權重
├── model_poly.safetensors    # M2/M4 核心權重（已折疊 BN）
└── model_poly.sha256         # 64 字元 hex digest（供成員 C Edge Server 驗證）
data/
└── test_subset_100.pt        # 全組共用固定測試集（seed=42, 100 筆）
```

---

## 2. 關鍵技術決策與設計規格

1. **EMNIST 前處理與固定子集（對接成員 B/C/D）**
   - 資料集：`torchvision.datasets.EMNIST(split="letters")`，原始標籤 `1~26` 減 `1` 轉 `0~25`。
   - 方向校正：EMNIST 原始影像為轉置狀態，統一套用轉置並確認正向（Day 1 以 ASCII/圖檔目視抽查 10 筆標籤對應無誤）。
   - 正規化：像素由 `[0, 1]` 線性映射為 `x * 2.0 - 1.0` 至 **`[-1.0, 1.0]`**，壓低 $x^2$ 輸入幅度以防 CKKS 溢出。
   - 共用子集：`data/test_subset_100.pt` 儲存 dict `{"images": Tensor(100,1,28,28), "labels": Tensor(100,), "indices": list[int], "seed": 42}`。

2. **網路架構與 BN 折疊（對接 §3.1 契約）**
   - 結構：`conv1(1→4, k=7, s=3, p=0)` → `[BN2d]` → `act1` → `flatten(256)` → `fc1(256→64)` → `[BN1d]` → `act2` → `fc2(64→26)`。
   - `ReluCNN` 使用 `ReLU`；`PolyCNN` 使用 `SquareAct(x) = x * x`。
   - **BN 折疊理由**：$x^2$ 網路無 BN 易梯度爆炸，但 CKKS 推論端固定只有 3 層線性權重。訓練期啟用 BN，匯出前於 `eval()` 模式依 $W' = W \cdot \frac{\gamma}{\sqrt{\sigma^2+\epsilon}}$、$b' = (b - \mu)\frac{\gamma}{\sqrt{\sigma^2+\epsilon}} + \beta$ 將 BN 折疊進 `conv1` 與 `fc1`，並以單元測試強制驗證折疊前後 logits 誤差 `< 1e-5`。

3. **HE 友善訓練與數值控管**
   - 優化器：`AdamW(lr=1e-3, weight_decay=1e-4)` 搭配 `CosineAnnealingLR`；加入梯度裁剪 `clip_grad_norm_(max_norm=1.0)`。
   - **激活範圍監控**：註冊 forward hook 記錄每個 epoch 在驗證集上 `act1`、`act2` 輸入與輸出的 `max(|x|)` 與 99 百分位，確保數值平穩不超出 CKKS `global_scale=2^26` 可容納範圍。

4. **權重匯出與明文基準 JSON（對接 §3.4 Schema）**
   - `export.py` 僅輸出契約指定的 6 個 `float32` keys：`conv1.{weight,bias}` `(4,1,7,7)/(4,)`、`fc1.{weight,bias}` `(64,256)/(64,)`、`fc2.{weight,bias}` `(26,64)/(26,)`。
   - `eval_plain.py` 支援 `--mode plain|plain_poly` 與 `--split full|subset`，以 `time.perf_counter()` 量測單筆推論 `end_to_end_mean` / `end_to_end_p95`，自動寫入 `python_version`、`cpu_model`、`git_commit` 至 `results/raw/{mode}_{tag}.json`。

---

## 3. 四天實作工項 Checklist（原子化 Commit 規劃）

### Day 1：環境確認與 EMNIST 資料管線
- [x] **A1.1** 與全組鎖定 `BLUEPRINTv2.md` §3 契約與 Python 3.10 依賴（本地以 Conda `EdgeComputing` Python 3.10.22 + CUDA PyTorch + TenSEAL 驗證完成）。
- [x] **A1.2** 實作 `src/cloud/dataset.py` 與 `src/cloud/test_dataset.py`，抽查 5 筆 ASCII 影像正向（I/d/t/S/Q）與標籤對應，產出 `data/test_subset_100.pt`。
  - *檢查點*：`test_dataset.py` 8/8 通過，且 100 筆子集數值區間落於 `[-1.0, 1.0]`、標籤介於 `0~25`。

### Day 2：模型實作、BN 折疊與初版權重交付（關鍵里程碑）
- [x] **A2.1** 實作 `src/models/cnn.py`（`ReluCNN`, `PolyCNN`, `fold_batchnorm`）與 `test_cnn.py`。
- [x] **A2.2** 實作 `src/cloud/export.py` 與 `test_export.py`（safetensors 6-key 匯出與 `.sha256` 產生）。
- [x] **A2.3** 實作 `src/cloud/train.py`（含梯度裁剪與激活範圍監控），完成 `model_relu`（91.06%）與 `model_poly`（90.30%）初版訓練（10 epochs）並匯出權重。
  - *檢查點*：已產出 `artifacts/model_relu.safetensors`、`artifacts/model_poly.safetensors` + `.sha256`，22/22 單元測試通過，可交付成員 B/C 串接。

### Day 3：模型調優與 M1 / M2 基準實驗產出
- [x] **A3.1** 調校 `model_poly`（20 epochs, `lr=1e-3`, `weight_decay=3e-4`），記錄訓練曲線（`results/raw/train_history_*.json`）與各層激活範圍，匯出正式版權重（`ReluCNN 91.49%`、`PolyCNN 90.73%`）與更新 `.sha256`。
- [x] **A3.2** 實作 `src/cloud/eval_plain.py` 與 `test_eval_plain.py`，執行 M1 (`plain`) 與 M2 (`plain_poly`) 在完整測試集與 100 筆子集的評測，產出標準 JSON 至 `results/raw/`。
  - *檢查點*：23/23 測試通過，4 份標準 JSON 符合 §3.4 Schema，正式版權重與 `.sha256` 可交付成員 B/C 驗證 HE 誤差。

### Day 4：誤差協同除錯與基準鎖定
- [ ] **A4.1** 協助成員 B 分析 `he` vs `plain_poly` 高誤差樣本（檢查是否特定激活值過大），必要時微調正則化並鎖定最終權重版號。
- [ ] **A4.2** 確認 `eval_plain.py` 介面可由成員 D 的 `scripts/run_benchmarks.py` 一鍵呼叫，準備 Day 4–5 單機基準重跑。

---

## 4. 驗收標準與緊急應變

- **驗收標準**：
  1. `test_cnn.py`、`test_dataset.py`、`test_export.py` 全部通過。
  2. `artifacts/model_poly.safetensors` 僅含契約 6 keys、皆為 `float32`，且 SHA-256 與 `.sha256` 檔案一致。
  3. M1/M2 的 JSON 檔符合 §3.4 Schema，可被成員 D 腳本直接讀取繪圖。
- **應變預案（若 `model_poly` 發散或精度過低）**：
  - 依序嘗試：降低學習率（`1e-3` → `3e-4`）→ 加強梯度裁剪與 weight decay → 若仍不穩，與全組同步修改契約，將 `conv1` 輸出通道由 4 降為 2。

## 5. 實作落差與決策記錄（實作期間更新）
- **EMNIST 方向校正（重要）**：`BLUEPRINTv2.md` §3.1 提及「轉置與水平翻轉」，但實測 `torchvision.datasets.EMNIST` **僅需 `transpose(-2, -1)`** 即為正向（已抽查 `I/d/t/S/Q` ASCII 實圖確認無鏡像，多做 flip 反而左右顛倒）；跨組請直接共用 `src/cloud/dataset.py` 或 `data/test_subset_100.pt`。
- **共用測試子集格式**：`data/test_subset_100.pt` 採 `dict` 格式（`images`, `labels`, `indices`, `seed`），26 類全覆蓋，對齊成員 B `plans/B4-he-accuracy-suite.md` 介面。
- **測試檔命名調整**：原訂 `*.test.py` 在 Python 套件下會與同目錄模組產生匯入遮蔽衝突，統一改為鄰近標準 pytest 命名（`test_dataset.py`、`test_cnn.py`、`test_export.py`）。
- **環境管理**：本地採用 Conda 虛擬環境 `EdgeComputing`（Python 3.10.22 + `torch 2.6.0+cu124` + `tenseal 0.3.16`），版本與契約完全相容。
