# Edge Privacy CKKS：邊緣運算隱私保護手寫字母辨識

基於 **CKKS 同態加密（TenSEAL）** 與 **Client–Edge–Cloud 三方架構** 的隱私保護手寫字母辨識系統（EMNIST Letters 26 類）。在 Edge Server 為 *honest-but-curious* 的威脅模型下，由 Cloud 端明文訓練 $x^2$ 多項式激活 CNN 並匯出權重，Client 端將影像編碼加密後上傳，Edge 端僅持有 **Public Context（無 Secret Key）** 完成密文推論，最後由 Client 解密取得預測結果。

---

## 1. 環境需求與建置

- **Python**：`3.10`（見 `.python-version`）
- **套件管理工具**：[`uv`](https://docs.astral.sh/uv/)
- **系統工具**：`openssl`（產生本地 HTTPS 自簽憑證）

### 安裝依賴

```bash
# 同步建立虛擬環境與安裝專案及開發測試依賴
uv sync
```

### 產生本地 TLS 憑證

Edge Server 與 Client 透過 HTTPS（TLS）通訊，首次執行前需產生本地自簽憑證至 `certs/`（`certs/*.key` 已納入 `.gitignore`）：

```bash
bash scripts/gen_certs.sh
```

> 若需重新產生或自訂天數：`bash scripts/gen_certs.sh --days 365 --force`

---

## 2. 專案結構

```text
├── artifacts/               # 匯出權重 (safetensors) 與 SHA-256 校驗檔
├── data/                    # 共用測試子集 test_subset_100.pt (seed=42)
├── results/raw/             # 各實驗模式量測之 JSON 結果
├── scripts/
│   ├── gen_certs.sh         # 產生 Edge Server 本地 TLS 憑證
│   ├── demo_web.py          # 本地 Web 展示台 (Client ↔ Edge HTTPS 比較)
│   ├── demo_cli.py          # 終端機單張圖片推論展示
│   └── run_he_sweep.py      # M5：CKKS 參數掃描 (8192 vs 16384 / scale)
├── src/
│   ├── models/cnn.py        # ReluCNN / PolyCNN (x^2) 與 BN 折疊
│   ├── cloud/               # EMNIST 資料管線、訓練、匯出與 M1/M2 評測
│   ├── he/                  # CKKS Context、im2col 編解碼與 Edge 密文推論器
│   ├── edge/server.py       # FastAPI HTTPS Edge Server (無 PyTorch 依賴)
│   └── client/run_client.py # Client 端 M3 (plain_tls) / M4 (he) 執行器
├── tests/                   # HE 精度整合測試
├── BLUEPRINTv2.md           # 系統架構、介面契約與實驗設計藍圖
└── pyproject.toml           # 專案依賴與 pytest 設定
```

---

## 3. 測試驗證

執行快速單元測試（排除耗時較長的 `slow` 100 筆完整 CKKS 推論測試）：

```bash
uv run pytest -m "not slow"
```

執行包含完整 100 筆 CKKS 推論驗證的所有測試：

```bash
uv run pytest
```

---

## 4. 執行流程

Repo 已內建訓練完成的權重（`artifacts/model_*.safetensors`）與測試子集（`data/test_subset_100.pt`），可直接進行評測或重新訓練。

### (1) Cloud 端：訓練與匯出權重（選用）

```bash
# 訓練 ReluCNN (M1 對照組)
uv run python -m src.cloud.train --model relu --epochs 20

# 訓練 PolyCNN (M2/M4 核心模型，自動折疊 BN 並產生 .sha256)
uv run python -m src.cloud.train --model poly --epochs 20 --weight-decay 3e-4
```

### (2) M1 / M2：明文基準評測

```bash
uv run python -m src.cloud.eval_plain --mode all --split all
```

### (3) M3 / M4：啟動 Edge Server 並執行 Client 端推論

> 請先確認已執行第 1 節的 `bash scripts/gen_certs.sh` 產生本地 TLS 憑證。

**終端機 1 — 啟動 Edge HTTPS Server**（預設監聽 `127.0.0.1:8443`）：

```bash
uv run python -m src.edge.server
```

**終端機 2 — 執行 Client 推論**：

```bash
# M3：明文 + TLS 傳輸對照組
uv run python -m src.client.run_client --mode plain_tls

# M4：CKKS 密文推論 + TLS 傳輸（100 筆測試子集）
uv run python -m src.client.run_client --mode he
```

> 可加上 `--limit 5` 進行快速小規模測試。

### (4) 互動式展示（Web Demo / CLI Demo）

先在**終端機 1** 啟動 Edge HTTPS Server（`uv run python -m src.edge.server`），再於**終端機 2** 啟動任一展示模式：

```bash
# Web 展示台（啟動後開啟 http://127.0.0.1:8765，可視覺化比較明文 vs. CKKS 密文推論）
uv run python -m scripts.demo_web

# CLI 單張推論展示（印出 28x28 ASCII 圖、密文 hex 片段與誤差比較）
uv run python -m scripts.demo_cli --index 0
```

### (5) M5：CKKS 密碼學參數掃描（RQ3）

比較 `poly_modulus_degree`（8192 vs. 16384）與不同 `global_scale` 對延遲、密文大小與精度的影響：

```bash
uv run python scripts/run_he_sweep.py
```

---

## 5. 實驗模式總覽

| 模式 | 說明 | 執行方式 | 輸出位置 |
|---|---|---|---|
| **M1 (`plain`)** | 本地明文 `ReluCNN` | `src.cloud.eval_plain` | `results/raw/plain_*.json` |
| **M2 (`plain_poly`)** | 本地明文 `PolyCNN` ($x^2$) | `src.cloud.eval_plain` | `results/raw/plain_poly_*.json` |
| **M3 (`plain_tls`)** | 明文經 HTTPS 傳送至 Edge 推論 | `src.client.run_client --mode plain_tls` | `results/raw/plain_tls_*.json` |
| **M4 (`he`)** | CKKS 加密經 HTTPS 傳送至 Edge 密文推論 | `src.client.run_client --mode he` | `results/raw/he_*.json` |
| **M5 (`he_sweep`)** | 本地多組 CKKS 參數掃描 | `scripts/run_he_sweep.py` | `results/raw/he_sweep_*.json` |

> `results/raw/` 已內附預先量測之完整實驗 JSON 與訓練紀錄（`train_history_*.json`），無需重跑即可直接檢視數據。

---

## 6. 相關文件

- 系統架構與介面契約：[BLUEPRINTv2.md](BLUEPRINTv2.md)
- 協同開發與 Git 工作規範：[AGENTS.md](AGENTS.md)
