# 專案藍圖 v2：Edge 上的隱私保護手寫字母辨識（CKKS 密文推論 MVP）

> **文件用途**：本文件為「7 天實作衝刺版」專案藍圖。聚焦於 **明文訓練 $x^2$ 神經網路（Cloud）→ 匯出權重 → Client 加密輸入、Edge 無私鑰密文推論、Client 解密輸出（Client–Edge–Cloud 三方架構 Demo + 核心數據對照）**。
> **使用方式**：第 1 天全組確認「第 3 節：全組共享介面契約」後，4 位隊員依「第 5 節：四人任務包」各自展開細部 `PLAN_*.md` 並平行開發。
> **狀態標記慣例**：`[ ]` 未做、`[~]` 進行中、`[x]` 完成、`【第1天確認】` 需在 Day 1 跑通範例後鎖定。

---

## 目錄

1. [專案收斂與核心目標](#1-專案收斂與核心目標)
2. [系統架構與威脅模型](#2-系統架構與威脅模型)
3. [全組共享介面契約（Interface Contracts）](#3-全組共享介面契約interface-contracts)
4. [精簡實驗設計與驗收標準](#4-精簡實驗設計與驗收標準)
5. [四人平行／Pipeline 分工與任務包](#5-四人平行pipeline-分工與任務包)
6. [7 天衝刺時程表](#6-7-天衝刺時程表)
7. [Repo 結構與工程規範](#7-repo-結構與工程規範)
8. [風險控管與砍項清單（Out of Scope）](#8-風險控管與砍項清單out-of-scope)

---

## 1. 專案收斂與核心目標

### 1.1 一句話核心目標

在「邊緣伺服器為 honest-but-curious（誠實執行推論但可能偷看資料）」的威脅模型下，使用 **CKKS 同態加密** 實現 Client–Edge–Cloud 三方協作手寫字母辨識系統：**Cloud 端明文訓練 $x^2$ 小型 CNN 並匯出權重，Client 端加密輸入影像，Edge 端僅持有 public context（無 secret key）完成密文推論，Client 解密獲得預測類別**；並量化比較 `plain`、`plain_poly`、`plain_tls` 與 `he` 四種模式的準確率、延遲與通訊開銷。

### 1.2 保留的研究問題（精簡為 3 個核心 RQ）

* **RQ1（可用性與精度）**：將小型 CNN 的激活函數改為多項式（$x^2$）並轉為 CKKS 密文推論後，相對明文基線（`plain` 與 `plain_poly`）的準確率損失與數值誤差（$\max|\Delta|$）為何？
* **RQ2（系統與通訊成本）**：CKKS 密文推論（`he`）相較於「明文推論（`plain`）」與「明文 + TLS 傳輸（`plain_tls`）」，在端到端延遲（加密 / 傳輸 / Edge 運算 / 解密）與通訊流量上的額外成本為何？
* **RQ3（密碼學參數權衡）**：調整 CKKS 核心參數（例如 `poly_modulus_degree` 8192 vs. 16384 或不同 scale 配置）對推論延遲、密文大小與數值精度的影響為何？

---

## 2. 系統架構與威脅模型

### 2.1 角色邊界與信任假設

| 角色 | 實體模擬方式 | 信任假設 | 持有資產 | 核心職責 |
|---|---|---|---|---|
| **Cloud** | 離線腳本 / 獨立 HTTP 端點 | 可信 | EMNIST 訓練集、明文訓練程式 | 明文訓練 $x^2$ CNN，匯出 `safetensors` 權重與 SHA-256 雜湊值 |
| **Client** | 獨立 Python Process | 可信 | **Secret Key**、原始手寫影像 | 影像前處理、CKKS 加密、發送密文、解密回傳 logits、執行 `argmax` |
| **Edge Server** | 獨立 Python Process（不同 Port） | **Honest-but-curious** | **Public Context**（含 relin / galois keys，**無 secret key**）、明文模型權重 | 驗證權重雜湊、斷言無私鑰、接收密文並執行同態卷積與全連接運算、回傳密文 logits |
| **Network** | Localhost / Loopback + TLS | **不可信** | — | 傳輸層以 TLS 加密防止竊聽與密文竄改（malleability） |

### 2.2 端到端資料流（單次推論與 Demo 流程）

```text
[Cloud 離線訓練]
  EMNIST Letters ──▶ 明文訓練 (Conv + x² + FC + x² + FC) ──▶ 匯出 model_poly.safetensors + sha256.txt
                                                                       │
                                                              (下載並驗證 SHA-256)
                                                                       ▼
┌────────────────────────────┐         TLS (HTTPS)         ┌────────────────────────────┐
│ Client (持有 Secret Key)   │ ──────────────────────────▶ │ Edge Server (無 Secret Key) │
│ 1. 產生 CKKS Context       │  POST /session (Public Ctx) │ 2. 斷言 is_private()==False │
│ 3. 影像正規化 + im2col 編碼 │                             │                            │
│ 4. CKKS 加密               │ ──────────────────────────▶ │ 5. 密文推論                 │
│                            │  POST /infer (Ciphertext)   │    Conv → x² → FC → x² → FC │
│ 6. CKKS 解密 + argmax      │ ◀────────────────────────── │    回傳密文 Logits (26 維)   │
└────────────────────────────┘      Encrypted Logits       └────────────────────────────┘
```

---

## 3. 全組共享介面契約（Interface Contracts）

> **重要規則**：以下 4 項契約為 4 位成員平行開發的對接邊界。**未經全組同步修改 `BLUEPRINT2.md`，任何人不得私自更改命名、維度或 JSON 欄位。**

### 3.1 模型架構與資料前處理契約（成員 A ↔ 成員 B）

* **資料集**：`torchvision.datasets.EMNIST(split="letters")`（26 類，原始標籤 `1~26` 統一減 `1` 轉為 `0~25`；**實作修正**：實測僅需 `transpose(-2, -1)` 即為正向，不可額外做水平翻轉）。
* **共用測試子集**：`data/test_subset_100.pt` 儲存為 `dict`：`{"images": Tensor(100, 1, 28, 28), "labels": Tensor(100,), "indices": list[int], "seed": 42}`。
* **輸入正規化**：單通道 `1×28×28` 灰階圖，像素值線性縮放至 **`[-1.0, 1.0]`**（避免數值過大導致 $x^2$ 激活在 CKKS 中溢出）。
* **統一網路架構（Variant A：全密文 CNN）**：
  1. `conv1`: `Conv2d(in_channels=1, out_channels=4, kernel_size=7, stride=3, padding=0, bias=True)` → 輸出形狀 `(4, 8, 8)`，展平為 `256` 維向量。
  2. `act1`: 多項式平方激活 $f(x) = x^2$。
  3. `fc1`: `Linear(in_features=256, out_features=64, bias=True)`。
  4. `act2`: 多項式平方激活 $f(x) = x^2$。
  5. `fc2`: `Linear(in_features=64, out_features=26, bias=True)` → 輸出 `26` 維 logits。
  *(註：若訓練時為穩定收斂加入 `BatchNorm`，成員 A 必須在匯出權重前將 BN 參數折疊（Fold）進對應的 `conv1` 或 `fc1` 權重中，確保匯出檔案僅包含以下固定 Key)*。
* **權重檔案格式與 Key 命名（`safetensors`）**：
  * 檔名：`artifacts/model_poly.safetensors` 與 `artifacts/model_relu.safetensors`（對照組）。
  * 固定 Tensor Keys（皆為 `float32`）：
    * `conv1.weight`: shape `(4, 1, 7, 7)`
    * `conv1.bias`: shape `(4,)`
    * `fc1.weight`: shape `(64, 256)`
    * `fc1.bias`: shape `(64,)`
    * `fc2.weight`: shape `(26, 64)`
    * `fc2.bias`: shape `(26,)`
  * 雜湊檔：`artifacts/model_poly.sha256`（純文字儲存 64 字元 hex digest）。

### 3.2 CKKS 加密與序列化契約（成員 B ↔ 成員 C）

* **環境與套件**：Python `3.10` + `uv` 管理，`tenseal`（主要 HE 庫）、`safetensors`、`torch`、`fastapi`、`uvicorn`、`httpx`。
* **預設 CKKS 參數組（`cfg_8192`）**：
  * `scheme`: `ts.SCHEME_TYPE.CKKS`
  * `poly_modulus_degree`: `8192`
  * `coeff_mod_bit_sizes`: `[31, 26, 26, 26, 26, 26, 26, 31]`（**Day 1 已鎖定**：因 `conv2d_im2col` 逐 channel 計算後需 `pack_vectors` 合併，總計消耗 6 次乘法深度，必須使用 8 primes）
  * `global_scale`: `2**26`
  * 產生 `galois_keys` 與 `relin_keys`。
* **編碼與打包方式**：
  * Client 端使用 TenSEAL 的 `ts.im2col_encoding` 將單張 `28×28` 影像依據 `kernel_size=(7, 7)`、`stride=(3, 3)` 編碼並加密為單一 `CKKSVector`（`windows_nb = 64`）。
  * Edge 端 `fc2` 採 26 次 `dot()`（避免連續兩次 `mm()` 因 slot 未複製導致數值誤差），並以 length-prefixed 二進位封裝為單一 `bytes` 回傳（對外 API `logits_ciphertext_b64` 型別不變，downlink 約 `1.75 MB/sample`）。
* **安全性斷言**：
  * Client 傳送 Context 前必須呼叫 `ctx.make_context_public(generate_galois_keys=False, generate_relin_keys=False)`（在已生成 keys 後剝除 secret key）。
  * Edge 端反序列化 Context 後**必須執行** `assert not ctx.is_private(), "Security violation: Edge must not hold secret key!"`。

### 3.3 通訊 API 契約（成員 C 實作，成員 B / D 呼叫）

* **協定**：HTTPS（使用 `certs/` 內自簽 TLS 憑證；`plain_tls` 與 `he` 共用同一套 TLS 傳輸層）。
* **Edge Server 端點（FastAPI）**：
  * `GET /health`：回傳 `{"status": "ok", "model_sha256": "...", "context_loaded": true}`。
  * `POST /session`：接收 Client 上傳的 `public_context`（Base64 編碼 bytes），Edge 驗證 `is_private() == False` 後暫存於記憶體並回傳 `{"session_id": "..."}`。
    * *(實作注意：`cfg_8192` 的 Public Context 約 `93 MB`，轉 Base64 約 `124 MB`，C 線 `httpx` timeout 建議設 `>= 30s`；B 線已於 `src/he/codec.py` 提供 `encode_b64` / `decode_b64` 供直接呼叫)*。
  * `POST /infer/he`：
    * Request JSON：`{"session_id": "...", "ciphertext_b64": "...", "windows_nb": 64}`
    * Response JSON：`{"logits_ciphertext_b64": "...", "edge_compute_ms": 123.4}`
  * `POST /infer/plain`（供 `plain_tls` 對照組使用）：
    * Request JSON：`{"image_list": [...]}`
    * Response JSON：`{"logits": [...], "edge_compute_ms": 0.5}`

### 3.4 實驗結果輸出 JSON Schema（成員 A / B / C → 成員 D）

所有實驗腳本統一將結果寫入 `results/raw/{mode}_{tag}.json`，成員 D 的繪圖與制表腳本直接讀取此格式（註：`client_encrypt_mean` 與 `client_decrypt_mean` 直接量測 `encrypt_image()` / `decrypt_logits()` 耗時，包含密文序列化與拆包，不含 HTTP Base64 編解碼）：

```json
{
  "experiment_id": "he_cfg8192_n100",
  "mode": "he",
  "ckks_params": {
    "poly_modulus_degree": 8192,
    "coeff_mod_bit_sizes": [31, 26, 26, 26, 26, 26, 26, 31],
    "global_scale_bits": 26
  },
  "dataset": {
    "split": "test_subset",
    "num_samples": 100,
    "seed": 42
  },
  "metrics": {
    "top1_accuracy": 0.84,
    "argmax_match_rate_vs_plain_poly": 0.99,
    "max_abs_logit_diff": 0.015,
    "mean_abs_logit_diff": 0.004
  },
  "latency_ms": {
    "end_to_end_mean": 450.2,
    "end_to_end_p95": 490.1,
    "client_encrypt_mean": 18.5,
    "network_roundtrip_mean": 12.1,
    "edge_infer_mean": 415.0,
    "client_decrypt_mean": 4.6
  },
  "communication_bytes": {
    "public_context_once": 12582912,
    "uplink_payload_per_sample": 393216,
    "downlink_payload_per_sample": 131072
  },
  "environment": {
    "python_version": "3.10.14",
    "cpu_model": "Recorded at runtime",
    "git_commit": "abc1234"
  }
}
```

---

## 4. 精簡實驗設計與驗收標準

### 4.1 必跑的四組核心實驗（統一於同一台機器執行最終基準）

| 代號 | 模式名稱 | 說明 | 對應研究問題 | 測試樣本數 |
|---|---|---|---|---|
| **M1** | `plain` | 本機明文推論（ReLU 激活小模型） | RQ1 基準上限 | 完整測試集 + 固定 100 筆子集 |
| **M2** | `plain_poly` | 本機明文推論（$x^2$ 多項式激活模型） | RQ1 多項式化損失與 HE 數值比對基準 | 完整測試集 + 固定 100 筆子集 |
| **M3** | `plain_tls` | Client–Edge 透過 TLS 傳送明文影像並推論 | RQ2「僅用 TLS 保護傳輸」的延遲與流量基準 | 固定 100 筆子集 |
| **M4** | `he` | Client–Edge 透過 TLS 傳送 CKKS 密文並完成密文推論 | RQ1, RQ2 核心數據 | 固定 100 筆子集（視速度可擴至 200 筆） |
| **M5** | `he_sweep` | 調整 CKKS 參數（如 `poly_modulus_degree=16384` 與不同 scale） | RQ3 參數敏感度分析 | 固定 100 筆子集（與 M1～M4 對齊） |

### 4.2 專案完成驗收標準（Definition of Done）

1. **功能面**：
   * 可透過單一腳本或清晰指令依序啟動 Cloud（產出權重）、Edge Server、Client 完成端到端密文辨識。
   * Edge 端具備並通過 `assert not ctx.is_private()` 檢查，且權重載入時驗證 SHA-256 雜湊。
   * Demo 腳本能展示單張手寫字母的「明文輸入 → 密文亂碼與大小 → Edge 密文運算 → Client 解密結果與預測字母」。
2. **數據與報告面**：
   * 產出 M1～M5 的標準 JSON 實驗結果，並由腳本自動生成至少 3 張圖表（準確率對比、延遲拆解堆疊長條圖、通訊量／參數權衡圖）。
   * 報告中清楚界定威脅模型（honest-but-curious Edge）、解釋為何 TLS 不足以替代 HE、並誠實討論 CKKS 的效能開銷與優化方向。

---

## 5. 四人平行／Pipeline 分工與任務包

4 位隊員於 Day 1 共同完成環境安裝與契約確認後，依以下 4 個任務包平行推進。每位隊員可直接將下方的「**細部 Planning 生成 Prompt**」貼給 AI 助手，產生自己負責模組的 `PLAN_memberX.md`。

---

### 成員 A：模型訓練與明文基線組（Cloud 端）

* **負責目錄**：`src/cloud/`、`src/models/`、`artifacts/`
* **核心交付物**：
  1. EMNIST letters 資料載入與前處理模組（確保影像正向、標籤 `0~25`、數值正規化至 `[-1, 1]`，並匯出固定 `seed=42` 的 100 筆測試子集供全組使用）。
  2. 明文模型定義與訓練腳本：`model_relu`（M1）與 `model_poly`（M2，含訓練期 BatchNorm 與匯出前 BN 折疊邏輯）。
  3. 匯出 `safetensors` 權重與 `.sha256` 雜湊檔，並產出 M1、M2 的基準 JSON 數據。
* **關鍵完成期限**：**Day 2 結束前**交出可用的 `model_poly.safetensors`（即使先訓練 5~10 epochs 的初版權重也要先給成員 B/C 串接，Day 3 再微調至最佳準確率）。

> **成員 A 專屬 Planning Prompt（複製給 AI 生成 `PLAN_A.md`）**：
> ```text
> 我是四人團隊中的成員 A，負責「模型訓練與明文基線（Cloud 端）」。請根據 BLUEPRINT2.md 第 3.1 節的模型與權重介面契約，幫我撰寫一份詳細的 4 天實作計畫 `PLAN_A.md`。
> 需求包含：
> 1. 使用 PyTorch 載入 EMNIST letters（修正轉置翻轉、標籤減 1、像素縮放至 [-1, 1]），並將固定 seed=42 的 100 筆測試樣本存成 `data/test_subset_100.pt` 供全組共用。
> 2. 實作 `Conv2d(1->4, 7x7, stride=3) -> x^2 -> Linear(256->64) -> x^2 -> Linear(64->26)`（含訓練時可選的 BatchNorm 並在匯出前折疊進 Conv/Linear 權重），以及對應的 ReLU 對照模型。
> 3. 訓練時加入梯度裁剪與激活值範圍監控（避免數值過大導致 CKKS 溢出），匯出符合 `safetensors` key 命名規範的權重與 SHA-256 檔。
> 4. 產出符合 BLUEPRINT2.md 第 3.4 節 JSON Schema 的 M1 (`plain`) 與 M2 (`plain_poly`) 實驗結果檔。
> 請按檔案結構、關鍵程式碼邏輯與每日檢查點列出計畫。
> ```

---

### 成員 B：CKKS 密文推論核心組（HE 引擎）

* **負責目錄**：`src/he/`、`tests/test_he_accuracy.py`
* **核心交付物**：
  1. TenSEAL CKKS Context 建立、Client 端 `im2col` 加密與解密封裝模組。
  2. Edge 端同態推論引擎：載入 `safetensors` 權重，在密文上執行 `conv2d_im2col → square() → mm(fc1) + bias → square() → mm(fc2) + bias`。
  3. 數值誤差驗證測試（比對 `plain_poly` 與解密後 logits 的 `max|Δ|` 與 argmax 一致率）與參數 sweep（M5：`8192` vs `16384`）。
* **關鍵完成期限**：**Day 2 結束前**用隨機權重跑通單張圖加解密推論（誤差 `< 0.1`）；**Day 3** 換上成員 A 的訓練權重完成驗證。

> **成員 B 專屬 Planning Prompt（複製給 AI 生成 `PLAN_B.md`）**：
> ```text
> 我是四人團隊中的成員 B，負責「CKKS 密文推論核心（TenSEAL 引擎）」。請根據 BLUEPRINT2.md 第 3.1 與 3.2 節的契約，幫我撰寫一份詳細的 4 天實作計畫 `PLAN_B.md`。
> 需求包含：
> 1. 封裝 Client 端 CKKSContextManager（建立 poly_modulus_degree=8192 context、生成 galois/relin keys、im2col_encoding 加密單張 1x28x28 影像、剝除私鑰輸出 public context bytes、解密 26 維 logits）。
> 2. 封裝 Edge 端 EncryptedCNNInferencer（反序列化 public context 並執行 `assert not ctx.is_private()`、從 safetensors 讀取權重、執行 conv2d_im2col -> square -> matmul -> square -> matmul）。
> 3. 撰寫單元測試 `tests/test_he_accuracy.py`，在未拿到正式訓練權重前先用隨機小權重驗證加密推論與明文多項式推論的數值一致性，並規劃 Day 4 的參數 sweep（8192 vs 16384）。
> 請列出 TenSEAL API 使用細節、常見 scale/depth 踩坑防範與每日檢查點。
> ```

---

### 成員 C：Client–Edge–Cloud 系統與 TLS 通訊組

* **負責目錄**：`src/client/`、`src/edge/`、`scripts/gen_certs.sh`、`certs/`
* **核心交付物**：
  1. 自簽 TLS 憑證生成腳本與 HTTPS Server / Client 通訊架構（FastAPI + Uvicorn + HTTPX）。
  2. Edge Server 服務：啟動時自動檢查並驗證權重 SHA-256 雜湊，提供 `/session`、`/infer/he` 與 `/infer/plain`（供 M3 `plain_tls` 對照）端點，並精準記錄 `edge_compute_ms` 與收發封包大小（bytes）。
  3. Client 端 CLI / 腳本：完成 session 註冊、批次跑完測試子集並記錄分段延遲（加密 / 網路往返 / Edge 運算 / 解密）與通訊量，輸出符合 Schema 的 JSON。
* **關鍵完成期限**：**Day 3 結束前**將成員 B 的推論引擎掛載進 FastAPI，完成本地端對端 HTTPS 密文推論。

> **成員 C 專屬 Planning Prompt（複製給 AI 生成 `PLAN_C.md`）**：
> ```text
> 我是四人團隊中的成員 C，負責「Client–Edge–Cloud 系統架構與 TLS 通訊」。請根據 BLUEPRINT2.md 第 2.2 與 3.3 節的 API 契約，幫我撰寫一份詳細的 4 天實作計畫 `PLAN_C.md`。
> 需求包含：
> 1. 撰寫 `scripts/gen_certs.sh` 產生本地測試用自簽 TLS 憑證（含 SAN 設定），確保 `certs/*.key` 加入 `.gitignore`。
> 2. 使用 FastAPI 實作 Edge Server（`src/edge/server.py`）：啟動時驗證 `artifacts/model_poly.safetensors` 的 SHA-256 雜湊；實作 `POST /session`（暫存 public context 並斷言無私鑰）、`POST /infer/he` 與 `POST /infer/plain`，並在內部用 `time.perf_counter()` 精準量測推論耗時。
> 3. 實作 Client 端推論腳本（`src/client/run_client.py`）：支援 `--mode plain_tls` 與 `--mode he`，量測加密、網路傳輸、Edge 運算、解密四段延遲與 payload bytes，並輸出符合 BLUEPRINT2.md 第 3.4 節格式的 JSON 結果。
> 請按模組介面、錯誤處理與每日檢查點列出詳細計畫。
> ```

---

### 成員 D：自動化測試、圖表生成、Demo 與報告整合組

* **負責目錄**：`scripts/run_benchmarks.py`、`scripts/plot_results.py`、`scripts/demo_cli.py`、`results/`、`report/`
* **核心交付物**：
  1. 端到端整合測試與 Benchmark 一鍵執行腳本（確保同一台機器在相同環境下依序產出 M1～M5 的 JSON 數據，並自動填入 CPU 型號與 git commit）。
  2. 自動化繪圖腳本（讀取 `results/raw/*.json`，產出準確率對比圖、延遲分解堆疊圖、通訊開銷對比圖至 `results/figures/`）。
  3. 互動式／視覺化 **Demo 腳本**（展示單張手寫字母圖片 → 顯示加密後密文大小與前 64 bytes hex 亂碼 → 呼叫 Edge 推論 → 解密顯示 Top-3 預測機率與耗時）。
  4. 報告與簡報骨架整合（整理威脅模型、實驗分析與文獻加速推估討論）。
* **關鍵完成期限**：**Day 3 結束前**完成繪圖與 Demo 腳本骨架（先用 mock JSON 測試）；**Day 5** 接手真實數據出圖並主導報告撰寫。

> **成員 D 專屬 Planning Prompt（複製給 AI 生成 `PLAN_D.md`）**：
> ```text
> 我是四人團隊中的成員 D，負責「實驗自動化、視覺化圖表、Demo 展示與報告整合」。請根據 BLUEPRINT2.md 第 3.4 與 4 節的規範，幫我撰寫一份詳細的 5 天實作計畫 `PLAN_D.md`。
> 需求包含：
> 1. 建立 `results/raw/` 的 Mock JSON 測試資料與 `scripts/plot_results.py`（使用 matplotlib/seaborn 自動從 JSON 生成三張高品質圖表：各模式準確率對比、端到端延遲分段堆疊圖、通訊流量與參數對比圖）。
> 2. 撰寫 `scripts/demo_cli.py`（可使用 rich 終端機排版），現場演示：載入一張手寫字母圖片並印出 ASCII 預覽 -> 顯示 CKKS 加密後的密文大小與十六進位密文片段 -> 透過 TLS 送往 Edge 推論 -> 解密顯示預測字母與與明文推論的誤差比對。
> 3. 撰寫 `scripts/run_benchmarks.py` 串接 A/B/C 三人的模組，確保所有實驗數據在同一環境可重現產出。
> 4. 規劃最終報告與簡報大綱，包含如何回答 RQ1~RQ3 並回應「為何不用 TLS 就好」的威脅模型辯護。
> 請按每日檢查點列出詳細計畫。
> ```

---

## 6. 7 天衝刺時程表

| 天數 | 全組共同里程碑 | 成員 A（模型/訓練） | 成員 B（CKKS 引擎） | 成員 C（系統/TLS） | 成員 D（Benchmark/Demo/報告） |
|---|---|---|---|---|---|
| **Day 1** | ✅ **環境建置與契約鎖定**：已建置 `uv` + Python 3.10（`pyproject.toml`、`uv.lock`）與 `AGENTS.md` | ✅ 建好 EMNIST 資料管線，匯出固定 100 筆測試子集 | ✅ 已跑通 `tenseal==0.3.16` 原型並鎖定 `cfg_8192`（6 層乘法 + `fc2` 26×`dot`） | 生成自簽 TLS 憑證，搭好 FastAPI 骨架與 SHA-256 驗證 | 建立 Repo 結構、JSON Schema 驗證器與 Mock 繪圖腳本 |
| **Day 2** | **模組獨立跑通**：各模組以契約介面完成單元測試 | ✅ 完成 `model_relu` 與 `model_poly` 訓練，匯出 `safetensors` | ✅ 完成 B2（Client 加解密）與 B3（Edge 推論引擎），隨機權重誤差 `< 0.1` | 完成 `/session`（含無私鑰斷言）與 `/infer/plain` | 完成 `demo_cli.py` 骨架與報告／簡報大綱初稿 |
| **Day 3** | **首次端到端串接**：A 的權重 + B 的引擎 + C 的伺服器合體 | ✅ 完成 BN 折疊調校與 `.sha256`，產出 M1/M2 JSON（`plain_poly` 子集 `0.90`） | ✅ 完成 100 筆正式權重驗證（`top1=0.90`, `argmax_match=1.00`, `max|Δ|=1.67`） | 整合 B 的推論引擎進 `/infer/he`，跑通 HTTPS 端到端 | 對接 A/B/C 介面，測試一鍵 Benchmark 腳本 |
| **Day 4** | **核心實驗開跑**：同一台基準機器產出 M1～M4 正式數據 | 協助分析異常誤差樣本，鎖定最終權重版號 | ✅ 完成 M5 100 筆參數 Sweep（4 組皆 `top1=0.90`，`8192_s26` vs `16384_s30` `max|Δ|=1.65` vs `0.21`） | 優化 TLS 連線複用，補齊分段延遲與 bytes 統計（M3/M4） | 串接真實系統跑通 `demo_cli.py`，確認流程順暢 |
| **Day 5** | **數據凍結（Code Freeze）**：所有實驗 JSON 收齊，停止改動核心程式 | 整理模型訓練曲線與多項式激活實驗數據 | 整理 CKKS 誤差分佈與參數權衡分析 | 整理系統架構圖、安全性驗證截圖與延遲數據 | 執行 `plot_results.py` 產出全部正式圖表 |
| **Day 6** | **報告與簡報衝刺**：完成技術報告初稿與簡報製作 | 撰寫「模型設計與 HE 友善訓練」章節 | 撰寫「CKKS 密碼學設計與誤差／參數分析」章節 | 撰寫「系統架構、威脅模型與 TLS 防護」章節 | 統整全篇報告、製作簡報投影片與數據解讀 |
| **Day 7** | **預演與交付**：錄製備用 Demo 影片、檢查 Repo 可重現性 | 交叉審閱報告數據一致性 | 交叉審閱密碼學名詞與參數描述 | 檢查 `README.md` 快速啟動指令（乾淨環境實測） | 主持全組簡報預演、錄製 Demo 備援影片、打包提交 |

---

## 7. Repo 結構與工程規範

```text
.
├── README.md                    # 一鍵安裝與啟動 Client / Edge / Demo 指令
├── AGENTS.md                    # AI 代理人與團隊工程協作規範
├── BLUEPRINTv2.md               # 本文件（7 天衝刺總藍圖）
├── .python-version              # 鎖定 Python 3.10
├── pyproject.toml               # uv 依賴鎖定（Python 3.10）
├── uv.lock
├── plans/                       # 各工項規劃與進度檔（完成後加 .done. 前綴）
├── artifacts/                   # 匯出的模型權重與雜湊（.safetensors, .sha256）
├── certs/                       # 自簽憑證（*.key 必須加入 .gitignore）
├── data/                        # EMNIST 資料集與 test_subset_100.pt（大檔進 .gitignore）
├── src/
│   ├── common/                  # 共享常數、JSON Schema 儲存工具、Timer 裝飾器
│   ├── models/                  # PyTorch 模型定義（ReLU 版與 Poly 版）
│   ├── cloud/                   # 資料處理、訓練、BN 折疊、safetensors 匯出
│   ├── he/                      # TenSEAL Context 管理、Client 加解密、Edge 密文推論
│   ├── edge/                    # FastAPI HTTPS 伺服器（/session, /infer/he, /infer/plain）
│   └── client/                  # Client 端推論與基準測試發起程式
├── scripts/
│   ├── gen_certs.sh             # 產生本地 TLS 憑證
│   ├── run_benchmarks.py        # 依序執行 M1~M5 並輸出 JSON
│   ├── plot_results.py          # 從 results/raw/ 自動生成圖表
│   └── demo_cli.py              # 課堂展示用互動式 Demo
├── tests/                       # 跨模組整合測試（單元測試採鄰近命名 `*_test.py`）
├── results/
│   ├── raw/                     # 實驗 JSON 輸出
│   └── figures/                 # 自動生成的 PNG/PDF 圖表
└── report/                      # 期末報告與簡報檔案
```

**核心工程紀律**：
1. **私鑰絕不進版控**：`.gitignore` 必須排除 `certs/*.key`、`*.sk`、`data/`（原始大檔）。
2. **單機基準原則**：開發時 4 人各自在筆電測試，但 **Day 4～5 產出報告數據時，M1～M5 必須在同一台機器、相同插電狀態下連續跑完**，確保延遲比較公平。

### 7.1 後期展示與交付優化（Day 6–7 強化項，不阻塞核心實驗）

* **角色隔離打包／部署（展現威脅模型）**：開發期維持單一 Monorepo 結構不變，於後期評估透過建置期打包（例如同一個 GitHub Release 下產出 `cloud` / `edge` / `client` 三份獨立 Assets，或使用 `docker-compose.yml` 多角色隔離容器），確保 Edge 部署包物理上不包含 `client_crypto.py` 與測試資料集。
* **`README.md` 信任邊界導覽與視線區隔**：以「角色 ↔ 存取檔案 ↔ 安全斷言」對照表直觀呈現信任邊界，並將核心執行程式與開發過程紀錄（`plans/`、`scripts/prototypes/`）分區標示，方便第三方 5 分鐘內復現實驗。

---

## 8. 風險控管與砍項清單（Out of Scope）

### 8.1 明確砍除項目（一週內不實作，寫入報告「未來工作」即可）

* **不實作** 變體 B（切分式推論）與 Dropout / Mask Pruning 實驗。
* **不實作** Model Inversion 隱私攻擊重建實驗（RQ5）。
* **不實作** 跨樣本 SIMD 批次打包（統一採用單張影像打包進單一密文）。
* **不實作** FPGA / C++ 底層改寫或零知識證明（ZKP）。

### 8.2 緊急應變預案

| 突發狀況 | 觸發時間點 | 立即應變方案 |
|---|---|---|
| **TenSEAL 在本機無法安裝**（✅ 未觸發，已通過） | Day 1 下午 | 改用 Docker / WSL2 Ubuntu 22.04 + Python 3.10；若仍失敗，Day 2 一早由成員 B 切換至 `Pyfhel`（同樣支援 CKKS 向量運算）。 |
| **$x^2$ 模型訓練發散或準確率過低**（✅ 未觸發，已通過） | Day 2 晚上 | 縮小學習率（`1e-3` → `3e-4`）、加入 `BatchNorm2d` / `BatchNorm1d`（匯出前折疊）與梯度裁剪（`max_norm=1.0`）；若仍不穩，將 `conv1` 通道數從 4 調整為 2 或縮小網路深度以降低數值放大效應。 |
| **TLS 憑證在本地連線除錯耗時過久** | Day 3 下午 | 先用 HTTP 跑通全流程與數據收集（保底），再用 1 小時補上 Uvicorn `--ssl-keyfile` / `--ssl-certfile` 啟用 HTTPS。 |
| **M4 單次推論過慢（> 5 秒/張）** | Day 4 中午 | 將測試子集從 100 筆縮減為固定 50 筆（報告中明確註明樣本數與 fixed seed），確保準時完成所有實驗。 |