# C4: Client 端雙模式推論腳本與實驗 JSON 產出（M3 / M4）

- **對應分支**：`feat/c4-client-tls-runner`
- **對應藍圖**：`BLUEPRINTv2.md` §2.2、§3.2、§3.3、§3.4、§4.1（M3, M4）
- **目標**：實作 Client 端推論與基準量測腳本 `src/client/run_client.py`，支援 `--mode plain_tls` 與 `--mode he`，精準量測四段延遲與 payload bytes，並輸出符合第 3.4 節 Schema 的 JSON 供成員 D 繪圖。
- **前置依賴**：C1（TLS 憑證）、C2（`/session`、`/infer/plain`）、C3（`/infer/he`）、B2（`CKKSContextManager`）、`data/test_subset_100.pt`。
- **影響檔案範圍**：
  - `src/client/__init__.py`
  - `src/client/run_client.py`（HTTPS Client、四段計時、Bytes 統計、JSON 匯出）
  - `src/client/run_client_test.py`（單元與端到端 Mock/TLS 測試）
  - `results/raw/plain_tls_*.json`、`results/raw/he_*.json`（M3/M4 實驗輸出）

---

## 1. Task 追蹤

> 狀態圖例：`✅` 已完成 ｜ `❌` 失敗／取消 ｜ `⬜` 未開始（每子工項對應 1 個或多個獨立原子化 commit）

| 狀態 | 類別 | 子工項內容 | 完成標準 |
|---|---|---|---|
| ✅ | ✨ 實作 | 實作 `src/client/run_client.py` TLS 連線與 `plain_tls` / `he` 推論迴圈 | 複用 `httpx.Client` 長連線，支援 `/health` 預檢與 `/session` 註冊 |
| ✅ | 📊 量測 | 實作四段延遲（加解密／網路／Edge）與 payload bytes 統計 | 四段時間定義完全對齊 §3.4，含 `mean` 與 `end_to_end_p95` |
| ✅ | ✨ 實作 | 實作誤差計算與 §3.4 標準 JSON 匯出（含 `environment` 欄位） | 輸出可被成員 D 腳本直接解析，數值與 M2 `plain_poly` 對齊 |
| ✅ | 🧪 測試 | 撰寫 `src/client/run_client_test.py` 驗證雙模式流程與 Schema | 覆蓋連線失敗攔截、四段計時合理性與輸出 JSON 完整性 |
| ⬜ | 📊 實驗 | 於基準機跑完 M3 (`plain_tls`) 與 M4 (`he`) 100 筆子集實驗 | M3 已完成；M4 已完成 5 筆試跑（~2.23s/筆），待確認執行 100 筆 |
| ⬜ | 📝 文件 | 記錄實作差異並歸檔本規劃檔為 `plans/.done.C4-client-tls-runner.md` | 驗收完畢後作為分支最後一次 commit 歸檔 |

---

## 2. 技術決策與理由

1. **單一 `httpx.Client` Keep-Alive 連線複用**：整個推論迴圈共用同一個 `httpx.Client(verify=ca_cert, timeout=60.0)` 實例，避免每次推論重複執行 TLS 握手而污染 `network_roundtrip_mean`；`timeout=60.0` 確保約 124 MB Base64 Public Context 上傳穩定不逾時。
2. **四段延遲量測邊界（對齊 `BLUEPRINTv2.md` §3.4）**：
   - `client_encrypt_mean`：包住 `crypto.encrypt_image(img)`（含密文序列化，不含 `encode_b64`）；`plain_tls` 固定為 `0.0`。
   - `client_decrypt_mean`：包住 `crypto.decrypt_logits(resp_bytes)`（含拆包，不含 `decode_b64`）；`plain_tls` 固定為 `0.0`。
   - `edge_infer_mean`：取 Edge 回傳之 `edge_compute_ms` 平均。
   - `network_roundtrip_mean`：以 Client 端 `http_rtt_ms = (t_after_post - t_before_post) * 1000` 減去 `edge_compute_ms`（夾下限 `0.0`）；`end_to_end_mean` 與 `end_to_end_p95` 取單筆 `encrypt_ms + http_rtt_ms + decrypt_ms` 統計。
3. **通訊量與明文參考基準**：`communication_bytes` 以實際經 TLS 傳輸的 UTF-8 JSON body 長度計算（`public_context_once` 僅 `he` 記錄 `/session` body bytes，否則為 `0`；`uplink` / `downlink` 記錄 `/infer/*` 請求與回應平均 bytes）。精度比對以 `artifacts/model_poly.safetensors` 本地推論結果為 `plain_poly` 參考基準（不依賴遠端）。

---

## 3. 接口定義

### `src/client/run_client.py` CLI 與函式介面
- **CLI 參數**：
  - `--mode {plain_tls,he}`（必填）
  - `--url`（預設 `https://localhost:8443`）、`--ca-cert`（預設 `certs/edge.crt`）
  - `--subset-path`（預設 `data/test_subset_100.pt`）、`--poly-weights`（預設 `artifacts/model_poly.safetensors`）
  - `--output-dir`（預設 `results/raw`）、`--tag`（預設 `subset100` / `cfg8192_subset100`）、`--limit`（可選抽樣筆數）
- **輸出檔名與 Schema**：寫入 `results/raw/{mode}_{tag}.json`，頂層包含 `experiment_id`、`mode`、`ckks_params`（`plain_tls` 為 `null`）、`dataset`、`metrics`、`latency_ms`、`communication_bytes`、`environment`（複用 `get_environment_info()` 或同構實作）。

---

## 4. 實作計劃

1. **Preflight 與 Session 建立**：`run_experiment(...)` 啟動 `httpx.Client` 後先呼叫 `GET /health`；若為 `he` 模式，初始化 `CKKSContextManager(DEFAULT_CKKS_CONFIG)` 並上傳 `encode_b64(export_public_context_bytes())` 至 `POST /session` 取得 `session_id` 與 `public_context_once` bytes。
2. **逐筆推論與統計**：讀取 `test_subset_100.pt` 依序送出 `/infer/plain` 或 `/infer/he`，收集每筆四段延遲、uplink/downlink bytes 與解密後 logits。
3. **精度指標與 JSON 匯出**：計算 `top1_accuracy`、`argmax_match_rate_vs_plain_poly`、`max_abs_logit_diff`、`mean_abs_logit_diff`，填入環境資訊並寫入 JSON。

---

## 5. 錯誤處理與常見踩坑對策

| 情境 | 處理與防呆策略 |
|---|---|
| Edge Server 未啟動或 TLS 憑證驗證失敗 | 立即拋出 `RuntimeError` 並提示確認 `--ca-cert` 與 Server URL，不寫入空結果檔 |
| 任一推論請求回傳 HTTP `>= 400` | 立即中止迴圈並印出狀態碼與回應內容，防止錯誤樣本扭曲延遲統計 |
| Client 端預檢 `end_to_end_mean` 計算重複計時 | 嚴格確保 `http_rtt_ms` 不重複納入 `encrypt`/`decrypt`，各段時間加總與端到端誤差保持一致 |

---

## 6. 測試計劃

- **測試檔案**：`src/client/run_client_test.py`（使用 `httpx.MockTransport` 接 FastAPI `TestClient` 或本地啟動測試，不要求執行完整 100 筆 HE）。
- **測試案例**：
  1. `test_plain_tls_end_to_end_schema`：以 `--limit 3` 跑通 `plain_tls`，驗證 `ckks_params is None`、`client_encrypt_mean == 0.0` 與 §3.4 全欄位齊備。
  2. `test_he_end_to_end_schema_and_bytes`：以 `--limit 2` 跑通 `he`，驗證 `public_context_once > 0`、`uplink/downlink > 0`、四段延遲皆 `>= 0` 且與 `plain_poly` argmax 一致。
  3. `test_aborts_on_http_error`：模擬 `/infer/he` 回傳 404 時正確拋錯且不產生輸出 JSON。
- **執行指令**：`uv run pytest src/client/run_client_test.py -v`
- **長時實驗前置確認**：正式執行 100 筆 M4 (`he`) 前，先以 `--limit 5` 實測單筆耗時並依 `AGENTS.md` §6.2 回報預估總時間再執行。
- **歸檔條件**：M3/M4 實驗產出並經成員 D 驗證後，更名為 `plans/.done.C4-client-tls-runner.md`。

---

## 7. 待確認部分

- [x] **`communication_bytes` 口徑確認**：採 HTTP UTF-8 JSON body 大小（含 Base64 開銷）以真實反映 HTTPS 傳輸流量。
- [ ] **單機基準執行時段**：依 `BLUEPRINTv2.md` §7，需與 A/B/D 約定同一台基準機一次連續跑完 M1～M5。

---

## 8. 計劃與實作差異

> 實作過程中若與本規劃出現偏差，請於此處記錄差異原因、影響範圍與彌補方式。

| 項目 | 原訂計劃 | 實際實作 | 差異原因 | 彌補方式／不需彌補理由 |
|---|---|---|---|---|
| （待填寫） | — | — | — | — |
