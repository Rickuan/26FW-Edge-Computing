# D2 單張手寫字母 Demo

分支 `feat/d2-demo-cli` 從本機 `main` 的 `8a8b2aa` 建立。目標是在終端用同一張測試圖片，展示 Client 加密、Edge 密文推論、Client 解密，以及與 A 的明文模型逐類比較。

| 進度 | 工項 | 驗收 |
|---|---|---|
| ✅ | 📋 確認介面與範圍 | 已核對 A 的子集及權重、B 的加解密方法與 C 的 HTTPS Client |
| ✅ | 🖥️ 展示程式 | 入口為 `python -m scripts.demo_cli --index 0`，已驗證 CLI 說明與替身展示流程 |
| ✅ | 🧪 替身測試 | `python -m unittest scripts.demo_cli_test -v` 四項通過，涵蓋單張流程、請求內容、索引與預測比較 |
| ⬜ | 🔗 真實 HTTPS 驗收 | 本次依使用者指定僅驗證程式與替身；真實單張推論待專案環境就緒後另行確認 |

## 輸入與資料流

1. 以 `--index` 選取 A 的 `data/test_subset_100.pt`。沿用 `load_test_subset` 的正向、已正規化影像，檢查索引範圍，印出 28×28 ASCII 預覽及真實字母（0 對應 A）。
2. 沿用 C 的 HTTPS Client 建立方式與健康檢查，驗證憑證並比對本機和 Edge 的模型 SHA-256。預設服務為 `https://localhost:8443`，憑證為 `certs/edge.crt`。
3. 以 B 的 `CKKSContextManager` 建立 context，透過 C 的 session 流程送出 public context。Client 使用 `encrypt_image` 加密一次，印出該密文的序列化大小與前 64 bytes 的 hex。
4. 使用同一份密文、`windows_nb` 與 session ID，依 C 的 `POST /infer/he` 契約送出請求。C 的現有單張推論函式封裝了加密步驟，實作時須確保終端預覽與實際送出的密文一致。
5. Client 呼叫 `decrypt_logits` 取得 26 維分數，用穩定的 softmax 顯示 Top-3 字母與機率。以 A 的同版 PolyCNN 對同一張圖計算明文 logits，顯示兩者預測、argmax 是否一致及最大絕對 logit 誤差。
6. 顯示加密、HTTPS 往返、Edge 回報的運算時間、解密耗時。Edge 時間包含在 HTTPS 往返內；推論總耗時與一次性的 session 建立分開計量。

## 交付與驗證

- D 的程式與測試預定為 `scripts/demo_cli.py`、`scripts/demo_cli_test.py`。沿用既有依賴與終端文字輸出；若需更改 A/B/C 介面，先提交差異與原因給使用者確認。
- 單元測試涵蓋索引邊界、ASCII 明暗、Top-3 與誤差，以及傳輸替身收到的密文和畫面預覽相符。憑證、連線或模型雜湊錯誤時，顯示失敗步驟並以非零狀態結束。
- 真實驗收使用專案 Python 3.10、鎖定依賴、C 的憑證腳本與 HTTPS Edge。資料集、模型及私鑰分別依既有角色邊界使用。記錄樣本索引、預測與誤差以便重跑；密文由隨機加密產生，每次 hex 可不同。
- 第一個確認點交付本規劃。確認實作後才進入程式與測試；D2 結束時列出檔案及實測結果，再由使用者決定提交與後續 D3。
