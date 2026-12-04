# 成員 D｜五天實作計畫

依據專案根目錄的 `BLUEPRINTv2.md` 第 3.4、4 節。目標是讓同一批實驗輸出能重畫圖、重現單張推論，並追溯報告引用的數字。

| 進度 | 工項 | 交付物 |
|---|---|---|
| ✅ | 📊 Day 1　結果契約與繪圖（本機） | 六份 mock、三張 PNG／PDF 預覽、四項自動測試通過 |
| ⬜ | 🖥️ Day 2　展示流程與報告骨架 | `scripts/demo_cli.py`、技術報告與投影片大綱 |
| ⬜ | 🔗 Day 3　三方整合 | `scripts/run_benchmarks.py`、單張真實 HTTPS 展示 |
| ⬜ | ⏱️ Day 4　單機基準 | 同環境產出的 M1～M5 JSON、執行條件紀錄 |
| ⬜ | 📝 Day 5　數據凍結與報告整合 | 正式 PNG／PDF、結果表、附數據的報告與簡報大綱 |

## Day 1｜從 JSON 到三張圖

1. 與 A/B/C 對照第 3.4 節。驗證 `experiment_id`、`mode`、`ckks_params`、`dataset`、`metrics`、`latency_ms`、`communication_bytes`、`environment`。讀 A 的 M1/M2 實例確認型別與明文模式的不適用值。
2. 在 `results/raw/{mode}_{tag}.json` 建立六份 mock，涵蓋 M1～M4 各一份及 M5 兩種參數。檔名的 tag 與 experiment_id 都標記 mock；繪圖時明確選擇 mock 或正式資料，並排除訓練歷史 JSON。
3. 用 Matplotlib 建立 `scripts/plot_results.py`，需要時採用 Seaborn 配色。三圖固定模式順序、色彩、單位與樣本數，輸出至 `results/figures/`，mock 圖在圖名及圖內標明來源。

| 圖 | 畫法與比較條件 |
|---|---|
| 準確率 | 比較同一組 100 筆樣本上的 M1～M4 top-1；M1/M2 完整測試集另列表。 |
| 端到端延遲 | 堆疊加密、傳輸、推論、解密的平均毫秒數，另標實測端到端平均與 p95。本機模式標為本機推論。與 C 確認傳輸段扣除 Edge 計時，保留序列化等未歸類差額。 |
| 通訊量與參數 | 分面展示 M3/M4 每張上下行 bytes、單次 session 的 public context bytes，以及 M5 各設定的大小、平均延遲與最大 logit 誤差。與 C 約定 payload 的量測層級，圖上明列單位。 |

**檢查點**　六份 mock 可重畫三圖。缺欄位或準確率超出 0～1 時回報檔名與欄位；正式圖的輸入清單排除 mock。將驗證與繪圖測試放在 `tests/`。

本機重跑（repo 根目錄，PowerShell）：

```powershell
.\.venv\Scripts\python.exe scripts/validate_results.py results/raw
.\.venv\Scripts\python.exe scripts/plot_results.py --source mock
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

以 Python 3.13.3 與 Matplotlib 3.11.2 驗證本機預覽，並另以 A 分支四份基準 JSON 驗證格式。正式實驗使用全組的 Python 3.10／uv 環境；團隊仍需確認 C 的網路計時與 payload 口徑。

## Day 2｜完成 Demo 骨架與講解順序

1. `scripts/demo_cli.py` 接受固定樣本索引或單張圖片，沿用 A 的方向修正與正規化，印出正向 ASCII 圖，保留同一輸入給明文與密文路徑。基本介面使用終端文字，Rich 僅作選用排版。
2. 呼叫 B 的 Client 模組進行 im2col 和 CKKS 加密，顯示序列化密文的 bytes 與前 64 bytes hex。透過 C 驗證憑證的 HTTPS Client 呼叫 `/session` 傳送 public context，再呼叫 `/infer/he` 送出密文。
3. Client 解密回傳的 26 維 logits，列出預測字母與 Top-3；用 A 的同版平方模型算明文 logits，輸出 argmax 是否一致、最大絕對誤差及各段耗時。
4. 在 `report/` 擬定報告章節與投影片順序，先標上各段要引用的實驗、圖和 Demo 畫面。

**檢查點**　固定輸入可依序展示影像、密文、請求、解密與比較。B/C 尚未就緒時以明示的 mock 測流程；憑證錯誤或 Edge 離線時顯示失敗步驟。

## Day 3｜串接 A/B/C 與一鍵實驗

1. A 提供資料子集、明文評估入口與權重雜湊；B 提供 HE 推論、明密文校驗與參數組；C 提供 HTTPS 服務、Client 和計時／流量欄位。確認三方使用同一份 poly 權重與樣本順序。
2. 建立 `scripts/run_benchmarks.py`，依序檢查資料、權重 SHA-256、服務健康狀態與公開 context，再呼叫各模組。記錄 Python 版本、CPU 型號、Git commit、資料 split／筆數／seed 及 CKKS 設定。
3. 每組成功且通過格式驗證後才寫入正式結果路徑；失敗時列出模式與原因，保留已完成結果。用獨立 tag 跑少量樣本預演。

**檢查點**　真實 Demo 完成一張圖的 HTTPS 密文推論；Edge 通過權重雜湊與無私鑰檢查。預演 JSON 可被繪圖工具讀取，與正式基準可區分。

## Day 4｜執行可重現的正式基準

同一台機器、相同插電狀態與 Python 3.10／uv 鎖定環境下依序執行。記錄啟動指令、權重雜湊與資料索引來源；每次更換 CKKS 設定記錄新的 context 大小。

| 實驗 | 資料與執行方式 | 主要輸出 |
|---|---|---|
| M1 `plain` | 本機 ReLU；完整測試集與 seed=42 固定 100 筆各跑一輪 | 準確率、延遲 |
| M2 `plain_poly` | 本機平方模型；與 M1 相同兩組資料 | 準確率、明文參考 logits |
| M3 `plain_tls` | 同一 100 筆，經 HTTPS 傳明文至 Edge | 端到端平均／p95、分段耗時、雙向 bytes |
| M4 `he` | 同一 100 筆，經 HTTPS 傳 CKKS 密文 | 同 M3，加上對 M2 的 argmax 一致率、最大／平均絕對 logit 誤差 |
| M5 `he_sweep` | 與 B 在相同固定 50 筆上比較兩組參數，例如 N=8192 與 16384 | 完整參數、延遲、密文大小、誤差 |

**檢查點**　M1～M5 均有第 3.4 節格式的正式 JSON。核對各組的樣本數、seed、環境與單位；若依藍圖應變縮小 M4，記錄原因並用相同樣本重算對照。

## Day 5｜凍結數據、出圖與報告整合

1. 從正式 JSON 重建三張圖，輸出報告用 PNG 與可縮放的 PDF；逐一核對圖例、樣本數與表格數值。保留圖表所引用的 experiment_id 及重跑指令。
2. 技術報告依序撰寫問題與威脅模型、三方架構與實驗方法、以下三組結果、限制與優化方向。每個結論附上對應圖表或 JSON。

| 報告問題 | 證據與解讀方式 |
|---|---|
| RQ1　精度損失來自哪一步？ | 用 M1→M2 的準確率差呈現平方激活影響，再用 M2→M4 的一致率及 logit 誤差量化 CKKS 近似造成的偏差。 |
| RQ2　HE 增加多少成本？ | 並列 M1、M3、M4 的平均延遲、p95 與流量；以 M3/M4 同 TLS 路徑比較加密推論成本，分列一次性 context 和每張影像開銷。 |
| RQ3　CKKS 參數如何取捨？ | 同一 50 筆比較 M5 各設定的延遲、大小與誤差；列出 degree、scale、模數鏈，指出同時變動的設定。 |
| 為何不用 TLS 就好？ | 威脅模型假設 Edge 誠實執行但可能查看資料。TLS 保護傳輸，M3 的影像在 Edge 終止 TLS 後成為明文。M4 讓 Edge 在密文上計算，私鑰留在 Client。以角色資料流、無私鑰檢查與 Demo 說明。 |

3. 簡報順序：使用情境與威脅 → 三方資料流 → 單張 Demo → RQ1～RQ3 各一張結果頁 → 成本、限制與結論。預留實際數據及 Demo 備援畫面位置。

**檢查點**　正式 JSON 可重畫全部報告圖；展示用樣本可重跑並顯示明密文比較；報告與簡報中的數值皆能追溯至結果檔。交付全組於 Day 6–7 完稿及預演。
