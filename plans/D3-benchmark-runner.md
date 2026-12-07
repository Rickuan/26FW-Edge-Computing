# D3｜一鍵批次實驗

範圍是 D 的批次腳本、測試與使用說明。沿用 A 的明文評估、C 的 HTTPS Client（內含 B 的 HE 引擎），以及 D1 已驗證的 JSON 驗證器。

| 進度 | 工項 | 驗收 |
|---|---|---|
| ✅ | 🔗 M1～M4 執行器 | 已對照 A/C 的 CLI，驗證同一 Python 的六個階段順序 |
| ✅ | 📦 驗證與保存 | 已實作本機及 Edge 模型 SHA 檢查；替身測試驗證結果格式、樣本數、失敗保留與獨立目錄 |
| ✅ | 🧪 D3 本機驗證 | 三項測試通過；用 A/C 已提交的 JSON 重播與模擬 M5 驗證流程，已實測缺少 B5 的提示 |
| ⬜ | ⏱️ 真實單機基準 | M1～M4 尚待正式環境執行，M5 真實串接待 B 交付並確認 CLI |

## 執行（repo 根目錄）

1. `python -m scripts.run_benchmarks --dry-run` 列出執行順序，無須啟動 Edge。
2. 正式使用全組 Python 3.10／uv 環境與同一台插電基準機，先以 C 的腳本產生憑證並啟動 HTTPS Edge。A 的完整集評估需要 EMNIST；若尚未快取，其入口會下載資料。
3. `uv run --frozen python -m scripts.run_benchmarks --core-only` 執行 M1～M4。可用 `--url`、`--ca-cert` 指定 Edge，預設為 localhost:8443 與 certs/edge.crt。
4. B5 到位後執行 `uv run --frozen python -m scripts.run_benchmarks`。D 預留的 CLI 介面為 `python -m scripts.run_he_sweep --num-samples 50 --output-dir DIR`。這是待與 B 確認的介面；缺入口時完整模式會在開始前提示。
5. 每輪在 `results/raw/` 建立獨立目錄，內含已驗證的 JSON 與 `metadata/run.json`。失敗時保留已完成階段，新一輪使用新目錄。D1 整合後將該輪目錄傳給繪圖腳本的 `--input`。
