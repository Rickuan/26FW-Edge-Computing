# D3｜一鍵批次實驗

範圍是 D 的批次腳本、測試與使用說明。沿用 A 的明文評估、C 的 HTTPS Client（內含 B 的 HE 引擎），以及 D1 已驗證的 JSON 驗證器。

| 進度 | 工項 | 驗收 |
|---|---|---|
| ✅ | 🔗 M1～M4 執行器 | 已對照 A/C 的 CLI，驗證同一 Python 的六個階段順序 |
| ✅ | 📦 驗證與保存 | 已實作本機及 Edge 模型 SHA 檢查；替身測試驗證結果格式、樣本數、失敗保留與獨立目錄 |
| ✅ | 🧪 D3 單元測試 | 四項測試通過。以替身驗證 M5 四組各 100 張，並拒收舊版 50 張、缺組、重複組與錯誤模數鏈 |
| ✅ | ⏱️ M1～M4 本機實測 | 已在 Windows 本機執行，六份 JSON 已通過格式驗證 |
| ⬜ | 🔗 M1～M5 整合實測 | B5 已合入團隊 main。待含 B5 與 D3 的版本在同機完成整輪實驗，預期產生十份 JSON |

## 執行（repo 根目錄）

1. `python -m scripts.run_benchmarks --dry-run` 列出執行順序，無須啟動 Edge。
2. 正式使用全組 Python 3.10／uv 環境與同一台插電基準機，先以 C 的腳本產生憑證並啟動 HTTPS Edge。A 的完整集評估需要 EMNIST；若尚未快取，其入口會下載資料。
3. `uv run --frozen python -m scripts.run_benchmarks --core-only` 執行 M1～M4。可用 `--url`、`--ca-cert` 指定 Edge，預設為 localhost:8443 與 certs/edge.crt。
4. 在包含 B5 腳本的版本執行 `uv run --frozen python -m scripts.run_benchmarks`。D3 透過 B5 的 `--tags` 選取 `cfg8192_s24`、`cfg8192_s26`、`cfg16384_s26`、`cfg16384_s30`，四組各用固定子集的 100 張圖。驗收時核對四份 JSON 的樣本數、參數組合及模數鏈。
5. 每輪在 `results/raw/` 建立獨立目錄，內含已驗證的 JSON 與 `metadata/run.json`。失敗時保留已完成階段，新一輪使用新目錄。D1 整合後將該輪目錄傳給繪圖腳本的 `--input`。
