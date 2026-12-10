# B5: CKKS 參數 Sweep（M5：`8192` vs `16384`）與結果匯出

- **對應分支**：`feat/he-param-sweep`
- **對應藍圖**：`BLUEPRINTv2.md` 第 1.2（RQ3）、3.4、4.1（M5）、6、7 節
- **目標**：完成實驗 M5（`he_sweep`），系統性比較不同 CKKS 參數組（`poly_modulus_degree` `8192` vs `16384` 及不同 `global_scale_bits`）在精度、延遲、記憶體與通訊流量上的權衡，並輸出符合第 3.4 節 Schema 的 JSON 供 D 線繪圖。
- **前置依賴**：B4 正式權重測試通過；需於 Day 4 在全組統一的基準機器與插電狀態下執行。
- **影響檔案範圍**：
  - `scripts/run_he_sweep.py`（M5 參數 Sweep 執行腳本）
  - `results/raw/he_sweep_*.json`（產出之實驗結果檔）
  - `scripts/run_he_sweep_test.py`（乾跑與 JSON Schema 格式驗證測試）

---

## 1. Task 追蹤

> 狀態圖例：`✅` 已完成 ｜ `❌` 失敗／取消 ｜ `⬜` 未開始

| 狀態 | 類別 | 子工項內容 | 完成標準 |
|---|---|---|---|
| ✅ | ✨ 實作 | 撰寫 M5 CKKS 參數 Sweep 執行腳本 | 支援 4 組控制變數 `CKKSConfig` 連續量測與 `gc.collect()` |
| ✅ | ✨ 實作 | 實作符合藍圖第 3.4 節 Schema 之 JSON 匯出 | 完整填入 `metrics`、`latency_ms`、`communication_bytes`、`environment` |
| ✅ | 🧪 測試 | 執行 `--num-samples 2` Dry-Run 與 Schema 驗證 | 單元測試 3/3 通過，4 組乾跑皆無缺漏欄位或異常 |
| ✅ | 📊 實驗 | 執行固定 100 筆子集正式 Sweep | 產出 4 份 `results/raw/he_sweep_*_n100.json`（皆 `top1=0.90`） |
| ✅ | 📝 文件 | 記錄 100 筆 Sweep 指標並準備歸檔 | 同步 `BLUEPRINTv2.md` §4.1/6，待批准後更名為 `.done.` |

---

## 2. 技術決策與理由

1. **本機直跑引擎（不含網路傳輸）**：M5 聚焦於 RQ3「密碼學參數對計算延遲、密文大小與數值精度的影響」，直接呼叫 B2 + B3 引擎量測計算與 payload 大小即可（`network_roundtrip_mean` 填 `0.0` 或標註本機量測），避免受 HTTP 連線波動干擾參數比較。
2. **固定 100 筆子集（`seed=42`）**：與 M1～M4 完全對齊樣本數，4 組控制變數實測總耗時約 8.5 分鐘，可在合理時間內取得具代表性的統計與 P95 延遲。
3. **複用 `src/common/` 工具**：若全組已建立共享 JSON Schema 儲存工具與 Timer，優先複用；若尚未建立則在腳本內實作相容格式並保持介面一致。

---

## 3. 接口定義

### 執行腳本建議路徑
- `scripts/run_he_sweep.py`（或 `src/he/sweep.py` 供 `scripts/run_benchmarks.py` 呼叫）

### 預設比較參數組（可依 B1 結果微調）
1. `cfg8192_s24`（低 scale 對照）：`poly_modulus_degree=8192`, `coeff_mod_bit_sizes=[30, 24, 24, 24, 24, 24, 24, 30]`, `global_scale_bits=24`
2. `cfg8192_s26`（基準組）：`poly_modulus_degree=8192`, `coeff_mod_bit_sizes=[31, 26, 26, 26, 26, 26, 26, 31]`, `global_scale_bits=26`
3. `cfg16384_s26`（控制變數 `N` 對照）：`poly_modulus_degree=16384`, `coeff_mod_bit_sizes=[40, 26, 26, 26, 26, 26, 26, 40]`, `global_scale_bits=26`
4. `cfg16384_s30`（高精度／大參數）：`poly_modulus_degree=16384`, `coeff_mod_bit_sizes=[40, 30, 30, 30, 30, 30, 30, 40]`, `global_scale_bits=30`

### 輸出檔案與 JSON Schema（`results/raw/he_sweep_{tag}_n100.json`）
- 必須完整包含藍圖第 3.4 節頂層欄位：
  - `experiment_id`（如 `"he_sweep_cfg16384_s30_n100"`）、`mode`: `"he_sweep"`
  - `ckks_params`、`dataset`（`num_samples: 100`, `seed: 42`）
  - `metrics`（`top1_accuracy`、`argmax_match_rate_vs_plain_poly`、`max_abs_logit_diff`、`mean_abs_logit_diff`）
  - `latency_ms`（`end_to_end_mean`、`end_to_end_p95`、`client_encrypt_mean`、`edge_infer_mean`、`client_decrypt_mean`）
  - `communication_bytes`（`public_context_once`、`uplink_payload_per_sample`、`downlink_payload_per_sample`）
  - `environment`（`python_version`、`cpu_model`、`git_commit`）

---

## 4. 實作計劃

1. **Sweep 迴圈與計時器**：
   - 載入 `model_poly.safetensors` 與 `test_subset_100.pt` 的前 50 筆樣本。
   - 對每組參數依序初始化 `CKKSContextManager`，記錄 `public_context_once` 大小（bytes）。
   - 逐筆量測加密時間、密文大小、Edge 推論時間、回傳密文大小與解密時間，並計算 `mean` 與 `p95`。
2. **記憶體與異常防護**：
   - 每組參數跑完後主動釋放 Context 並執行 `gc.collect()`，避免 `16384` 參數導致 OOM。
3. **JSON 匯出與對接**：
   - 自動擷取 `platform.python_version()`、CPU 型號與 `git rev-parse --short HEAD` 寫入 `environment`，輸出至 `results/raw/`。

---

## 5. 常見踩坑與防呆對策

1. **`16384` 參數記憶體峰值過高**：`galois_keys` 在 `poly_modulus_degree=16384` 時可達數百 MB；必須於每組參數結束後顯式刪除 `Context` 與密文參考並呼叫 `gc.collect()`。
2. **計時精度與暖機**：首次執行 TenSEAL 運算可能包含冷啟動配置，可考慮先跑 1 筆 warmup（不計入統計），並使用 `time.perf_counter()` 以毫秒（ms）記錄。
3. **JSON 欄位型別**：確保 `np.float32` / `torch.Tensor` 數值皆轉為標準 Python `float` 或 `int`，避免 `json.dump` 拋出 `TypeError`。

---

## 6. 測試計劃

- **Dry-Run 驗證**（`--num-samples 2`）：
  1. 確認 3 組參數皆可正常完成 2 筆樣本推論，無記憶體溢位或 `scale out of bounds`。
  2. 驗證輸出的 JSON 檔案可被成員 D 的 Schema 驗證器（或繪圖腳本）正確解析，無缺漏欄位或 `NaN`。
- **正式跑數據前確認**：實測 2 筆耗時後推算 100 筆總時間，執行前已取得使用者確認。
- **歸檔條件**：產出正式 `results/raw/he_sweep_*.json` 並確認 D 線可順利出圖後，更名為 `plans/.done.B5-he-param-sweep.md`。

---

## 7. 待確認部分

- [x] **基準機器執行協調**：已先於 Apple Silicon 本機產出 100 筆 JSON（含 `cpu_model`）；若全組統一於最終基準機重跑，直接執行 `run_he_sweep.py` 即可覆蓋。
- [x] **`16384` 參數組的 `coeff_mod_bit_sizes`**：實測 `cfg16384_s30` 將 `max|Δ|` 降至 `0.2067`（遠優於 `8192_s26` 的 `1.6478`）。
- [ ] **與成員 D 繪圖腳本對接**：待 D 線整合時確認 `plot_results.py` 讀取 `he_sweep_*.json` 的 glob pattern。
- [x] **額外參數組需求**：已採用 4 組控制變數設計（`8192_s24`、`8192_s26`、`16384_s26`、`16384_s30`）。

---

## 8. 計劃與實作差異

> 實作過程中若與本規劃出現偏差，請於此處記錄差異原因、影響範圍與彌補方式。

| 項目 | 原訂計劃 | 實際實作 | 差異原因 | 彌補方式／不需彌補理由 |
|---|---|---|---|---|
| 參數組與樣本數 | 3 組 × 50 筆 | 4 組（加 `16384_s26`）× 100 筆 | 控制變數拆解 `N` 與 `scale` 影響並對齊 M1～M4 | 已同步更新 `BLUEPRINTv2.md` §4.1 |
| 測試檔位置 | `tests/test_he_sweep.py` | `scripts/run_he_sweep_test.py` | 單檔測試應鄰近原腳本，避免與實驗區混淆 | 已更新 `pyproject.toml` `testpaths` |

