# B3: Edge 端同態 CNN 推論引擎

- **對應分支**：`feat/he-edge-inferencer`
- **對應藍圖**：`BLUEPRINTv2.md` 第 2.1、3.1、3.2、3.3、5 節
- **目標**：於 `src/he/` 實作 Edge 端無私鑰密文推論引擎 `EncryptedCNNInferencer`，支援載入 `safetensors` 權重、驗證 Context 無私鑰，並執行完整 5 層同態 CNN 前向運算。
- **前置依賴**：B2 完成序列化格式定義；可先以假 `safetensors` 權重開發，Day 3 無縫替換為成員 A 的正式權重。
- **影響檔案範圍**：
  - `src/he/__init__.py`（匯出 `EncryptedCNNInferencer`）
  - `src/he/edge_inferencer.py`（權重載入、無私鑰斷言與密文推論引擎）
  - `src/he/edge_inferencer_test.py`（單元測試）

---

## 1. Task 追蹤

> 狀態圖例：`✅` 已完成 ｜ `❌` 失敗／取消 ｜ `⬜` 未開始

| 狀態 | 類別 | 子工項內容 | 完成標準 |
|---|---|---|---|
| ✅ | ✨ 實作 | 實作 `safetensors` 權重載入與形狀轉置對齊 | 以 `safetensors.numpy` 驗證 6 Key / `float32` / shape 並計算 SHA-256 |
| ✅ | ✨ 實作 | 實作 `EncryptedCNNInferencer` 5 層同態推論 | 跑通 `conv2d_im2col` + `pack_vectors` → `square_` → `mm_` → `square_` → 26×`dot` |
| ✅ | 🔒 安全 | 強制執行 Edge 端無私鑰斷言檢查 | `load_public_context` 與 `infer` 皆強制斷言 `not ctx.is_private()` |
| ✅ | 🧪 測試 | 撰寫引擎單元測試與私鑰拒絕測試 | 5 項單元測試全數通過，端到端隨機權重誤差 `< 0.1` |
| ✅ | 📝 文件 | 記錄決策並準備歸檔本規劃檔 | 補齊設計理由並更新 `BLUEPRINTv2.md` Day 2 進度 |

---

## 2. 技術決策與理由

1. **模型與 Context 分離設計**：權重於 Edge Server 啟動時載入一次並常駐記憶體；Public Context 則於每次 Client 建立 Session 時反序列化並傳入推論函式（支援多 Session 切換與 B5 參數 Sweep）。
2. **明文權重預先轉換**：載入 `safetensors` 時即完成 `conv1` kernel list 轉換與 `fc1.weight.T`、`fc2.weight.T` 轉置，避免每次推論重複進行記憶體重排。
3. **無條件安全性斷言**：每次反序列化 `public_context_bytes` 後立即執行 `assert not ctx.is_private()`，即使上層 API 誤傳含私鑰 Context 也會在引擎層被攔截。

---

## 3. 接口定義

### 模組路徑建議
- `src/he/edge_inferencer.py`

### 權重檔契約（`safetensors`）
- 必須包含以下 6 個 `float32` Tensor Keys：
  - `conv1.weight` `(4, 1, 7, 7)`、`conv1.bias` `(4,)`
  - `fc1.weight` `(64, 256)`、`fc1.bias` `(64,)`
  - `fc2.weight` `(26, 64)`、`fc2.bias` `(26,)`

### 對外類別與方法契約
- `EncryptedCNNInferencer(weights_path: str | Path)`：
  - `__init__`：讀取並驗證 `safetensors` 權重形狀與型別，預先準備 TenSEAL 運算所需格式。
  - `load_public_context(context_bytes: bytes) -> ts.Context`：
    - 反序列化並執行 `assert not ctx.is_private(), "Security violation: Edge must not hold secret key!"`。
  - `infer(public_context: ts.Context, ciphertext_bytes: bytes, windows_nb: int) -> bytes`：
    - 反序列化密文向量、執行 5 層同態推論，回傳序列化後的 26 維密文 logits `bytes`。

---

## 4. 實作計劃

1. **權重載入與形狀對齊**：
   - 使用 `safetensors.torch.load_file`（或 `numpy`）讀取權重檔，驗證 6 個 Key 皆存在且 shape 完全符合契約。
   - `conv1.weight` `(4, 1, 7, 7)` 轉為 4 組 `7×7` 權重列表以配合 `conv2d_im2col`。
   - `fc1.weight` `(64, 256)` 轉置為 `(256, 64)`；`fc2.weight` `(26, 64)` 轉置為 `(64, 26)`。
2. **同態前向傳播流程（依 B1 實測結果調整）**：
   - 對 4 個輸出 channel 各自執行 `enc_image.conv2d_im2col(kernel, windows_nb) + bias`，再以 `ts.CKKSVector.pack_vectors(...)` 合併為 256 slots。
   - `x.square_()` → `x = x.mm(fc1_weight_T) + fc1_bias` → `x.square_()`。
   - `fc2` 採 26 次 `x.dot(row) + bias`（避免二次 `mm()` slot 未複製誤差），將 26 份序列化密文以 length-prefixed 二進位格式打包為單一 `bytes` 回傳。
3. **Bias 與 Channel 對齊細節**：
   - 依 B1 原型結果，確認 `conv2d_im2col` 後 4 個 output channels 共 `4×64=256` slots 的 bias 擴展方式（每個 channel 的 bias 需重複 `windows_nb=64` 次或依 TenSEAL `conv2d_im2col` 排列展開）。

---

## 5. 常見踩坑與防呆對策

1. **Channel-First 展平對齊**：PyTorch `Conv2d` 輸出為 `(4, 8, 8)` 展平為 `256` 維；需確認 TenSEAL `conv2d_im2col` 輸出向量之 slot 順序是否與之完全一致，否則 `fc1.weight` 需依實際 slot 排列做列重排。
2. **密文向量反序列化綁定 Context**：`ts.ckks_vector_from(public_context, ciphertext_bytes)` 必須綁定與加密端相容之 `public_context`，不可混用不同 Session 的 Context。
3. **權重精度型別**：`safetensors` 內為 `float32`，轉成 Python `list` 或 `numpy.float64` 供 TenSEAL 明文編碼時需維持數值一致，避免不必要精度截斷。

---

## 6. 測試計劃

- **單元測試項目**：
  1. `test_reject_private_context`：傳入包含 secret key 的 context bytes，確認 `load_public_context` 拋出 `AssertionError`。
  2. `test_missing_weight_key_raises`：傳入缺少 `fc2.bias` 的測試 `safetensors` 檔，確認拋出明確錯誤。
  3. `test_invalid_weight_shape_raises`：傳入形狀不符（如 `fc1.weight` 為 `(32, 256)`）之權重檔，確認在初始化階段即攔截。
  4. `test_edge_infer_output_bytes`：以假權重與 B2 產生的密文執行 `infer()`，確認回傳非空 `bytes` 且無 TenSEAL scale/depth 例外。
- **歸檔條件**：測試全數通過並與 C 線完成 `/infer/he` 介面對接後，更名為 `plans/.done.B3-he-edge-inferencer.md`。

---

## 7. 待確認部分

- [x] **權重雜湊驗證分工**：提供可選 `expected_sha256` 參數，並於初始化時計算保存 `self.model_sha256` 供 C 線 `/health` 直接使用（免重複讀檔）。
- [x] **Bias 排列對齊**：已於 B1 實測確認逐 channel 計算時直接加純量 bias 再 `pack_vectors` 即可對齊。
- [x] **In-place 與記憶體管理**：實測 `mm_()` 與 `mm()` 數值一致（`max|Δ| = 0.000195`），採 `square_()` + `mm_()` 減少中間密文複本。

---

## 8. 計劃與實作差異

> 實作過程中若與本規劃出現偏差，請於此處記錄差異原因、影響範圍與彌補方式。

| 項目 | 原訂計劃 | 實際實作 | 差異原因 | 彌補方式／不需彌補理由 |
|---|---|---|---|---|
| 權重讀取 | `safetensors.torch` | `safetensors.numpy` | 使 Edge 完全不依賴 `torch` / `src/models/`，便於後期角色隔離 | 驗證相同 6 Key、`float32` 與 shape |
| 矩陣乘法 | `mm()` | `mm_()`（`fc1`）+ 26×`dot`（`fc2`） | `mm_()` 降低記憶體峰值；26×`dot` 避開二次 `mm` 未複製 slot 誤差 | 單元測試已驗證誤差 `< 0.1` |
