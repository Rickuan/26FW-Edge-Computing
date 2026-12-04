# B2: Client 端 CKKS Context 與加解密封裝

- **對應分支**：`feat/he-client-crypto`
- **對應藍圖**：`BLUEPRINTv2.md` 第 2.2、3.1、3.2、5 節
- **目標**：於 `src/he/` 實作 Client 端加密模組，提供 CKKS Context 建立、無私鑰 Public Context 匯出、單張影像 `im2col` 加密與 26 維 logits 解密功能。
- **前置依賴**：B1 完成並鎖定 `cfg_8192` 參數與 `im2col` 維度對齊細節。
- **影響檔案範圍**：
  - `src/he/__init__.py`（匯出 `CKKSConfig`、`CKKSContextManager` 與 `codec` 工具）
  - `src/he/codec.py`（`CKKSConfig`、length-prefixed 打包/拆包、`encode_b64`/`decode_b64`）
  - `src/he/client_crypto.py`（Client 端加解密與公鑰 Context 匯出）
  - `src/he/codec_test.py`、`src/he/client_crypto_test.py`（單元測試）

---

## 1. Task 追蹤

> 狀態圖例：`✅` 已完成 ｜ `❌` 失敗／取消 ｜ `⬜` 未開始

| 狀態 | 類別 | 子工項內容 | 完成標準 |
|---|---|---|---|
| ✅ | ✨ 實作 | 定義 `CKKSConfig` 與 `codec.py`（打包／Base64） | 支援參數化建立 Context 與 length-prefixed 封裝／拆解 |
| ✅ | ✨ 實作 | 實作 `im2col` 影像加密與 Public Context 匯出 | 輸出 `(ciphertext_bytes, windows_nb)` 與無私鑰 Context bytes |
| ✅ | ✨ 實作 | 實作 26 維 logits 解密與拆包輔助函式 | 成功拆包並解密還原為長度 26 之浮點數列表 |
| ✅ | 🧪 測試 | 撰寫 `codec` 與 `client_crypto` 單元測試 | 測試全數通過且 `is_private() is False` |
| ✅ | 📝 文件 | 與 C 線確認介面並歸檔本規劃檔 | 已同步 `BLUEPRINTv2.md` §3.3/3.4 並更名為 `.done.` |

---

## 2. 技術決策與理由

1. **物件導向封裝（`CKKSContextManager`）**：將 Secret Key 生命週期鎖定在 Client 端實例內部，避免私鑰意外洩漏至回傳字典或序列化流程。
2. **強制剝除私鑰介面**：在匯出 public context 時獨立呼叫 `make_context_public(generate_galois_keys=False, generate_relin_keys=False)`，並於回傳前自我斷言 `not pub_ctx.is_private()`，確保符合威脅模型。
3. **參數化設計（支援 M5）**：`CKKSConfig` 支援傳入 `poly_modulus_degree`、`coeff_mod_bit_sizes` 與 `global_scale_bits`，使 B5 Sweep 與 C 線 Client 可共用同一套封裝。

---

## 3. 接口定義

### 模組路徑建議
- `src/he/client_crypto.py`（或 `src/he/context.py`）

### 對外類別與方法契約
- `CKKSConfig`（dataclass）：
  - `poly_modulus_degree: int = 8192`
  - `coeff_mod_bit_sizes: list[int] = [31, 26, 26, 26, 26, 26, 26, 31]`
  - `global_scale_bits: int = 26`
- `CKKSContextManager(config: CKKSConfig)`：
  - `export_public_context_bytes() -> bytes`：回傳不含 secret key 的序列化的 TenSEAL Context（含 `galois_keys` 與 `relin_keys`），供 C 線 Base64 編碼後送至 `POST /session`。
  - `encrypt_image(image: np.ndarray | torch.Tensor) -> tuple[bytes, int]`：
    - 輸入：形狀 `(28, 28)` 或 `(1, 28, 28)`、數值範圍 `[-1.0, 1.0]`。
    - 輸出：`(ciphertext_bytes, windows_nb)`，對應 C 線 `POST /infer/he` 之 `ciphertext_b64` 與 `windows_nb`。
  - `decrypt_logits(logits_bytes: bytes, num_classes: int = 26) -> list[float]`：
    - 輸入：Edge 回傳的 length-prefixed 26 份單值密文打包 `bytes`。
    - 輸出：長度為 `26` 的明文浮點數 logits 列表。

---

## 4. 實作計劃

1. **參數驗證與 Context 初始化**：
   - 依 `CKKSConfig` 建立 `ts.context`，設定 `global_scale = 2**global_scale_bits`，主動呼叫 `generate_galois_keys()` 與 `generate_relin_keys()`。
2. **Public Context 安全匯出**：
   - 複製或操作 context 序列化為 bytes 前，確保原實例仍保留 secret key 供後續解密，匯出副本則剝除私鑰（注意 TenSEAL `make_context_public` 是否會就地修改物件，需實測確認並做防禦性複製或重新載入）。
3. **影像前處理檢查與 `im2col` 加密**：
   - 檢查輸入張量維度為 `28×28`（自動擠壓單通道 `1×28×28`），確認數值無 `NaN/Inf`。
   - 呼叫 `ts.im2col_encoding(self._ctx, img_2d, kernel_x=7, kernel_y=7, stride=3)` 取得 `(enc_vec, windows_nb)` 並序列化為 `bytes`。
4. **密文 Logits 解密**：
   - 依 B1 定案的方案 A，將 `logits_bytes` 依 length-prefixed 格式拆解為 26 份單值密文 `bytes`，逐一以 `ts.ckks_vector_from(self._ctx, blob).decrypt()[0]` 解密還原（合計約 11 ms）。

---

## 5. 常見踩坑與防呆對策

1. **Public Context 誤帶私鑰或就地覆寫**：`make_context_public` 若會修改原實例，將導致後續無法解密；匯出前必須保留含私鑰的原始 Context，並對匯出 bytes 反序列化檢查 `is_private() is False`。
2. **數值範圍未正規化**：若輸入影像未縮放至 `[-1.0, 1.0]`（例如誤傳 `[0, 255]`），經過兩次 $x^2$ 後會嚴重溢出；加密前須檢查數值邊界並發出警告或錯誤。
3. **解密後向量長度補齊**：CKKS 向量內部可能包含 padding slots，解密後必須明確切片 `[:num_classes]`（即前 26 維）。

---

## 6. 測試計劃

- **單元測試項目**（`src/he/client_crypto_test.py`）：
  1. `test_public_context_has_no_secret_key`：將 `export_public_context_bytes()` 反序列化後，驗證 `ctx.is_private() is False`，且仍具備運算所需公鑰。
  2. `test_encrypt_image_shape_and_windows_nb`：輸入 `(1, 28, 28)` 影像，確認回傳 `windows_nb == 64` 與非空 `bytes`。
  3. `test_encrypt_invalid_shape_raises`：輸入錯誤形狀（如 `(3, 28, 28)`）應拋出 `ValueError`。
  4. `test_decrypt_logits_roundtrip`：對隨機 26 維向量加密後呼叫 `decrypt_logits`，驗證誤差 `< 1e-4`。
  5. `test_client_retains_secret_key_after_export`：匯出 public context 後，確認原 `CKKSContextManager` 仍可正常解密。
- **歸檔條件**：測試全數通過且 C 線確認介面可用後，更名為 `plans/.done.B2-he-client-crypto.md`。

---

## 7. 待確認部分

- [x] **TenSEAL `make_context_public` 行為**：改採 `serialize(save_secret_key=False)` 匯出，不修改原 `self._ctx`。
- [x] **與成員 C 的序列化對接**：核心介面回傳 `bytes`，另於 `src/he/codec.py` 提供 `encode_b64` / `decode_b64`（已記錄於 `BLUEPRINTv2.md` §3.3）。
- [x] **單筆延遲量測邊界**：已於 `BLUEPRINTv2.md` §3.4 明訂 `client_encrypt_mean` 與 `client_decrypt_mean` 直接量測 `encrypt_image()` / `decrypt_logits()`（含序列化／拆包，不含 Base64）。

---

## 8. 計劃與實作差異

> 實作過程中若與本規劃出現偏差，請於此處記錄差異原因、影響範圍與彌補方式。

| 項目 | 原訂計劃 | 實際實作 | 差異原因 | 彌補方式／不需彌補理由 |
|---|---|---|---|---|
| 模組拆分 | 僅建 `client_crypto.py` | 另抽 `src/he/codec.py` | B2 與 B3 共用封裝及 Base64 工具 | 避免重複邏輯，介面更清晰 |
| 公鑰匯出 | `make_context_public` | `serialize(save_secret_key=False)` | 避免就地修改原實例私鑰 | 已以測試驗證 `is_private() is False` |

