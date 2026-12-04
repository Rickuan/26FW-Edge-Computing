# B1: TenSEAL 環境驗證與最小 `im2col` + $x^2$ 原型

- **對應分支**：`feat/he-env-smoke`
- **對應藍圖**：`BLUEPRINTv2.md` 第 3.1、3.2、6、8.2 節
- **目標**：在目標執行環境（Python 3.10 + `uv`）完成 `tenseal` 安裝與最小可執行原型，鎖定可覆蓋 5 層乘法深度的 CKKS 參數組。
- **前置依賴**：`pyproject.toml` 與 Python 3.10 環境已於專案根目錄初始化。
- **影響檔案範圍**：
  - `pyproject.toml` / `uv.lock`（已透過 `uv add tenseal` 安裝 `tenseal==0.3.16`）
  - `scripts/prototypes/ckks_5layer_im2col_verify.py`（5 層乘法深度與 `im2col` 原型診斷腳本）
  - `BLUEPRINTv2.md`（同步第 3.2 節 6 層深度與 `fc2` 26×`dot` 封裝細節）

---

## 1. Task 追蹤

> 狀態圖例：`✅` 已完成 ｜ `❌` 失敗／取消 ｜ `⬜` 未開始

| 狀態 | 類別 | 子工項內容 | 完成標準 |
|---|---|---|---|
| ✅ | 🔧 環境 | 驗證 Python 3.10 與 `tenseal` 安裝（`uv`） | 已於 macOS ARM64 成功安裝並匯入 `tenseal==0.3.16` |
| ✅ | ✨ 實作 | 撰寫最小 `im2col` + $x^2$ 深度原型腳本 | 隨機小權重與 `model_poly` 真實權重皆無溢出跑通 |
| ✅ | 🧪 測試 | 驗證逐層 scale 變化與 slot 排列對齊 | 隨機權重 `max\|Δ\|=0.029`，真實權重 3 筆預測全對 |
| ✅ | 📝 文件 | 鎖定 `cfg_8192` 參數並同步藍圖 | 已更新 `BLUEPRINTv2.md` 第 3.2 節與 B2/B3 規劃 |

---

## 2. 技術決策與理由

1. **套件選擇**：優先使用 `tenseal`（內建 `im2col_encoding` 與 `conv2d_im2col`），可大幅降低卷積打包與旋轉實作風險。
2. **預案機制**：依藍圖第 8.2 節，若 Day 1 下午本機無法編譯/安裝 `tenseal`，立即改用 Docker / WSL2 Ubuntu 22.04 + Python 3.10；若仍失敗則於 Day 2 一早切換 `Pyfhel`。
3. **乘法深度計算**：網路含 `conv1`（1）→ `x^2`（1）→ `fc1`（1）→ `x^2`（1）→ `fc2`（1），共 5 次乘法與 5 次 rescale；`coeff_mod_bit_sizes` 需至少 7~8 個質數（含前後 31-bit special primes）。

---

## 3. 接口定義

### 輸入規格
- 模擬影像張量：形狀 `(1, 28, 28)`、`float32`、數值範圍 `[-1.0, 1.0]`。
- 模擬權重（隨機小值，如 `N(0, 0.05)`）：
  - `conv1.weight`: `(4, 1, 7, 7)`, `conv1.bias`: `(4,)`
  - `fc1.weight`: `(64, 256)`, `fc1.bias`: `(64,)`
  - `fc2.weight`: `(26, 64)`, `fc2.bias`: `(26,)`

### CKKS 參數契約（預設 `cfg_8192`）
- `scheme`: `ts.SCHEME_TYPE.CKKS`
- `poly_modulus_degree`: `8192`
- `coeff_mod_bit_sizes`: `[31, 26, 26, 26, 26, 26, 26, 31]`
- `global_scale`: `2**26`
- 必須生成 `galois_keys` 與 `relin_keys`。

### 輸出與驗證指標
- `windows_nb`（預期為 `64`，對應 `(28-7)//3 + 1 = 8`，`8*8 = 64`）。
- 密文解密後之 26 維 logits 與明文計算結果的最大絕對誤差 $\max|\Delta|$。

---

## 4. 實作計劃

1. **環境檢查**：確認 `python --version` 為 3.10.x，透過 `uv` 安裝 `tenseal` 並確認版本與平台（macOS ARM64 / Linux x86_64）相容性。
2. **最小原型腳本（可置於 `scripts/` 或暫存驗證後納入 `tests/`）**：
   - 建立 `cfg_8192` Context 並生成 keys。
   - 使用 `ts.im2col_encoding` 將 `28×28` 輸入依 `kernel_size=(7, 7)`, `stride=(3, 3)` 編碼為 `CKKSVector`。
   - 依序執行同態 `conv2d_im2col` → `square()` → `mm(fc1)` + bias → `square()` → `mm(fc2)` + bias。
   - 確認 `conv2d_im2col` 輸出展平後的 slot 排列與 `fc1` 矩陣乘法的維度對齊方式。
3. **誤差與資源量測**：
   - 比對同一組隨機小權重下，明文 PyTorch 與 TenSEAL 密文推論之 `max|Δ|`。
   - 記錄單次加密、推論、解密耗時與 Context 記憶體佔用，作為後續 B2~B5 基準。

---

## 5. 常見踩坑與防呆對策

1. **Scale 溢位或耗盡**：若 `square()` 後未正確 rescale 或 `coeff_mod_bit_sizes` 長度不足 7 個質數，會在第 4~5 層拋出 `scale out of bounds`；需在原型中逐層印出 `scale` 與剩餘乘法深度。
2. **macOS Apple Silicon 相容性**：若 `uv add tenseal` 找不到預編譯 wheel，應先檢查 Python 是否為 `3.10`（非 3.12+），必要時立即切換至 Docker Ubuntu 22.04。
3. **明文與密文輸出偏差過大**：若 `max|Δ| > 0.1`，優先檢查隨機權重標準差是否過大導致多項式激活放大，以及 `im2col_encoding` 的 `kernel_x`/`kernel_y`/`stride` 是否與 `Conv2d` 完全一致。

---

## 6. 測試計劃

- **Smoke Test 驗收條件**：
  1. 腳本完整執行無 `ValueError: scale out of bounds` 或 `end of modulus switching chain` 例外。
  2. 解密後輸出長度為 `26`，且與明文參考值之 `max|Δ| < 0.05`（隨機小權重下）。
  3. 記錄 `galois_keys` + `relin_keys` 生成時間與 public context 序列化大小，供 C 線評估 HTTP payload 上限。
- **執行指令規範**：變更程式碼後須於終端機實際執行原型腳本並截錄輸出確認通過。
- **歸檔條件**：Day 1 鎖定參數並完成本檔所有 checklist 後，依 `AGENTS.md` 更名為 `plans/.done.B1-he-env-smoke.md`。

---

## 7. 待確認部分

- [x] **全組環境同步**：`pyproject.toml` 與 `.python-version`（3.10）已初始化；僅剩確認 macOS Apple Silicon 上 `tenseal` wheel 安裝與版本。
- [x] **參數微調權限**：已實測確認 `cfg_8192` 8 primes（`[31, 26, ..., 31]`）為最小可行深度，並於 `BLUEPRINTv2.md` 第 3.2 節鎖定。
- [x] **卷積輸出 slot 排列**：確認 `conv2d_im2col` 逐 channel 計算後以 `pack_vectors` 合併，可直接對齊 `fc1.weight` 展平順序。

---

## 8. 計劃與實作差異

> 實作過程中若與本規劃出現偏差，請於此處記錄差異原因、影響範圍與彌補方式。

| 項目 | 原訂計劃 | 實際實作 | 差異原因 | 彌補方式／不需彌補理由 |
|---|---|---|---|---|
| `conv1` 與總深度 | 單次 `conv2d_im2col`（5 層） | 4 個 channel 各自 `conv2d_im2col` + `pack_vectors`（6 層） | TenSEAL `conv2d_im2col` 僅支援 2D 單核 | 維持 8 primes（支援 6 層）即可穩定運作 |
| `fc2` 運算方式 | `x.mm(fc2.T)` | 26 次 `x.dot(row)` + length-prefixed 打包 | `fc1.mm` 輸出未複製 slots，二次 `mm` 造成 `4.7~12.3` 誤差 | 改用 26×`dot` 降至 `0.56~0.80`（downlink ~1.75 MB） |

