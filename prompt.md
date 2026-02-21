# Credit Card Default Risk Control（Agentic AI 專案）

## A. 專案目標與資料定義

1. **預測目標（Y）**
- 欄位：`default.payment.next.month`（1=下月違約，0=未違約）。 ([archive.ics.uci.edu][1])
- 資料觀測窗：2005/04–2005/09 的歷史行為資料，用來預測「下一個月」是否違約（資料集原始定義如此）。 ([archive.ics.uci.edu][1])

2. **PAY_* 月份對應（必須寫入文件並用 profiling 驗證）**
- `PAY_0`=2005/09、`PAY_2`=2005/08、…、`PAY_6`=2005/04（若你的 CSV 欄位命名與 UCI X6–X11 對應一致）。 ([archive.ics.uci.edu][1])
- repayment status 的官方量尺：`-1=pay duly；1~9=逾期月數（9=九個月以上）`。 ([archive.ics.uci.edu][1])
- **兼容規則**：若資料實際出現 `PAY in {0, -2}`（常見於整理版），必須先輸出頻率表與其對應的 `BILL_AMT`/`PAY_AMT` 分布，並在文件註明這是資料版本差異；必要時將其標為 `undocumented_state`，不要硬套語意。 ([archive.ics.uci.edu][1])

---

## B. 環境與專案結構（必須可重跑）

0. **啟用既有 Miniforge/Conda 環境（已存在，不要重建）**
- 你已經有環境：`financial-risk-control`
- 進入專案根目錄後直接啟用：
  - `conda activate financial-risk-control`
- 需提供可重現安裝方式（**更新/安裝依賴即可，不得要求重建環境**）：
  - `environment.yml`（優先）或 `requirements.txt`
  - README 需提供「更新依賴」指令（例：`conda env update -n financial-risk-control -f environment.yml` 或 `pip install -r requirements.txt`）
- Conda/環境管理指令可參考官方用法（但以專案檔案為準）。 ([Conda Documentation][2])

1. **API Key**
- `OPENAI_API_KEY` 存放於 `.env`，程式使用 `python-dotenv` 讀取。

2. **建議資料夾結構（可調整但需一致）**
- `datasets/credit-card/`（輸入資料：`Credit_Card_train.csv`, `Credit_Card_test.csv`）
- `src/`（pipeline、訓練、推論、報告）
- `configs/config.yaml`（所有可調參數）
- `artifacts/`（模型、前處理、校準器、特徵清單、訓練統計量）
- `predictions/`（推論結果 csv）
- `reports/flagged/`（個案 docx）
- `reports/figures/`（報告圖表 png）
- `reports/reasons/`（reason codes 結構化輸出）
- `knowledge-base/risk-control/credit-card.md`（完整文件規範）
- `README.md`

---

## C. Agentic AI 實作方式（參考 week5/day5.ipynb 的精神）

> 核心原則：LLM 用來「規劃、產生程式碼、產生結構化解釋文字草稿、整理文件」，**所有切分/特徵/訓練/評估/SHAP/決策都必須由程式計算驗證**，不可只靠 LLM 文字描述。

- LLM：`gpt-4.1-nano` ([OpenAI Developers][3])
- Embedding：`text-embedding-3-large`，用來做 knowledge base 索引/檢索（RAG）。 ([OpenAI Developers][4])
- 參考做法：使用 `.env`、Pydantic schema、Chroma（或等價 vector store）持久化索引、LLM 協助 chunking/重寫的模式（但本專案 chunking 主要針對文件與規範，不是用來決定資料切分）。 ([GitHub][5])

### C1) LLM 輔助 Chunking（必做）

- **目標**：將 `knowledge-base/risk-control/credit-card.md` 切分成語意連貫的 chunk，而非僅用固定長度切分。
- **實作要求**：
  1. 先用 LLM（`gpt-4.1-nano`）分析文件結構（章節、段落、列表、表格），識別語意邊界。
  2. 對每個候選 chunk，用 LLM 判斷是否為「完整語意單元」（例如：一個完整定義、一組相關公式、一段完整說明）。
  3. 若 chunk 跨章節或語意不完整，LLM 需重寫/補全上下文，確保每個 chunk 可獨立理解。
  4. 輸出：每個 chunk 需包含：
     - `chunk_id`（例如 `chunk_0`）
     - `original_text`（原始文字）
     - `refined_text`（LLM 重寫/補全後的版本，若無需重寫則與 original 相同）
     - `metadata`（章節標題、關鍵字、相關欄位名稱）
  5. 將 `refined_text` 送入 embedding（`text-embedding-3-large`）並存入 Chroma。
- **配置參數**（`config.yaml`）：
  - `agentic.chunking.enabled: true|false`（預設 true）
  - `agentic.chunking.llm_model`（預設 `gpt-4.1-nano`）
  - `agentic.chunking.max_chunk_size`（預設 1000 tokens，作為 LLM 判斷上限）
  - `agentic.chunking.overlap_tokens`（預設 150，用於語意邊界重疊）
  - `agentic.chunking.refine_prompt`（可選，自訂 LLM prompt 模板）
- **驗證要求**：
  - 每個 chunk 的 `refined_text` 必須保留原始技術細節（數值、公式、欄位名稱）不可改動。
  - 重寫僅限於：補上下文、調整語序、統一術語，不得新增或刪除技術事實。
- **輸出格式**：
  - 將 chunk metadata 保存到 `artifacts/chunk_metadata.json`，格式：
    ```json
    {
      "chunks": [
        {
          "chunk_id": "chunk_0",
          "original_text": "...",
          "refined_text": "...",
          "metadata": {
            "section": "A. 專案目標",
            "keywords": ["default", "payment", "違約"],
            "related_fields": ["default.payment.next.month"]
          }
        }
      ]
    }
    ```

### C2) LLM 生成 Word 報告文字內容（必做）

- **目標**：用 LLM 生成報告各章節的敘述文字，而非僅用固定模板填空。
- **實作要求**：
  1. **輸入資料結構化**：將個案資料、SHAP 結果、reason codes、圖表路徑組合成結構化 JSON，作為 LLM 輸入。
  2. **Prompt 設計**：
     - 必須包含：個案數值（PD/EL/EAD/LGD）、reason codes（含 evidence/percentile/shap_value）、圖表描述、決策門檻、模型版本。
     - 必須明確要求：**數值不可改動、理由必須對應實際 SHAP 貢獻、不得虛構原因、符合合規要求（ECOA/Reg B）**。
  3. **章節生成**：
     - 每個章節（1-7）由 LLM 獨立生成一段或多段文字。
     - 生成後需驗證：數值正確性、reason codes 與 SHAP 一致性、無虛構內容。
  4. **輸出格式**：
     - LLM 輸出 Markdown 格式文字。
     - 程式將 Markdown 轉為 docx（保留標題、段落、列表、強調）。
     - 圖表由程式插入（LLM 僅生成圖表說明文字）。
  5. **錯誤處理**：
     - 若 LLM 輸出包含不正確數值或虛構原因，程式需回退到「規則式模板」並記錄警告。
     - 所有 LLM 生成的文字需保存到 `reports/reasons/{case_id}_llm_text.json` 以供稽核。
- **配置參數**（`config.yaml`）：
  - `agentic.reporting.enabled: true|false`（預設 true）
  - `agentic.reporting.llm_model`（預設 `gpt-4.1-nano`）
  - `agentic.reporting.temperature`（預設 0.3，降低隨機性）
  - `agentic.reporting.max_tokens_per_section`（預設 500）
  - `agentic.reporting.fallback_to_template: true|false`（預設 true，LLM 失敗時回退）
  - `agentic.reporting.prompt_template_path`（可選，自訂 prompt 模板檔案）
- **合規約束**：
  - LLM 生成的「主要違約原因」必須與 `reports/reasons/{case_id}.json` 中的 reason codes 完全對應。
  - 不得生成超過 `top_k_reasons` 條數的原因。
  - 每條原因的「evidence」必須引用實際欄位值與 percentile，不可用模糊描述。

---

## D. Pipeline 規格（deterministic + 可驗收）

### D1) 資料讀取與 Profiling（必做）
- 讀取 `datasets/credit-card/Credit_Card_train.csv`
- 輸出 `artifacts/data_profile.json`，至少包含：
  - 欄位型態、缺失率、基本統計（min/max/mean/quantile）、類別欄位 unique 值、疑似異常值清單
  - `PAY_*` 的值域分布（特別標記是否出現 -2/0）
- 若存在 `ID`（或類似主鍵欄位），**只能當主鍵不可進模型**；若無 ID，建立 `case_id`（row index）。

### D2) 資料切分（必做、可重現）
- 將 `Credit_Card_train.csv` 切成 `train/valid/test = 80/10/10`
- 必須 `stratify` by `default.payment.next.month`
- 固定 `random_state` 由 `config.yaml` 控制
- 產出 `artifacts/splits.csv`（每筆資料：case_id + split 標籤），以利稽核重現
- **嚴禁**任何方式讓 test 參與訓練/特徵 fit/調參

### D3) 特徵工程（必做）
1) 原始欄位（可直接用）
- `PAY_0 ~ PAY_6`
- `BILL_AMT1 ~ BILL_AMT6`
- `PAY_AMT1 ~ PAY_AMT6`
- `LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE`

2) 衍生特徵（必做，全部由現有欄位計算）
- `util_1 = max(BILL_AMT1, 0) / max(LIMIT_BAL, 1)`
- `pay_ratio_1 = PAY_AMT1 / max(BILL_AMT1, 1)`（若 BILL_AMT1 <= 0，另加 indicator：`bill_amt1_nonpos=1`）
- `delin_cnt = sum( 1(PAY_k >= 1) )`，k ∈ {0,2,3,4,5,6}
- `delin_max = max(PAY_0, PAY_2, …, PAY_6)`（若出現 undocumented_state，要先定義如何納入 max：可用原值或轉為 NA 再用 nanmax，規則寫入文件）

3) 類別欄位處理（必寫規則）
- `SEX/EDUCATION/MARRIAGE` 視為類別：
  - 若採 one-hot：需保存 encoder 到 `artifacts/preprocess.pkl`
  - 若採 XGBoost 原生類別：需明確版本/參數與做法（並驗收可重跑）

4) **嚴格避免資料洩漏**
- 任何需要 fit 的統計（scaler、分位數、箱型圖分布基準、percentile 基準）**只可用 train fit**；valid/test 只能 transform。

### D4) 模型訓練（主模型 XGBoost，baseline 可選）
1) **主模型：XGBoost（二元分類）**
- Objective：`binary:logistic`（輸出為機率分數，用作 PD） ([xgboost.readthedocs.io][6])
- 需支援 class imbalance（例如 `scale_pos_weight`）並放入 `config.yaml`
- 訓練需使用 valid 做 early stopping（若啟用）
- 產出：
  - `artifacts/model.xgb`
  - `artifacts/feature_list.json`

2) **Baseline（可選）：Logistic Regression**
- 只用作對照，不做 scorecard 也可
- 若做 scorecard，需額外在文件中規範 PDO/BaseScore/BaseOdds（可選功能，不影響主交付）

### D5) 機率校準（建議預設啟用，至少必須支援）
> 因為你要用 PD 做 threshold/EL 決策，必須支援校準選項。

- `calibration: none | sigmoid | isotonic`（由 config 控制）
- 使用 `valid` 作為校準資料（與訓練資料分離） ([scikit-learn.org][7])
- 指標至少包含：Brier score + calibration curve 圖。 ([scikit-learn.org][8])
- 產出：`artifacts/calibrator.pkl`（若啟用）

### D6) 評估與驗收輸出（必做）
- 在 `valid` 與 `test`（切分得到的那份 test）輸出：
  - ROC-AUC、PR-AUC、KS、F1/Precision/Recall（依決策模式與門檻）
  - Confusion Matrix（threshold 模式）
  - Brier score（若有校準或 decision 依賴 PD） ([scikit-learn.org][8])
- 產出：
  - `artifacts/metrics.json`
  - `reports/figures/roc_or_pr.png`（至少一張 summary 圖；ROC/PR/Calibration 可分開存圖）

---

## E. 決策層（使用者可選，必須同一套介面）

### E1) Decision Mode（config 可選）
- `decision_mode: threshold | expected_loss`

### E2) Mode 1：Threshold
- 規則：`PD >= pd_threshold` → `decision=1(HighRisk)` 否則 `decision=0(LowRisk)`
- `pd_threshold` 由 `config.yaml` 控制
- 需提供 helper：在 valid 上可搜尋最佳門檻（例如最大 F1、或 KS 最大），但最終採用哪個門檻必須寫入 run metadata。

### E3) Mode 2：Expected Loss（EL）
- `EL = PD * LGD * EAD`
- 必須在 config 提供：
  - `lgd`（預設值必填，例如 0.9）
  - `ead_mode: bill_amt1 | limit_bal | limit_bal_times_util`
  - `el_threshold`（預設值必填）
- 規則：`EL >= el_threshold` → `decision=1(HighRisk)` 否則 LowRisk

### E4) Risk Band（必做）
- 依 `PD` 或 `EL` 切成 A/B/C/D 或 Low/Med/High（由 config 提供分段），並輸出 `risk_band`

### E5) 推論輸出欄位（必做）
對每筆推論（valid/test/最終外部 test）至少輸出：
- `case_id`（或原始 ID）
- `PD`
- `decision_mode`
- `decision`
- `risk_band`
- 若 EL：`EAD, LGD, EL`

---

## F. 解釋層（SHAP + Reason Codes，必須可驗證）

1) **SHAP（必做）**
- 需產出：
  - global importance（全體 top features）
  - local explanation（每個被判 HighRisk 的個案）
- Waterfall 圖用於單一個案，說明如何從 base value 推到個案輸出。 ([SHAP][9])

2) **Reason Codes（必須結構化保存，再渲染成報告）**
- 對每個 HighRisk 個案產出 Top 3–5 reasons（可由 config 控制最大條數）
- 每個 reason 必須包含且可回溯：
  - `reason_code`（固定字典/枚舉）
  - `title`（一句話）
  - `evidence`（欄位值 + 1–6 月趨勢）
  - `percentile`（相對於 train 分布，必須由程式計算）
  - `shap_value`（該特徵/群組的局部貢獻）
- 先輸出 `reports/reasons/{case_id}.json`（或合併成一個 jsonl），**再**把它渲染進 docx

3) **合規式約束（避免「胡寫理由」）**
- 若報告用於不利決策（降額/拒絕/人工覆核），理由必須「準確描述實際被考慮/被評分的因素」，且一般不宜超過四個 principal reasons。 ([Consumer Financial Protection Bureau][10])

---

## G. Word 報告（docx）規格（必做）

### G1) 產生範圍（避免爆量，必做）
- 只對 `decision=HighRisk` 產報告
- 並提供 `max_reports`（預設必填，例如 50）：只輸出 PD/EL 最高的 Top N 報告
- 其他 HighRisk 仍需輸出清單：`reports/flagged_list.csv`

### G2) 每份報告必備章節（LLM 生成文字內容，但結構固定）

> **重要**：以下各章節的文字敘述由 LLM 生成，但章節結構、數值、reason codes、圖表插入由程式控制。

1. **個案摘要（1頁內）**
   - LLM 輸入：`case_id`, `PD`, `EL`, `EAD`, `LGD`, `decision_mode`, `risk_band`
   - LLM 任務：生成一段 3-5 句的摘要，說明個案風險等級與關鍵數值。
   - 驗證：數值必須與輸入完全一致，不得四捨五入或改動。

2. **模型輸出與決策依據**
   - LLM 輸入：模型類型、校準方式、決策門檻、資料期間、模型版本（run metadata）
   - LLM 任務：解釋決策邏輯（threshold 或 EL 模式），說明門檻設定理由。
   - 驗證：門檻數值必須正確。

3. **主要違約原因（Reason Codes Top 3–5）**
   - LLM 輸入：`reports/reasons/{case_id}.json` 的完整內容（含 reason_code, title, evidence, percentile, shap_value）
   - LLM 任務：將每條 reason code 轉寫成 2-3 句的業務語言，說明「為什麼這個因素導致高風險」。
   - **嚴格約束**：
     - 每條原因必須對應一個實際的 reason_code，不得新增或刪除。
     - evidence 中的數值與 percentile 必須準確引用。
     - 不得使用「可能」「或許」等不確定詞，必須基於實際數值與 SHAP 貢獻。
   - 驗證：生成後需檢查 reason_code 對應關係、數值正確性。

4. **行為趨勢分析**
   - LLM 輸入：圖表路徑列表（7 張圖）、圖表簡要描述（由程式生成 metadata）
   - LLM 任務：為每張圖生成 1-2 句說明文字，解釋圖表顯示的趨勢與風險訊號。
   - 驗證：圖表路徑必須正確，說明不得與圖表內容矛盾。

5. **（可選）損失觀點（EL）**
   - LLM 輸入：`EL`, `EAD`, `LGD`, `PD`
   - LLM 任務：若 `decision_mode=expected_loss`，生成一段說明預期損失的業務意義。
   - 驗證：EL 計算公式與數值必須正確。

6. **建議處置與後續監控**
   - LLM 輸入：`risk_band`, `top_k_reasons`（前 3 條的 reason_code）
   - LLM 任務：生成具體的處置建議（例如：人工覆核、降額、加強監控）與觸發條件。
   - 約束：建議必須基於實際風險等級與原因，不得過度建議或建議與風險不符的處置。

7. **侷限與注意事項**
   - LLM 輸入：模型類型、校準方式、資料期間
   - LLM 任務：生成標準化的侷限說明（機率非必然、解釋非因果、適用範圍）。
   - 驗證：不得新增技術上不存在的侷限。

### G3) 報告必備 7 張圖（每張圖都要指定來源欄位）
1. `PAY_6→PAY_0` 逾期狀態時間軸（line/step）
2. `BILL_AMT1~6` vs `PAY_AMT1~6`（雙折線或柱線）
3. 使用率趨勢（`BILL_AMTt/LIMIT_BAL`）
4. 繳款比趨勢（`PAY_AMTt/max(BILL_AMTt,1)`）
5. SHAP Top10 bar（global 或 local 皆可，但報告內要有 local top reasons）
6. SHAP waterfall（單一個案必須）
7. 與同客群比較（boxplot 或 percentile line，基準分布用 train fit）

> 圖表先存成 `reports/figures/{case_id}_*.png`，再插入 docx。圖表說明文字由 LLM 生成（見 G2.4）。

### G4) LLM 生成流程與驗證

1. **輸入準備**：
   - 程式將個案資料、reason codes、圖表 metadata 組合成 JSON。
   - JSON 格式範例：
   ```json
   {
     "case_id": "12345",
     "pd": 0.4523,
     "el": 28500.5,
     "ead": 50000,
     "lgd": 0.9,
     "decision_mode": "expected_loss",
     "risk_band": "D",
     "reasons": [
       {
         "reason_code": "RC_UTIL_HIGH",
         "title": "Credit utilization rate is high",
         "evidence": {
           "feature": "util_1",
           "value": 0.95,
           "percentile": 0.98,
           "pay_trend_pay6_to_pay0": [-1, -1, 2, 2, 3, 3],
           "bill_amt_trend_1_to_6": [47500, 48000, 49000, 50000, 51000, 52000],
           "pay_amt_trend_1_to_6": [1000, 1200, 1500, 2000, 2500, 3000]
         },
         "percentile": 0.98,
         "shap_value": 0.1234
       }
     ],
     "figures": [
       {"key": "pay_timeline", "path": "reports/figures/12345_pay_timeline.png", "description": "Delinquency status over 6 months"}
     ],
     "model_info": {
       "type": "xgboost",
       "calibration": "sigmoid",
       "threshold": 25000,
       "data_period": "2005/04-2005/09"
     }
   }
   ```

2. **LLM 呼叫**：
   - 對每個章節（1-7）分別呼叫 LLM，傳入對應的輸入資料與 prompt 模板。
   - Prompt 模板必須明確要求：
     - 數值不可改動
     - reason codes 必須對應
     - 不得虛構原因或證據
     - 符合合規要求（ECOA/Reg B）

3. **輸出驗證**：
   - 檢查生成文字中的數值是否與輸入一致。
   - 檢查 reason codes 是否全部對應。
   - 檢查是否有虛構內容。
   - 若驗證失敗，回退到規則式模板並記錄警告。

4. **保存與插入**：
   - 將 LLM 生成的 Markdown 文字轉為 docx 格式。
   - 插入圖表（由程式控制位置）。
   - 保存原始 LLM 輸出到 `reports/reasons/{case_id}_llm_text.json`。

### G5) 報告輸出路徑
- `reports/flagged/{case_id}.docx`
- `reports/reasons/{case_id}_llm_text.json`（LLM 原始輸出，供稽核）

---

## H. 最終外部測試（必做）
- 使用 `datasets/credit-card/Credit_Card_test.csv` 做推論（此檔不含 label 也可）
- 產出 `predictions/test_predictions.csv`（欄位規格同上 + reason_code_id/summary）
- 若可取得 label（你自行補或資料內含），則也輸出 metrics（可選）

---

## I. 文件交付（必做）

1) `knowledge-base/risk-control/credit-card.md` 必須包含：
- 資料定義與欄位字典（含 PAY 月份對應與值域兼容策略） ([archive.ics.uci.edu][1])
- Splitting 規格（deterministic + splits.csv）
- 特徵工程公式與 edge cases（負值、分母為 0、unknown 類別）
- 模型（XGBoost + 可選 Logistic baseline）與參數
- 校準（可選項、何時必須用、Brier/curve） ([scikit-learn.org][7])
- 決策（threshold / EL）與 config 參數表
- SHAP 與 reason codes 的 JSON schema、生成規則、圖表清單 ([SHAP][9])
- 報告格式規範（章節、圖表、max_reports、路徑）
- **LLM chunking 規格**（如何用 LLM 切分文件、重寫規則、metadata 格式）
- **LLM 報告生成規格**（輸入 JSON schema、prompt 模板、驗證規則、回退機制）

2) `README.md` 必須包含：
- 啟用環境指令：`conda activate financial-risk-control`
- 設定 `.env`（OPENAI_API_KEY）
- 如何更新依賴（environment.yml 或 requirements.txt）
- 如何訓練/評估/推論/產報告（提供 CLI 範例）
- 如何調整 `configs/config.yaml`（列出所有參數）

---

## J. Config（必做：集中管理所有可調參數）

在 `configs/config.yaml` 至少提供以下（你可加更多，但不得散落在程式碼）：

### J1) 基礎參數
- `random_state`
- `split: {train:0.8, valid:0.1, test:0.1}`
- `target_column`, `id_column`

### J2) 模型參數
- `model: {type:xgboost, params:{...}, early_stopping_rounds:..., scale_pos_weight:...}`
- `calibration: none|sigmoid|isotonic`

### J3) 決策參數
- `decision_mode: threshold|expected_loss`
- `pd_threshold`
- `lgd`
- `ead_mode`
- `el_threshold`
- `risk_bands`（PD/EL 分段）

### J4) 報告參數
- `max_reports`
- `top_k_reasons`
- `reason_code_map`（特徵到 reason_code 的對應）

### J5) Agentic AI 參數（新增）

#### J5.1) LLM Chunking
```yaml
agentic:
  chunking:
    enabled: true
    llm_model: gpt-4.1-nano
    max_chunk_size: 1000  # tokens
    overlap_tokens: 150
    refine_prompt: |-
      你是一個文件分析專家。請分析以下文字片段，判斷它是否為完整的語意單元。
      如果是，請直接返回原始文字。
      如果不是，請補全上下文或調整語序，使其成為完整可理解的單元。
      要求：
      1. 不得改動任何技術細節（數值、公式、欄位名稱）
      2. 僅可補上下文、調整語序、統一術語
      3. 輸出必須是完整、可獨立理解的段落
      
      原始文字：
      {original_text}
```

#### J5.2) LLM 報告生成
```yaml
agentic:
  reporting:
    enabled: true
    llm_model: gpt-4.1-nano
    temperature: 0.3
    max_tokens_per_section: 500
    fallback_to_template: true
    prompt_template_path: null  # 可選，自訂 prompt 模板檔案路徑
```

#### J5.3) RAG/Embedding（既有）
```yaml
agentic:
  embedding_model: text-embedding-3-large
  chroma_path: artifacts/chroma
  collection_name: credit_card_risk_kb
```

### J6) 輸出路徑
- `output_paths`（artifacts/predictions/reports）

---

## K. 驗收清單（跑完必須存在的檔案）
- `artifacts/data_profile.json`
- `artifacts/splits.csv`
- `artifacts/model.xgb`
- `artifacts/preprocess.pkl`（含 encoder/feature pipeline）
- `artifacts/metrics.json`
- `artifacts/chunk_metadata.json`（LLM chunking 的 metadata）
- `predictions/test_predictions.csv`
- `reports/flagged_list.csv`
- `reports/flagged/*.docx`（數量 ≤ max_reports，**文字內容由 LLM 生成**）
- `reports/reasons/{case_id}_llm_text.json`（LLM 原始輸出，供稽核）
- `knowledge-base/risk-control/credit-card.md`（含 LLM chunking 與報告生成規格）
- `README.md`

---

### 參考依據（供 Agent 寫文件時引用）
- UCI dataset 定義（月份對應、repayment status 量尺）。 ([archive.ics.uci.edu][1])
- OpenAI：`gpt-4.1-nano`、`text-embedding-3-large` 模型文件。 ([OpenAI Developers][3])
- scikit-learn：校準（sigmoid/isotonic）與 Brier score、calibration example。 ([scikit-learn.org][7])
- SHAP：waterfall plot 說明（單筆預測解釋）。 ([SHAP][9])
- ECOA / Reg B：不利決策原因需「準確反映實際考量因素」、且通常不超過四個 principal reasons；並強調 reasons 必須與實際考量/評分因素一致。 ([Consumer Financial Protection Bureau][10])
- 參考 notebook：Pydantic schema + `.env` + Chroma + embeddings 的 agentic/RAG 寫法。 ([GitHub][5])

[1]: https://archive.ics.uci.edu/ml/datasets/default%2Bof%2Bcredit%2Bcard%2Bclients "Default of Credit Card Clients"
[2]: https://docs.conda.io/projects/conda/en/latest/user-guide/getting-started.html "Getting started with conda"
[3]: https://developers.openai.com/api/docs/models/gpt-4.1-nano "GPT-4.1 nano Model | OpenAI API"
[4]: https://developers.openai.com/api/docs/models/text-embedding-3-large "text-embedding-3-large Model | OpenAI API"
[5]: https://raw.githubusercontent.com/chioujryu/llm_engineering_unofficial/main/week5/day5.ipynb "week5/day5.ipynb"
[6]: https://xgboost.readthedocs.io/en/stable/parameter.html "XGBoost Parameters"
[7]: https://scikit-learn.org/stable/modules/calibration.html "Probability calibration"
[8]: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html "brier_score_loss"
[9]: https://shap.readthedocs.io/en/latest/example_notebooks/api_examples/plots/waterfall.html "SHAP waterfall plot"
[10]: https://www.consumerfinance.gov/rules-policy/regulations/1002/9 "12 CFR 1002.9 Notifications"