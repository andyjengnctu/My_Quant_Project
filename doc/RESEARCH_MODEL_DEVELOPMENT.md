# MR-0021／MR-0022 歷史分類更正

2026-12-05 使用者最新明確糾正：正式 MR 是一個獨立 DL 模型。MR-0021 A／B／C 是局部更新機制對照，MR-0022 LightGBM 是局部診斷；兩個誤配號永久歷史占號，但不具正式模型或 C 策略執行資格。原 ID／plan／result／FIT／SHA 全部保留。完整事實與追加更正在 Experiment Registry／唯一 Experiment Log。

本文件不再定義研究入口。`79fb5a0c` 新增的 `apps/research_model_development.py`、`config/research_development.py`、`services/breakout_quality/model_development.py` 僅服務上述局部研究，沒有正式模型 caller，現依 C13 刪除；同樣無正式 caller 的 `fitting_initialization.py`、`binary_tree_training.py` 與 dedicated tests 刪除，撤回三個 canonical training owner 的相應擴充。原始工程 bytes 可在 Git commit 歷史核對；原本機退休文字與全部科學工件未改寫、未移動、未刪除。

正式 DL 仍經原 Research 七項選單、canonical model／architecture registries、FIT／PIT owner、Model Compare 與 Summary 運作。這次沒有新 profile、DL source、C、選單、report version、FIT version、Trading binding 或第三套 producer。原 15 模型及策略 roster 不變。

既有 `outputs/audit/breakout_quality/one_time/` 用來保存與讀取一次性證據。Audit 契約仍為 read-only；歷史 Logistic 局部探針曾明確授權 FIT，不能因儲存路徑稱之 read-only，也不據此增設正式身分類別。此次只讀核驗輸出沿用該證據路徑，並非常駐 executable 或正式 OOS 報表。

MR-0021 只讀 REUSE 原六個 FIT 與 666,879 個機率值。MR-0022 的 isolate-only Windows Python 3.12 安裝已獲本輪授權，但原 sample Gate 失敗時禁止 new FIT；2020 Global Top10 >1R winners=3<10，故本輪依法停止，沒有安裝或訓練，learner 品質保持 NULL。`requirements/research-lightgbm-win-py312.lock` 只保留既有隔離依賴設計，不代表已通過 native 驗收、已安裝或已完成 FIT。

工程測試 PASS 不等於 Model Gate PASS。沒有授權 2021+ FIT、四 Seed、策略 Replay、Optimizer／Oracle 市場研究、Trading 或下一研究；未據 Gate 結果自行做新的正式模型退役決策。
