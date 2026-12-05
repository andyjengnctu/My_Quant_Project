# 正式 MR 研究開發與歷史工件接續

本入口是工程開發能力，依 2026-12-05 使用者授權修復。MR-0021／MR-0022 永久身分、原科學 Gate、frozen plan 與全部原工件不改；沒有新 FIT／推論／研究重跑、2021+、四 Seed、Replay、Optimizer、Oracle 或 Trading 授權。

## 操作與目前可用範圍

在 Windows 專案根目錄執行 `python apps/research_model_development.py --research-id MR-0021` 或 `--research-id MR-0022`。這是研究**工程開發檢查**入口，不替換 Research 的既有七項工作選單；沒有可意外啟動 FIT 的 CLI 開關。

入口從 `config/research_development.py` 解析 frozen plan／result 的原位置與 SHA，逐單元核對 manifest 身分、checkpoint／score SHA。MR-0022 同時核對原 MR-0021 六個對照，缺件／雜湊或身分衝突回報 BLOCKED，保留原件。缺依賴與科學品質分開列示；工程 inspection PASS 不代表 Model Gate PASS，也不是 canonical FIT publication／native learner acceptance。

`outputs/` 仍是本機 ignored evidence，不能宣稱 ChatGPT 可從 GitHub 讀取。GitHub 直接持有本入口、共用能力、宣告式 binding、測試、此操作文件及 Registry／Log 更正。交接另提供本機實測內容與版本。

## 單一 owner 與 C13

- MR 身分永久保留；研究是否繼續／採納、runtime 是否採用、工程資產是否需要退役是四個分開的決定。BLOCKED 或「完成本輪後回報」不構成使用者放棄研究的決定。
- 舊專屬 scripts 已轉成 `.py.txt`，維持不可執行歷史證據，不搬回正式 runtime，也不更動原 retirement receipt。
- 仍需要的能力收斂至共用 owner，符合 C13「被現役模型或正式流程使用的共通 capability 應保留並收斂成唯一實作」。本開發入口直接消費這些能力；不建立多個 MR-specific trainer，不修改 PROJECT_SETTINGS。
- canonical trainer 仍是 `train_continuous_ranker.py`，公開邊界是 `ranker_training.py` 與 `continuous_ranker_pipeline.py`；原 data、phase supervision、Teacher、fitting identity 與 checkpoint store owner 保持唯一。新初始化不可假冒原 default FitKey：發布 checkpoint 前必須把 source-state SHA／trainable modules／fresh-optimizer 語意綁入 fold contract。
- MR-0021 採納／長期生命週期、MR-0022 安裝／正式 FIT／長期生命週期仍待使用者獨立決定。本次工程授權足以保留和維護共用 capability，不能推導科學 compute 授權。

## 原 bytes 與新能力的逐檔映射

以下原件均位於各研究目錄的 `retired_implementation/`；本輪沒有重寫它們。SHA 是實際原件 SHA，不是新程式 SHA。

| 原件 | 原件 SHA256 | 本輪處理與能力 owner |
|---|---|---|
| MR-0021 `research_common.py.txt` | `767422198cb080361debb8d52f436d901332d74da067b6d8aa3cfa5f74f13c3b` | 新建 `fitting_initialization.py`：顯式初始化／trainable-module／BN 與其他 frozen buffers 不變；移除原 runner 的全域 trainer monkeypatch 模式 |
| MR-0021 `run_models.py.txt` | `9f9f2ac799468b5d1abd986465a7d8e4b09a2c18a109e26844ce54c3c66d8149` | 原六單元與 parent lineage 唯讀保留；`model_development.resolve_fitting_initialization` 依宣告規則解析 selection base 與 final previous-parent，canonical API 接受顯式初始化；沒有啟動新的六次排程 |
| MR-0021 `preflight.py.txt` | `10d94eec806aa27e331fe0ae6bcbba86d50fa622384d9c60f50d9fb3d38f87dc` | 原件保留；新 development inspection 與本輪本機 forensic receipts 分別核對 bytes、canonical data／Teacher／fold／score 證據，不重新推論 |
| MR-0021 `evaluate_models.py.txt` | `935af76704f10eb96ad55835e631f42d97649615ed32e32b68fef85e8afcc90c` | 原 evaluator 與已發布結果保留，未重跑／另造常駐模型專屬報表 |
| MR-0021 `build_report.py.txt` | `94ea9bf3ead9a20bec597dc8fabb8e9671359632f395adad2bc38e48e023dd2c` | 原中文報告及 report builder 文字保留；本輪不更動 SOP 或報表版本 |
| MR-0021 舊 NULL 修正前 evaluator 文字 | `ca04c24b0b1306de8d9d420acfecfcd80ef48f90ecf09948f5917b1ddd0befa0` | 保留歷史修正前證據，不作 current evaluator |
| MR-0022 `freeze_and_check.py.txt` | `ea7fc12506589eaed7f525248d972792fecd04ff6493c369d225f774fdd1883a` | 原件只有 freeze／preflight，沒有 LightGBM learner。`binary_tree_training.py` 是本輪新建、尚未以 native LightGBM 驗收的共用 learner capability，不冒稱還原原來不存在於可查證紀錄中的 fit 程式 |

新程式是**能力重建與正式化**，不是逐 bytes 還原的原研究 runner，也沒有已重現六 FIT 的宣稱。新初始化對原 C arm 保持 frozen encoder／BN、只更新 classifier 與 fresh Adam；測試使用小型 synthetic tensors。原六次 checkpoint／scores／科學數字的有效性依原來源與本輪唯讀證據判定，不依新測試追認。

## 最小可持續訓練能力

`FittingInitialization` 由 canonical trainer 建模後、建立 Adam 前套用；預設未提供初始化的呼叫與 payload 不變。selection 與 final 都走原採樣、loss、early stopping 與 epoch-selection owner。`resolve_fitting_initialization` 每年 selection 使用同一 frozen base，final 首年使用 base、後續使用本臂前一年度 final；A 維持原隨機初始化。不得以包含 validation 年份的前一 final 作 selection 初始化。

`ranker_training.fit_binary_tree` 是尚未發布的單一 annual-fold library capability：只支援 canonical natural NetPnL-positive target；重用 `build_phase_supervision`，保留 NULL／maturity／forced-exit exclusion；原 sequence 依 C order 攤平。逐一完成 frozen capacity grid，以 canonical categorical metric owner 的 CE→Brier→candidate_id 選擇；validation bins 引用 inner-train，final 重建完整合法 FIT bins，以選定 iteration 重新完整 fit，沒有 final early stopping。預設 `authorized=False`，先於任何 fitting 拒絕；程式不建立 Teacher、不寫科學工件、不發布到 canonical FIT cache。

此 library seam 尚未取代完整 MR-0022 執行器。完整兩年度 orchestration、跨年度累積 compute-budget receipt、隔離 learner process 的 I/O 與 native checkpoint publication 驗收，須在安裝／正式 FIT 的獨立授權後接續，不能把單年度 synthetic backend 測試宣稱完整研究 READY。現行服務不自動 BUILD／RESCORE 任何原工件。

## LightGBM 獨立依賴方案（待獨立授權，尚未執行）

本機 Python 3.14.3 與 3.12.10 均缺 LightGBM；3.12 的 `venv` 可用。未安裝套件、未改任何現有 Python，也未建立新環境。`requirements/research-lightgbm-win-py312.lock` 依 2026-12-05 PyPI 官方 metadata 固定 Windows AMD64 learner-only wheel 的版本與 SHA：LightGBM 4.7.0、narwhals 2.30.0、NumPy 2.5.5、SciPy 1.18.1；沒有 extras 或 torch，這不是整個既有專案的替代環境。

待另行授權後，在 `outputs/research/breakout_quality/development_environments/` 建立獨立 Python 3.12 venv（不含 system-site-packages），用該 venv 的 Python 安裝上述 lock，要求 `--require-hashes --only-binary=:all:`。canonical host 僅負責原 data／Teacher／phase preparation；隔離 learner process 只能接收已驗證且不含 OOS 的 features／labels／frozen parameters，回傳模型 bytes 與 fitting receipt。host／worker 交接與 native smoke 尚待實作驗收；不直接讓隔離環境反序列化含 torch 的原 bundle。版本鎖定是可審查設計，沒有安裝成功或模型有效性宣稱。

官方來源：[套件 metadata](https://pypi.org/pypi/lightgbm/4.7.0/json)、[train API](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.train.html)、[early stopping](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.early_stopping.html)。安裝與使用仍須保留各 wheel／native binary 實際 SHA、環境指紋及原凍結契約，不更換 learner、不改容量搜尋與 Gate。

## 驗證與交付

新增 capability cases 納入既有 research lifecycle synthetic group；驗初始張量相等、fresh Adam、frozen gradient／BN／buffers、來源 lineage、初始化 fitting-contract 綁定、default API payload、maturity／NULL、全 grid／tie-break／final-only bins、預算中斷與唯讀 hash conflict。LightGBM 使用可觀察的 synthetic backend，native package 驗收狀態必須另列。

私人 `doc/ToDo.md`／`doc/CMD.md` 從預設 stage 與 package inventory 排除；若私人筆記已 staged，正式交付在任何 stage／commit 前停止並保留 index。這是符合本輪明確隱私邊界的必要交付鏈修復，不讀寫私人筆記內容。

完成精準自檢後仍須在指定 Windows 專案根目錄執行 `python apps/run_bundle.py`（不用 `--no-commit`），所有正式檢查 PASS 才 fast-forward 同步 GitHub main，並核對 local／origin／server SHA。工程 Gate 與原科學 Gate 分帳；完整本機工程 evidence 在 `outputs/validation/mr0021_mr0022_lifecycle_repair_20261205/`，不將工程流水帳加入 Experiment Log。
