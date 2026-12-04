# Hammer Climb RL — 專案計畫

用強化學習（RL）訓練一個 AI 玩 Getting Over It，最終目標是破關；同時把它當成學習 AI 技術的專案、GitHub 作品集，以及「丹尼實驗室」的系列影片素材。

這份計畫是 2026-12-05 與使用者逐題討論後定下的。改動任何一項前先問使用者。

## 已知環境

- 遊戲：`G:\SteamLibrary\steamapps\common\Getting Over It`，Unity **Mono** 版（有 `MonoBleedingEdge`、`GettingOverIt_Data`），可用 BepInEx 做模組
- 顯卡：RTX 3060 Ti，8 GB
- Python 3.12（`py -3.12`）；git 2.47 已裝；`gh` **尚未安裝**
- 個人規則：套件、venv、快取、工具一律放 `E:\Cladue_Agent\packages`，不放 C 槽；回覆用繁體中文（台灣用語）

## 決定總表

| 項目 | 決定 |
|---|---|
| 目標 | 學會 RL 優先，破關排在後面 |
| 使用者角色 | 程式由 AI 寫，使用者負責看懂、做決定（Python 會寫簡單程式、修過 ML 課、用 Python 訓練過模型） |
| 路線 | **0.** B 可行性小測試，測完報告 → **1.** 練習場 (C) → **2.** 真遊戲模組版 (B)；(A) 看畫面玩最後才做 |
| 練習場 (C) | Python：`pymunk` + `Gymnasium` + `Stable-Baselines3`；操作方式跟真遊戲一樣（身體固定在鍋子裡，滑鼠控制鎚子，鎚子只能在手臂長度內移動），地形原創、由易到難，不照抄原作關卡和美術 |
| AI 看到什麼 | 數值狀態（身體和鎚子的位置、角度、速度），加上周圍地形的探測線 |
| AI 怎麼操作 | 連續的滑鼠移動量 |
| 獎勵 | 突破這一局的最高紀錄才給分，加一點時間懲罰和**掉落扣分**；掉落扣分做成設定值，AI 變得不敢冒險就關掉 |
| 訓練／驗收 | 訓練時可以讀檔、加速、從半山腰開始練；**驗收要從起點開始、正常速度、不能讀檔** |
| C 換到 B 的條件 | 用驗收規則爬完練習場所有地形 |
| 純 RL 不夠的訊號 | 連續訓練約 24 小時最高紀錄沒進步，而且調過一兩輪獎勵和參數；這時再和使用者討論人類示範、Go-Explore、課程式學習等方法 |
| 里程碑 | 第一個：在真遊戲過第一個大障礙；終極：爬到山頂 |
| 架構 | 環境介面設計成「換成真遊戲只要換掉底層」：同一套 Gymnasium 介面，C 是 pymunk 底層，B 是模組透過連線傳狀態 |
| GitHub | 公開 repo `hammer-climb-rl`，第一天就公開、邊做邊推；MIT 授權；**絕不放遊戲檔案**（`Assembly-CSharp.dll`、素材等），模組只放原始碼；README 說明是非官方專案；commit 用 GitHub noreply email（不要用使用者的 Gmail） |
| gh | 裝在 `E:\Cladue_Agent\packages\bin`；`gh auth login` 由使用者自己登入，AI 不碰帳密 |
| 學習筆記 | repo 裡的 `docs/`，每完成一個階段寫一篇白話說明（做了什麼、為什麼、遇到什麼問題、學到什麼 RL 觀念），公開 |
| 影片 | 「丹尼實驗室」系列，分集等有素材再說；只在**創新高度紀錄**和**使用者手動指定**時自動錄 10 到 30 秒，存在不推上 GitHub 的資料夾；訓練曲線一直用 TensorBoard 記 |
| 位置 | 程式碼：`E:\Cladue_Agent\hammer-climb-rl`；venv：`E:\Cladue_Agent\packages\envs\hammer-climb-rl`（裡面放無 BOM 的 `pip.ini`，`cache-dir = E:\Cladue_Agent\packages\pip-cache`） |
| 假設 | 使用者每週約 5 到 10 小時，電腦可整晚掛機訓練 |

## 第一步：B 可行性小測試（步驟 0）

目的：在做練習場之前，先確認真遊戲接得上。測完**向使用者報告，等討論後再往下做**。

1. 下載 BepInEx（從官方 GitHub release，Mono x64 版）。**下載前先告訴使用者檔名、來源、大小，等同意再下載。**
2. 安裝到遊戲資料夾。先記下裝了哪些檔案；恢復原狀的方法：刪掉這些檔案，或 Steam「驗證遊戲檔案完整性」。
3. 確認 BepInEx 有載入（log 有出現）。
4. 寫一個最小的測試模組：讀出人物／鎚子的座標並印到 log；試著用程式讓鎚子動；試試看 `Time.timeScale` 能不能加速。
5. 報告：哪些做得到、哪些做不到、遇到什麼問題、對 B 階段的影響。

同時可以先做的準備：裝 `gh`、請使用者登入、建立公開 repo（README、LICENSE、`.gitignore` 先排除遊戲檔案和錄影資料夾）。

## 之後

- 步驟 1：練習場 (C)。先在 CartPole 之類的入門環境跑通 Stable-Baselines3，再做自己的練習場。
- 步驟 2：B 階段細節（要讀哪些物件、怎麼讀檔、怎麼加速）等 C 完成、小測試結果出來後再和使用者談。
