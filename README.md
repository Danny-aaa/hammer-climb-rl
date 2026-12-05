# hammer-climb-rl

用強化學習（Reinforcement Learning）訓練 AI 拿鎚子爬山：從自己寫的 2D 物理練習場開始，最後挑戰真的遊戲 *Getting Over It with Bennett Foddy*。

*Training an RL agent to climb with a hammer — first in an original 2D physics sandbox, then in the real game via a BepInEx mod.*

> **非官方專案。** 本專案與 Bennett Foddy 及該遊戲的發行商沒有任何關係，也未經其認可。
> 本 repo **不包含任何遊戲檔案**（程式組件、美術、音效、關卡）。要跑真遊戲的部分，你需要自己合法購買遊戲。
>
> **Unofficial fan project.** Not affiliated with or endorsed by Bennett Foddy or the game's publishers.
> This repository contains **no game files**. You need your own legal copy of the game.

## 路線

| 步驟 | 內容 | 狀態 |
|---|---|---|
| 0 | 可行性小測試：用 BepInEx 模組讀出真遊戲的座標、用程式控制鎚子、試加速 | 完成（[筆記](docs/01-可行性測試.md)） |
| 1 | 練習場：`pymunk` + `Gymnasium` + `Stable-Baselines3`，原創地形、由易到難 | 進行中（[暖身](docs/02-暖身-CartPole與Pendulum.md)、[練習場本體](docs/03-練習場本體.md)完成，待試玩調手感） |
| 2 | 真遊戲：同一套 Gymnasium 介面，底層換成遊戲模組 | 進行中（[多開測試](docs/04-真遊戲能同時開幾個.md)、[訓練第一天](docs/05-真遊戲訓練第一天.md)；目前最遠約 100 m／全程 1,026 m） |

## 怎麼跑

```powershell
py -3.12 -m venv .venv
.venv\Scripts\pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python warmup/train.py --env CartPole-v1 --algo ppo --device cpu
.venv\Scripts\tensorboard --logdir runs
.venv\Scripts\python -m sandbox.play --level 0     # 自己玩練習場
.venv\Scripts\python -m sandbox.smoke_test         # 檢查練習場
```

## 設計重點

- **AI 看到什麼**：身體和鎚子的位置、角度、速度，加上周圍地形的探測線（數值，不看畫面）
- **AI 怎麼操作**：連續的滑鼠移動量，跟人類玩家一樣
- **獎勵**：突破這一局的最高紀錄才給分，加上時間懲罰和可調的掉落扣分
- **驗收規則**：從起點開始、正常速度、不能讀檔

## 學習筆記

每完成一個階段，會在 [`docs/`](docs/) 寫一篇白話說明：做了什麼、為什麼、遇到什麼問題、學到什麼 RL 觀念。

## 授權

程式碼採用 [MIT License](LICENSE)。遊戲本身的著作權屬於其權利人。
