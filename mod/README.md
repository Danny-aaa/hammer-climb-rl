# 遊戲模組（BepInEx 外掛）

這個資料夾只放**原始碼**。遊戲本身、遊戲的 DLL、BepInEx 本體都不在 repo 裡。

## 需要

- 你自己合法購買的 *Getting Over It*（Windows、Steam 版，Unity 2020.3 Mono）
- [BepInEx 5.4.23.6](https://github.com/BepInEx/BepInEx/releases/tag/v5.4.23.6) 的 `BepInEx_win_x64_5.4.23.6.zip`

## 安裝 BepInEx 會多出哪些檔案

把 zip 解壓到遊戲資料夾（和 `GettingOverIt.exe` 同一層），會多出：

```
winhttp.dll            ← 讓遊戲啟動時先載入 BepInEx 的入口
doorstop_config.ini
.doorstop_version
changelog.txt
BepInEx\               ← BepInEx 本體；第一次啟動後會再長出 config\、plugins\、cache\、patchers\、LogOutput.log
```

**恢復原狀**：刪掉上面這些檔案和資料夾；或在 Steam 對遊戲按右鍵 →「內容」→「已安裝的檔案」→「驗證遊戲檔案完整性」。

## 編譯

`build.ps1` 用 Windows 內建的 `csc.exe` 編譯指定的模組，`-Install` 會順便複製到 `BepInEx\plugins`：

```powershell
.\mod\build.ps1 -Project probe -Install
.\mod\build.ps1 -Project bench -Install
```

## bench：多開效能測試

`bench/HammerClimbBench.cs`：只在 `BepInEx\config\hammerclimb_bench.flag` 存在時動作。會擋住所有存檔寫入、自動按 Continue、縮成小視窗、靜音、一直揮鎚子並加速（倍率寫在 flag 檔裡），把速度寫到 `BepInEx\hc_bench\<pid>.txt`。搭配 `tools/bench_instances.py` 使用，結果見 [docs/04](../docs/04-真遊戲能同時開幾個.md)。

## probe：步驟 0 的可行性測試

- `probe/HammerClimbProbe.cs`：測試模組原始碼

模組平常是**待命**的，只有在 `BepInEx\config\hammerclimb_probe.flag` 這個檔案存在時，才會在遊戲載入後自動跑一輪測試（會動到鎚子、改變你的位置）。跑之前請先備份存檔：
登錄檔 `HKCU\Software\Bennett Foddy\Getting Over It` 和資料夾 `%USERPROFILE%\AppData\LocalLow\Bennett Foddy`。

結果寫在遊戲資料夾的 `BepInEx\LogOutput.log`。
