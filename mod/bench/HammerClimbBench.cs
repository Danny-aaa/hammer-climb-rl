// HammerClimbBench — 多開效能測試模組（BepInEx 5 外掛）
//
// 只在 BepInEx\config\hammerclimb_bench.flag 存在時動作。動作時：
//   1. 擋住所有存檔寫入（Saviour.SaveGameNow、PlayerPrefs 的寫入／刪除），保護使用者的真存檔
//   2. 選單動畫跑完後自動按 Continue
//   3. 縮成小視窗、靜音、不鎖滑鼠、畫面上限 30 張/秒
//   4. 用假滑鼠一直揮鎚子，Time.timeScale 設成 flag 檔裡的倍率（預設 16）
//   5. 每 5 秒把「實際加速倍率、每秒物理步、每秒畫面」寫到 BepInEx\hc_bench\<pid>.txt
//
// 用 Windows 內建 C# 5 編譯器編譯，不能用 $"..." 等新語法。

using System;
using System.Diagnostics;
using System.IO;
using BepInEx;
using BepInEx.Logging;
using HarmonyLib;
using UnityEngine;

namespace HammerClimb
{
    [BepInPlugin("dev.hammerclimb.bench", "HammerClimbBench", "0.1.0")]
    public class BenchPlugin : BaseUnityPlugin
    {
        internal static ManualLogSource Log;
        internal static bool Active;
        internal static float InjectX, InjectY;

        private float timeScale = 16f;
        private string statsPath;
        private Loader loader;
        private PlayerControl pc;
        private bool continued;
        private float lastReal, lastGame;
        private int fixedCount, lastFixed, frameCount;
        private float nextStat;

        private void Awake()
        {
            Log = Logger;
            string flag = Path.Combine(Paths.ConfigPath, "hammerclimb_bench.flag");
            if (!File.Exists(flag)) { Log.LogInfo("HammerClimbBench 待命（沒有 flag 檔）"); return; }
            Active = true;
            try
            {
                string txt = File.ReadAllText(flag).Trim();
                if (txt.Length > 0) timeScale = float.Parse(txt, System.Globalization.CultureInfo.InvariantCulture);
            }
            catch (Exception) { }

            string dir = Path.Combine(Paths.BepInExRootPath, "hc_bench");
            Directory.CreateDirectory(dir);
            statsPath = Path.Combine(dir, Process.GetCurrentProcess().Id + ".txt");
            File.WriteAllText(statsPath, "start timeScale=" + timeScale + "\n");

            Application.runInBackground = true;
            AudioListener.volume = 0f;
            Harmony h = new Harmony("dev.hammerclimb.bench");
            h.PatchAll(typeof(BenchPlugin).Assembly);
            // PlayerPrefs 的寫入／刪除：逐一嘗試補丁，失敗就記下來（有些是原生函式補不了）
            foreach (string name in new string[] { "SetString", "SetInt", "SetFloat", "DeleteKey", "DeleteAll", "Save" })
            {
                foreach (var m in typeof(PlayerPrefs).GetMethods())
                {
                    if (m.Name != name) continue;
                    try
                    {
                        h.Patch(m, new HarmonyMethod(typeof(BenchPlugin).GetMethod("BlockPrefix",
                            System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic)));
                        Log.LogInfo("已擋住 PlayerPrefs." + name);
                    }
                    catch (Exception e) { Log.LogWarning("擋不住 PlayerPrefs." + name + "：" + e.Message); }
                }
            }
            Stat("patched");
        }

        private static bool BlockPrefix() { return false; }   // false = 不執行原本的函式

        private void Stat(string line)
        {
            try { File.AppendAllText(statsPath, line + "\n"); } catch (Exception) { }
        }

        private void FixedUpdate() { if (Active) fixedCount++; }

        private void Update()
        {
            if (!Active) return;
            frameCount++;
            Cursor.lockState = CursorLockMode.None;
            Cursor.visible = true;
            AudioListener.volume = 0f;

            if (!continued)
            {
                if (loader == null) loader = FindObjectOfType<Loader>();
                if (loader != null)
                {
                    Traverse t = Traverse.Create(loader);
                    if (t.Field("safeToClick").GetValue<bool>() && t.Field("loadFinished").GetValue<bool>())
                    {
                        loader.ContinueGame();
                        continued = true;
                        Stat("continue " + Time.realtimeSinceStartup.ToString("F1"));
                    }
                }
                return;
            }

            if (pc == null)
            {
                pc = FindObjectOfType<PlayerControl>();
                if (pc == null) return;
                Screen.SetResolution(480, 270, FullScreenMode.Windowed);
                QualitySettings.vSyncCount = 0;
                Application.targetFrameRate = 30;
                Time.maximumDeltaTime = 1.0f;          // 讓一格畫面能塞進很多物理步
                Time.timeScale = timeScale;
                lastReal = Time.realtimeSinceStartup; lastGame = Time.time; lastFixed = fixedCount; frameCount = 0;
                nextStat = lastReal + 5f;
                Stat("player " + lastReal.ToString("F1"));
                return;
            }

            // 一直揮鎚子（畫圓加一點變化），讓物理有事做
            float g = Time.time;
            InjectX = 1.5f * Mathf.Cos(g * 2.1f) + 0.5f * Mathf.Sin(g * 5.3f);
            InjectY = 1.5f * Mathf.Sin(g * 1.7f);
            if (Time.timeScale != timeScale) Time.timeScale = timeScale;   // 遊戲可能自己改回來

            float now = Time.realtimeSinceStartup;
            if (now >= nextStat)
            {
                float dr = now - lastReal;
                Stat(string.Format("t={0:F0} speed={1:F2} steps_per_s={2:F0} fps={3:F1} y={4:F1}",
                    now, (Time.time - lastGame) / dr, (fixedCount - lastFixed) / dr, frameCount / dr, pc.transform.position.y));
                lastReal = now; lastGame = Time.time; lastFixed = fixedCount; frameCount = 0;
                nextStat = now + 5f;
            }
        }
    }

    [HarmonyPatch(typeof(Saviour), "SaveGameNow")]
    internal static class NoSavePatch
    {
        private static bool Prefix() { return !BenchPlugin.Active; }
    }

    [HarmonyPatch(typeof(Rewired.Player), "GetAxis", new Type[] { typeof(string) })]
    internal static class BenchAxisPatch
    {
        private static void Postfix(string __0, ref float __result)
        {
            if (!BenchPlugin.Active) return;
            if (__0 == "mouseX") __result = BenchPlugin.InjectX;
            else if (__0 == "mouseY") __result = BenchPlugin.InjectY;
        }
    }
}
