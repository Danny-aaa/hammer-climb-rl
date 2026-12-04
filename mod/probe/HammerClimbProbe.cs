// HammerClimbProbe — 步驟 0 的可行性測試模組（BepInEx 5 外掛）
//
// 只在 BepInEx\config\hammerclimb_probe.flag 這個檔案存在時才會動作；
// 沒有這個檔案時，外掛只印一行「待命」，不影響正常遊玩。
//
// 自動測試流程（遊戲讀檔完成後開始）：
//   A. 靜止觀察：印出身體、鎚頭座標
//   B. 用程式「假裝滑鼠在畫圓」，看鎚子會不會跟著動
//   C. 把 Time.timeScale 設成 1、2、4、8、16，量實際加速倍率
//   D. 用遊戲自己的 Saviour.Save()/Load() 存一個狀態、亂動之後讀回來，看位置能不能還原
//
// 注意：本檔用 Windows 內建的 C# 5 編譯器編譯，所以不能用字串插值 $"..." 這類新語法。

using System;
using System.Collections.Generic;
using System.IO;
using BepInEx;
using BepInEx.Logging;
using HarmonyLib;
using UnityEngine;

namespace HammerClimb
{
    [BepInPlugin("dev.hammerclimb.probe", "HammerClimbProbe", "0.1.0")]
    public class ProbePlugin : BaseUnityPlugin
    {
        internal static ManualLogSource Log;

        // ---- 給 Harmony 補丁用的「假滑鼠」 ----
        internal static bool InjectActive = false;
        internal static float InjectX = 0f;
        internal static float InjectY = 0f;

        private bool enabledByFlag;
        private PlayerControl pc;
        private Saviour saviour;
        private Transform tip;
        private Rigidbody2D bodyRb;
        private HingeJoint2D hinge;
        private SliderJoint2D slider;

        private enum Phase { WaitForGame, Settle, Observe, Inject, TimeScale, SaveLoad, Done }
        private Phase phase = Phase.WaitForGame;
        private float phaseStartReal;
        private int fixedCount;           // 這個階段累計了幾次物理步（FixedUpdate）

        // B 階段量測
        private Vector3 injectStartTip;
        private float injectMaxDist;
        private int injectStage;

        // C 階段量測
        private static readonly float[] Scales = { 1f, 2f, 4f, 8f, 16f };
        private int scaleIdx;
        private float scaleGameStart;
        private int scaleFixedStart;
        private int scaleFrames;

        // D 階段量測
        private SaveState saved;
        private Vector3 savedBodyPos;
        private Vector3 savedTipPos;
        private int saveLoadStep;

        private float nextLogReal;

        private void Awake()
        {
            Log = Logger;
            string flag = Path.Combine(Paths.ConfigPath, "hammerclimb_probe.flag");
            enabledByFlag = File.Exists(flag);
            if (!enabledByFlag)
            {
                Log.LogInfo("HammerClimbProbe 已載入，但沒有 flag 檔，待命中（不做任何事）。");
                return;
            }
            Log.LogInfo("HammerClimbProbe 已載入，flag 存在，準備自動測試。");
            // 遊戲視窗不在前景時也繼續跑，不然切到別的視窗遊戲就停了
            Application.runInBackground = true;
            new Harmony("dev.hammerclimb.probe").PatchAll(typeof(ProbePlugin).Assembly);
            Log.LogInfo("Harmony 補丁已套用：Rewired.Player.GetAxis(string)");
        }

        private float Real { get { return Time.realtimeSinceStartup; } }

        private void Goto(Phase p)
        {
            phase = p;
            phaseStartReal = Real;
            fixedCount = 0;
            Log.LogInfo("==== 進入階段 " + p + " ====");
        }

        private bool FindGameObjects()
        {
            if (pc == null) pc = FindObjectOfType<PlayerControl>();
            if (pc == null) return false;
            if (saviour == null) saviour = FindObjectOfType<Saviour>();
            Traverse t = Traverse.Create(pc);
            tip = t.Field("tip").GetValue<Transform>();
            hinge = t.Field("hj").GetValue<HingeJoint2D>();
            slider = t.Field("sj").GetValue<SliderJoint2D>();
            bodyRb = pc.GetComponent<Rigidbody2D>();
            return tip != null;
        }

        private bool LoadFinished()
        {
            return Traverse.Create(pc).Field("loadFinished").GetValue<bool>();
        }

        private string State()
        {
            Vector3 b = pc.transform.position;
            Vector3 h = tip.position;
            string s = string.Format("身體=({0:F2},{1:F2}) 鎚頭=({2:F2},{3:F2})", b.x, b.y, h.x, h.y);
            if (bodyRb != null) s += string.Format(" 身體速度=({0:F2},{1:F2}) 身體角度={2:F1}", bodyRb.velocity.x, bodyRb.velocity.y, bodyRb.rotation);
            if (hinge != null) s += string.Format(" 鉸鏈角={0:F1}", hinge.jointAngle);
            if (slider != null) s += string.Format(" 伸縮={0:F3}", slider.jointTranslation);
            return s;
        }

        private void DumpOnce()
        {
            Log.LogInfo("PlayerControl 掛在物件：" + pc.gameObject.name + "，父物件：" + (pc.transform.parent ? pc.transform.parent.name : "(無)"));
            Log.LogInfo("鎚頭 tip 物件：" + tip.name);
            Log.LogInfo("Saviour 找到了嗎：" + (saviour != null));
            Transform root = pc.transform.root;
            Rigidbody2D[] rbs = root.GetComponentsInChildren<Rigidbody2D>(true);
            Log.LogInfo("玩家底下的 Rigidbody2D 共 " + rbs.Length + " 個：");
            foreach (Rigidbody2D rb in rbs)
                Log.LogInfo(string.Format("  {0}  質量={1:F2}  位置=({2:F2},{3:F2})  kinematic={4}", rb.name, rb.mass, rb.position.x, rb.position.y, rb.isKinematic));
            Log.LogInfo(string.Format("Time: timeScale={0} fixedDeltaTime={1} maximumDeltaTime={2} vSync={3} targetFrameRate={4}",
                Time.timeScale, Time.fixedDeltaTime, Time.maximumDeltaTime, QualitySettings.vSyncCount, Application.targetFrameRate));
        }

        private void FixedUpdate()
        {
            if (!enabledByFlag) return;
            fixedCount++;
        }

        private void Update()
        {
            if (!enabledByFlag || phase == Phase.Done) return;
            float el = Real - phaseStartReal;

            switch (phase)
            {
                case Phase.WaitForGame:
                {
                    bool found = FindGameObjects();
                    bool loaded = found && LoadFinished();
                    if (Real >= nextLogReal)
                    {
                        Log.LogInfo(string.Format("[等待] 找到 PlayerControl={0} loadFinished={1} input_enabled={2} 已等 {3:F0} 秒",
                            found, loaded, found ? Traverse.Create(pc).Field("input_enabled").GetValue<bool>().ToString() : "-", el));
                        nextLogReal = Real + 2f;
                    }
                    // loadFinished 變 true 就開始；萬一這個旗標不會變，找到玩家 20 秒後也直接開始
                    if (loaded || (found && el > 20f))
                    {
                        if (!loaded) Log.LogWarning("[等待] loadFinished 一直是 false，20 秒到了直接開始");
                        DumpOnce();
                        Goto(Phase.Settle);
                    }
                    break;
                }

                case Phase.Settle:
                    // 等開場動畫／讀檔穩定
                    if (el > 8f) Goto(Phase.Observe);
                    break;

                case Phase.Observe:
                    if (Real >= nextLogReal) { Log.LogInfo("[觀察] " + State()); nextLogReal = Real + 0.5f; }
                    if (el > 3f)
                    {
                        injectStartTip = tip.position;
                        injectMaxDist = 0f;
                        injectStage = -1;
                        Goto(Phase.Inject);
                    }
                    break;

                case Phase.Inject:
                {
                    // 三種強度各畫 4 秒的圓：0.3、1、3（單位是 Rewired 的滑鼠軸值）
                    float[] amps = { 0.3f, 1f, 3f };
                    int stage = Mathf.Min((int)(el / 4f), amps.Length);
                    if (stage != injectStage)
                    {
                        if (injectStage >= 0)
                            Log.LogInfo(string.Format("[注入] 強度 {0} 結束：鎚頭離起點最遠 {1:F2}", amps[injectStage], injectMaxDist));
                        injectStage = stage;
                        injectStartTip = tip.position;
                        injectMaxDist = 0f;
                    }
                    if (stage >= amps.Length)
                    {
                        InjectActive = false;
                        Goto(Phase.TimeScale);
                        scaleIdx = -1;
                        break;
                    }
                    float w = 2f * Mathf.PI * 0.5f; // 每 2 秒繞一圈
                    InjectX = amps[stage] * Mathf.Cos(w * el);
                    InjectY = amps[stage] * Mathf.Sin(w * el);
                    InjectActive = true;
                    injectMaxDist = Mathf.Max(injectMaxDist, Vector2.Distance(tip.position, injectStartTip));
                    if (Real >= nextLogReal) { Log.LogInfo(string.Format("[注入 {0}] 假滑鼠=({1:F2},{2:F2}) {3}", amps[stage], InjectX, InjectY, State())); nextLogReal = Real + 0.5f; }
                    break;
                }

                case Phase.TimeScale:
                {
                    scaleFrames++;
                    // 每個倍率跑 5 秒真實時間
                    int idx = (int)(el / 5f);
                    if (idx != scaleIdx)
                    {
                        if (scaleIdx >= 0)
                        {
                            float realDt = 5f;
                            float gameDt = Time.time - scaleGameStart;
                            int steps = fixedCount - scaleFixedStart;
                            Log.LogInfo(string.Format("[加速] 設定 timeScale={0}：實際遊戲時間/真實時間={1:F2} 倍，每秒物理步={2:F0}，每秒畫面={3:F0}，讀回 timeScale={4}",
                                Scales[scaleIdx], gameDt / realDt, steps / realDt, scaleFrames / realDt, Time.timeScale));
                        }
                        scaleIdx = idx;
                        if (scaleIdx >= Scales.Length)
                        {
                            Time.timeScale = 1f;
                            Log.LogInfo("[加速] 測完，timeScale 恢復 1");
                            Goto(Phase.SaveLoad);
                            saveLoadStep = 0;
                            break;
                        }
                        Time.timeScale = Scales[scaleIdx];
                        scaleGameStart = Time.time;
                        scaleFixedStart = fixedCount;
                        scaleFrames = 0;
                    }
                    // 加速時也讓鎚子慢慢畫圓，順便看物理會不會爆掉
                    InjectActive = true;
                    InjectX = 1f * Mathf.Cos(Time.time * Mathf.PI);
                    InjectY = 1f * Mathf.Sin(Time.time * Mathf.PI);
                    if (Real >= nextLogReal) { Log.LogInfo("[加速 x" + Time.timeScale + "] " + State()); nextLogReal = Real + 1f; }
                    break;
                }

                case Phase.SaveLoad:
                    if (saviour == null) { Log.LogWarning("[存讀檔] 找不到 Saviour，略過"); InjectActive = false; Goto(Phase.Done); break; }
                    if (saveLoadStep == 0)
                    {
                        InjectActive = false;
                        if (el < 2f) break;  // 先停 2 秒讓它靜止
                        saved = saviour.Save();
                        savedBodyPos = pc.transform.position;
                        savedTipPos = tip.position;
                        Log.LogInfo("[存讀檔] 已存：" + State());
                        saveLoadStep = 1;
                        phaseStartReal = Real;
                    }
                    else if (saveLoadStep == 1)
                    {
                        // 用力亂甩 3 秒，把狀態弄亂
                        InjectActive = true;
                        InjectX = 4f * Mathf.Cos(el * 9f);
                        InjectY = 4f * Mathf.Sin(el * 7f);
                        if (el > 3f)
                        {
                            InjectActive = false;
                            Log.LogInfo("[存讀檔] 亂甩後：" + State());
                            saviour.Load(saved);
                            saveLoadStep = 2;
                            phaseStartReal = Real;
                        }
                    }
                    else if (saveLoadStep == 2)
                    {
                        if (Real >= nextLogReal) { Log.LogInfo("[存讀檔] 讀回後：" + State()); nextLogReal = Real + 0.5f; }
                        if (el > 2f)
                        {
                            Log.LogInfo(string.Format("[存讀檔] 讀回 2 秒後與存檔時差距：身體 {0:F3}，鎚頭 {1:F3}",
                                Vector2.Distance(pc.transform.position, savedBodyPos), Vector2.Distance(tip.position, savedTipPos)));
                            Goto(Phase.Done);
                            Log.LogInfo("==== 自動測試全部結束 ====");
                        }
                    }
                    break;
            }
        }
    }

    // 攔截遊戲讀滑鼠的地方：PlayerControl.FixedUpdate 會呼叫 player.GetAxis("mouseX") / ("mouseY")
    [HarmonyPatch(typeof(Rewired.Player), "GetAxis", new Type[] { typeof(string) })]
    internal static class GetAxisPatch
    {
        private static void Postfix(string __0, ref float __result)
        {
            if (!ProbePlugin.InjectActive) return;
            if (__0 == "mouseX") __result = ProbePlugin.InjectX;
            else if (__0 == "mouseY") __result = ProbePlugin.InjectY;
        }
    }
}
