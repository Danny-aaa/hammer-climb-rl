// HammerClimbBridge — 讓 Python 的 RL 程式控制真遊戲（BepInEx 5 外掛）
//
// 只有用命令列參數 -hcport <埠號> 啟動遊戲時才會動作；從 Steam 正常開遊戲完全不受影響。
// 動作時：
//   - 擋住所有存檔寫入，保護使用者的真存檔
//   - 自動按 Continue、縮小視窗（-hcwin 寬x高，預設 480x270）、靜音、不鎖滑鼠
//   - 在 127.0.0.1:<埠號> 等 Python 連進來
//   - lockstep：遊戲每跑 frame_skip 個物理步就停下來，把狀態傳給 Python，等它回傳動作再繼續
//
// 通訊協定（一行一個指令，UTF-8 文字）：
//   Python → 遊戲
//     RESET                 把人放回山腳（遊戲自己的 Saviour.ResetPlayerButNotDialogue）
//     STEP <dx> <dy>        這一段時間的假滑鼠移動量
//     CONFIG <key> <value>  frame_skip / steps_per_frame（0=即時）/ time_scale（即時模式用）/ rays / ray_len
//                           / capture <資料夾|off>（路徑裡的空白用 | 代替）
//     INFO                  回傳一行說明（觀察值的欄位名稱）
//     SAVESTATE             回傳「STATE <base64>」：目前狀態（遊戲自己的 SaveState，XML 再轉 base64）
//     LOADSTATE <base64>    從這個狀態開始一局（像 RESET，回傳觀察值）
//   遊戲 → Python：每次 RESET / STEP 回一行「OBS v1 v2 ...」，欄位見 ObsNames
//
// 用 Windows 內建 C# 5 編譯器編譯，不能用 $"..." 等新語法。

using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using BepInEx;
using BepInEx.Logging;
using FluffyUnderware.Curvy;
using HarmonyLib;
using UnityEngine;

namespace HammerClimb
{
    [BepInPlugin("dev.hammerclimb.bridge", "HammerClimbBridge", "0.1.0")]
    public class BridgePlugin : BaseUnityPlugin
    {
        internal static ManualLogSource Log;
        internal static bool Active;
        internal static bool Inject;
        internal static float InjectX, InjectY;

        private int port;
        private int winW = 480, winH = 270;
        private int frameSkip = 4;
        private float timeScale = 1f;
        // 每一格畫面固定跑幾個物理步（用 Time.captureDeltaTime 鎖死，不看真實時間，CPU 能多快就多快）。
        // 0 = 正常即時模式（驗收、錄影用），這時才看 time_scale。
        private int stepsPerFrame = 64;
        private int nRays = 16;
        private float rayLen = 8f;

        // 周圍小地圖：以身體為中心、mapSize×mapSize 公尺，每格 mapCell 公尺，1＝這格有地形
        // 鎚頭探測線：從鎚頭往 tipRays 個方向打、長 tipRayLen 公尺
        // （舊模型不用這些；CONFIG map 1 才會附加在觀察值後面）
        private bool useMap;
        private bool useAllLayers;      // CONFIG all_layers 1：偵測地形時包含 Ignore Raycast 等圖層（新模型用）
        private int playerLayersMask;
        private float mapSize = 6f, mapCell = 0.5f;
        private int tipRays = 8;
        private float tipRayLen = 2f;

        private TcpListener listener;
        private TcpClient client;
        private StreamReader reader;
        private StreamWriter writer;

        private Loader loader;
        private bool continued;
        private PlayerControl pc;
        private Saviour saviour;
        private CurvySpline spline;
        private Rigidbody2D bodyRb;
        private Collider2D hammerCol;
        private int terrainMask;
        private int stepCounter;
        private float episodeStart;
        private string captureDir;      // 不是 null 時，每次決定截一張圖（驗收錄影用）
        private int captureIdx;

        // 視覺化：探測線打到的點畫成白點；大小、亮度＝AI 對這個方向的「注意程度」（Python 用 ATTN 傳過來）
        private bool showDots;
        private Vector2[] rayEnd = new Vector2[64];
        private bool[] rayHit = new bool[64];
        private float[] attn = new float[64];
        private Texture2D dotTex;       // 圓點圖（邊緣柔化）

        private static Texture2D MakeDot(int size)
        {
            Texture2D t = new Texture2D(size, size, TextureFormat.RGBA32, false);
            float c = (size - 1) / 2f, r = size / 2f;
            for (int y = 0; y < size; y++)
                for (int x = 0; x < size; x++)
                {
                    float d = Mathf.Sqrt((x - c) * (x - c) + (y - c) * (y - c));
                    t.SetPixel(x, y, new Color(1f, 1f, 1f, Mathf.Clamp01(r - d)));   // 邊緣 1 像素漸層
                }
            t.Apply();
            t.filterMode = FilterMode.Bilinear;
            return t;
        }
        private bool ready;

        private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

        public static readonly string[] ObsNames = {
            "body_x", "body_y", "body_vx", "body_vy", "body_angle", "body_angvel",
            "hinge_angle", "hinge_speed", "slider_pos", "slider_speed",
            "tip_dx", "tip_dy", "tip_touch", "progress", "time"
        };

        private void Awake()
        {
            Log = Logger;
            string[] args = Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length - 1; i++)
            {
                if (args[i] == "-hcport") port = int.Parse(args[i + 1], Inv);
                if (args[i] == "-hcwin")
                {
                    string[] wh = args[i + 1].Split('x');
                    winW = int.Parse(wh[0], Inv); winH = int.Parse(wh[1], Inv);
                }
            }
            if (port <= 0) { Log.LogInfo("HammerClimbBridge 待命（沒有 -hcport）"); return; }
            Active = true;
            Application.runInBackground = true;
            AudioListener.volume = 0f;

            Harmony h = new Harmony("dev.hammerclimb.bridge");
            h.PatchAll(typeof(BridgePlugin).Assembly);
            foreach (string name in new string[] { "SetString", "SetInt", "SetFloat", "DeleteKey", "DeleteAll", "Save" })
            {
                foreach (var m in typeof(PlayerPrefs).GetMethods())
                {
                    if (m.Name != name) continue;
                    try
                    {
                        h.Patch(m, new HarmonyMethod(typeof(BridgePlugin).GetMethod("BlockPrefix",
                            System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic)));
                    }
                    catch (Exception e) { Log.LogWarning("擋不住 PlayerPrefs." + name + "：" + e.Message); }
                }
            }
            listener = new TcpListener(IPAddress.Loopback, port);
            listener.Start();
            Log.LogInfo("HammerClimbBridge 啟動，等待連線：127.0.0.1:" + port);
        }

        private static bool BlockPrefix() { return false; }

        // ------------------------------------------------------------------ 每一格畫面
        private void Update()
        {
            if (!Active) return;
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
                    }
                }
                return;
            }
            if (!ready)
            {
                if (!SetupPlayer()) return;
                ready = true;
                Log.LogInfo("玩家就緒，開始接受連線");
            }
            if (client == null && listener.Pending())
            {
                client = listener.AcceptTcpClient();
                client.NoDelay = true;
                NetworkStream ns = client.GetStream();
                reader = new StreamReader(ns, new UTF8Encoding(false));
                writer = new StreamWriter(ns, new UTF8Encoding(false));
                writer.NewLine = "\n";
                writer.AutoFlush = true;
                stepCounter = 0;
                Log.LogInfo("Python 已連線");
                // 第一個指令一定要先處理（通常是 CONFIG / RESET），之後才在 FixedUpdate 裡同步
                HandleCommands();
            }
        }

        private bool SetupPlayer()
        {
            pc = FindObjectOfType<PlayerControl>();
            if (pc == null) return false;
            saviour = FindObjectOfType<Saviour>();
            ProgressMeter pm = FindObjectOfType<ProgressMeter>();
            if (pm != null) spline = Traverse.Create(pm).Field("spline").GetValue<CurvySpline>();
            bodyRb = pc.GetComponent<Rigidbody2D>();
            hammerCol = Traverse.Create(pc).Field("hammerCollider").GetValue<PolygonCollider2D>();

            // 地形圖層：所有「不是玩家身上」的碰撞圖層
            int playerLayers = 0;
            foreach (Collider2D c in pc.transform.root.GetComponentsInChildren<Collider2D>(true))
                playerLayers |= 1 << c.gameObject.layer;
            playerLayersMask = playerLayers;
            // 用「所有圖層，扣掉玩家自己的」：有些地形放在 Ignore Raycast 圖層，
            // 用預設的 DefaultRaycastLayers 會看不到它們（但它們還是會擋住人）
            terrainMask = ~playerLayers;
            if (useAllLayers == false) terrainMask = Physics2D.DefaultRaycastLayers & ~playerLayers;
            Log.LogInfo("玩家圖層 mask=" + playerLayers + "，地形 mask=" + terrainMask + "，路線曲線=" + (spline != null));

            Screen.SetResolution(winW, winH, FullScreenMode.Windowed);
            QualitySettings.vSyncCount = 0;
            ApplySpeed();
            return true;
        }

        private void ApplySpeed()
        {
            if (stepsPerFrame > 0)
            {
                float frameDt = stepsPerFrame * Time.fixedDeltaTime;
                Time.timeScale = 1f;
                Time.maximumDeltaTime = frameDt + 0.1f;
                Time.captureDeltaTime = frameDt;
                Application.targetFrameRate = -1;
            }
            else
            {
                Time.captureDeltaTime = 0f;
                Time.maximumDeltaTime = 0.3333f;
                Time.timeScale = timeScale;
                Application.targetFrameRate = 60;
            }
        }

        // ------------------------------------------------------------------ 每一個物理步
        private void FixedUpdate()
        {
            if (!Active || client == null) return;
            stepCounter++;
            if (stepCounter % frameSkip != 0) return;
            HandleCommands();
        }

        // 一直讀指令，直到收到 STEP 或 RESET（這兩個會回傳觀察值，然後讓遊戲繼續跑）
        private void HandleCommands()
        {
            try
            {
                while (true)
                {
                    string line = reader.ReadLine();
                    if (line == null) { Disconnect("Python 斷線"); return; }
                    string[] p = line.Split(' ');
                    switch (p[0])
                    {
                        case "STEP":
                            InjectX = float.Parse(p[1], Inv);
                            InjectY = float.Parse(p[2], Inv);
                            Inject = true;
                            if (captureDir != null)
                                ScreenCapture.CaptureScreenshot(Path.Combine(captureDir, (captureIdx++).ToString("D6") + ".png"));
                            writer.WriteLine(Obs());
                            return;
                        case "RESET":
                            ResetEpisode();
                            writer.WriteLine(Obs());
                            return;
                        case "CONFIG":
                            Configure(p[1], p[2]);
                            writer.WriteLine("OK");
                            break;
                        case "SAVESTATE":
                            // 用遊戲自己的 Saviour.Save() 取得目前狀態，序列化成 XML 再轉 base64，一行傳回去
                            writer.WriteLine("STATE " + SerializeState(saviour.Save()));
                            break;
                        case "LOADSTATE":
                            // 從某個存下來的狀態開始這一局（「從中途開始練」用）
                            LoadEpisode(DeserializeState(p[1]));
                            writer.WriteLine(Obs());
                            return;
                        case "ATTN":
                            for (int i = 1; i < p.Length && i - 1 < attn.Length; i++)
                                attn[i - 1] = Mathf.Clamp01(float.Parse(p[i], Inv));
                            writer.WriteLine("OK");
                            break;
                        case "INFO":
                            writer.WriteLine("INFO " + string.Join(",", ObsNames) + " rays=" + nRays + " ray_len=" + rayLen.ToString(Inv)
                                + " terrain_mask=" + terrainMask + " player_mask=" + playerLayersMask
                                + " fixed_dt=" + Time.fixedDeltaTime.ToString(Inv) + " spline=" + (spline != null)
                                + " route_length=" + (spline != null ? spline.Length.ToString(Inv) : "0"));
                            break;
                        default:
                            writer.WriteLine("ERR unknown " + p[0]);
                            break;
                    }
                }
            }
            catch (Exception e) { Disconnect("連線錯誤：" + e.Message); }
        }

        private void Configure(string key, string val)
        {
            if (key == "frame_skip") frameSkip = Math.Max(1, int.Parse(val, Inv));
            else if (key == "time_scale") { timeScale = float.Parse(val, Inv); ApplySpeed(); }
            else if (key == "steps_per_frame") { stepsPerFrame = int.Parse(val, Inv); ApplySpeed(); }
            else if (key == "capture")
            {
                // CONFIG capture <資料夾>：開始截圖；CONFIG capture off：停止
                if (val == "off") captureDir = null;
                else { captureDir = val.Replace("|", " "); Directory.CreateDirectory(captureDir); captureIdx = 0; }
            }
            else if (key == "dots")
            {
                showDots = val == "1";
                for (int i = 0; i < attn.Length; i++) attn[i] = 1f;
            }
            else if (key == "map") useMap = val == "1";
            else if (key == "all_layers")
            {
                useAllLayers = val == "1";
                terrainMask = useAllLayers ? ~playerLayersMask : Physics2D.DefaultRaycastLayers & ~playerLayersMask;
            }
            else if (key == "map_size") mapSize = float.Parse(val, Inv);
            else if (key == "map_cell") mapCell = float.Parse(val, Inv);
            else if (key == "tip_rays") tipRays = int.Parse(val, Inv);
            else if (key == "tip_ray_len") tipRayLen = float.Parse(val, Inv);
            else if (key == "rays") nRays = Math.Min(64, int.Parse(val, Inv));
            else if (key == "ray_len") rayLen = float.Parse(val, Inv);
        }

        private void Disconnect(string why)
        {
            Log.LogInfo(why);
            Inject = false;
            try { client.Close(); } catch (Exception) { }
            client = null; reader = null; writer = null;
        }

        private void ResetEpisode()
        {
            Inject = false;
            InjectX = InjectY = 0f;
            saviour.ResetPlayerButNotDialogue();
            // 重置後遊戲會播「醒來」動畫並暫停輸入約 20 秒，訓練不需要，關掉
            Traverse.Create(saviour).Field("willPlayAnimation").SetValue(false);
            Traverse.Create(pc).Field("pauseInputTimer").SetValue(0f);
            episodeStart = Time.time;
            stepCounter = 0;
            ApplySpeed();
        }

        private void LoadEpisode(SaveState s)
        {
            Inject = false;
            InjectX = InjectY = 0f;
            saviour.Load(s);
            Traverse.Create(saviour).Field("willPlayAnimation").SetValue(false);
            Traverse.Create(pc).Field("pauseInputTimer").SetValue(0f);
            episodeStart = Time.time;
            stepCounter = 0;
            ApplySpeed();
        }

        private static readonly System.Xml.Serialization.XmlSerializer StateXml =
            new System.Xml.Serialization.XmlSerializer(typeof(SaveState));

        private static string SerializeState(SaveState s)
        {
            using (StringWriter sw = new StringWriter(Inv))
            {
                StateXml.Serialize(sw, s);
                return Convert.ToBase64String(Encoding.UTF8.GetBytes(sw.ToString()));
            }
        }

        private static SaveState DeserializeState(string b64)
        {
            string xml = Encoding.UTF8.GetString(Convert.FromBase64String(b64));
            using (StringReader sr = new StringReader(xml))
                return (SaveState)StateXml.Deserialize(sr);
        }

        // ------------------------------------------------------------------ 觀察值
        private static float Wrap(float deg)
        {
            deg = Mathf.Repeat(deg + 180f, 360f) - 180f;
            return deg;
        }

        private string Obs()
        {
            Vector2 b = bodyRb.position;
            Vector2 v = bodyRb.velocity;
            Vector2 tip = pc.tip.position;
            float progress = 0f;
            if (spline != null)
            {
                float tf = spline.GetNearestPointTF(new Vector3(b.x, b.y, pc.tip.position.z));
                progress = spline.TFToDistance(tf);
            }
            // 「鎚頭有沒有碰到」和身體探測線一律用舊的偵測方式（DefaultRaycastLayers），
            // 舊模型看到的才會和訓練時一樣；小地圖與鎚頭探測線才用 terrainMask（可含所有圖層）
            int legacyMask = Physics2D.DefaultRaycastLayers & ~playerLayersMask;
            bool touch = hammerCol != null && hammerCol.IsTouchingLayers(legacyMask);

            StringBuilder sb = new StringBuilder(512);
            sb.Append("OBS");
            Add(sb, b.x); Add(sb, b.y); Add(sb, v.x); Add(sb, v.y);
            Add(sb, Wrap(bodyRb.rotation)); Add(sb, bodyRb.angularVelocity);
            Add(sb, Wrap(pc.hj.jointAngle)); Add(sb, pc.hj.jointSpeed);
            Add(sb, pc.sj.jointTranslation); Add(sb, pc.sj.jointSpeed);
            Add(sb, tip.x - b.x); Add(sb, tip.y - b.y); Add(sb, touch ? 1f : 0f);
            Add(sb, progress); Add(sb, Time.time - episodeStart);

            bool oldTrig = Physics2D.queriesHitTriggers;
            Physics2D.queriesHitTriggers = false;
            for (int i = 0; i < nRays; i++)
            {
                float a = 2f * Mathf.PI * i / nRays;
                Vector2 dir = new Vector2(Mathf.Cos(a), Mathf.Sin(a));
                RaycastHit2D hit = Physics2D.Raycast(b, dir, rayLen, legacyMask);
                Add(sb, hit.collider != null ? hit.distance / rayLen : 1f);
                rayHit[i] = hit.collider != null;
                rayEnd[i] = rayHit[i] ? hit.point : b + dir * rayLen;
            }
            if (useMap)
            {
                // 小地圖：由上往下、由左往右，一格一格看有沒有地形（世界座標對齊，不跟著身體轉）
                int n = Mathf.RoundToInt(mapSize / mapCell);
                Vector2 box = new Vector2(mapCell * 0.95f, mapCell * 0.95f);
                for (int r = 0; r < n; r++)
                {
                    float cy = b.y + mapSize / 2f - (r + 0.5f) * mapCell;
                    for (int c = 0; c < n; c++)
                    {
                        float cx = b.x - mapSize / 2f + (c + 0.5f) * mapCell;
                        Add(sb, Physics2D.OverlapBox(new Vector2(cx, cy), box, 0f, terrainMask) != null ? 1f : 0f);
                    }
                }
                // 鎚頭探測線：鎚頭附近哪裡有東西可以勾
                for (int i = 0; i < tipRays; i++)
                {
                    float a = 2f * Mathf.PI * i / tipRays;
                    RaycastHit2D hit = Physics2D.Raycast(tip, new Vector2(Mathf.Cos(a), Mathf.Sin(a)), tipRayLen, terrainMask);
                    Add(sb, hit.collider != null ? hit.distance / tipRayLen : 1f);
                }
            }
            Physics2D.queriesHitTriggers = oldTrig;
            return sb.ToString();
        }

        // ------------------------------------------------------------------ 白點（截圖會一起拍進去）
        private void OnGUI()
        {
            if (!Active || !showDots || pc == null || Event.current.type != EventType.Repaint) return;
            Camera cam = Camera.main;
            if (cam == null) return;
            if (dotTex == null) dotTex = MakeDot(64);
            Color old = GUI.color;
            for (int i = 0; i < nRays; i++)
            {
                Vector3 s = cam.WorldToScreenPoint(new Vector3(rayEnd[i].x, rayEnd[i].y, pc.tip.position.z));
                if (s.z < 0) continue;
                float a = attn[i];
                // 打到地形：白點，越受注意越大越亮；沒打到（6 公尺內是空的）：小小的淡點
                float size = rayHit[i] ? 6f + 16f * a : 4f;
                GUI.color = rayHit[i] ? new Color(1f, 1f, 1f, 0.4f + 0.6f * a) : new Color(1f, 1f, 1f, 0.25f);
                GUI.DrawTexture(new Rect(s.x - size / 2f, Screen.height - s.y - size / 2f, size, size), dotTex);
            }
            GUI.color = old;
        }

        private static void Add(StringBuilder sb, float x)
        {
            sb.Append(' ');
            sb.Append(x.ToString("R", Inv));
        }
    }

    [HarmonyPatch(typeof(Saviour), "SaveGameNow")]
    internal static class BridgeNoSavePatch
    {
        private static bool Prefix() { return !BridgePlugin.Active; }
    }

    [HarmonyPatch(typeof(Rewired.Player), "GetAxis", new Type[] { typeof(string) })]
    internal static class BridgeAxisPatch
    {
        private static void Postfix(string __0, ref float __result)
        {
            if (!BridgePlugin.Active || !BridgePlugin.Inject) return;
            if (__0 == "mouseX") __result = BridgePlugin.InjectX;
            else if (__0 == "mouseY") __result = BridgePlugin.InjectY;
        }
    }
}
