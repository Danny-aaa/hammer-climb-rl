// HammerClimbSplinedump — 把遊戲的路線曲線取樣存成 CSV（一次性的分析工具）
//
// 只在 BepInEx\config\hammerclimb_splinedump.flag 存在時動作（要搭配 bench 模組的 flag 一起用，
// bench 會擋存檔、自動按 Continue）。進到遊戲後，沿著路線每 0.25 公尺取一個點，
// 寫到 BepInEx\hc_spline.csv（距離, x, y），然後關掉遊戲。

using System.Globalization;
using System.IO;
using System.Text;
using BepInEx;
using FluffyUnderware.Curvy;
using HarmonyLib;
using UnityEngine;

namespace HammerClimb
{
    [BepInPlugin("dev.hammerclimb.splinedump", "HammerClimbSplinedump", "0.1.0")]
    public class SplineDumpPlugin : BaseUnityPlugin
    {
        private bool active;
        private float waitUntil = -1f;

        private void Awake()
        {
            active = File.Exists(Path.Combine(Paths.ConfigPath, "hammerclimb_splinedump.flag"));
        }

        private void Update()
        {
            if (!active) return;
            ProgressMeter pm = FindObjectOfType<ProgressMeter>();
            if (pm == null) return;
            if (waitUntil < 0f) { waitUntil = Time.realtimeSinceStartup + 3f; return; }
            if (Time.realtimeSinceStartup < waitUntil) return;
            CurvySpline spline = Traverse.Create(pm).Field("spline").GetValue<CurvySpline>();
            float len = spline.Length;
            StringBuilder sb = new StringBuilder();
            sb.Append("dist,x,y\n");
            CultureInfo inv = CultureInfo.InvariantCulture;
            for (float d = 0f; d <= len; d += 0.25f)
            {
                float tf = spline.DistanceToTF(d);
                Vector3 p = spline.Interpolate(tf);
                sb.Append(d.ToString("F2", inv)).Append(',').Append(p.x.ToString("F3", inv)).Append(',')
                  .Append(p.y.ToString("F3", inv)).Append('\n');
            }
            File.WriteAllText(Path.Combine(Paths.BepInExRootPath, "hc_spline.csv"), sb.ToString());
            Logger.LogInfo("路線已取樣：長度 " + len);
            active = false;
            Application.Quit();
        }
    }
}
