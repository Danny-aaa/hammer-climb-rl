"""量這台電腦最多能同時開幾個 Getting Over It 做訓練。

需要：遊戲已裝 BepInEx 和 HammerClimbBench 模組（mod/build.ps1 -Project bench -Install）。
用法：python tools/bench_instances.py --counts 1 2 4 6 8 --scale 16

每一輪：
  1. 建立 flag 檔（內容是加速倍率），讓模組進入測試模式（擋存檔、自動 Continue、一直揮鎚子）
  2. 同時開 N 個遊戲（小視窗），等全部進到遊戲
  3. 量 30 秒：整台電腦 CPU、記憶體、顯卡使用率，加上每個遊戲回報的實際加速倍率
  4. 關掉這 N 個遊戲
最後刪掉 flag 檔，結果存成 JSON。
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import psutil

GAME = Path(r"G:\SteamLibrary\steamapps\common\Getting Over It")
EXE = GAME / "GettingOverIt.exe"
FLAG = GAME / "BepInEx" / "config" / "hammerclimb_bench.flag"
STATS = GAME / "BepInEx" / "hc_bench"
ROOT = Path(__file__).resolve().parent.parent


def gpu_util():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        u, m = out.strip().split(",")
        return float(u), float(m)
    except Exception:
        return None, None


def read_stats(pid):
    p = STATS / f"{pid}.txt"
    if not p.exists():
        return []
    return p.read_text(encoding="utf-8", errors="replace").splitlines()


def parse(line):
    d = {}
    for kv in line.split():
        if "=" in kv:
            k, v = kv.split("=", 1)
            try:
                d[k] = float(v)
            except ValueError:
                pass
    return d


def run_round(n, scale, measure_s, timeout_s=240):
    procs = []
    for i in range(n):
        p = subprocess.Popen([str(EXE), "-screen-fullscreen", "0", "-screen-width", "480",
                              "-screen-height", "270"], cwd=str(GAME))
        procs.append(p)
        time.sleep(2)                      # 錯開啟動，避免同時讀檔卡住
    pids = [p.pid for p in procs]
    print(f"  已啟動 {n} 個：{pids}")

    # 等全部進到遊戲、而且至少回報過一次速度
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        ready = sum(1 for pid in pids if any(l.startswith("t=") for l in read_stats(pid)))
        alive = sum(1 for p in procs if p.poll() is None)
        if ready == n or alive < n:
            break
        time.sleep(3)
    alive = sum(1 for p in procs if p.poll() is None)
    print(f"  {time.time() - t0:.0f} 秒後：進到遊戲 {ready}/{n}，還活著 {alive}/{n}")

    # 量測
    psutil.cpu_percent(None)
    cpu, gpu, gmem = [], [], []
    t1 = time.time()
    while time.time() - t1 < measure_s:
        time.sleep(3)
        cpu.append(psutil.cpu_percent(None))
        u, m = gpu_util()
        if u is not None:
            gpu.append(u); gmem.append(m)
    mem_games = 0
    for p in procs:
        try:
            mem_games += psutil.Process(p.pid).memory_info().rss
        except psutil.Error:
            pass

    per = []
    for pid in pids:
        lines = [parse(l) for l in read_stats(pid) if l.startswith("t=")]
        recent = [d for d in lines[-4:] if "speed" in d]
        if recent:
            per.append(dict(pid=pid,
                            speed=sum(d["speed"] for d in recent) / len(recent),
                            steps_per_s=sum(d["steps_per_s"] for d in recent) / len(recent),
                            fps=sum(d["fps"] for d in recent) / len(recent)))
    for p in procs:
        try:
            p.kill()
        except Exception:
            pass
    for p in procs:
        try:
            p.wait(timeout=20)
        except Exception:
            pass
    time.sleep(5)

    res = dict(n=n, scale=scale, ready=ready, alive=alive,
               cpu_mean=round(sum(cpu) / max(len(cpu), 1), 1), cpu_max=max(cpu) if cpu else None,
               gpu_mean=round(sum(gpu) / len(gpu), 1) if gpu else None,
               gpu_mem_mb=max(gmem) if gmem else None,
               ram_games_gb=round(mem_games / 2**30, 2),
               ram_total_used_pct=psutil.virtual_memory().percent,
               speed_each=[round(x["speed"], 2) for x in per],
               total_steps_per_s=round(sum(x["steps_per_s"] for x in per)),
               fps_each=[round(x["fps"], 1) for x in per])
    print("  " + json.dumps(res, ensure_ascii=False))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", type=int, nargs="+", default=[1, 2, 4, 6, 8])
    ap.add_argument("--scale", type=float, default=16)
    ap.add_argument("--measure", type=int, default=30)
    ap.add_argument("--out", default=str(ROOT / "runs" / "bench_instances.json"))
    args = ap.parse_args()

    if any(p.info["name"] == "GettingOverIt.exe" for p in psutil.process_iter(["name"])):
        raise SystemExit("遊戲已經開著，請先關掉再測")
    STATS.mkdir(parents=True, exist_ok=True)
    FLAG.write_text(str(args.scale), encoding="utf-8")
    results = []
    try:
        for n in args.counts:
            print(f"== 同時開 {n} 個，{args.scale} 倍速 ==")
            for f in STATS.glob("*.txt"):
                f.unlink()
            r = run_round(n, args.scale, args.measure)
            results.append(r)
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
            if r["alive"] < n or r["ready"] < n:
                print("  有遊戲沒進到遊戲或掛掉，停止加量")
                break
    finally:
        FLAG.unlink(missing_ok=True)
        for p in psutil.process_iter(["name"]):
            if p.info["name"] == "GettingOverIt.exe":
                p.kill()
    print("結果存在", args.out)


if __name__ == "__main__":
    main()
