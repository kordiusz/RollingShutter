"""Repeats the trainings from the thesis with MAE and PSNR logged on BOTH the training and the validation
set (log_full.csv), for the learning curves. Used by notebooks/13_krzywe_uczenia_*.ipynb.

Same settings as the original runs (run_info.json on Drive). Guardrails:
  * writes only to rs_project/runs_krzywe/, never to rs_project/runs/ (find_run() takes the newest run with
    a given name, so new folders there would silently replace the models used by the other notebooks);
  * the original runs are fingerprinted (name, size, mtime) and compared after every job;
  * a short trial of every job on the Colab disk before the real training;
  * finished jobs are skipped, interrupted ones resumed (RAFT: restarted, the old folder is renamed);
  * the result is compared with the original run; a large difference is reported, nothing is overwritten.
"""
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path

CURVE_N = 321            # as many training samples as in the validation set
TOL_DB = 0.7             # allowed difference of the best val PSNR from the original run
UNET = "src/train_unet.py"
RAFT = "src/train_raft.py"

# name: (script, arguments, epochs, job it starts from, original best val_psnr)
JOBS = {
    "unet_200":     (UNET, "--mode plain --bs 16 --lr 3e-4", 200, None, 31.05),
    "autoenkoder":  (UNET, "--mode ae --bs 16 --lr 3e-4", 60, None, 23.27),
    "unet_30":      (UNET, "--mode plain --bs 16 --lr 3e-4", 30, None, 28.45),
    "unet_bez_b":   (UNET, "--mode plain --single --bs 16 --lr 3e-4", 200, None, 26.53),
    "korelacja":    (UNET, "--mode corr --bs 16 --lr 3e-4", 80, None, 31.06),
    "raft_v1":      (RAFT, "--geom v1 --bs 8 --lr 2e-5", 10, None, 34.30),
    "raft_v2":      (RAFT, "--geom v2 --bs 8 --lr 1e-5", 5, ("raft_v1", "--init"), 34.46),
    "glowny_etap1": (UNET, "--mode refine --bs 8 --lr 3e-4", 30, ("raft_v2", "--raft-ckpt"), 35.68),
    "glowny_etap2": (UNET, "--mode refine --raft-lr 1e-5 --bs 8 --lr 1e-4", 10, ("glowny_etap1", "--init"), 35.81),
}
GROUPS = {
    1: ["unet_200", "autoenkoder", "unet_30"],
    2: ["unet_bez_b", "korelacja"],
    3: ["raft_v1", "raft_v2", "glowny_etap1", "glowny_etap2"],
}


def fingerprint(root):
    return {str(p.relative_to(root)): (p.stat().st_size, int(p.stat().st_mtime))
            for p in sorted(Path(root).rglob("*")) if p.is_file()}


def fingerprint_get(root, rel):
    p = Path(root) / rel
    return (p.stat().st_size, int(p.stat().st_mtime)) if p.exists() else None


def check_out(out, protected):
    out, protected = Path(out).resolve(), Path(protected).resolve()
    if out == protected or protected in out.parents or out in protected.parents:
        raise RuntimeError(f"{out} overlaps the original runs {protected}: refusing to write there")


def read_curve(run):
    """Rows of log_full.csv; after a resume the last row of an epoch wins."""
    f = Path(run) / "log_full.csv"
    if not f.exists():
        return []
    rows = {int(r["epoch"]): r for r in csv.DictReader(open(f)) if r["epoch"] and r["val_psnr"]}
    return [rows[e] for e in sorted(rows)]


def finished(run, epochs):
    rows = read_curve(run)
    return bool(rows) and int(rows[-1]["epoch"]) == epochs and (Path(run) / "best.pt").exists()


def check_curve(run, epochs):
    """Every epoch present, every metric of both sets a finite number."""
    rows = read_curve(run)
    if [int(r["epoch"]) for r in rows] != list(range(epochs + 1)):
        return f"epochs in the log: {[int(r['epoch']) for r in rows]}, expected 0-{epochs}"
    for r in rows:
        for k in ("train_mae", "train_psnr", "val_mae", "val_psnr"):
            if not math.isfinite(float(r[k])):
                return f"epoch {r['epoch']}: {k} = {r[k]}"
    return None


def command(name, data, out, workers, epochs, limit=None, resume=None):
    script, args, _, parent, _ = JOBS[name]
    cmd = [sys.executable, script, "--data", str(data), *args.split(), "--epochs", str(epochs),
           "--workers", str(workers), "--out", str(out), "--name", name,
           "--curve-train", str(limit or CURVE_N), "--seed", "0"]
    if parent:
        ck = Path(out) / parent[0] / "best.pt"
        if not ck.exists():
            raise RuntimeError(f"{name} needs {ck}")
        cmd += [parent[1], str(ck)]
    if limit:
        cmd += ["--limit", str(limit)]
    if resume:
        cmd += ["--resume", str(resume)]
    return cmd


def stream(cmd):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()


def trial(group, data, workers, tmp="/content/proba_krzywe"):
    """2 epochs on 32 samples of every job of the group, on the local disk."""
    for name in GROUPS[group]:
        print(f"--- PROBA {name}", flush=True)
        if stream(command(name, data, tmp, workers, 2, limit=32)) != 0:
            raise RuntimeError(f"PROBA NIEUDANA: {name}")
        err = check_curve(Path(tmp) / name, 2)
        if err:
            raise RuntimeError(f"PROBA NIEUDANA: {name}: {err}")
    print("PROBA OK", flush=True)


def run_job(name, data, out, workers, attempts=2):
    script, _, epochs, _, _ = JOBS[name]
    run = Path(out) / name
    for k in range(attempts):
        if finished(run, epochs):
            return True
        last, resume = run / "last.pt", None
        if run.exists() and script == UNET and last.exists() and len(read_curve(run)) > 1:
            resume = last
        elif run.exists():
            run.rename(run.with_name(f"{name}_przerwany_{int(time.time())}"))
        print(f"\n=== START {name} ({epochs} epok, podejscie {k + 1}, wznowienie: {bool(resume)})", flush=True)
        code = stream(command(name, data, out, workers, epochs, resume=resume))
        print(f"=== KONIEC {name}, kod {code}", flush=True)
    return finished(run, epochs)


def report(names, out):
    rows, ok = [], True
    for n in names:
        run, epochs, orig = Path(out) / n, JOBS[n][2], JOBS[n][4]
        err = check_curve(run, epochs) if run.exists() else "brak"
        r = {"run": n, "original": orig}
        if err is None:
            best = max(read_curve(run)[1:], key=lambda x: float(x["val_psnr"]))
            r.update(best_epoch=int(best["epoch"]), val_psnr=round(float(best["val_psnr"]), 2))
            r["diff"] = round(r["val_psnr"] - orig, 2)
            err = None if abs(r["diff"]) <= TOL_DB else f"difference above {TOL_DB} dB"
        r["status"] = err or "OK"
        ok &= err is None
        rows.append(r)
    return rows, ok


def run_group(group, data, runs, out, workers, max_hours=6.0):
    check_out(out, runs)
    Path(out).mkdir(parents=True, exist_ok=True)
    before, t0, failed = fingerprint(runs), time.time(), set()
    for name in GROUPS[group]:
        parent = JOBS[name][3]
        if parent and parent[0] in failed:
            failed.add(name); print(f"POMINIETO {name}: brak {parent[0]}"); continue
        if time.time() - t0 > max_hours * 3600:
            failed.add(name); print(f"POMINIETO {name}: limit czasu {max_hours} h"); continue
        if not run_job(name, data, out, workers):
            failed.add(name)
        changed = lambda: [k for k, v in before.items() if fingerprint_get(runs, k) != v]
        if changed() and (time.sleep(30) or changed()):        # second look: Drive can lag for a moment
            raise RuntimeError("STOP: oryginalne runy zmienily sie w trakcie uczenia, sprawdz folder runs/")
        print("oryginalne runy bez zmian", flush=True)
    rows, ok = report(GROUPS[group], out)
    (Path(out) / f"raport_{group}.json").write_text(json.dumps({"ok": ok, "rows": rows,
                                                                 "hours": round((time.time() - t0) / 3600, 2)}, indent=1))
    for r in rows:
        print(r)
    print("RAPORT:", "WSZYSTKO OK" if ok else "SPRAWDZIC", flush=True)
    return ok
