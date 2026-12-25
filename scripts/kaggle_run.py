"""Runs a list of trainings on the GPUs of a Kaggle session, several per GPU, then the comparisons.

    python scripts/kaggle_run.py <plan> [--per-gpu 2] [--hours 10.5]

plan: pilot   one fold with two encoders on one GPU, to measure memory and time
      encoders          four encoders and DynU-Net on the five folds of BUSI
      shortcut          the network blind to brightness and the one trained with negative images (analysis/quick_tests.py)
      versions          v0, v1 and v2 (analysis/compare_versions.py)
      strong            the strong recipe (analysis/compare_strong.py)
      brisc, ham10000   four encoders on the usual partition
The data are found among the inputs of the notebook. Finished runs are kept in /kaggle/working/results; to continue in a
new session, add the output of the earlier one as an input. No training starts after --hours, and those still running at
MAX_HOURS are stopped, so that the session ends in time to save its output.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT = os.environ.get("KAGGLE_INPUT", "/kaggle/input")
WORK = os.environ.get("KAGGLE_WORK", "/kaggle/working")
MAX_HOURS = 11.5
ENCODERS = ["v0_" + e for e in ("effb4", "resnet50", "convnext", "convnext_dino")]
MARK = {"BUSI": {"normal", "benign", "malignant"}, "BRISC": {"classification_task", "segmentation_task"},
        "HAM10000": {"images", "masks"}}  # the folders that identify a data set


def folds(methods):
    return [("BUSI", m, k) for m in methods for k in range(5)]


PLANS = {"pilot": [("BUSI", "v0_effb4", 0), ("BUSI", "v0_convnext_dino", 0)],
         "encoders": folds(ENCODERS + ["dynunet"]),
         "shortcut": folds(["v0_effb4", "v0_effb4_struct", "v0_effb4_invert", "dynunet"]),
         "versions": folds(["v0_effb4", "v1_effb4", "v2_effb4"]), "strong": folds(["v0_effb4", "v0_effb4_strong"]),
         "brisc": [("BRISC", m, None) for m in ENCODERS], "ham10000": [("HAM10000", m, None) for m in ENCODERS]}


COMPARE = {"shortcut": ["analysis.quick_tests"], "versions": ["analysis.compare_versions", "effb4"],
           "strong": ["analysis.compare_strong"]}  # the others: analysis.compare_encoders


def out_dir(ds, m, k):
    return "results/folds/%s/%s/fold%d" % (ds, m, k) if k is not None else "results/encoders/%s/%s/seed42" % (ds, m)


def link_data(ds):
    dest = os.path.join(ROOT, "data", "raw", ds)
    if os.path.exists(dest):
        return
    for d, sub, _ in os.walk(INPUT, followlinks=True):
        if MARK[ds] <= {s.lower() for s in sub}:
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            os.symlink(d, dest, target_is_directory=True)
            print(ds, "found in", d, flush=True)
            return
    raise SystemExit("%s is not among the inputs of this notebook (Add Input)" % ds)


def restore():
    """results/ of the repository is the output folder; finished runs of earlier sessions are copied into it."""
    keep, link = os.path.join(WORK, "results"), os.path.join(ROOT, "results")
    os.makedirs(keep, exist_ok=True)
    if not os.path.exists(link):
        os.symlink(keep, link, target_is_directory=True)
    n = 0
    for group in ("folds", "encoders"):
        for f in glob.glob(os.path.join(INPUT, "**", "results", group, "**", "results.json"), recursive=True):
            src = os.path.dirname(f)
            dest = os.path.join(keep, src.replace(os.sep, "/").rsplit("/results/", 1)[1])
            if not os.path.isfile(os.path.join(dest, "results.json")):
                shutil.copytree(src, dest, dirs_exist_ok=True)
                n += 1
    print("%d finished runs taken over" % n, flush=True)


def gpus():
    r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    return [l.split(", ") for l in r.stdout.strip().splitlines()]


def run(jobs, slots, start, hours, poll=10.0, apart=20.0):
    """slots: one GPU number per training that may run at the same time. A failed run is tried once more, at the end."""
    os.makedirs(os.path.join(WORK, "logs"), exist_ok=True)
    queue, active, tries, failed, peak = list(jobs), {}, {}, [], {}
    hours_now = lambda: (time.time() - start) / 3600
    while queue or active:
        for s, g in enumerate(slots):
            if s in active or not queue or hours_now() >= hours:
                continue
            job = queue.pop(0)
            tries[job] = tries.get(job, 0) + 1
            name = "_".join(str(x) for x in job if x is not None)
            log = open(os.path.join(WORK, "logs", name + ".log"), "a")
            cmd = [sys.executable, "-u", "train_compared.py", job[0], job[1], "42", out_dir(*job)] + ([] if job[2] is None else [str(job[2])])
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "BTINET_COMPILE": "0", "BTINET_RAM": "1", "OMP_NUM_THREADS": "2",
                   "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
            active[s] = (job, name, subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT), log, time.time())
            print("%5.2f h | GPU %s | start %s" % (hours_now(), g, name), flush=True)
            time.sleep(apart)  # not all at once: reading the data is the peak of the main memory
        if not active:
            break
        time.sleep(poll)
        for g in gpus():
            peak[g[0]] = max(peak.get(g[0], 0), int(g[2]))
        for s, (job, name, p, log, t) in list(active.items()):
            if p.poll() is None and hours_now() < MAX_HOURS:
                continue
            stopped = p.poll() is None
            if stopped:
                p.kill()
                p.wait()
            log.close()
            del active[s]
            with open(log.name, errors="replace") as f:
                last = [l for l in f.read().splitlines() if l.strip()][-1:]
            ok = os.path.isfile(os.path.join(ROOT, out_dir(*job), "results.json"))
            print("%5.2f h | %s %s in %.1f min | %s" % (hours_now(), "done" if ok else "STOPPED" if stopped else "FAILED", name,
                                                         (time.time() - t) / 60, " ".join(last)[:200]), flush=True)
            if not ok and not stopped:
                (queue if tries[job] < 2 else failed).append(job)
    print("highest memory in use per GPU (MiB):", peak, flush=True)
    return failed


def pack():
    """results.zip: everything except the weights, small enough to download."""
    with zipfile.ZipFile(os.path.join(WORK, "results.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for top in ("results", "logs"):
            for d, _, files in os.walk(os.path.join(WORK, top)):
                for f in files:
                    if not f.endswith(".pt"):
                        z.write(os.path.join(d, f), os.path.relpath(os.path.join(d, f), WORK))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("plan", choices=PLANS)
    p.add_argument("--per-gpu", type=int, default=2)
    p.add_argument("--hours", type=float, default=10.5)
    a = p.parse_args()
    start = time.time()
    os.chdir(ROOT)
    jobs = PLANS[a.plan]
    ds = jobs[0][0]
    restore()
    link_data(ds)
    # once, before the trainings: they would otherwise all write the same cache and download the same weights
    methods = list(dict.fromkeys(j[1] for j in jobs))
    subprocess.run([sys.executable, "-c", "from btinet import data; from methods import multitask as m\n"
                    "print(len(data.load_dataset(%r)['FILES']), 'images')\n"
                    "for k in %r: m.build(k, 3)" % (ds, methods)], check=True)
    cards = gpus()
    if not cards:
        raise SystemExit("no GPU: choose Accelerator, GPU T4 x2")
    print("GPUs:", cards, flush=True)
    if a.plan == "pilot":
        cards = cards[:1]
    slots = [g[0] for _ in range(a.per_gpu) for g in cards]
    todo = [j for j in jobs if not os.path.isfile(os.path.join(out_dir(*j), "results.json"))]
    print("%d of %d runs to do, %d at the same time" % (len(todo), len(jobs), len(slots)), flush=True)
    failed = run(todo, slots, start, a.hours)
    left = [j for j in jobs if not os.path.isfile(os.path.join(out_dir(*j), "results.json"))]
    print("runs left: %d %s; failed twice: %s" % (len(left), left, failed), flush=True)
    if a.plan == "pilot":
        return pack()
    analyses = []
    if ds == "BUSI":
        done = [m for m in methods if not any(j[1] == m for j in left)]
        analyses = [["analysis.darkness_test", m] for m in done if not os.path.isfile("results/agreement/BUSI_darkness_%s.json" % m)]
    analyses.append(COMPARE.get(a.plan, ["analysis.compare_encoders"]))
    for c in analyses:
        if (time.time() - start) / 3600 < MAX_HOURS:
            print("\n##### " + " ".join(c), flush=True)
            subprocess.run([sys.executable, "-u", "-m", *c])
    pack()


if __name__ == "__main__":
    main()
