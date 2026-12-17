# Master script to run experiments on ACCOUNT, ARNOLD, and COUNT-CP with problems from CPMpy library
# Inputs below to toggle which learners to use, which problems to run on, training sizes to use, where to save results, etc.
# Also line 59 change input to 


# INPUTS:

LEARNERS = {                     # name used in file names -> module with my_fit / my_ground
    "arnold": "arnold_learner",
    "countcp":"countcp_learner"
    "account:account_learner"
}
PROBLEMS = ["sudoku","magic","graph","queens","nurses"]
TRAINING_SIZES = [1, 5, 10]      # For our evaluation we only used training size 10
TIMEOUT_SECONDS = 60 * 60        # per run (one learner, one problem, one training size)
HARNESS = "cp2022_experiments.py"  # From COUNT-CP repository 
RESULTS = "results.csv"    # Where to save outputs
LOG_DIR = "logs"


PTYPE = {"graph": 1, "sudoku": 6, "queens": 20, "magic": 21, "nurses": 22}
SCORE_COLUMNS = ["learning_time", "testing_time", "precision", "recall", "ground_precision",
                 "ground_recall", "rule_precision", "rule_recall", "n_learned_ground",
                 "n_target_ground", "learned_consistent", "n_timeouts"]
FIELDS = ["learner", "problem", "training_size", "status", "wall_time_s", "instance_row",
          "instance"] + SCORE_COLUMNS


import csv
import os
import re
import subprocess
import sys
import time

def make_harness_copy(name, module):
    with open(HARNESS, encoding="utf-8") as f:
        src = f.read().replace("\r\n", "\n")
    src, n = re.subn(r"^from \S+ import my_fit, my_ground.*$",
                     f"from {module} import my_fit, my_ground", src, flags=re.M)
    if n != 1:
        raise RuntimeError(f"{HARNESS}: expected one 'from ... import my_fit, my_ground' line, found {n}")
    if module == "arnold_learner":                       # keep the logs short
        src = src.replace(f"from {module} import my_fit, my_ground",
                          f"from {module} import my_fit, my_ground\nimport {module}; {module}.PRINT_ARNOLD = False")
    src = re.sub(r"^\s*import sys; sys\.argv \+=.*$", "", src, flags=re.M)        # testing line
    src = src.replace("mylearner_type_", f"{name}_type_")
    src, n = re.subn(r'(_symbolic_\{symbolic\}\.csv", "w")\)', r'\1, buffering=1)', src)   # write each row at once
    if n != 1:
        raise RuntimeError(f"{HARNESS}: could not find the results CSV 'open' line")
    src, n = re.subn(r"^(\s*)pool = Pool\(processes=len\(iterations\)\)\n\s*pool\.starmap\(experiments, iterations\)",
                     r"\1for _args in iterations:\n\1    experiments(*_args)", src, flags=re.M)
    if n != 1:
        raise RuntimeError(f"{HARNESS}: could not find the Pool / starmap lines")
    src = re.sub(r"^(\s*)(pickle\.dump\(.*\))\s*$", r"\1try:\n\1    \2\n\1except Exception:\n\1    pass",
                 src, flags=re.M)
    src = src.replace('file.split("\\\\")[-1]', "os.path.basename(file)")   # same on Windows, works elsewhere
    src = "import os\n" + src
    path = f""   # path of script for that learner 
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    return path


def done_runs():
    if not os.path.exists(RESULTS):
        return set()
    with open(RESULTS, newline="", encoding="utf-8") as f:
        return {(r["learner"], r["problem"], r["training_size"]) for r in csv.DictReader(f)}


def append(rows):
    new = not os.path.exists(RESULTS)
    with open(RESULTS, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    copies = {name: make_harness_copy(name, module) for name, module in LEARNERS.items()}
    already = done_runs()
    total = len(LEARNERS) * len(PROBLEMS) * len(TRAINING_SIZES)
    k = 0
    for name in LEARNERS:
        for problem in PROBLEMS:
            for size in TRAINING_SIZES:
                k += 1
                if (name, problem, str(size)) in already:
                    print(f"[{k}/{total}] {name} {problem} size {size}: already done, skipped")
                    continue
                out_csv = f"{name}_type_{PTYPE[problem]:02d}_training_size_{size}_symbolic_True.csv"
                if os.path.exists(out_csv):
                    os.remove(out_csv)                  # don't pick up an old file
                log = os.path.join(LOG_DIR, f"{name}_{problem}_size{size}.log")
                print(f"[{k}/{total}] {name} {problem} size {size} ...", end=" ", flush=True)
                start = time.time()
                with open(log, "w", encoding="utf-8") as lf:
                    try:
                        r = subprocess.run([sys.executable, "-u", copies[name], "-exp", problem,
                                            "--training_size", str(size)],
                                           stdout=lf, stderr=subprocess.STDOUT, timeout=TIMEOUT_SECONDS)
                        status = "ok" if r.returncode == 0 else "error"
                    except subprocess.TimeoutExpired:
                        status = "timeout"
                wall = round(time.time() - start, 1)
                base = dict(learner=name, problem=problem, training_size=size, wall_time_s=wall)
                rows = []
                if os.path.exists(out_csv):             # rows written before a timeout/error still count
                    with open(out_csv, newline="", encoding="utf-8") as f:
                        for i, row in enumerate(r for r in csv.DictReader(f) if any(r.values())):
                            rows.append(dict(base, status=status, instance_row=i, instance=row.get("instance"),
                                             **{c: row.get(c) for c in SCORE_COLUMNS}))
                if not rows:
                    rows = [dict(base, status=status)]
                append(rows)
                print(f"{status} ({wall} s, {len(rows)} row(s))", flush=True)
    print(f"\nDone. Results in {RESULTS}; logs in {LOG_DIR}/")


if __name__ == "__main__":
    main()
