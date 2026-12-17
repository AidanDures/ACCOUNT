# Script to run tests with a 60 mimnute timeout. Input script to be run (e.g. ACCOUNT_ablation_learner or CPMpy_master_script
# with a single learner selected) on line 8.

import subprocess, sys

with open("output.txt", "w") as f:
    try:
        subprocess.run([sys.executable, "-u", ""],
                       stdout=f, stderr=subprocess.STDOUT, timeout=3600)
    except subprocess.TimeoutExpired:
        f.write("\nStopped: ran longer than 1 hour\n")
