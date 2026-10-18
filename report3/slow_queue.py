"""Sequential GPU queue for report3/slow.py: every job runs under `flock /tmp/r3_gpu.lock` (one GPU job at a time across agents);
budgeted trajectory jobs (exit code 3 = not finished) are re-queued at the end so other agents' jobs interleave.
python report3/slow_queue.py <jobs.txt>   (one job per line: arguments to slow.py; lines starting with # ignored; the file is re-read
                                          after every job, finished lines are recorded in <jobs.txt>.done)"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.expanduser("~/venvs/ttnrd/bin/python")
jobs_fn = sys.argv[1]
done_fn = jobs_fn + ".done"
env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_DEFAULT_MATMUL_PRECISION="highest")
env.pop("JAX_COMPILATION_CACHE_DIR", None)
skip = {}
while True:
    jobs = [l.strip() for l in open(jobs_fn) if l.strip() and not l.startswith("#")]
    done = set(l.strip() for l in open(done_fn)) if os.path.exists(done_fn) else set()
    todo = [j for j in jobs if j not in done]
    if not todo:
        print(time.strftime("%H:%M:%S"), "queue empty", flush=True)
        break
    # least-recently-run first among unfinished (budgeted jobs rotate)
    todo.sort(key=lambda j: skip.get(j, 0))
    j = todo[0]
    print(time.strftime("%H:%M:%S"), "START", j, flush=True)
    t0 = time.time()
    lock = [] if os.environ.get("SLOW_NOLOCK") else ["flock", "/tmp/r3_gpu.lock"]
    r = subprocess.run(lock + [PY, os.path.join(HERE, "slow.py")] + j.split(), env=env,
                       cwd=os.path.dirname(HERE))
    print(time.strftime("%H:%M:%S"), "END", j, "rc", r.returncode, f"{time.time() - t0:.0f}s", flush=True)
    skip[j] = time.time()
    time.sleep(5)
    if r.returncode == 0:
        with open(done_fn, "a") as f:
            f.write(j + "\n")
    elif r.returncode != 3:
        with open(done_fn, "a") as f:
            f.write(j + "\n")
        print("FAILED (not retried):", j, flush=True)
