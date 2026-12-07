"""job-queue worker: reads skull_model/queue.txt ('case variant' per line, re-read after every job, so jobs can be
appended while running), claims a job with an atomic mkdir, runs it (1 sim), caches the result.
variant 'oracle' = TR through the true slice (+ the K calibration). Run 2 workers max."""
import sys, os, time; sys.path.insert(0, "skull_model")
from core import *
Q = SM / "queue.txt"; CL = SM / "claims"
while True:
    did = False
    for line in Q.read_text().split("\n"):
        if not line.strip() or line.startswith("#"): continue
        c, v = line.split()[:2]
        key = f"{c}__{v}"
        if (CACHE_SM / f"tr_{key}.npy").exists() and (v != "oracle" or (CACHE_SM / f"truth_{c}.npz").exists()): continue
        try: os.mkdir(CL / key)
        except FileExistsError: continue
        t0 = time.time()
        try:
            if v == "oracle": truth_info(c)
            else: run_variant(c, v)
            print(f"{key} done {time.time()-t0:.0f}s", flush=True)
        except Exception as e:
            print(f"{key} FAILED {e!r}", flush=True)
        did = True; break
    if did and "--once" in sys.argv: break
    if not did:
        if (SM / "STOP").exists(): break
        time.sleep(20)
