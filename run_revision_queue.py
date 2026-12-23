"""Runs every missing experiment in order; safe to start again after a power cut (finished runs are skipped)."""
import os, subprocess, sys, time, socket
lock = socket.socket()
try: lock.bind(("127.0.0.1", 47653))
except OSError: sys.exit("the queue is already running")
E = dict(os.environ, PYTHONIOENCODING="utf-8", TF_CPP_MIN_LOG_LEVEL="2")
STEPS = [("cnn", "latency"), ("exps", "A"), ("cnn", "detect"), ("cnn", "causal"), ("exps", "H"), ("exps", "B,C,D"), ("exps", "F"),
         ("exps", "E"), ("cnn", "seed1"), ("cnn", "seed2"), ("cnn", "seed3"), ("exps", "H"), ("exps", "G"), ("exps", "C2,C3")]
with open("results_revision/queue.log", "a", encoding="utf-8", buffering=1) as log:
    for kind, a in STEPS:
        if a == "latency" and os.path.exists("results_revision/latency.json"): continue
        if a == "detect" and os.path.exists("results_revision/causal_windows.npz"): continue
        log.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} {kind} {a}\n")
        cmd = [sys.executable, f"revision_{kind}.py"] + ([a] if kind == "cnn" else ["all", a])
        rc = subprocess.run(cmd, stdout=log, stderr=log, env=E).returncode
        log.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} end {kind} {a} exit {rc}\n")
    log.write("ALL STEPS DONE\n")
