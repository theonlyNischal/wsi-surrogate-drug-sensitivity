#!/usr/bin/env python
"""
FT step 4 -- the authorised 90-run primary queue: manifest, persistent controller, status.

  python -I code/ft_04_queue.py init   --gpu-uuid GPU-xxxx --min-free-gb G   (once; after Phase 0 passes)
  python -I code/ft_04_queue.py run                                         (controller; run inside tmux)
  python -I code/ft_04_queue.py status [--json]
  python -I code/ft_04_queue.py stop [--now]

Authorised runs ONLY (project_crash_recovery / supervisor instruction, 27 Nov 2026):
  Queue A  UNI   disjoint + exposed     5 folds x 3 seeds x 2 = 30
  Queue B  UNI   exposed_shuffled       5 folds x 3 seeds x 1 = 15
  Queue C  UNI2-h disjoint, exposed, exposed_shuffled  5 x 3 x 3 = 45      total 90
Nothing else can be added: `init` writes exactly these rows and refuses to run twice.

Layout (OUT = outputs/ft_server):
  queue/run_manifest.csv   one row per run (run_id, queue, encoder, arm, fold, seed)
  queue/queue_meta.json    frozen: code commit, GPU UUID, input hashes, pip-freeze hash, Phase 0 result hash
  queue/events.jsonl       append-only history of every transition
  queue/controller.lock    flock held by the single live controller (no duplicate controllers)
  queue/current.json       the job now running (run_id, attempt, pid)
  queue/STOP               if present the controller exits after the current job (or now, see stop)
  queue/HALTED             written when a scientific/implementation check fails; the queue stops
  runs/<run_id>/           the one valid attempt (never overwritten)
  attempts/<run_id>/attempt_<n>/  earlier failed or interrupted attempts, kept (never deleted)
  logs/<run_id>.attempt<n>.log

Rules: success = ft_05 verification passed (never an exit code or printed message). A validated run is
never repeated. Retries only for technical failures (exit 1 / signal), same frozen configuration, from
scratch, at most MAX_ATTEMPTS per run; user-requested stops are not counted. Non-finite loss (3),
config/precision violation (4), trainer self-check failure (5) or a failed ft_05 verification HALT the
whole queue for a human decision. The controller never changes batch, epochs, precision, tiles or
architecture, never selects another GPU and waits (does not start) while the designated GPU lacks
the required free memory.
"""
import argparse, fcntl, json, os, shutil, signal, subprocess, sys, time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ft_common as C  # noqa: E402

OUT = C.PROJ / "outputs/ft_server"
Q = OUT / "queue"
MAX_ATTEMPTS = 3
POLL_S = 300
PY = sys.executable
TRAINER = C.PROJ / "code/ft_03_pretrain.py"
VERIFIER = C.PROJ / "code/ft_05_verify_run.py"


def manifest_rows():
    rows = []
    for seed in C.FROZEN["seeds"]:
        for f in C.FROZEN["folds"]:
            for arm in ("disjoint", "exposed"):
                rows.append(("A", "uni", arm, f, seed))
    for seed in C.FROZEN["seeds"]:
        for f in C.FROZEN["folds"]:
            rows.append(("B", "uni", "exposed_shuffled", f, seed))
    for seed in C.FROZEN["seeds"]:
        for f in C.FROZEN["folds"]:
            for arm in ("disjoint", "exposed", "exposed_shuffled"):
                rows.append(("C", "uni2h", arm, f, seed))
    m = pd.DataFrame(rows, columns=["queue", "encoder", "arm", "fold", "seed"])
    m.insert(0, "run_id", [f"{e}_{a}_f{f}_s{s}" for _, e, a, f, s in rows])
    assert len(m) == 90 and m.run_id.is_unique and (m.queue.value_counts().to_dict() == {"C": 45, "A": 30, "B": 15})
    return m


def event(**kw):
    Q.mkdir(parents=True, exist_ok=True)
    with open(Q / "events.jsonl", "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **kw}) + "\n")


def gpu_query(uuid):
    out = subprocess.run(["nvidia-smi", f"--id={uuid}", "--query-gpu=uuid,index,name,memory.total,memory.used,memory.free,utilization.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60)
    if out.returncode != 0 or not out.stdout.strip():
        raise RuntimeError(f"nvidia-smi cannot see GPU {uuid}: {out.stderr.strip()}")
    u, i, n, tot, used, free, util = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
    return {"uuid": u, "index": int(i), "name": n, "total_mb": int(tot), "used_mb": int(used), "free_mb": int(free), "util": util}


def phase0_record():
    p = OUT / "phase0/phase0_result.json"
    if not p.exists():
        return None, None
    return json.loads(p.read_text()), C.sha256(p)


def cmd_init(a):
    if (Q / "run_manifest.csv").exists():
        raise SystemExit("queue already initialised; refusing to overwrite (see outputs/ft_server/queue/)")
    code = C.code_version()
    if not code["clean"]:
        raise SystemExit(f"code tree not clean: {code}")
    C.assert_server_tmpdir(code)
    p0, p0_sha = phase0_record()
    if not p0 or not p0.get("pass"):
        raise SystemExit("Phase 0 has not passed (outputs/ft_server/phase0/phase0_result.json); queue not initialised")
    if p0["code"]["commit"] != code["commit"]:
        raise SystemExit(f"Phase 0 passed on commit {p0['code']['commit']}, current code is {code['commit']}; rerun Phase 0")
    if p0.get("gpu_uuid") != a.gpu_uuid:
        raise SystemExit(f"Phase 0 ran on {p0.get('gpu_uuid')}, not on {a.gpu_uuid}; the same GPU must be used throughout")
    g = gpu_query(a.gpu_uuid)
    freeze = OUT / "env/pip_freeze.txt"
    if not freeze.exists():
        raise SystemExit("missing outputs/ft_server/env/pip_freeze.txt (run scripts/server_setup.sh)")
    inputs = {"slides_csv": C.sha256(C.PROJ / "manifests/slides.csv")}
    for e in ("uni", "uni2h"):
        inputs[f"feature_manifest_{e}"] = C.sha256(C.feature_manifest_path(e))
    for f in C.FROZEN["folds"]:
        inputs[f"pools_fold{f}"] = C.sha256(C.E4 / f"fold{f}/pools.csv")
        inputs[f"rna_fold{f}"] = C.sha256(C.E4 / f"fold{f}/rna_minmax.npy")
    Q.mkdir(parents=True, exist_ok=True)
    m = manifest_rows()
    m.to_csv(Q / "run_manifest.csv", index=False)
    meta = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "code_commit": code["commit"], "code": code,
            "gpu_uuid": g["uuid"], "gpu_index_at_init": g["index"], "gpu_name": g["name"], "min_free_gb": a.min_free_gb,
            "workers": a.workers, "frozen_config": C.FROZEN, "inputs": inputs, "pip_freeze_sha256": C.sha256(freeze),
            "phase0_result_sha256": p0_sha, "run_manifest_sha256": C.sha256(Q / "run_manifest.csv"), "n_runs": len(m),
            "python": PY}
    (Q / "queue_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    event(kind="init", n_runs=len(m), gpu=g["uuid"], commit=code["commit"])
    print(f"queue initialised: {len(m)} runs, GPU {g['uuid']} ({g['name']}), commit {code['commit']}")


def load_queue():
    if not (Q / "queue_meta.json").exists():
        raise SystemExit("queue not initialised")
    meta = json.loads((Q / "queue_meta.json").read_text())
    m = pd.read_csv(Q / "run_manifest.csv")
    if C.sha256(Q / "run_manifest.csv") != meta["run_manifest_sha256"]:
        raise SystemExit("run_manifest.csv changed since init")
    return m, meta


def run_verified(run_id):
    v = OUT / "runs" / run_id / "verified.json"
    if not v.exists():
        return False
    r = json.loads(v.read_text())
    rm = OUT / "runs" / run_id / "run_meta.json"
    return bool(r.get("pass")) and rm.exists() and r.get("run_meta_sha256") == C.sha256(rm)


def attempts_of(run_id):
    d = OUT / "attempts" / run_id
    return sorted(d.glob("attempt_*")) if d.exists() else []


def counted_attempts(run_id):
    n = 0
    for d in attempts_of(run_id):
        info = d / "attempt_info.json"
        if not (info.exists() and json.loads(info.read_text()).get("stopped_by_user")):
            n += 1
    return n


def archive_attempt(run_id, reason, stopped_by_user=False):
    src = OUT / "runs" / run_id
    k = len(attempts_of(run_id)) + 1
    dst = OUT / "attempts" / run_id / f"attempt_{k}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    (dst / "attempt_info.json").write_text(json.dumps({"reason": reason, "stopped_by_user": stopped_by_user,
                                                        "moved": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
    event(kind="attempt_archived", run_id=run_id, attempt=k, reason=reason, stopped_by_user=stopped_by_user)


def halt(reason, **kw):
    (Q / "HALTED").write_text(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "reason": reason, **kw}, indent=2) + "\n")
    event(kind="halt", reason=reason, **kw)
    print(f"QUEUE HALTED: {reason}", file=sys.stderr)
    sys.exit(2)


def cmd_run(a):
    m, meta = load_queue()
    lock = open(Q / "controller.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("another controller holds queue/controller.lock; not starting a duplicate")
    if (Q / "HALTED").exists():
        raise SystemExit(f"queue is HALTED: {(Q / 'HALTED').read_text()}  (a human decision is required)")
    code = C.code_version()
    if not code["clean"] or code["commit"] != meta["code_commit"]:
        halt("code differs from the frozen queue commit", code=code)
    try:
        C.assert_server_tmpdir(code)
    except RuntimeError as e:
        raise SystemExit(str(e))
    if C.sha256(OUT / "env/pip_freeze.txt") != meta["pip_freeze_sha256"]:
        halt("environment freeze file changed")
    live = subprocess.run([PY, "-m", "pip", "freeze", "--all"], capture_output=True, text=True).stdout
    if C.sha256_bytes(live.encode()) != meta["pip_freeze_sha256"]:
        halt("installed packages differ from the frozen environment")
    if a.clear_stop:
        (Q / "STOP").unlink(missing_ok=True)
    event(kind="controller_start", pid=os.getpid())
    adopt_orphan_trainer()
    while not run_pass(m, meta):
        pass
    event(kind="queue_complete", verified=int(sum(run_verified(x) for x in m.run_id)), total=len(m))
    print("controller: every manifest row has a verified run")


def run_pass(m, meta):
    """One pass over the manifest. Returns True when every row is verified; False to start another
    pass (after a technical failure, so the failed run is retried from scratch). Exits on STOP/HALT."""
    for r in m.itertuples():
        if (Q / "STOP").exists():
            event(kind="controller_stop", reason="STOP file"); print("STOP file present; controller exits"); sys.exit(0)
        if run_verified(r.run_id):
            continue
        rd = OUT / "runs" / r.run_id
        if rd.exists():
            # an earlier attempt that did not end verified: if it has run_meta, verify it now first
            if (rd / "run_meta.json").exists() and not (rd / "failure.json").exists() and verify(r.run_id, meta) == 0:
                event(kind="done", run_id=r.run_id, note="verified after controller restart"); continue
            if (rd / "run_meta.json").exists() and not (rd / "failure.json").exists():
                halt("completed run failed verification", run_id=r.run_id)
            if (rd / "failure.json").exists():
                fj = json.loads((rd / "failure.json").read_text())
                if fj.get("exit_code") in (C.EXIT_NONFINITE, C.EXIT_CONFIG, C.EXIT_VERIFY):
                    halt(f"trainer exit {fj['exit_code']} found at controller start (non-technical failure)", run_id=r.run_id)
            stopped = (rd / "stopped_by_user").exists()
            archive_attempt(r.run_id, "incomplete or failed attempt found at controller start", stopped_by_user=stopped)
        if counted_attempts(r.run_id) >= MAX_ATTEMPTS:
            halt("maximum technical attempts reached", run_id=r.run_id)
        while True:   # wait for the designated GPU; never switch GPU
            g = gpu_query(meta["gpu_uuid"])
            if g["free_mb"] >= meta["min_free_gb"] * 1024:
                break
            event(kind="wait_gpu", run_id=r.run_id, free_mb=g["free_mb"], need_mb=meta["min_free_gb"] * 1024)
            for _ in range(POLL_S // 10):
                if (Q / "STOP").exists():
                    event(kind="controller_stop", reason="STOP file while waiting"); sys.exit(0)
                time.sleep(10)
        k = len(attempts_of(r.run_id)) + 1
        log = OUT / "logs" / f"{r.run_id}.attempt{k}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=meta["gpu_uuid"], PYTHONHASHSEED="0")
        cmd = [PY, "-I", str(TRAINER), "--encoder", r.encoder, "--fold", str(r.fold), "--arm", r.arm,
               "--seed", str(r.seed), "--out", str(rd), "--run-id", r.run_id, "--workers", str(meta["workers"]),
               "--expect-gpu-uuid", meta["gpu_uuid"]]
        t0, m0 = time.time(), time.monotonic()
        with open(log, "w") as lf:
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=C.PROJ, start_new_session=True)
            (Q / "current.json").write_text(json.dumps({"run_id": r.run_id, "attempt": k, "pid": p.pid, "start": t0,
                                                        "log": str(log.relative_to(C.PROJ))}) + "\n")
            event(kind="start", run_id=r.run_id, attempt=k, pid=p.pid, free_mb=g["free_mb"])
            rc = p.wait()
        (Q / "current.json").unlink(missing_ok=True)
        dur = round(time.monotonic() - m0)
        event(kind="exit", run_id=r.run_id, attempt=k, rc=rc, seconds=dur)
        if rc == C.EXIT_OK:
            if verify(r.run_id, meta) == 0:
                event(kind="done", run_id=r.run_id, seconds=dur)
                continue
            halt("trainer exited 0 but verification failed", run_id=r.run_id)
        if rc in (C.EXIT_NONFINITE, C.EXIT_CONFIG, C.EXIT_VERIFY):
            halt(f"trainer exit {rc} (non-technical failure; see failure.json)", run_id=r.run_id, log=str(log))
        stopped = (rd / "stopped_by_user").exists()
        archive_attempt(r.run_id, f"technical failure rc={rc}", stopped_by_user=stopped)
        if stopped:
            event(kind="controller_stop", reason="stop --now"); sys.exit(0)
        if counted_attempts(r.run_id) >= MAX_ATTEMPTS:
            halt("maximum technical attempts reached", run_id=r.run_id)
        return False   # retry the same run from scratch on the next pass; verified runs are skipped
    return all(run_verified(x) for x in m.run_id)


def verify(run_id, meta):
    rc = subprocess.run([PY, "-I", str(VERIFIER), "--run-dir", str(OUT / "runs" / run_id),
                         "--manifest", str(Q / "run_manifest.csv"), "--queue-meta", str(Q / "queue_meta.json")],
                        capture_output=True, text=True, cwd=C.PROJ)
    event(kind="verify", run_id=run_id, rc=rc.returncode, out=rc.stdout.strip()[-2000:], err=rc.stderr.strip()[-2000:])
    return rc.returncode


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def own_trainer(pid):
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().decode().replace("\0", " ")
        return "ft_03_pretrain.py" in cmd and Path(f"/proc/{pid}").stat().st_uid == os.getuid() and str(C.PROJ) in cmd
    except OSError:
        return False


def adopt_orphan_trainer():
    """A trainer runs in its own session, so it can outlive a controller that was killed. A new
    controller must never start a second job (or archive the live run directory) while that trainer
    is still running: it waits for it to exit; the run is then verified or archived as usual."""
    cj = Q / "current.json"
    if not cj.exists():
        return
    cur = json.loads(cj.read_text())
    if pid_alive(cur["pid"]) and own_trainer(cur["pid"]):
        event(kind="adopt_wait", run_id=cur["run_id"], pid=cur["pid"])
        print(f"controller: trainer pid {cur['pid']} ({cur['run_id']}) from a previous controller is still running; waiting for it")
        while pid_alive(cur["pid"]) and own_trainer(cur["pid"]):
            if (Q / "STOP").exists():
                event(kind="controller_stop", reason="STOP file while waiting for orphan trainer"); sys.exit(0)
            time.sleep(30)
        event(kind="adopt_exit", run_id=cur["run_id"], pid=cur["pid"])
    cj.unlink(missing_ok=True)


def last_epoch_record(log_path):
    """Last per-epoch JSON line the trainer printed (facts from the log, not a status claim)."""
    try:
        lines = Path(log_path).read_text(errors="replace").splitlines()
    except OSError:
        return {}
    for ln in reversed(lines):
        if ln.startswith('{"epoch"'):
            try:
                return json.loads(ln)
            except ValueError:
                return {}
    return {}


def controller_alive():
    if not (Q / "controller.lock").exists():
        return False
    with open(Q / "controller.lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(f, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True


def cmd_status(a):
    p0, _ = phase0_record()
    lines = [f"output dir     : {OUT}"]
    lines.append(f"phase 0        : {'PASSED' if p0 and p0.get('pass') else ('FAILED' if p0 else 'not run')}"
                 + (f" (commit {p0['code']['commit'][:10]}, GPU {p0.get('gpu_uuid')})" if p0 else ""))
    if p0 and not p0.get("pass"):
        failed = [t["test"] for t in p0.get("tests", []) if t.get("required") and not t.get("pass")]
        lines.append(f"phase 0 failed : {'; '.join(failed)[:400]}")
    if not (Q / "queue_meta.json").exists():
        lines.append("current phase  : " + ("Phase 0 passed; queue not yet initialised" if p0 and p0.get("pass")
                                             else "Phase 0 (primary queue blocked until it passes)"))
        lines.append("queue          : not initialised (0/90 launched)")
        du = shutil.disk_usage(OUT if OUT.exists() else C.PROJ)
        lines.append(f"disk free      : {du.free / 1e9:.1f} GB of {du.total / 1e9:.1f} GB")
        print("\n".join(lines)); return
    m, meta = load_queue()
    lines.append(f"code commit    : {meta['code_commit']}   (current tree: {C.code_version()['commit']})")
    cur = json.loads((Q / "current.json").read_text()) if (Q / "current.json").exists() else None
    st = []
    for r in m.itertuples():
        rd = OUT / "runs" / r.run_id
        if run_verified(r.run_id):
            mm = json.loads((rd / "run_meta.json").read_text())
            st.append(("done", r, mm["resources"]["runtime_s"], mm["resources"].get("peak_alloc_gb")))
        elif cur and cur["run_id"] == r.run_id and pid_alive(cur["pid"]):
            st.append(("running", r, None, None))
        elif (rd / "failure.json").exists() or attempts_of(r.run_id):
            st.append(("failed" if (rd / "failure.json").exists() else "pending(retry)", r, None, None))
        elif rd.exists() and (rd / "run_meta.json").exists():
            st.append(("unverified", r, None, None))
        else:
            st.append(("pending", r, None, None))
    cnt = pd.Series([s[0] for s in st]).value_counts().to_dict()
    lines.append(f"runs (of {len(m)}) : " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())))
    for qn in "ABC":
        sub = [s for s in st if s[1].queue == qn]
        lines.append(f"  queue {qn}      : {sum(s[0] == 'done' for s in sub)}/{len(sub)} verified")
    lines.append(f"controller     : {'ALIVE' if controller_alive() else 'not running'}"
                 + ("   HALTED: " + json.loads((Q / 'HALTED').read_text())['reason'] if (Q / 'HALTED').exists() else "")
                 + ("   STOP requested" if (Q / "STOP").exists() else ""))
    n_done = sum(s[0] == "done" for s in st)
    lines.insert(1, "current phase  : " + ("primary queue COMPLETE (all 90 verified)" if n_done == len(m) else
                                          "primary queue HALTED" if (Q / "HALTED").exists() else "primary queue"))
    if cur:
        prog = OUT / "runs" / cur["run_id"] / "progress.json"
        pr = json.loads(prog.read_text()) if prog.exists() else {}
        row = m[m.run_id == cur["run_id"]].iloc[0]
        ep = last_epoch_record(C.PROJ / cur["log"])
        lines.append(f"current        : {cur['run_id']} (queue {row.queue}, {row.encoder}, fold {row.fold}, seed {row.seed}, arm {row.arm}) "
                     f"attempt {cur['attempt']} pid {cur['pid']} ({'alive' if pid_alive(cur['pid']) else 'DEAD'})")
        lines.append(f"  progress     : last finished epoch {pr.get('epoch', '-')} of 0..{pr.get('epochs', 100) - 1}; "
                     f"running {round((time.time() - cur['start']) / 60)} min; log {cur['log']}")
        if ep:
            lines.append(f"  last epoch   : loss {ep.get('loss_mean')}, rank {ep.get('rank_raw')}, {ep.get('sec')} s "
                         f"(data wait {ep.get('data_wait_sec')} s); run peak GPU alloc {ep.get('peak_alloc_gb')} GB, "
                         f"reserved {ep.get('peak_reserved_gb')} GB")
    try:
        g = gpu_query(meta["gpu_uuid"])
        lines.append(f"GPU            : {g['name']} {g['uuid']} index {g['index']}: used {g['used_mb']} MB / {g['total_mb']} MB, "
                     f"free {g['free_mb']} MB, util {g['util']}%")
    except Exception as e:  # noqa: BLE001
        lines.append(f"GPU            : query failed ({e})")
    done = [s for s in st if s[0] == "done"]
    if done:
        rt = pd.Series([s[2] for s in done]) / 60
        lines.append(f"runtime/model  : median {rt.median():.1f} min (min {rt.min():.1f}, max {rt.max():.1f}); "
                     f"peak GPU alloc max {max(s[3] or 0 for s in done):.2f} GB")
    du = shutil.disk_usage(OUT)
    lines.append(f"disk free      : {du.free / 1e9:.1f} GB of {du.total / 1e9:.1f} GB")
    errs = [json.loads(l) for l in open(Q / "events.jsonl")] if (Q / "events.jsonl").exists() else []
    bad = [e for e in errs if e["kind"] in ("halt", "attempt_archived") or (e["kind"] == "exit" and e["rc"] != 0)]
    if bad:
        lines.append(f"last error     : {json.dumps(bad[-1])[:400]}")
    print("\n".join(lines))
    if a.json:
        print(json.dumps([{"run_id": s[1].run_id, "status": s[0], "runtime_s": s[2]} for s in st]))


def cmd_stop(a):
    (Q / "STOP").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
    event(kind="stop_requested", now=a.now)
    print("STOP file written: the controller exits after the current run")
    if a.now and (Q / "current.json").exists():
        cur = json.loads((Q / "current.json").read_text())
        if pid_alive(cur["pid"]) and own_trainer(cur["pid"]):
            (OUT / "runs" / cur["run_id"] / "stopped_by_user").write_text("stop --now\n")
            os.killpg(cur["pid"], signal.SIGTERM)       # own process group only (start_new_session)
            print(f"SIGTERM sent to this project's trainer pid {cur['pid']} ({cur['run_id']}); it will be rerun from scratch")
        else:
            print("current.json does not point to a live trainer of this project; nothing signalled")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    i = sp.add_parser("init"); i.add_argument("--gpu-uuid", required=True); i.add_argument("--min-free-gb", type=float, required=True)
    i.add_argument("--workers", type=int, default=8)
    r = sp.add_parser("run"); r.add_argument("--clear-stop", action="store_true")
    s = sp.add_parser("status"); s.add_argument("--json", action="store_true")
    t = sp.add_parser("stop"); t.add_argument("--now", action="store_true")
    a = ap.parse_args()
    {"init": cmd_init, "run": cmd_run, "status": cmd_status, "stop": cmd_stop}[a.cmd](a)
