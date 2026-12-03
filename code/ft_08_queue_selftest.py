#!/usr/bin/env python
"""
FT step 8 -- local simulation test of the persistent queue controller (ft_04), CPU only, no GPU,
no real training. The real controller code runs unchanged; only the trainer and verifier
executables are replaced by stubs, nvidia-smi by a fixed reply and the code-version check by a
fixed commit. Everything is written under outputs/ft_localtest/queue_sim/ (TEST ONLY).

  python -I code/ft_08_queue_selftest.py

Scenarios (each must hold, else exit 1):
  S1 init is refused without a passing Phase 0, on another commit or another GPU; succeeds once;
     a second init is refused; the manifest has exactly the 90 authorised rows
  S2 a technical failure (exit 1) is archived as attempt_1 and retried from scratch; all 90 runs
     end verified; each run was started exactly once more than its technical failures
  S3 a second controller pass over a complete queue starts nothing (validated runs never repeated)
  S4 a second controller is refused while the lock is held (no duplicate controllers)
  S5 a non-finite-loss exit (3) halts the queue; a restarted controller refuses to run while HALTED
  S6 trainer exit 0 with a failing verification halts the queue (exit code never counts as success)
  S7 three technical failures of one run halt the queue (bounded retries, no endless retry loop)
  S8 a failure.json with exit 3 left by a killed controller halts on restart (not retried)
  S9 a still-running trainer left by a killed controller is waited for, not duplicated; its run is
     then verified and counted
"""
import fcntl, json, os, shutil, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ft_common as C  # noqa: E402
import ft_04_queue as Q  # noqa: E402

ROOT = C.PROJ / "outputs/ft_localtest/queue_sim"
STUB = ROOT / "stubs"
COMMIT = "simcommit0000000000000000000000000000000"
UUID = "GPU-sim-0000"

TRAINER_STUB = r'''
import json, os, sys, time
from pathlib import Path
a = sys.argv[1:]
out = Path(a[a.index("--out") + 1]); run_id = a[a.index("--run-id") + 1]
plan = json.loads(Path(os.environ["SIM_PLAN"]).read_text())
cnt_file = Path(os.environ["SIM_PLAN"]).with_name("counts.json")
cnt = json.loads(cnt_file.read_text()) if cnt_file.exists() else {}
k = cnt.get(run_id, 0); cnt[run_id] = k + 1; cnt_file.write_text(json.dumps(cnt))
beh = plan.get(run_id, ["ok"]); b = beh[min(k, len(beh) - 1)]
if out.exists() and any(out.iterdir()):
    sys.exit(4)
out.mkdir(parents=True, exist_ok=True)
if b.startswith("sleep"):
    time.sleep(float(b[5:])); b = "ok"
if b == "ok" or b == "badverify":
    (out / "run_meta.json").write_text(json.dumps({"run_id": run_id, "good": b == "ok"}))
    sys.exit(0)
code = {"tech": 1, "nonfinite": 3}[b]
(out / "failure.json").write_text(json.dumps({"exit_code": code, "error": "simulated " + b}))
sys.exit(code)
'''

VERIFIER_STUB = r'''
import hashlib, json, sys
from pathlib import Path
a = sys.argv[1:]
rd = Path(a[a.index("--run-dir") + 1]); m = rd / "run_meta.json"
ok = m.exists() and json.loads(m.read_text()).get("good") is True
(rd / "verified.json").write_text(json.dumps({"pass": ok, "run_meta_sha256": hashlib.sha256(m.read_bytes()).hexdigest() if m.exists() else None}))
sys.exit(0 if ok else 5)
'''


def setup(name, plan):
    out = ROOT / name
    if out.exists():
        shutil.rmtree(out)
    (out / "phase0").mkdir(parents=True)
    (out / "env").mkdir()
    Q.OUT, Q.Q = out, out / "queue"
    Q.POLL_S = 10
    (out / "plan.json").write_text(json.dumps(plan))
    os.environ["SIM_PLAN"] = str(out / "plan.json")
    return out


def write_phase0(out, ok=True, commit=COMMIT, gpu=UUID):
    (out / "phase0/phase0_result.json").write_text(json.dumps({"pass": ok, "code": {"commit": commit}, "gpu_uuid": gpu, "tests": []}))


def init(out, **kw):
    write_phase0(out, **kw)
    (out / "env/pip_freeze.txt").write_text(LIVE_FREEZE)
    Q.cmd_init(type("A", (), {"gpu_uuid": UUID, "min_free_gb": 1.0, "workers": 0})())


LAST_MSG = [""]


def run_controller():
    LAST_MSG[0] = ""
    try:
        Q.cmd_run(type("A", (), {"clear_stop": False})())
        return 0
    except SystemExit as e:
        if isinstance(e.code, int):
            return e.code
        LAST_MSG[0] = str(e.code)
        return 1


def events(out):
    p = out / "queue/events.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def counts(out):
    p = out / "counts.json"
    return json.loads(p.read_text()) if p.exists() else {}


RESULTS = {}


def check(name, cond, detail=None):
    RESULTS[name] = {"pass": bool(cond), "detail": detail}
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {json.dumps(detail, default=str)[:300] if detail is not None else ''}", flush=True)


def main():
    global LIVE_FREEZE
    ROOT.mkdir(parents=True, exist_ok=True)
    STUB.mkdir(parents=True, exist_ok=True)
    (STUB / "ft_03_pretrain.py").write_text(TRAINER_STUB)       # same basename: own_trainer() recognises it
    (STUB / "ft_05_verify_run.py").write_text(VERIFIER_STUB)
    Q.TRAINER, Q.VERIFIER = STUB / "ft_03_pretrain.py", STUB / "ft_05_verify_run.py"
    Q.gpu_query = lambda uuid: {"uuid": UUID, "index": 0, "name": "SIM", "total_mb": 24564, "used_mb": 0, "free_mb": 24000, "util": "0"}
    C.code_version = lambda: {"source": "sim", "commit": COMMIT, "clean": True}
    LIVE_FREEZE = subprocess.run([Q.PY, "-m", "pip", "freeze", "--all"], capture_output=True, text=True).stdout
    ids = Q.manifest_rows().run_id.tolist()

    # S1 init gating
    out = setup("s1", {})
    refused = []
    for kw in ({"ok": False}, {"commit": "other"}, {"gpu": "GPU-other"}):
        try:
            init(out, **kw); refused.append(False)
        except SystemExit:
            refused.append(True)
    init(out)
    try:
        init(out); again = False
    except SystemExit:
        again = True
    m = Q.load_queue()[0]
    check("S1 init gated on Phase 0 (pass, same commit, same GPU); single init; 90 authorised rows",
          all(refused) and again and len(m) == 90 and m.groupby(["queue", "encoder"]).size().to_dict() == {("A", "uni"): 30, ("B", "uni"): 15, ("C", "uni2h"): 45},
          {"refused": refused, "second_init_refused": again, "n": len(m)})

    # S2 + S3 + S4 technical retry, completion, no repetition, no duplicate controller
    x = ids[3]
    out = setup("s2", {x: ["tech", "ok"]})
    init(out)
    rc = run_controller()
    cnt = counts(out)
    ver = sum(Q.run_verified(r) for r in ids)
    arch = sorted(p.name for p in (out / "attempts" / x).glob("attempt_*"))
    check("S2 technical failure archived and retried from scratch; all 90 verified",
          rc == 0 and ver == 90 and cnt[x] == 2 and all(cnt[r] == 1 for r in ids if r != x) and arch == ["attempt_1"],
          {"rc": rc, "verified": ver, "starts_x": cnt.get(x), "archived": arch})
    n_start = sum(e["kind"] == "start" for e in events(out))
    rc2 = run_controller()
    check("S3 a complete queue starts nothing on a second controller pass",
          rc2 == 0 and sum(e["kind"] == "start" for e in events(out)) == n_start, {"starts_before": n_start})
    with open(out / "queue/controller.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            Q.cmd_run(type("A", (), {"clear_stop": False})()); dup = False
        except SystemExit as e:
            dup = "another controller" in str(e.code)
    check("S4 duplicate controller refused while the lock is held", dup)

    # S5 non-finite halts; restart refused while HALTED
    y = ids[0]
    out = setup("s5", {y: ["nonfinite"]})
    init(out)
    rc = run_controller()
    rc_again = run_controller()
    check("S5 non-finite exit halts the queue; restart refused while HALTED",
          rc == 2 and (out / "queue/HALTED").exists() and rc_again != 0 and "HALTED" in LAST_MSG[0]
          and counts(out).get(y) == 1 and len(counts(out)) == 1,
          {"rc": rc, "restart_rc": rc_again, "restart_msg": LAST_MSG[0][:80], "starts": counts(out)})

    # S6 exit 0 but verification fails -> halt
    out = setup("s6", {y: ["badverify"]})
    init(out)
    rc = run_controller()
    h = json.loads((out / "queue/HALTED").read_text()) if (out / "queue/HALTED").exists() else {}
    check("S6 trainer exit 0 with failed verification halts (exit code is never success)",
          rc == 2 and "verification failed" in h.get("reason", ""), h)

    # S7 bounded retries
    out = setup("s7", {y: ["tech", "tech", "tech", "ok"]})
    init(out)
    rc = run_controller()
    h = json.loads((out / "queue/HALTED").read_text()) if (out / "queue/HALTED").exists() else {}
    check("S7 three technical failures halt the queue (no fourth attempt)",
          rc == 2 and "maximum" in h.get("reason", "") and counts(out).get(y) == 3, {"halt": h, "starts": counts(out).get(y)})

    # S8 leftover non-technical failure.json on restart -> halt, not retry
    out = setup("s8", {})
    init(out)
    rd = out / "runs" / y
    rd.mkdir(parents=True)
    (rd / "failure.json").write_text(json.dumps({"exit_code": 3, "error": "left by killed controller"}))
    rc = run_controller()
    h = json.loads((out / "queue/HALTED").read_text()) if (out / "queue/HALTED").exists() else {}
    check("S8 leftover exit-3 failure halts on controller restart (not retried)",
          rc == 2 and "non-technical" in h.get("reason", "") and not counts(out), h)

    # S9 orphan trainer adoption
    out = setup("s9", {y: ["sleep4"]})
    init(out)
    env = dict(os.environ)
    p = subprocess.Popen([Q.PY, "-I", str(Q.TRAINER), "--out", str(out / "runs" / y), "--run-id", y], env=env, start_new_session=True)
    (out / "queue/current.json").write_text(json.dumps({"run_id": y, "attempt": 1, "pid": p.pid, "start": time.time(), "log": "x"}))
    t0 = time.time()
    rc = run_controller()
    waited = time.time() - t0
    p.wait()
    ev = [e["kind"] for e in events(out)]
    check("S9 orphan trainer waited for (not duplicated), then verified; queue completes",
          rc == 0 and counts(out)[y] == 1 and "adopt_wait" in ev and Q.run_verified(y) and waited >= 3
          and sum(Q.run_verified(r) for r in ids) == 90 and not (out / "attempts" / y).exists(),
          {"rc": rc, "starts_y": counts(out)[y], "waited_s": round(waited, 1)})

    ok = all(r["pass"] for r in RESULTS.values())
    (ROOT / "queue_selftest.json").write_text(json.dumps({"pass": ok, "label": "LOCAL SIMULATION; TEST ONLY", "results": RESULTS}, indent=2) + "\n")
    print(f"\nQUEUE SIMULATION: {'PASS' if ok else 'FAIL'} ({sum(r['pass'] for r in RESULTS.values())}/{len(RESULTS)})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
