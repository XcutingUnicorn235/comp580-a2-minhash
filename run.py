"""Run the Spartacus agent on a dataset's request stream under one of four configurations.

    baseline  the unmodified agent
    task      task-level reuse (policy.py) before the agent
    content   content-level reuse (content.py) on tool outputs
    both      both

Each task gets a fresh working directory holding exactly what the agent may see
(INSTRUCTIONS.md, history.jsonl, task.json, db.json if any, and the task's scenario
files); the answer is graded by the dataset's own verify.py. Tasks run in `seq` order
because a verified answer may be reused by a later task. One JSON line per task goes to
results/runs/<config>/<dataset>.jsonl; an interrupted run resumes where it stopped.

    python run.py --data <repo>/assignment2/datasets --spartacus <Spartacus> \
                  --configs baseline task content both --datasets tickets bugs ...
"""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import content
import policy

MODEL = "gemini-3.5-flash-lite"
PROMPT = ("Resolve the request in task.json. Follow INSTRUCTIONS.md and write the answer to "
          "answer.json in the working directory.")
CONFIGS = ("baseline", "task", "content", "both")
CONTENT_REFERENCE = "full"      # set by --content-reference; "recent" is the post-hoc ablation
_print_lock = threading.Lock()


def log(*parts):
    with _print_lock:
        print(*parts, flush=True)


def load_verifier(data, name):
    spec = importlib.util.spec_from_file_location("verify_" + name, os.path.join(data, name, "verify.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stage(data, name, task, workdir):
    """Fresh working directory with the agent-visible files for one task."""
    env = os.path.join(data, name, "env")
    shutil.rmtree(workdir, ignore_errors=True)
    os.makedirs(workdir)
    for f in ("INSTRUCTIONS.md", "history.jsonl", "db.json"):
        if os.path.exists(os.path.join(env, f)):
            shutil.copy(os.path.join(env, f), workdir)
    shutil.copy(os.path.join(env, "incoming", task["tid"] + ".json"), os.path.join(workdir, "task.json"))
    scen_root = os.path.join(env, "scenarios")
    if "scenario" in task and os.path.isdir(scen_root):
        match = [s for s in os.listdir(scen_root) if policy._n(s) == policy._n(task["scenario"])]
        if match:
            shutil.copytree(os.path.join(scen_root, match[0]), workdir, dirs_exist_ok=True)


def shell_tools(workdir):
    """The harness's core tools; on Windows only, `bash` runs through Git Bash instead of cmd.exe
    so the agent gets the POSIX shell it expects (same tool name, schema and output caps)."""
    from spartacus import tools as T
    core = T.core_tools(workdir)
    if os.name != "nt":
        return core
    bash_exe = os.environ.get("A2_BASH") or r"E:\Git\usr\bin\bash.exe"
    shim = os.path.join(os.path.dirname(os.path.dirname(workdir)), "_bin")  # outside the agent's directory
    os.makedirs(shim, exist_ok=True)
    with open(os.path.join(shim, "python3"), "w", newline="\n") as fh:  # Windows' python3 is a Store stub
        fh.write('#!/bin/sh\nexec python "$@"\n')
    env = dict(os.environ, PATH=os.pathsep.join([shim, os.path.dirname(bash_exe), os.environ["PATH"]]))

    @T.tool("Run a shell command in the working directory",
            command="Command line, run through the shell",
            timeout="Seconds to wait before killing it")
    def bash(command, timeout="120"):
        try:
            done = subprocess.run([bash_exe, "-c", command], cwd=workdir, timeout=float(timeout), env=env,
                                  capture_output=True, text=True, errors="replace")
        except subprocess.TimeoutExpired:
            return "ERROR: timed out after %ss" % timeout
        output = (done.stdout + done.stderr).strip()
        if len(output) > T.BASH_MAX_CHARS:
            keep = T.BASH_MAX_CHARS // 2
            output = "%s\n... %d characters cut ...\n%s" % (
                output[:keep], len(output) - T.BASH_MAX_CHARS, output[-keep:])
        return output or "(exit %d, no output)" % done.returncode

    return [bash if t.name == "bash" else t for t in core]


def run_agent(workdir, model, use_content, max_turns, trace_path=None):
    from spartacus import Harness
    m = {"model_requests": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0}
    savings = []                         # (model requests so far, chars saved) per shortened tool output
    tools = shell_tools(workdir)
    reuse = content.ContentReuse(workdir, reference=CONTENT_REFERENCE) if use_content else None

    def on_event(kind, payload):
        if kind == "assistant":
            m["model_requests"] += 1
            m["input_tokens"] += payload.get("usage", {}).get("input", 0)
            m["output_tokens"] += payload.get("usage", {}).get("output", 0)
        elif kind == "tool_start":
            m["tool_calls"] += 1
        elif kind == "tool_end" and reuse is not None and reuse.last_saving:
            savings.append((m["model_requests"], reuse.last_saving))
            reuse.last_saving = 0

    extra = content.wrap_tools(tools, reuse) if reuse else [t for t in tools if t.name == "bash"]
    harness = Harness(workdir, model=model, extra_tools=extra, on_event=on_event, persist=False,
                      enable_subagents=False, max_turns=max_turns)
    try:
        harness.run(PROMPT)
    except Exception as error:                      # provider gave up: the task simply fails
        m["error"] = "%s: %s" % (type(error).__name__, str(error)[:200])
    if reuse:
        m["content"] = dict(reuse.stats)
        # every later request resends the shortened output: ~chars/4 tokens saved per request
        m["content"]["attributable_tokens_saved"] = round(sum(
            saved / 4 * (m["model_requests"] - at) for at, saved in savings))
    if trace_path:
        os.makedirs(os.path.dirname(trace_path), exist_ok=True)
        with open(trace_path, "w", encoding="utf-8") as fh:
            json.dump(harness.messages, fh, indent=1, default=str)
    return m


def read_answer(workdir):
    try:
        with open(os.path.join(workdir, "answer.json"), encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def run_stream(args, config, name):
    data = args.data
    verifier = load_verifier(data, name)
    inc = os.path.join(data, name, "env", "incoming")
    tasks = sorted((json.load(open(os.path.join(inc, f), encoding="utf-8")) for f in os.listdir(inc)),
                   key=lambda t: t["seq"])[:args.limit]
    out_path = os.path.join(args.out, "runs", config, name + ".jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = {}
    if os.path.exists(out_path):
        for line in open(out_path, encoding="utf-8"):
            rec = json.loads(line)
            done[rec["tid"]] = rec
    use_task, use_content = config in ("task", "both"), config in ("content", "both")
    t0 = time.perf_counter()
    pol = policy.TaskReuse(name, os.path.join(data, name, "env")) if use_task else None
    build_seconds = time.perf_counter() - t0
    for task in tasks:
        tid = task["tid"]
        if tid in done:                              # resume: replay what the index learned
            if pol and done[tid]["passed"]:
                pol.add(task, done[tid]["answer"])
            continue
        workdir = os.path.join(args.work, config, name, tid)
        stage(data, name, task, workdir)
        rec = {"tid": tid, "seq": task["seq"], "dataset": name, "config": config, "reused_from": None}
        start = time.perf_counter()
        hit = pol.lookup(task) if pol else None
        rec["policy_seconds"] = time.perf_counter() - start
        if hit:
            answer, rid, sim = hit
            with open(os.path.join(workdir, "answer.json"), "w", encoding="utf-8") as fh:
                json.dump(answer, fh)
            rec.update(reused_from=rid, similarity=round(sim, 3), model_requests=0, tool_calls=0,
                       input_tokens=0, output_tokens=0)
        else:
            trace = os.path.join(args.out, "traces", config, name, tid + ".json")
            rec.update(run_agent(workdir, args.model, use_content, args.max_turns, trace))
        answer = read_answer(workdir)
        rec["seconds"] = time.perf_counter() - start
        checks = verifier.grade(tid, answer if answer is not None else {})
        rec["passed"] = all(ok for ok, _ in checks.values())
        rec["answer"] = answer
        if pol and rec["passed"]:
            t1 = time.perf_counter()
            pol.add(task, answer)
            rec["policy_seconds"] += time.perf_counter() - t1
            rec["seconds"] += time.perf_counter() - t1
        if not args.keep_work:
            shutil.rmtree(workdir, ignore_errors=True)
        with open(out_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        log("%-8s %-10s %s %s %s req=%s tok=%s %.1fs" % (
            config, name, tid, "PASS" if rec["passed"] else "FAIL",
            ("reuse<-%s" % rec["reused_from"]) if rec["reused_from"] else "agent",
            rec.get("model_requests"), rec.get("input_tokens"), rec["seconds"]))
    if pol:
        meta = {"index_build_seconds": build_seconds, "calibration": pol.calibration}
        json.dump(meta, open(out_path.replace(".jsonl", ".policy.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="assignment2/datasets directory")
    ap.add_argument("--spartacus", default=os.environ.get("SPARTACUS_HOME", "../Spartacus"))
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=CONFIGS)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--max-turns", type=int, default=30)
    ap.add_argument("--limit", type=int, default=None, help="first N tasks of each stream (pilots)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results")
    ap.add_argument("--work", default="work")
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--content-reference", choices=("full", "recent"), default="full",
                    help="reference choice in content.py (default full; recent = post-hoc ablation)")
    args = ap.parse_args()
    global CONTENT_REFERENCE
    CONTENT_REFERENCE = args.content_reference
    sys.path.insert(0, os.path.abspath(args.spartacus))
    args.work = os.path.abspath(args.work)
    jobs = [(c, d) for d in args.datasets for c in args.configs]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for f in [pool.submit(run_stream, args, c, d) for c, d in jobs]:
            f.result()


if __name__ == "__main__":
    main()
