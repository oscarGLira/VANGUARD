#!/usr/bin/env python3
"""
vanguard_benchmark.py  --  one command, unattended, resumable benchmark for VANGUARD baselines.

    python vanguard_benchmark.py --code-dir /path/to/vanguard \
        

What it does
  * Fixes ONE requirement order (stratified by category, seeded) so that the first 25/50/100 requirements
    are a balanced sample, and every variant sees exactly the same ones.
  * Runs stage by stage:  all variants -> 25 reqs  => report;  -> 50 => report;  -> 100 => report;  -> 140 => report.
    So you can publish partial results as soon as a milestone is complete.
  * Every requirement of every variant is appended to its own JSONL (fsync) => an interruption loses at most the
    requirement being processed. Re-run the SAME command and it resumes from the last saved state.
  * Each variant runs in its own subprocess with auto-retry, backoff and a watchdog (kills a hung Ollama call).
  * Ollama errors and Batfish outages are retried instead of being silently scored as failures.

Sub-commands:  run (default) | status | report --n 50 | worker (internal)
"""
import argparse, glob, json, math, os, random, signal, subprocess, sys, time, traceback
from datetime import datetime

MILESTONES = [25, 50, 100, 140]
BASE_MODEL = "zephyr:latest"            # original, not fine-tuned  (ollama pull zephyr)
FT_MODEL = "zephyr-finetuned:latest"    # model used in ultimate_pipeline.py

# feedback: none | full (exact VANGUARD code path) | batfish | local | llm_reflect
VARIANTS = {
    "zeroshot_base":   dict(model="base", classify=False, decompose=False, rag=False, feedback="none"),
    "zeroshot_ft":     dict(model="ft",   classify=False, decompose=False, rag=False, feedback="none"),
    "rag_base":        dict(model="base", classify=False, decompose=False, rag=True,  feedback="none"),
    "rag_ft":          dict(model="ft",   classify=False, decompose=False, rag=True,  feedback="none"),
    "vanguard_base":   dict(model="base", classify=True,  decompose=True,  rag=True,  feedback="full"),
    "vanguard_ft":     dict(model="ft",   classify=True,  decompose=True,  rag=True,  feedback="full"),
    # "-style" re-implementations (ours, not the cited systems' code)
    "llm_reflect_ft":  dict(model="ft",   classify=False, decompose=True,  rag=True,  feedback="llm_reflect"),
    "batfish_only_ft": dict(model="ft",   classify=False, decompose=True,  rag=True,  feedback="batfish"),
    "syntax_retry_ft": dict(model="ft",   classify=False, decompose=False, rag=True,  feedback="local"),
}
SETS = {
    "core": ["zeroshot_base", "rag_base", "vanguard_base", "vanguard_ft"],
    "full": ["zeroshot_base", "zeroshot_ft", "rag_base", "rag_ft", "vanguard_base", "vanguard_ft"],
    "all":  list(VARIANTS),
}
NAMES = {"zeroshot_base": "Zero-shot (base)", "zeroshot_ft": "Zero-shot (fine-tuned)", "rag_base": "RAG (base)",
         "rag_ft": "RAG (fine-tuned)", "vanguard_base": "VANGUARD (base)", "vanguard_ft": "VANGUARD (fine-tuned)",
         "llm_reflect_ft": "LLM reflection (MNC-style)", "batfish_only_ft": "Batfish-only repair",
         "syntax_retry_ft": "Syntax retry"}
BF_ERR = ("Cannot connect to Batfish", "Timeout connecting to Batfish", "Batfish not initialized")   # connection-level only
API_NOISE = ("Object of type", "HTTP ", "Cannot connect", "Timeout connecting", "Batfish not initialized", "Batfish validation error")  # server/API problems, not config errors


class InfraError(Exception):
    pass


T0 = time.time()
TICK = float(os.environ.get("VANGUARD_TICK", 20))        # seconds between "still generating" messages

def bar(done, total, width=28):
    f = int(width * done / total) if total else 0
    return "[" + "#" * f + "-" * (width - f) + "]"

def fmt_dur(sec):
    if sec is None: return "--"
    sec = int(sec); h, r = divmod(sec, 3600); m, s_ = divmod(r, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s_:02d}s"

def set_title(txt):
    try:
        if os.name == "nt":
            import ctypes; ctypes.windll.kernel32.SetConsoleTitleW(txt)
        elif sys.stdout.isatty():
            sys.stdout.write(f"\033]0;{txt}\007"); sys.stdout.flush()
    except Exception:
        pass


# ----------------------------------------------------------------------------- utils
def now(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def log(msg, f=None):
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    if f:
        with open(f, "a", encoding="utf-8") as fh: fh.write(line + "\n")

def dashboard(a, n, current=None):
    lines, rem = [], 0.0
    for v in a.variants:
        rows = read_rows(jl_path(a.out_dir, v)); d = len([i for i in rows if i < n])
        t = [r["Total_Time"] for r in rows.values() if not r.get("Reused")]
        avg = sum(t) / len(t) if t else None
        if avg and d < n: rem += (n - d) * avg
        ok = sum(bool(r["Is Valid"]) for i, r in rows.items() if i < n)
        lines.append(f"   {v:16s} {bar(d, n)} {d:3d}/{n:<3d} valid={ok:3d}  avg={fmt_dur(avg):>7s}  {'<< RUNNING' if v == current else ''}")
    head = f">> ===== PROGRESS | milestone {n} | elapsed {fmt_dur(time.time() - T0)} | remaining for this milestone ~{fmt_dur(rem)} ====="
    print("\n".join([head] + lines), flush=True)
    set_title(f"VANGUARD benchmark - milestone {n} - {current or ''} - elapsed {fmt_dur(time.time() - T0)}")

def key_of(r):  # middle field of 'ID<TAB>text<TAB>type', or the plain text
    p = str(r).split("\t"); return (p[1] if len(p) > 1 else str(r)).strip()[:80]

def jl_path(out, v): return os.path.join(out, "runs", f"{v}.jsonl")

def read_rows(path):
    rows = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try: r = json.loads(line); rows[r["Order_idx"]] = r
            except Exception: pass            # truncated last line after a crash
    return rows

def append_row(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n"); f.flush(); os.fsync(f.fileno())

def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * max(0, c - h), 100 * min(1, c + h))

def mcnemar_exact(n10, n01):
    n = n10 + n01
    if n == 0: return 1.0
    k = min(n10, n01)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


# ----------------------------------------------------------------------------- requirements / order
def load_requirements_raw(code_dir):
    """Reads the requirements with YOUR OWN function (ultimate_pipeline.load_requirements on REQUIREMENTS_DIR),
    in a short subprocess, so reading is identical to the original run."""
    import tempfile
    tmp = os.path.join(tempfile.gettempdir(), f"vanguard_reqs_{os.getpid()}.json")
    snippet = ("import sys, json; sys.path.insert(0, '.'); import ultimate_pipeline as up; "
               "r = up.load_requirements(up.REQUIREMENTS_DIR); "
               "json.dump([str(x) for x in r], open(sys.argv[1], 'w', encoding='utf-8'), ensure_ascii=False)")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "-c", snippet, tmp], cwd=code_dir, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 or not os.path.exists(tmp):
        sys.exit("Could not import ultimate_pipeline from --code-dir '%s'. Is ultimate_pipeline.py there?\n%s" % (code_dir, r.stderr[-1500:]))
    reqs = json.load(open(tmp, encoding="utf-8")); os.remove(tmp)
    if not reqs: sys.exit(f"No requirements found in {os.path.join(code_dir, 'requirements')}")
    return [(x, "") for x in sorted(reqs)]

def build_order(code_dir, labels_xlsx, seed):
    import pandas as pd
    reqs = load_requirements_raw(code_dir)
    if labels_xlsx:
        if not os.path.exists(labels_xlsx): sys.exit(f"--labels-xlsx not found: {labels_xlsx}  (it is OPTIONAL: omit it to use all requirements)")
        keep = {key_of(r) for r in pd.read_excel(labels_xlsx)["Requirement"].astype(str)}
        reqs = [(r, f) for r, f in reqs if key_of(r) in keep]
    groups = {}
    for full, fname in reqs:
        p = full.split("\t")
        typ = p[2].strip() if len(p) > 2 else (fname or "all")
        groups.setdefault(typ, []).append(full)
    rnd = random.Random(seed)
    for g in groups.values(): g.sort(); rnd.shuffle(g)
    names = sorted(groups, key=lambda t: (-len(groups[t]), t))
    order, i = [], 0
    while any(groups.values()):                       # round-robin => balanced prefixes
        for t in names:
            if groups[t]:
                full = groups[t].pop(0); p = full.split("\t")
                order.append({"idx": len(order), "full": full, "clean": (p[1].strip() if len(p) > 1 else full),
                              "key": key_of(full), "type": t})
    return order

def get_order(a):
    path = os.path.join(a.out_dir, "order.json")
    if not os.path.exists(path):
        order = build_order(a.code_dir, a.labels_xlsx, a.seed)
        os.makedirs(a.out_dir, exist_ok=True)
        json.dump(order, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    order = json.load(open(path, encoding="utf-8"))
    return order[: a.limit] if getattr(a, "limit", 0) else order


# ----------------------------------------------------------------------------- reuse of finished VANGUARD run
def seed_existing(a, order, variant="vanguard_ft"):
    """Reuse your finished VANGUARD (fine-tuned) run. Prefers ultimate_checkpoint.json (full errors + stage times)."""
    if variant not in a.variants or getattr(a, "no_reuse", False): return
    path = jl_path(a.out_dir, variant); have = read_rows(path); n = 0
    ck = os.path.join(a.code_dir, "ultimate_checkpoint.json")
    if os.path.exists(ck):
        res = {r["requirement"]: r for r in json.load(open(ck, encoding="utf-8")).get("results", [])}
        for o in order:
            r = res.get(o["full"])
            if r is None or o["idx"] in have: continue
            v = r["validation_score"]
            errs = sorted({f"[{e['type']}] {str(e['message'])[:200]}" for e in v.get("errors", [])
                           if not (e["type"] == "batfish" and any(str(e["message"]).startswith(x) for x in API_NOISE))})
            append_row(path, {"Order_idx": o["idx"], "Requirement_full": o["full"], "Key": o["key"], "Category": o["type"], "Variant": variant,
                              "Model": "reused:ultimate_checkpoint.json", "Reused": True, "Syntax Score": v["syntax_score"], "Format Score": v["format_score"],
                              "Semantic Score": v["semantic_score"], "Coverage Score": v["coverage_score"], "Overall Score": v["overall_score"],
                              "Is Valid": bool(v["is_valid"]), "Repair_Attempts": r.get("repair_attempts", 0), "Self_Critic": r.get("self_critic_used", False),
                              "Total_Time": r.get("total_time"), "Type_Time": r.get("type_time"), "Steps_Time": r.get("steps_time"),
                              "RAG_Time": r.get("rag_time"), "Config_Time": r.get("config_time"), "Pred_Type": r.get("type"),
                              "Configuration": r.get("final_config", ""), "Errors_Remaining": len(errs), "Final_Errors": json.dumps(errs, ensure_ascii=False),
                              "Steps_Text": r.get("steps", ""), "Timestamp": r.get("timestamp")})
            n += 1
        if n: log(f"reused {n} finished VANGUARD (fine-tuned) rows from {ck}")
        return
    csv = a.existing_vanguard or os.path.join(a.code_dir, "ultimate_results.csv")
    if not os.path.exists(csv): return
    import pandas as pd
    d = pd.read_csv(csv); by = {str(r["Requirement"]): r for _, r in d.iterrows()}
    for o in order:
        r = by.get(o["full"][:100])
        if r is None or o["idx"] in have: continue
        append_row(path, {"Order_idx": o["idx"], "Requirement_full": o["full"], "Key": o["key"], "Category": o["type"], "Variant": variant,
                          "Model": "reused:ultimate_results.csv", "Reused": True, "Syntax Score": float(r["Syntax Score"]), "Format Score": float(r["Format Score"]),
                          "Semantic Score": float(r["Semantic Score"]), "Coverage Score": float(r["Coverage Score"]), "Overall Score": float(r["Overall Score"]),
                          "Is Valid": bool(r["Is Valid"]), "Repair_Attempts": int(r["Repair Attempts"]), "Self_Critic": bool(r["Self Critic"]),
                          "Total_Time": float(r["Total Time"]), "Configuration": str(r["Configuration"]), "Timestamp": str(r["Timestamp"])})
        n += 1
    if n: log(f"reused {n} finished VANGUARD (fine-tuned) rows from {csv}")


# ----------------------------------------------------------------------------- WORKER
def zero_shot_prompt(req):
    return (f"Generate the Cisco IOS configuration for the following requirement.\n\nREQUIREMENT: {req}\n\n"
            f"Output ONLY commands in exactly this format:\nDeviceName\n~~~\ncommand1\ncommand2\n~~~")

def rag_prompt(req, g):
    return (f"Generate the Cisco IOS configuration for the following requirement.\n\nREQUIREMENT: {req}\n\n"
            f"REFERENCE PATTERNS:\n{g.get('pattern_examples', '')}\n\n"
            f"Output ONLY commands in exactly this format:\nDeviceName\n~~~\ncommand1\ncommand2\n~~~")

def reflect_prompt(req, cfg):
    return (f"Review this Cisco IOS configuration against the requirement. Find anything missing or wrong "
            f"(missing 'no shutdown', missing objectives, bad syntax) and return the corrected full configuration.\n\n"
            f"REQUIREMENT: {req}\n\nCONFIGURATION:\n{cfg}\n\n"
            f"Return ONLY the configuration in the format:\nDeviceName\n~~~\ncommands\n~~~")

def worker(a):
    cfg = json.load(open(a.config, encoding="utf-8"))
    out, code = cfg["out_dir"], cfg["code_dir"]
    sys.path.insert(0, code); os.chdir(code)
    hb_path = os.path.join(out, "heartbeat", f"{a.variant}.txt"); os.makedirs(os.path.dirname(hb_path), exist_ok=True)
    def hb(): open(hb_path, "w").write(str(time.time()))
    hb()
    import pandas as pd
    import ultimate_pipeline as up
    from rag_enhanced_system import EnhancedRAGSystem
    from ultimate_validator import UltimateValidator

    v = VARIANTS[a.variant]
    model = cfg["base_model"] if v["model"] == "base" else cfg["ft_model"]
    up.MODEL_NAME = model
    try:                                          # fail fast (fatal, exit 5) if the model is not pulled
        import ollama
        lst = ollama.list(); items = lst.get("models", []) if isinstance(lst, dict) else getattr(lst, "models", [])
        names = [(m.get("model") or m.get("name")) if isinstance(m, dict) else (getattr(m, "model", None) or getattr(m, "name", "")) for m in items]
        if names and not any(n and (n == model or n.split(":")[0] == model.split(":")[0] and ":" not in model) for n in names):
            print(f"FATAL: model '{model}' not found in Ollama. Installed: {names}. Run: ollama pull {model}"); sys.exit(5)
    except SystemExit: raise
    except Exception: pass

    order = json.load(open(os.path.join(out, "order.json"), encoding="utf-8"))[: a.target_n]
    path = jl_path(out, a.variant); done = read_rows(path)
    todo = [o for o in order if o["idx"] not in done]
    if not todo: return 0
    print(f">> [WORKER] variant={a.variant} model={model} target={a.target_n} done={len(done)} pending={len(todo)}", flush=True)
    print(f">> [PREFLIGHT] model '{model}' selected; Ollama/model check passed or skipped", flush=True)

    rag = EnhancedRAGSystem(up.RAG_DATASET) if (v["rag"] or v["feedback"] == "full") else None
    val = UltimateValidator(batfish_host=up.BATFISH_HOST, batfish_port=up.BATFISH_PORT)
    if not cfg["allow_no_batfish"]:
        t0 = time.time(); tries = 0
        print(f">> [PREFLIGHT] connecting to Batfish API {up.BATFISH_HOST}:{up.BATFISH_PORT} (real UltimateValidator.initialize()) ...", flush=True)
        while not val.initialize():
            tries += 1
            if time.time() - t0 > cfg["batfish_wait_min"] * 60: print(">> [PREFLIGHT] Batfish unreachable -> giving up this attempt", flush=True); return 3
            print(f">> [PREFLIGHT] Batfish NOT responding (try {tries}); waiting 60s ... (start the Batfish VM / Flask service)", flush=True); hb(); time.sleep(60)
        print(f">> [PREFLIGHT] Batfish API: CONNECTED ({up.BATFISH_HOST}:{up.BATFISH_PORT})", flush=True)
    # -- robust wrappers ------------------------------------------------------------------
    CTX = {"llm": [], "val": []}                      # per-requirement capture: every LLM call and every validation
    orig_call = up.call_model
    import threading
    def robust_call(prompt, *args, **kw):
        out_ = ""
        for i in range(6):
            stop = threading.Event(); t0 = time.time()
            print(f">> [LLM] -> {model}: sending prompt ({len(str(prompt))} chars), attempt {i+1} ...", flush=True)
            def tick():
                while not stop.wait(TICK): print(f">> [LLM] ... still generating, {int(time.time() - t0)}s elapsed (model is working)", flush=True)
            th = threading.Thread(target=tick, daemon=True); th.start()
            try: out_ = orig_call(prompt, *args, **kw)
            finally: stop.set()
            hb()
            if not (isinstance(out_, str) and out_.startswith("Error:")):
                CTX["llm"].append({"sec": time.time() - t0, "in": len(str(prompt)), "out": len(out_)})
                print(f">> [LLM] <- response received in {time.time() - t0:.0f}s ({len(out_)} chars)", flush=True); return out_
            print(f">> [LLM] ERROR: {out_[:120]} -> retry {i+1}/6 in {min(30 * 2 ** i, 600)}s", flush=True)
            time.sleep(min(30 * 2 ** i, 600)); hb()
        raise InfraError(out_)
    up.call_model = robust_call
    orig_validate = val.validate
    def bf_failed(s):                                 # connection-level failure only (NOT an HTTP answer such as 404/500)
        if s.errors and s.errors[0].get("type") == "empty": return False
        return any(e.get("type") == "batfish" and any(str(e.get("message", "")).startswith(m) for m in BF_ERR) for e in s.errors)
    def guarded_validate(config, requirement, device_name="Router1"):
        for i in range(5):
            nl = len([l for l in str(config).splitlines() if l.strip()]); t0 = time.time()
            print(f">> [VALIDATE] local syntax + coverage + BATFISH in parallel (device_name sent to Batfish='{device_name}', {nl} lines) ...", flush=True)
            s = orig_validate(config, requirement, device_name); hb(); sec = time.time() - t0
            empty = bool(s.errors) and s.errors[0].get("type") == "empty"
            bf = s.details.get("batfish") if isinstance(s.details, dict) else None
            api = (getattr(bf, "details", None) or {}) if bf is not None else {}
            api_err = str(api.get("error", "")) if isinstance(api, dict) else ""
            if empty: state = "n/a"
            elif bf is None: state = "NO_RESPONSE"
            else: state = "RESPONDED"
            n_bf = sum(1 for e in s.errors if e.get("type") == "batfish")
            shown = {"n/a": "n/a (empty config)", "NO_RESPONSE": "NO RESPONSE (timeout / not initialized)",
                     "RESPONDED": "RESPONDED" + (f" but API returned an error: {api_err[:160]}" if api_err else f" (result={api.get('result', '?') if isinstance(api, dict) else '?'})")}[state]
            print(f">> [BATFISH] {shown} | {sec:.1f}s | batfish_valid={s.batfish_valid} | batfish issues={n_bf} | "
                  f"totals ok/fail={val.stats['batfish_success']}/{val.stats['batfish_failures']}", flush=True)
            print(f">> [SCORES] syntax={s.syntax_score:.2f} format={s.format_score:.2f} semantic={s.semantic_score:.2f} "
                  f"coverage={s.coverage_score:.2f} overall={s.overall_score:.2f} -> {'VALID' if s.is_valid else 'NOT VALID'} "
                  f"(local_valid={s.local_valid}, coverage_valid={s.coverage_valid})", flush=True)
            for e in s.errors[:5]: print(f">>    error detected [{e.get('type')}] {str(e.get('message'))[:110]}", flush=True)
            failed = (not empty) and ((bf is None) or bf_failed(s))
            if cfg["allow_no_batfish"] or not failed:
                CTX["val"].append({"config": str(config), "sec": sec, "bf": state, "api_error": api_err[:200], "overall": round(s.overall_score, 4),
                                   "syntax": round(s.syntax_score, 4), "format": round(s.format_score, 4), "semantic": round(s.semantic_score, 4),
                                   "coverage": round(s.coverage_score, 4), "valid": bool(s.is_valid), "n_errors": len(s.errors),
                                   "errors": [(str(e.get("type")), str(e.get("message"))[:200]) for e in s.errors]})
                return s
            print(f">> [BATFISH] connection failure -> waiting {30 * (i + 1)}s, re-initializing, re-validating (retry {i+1}/5)", flush=True)
            time.sleep(30 * (i + 1))
            try: val.initialize()
            except Exception: pass
        raise InfraError("Batfish connection kept failing")
    val.validate = guarded_validate

    def clean(raw, hint=None):
        if cfg["postprocess"] == "none": return hint or "Router", None, raw
        dev, cmds = up.extract_commands_only(raw)
        cmds = up.filter_unwanted_commands(up.normalize_protocols(cmds))
        seen, uniq = set(), []
        for c in cmds:
            if c and c.lower() not in seen: seen.add(c.lower()); uniq.append(c)
        return dev, uniq, up.build_clean_config(dev, uniq)

    def is_noise(t, m): return t == "batfish" and any(m.startswith(x) for x in API_NOISE)
    def extras():
        vals, llm = CTX["val"], CTX["llm"]
        ex = {"LLM_Calls": len(llm), "Time_LLM": round(sum(x["sec"] for x in llm), 1), "LLM_Chars_Out": sum(x["out"] for x in llm),
              "Validations": len(vals), "Time_Validation": round(sum(x["sec"] for x in vals), 1),
              "Batfish_Responded": sum(x["bf"] == "RESPONDED" for x in vals), "Batfish_API_Errors": sum(bool(x["api_error"]) for x in vals)}
        if vals:
            e0 = {tuple(e) for e in vals[0]["errors"] if not is_noise(*e)}; e1 = {tuple(e) for e in vals[-1]["errors"] if not is_noise(*e)}
            fmt = lambda S: json.dumps(sorted(f"[{t}] {m}" for t, m in S), ensure_ascii=False)
            ex.update({"Initial_Config": vals[0]["config"], "Initial_Overall": vals[0]["overall"], "Initial_Valid": vals[0]["valid"],
                       "Errors_Detected": len(e0), "Errors_Corrected": len(e0 - e1), "Errors_Remaining": len(e1), "Errors_Introduced": len(e1 - e0),
                       "Initial_Errors": fmt(e0), "Errors_Corrected_List": fmt(e0 - e1), "Final_Errors": fmt(e1),
                       "Validation_History": json.dumps([{k: x[k] for k in ("overall", "syntax", "format", "semantic", "coverage", "valid", "n_errors", "bf", "api_error", "sec")} for x in vals], ensure_ascii=False)})
        return ex
    def to_row(o, s, config, **kw):
        return {**extras(), "Order_idx": o["idx"], "Requirement_full": o["full"], "Key": o["key"], "Category": o["type"],
                "Variant": a.variant, "Model": model, "Reused": False,
                "Syntax Score": s.syntax_score, "Format Score": s.format_score, "Semantic Score": s.semantic_score,
                "Coverage Score": s.coverage_score, "Overall Score": s.overall_score, "Is Valid": bool(s.is_valid),
                "Errors": len(s.errors), "Configuration": config, "Timestamp": now(), **kw}

    def filt(s):
        t = {"batfish": "batfish", "local": "local"}.get(v["feedback"])
        return [e for e in s.errors if e.get("type") == t] if t else s.errors

    def run_one(o):
        CTX["llm"].clear(); CTX["val"].clear()
        req = o["clean"] if cfg["clean_input"] else o["full"]; t0 = time.time()
        if v["feedback"] == "full":                      # exact VANGUARD code path
            r = up.process_requirement(req, rag, val, up.ConfigCache())
            s = r["validation_score"]
            if isinstance(s, dict): raise RuntimeError("unexpected cached dict")
            return to_row(o, s, r["final_config"], Pred_Type=r.get("type", ""), Repair_Attempts=r.get("repair_attempts", 0),
                          Type_Time=r.get("type_time"), Steps_Time=r.get("steps_time"), RAG_Time=r.get("rag_time"), Config_Time=r.get("config_time"),
                          Steps_Text=r.get("steps", ""),
                          Self_Critic=r.get("self_critic_used", False), Total_Time=time.time() - t0)
        steps = up.call_model(req, system_prompt=up.get_goal_decomposition_prompt(req)) if v["decompose"] else ""
        if v["rag"]:
            g = rag.retrieve_guidance(req)
            prompt = up.get_enhanced_prompt(req, g, steps) if v["decompose"] else rag_prompt(req, g)
        else:
            prompt = zero_shot_prompt(req)
        dev, cmds, config = clean(up.call_model(prompt))
        s = val.validate(config, req, dev or "Router")
        n, fb = 0, v["feedback"]
        while fb != "none" and n < cfg["max_repairs"]:
            errs = filt(s) if fb != "llm_reflect" else []
            if fb == "llm_reflect":
                if n >= 2: break
                p = reflect_prompt(req, config)
            else:
                if not errs: break
                p = up.get_ultimate_repair_prompt(req, config, errs)
            n += 1
            raw = up.call_model(p)
            d2, c2, new = clean(raw, dev)
            if c2 is not None and not c2: break
            config, dev = new, (dev or d2)
            s = val.validate(config, req, dev or "Router")
        return to_row(o, s, config, Pred_Type="", Repair_Attempts=n, Self_Critic=False, Total_Time=time.time() - t0)

    skipped = 0; session_times = []
    for o in todo:
        print(f">> [REQ {len(done) + 1}/{a.target_n}] #{o['idx']} ({o['type']}): {o['clean'][:100]}", flush=True)
        row = None
        for attempt in range(3):
            try: row = run_one(o); break
            except KeyboardInterrupt: raise
            except InfraError as e: print(f"  infra error on #{o['idx']}: {e}"); time.sleep(60 * (attempt + 1))
            except Exception: traceback.print_exc(); time.sleep(30)
        if row is None: skipped += 1; continue
        append_row(path, row); done[o["idx"]] = row; hb(); session_times.append(row["Total_Time"])
        avg = sum(session_times) / len(session_times); nd = len(done); okc = sum(1 for r in done.values() if r["Is Valid"])
        print(f">> [DONE] #{o['idx']} {'VALID' if row['Is Valid'] else 'NOT VALID'} overall={row['Overall Score']:.2f} "
              f"repairs={row.get('Repair_Attempts', 0)} time={fmt_dur(row['Total_Time'])}  (saved to checkpoint)", flush=True)
        print(f">> {a.variant} {bar(nd, a.target_n)} {nd}/{a.target_n} ({100 * nd // a.target_n}%) | valid {okc}/{nd} | "
              f"avg {fmt_dur(avg)}/req | ETA {fmt_dur((a.target_n - nd) * avg)} | Batfish ok/fail {val.stats['batfish_success']}/{val.stats['batfish_failures']}", flush=True)
    return 4 if skipped else 0


# ----------------------------------------------------------------------------- REPORT
def report(a, n, order=None):
    import pandas as pd
    order = order or get_order(a)
    n = min(n, len(order)); idxs = {o["idx"] for o in order[:n]}
    cat = {o["idx"]: o["type"] for o in order}
    data = {}
    for v in a.variants:
        rows = read_rows(jl_path(a.out_dir, v))
        data[v] = {i: r for i, r in rows.items() if i in idxs}
    present = [v for v in a.variants if data[v]]
    if not present: log("report: no results yet"); return None
    common = set.intersection(*[set(data[v]) for v in present])
    if not common: log(f"report n={n}: no requirement completed by all variants yet"); return None
    outdir = os.path.join(a.out_dir, "results", f"N_{n:03d}"); os.makedirs(outdir, exist_ok=True)
    ref = a.reference if a.reference in present else present[-1]
    recs, mc, cats, allrows = [], [], [], []
    for v in present:
        rows = [data[v][i] for i in sorted(common)]; k = len(rows)
        val = sum(bool(r["Is Valid"]) for r in rows); lo, hi = wilson(val, k)
        pct = lambda col: 100 * sum(r[col] >= 0.8 for r in rows) / k
        recs.append({"variant": v, "name": NAMES.get(v, v), "n": k, "syntax_%": pct("Syntax Score"),
                     "format_%": pct("Format Score"), "semantic_%": pct("Semantic Score"), "coverage_%": pct("Coverage Score"),
                     "valid_%": 100 * val / k, "valid_ci95_lo": lo, "valid_ci95_hi": hi,
                     "mean_overall": sum(r["Overall Score"] for r in rows) / k,
                     "mean_repairs": sum(r.get("Repair_Attempts", 0) for r in rows) / k,
                     "mean_time_s": sum(r["Total_Time"] for r in rows) / k,
                     "reused_rows": sum(bool(r.get("Reused")) for r in rows),
                     "batfish_answers_lost_%": (100 * sum(r.get("Batfish_API_Errors", 0) for r in rows if "Validations" in r)
                                                / max(1, sum(r["Validations"] for r in rows if "Validations" in r))) if any("Validations" in r for r in rows) else float("nan")})
        if v != ref:
            n10 = sum(bool(data[ref][i]["Is Valid"]) and not bool(data[v][i]["Is Valid"]) for i in common)
            n01 = sum((not bool(data[ref][i]["Is Valid"])) and bool(data[v][i]["Is Valid"]) for i in common)
            mc.append({"reference": ref, "variant": v, "ref_only_valid(n10)": n10, "variant_only_valid(n01)": n01,
                       "mcnemar_exact_p": mcnemar_exact(n10, n01)})
        for c in sorted({cat[i] for i in common}):
            cr = [data[v][i] for i in sorted(common) if cat[i] == c]
            cats.append({"variant": v, "category": c, "n": len(cr), "valid_%": 100 * sum(bool(r["Is Valid"]) for r in cr) / len(cr)})
        allrows += [{k_: r_.get(k_) for k_ in ("Variant", "Order_idx", "Category", "Syntax Score", "Format Score", "Semantic Score",
                     "Coverage Score", "Overall Score", "Is Valid", "Repair_Attempts", "Total_Time", "Reused")} for r_ in rows]
    det = []
    for v in present:
        for i in sorted(common):
            r = dict(data[v][i]); r["Variant"] = v; det.append(r)
    cols = ["Variant", "Order_idx", "Category", "Requirement_full", "Is Valid", "Overall Score", "Syntax Score", "Format Score", "Semantic Score",
            "Coverage Score", "Initial_Valid", "Initial_Overall", "Errors_Detected", "Errors_Corrected", "Errors_Remaining", "Errors_Introduced",
            "Repair_Attempts", "Self_Critic", "Total_Time", "Time_LLM", "Time_Validation", "LLM_Calls", "Validations", "Type_Time", "Steps_Time",
            "RAG_Time", "Config_Time", "Batfish_Responded", "Batfish_API_Errors", "Initial_Config", "Configuration", "Initial_Errors",
            "Errors_Corrected_List", "Final_Errors", "Validation_History", "Steps_Text", "Pred_Type", "Model", "Reused", "Timestamp"]
    dd = pd.DataFrame(det); dd = dd[[c for c in cols if c in dd.columns] + [c for c in dd.columns if c not in cols and c != "Key"]]
    dd.to_csv(os.path.join(outdir, "detailed_results.csv"), index=False, encoding="utf-8-sig")
    es = []
    for v in present:
        rr = [data[v][i] for i in sorted(common) if "Errors_Detected" in data[v][i]]
        if not rr: continue
        det_ = sum(r["Errors_Detected"] for r in rr); cor = sum(r["Errors_Corrected"] for r in rr)
        es.append({"variant": v, "n": len(rr), "errors_detected_initial": det_, "errors_corrected": cor,
                   "errors_remaining": sum(r["Errors_Remaining"] for r in rr), "errors_introduced": sum(r["Errors_Introduced"] for r in rr),
                   "correction_rate_%": 100 * cor / det_ if det_ else float("nan"),
                   "invalid_to_valid_rescued": sum((not r["Initial_Valid"]) and bool(r["Is Valid"]) for r in rr),
                   "initially_invalid": sum(not r["Initial_Valid"] for r in rr)})
    pd.DataFrame(es).round(2).to_csv(os.path.join(outdir, "error_correction_summary.csv"), index=False)
    tab = pd.DataFrame(recs).sort_values("valid_%", ascending=False)
    tab.round(2).to_csv(os.path.join(outdir, "comparison_table.csv"), index=False)
    pd.DataFrame(mc).round(6).to_csv(os.path.join(outdir, "mcnemar_vs_reference.csv"), index=False)
    pd.DataFrame(cats).round(2).to_csv(os.path.join(outdir, "per_category_validity.csv"), index=False)
    pd.DataFrame(allrows).to_csv(os.path.join(outdir, "all_rows.csv"), index=False)
    # markdown + LaTeX
    md = ["| Variant | n | Syntax | Format | Coverage | Valid (95% CI) | Mean time (s) |", "|---|---|---|---|---|---|---|"]
    tx = [r"\begin{table}[!t]", r"\centering", r"\caption{Baseline comparison on the first %d requirements (automatic validator metrics; "
          r"valid = Is Valid, others = score $\geq 0.80$). Intervals: Wilson 95\%%.}" % len(common), r"\label{tab:baselines_n%d}" % n,
          r"\small", r"\begin{tabular}{lccccc}", r"\toprule",
          r"Variant & Syntax & Format & Coverage & Valid (95\% CI) & Time (s) \\", r"\midrule"]
    for r in tab.to_dict("records"):
        md.append(f"| {r['name']} | {r['n']} | {r['syntax_%']:.1f} | {r['format_%']:.1f} | {r['coverage_%']:.1f} | {r['valid_%']:.1f} ({r['valid_ci95_lo']:.1f}-{r['valid_ci95_hi']:.1f}) | {r['mean_time_s']:.0f} |")
        tx.append(f"{r['name']} & {r['syntax_%']:.1f} & {r['format_%']:.1f} & {r['coverage_%']:.1f} & {r['valid_%']:.1f} ({r['valid_ci95_lo']:.0f}--{r['valid_ci95_hi']:.0f}) & {r['mean_time_s']:.0f} \\\\")
    tx += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(outdir, "comparison_table.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    open(os.path.join(outdir, "comparison_table.tex"), "w", encoding="utf-8").write("\n".join(tx) + "\n")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        t = tab.iloc[::-1]
        fig, ax = plt.subplots(figsize=(7, 0.55 * len(t) + 1.2))
        ax.barh(t["name"], t["valid_%"], xerr=[t["valid_%"] - t["valid_ci95_lo"], t["valid_ci95_hi"] - t["valid_%"]], color="#1f6fbf", capsize=3)
        ax.set_xlim(0, 100); ax.set_xlabel(f"Configuration validity (%)  [n={len(common)}]"); fig.tight_layout()
        fig.savefig(os.path.join(outdir, "validity.png"), dpi=200); plt.close(fig)
    except Exception as e: log(f"(plot skipped: {e})")
    json.dump({"milestone": n, "n_common": len(common), "reference": ref, "variants": present,
               "completed_per_variant": {v: len(data[v]) for v in present}, "generated": now(),
               "batfish_mode": "DISABLED (local validators only)" if a.allow_no_batfish else "enabled",
               "batfish_server_status": (json.load(open(os.path.join(a.out_dir, "batfish_status.json"))).get("batfish_status") if os.path.exists(os.path.join(a.out_dir, "batfish_status.json")) else "unknown"), "note": "Automatic validator metrics; 'reused_rows' are VANGUARD(ft) rows taken from ultimate_results.csv."},
              open(os.path.join(outdir, "summary.json"), "w"), indent=1)
    latest = os.path.join(a.out_dir, "results", "latest"); os.makedirs(latest, exist_ok=True)
    for f in os.listdir(outdir):
        open(os.path.join(latest, f), "wb").write(open(os.path.join(outdir, f), "rb").read())
    log(f"REPORT n={n} (common={len(common)}) -> {outdir}", os.path.join(a.out_dir, "benchmark.log"))
    print(tab[["name", "n", "syntax_%", "format_%", "coverage_%", "valid_%", "mean_time_s"]].round(1).to_string(index=False))
    return tab


# ----------------------------------------------------------------------------- ORCHESTRATOR
def count_done(a, v, n):
    idxs = set(range(n)); return len([i for i in read_rows(jl_path(a.out_dir, v)) if i in idxs])

def ensure_target(a, v, n, cfg_path):
    import threading
    L = os.path.join(a.out_dir, "benchmark.log")
    fails = 0
    while count_done(a, v, n) < n:
        before = count_done(a, v, n)
        os.makedirs(os.path.join(a.out_dir, "logs"), exist_ok=True)
        lf = open(os.path.join(a.out_dir, "logs", f"{v}.log"), "a", encoding="utf-8")
        log(f"START {v}: {before}/{n} done, launching worker", L)
        dashboard(a, n, v)
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        p = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "worker", "--variant", v, "--target-n", str(n),
                              "--config", cfg_path], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                             text=True, encoding="utf-8", errors="replace", bufsize=1)
        st = {"last_out": time.time()}
        def pump():                                   # live tee: worker output -> screen + log file
            for line in p.stdout:
                st["last_out"] = time.time(); lf.write(line); lf.flush()
                if line.startswith(">>"): print(line.rstrip(), flush=True)
                elif not a.quiet: print("   | " + line.rstrip(), flush=True)
        th = threading.Thread(target=pump, daemon=True); th.start()
        hb = os.path.join(a.out_dir, "heartbeat", f"{v}.txt"); last = time.time()   # stale heartbeats from old runs are ignored
        last_alive = last_dash = time.time()
        try:
            while p.poll() is None:
                time.sleep(5)
                try: last = max(last, float(open(hb).read()))
                except Exception: pass
                silent = time.time() - st["last_out"]
                if silent >= 30 and time.time() - last_alive >= 30:
                    print(f">> [orchestrator] ALIVE: {v} worker running (pid {p.pid}); no output for {fmt_dur(silent)}; "
                          f"last LLM/Batfish activity {fmt_dur(time.time() - last)} ago (watchdog kills at {a.watchdog_min} min)", flush=True)
                    last_alive = time.time()
                if time.time() - last_dash >= 600: dashboard(a, n, v); last_dash = time.time()
                if time.time() - last > a.watchdog_min * 60:
                    log(f"WATCHDOG: {v} silent for {a.watchdog_min} min -> killing worker (it will be restarted)", L); p.kill(); break
        except KeyboardInterrupt:
            p.terminate(); log("interrupted by user; state is saved. Re-run the same command to resume.", L); sys.exit(130)
        rc = p.wait(); th.join(timeout=10); lf.close(); after = count_done(a, v, n)
        log(f"{v}: worker exit {rc}, progress {before}->{after}/{n}", L)
        if rc == 5:
            log("FATAL config error (see logs/%s.log). Aborting." % v, L); sys.exit(5)
        if after >= n: break
        fails = 0 if after > before else fails + 1
        if fails >= a.max_stalls:
            log(f"giving up on {v} for milestone {n} after {fails} stalled attempts (report will use common requirements)", L); return False
        wait = min(60 * 2 ** fails, 900) if fails else 5
        log(f"retrying {v} in {wait}s", L); time.sleep(wait)
    return True

def pid_alive(pid):
    if pid == os.getpid(): return False
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32; h = k.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
        if not h: return False
        code = ctypes.c_ulong(); ok = k.GetExitCodeProcess(h, ctypes.byref(code)); k.CloseHandle(h)
        return bool(ok) and code.value == 259                               # STILL_ACTIVE
    try: os.kill(pid, 0); return True
    except ProcessLookupError: return False
    except PermissionError: return True

def lock(a):
    p = os.path.join(a.out_dir, "benchmark.lock")
    if os.path.exists(p):
        try: pid = int(open(p).read())
        except ValueError: pid = -1
        if pid > 0 and pid_alive(pid):
            sys.exit(f"Another benchmark instance is running (pid {pid}). Remove {p} if that is stale.")
    open(p, "w").write(str(os.getpid()))

def run_all(a):
    os.makedirs(a.out_dir, exist_ok=True)
    cfg = {"code_dir": a.code_dir, "out_dir": a.out_dir, "base_model": a.base_model, "ft_model": a.ft_model,
           "postprocess": a.postprocess, "clean_input": a.clean_input, "max_repairs": a.max_repairs, "seed": a.seed,
           "allow_no_batfish": a.allow_no_batfish, "batfish_wait_min": a.batfish_wait_min}
    cfg_path = os.path.join(a.out_dir, "config.json")
    if os.path.exists(cfg_path) and not a.force_config:
        old = json.load(open(cfg_path))
        diff = {k: (old.get(k), cfg[k]) for k in ("base_model", "ft_model", "postprocess", "clean_input", "max_repairs", "seed") if old.get(k) != cfg[k]}
        if diff: sys.exit(f"Settings differ from the saved run {diff}. Use a new --out-dir (or --force-config).")
    json.dump(cfg, open(cfg_path, "w"), indent=1)
    if a.allow_no_batfish:
        print(">> WARNING: running with Batfish DISABLED (--no-batfish). Results use local validators only: do NOT present them as Batfish-validated.", flush=True)
    else:
        print(">> Running Batfish self-test before starting (use --no-batfish to skip; results then are local-validators only) ...", flush=True)
        rc = subprocess.run([sys.executable, os.path.abspath(__file__), "check", "--code-dir", a.code_dir],
                            env=dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")).returncode
        status_txt = {0: "healthy", 2: "degraded (FileLines serialisation bug on the server)"}.get(rc, "down")
        os.makedirs(a.out_dir, exist_ok=True); json.dump({"batfish_status": status_txt, "checked": now()}, open(os.path.join(a.out_dir, "batfish_status.json"), "w"))
        if rc == 2:
            print("\n>> WARNING: Batfish is reachable but DEGRADED (see VERDICT above). Continuing, exactly as your original runs did. "
                  "Batfish findings are lost whenever it reports issues; the share is reported as Batfish_API_Errors in the CSVs.\n", flush=True)
        elif rc != 0:
            print("\n>> STOPPED: Batfish is not working, so the benchmark would not be comparable to a Batfish-validated run.\n"
                  ">> Fix the VM server (see hints above) or consciously run with  --no-batfish", flush=True)
            sys.exit(6)
    lock(a)
    L = os.path.join(a.out_dir, "benchmark.log")
    order = get_order(a)
    log(f"{len(order)} requirements in fixed order; variants: {a.variants}; milestones: {a.milestones}", L)
    seed_existing(a, order)
    # group by model to minimise Ollama model swaps
    vs = sorted(a.variants, key=lambda v: (VARIANTS[v]["model"], ["zeroshot", "rag", "vanguard"].index(v.split("_")[0]) if v.split("_")[0] in ("zeroshot", "rag", "vanguard") else 9, v))
    for n in sorted({m for m in a.milestones if m < len(order)} | {len(order)}):   # last milestone = ALL requirements
        log(f"=== milestone {n} ===", L)
        for v in vs: ensure_target(a, v, n, cfg_path)
        dashboard(a, n)
        report(a, n, order)
    log("BENCHMARK COMPLETE", L)

def check_batfish(a):
    """Self-test of YOUR Batfish API with YOUR BatfishVerifier. Returns 'healthy' | 'degraded' | 'down'."""
    sys.path.insert(0, a.code_dir); os.chdir(a.code_dir)
    import ultimate_pipeline as up
    from batfish_verifier import BatfishVerifier
    v = BatfishVerifier(host=up.BATFISH_HOST, port=up.BATFISH_PORT); base = v.base_url
    print(f"\n=== BATFISH SELF-TEST: {base} ===")
    try:
        r = v.session.get(f"{base}/health", timeout=8)
        print(f"GET /health -> HTTP {r.status_code}: {r.text[:200].strip()!r}")
        if r.status_code != 200:
            print("VERDICT: DOWN. Your client only treats Batfish as up if GET /health returns 200 (server has no /health route or another app is on this port)."); return "down"
    except Exception as e:
        print(f"GET /health -> FAILED: {e}\nVERDICT: DOWN. Cannot reach {base}. Is the VM up and verifier running?"); return "down"
    full = ["hostname Router1", "interface GigabitEthernet0/0", "ip address 10.0.0.1 255.255.255.0", "no shutdown", "router ospf 1",
            "network 10.0.0.0 0.0.0.255 area 0"]
    samples = [("Router1", ["interface GigabitEthernet0/0", "ip address 10.0.0.1 255.255.255.0", "no shutdown"]), ("Router1", full), ("DeviceName", full)]
    ok = filelines = http_bad = 0
    for dev, cmds in samples:
        t0 = time.time()
        try:
            r = v.session.post(f"{base}/syntax", json={"device_name": dev, "llm_response": cmds}, timeout=40)
            body = r.text; j = None
            try: j = r.json()
            except Exception: pass
            print(f"POST /syntax device='{dev}' ({len(cmds)} cmds) -> HTTP {r.status_code} in {time.time() - t0:.1f}s: {body[:150].strip()!r}")
            if r.status_code != 200 or j is None: http_bad += 1
            elif j.get("result") == "Successful": ok += 1
            elif "FileLines" in str(j.get("error", "")): filelines += 1
            else: http_bad += 0
        except Exception as e:
            print(f"POST /syntax device='{dev}' -> FAILED: {e}"); http_bad += 1
    if http_bad:
        print("VERDICT: DOWN. /syntax returns HTTP errors / non-JSON (unhandled exception in the server or Batfish service not running).\n"
              "  Check the terminal where the verifier runs (traceback) and `docker ps` for the batfish container."); return "down"
    if filelines:
        print("VERDICT: DEGRADED. Batfish is reachable and analysing, but the server crashes while serialising its answer:\n"
              "  'Object of type FileLines is not JSON serializable' (verifier_2.py, jsonify in syntax_check).\n"
              "  Whenever Batfish reports init issues, the findings are LOST and the client only receives this error.\n"
              "  This is the same behaviour as in your original run (92/150 results). To fix it, add right after `app = Flask(__name__)`:\n"
              "      app.json.default = lambda o: str(o)\n"
              "  and restart the server. NOTE: if you fix it, the reused VANGUARD (fine-tuned) rows were scored with the buggy server and are no longer comparable."); return "degraded"
    print("VERDICT: HEALTHY (/health 200 and /syntax answers Successful)."); return "healthy"

def status(a):
    order = get_order(a); print(f"requirements: {len(order)}")
    for v in a.variants:
        rows = read_rows(jl_path(a.out_dir, v)); t = [r["Total_Time"] for r in rows.values() if not r.get("Reused")]
        left = len(order) - len(rows); eta = (left * sum(t) / len(t) / 3600) if t else float("nan")
        print(f"{v:18s} done={len(rows):3d}/{len(order)}  valid={sum(bool(r['Is Valid']) for r in rows.values()):3d}  ETA~{eta:.1f}h")


# ----------------------------------------------------------------------------- CLI
def main():
    try: sys.stdout.reconfigure(errors="replace"); sys.stderr.reconfigure(errors="replace")
    except Exception: pass
    argv = sys.argv[1:]
    if not argv or argv[0] not in ("run", "status", "report", "worker", "check"): argv = ["run"] + argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "status", "report", "worker", "check"])
    ap.add_argument("--code-dir", default="."); ap.add_argument("--labels-xlsx", default=None)
    ap.add_argument("--out-dir", default="benchmark_out")
    ap.add_argument("--set", choices=list(SETS), default="core", help="core=zeroshot_base,rag_base,vanguard_base,vanguard_ft | full=+ft variants | all=+style")
    ap.add_argument("--variants", default=None, help="comma list overriding --set")
    ap.add_argument("--milestones", default=",".join(map(str, MILESTONES)))
    ap.add_argument("--existing-vanguard", default=None, help="finished ultimate_results.csv (default: <code-dir>/ultimate_results.csv)")
    ap.add_argument("--reference", default="vanguard_ft")
    ap.add_argument("--base-model", default=BASE_MODEL); ap.add_argument("--ft-model", default=FT_MODEL)
    ap.add_argument("--postprocess", choices=["full", "none"], default="full")
    ap.add_argument("--clean-input", action="store_true", help="send only the requirement text (default reproduces the original run: whole CSV line)")
    ap.add_argument("--max-repairs", type=int, default=3); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-batfish", "--allow-no-batfish", dest="allow_no_batfish", action="store_true", help="skip Batfish entirely (local validators only; not comparable to Batfish-validated results)"); ap.add_argument("--batfish-wait-min", type=int, default=120)
    ap.add_argument("--watchdog-min", type=int, default=60); ap.add_argument("--max-stalls", type=int, default=6)
    ap.add_argument("--force-config", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--no-reuse", action="store_true", help="do NOT reuse the finished VANGUARD (fine-tuned) run; run it again with the current Batfish server")
    ap.add_argument("--quiet", action="store_true", help="show only '>>' summary lines (hide the pipeline's own detailed prints)")
    ap.add_argument("--n", type=int, default=None, help="report: milestone size")
    ap.add_argument("--variant"); ap.add_argument("--target-n", type=int); ap.add_argument("--config")
    a = ap.parse_args(argv)
    a.code_dir = os.path.abspath(a.code_dir); a.out_dir = os.path.abspath(a.out_dir)
    if a.labels_xlsx: a.labels_xlsx = os.path.abspath(a.labels_xlsx)
    if a.existing_vanguard: a.existing_vanguard = os.path.abspath(a.existing_vanguard)
    a.variants = [v for v in (a.variants.split(",") if a.variants else SETS[a.set]) if v in VARIANTS]
    a.milestones = sorted({int(x) for x in str(a.milestones).split(",") if x})
    if a.cmd == "worker": sys.exit(worker(a))
    if a.cmd == "status": return status(a)
    if a.cmd == "check": sys.exit({"healthy": 0, "degraded": 2, "down": 1}[check_batfish(a)])
    if a.cmd == "report":
        order = get_order(a); order_n = a.n or min(max((count_done(a, v, len(order)) for v in a.variants), default=0), len(order))
        return report(a, order_n, order)
    run_all(a)

if __name__ == "__main__":
    main()
