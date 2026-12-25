#!/usr/bin/env python3
"""
run_baselines.py -- baselines for VANGUARD, built on YOUR modules (ultimate_pipeline,
rag_enhanced_system, ultimate_validator). Same 140 requirements, same validator, same
Ollama sampling options (they live in ultimate_pipeline.call_model).

Usage (run from, or point --code-dir to, the folder with ultimate_pipeline.py):
  python run_baselines.py --variant zeroshot_base --code-dir /path/to/vanguard
  python run_baselines.py --list
Resumable: one JSONL line per requirement; re-running continues where it stopped.
"""
import argparse, json, os, sys, time
from datetime import datetime

BASE_MODEL_DEFAULT = "zephyr:latest"            # original, NOT fine-tuned (ollama pull zephyr)
FT_MODEL_DEFAULT = "zephyr-finetuned:latest"    # the model used in ultimate_pipeline.py

# feedback: none | full (VANGUARD) | batfish | local | llm_reflect
VARIANTS = {
    # --- requested by you ---
    "zeroshot_base":   dict(model="base", classify=False, decompose=False, rag=False, feedback="none"),
    "zeroshot_ft":     dict(model="ft",   classify=False, decompose=False, rag=False, feedback="none"),
    "vanguard_base":   dict(model="base", classify=True,  decompose=True,  rag=True,  feedback="full"),
    "vanguard_ft":     dict(model="ft",   classify=True,  decompose=True,  rag=True,  feedback="full"),
    # --- ablation-style, cheap ---
    "rag_base":        dict(model="base", classify=False, decompose=False, rag=True,  feedback="none"),
    "rag_ft":          dict(model="ft",   classify=False, decompose=False, rag=True,  feedback="none"),
    # --- "-style" comparisons (our own re-implementations, label them as such in the paper) ---
    "llm_reflect_ft":  dict(model="ft",   classify=False, decompose=True,  rag=True,  feedback="llm_reflect"),  # reflection w/o external validators (MNC-style)
    "batfish_only_ft": dict(model="ft",   classify=False, decompose=True,  rag=True,  feedback="batfish"),      # single verification signal (Asadli/MoCS-style)
    "syntax_retry_ft": dict(model="ft",   classify=False, decompose=False, rag=True,  feedback="local"),        # retry on syntax errors only
}

def zero_shot_prompt(req):
    return (f"Generate the Cisco IOS configuration for the following requirement.\n\n"
            f"REQUIREMENT: {req}\n\nOutput ONLY commands in exactly this format:\n"
            f"DeviceName\n~~~\ncommand1\ncommand2\n~~~")

def rag_prompt(req, guidance):
    ex = guidance.get("pattern_examples", "")
    return (f"Generate the Cisco IOS configuration for the following requirement.\n\n"
            f"REQUIREMENT: {req}\n\nREFERENCE PATTERNS:\n{ex}\n\n"
            f"Output ONLY commands in exactly this format:\nDeviceName\n~~~\ncommand1\ncommand2\n~~~")

def reflect_prompt(req, config):
    return (f"Review this Cisco IOS configuration against the requirement. Find anything missing or wrong "
            f"(missing 'no shutdown', missing objectives, bad syntax) and return the corrected full configuration.\n\n"
            f"REQUIREMENT: {req}\n\nCONFIGURATION:\n{config}\n\n"
            f"Return ONLY the configuration in the format:\nDeviceName\n~~~\ncommands\n~~~")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant"); ap.add_argument("--list", action="store_true")
    ap.add_argument("--code-dir", default=".")
    ap.add_argument("--labels-xlsx", default=None, help="resultados_ultimate.xlsx (defines the 140 requirements)")
    ap.add_argument("--base-model", default=BASE_MODEL_DEFAULT)
    ap.add_argument("--ft-model", default=FT_MODEL_DEFAULT)
    ap.add_argument("--out-dir", default="baseline_results")
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N requirements")
    ap.add_argument("--postprocess", choices=["full", "none"], default="full",
                    help="full = VANGUARD's cleaning chain for every variant (default, isolates the pipeline); none = raw output")
    ap.add_argument("--max-repairs", type=int, default=3)
    ap.add_argument("--clean-input", action="store_true",
                    help="feed only the requirement text. DEFAULT reproduces your original run, where the whole CSV line "
                         "('1<TAB>Allow HTTP...<TAB>Access-lists', i.e. incl. ID and category label) was sent to the model")
    ap.add_argument("--allow-no-batfish", action="store_true")
    a = ap.parse_args()
    if a.list:
        for k, v in VARIANTS.items(): print(f"{k:18s} {v}")
        return
    if a.variant not in VARIANTS: sys.exit("unknown --variant (use --list)")
    cfg = VARIANTS[a.variant]

    code = os.path.abspath(a.code_dir); sys.path.insert(0, code); os.chdir(code)
    import pandas as pd
    import ultimate_pipeline as up
    from rag_enhanced_system import EnhancedRAGSystem
    from ultimate_validator import UltimateValidator

    up.MODEL_NAME = a.base_model if cfg["model"] == "base" else a.ft_model   # call_model reads this global
    # requirements: the same 140 used in the paper
    def key(r):   # middle field of 'ID<TAB>text<TAB>type'
        p = r.split("\t"); return (p[1] if len(p) > 1 else r).strip()[:80]
    reqs = up.load_requirements(up.REQUIREMENTS_DIR)
    if a.labels_xlsx:
        keep = {key(r) for r in pd.read_excel(a.labels_xlsx)["Requirement"].astype(str)}
        reqs = [r for r in reqs if key(r) in keep]
    if a.clean_input:
        reqs = [r.split("\t")[1].strip() if "\t" in r else r for r in reqs]
    if a.limit: reqs = reqs[:a.limit]
    print(f"[{a.variant}] model={up.MODEL_NAME} n={len(reqs)}")

    os.makedirs(a.out_dir, exist_ok=True)
    jl = os.path.join(a.out_dir, f"{a.variant}.jsonl")
    done = {}
    if os.path.exists(jl):
        for line in open(jl, encoding="utf-8"):
            r = json.loads(line); done[r["Requirement_full"]] = r

    rag = EnhancedRAGSystem(up.RAG_DATASET) if cfg["rag"] or cfg["feedback"] == "full" else None
    val = UltimateValidator(batfish_host=up.BATFISH_HOST, batfish_port=up.BATFISH_PORT)
    ok = val.initialize()
    if not ok and not a.allow_no_batfish:
        sys.exit("Batfish API not reachable -> results would NOT be comparable. Start the VM or pass --allow-no-batfish.")

    def clean(raw, device_hint=None):
        if a.postprocess == "none":
            return device_hint or "Router", None, raw
        dev, cmds = up.extract_commands_only(raw)
        cmds = up.filter_unwanted_commands(up.normalize_protocols(cmds))
        seen, uniq = set(), []
        for c in cmds:
            if c and c.lower() not in seen: seen.add(c.lower()); uniq.append(c)
        return dev, uniq, up.build_clean_config(dev, uniq)

    def to_row(req, score, config, **kw):
        return {"Requirement_full": req, "Requirement": req[:100], "Variant": a.variant, "Model": up.MODEL_NAME,
                "Syntax Score": score.syntax_score, "Format Score": score.format_score,
                "Semantic Score": score.semantic_score, "Coverage Score": score.coverage_score,
                "Overall Score": score.overall_score, "Is Valid": bool(score.is_valid),
                "Errors": len(score.errors), "Configuration": config,
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), **kw}

    def filt(score):
        t = {"batfish": "batfish", "local": "local"}.get(cfg["feedback"])
        return [e for e in score.errors if e.get("type") == t] if t else score.errors

    def run_one(req):
        t0 = time.time()
        if cfg["feedback"] == "full":     # exact VANGUARD code path (cache off: requirements are unique)
            r = up.process_requirement(req, rag, val, up.ConfigCache())
            s = r["validation_score"]
            if isinstance(s, dict):
                raise RuntimeError("cache returned dict; unexpected")
            return to_row(req, s, r["final_config"], Type=r.get("type", ""), Repair_Attempts=r.get("repair_attempts", 0),
                          Self_Critic=r.get("self_critic_used", False), Total_Time=time.time() - t0)
        steps, rtype = "", ""
        if cfg["decompose"]:
            steps = up.call_model(req, system_prompt=up.get_goal_decomposition_prompt(req))
        if cfg["rag"]:
            g = rag.retrieve_guidance(req)
            prompt = up.get_enhanced_prompt(req, g, steps) if cfg["decompose"] else rag_prompt(req, g)
        else:
            prompt = zero_shot_prompt(req)
        dev, cmds, config = clean(up.call_model(prompt))
        score = val.validate(config, req, dev or "Router")
        attempts = 0
        fb = cfg["feedback"]
        while fb != "none" and attempts < a.max_repairs:
            errs = filt(score) if fb != "llm_reflect" else []
            if fb == "llm_reflect":
                if attempts >= 2: break                       # 2 reflection rounds, no external signal
                p = reflect_prompt(req, config)
            else:
                if not errs: break                            # selected validator is satisfied
                p = up.get_ultimate_repair_prompt(req, config, errs)
            attempts += 1
            raw = up.call_model(p)
            if not raw or raw.startswith("Error:"): break
            d2, c2, new = clean(raw, dev)
            if c2 is not None and not c2: break
            config, dev = new, (dev or d2)
            score = val.validate(config, req, dev or "Router")
        return to_row(req, score, config, Type=rtype, Repair_Attempts=attempts, Self_Critic=False,
                      Total_Time=time.time() - t0)

    for i, req in enumerate(reqs):
        if req in done: continue
        try:
            row = run_one(req)
        except Exception as e:
            print(f"  ! error on #{i}: {e}"); continue
        with open(jl, "a", encoding="utf-8") as f: f.write(json.dumps(row, default=str) + "\n")
        done[req] = row
        v = sum(1 for r in done.values() if r["Is Valid"])
        print(f"[{a.variant}] {len(done)}/{len(reqs)} valid={v} last={row['Overall Score']:.2f} t={row['Total_Time']:.0f}s")

    rows = [done[r] for r in reqs if r in done]
    pd.DataFrame(rows).drop(columns=["Requirement_full"]).to_csv(
        os.path.join(a.out_dir, f"{a.variant}.csv"), index=False, encoding="utf-8-sig")
    print("done ->", os.path.join(a.out_dir, f"{a.variant}.csv"))

if __name__ == "__main__":
    main()
