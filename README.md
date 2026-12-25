# VANGUARD — Validation-Assisted Multi-Agent Pipeline for Automated Network Device Self-Configuration

Research code, data and intermediate results behind **VANGUARD** (*Validation-Assisted Network Generation with Unified
Agent Reasoning and Delivery*): a multi-agent pipeline that turns a natural-language network requirement into a validated
device configuration through a closed loop of **generation → parallel validation → bounded iterative repair**.
Cisco IOS is the concrete platform used for the experiments; the pipeline core is designed to be vendor-independent.

> **Status: work in progress.** This repository intentionally contains the *whole* research trail (early RAG scripts,
> every intermediate version, raw results and the final pipeline), not only the final version. See
> [Research progress](#research-progress) to navigate it. Items marked **TODO** still need to be confirmed by the authors.

**Authors:** Oscar G. Lira (State University of Campinas), Oscar M. Caicedo (Universidad del Cauca),
Nelson L. S. da Fonseca (State University of Campinas).

---

## 1. What VANGUARD does

```
 natural-language requirement
          │
          ▼
 ┌────────────────────── generation stage ──────────────────────┐
 │ Classifier → Decomposer → RAG (FAISS + SentenceTransformer)  │
 │                         → Generator (fine-tuned Zephyr via Ollama)
 └───────────────────────────────┬──────────────────────────────┘
                                 ▼
 ┌──────────── parallel validation (3 validators + format check) ────────────┐
 │ Syntax (local rules)   Semantic (Batfish API + local heuristics)   Coverage│
 └───────────────────────────────┬────────────────────────────────────────────┘
                                 ▼  Fused Validation Score (FVS) + acceptance rule
        accepted ──► cache + output        rejected ──► Self-Critic ──► Repair (≤ 3 attempts)
                                                         │                       │
                                                         └──── re-validate ◄─────┘
 support agents: Cache (MD5 key) · Checkpoint (JSON, resumable)         unresolved → REVIEW
```

Twelve cooperating agents: Classifier, Decomposer, RAG, Generator, Syntax Validator, Semantic (Batfish) Validator,
Coverage Validator, Validation Orchestrator, Self-Critic, Repair, Cache, Checkpoint.

## 2. Research progress

The repository follows the way the work evolved (dates come from file timestamps; the paper describes the same
progression as a five-stage case study: raw RAG → refined corpus → structured metadata → task decomposition → closed loop).

| Period | Stage | Main files |
|---|---|---|
| Dec 2025 | **Foundations.** Requirement datasets, fine-tuned Zephyr model exported to GGUF and served with Ollama, first RAG scripts, first synthetic RAG corpus. | `requirements/`, `Modelfile`, `zephyr-config-agent.Q4_K_M.gguf` (not in repo), `request_rag.py`, `request_rag_zephyr.py`, `Request_v7.py`, `generated_data.csv`, `generation_progress.json` |
| Mar 2026 | **Raw RAG iterations (V2–V4).** Successive refinements of the retrieval+generation script; results per version. | `request_rag_zephyrV2.py`, `V3.py`, `V4.py`, `rag_enhanced_results*.csv`, `last_processed_*.txt` |
| May 2026 | **Corpus improvement and V5/V6.** Cleaning/normalising the RAG corpus, improved databases, new script versions. | `improve_rag_database.py`, `improved2.py`, `generated_data_improved.csv`, `generated_data_improved2.csv`, `request_rag_zephyrV5.py`, `request_rag_zephyrV6.py`, `rag_enhanced_results_V5/V6.csv` |
| Jun 2026 | **Retrieval-depth and prompt studies.** Top-k experiments (1/3/5/10), reference runs, mandatory/strict-commands variants, plotting. | `request_rag_zephyr_topks.py`, `request_rag_zephyr_top_10.py`, `request_rag_zephyr_mandatory_commands.py`, `rag_enhanced_results_V5_top_*.csv`, `results k/`, `results k 10/`, `Results Strict Commands/`, `graficas.py` |
| Aug 2026 | **Verification-driven pipeline.** Structured parsing, templates, local Cisco validator, Batfish verification, first closed-loop pipelines, then the final VANGUARD pipeline. | `structured_parser.py`, `template_system.py`, `cisco_validator.py`, `batfish_verifier.py`, `verification_rag.py`, `run_pipeline.py`, `run_pipeline2.py`, `rag_enhanced_system.py`, `ultimate_validator.py`, `ultimate_pipeline.py`, `checkpoint_v3.json`, `checkpoint_v5_batfish.json`, `ultimate_checkpoint.json`, `ultimate_results_v1.csv`, `verification_results_*.csv` |
| Aug 2026 | **Future-work notebooks.** | `RDS_EDGE_FUTUREWORK.ipynb`, `RDS_EDGE_FUTUREWORK_2.ipynb` — **TODO: one-line description** |
| Dec 2025–Aug 2026 | **Result snapshots** from the different phases. | `Resultados 30_04/`, `results/`, `results improved/`, `results_FINAL_1/` |
| Dec 2026 | **Baseline benchmark** (zero-shot, RAG-only, VANGUARD with base vs fine-tuned model) with milestone reports at 25/50/100/140/all requirements. | `vanguard_benchmark.py` (current), `run_baselines.py` + `aggregate_results.py` + `baseline/` (first, superseded drafts) |

**TODO (authors):** map each `request_rag_zephyr*.py` version to what changed (retrieval depth, prompt, corpus,
post-processing) — the file names above only record *when*, not *what*.

## 3. Repository layout

```
.
├── ultimate_pipeline.py        # VANGUARD: full closed-loop pipeline (entry point)
├── ultimate_validator.py       # fuses local syntax + Batfish + coverage validators, FVS, acceptance
├── cisco_validator.py          # local Cisco IOS rule-based validator
├── batfish_verifier.py         # client for the Batfish HTTP API (verifier running on a VM)
├── rag_enhanced_system.py      # FAISS + SentenceTransformer retrieval over the verified corpus
├── structured_parser.py        # structured parameter extraction
├── template_system.py          # command templates / rule-based post-processing
├── verification_rag.py         # verification-first RAG orchestration (earlier design)
├── run_pipeline.py, run_pipeline2.py   # intermediate closed-loop pipelines; run_pipeline2 = V5 + Batfish (see 5.1)
├── request_rag*.py, Request_v7.py      # RAG-only scripts, versions V1…V6, top-k, mandatory-commands
├── improve_rag_database.py, improved2.py   # corpus cleaning / improvement
├── generated_data*.csv         # RAG corpus (original and improved versions)
├── requirements/               # 5 requirement datasets (ACL, config, interfaces, netstat/routing, QoS)
├── requirements_questions.csv  # TODO: describe
├── Modelfile                   # Ollama model definition for the fine-tuned model
├── vanguard_benchmark.py       # baseline benchmark (resumable, milestone reports)
├── graficas.py, fix_checkpoint.py
├── rag_enhanced_results*.csv, results*/, Resultados 30_04/   # raw outputs per phase
└── ultimate_checkpoint.json, ultimate_results_v1.csv         # finished VANGUARD run
```

Not versioned (see [Large files](#7-large-files)): `zephyr-config-agent.Q4_K_M.gguf` (4.4 GB), `benchmark_out/`,
`baseline.zip`, `__pycache__/`.

## 4. Setup

**Requirements.** Python 3.10+, [Ollama](https://ollama.com), and a Batfish service reachable over HTTP.

```bash
pip install pandas numpy requests faiss-cpu sentence-transformers ollama matplotlib openpyxl   # TODO: pin versions (requirements.txt)
```

**Models (Ollama).**
```bash
ollama pull zephyr                                          # original model (used by the *_base baselines)
ollama create zephyr-finetuned -f Modelfile                 # fine-tuned model; Modelfile points to the GGUF file
```
The GGUF weights are not in this repository (**TODO: publish on Hugging Face / release and link here**).

**Batfish.** The pipeline calls a small Flask service (`verifier` script on the Batfish VM; default
`192.168.56.110:5000`, set in `ultimate_pipeline.py`) with endpoints `GET /health` and `POST /syntax`.
The server script is not part of this repository (**TODO: add it**).

## 5. Running

**VANGUARD (original pipeline).** Reads every CSV in `requirements/`, writes `ultimate_results*.csv` and a resumable
`ultimate_checkpoint.json`:
```bash
python ultimate_pipeline.py
```

### 5.1 Run the fine-tuned model with `run_pipeline2.py` (V5 + Batfish)

`run_pipeline2.py` is the earlier closed-loop pipeline ("Enhanced pipeline V5"): **requirement → classifier → decomposer →
RAG + generator → Batfish API → repair loop** (up to 3 repair attempts, `MIN_SCORE = 0.95`). It uses the fine-tuned model
`zephyr-finetuned:latest`, the local validators (`cisco_validator.py`), the RAG corpus `generated_data_improved2.csv` and the
Batfish client `batfish_verifier.py`.

**Step 1 – Create the fine-tuned model in Ollama** (once). The weights are not in the repo; put the GGUF next to `Modelfile`
(or fix the `FROM` path inside it):
```bash
ollama create zephyr-finetuned -f Modelfile
ollama list                      # must show zephyr-finetuned:latest
```

**Step 2 – Make sure Batfish really works.** Start the Batfish service and the verifier script on the VM, then from this machine:
```bash
curl http://192.168.56.110:5000/health          # must return HTTP 200 ("status": "healthy")
python vanguard_benchmark.py check              # optional: full self-test (healthy / degraded / down)
```
`run_pipeline2.py` ignores the result of `initialize()`: if Batfish is down it keeps running and every validation silently
becomes *"Batfish not initialized"*. Check first.

**Step 3 – Run** from the repository root (the folder that contains `requirements/`):
```bat
cd /d "C:\path\to\RAG - Vanguard"
python run_pipeline2.py
```
It loads every CSV in `requirements/`, prints the evaluation of each requirement (scores, Batfish errors, repairs) and a
summary at the end. No arguments and no prompts: it runs unattended.

| Item | Value |
|---|---|
| Output table | `verification_results_v5_batfish.csv` (overwritten at each run) |
| Checkpoint (resume) | `checkpoint_v5_batfish.json`, saved after every requirement |
| Resume | stop with Ctrl+C and run the same command again: it continues from `last_index + 1` |
| Checkpoint cleanup | deleted automatically when **all** requirements are done; a new run then starts from scratch, so copy the CSV first |
| Model | `MODEL_NAME` at the top of the file (`zephyr-finetuned:latest`) |
| Batfish address | hard-coded in `main()`: `BatfishVerifier(host="192.168.56.110", port=5000)` |

**Run the original (non-fine-tuned) model with the same script** — edit one line and use a separate checkpoint/output so
nothing is mixed:
```python
MODEL_NAME      = "zephyr:latest"                          # ollama pull zephyr
OUTPUT_FILE     = "verification_results_v5_base.csv"
CHECKPOINT_FILE = "checkpoint_v5_base.json"
```

**Troubleshooting**

| Symptom | Likely cause / fix |
|---|---|
| `model 'zephyr-finetuned' not found` | Step 1 not done; check `ollama list` and that the Ollama service is running |
| `Batfish API not accessible` / `Batfish not initialized` | VM or verifier script down, or `/health` route missing (the client requires HTTP 200 there) |
| `Object of type FileLines is not JSON serializable` | server-side bug in the verifier's `jsonify`; Batfish findings are lost (see section 6) |
| Very slow first requirement | Ollama is loading the model; later requirements are faster |
| Restarted from 0 | the previous run finished and removed its checkpoint |

**Baseline benchmark.** One command, unattended, resumable:
```bash
python vanguard_benchmark.py check      # self-test of the Batfish API (healthy / degraded / down)
python vanguard_benchmark.py            # runs all variants stage by stage
python vanguard_benchmark.py status     # progress and ETA
python vanguard_benchmark.py --set full # adds fine-tuned zero-shot / RAG;  --set all adds "-style" baselines
python vanguard_benchmark.py --no-batfish   # local validators only (NOT Batfish-validated)
```
Variants: `zeroshot_base`, `rag_base`, `vanguard_base` (original Zephyr, no fine-tuning), `vanguard_ft` (reused from
`ultimate_checkpoint.json`), optionally `zeroshot_ft`, `rag_ft`, and our own re-implementations in the style of
reflection-only, Batfish-only and syntax-retry repair.
All variants use the same requirements, the same `UltimateValidator`, and a fixed category-stratified order, so reports
are produced when **all** variants reach 25, 50, 100, 140 and all requirements. Every requirement of every variant is
checkpointed (`benchmark_out/runs/*.jsonl`); re-running the same command resumes. Outputs in `benchmark_out/results/N_xxx/`:
`detailed_results.csv` (initial/final configuration, errors detected / corrected / remaining, validation history, repairs,
LLM and validation times, Batfish responses), `comparison_table.{csv,md,tex}`, `error_correction_summary.csv`,
`mcnemar_vs_reference.csv`, `per_category_validity.csv`, `validity.png`.

## 6. Results and known limitations (read before reusing the numbers)

* **Headline results in the paper** (140 requirements, categorical benchmark labels): 97.9 % syntax, 100 % format,
  96.4 % configuration validity for the Cisco IOS instantiation. Re-scoring the finished run with the automatic validator
  gives 94.3 % valid (132/140); the labelling procedure of the categorical labels is not documented in this repository.
* **150 vs 140 requirements.** `requirements/` holds 150 requirements; the paper reports on 140.
* **Input format.** The original runs sent the *whole CSV line* (`ID<TAB>text<TAB>category`) to the model, i.e. the
  category label was part of the input. `vanguard_benchmark.py` reproduces this by default (`--clean-input` sends text only).
* **Batfish server bug.** The Batfish verifier service returns `Object of type FileLines is not JSON serializable`
  whenever Batfish reports parse/initialisation issues, so those findings never reach the pipeline (92 of 150 results in the
  original run). `python vanguard_benchmark.py check` reports this as *DEGRADED*; fixing it requires changing the server and
  re-running VANGUARD (`--no-reuse`) so all variants share the same server behaviour.
* **Device name sent to Batfish** is the first line of the generated configuration, which is often not a real device name.
* **Corpus size.** The RAG corpus shipped here (`generated_data_improved2.csv`) has 250 examples; the paper text mentions a
  larger corpus (**TODO: reconcile**).
* Baselines marked "-style" are our own re-implementations, not the code of the cited systems.

## 7. Large files

GitHub rejects files > 100 MB. Do **not** commit `zephyr-config-agent.Q4_K_M.gguf` (4.4 GB). Use Git LFS or host it
externally, and keep it in `.gitignore`. The notebook `RDS_EDGE_FUTUREWORK.ipynb` (3.2 MB) is fine, but clear its outputs
if it contains credentials or private IPs.

## 8. Citation

```bibtex
@article{lira2026vanguard,
  title   = {VANGUARD: A Validation-Assisted Multi-Agent Pipeline for Automated Network Device Self-Configuration},
  author  = {Lira, Oscar G. and Caicedo, Oscar M. and da Fonseca, Nelson L. S.},
  journal = {TODO},
  year    = {2026}
}
```
Related prior work: *Large language models for zero touch network configuration management*, IEEE Commun. Mag., 63(7), 2025.

## 9. License

**TODO:** choose a license (e.g. MIT / Apache-2.0) and add a `LICENSE` file.
