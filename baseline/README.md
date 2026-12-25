# Baselines for VANGUARD

Copy `run_baselines.py` and `aggregate_results.py` next to `ultimate_pipeline.py` (or use `--code-dir`).
Needs: Ollama running, Batfish VM up (192.168.56.110:5000), `ollama pull zephyr` (original, not fine-tuned).

```bash
X="../results_FINAL_1/results FINAL/resultados_ultimate.xlsx"     # defines the 140 requirements
python run_baselines.py --list
python run_baselines.py --variant zeroshot_base --labels-xlsx "$X"   # fastest first
python run_baselines.py --variant rag_base      --labels-xlsx "$X"
python run_baselines.py --variant vanguard_base --labels-xlsx "$X"   # longest
# optional: zeroshot_ft rag_ft llm_reflect_ft batfish_only_ft syntax_retry_ft
python aggregate_results.py --labels-xlsx "$X" --existing-vanguard ultimate_results.csv --reference vanguard_ft
```
- Resumable (one JSONL line per requirement in `baseline_results/`). Stop with Ctrl+C and rerun the same command.
- `vanguard_ft` = your finished `ultimate_results.csv` restricted to the 140 requirements (no rerun needed).
- Default input reproduces your original run (whole tab-separated CSV line, incl. ID and category label). `--clean-input` sends only the text.
- All variants are scored by the same `UltimateValidator`; `--postprocess none` scores raw model output instead.
- `*_ft` "-style" variants are our own re-implementations, not the cited systems.
