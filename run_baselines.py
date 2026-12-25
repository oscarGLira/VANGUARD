
#!/usr/bin/env python3
"""
run_baselines.py

Baseline experiments for VANGUARD.

Requirements are loaded directly from:
    <project-directory>/requirements/

The requirements directory contains the five original requirement files.
No Excel file or external labels file is required.

Supported variants:
    zeroshot_base
    zeroshot_ft
    vanguard_base
    vanguard_ft
    rag_base
    rag_ft
    llm_reflect_ft
    batfish_only_ft
    syntax_retry_ft

Results:
    baseline_results/<variant>.jsonl
    baseline_results/<variant>.csv

Execution is resumable: completed requirements are skipped automatically.
"""

import argparse
import json
import os
import sys
import time

from datetime import datetime


BASE_MODEL_DEFAULT = "zephyr:latest"
FT_MODEL_DEFAULT = "zephyr-finetuned:latest"


VARIANTS = {
    "zeroshot_base": {
        "model": "base",
        "classify": False,
        "decompose": False,
        "rag": False,
        "feedback": "none",
    },

    "zeroshot_ft": {
        "model": "ft",
        "classify": False,
        "decompose": False,
        "rag": False,
        "feedback": "none",
    },

    "vanguard_base": {
        "model": "base",
        "classify": True,
        "decompose": True,
        "rag": True,
        "feedback": "full",
    },

    "vanguard_ft": {
        "model": "ft",
        "classify": True,
        "decompose": True,
        "rag": True,
        "feedback": "full",
    },

    "rag_base": {
        "model": "base",
        "classify": False,
        "decompose": False,
        "rag": True,
        "feedback": "none",
    },

    "rag_ft": {
        "model": "ft",
        "classify": False,
        "decompose": False,
        "rag": True,
        "feedback": "none",
    },

    "llm_reflect_ft": {
        "model": "ft",
        "classify": False,
        "decompose": True,
        "rag": True,
        "feedback": "llm_reflect",
    },

    "batfish_only_ft": {
        "model": "ft",
        "classify": False,
        "decompose": True,
        "rag": True,
        "feedback": "batfish",
    },

    "syntax_retry_ft": {
        "model": "ft",
        "classify": False,
        "decompose": False,
        "rag": True,
        "feedback": "local",
    },
}


def zero_shot_prompt(req):
    return (
        "Generate the Cisco IOS configuration for the following requirement.\n\n"
        f"REQUIREMENT: {req}\n\n"
        "Output ONLY commands in exactly this format:\n"
        "DeviceName\n"
        "~~~\n"
        "command1\n"
        "command2\n"
        "~~~"
    )


def rag_prompt(req, guidance):
    examples = guidance.get("pattern_examples", "")

    return (
        "Generate the Cisco IOS configuration for the following requirement.\n\n"
        f"REQUIREMENT: {req}\n\n"
        f"REFERENCE PATTERNS:\n{examples}\n\n"
        "Output ONLY commands in exactly this format:\n"
        "DeviceName\n"
        "~~~\n"
        "command1\n"
        "command2\n"
        "~~~"
    )


def reflect_prompt(req, config):
    return (
        "Review this Cisco IOS configuration against the requirement. "
        "Find anything missing or wrong (missing 'no shutdown', "
        "missing objectives, bad syntax) and return the corrected "
        "full configuration.\n\n"
        f"REQUIREMENT: {req}\n\n"
        f"CONFIGURATION:\n{config}\n\n"
        "Return ONLY the configuration in the format:\n"
        "DeviceName\n"
        "~~~\n"
        "commands\n"
        "~~~"
    )


def load_project_requirements(code_dir, pipeline):
    """
    Load the original requirements directly from the project's
    requirements directory.

    No Excel workbook, labels file, or external filtering is used.
    """

    requirements_dir = os.path.join(code_dir, "requirements")

    if not os.path.isdir(requirements_dir):
        raise FileNotFoundError(
            "Requirements directory not found:\n"
            f"{requirements_dir}"
        )

    print("\nLoading original requirements...")
    print(f"Requirements directory: {requirements_dir}")

    reqs = pipeline.load_requirements(requirements_dir)

    if not reqs:
        raise RuntimeError(
            "No requirements were loaded. "
            "Check the five files inside the requirements directory "
            "and the load_requirements() implementation."
        )

    print(f"Successfully loaded {len(reqs)} requirements.")

    return reqs


def main():

    parser = argparse.ArgumentParser(
        description="Run VANGUARD baseline experiments."
    )

    parser.add_argument(
        "--variant",
        type=str,
        help="Experimental variant to execute."
    )

    parser.add_argument(
        "--list",
        action="store_true",
        help="List all available experimental variants."
    )

    parser.add_argument(
        "--code-dir",
        default=".",
        help="Project directory containing ultimate_pipeline.py and requirements/."
    )

    parser.add_argument(
        "--base-model",
        default=BASE_MODEL_DEFAULT,
        help="Original/base Ollama model."
    )

    parser.add_argument(
        "--ft-model",
        default=FT_MODEL_DEFAULT,
        help="Fine-tuned Ollama model."
    )

    parser.add_argument(
        "--out-dir",
        default="baseline_results",
        help="Directory where experimental results are stored."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Debug mode: execute only the first N requirements."
    )

    parser.add_argument(
        "--postprocess",
        choices=["full", "none"],
        default="full",
        help=(
            "full = use VANGUARD cleaning pipeline; "
            "none = preserve raw model output."
        )
    )

    parser.add_argument(
        "--max-repairs",
        type=int,
        default=3,
        help="Maximum repair attempts for feedback-based variants."
    )

    parser.add_argument(
        "--clean-input",
        action="store_true",
        help=(
            "Send only the requirement text to the model. "
            "By default, preserve the original complete requirement line."
        )
    )

    parser.add_argument(
        "--allow-no-batfish",
        action="store_true",
        help=(
            "Allow execution when Batfish is unavailable. "
            "Use only when intentionally accepting this limitation."
        )
    )

    args = parser.parse_args()

    if args.list:
        print("\nAvailable experimental variants:\n")

        for name, config in VARIANTS.items():
            print(f"{name:18s} {config}")

        return

    if args.variant not in VARIANTS:
        parser.error(
            "Invalid or missing --variant. "
            "Use --list to see available variants."
        )

    if args.limit < 0:
        parser.error("--limit cannot be negative.")

    if args.max_repairs < 0:
        parser.error("--max-repairs cannot be negative.")

    cfg = VARIANTS[args.variant]

    code_dir = os.path.abspath(args.code_dir)

    if not os.path.isdir(code_dir):
        sys.exit(f"Project directory does not exist: {code_dir}")

    if not os.path.isfile(os.path.join(code_dir, "ultimate_pipeline.py")):
        sys.exit(
            "ultimate_pipeline.py was not found in:\n"
            f"{code_dir}"
        )

    sys.path.insert(0, code_dir)
    os.chdir(code_dir)

    import pandas as pd
    import ultimate_pipeline as up

    from rag_enhanced_system import EnhancedRAGSystem
    from ultimate_validator import UltimateValidator

    # Select the model used by ultimate_pipeline.call_model().
    up.MODEL_NAME = (
        args.base_model
        if cfg["model"] == "base"
        else args.ft_model
    )

    # Load all requirements directly from the five original files.
    try:
        reqs = load_project_requirements(code_dir, up)
    except Exception as exc:
        sys.exit(f"Requirement loading failed: {exc}")

    # Preserve the original full requirement line unless clean-input
    # is explicitly requested.
    if args.clean_input:
        cleaned = []

        for requirement in reqs:
            parts = requirement.split("\t")

            if len(parts) > 1:
                cleaned.append(parts[1].strip())
            else:
                cleaned.append(requirement.strip())

        reqs = cleaned

    if args.limit:
        reqs = reqs[:args.limit]

    print("\n" + "=" * 65)
    print(f"EXPERIMENT: {args.variant}")
    print(f"MODEL: {up.MODEL_NAME}")
    print(f"REQUIREMENTS: {len(reqs)}")
    print(f"POSTPROCESSING: {args.postprocess}")
    print(f"MAX REPAIRS: {args.max_repairs}")
    print("=" * 65)

    # Create output directory.
    os.makedirs(args.out_dir, exist_ok=True)

    jsonl_path = os.path.join(
        args.out_dir,
        f"{args.variant}.jsonl"
    )

    csv_path = os.path.join(
        args.out_dir,
        f"{args.variant}.csv"
    )

    # Resume previously completed requirements.
    done = {}

    if os.path.exists(jsonl_path):

        print(f"\nResuming previous results: {jsonl_path}")

        with open(jsonl_path, "r", encoding="utf-8") as file:

            for line in file:

                line = line.strip()

                if not line:
                    continue

                try:
                    result = json.loads(line)

                    requirement = result.get("Requirement_full")

                    if requirement:
                        done[requirement] = result

                except json.JSONDecodeError:
                    print("Warning: skipping an invalid JSONL line.")

        print(f"Previously completed: {len(done)}")

    # Initialize RAG only for variants that require it.
    rag = None

    if cfg["rag"] or cfg["feedback"] == "full":

        print("\nInitializing Enhanced RAG system...")

        rag = EnhancedRAGSystem(up.RAG_DATASET)

    # Initialize validator.
    print("\nInitializing Ultimate Validator...")

    validator = UltimateValidator(
        batfish_host=up.BATFISH_HOST,
        batfish_port=up.BATFISH_PORT
    )

    batfish_ok = validator.initialize()

    if not batfish_ok and not args.allow_no_batfish:

        sys.exit(
            "Batfish API is not reachable. "
            "Start Batfish or explicitly pass --allow-no-batfish."
        )

    if not batfish_ok:
        print(
            "WARNING: Batfish is unavailable. "
            "Results may not be comparable to full VANGUARD."
        )

    def clean(raw, device_hint=None):

        if args.postprocess == "none":

            return (
                device_hint or "Router",
                None,
                raw
            )

        device, commands = up.extract_commands_only(raw)

        commands = up.filter_unwanted_commands(
            up.normalize_protocols(commands)
        )

        seen = set()
        unique_commands = []

        for command in commands:

            if command and command.lower() not in seen:

                seen.add(command.lower())
                unique_commands.append(command)

        configuration = up.build_clean_config(
            device,
            unique_commands
        )

        return device, unique_commands, configuration

    def to_row(requirement, score, configuration, **extra):

        return {
            "Requirement_full": requirement,
            "Requirement": requirement[:100],
            "Variant": args.variant,
            "Model": up.MODEL_NAME,
            "Syntax Score": score.syntax_score,
            "Format Score": score.format_score,
            "Semantic Score": score.semantic_score,
            "Coverage Score": score.coverage_score,
            "Overall Score": score.overall_score,
            "Is Valid": bool(score.is_valid),
            "Errors": len(score.errors),
            "Configuration": configuration,
            "Timestamp": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            **extra
        }

    def filter_errors(score):

        error_type = {
            "batfish": "batfish",
            "local": "local"
        }.get(cfg["feedback"])

        if error_type:
            return [
                error
                for error in score.errors
                if error.get("type") == error_type
            ]

        return score.errors

    def run_one(requirement):

        start_time = time.time()

        # Full VANGUARD pipeline.
        if cfg["feedback"] == "full":

            result = up.process_requirement(
                requirement,
                rag,
                validator,
                up.ConfigCache()
            )

            score = result["validation_score"]

            if isinstance(score, dict):
                raise RuntimeError(
                    "Unexpected cached validation score."
                )

            return to_row(
                requirement,
                score,
                result["final_config"],
                Type=result.get("type", ""),
                Repair_Attempts=result.get("repair_attempts", 0),
                Self_Critic=result.get("self_critic_used", False),
                Total_Time=time.time() - start_time
            )

        # Optional goal decomposition.
        steps = ""
        requirement_type = ""

        if cfg["decompose"]:

            steps = up.call_model(
                requirement,
                system_prompt=up.get_goal_decomposition_prompt(
                    requirement
                )
            )

        # Optional RAG retrieval.
        if cfg["rag"]:

            guidance = rag.retrieve_guidance(requirement)

            if cfg["decompose"]:

                prompt = up.get_enhanced_prompt(
                    requirement,
                    guidance,
                    steps
                )

            else:

                prompt = rag_prompt(
                    requirement,
                    guidance
                )

        else:

            prompt = zero_shot_prompt(requirement)

        # Initial generation.
        raw = up.call_model(prompt)

        device, commands, configuration = clean(raw)

        # Initial validation.
        score = validator.validate(
            configuration,
            requirement,
            device or "Router"
        )

        attempts = 0
        feedback = cfg["feedback"]

        # Feedback and repair loop.
        while feedback != "none" and attempts < args.max_repairs:

            errors = (
                filter_errors(score)
                if feedback != "llm_reflect"
                else []
            )

            if feedback == "llm_reflect":

                if attempts >= 2:
                    break

                repair_prompt = reflect_prompt(
                    requirement,
                    configuration
                )

            else:

                if not errors:
                    break

                repair_prompt = up.get_ultimate_repair_prompt(
                    requirement,
                    configuration,
                    errors
                )

            attempts += 1

            repaired_raw = up.call_model(repair_prompt)

            if (
                not repaired_raw
                or repaired_raw.startswith("Error:")
            ):
                break

            new_device, new_commands, new_configuration = clean(
                repaired_raw,
                device
            )

            if new_commands is not None and not new_commands:
                break

            configuration = new_configuration
            device = device or new_device

            score = validator.validate(
                configuration,
                requirement,
                device or "Router"
            )

        return to_row(
            requirement,
            score,
            configuration,
            Type=requirement_type,
            Repair_Attempts=attempts,
            Self_Critic=False,
            Total_Time=time.time() - start_time
        )

    # Execute experiments.
    for index, requirement in enumerate(reqs):

        if requirement in done:
            continue

        try:

            row = run_one(requirement)

        except KeyboardInterrupt:

            print("\nExecution interrupted by user.")
            print("Completed results have been saved.")
            break

        except Exception as exc:

            print(
                f"  ! Error on requirement #{index + 1}: {exc}"
            )

            continue

        # Persist immediately after each successful requirement.
        with open(
            jsonl_path,
            "a",
            encoding="utf-8"
        ) as file:

            file.write(
                json.dumps(row, default=str) + "\n"
            )

        done[requirement] = row

        valid_count = sum(
            1
            for result in done.values()
            if result["Is Valid"]
        )

        print(
            f"[{args.variant}] "
            f"{len(done)}/{len(reqs)} "
            f"valid={valid_count} "
            f"last={row['Overall Score']:.2f} "
            f"time={row['Total_Time']:.0f}s"
        )

    # Build final CSV using the original requirement order.
    rows = [
        done[requirement]
        for requirement in reqs
        if requirement in done
    ]

    if rows:

        dataframe = pd.DataFrame(rows)

        dataframe = dataframe.drop(
            columns=["Requirement_full"],
            errors="ignore"
        )

        dataframe.to_csv(
            csv_path,
            index=False,
            encoding="utf-8-sig"
        )

        print("\n" + "=" * 65)
        print("EXPERIMENT COMPLETED")
        print("=" * 65)
        print(f"Variant: {args.variant}")
        print(f"Loaded requirements: {len(reqs)}")
        print(f"Completed requirements: {len(rows)}")
        print(
            "Valid configurations: "
            f"{sum(1 for row in rows if row['Is Valid'])}"
        )
        print(f"JSONL: {jsonl_path}")
        print(f"CSV: {csv_path}")

    else:

        print("\nNo successful results were produced.")

    print("\nExecution finished.")


if __name__ == "__main__":
    main()
