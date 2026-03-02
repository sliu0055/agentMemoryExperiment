"""
Main experiment runner.

Usage
-----
# Quick smoke test (RAG + local_file, 1 example per split, no AWS needed):
    python run_experiment.py --strategies rag local_file --max_per_split 1

# Full 3-strategy run, 3 examples per split (default):
    python run_experiment.py

# Resume from an existing results file (skips already-completed strategy/split pairs):
    python run_experiment.py --resume results/results_20240101_120000.json
    python run_experiment.py --resume          # auto-picks the latest file in results/

Required env vars
-----------------
    OPENAI_API_KEY         — OpenAI API key
    AWS_ACCESS_KEY_ID      — only when --strategies includes 'aws'
    AWS_SECRET_ACCESS_KEY  — only when --strategies includes 'aws'
"""

import argparse
import json
import os
import time
from pathlib import Path
from tqdm import tqdm

import config
from data_loader import load_benchmark, SPLIT_NAMES
from llm_client import OpenAIClient
from memory.rag_memory import RAGMemory
from memory.local_file_memory import LocalFileMemory
from memory.aws_memory import AWSMemory
from agent import MemoryAgent
from evaluator import LLMJudge


ALL_STRATEGIES = ["rag", "local_file", "aws"]
ALL_SPLITS = list(SPLIT_NAMES.keys())


def build_strategy(name: str, llm: OpenAIClient):
    if name == "rag":
        return RAGMemory(llm_client=llm)
    if name == "local_file":
        return LocalFileMemory(llm_client=llm)
    if name == "aws":
        return AWSMemory(llm_client=llm)
    raise ValueError(f"Unknown strategy: {name}")


def normalise_reference(ref) -> str:
    """Dataset answers may be strings, lists, or nested lists."""
    if isinstance(ref, list):
        ref = ref[0] if ref else ""
    if isinstance(ref, list):
        ref = ref[0] if ref else ""
    return str(ref).strip()


def run_one_strategy(
    strategy_name: str,
    split_name: str,
    examples: list,
    llm: OpenAIClient,
    judge: LLMJudge,
    max_questions: int = config.MAX_QUESTIONS_PER_EXAMPLE,
) -> list[dict]:
    """Run a single strategy on a list of dataset examples."""

    memory = build_strategy(strategy_name, llm)
    agent = MemoryAgent(memory, llm)
    records = []

    for ex_idx, example in enumerate(examples):
        context = example.get("context", "")
        metadata = example.get("metadata", {})
        questions = example.get("questions", [])
        answers = example.get("answers", [])

        # Ingest context
        print(
            f"  [{strategy_name}][{split_name}] example {ex_idx+1}/{len(examples)}: "
            f"ingesting {len(metadata.get('haystack_sessions') or [])} sessions…"
        )
        agent.reset()
        agent.process_context(context, metadata)

        # Answer questions (capped to avoid huge API bills)
        q_subset = list(zip(questions, answers))[:max_questions]
        for q, ref in tqdm(
            q_subset,
            desc=f"    answering ({strategy_name}|{split_name}|ex{ex_idx+1})",
            leave=False,
        ):
            reference = normalise_reference(ref)
            try:
                predicted, latency_ms, tokens = agent.answer(q)
                score, reason = judge.score(q, predicted, reference)
            except Exception as exc:
                print(f"    ERROR on question: {exc}")
                predicted, latency_ms, tokens = "", 0.0, 0
                score, reason = 0.0, str(exc)

            records.append(
                {
                    "strategy": strategy_name,
                    "split": split_name,
                    "example_idx": ex_idx,
                    "question": q,
                    "reference": reference,
                    "predicted": predicted,
                    "score": score,
                    "reason": reason,
                    "latency_ms": latency_ms,
                    "tokens": tokens,
                }
            )

    return records


def load_resume_file(resume_arg: str | None) -> tuple[list[dict], str | None]:
    """
    Load an existing results file for resuming.

    Returns:
        (existing_records, file_path)  — file_path is None if nothing found.
    """
    results_dir = Path(config.RESULTS_DIR)

    if resume_arg is None:
        # Auto-detect latest file
        files = sorted(results_dir.glob("results_*.json"))
        if not files:
            return [], None
        path = str(files[-1])
    else:
        path = resume_arg

    if not os.path.exists(path):
        print(f"Warning: resume file not found: {path}")
        return [], None

    with open(path) as f:
        records = json.load(f)
    print(f"Resuming from: {path}  ({len(records)} existing records)")
    return records, path


def main():
    parser = argparse.ArgumentParser(description="MemoryAgentBench experiment runner")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=ALL_SPLITS,
        choices=ALL_SPLITS,
        help="Dataset splits to evaluate (default: all)",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=ALL_STRATEGIES,
        choices=ALL_STRATEGIES,
        help="Memory strategies to evaluate (default: all)",
    )
    parser.add_argument(
        "--max_per_split",
        type=int,
        default=config.MAX_PER_SPLIT,
        help="Max dataset examples per split (default: 3)",
    )
    parser.add_argument(
        "--max_questions",
        type=int,
        default=config.MAX_QUESTIONS_PER_EXAMPLE,
        help="Max questions per example (default: 20)",
    )
    parser.add_argument(
        "--resume",
        nargs="?",          # 0 or 1 argument: "--resume" alone or "--resume path"
        const="auto",       # used when flag is given with no value
        default=None,       # not given at all → fresh run
        metavar="FILE",
        help=(
            "Resume from an existing results file. "
            "Pass a path or omit to auto-pick the latest file in results/."
        ),
    )
    args = parser.parse_args()

    # Validate API key
    if not config.OPENAI_API_KEY:
        raise SystemExit(
            "OPENAI_API_KEY is not set.  "
            "Export it as an environment variable or add it to .env."
        )

    llm = OpenAIClient()
    judge = LLMJudge(llm)

    # Load dataset
    print("Loading dataset…")
    dataset = load_benchmark(args.splits)

    # Set up output file and load existing records if resuming
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    if args.resume is not None:
        resume_path = None if args.resume == "auto" else args.resume
        all_records, output_path = load_resume_file(resume_path)
        if output_path is None:
            print("No existing results file found — starting fresh.")
            all_records = []
    else:
        all_records = []
        output_path = None

    if output_path is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(config.RESULTS_DIR, f"results_{timestamp}.json")

    # Build set of already-completed (strategy, split) pairs
    completed = {(r["strategy"], r["split"]) for r in all_records}
    if completed:
        print(f"Already completed: {sorted(completed)}")

    for strategy_name in args.strategies:
        for split_name in args.splits:
            if (strategy_name, split_name) in completed:
                print(f"\n  Skipping {strategy_name}/{split_name} (already in results)")
                continue

            if split_name not in dataset:
                print(f"Split {split_name} not in dataset, skipping.")
                continue

            split_data = dataset[split_name]
            examples = list(split_data)[: args.max_per_split]
            print(
                f"\n{'='*60}\n"
                f"Strategy: {strategy_name}  |  Split: {split_name}  "
                f"({len(examples)} examples)\n{'='*60}"
            )
            records = run_one_strategy(
                strategy_name=strategy_name,
                split_name=split_name,
                examples=examples,
                llm=llm,
                judge=judge,
                max_questions=args.max_questions,
            )
            all_records.extend(records)

            # Save incrementally so partial results aren't lost
            with open(output_path, "w") as f:
                json.dump(all_records, f, indent=2, ensure_ascii=False)
            print(f"  Saved {len(all_records)} records → {output_path}")

    print(f"\nExperiment complete. Results saved to: {output_path}")
    _print_summary(all_records)


def _print_summary(records: list[dict]) -> None:
    """Print a quick accuracy table to stdout."""
    from collections import defaultdict

    totals: dict = defaultdict(lambda: {"score_sum": 0.0, "count": 0})
    for r in records:
        key = (r["strategy"], r["split"])
        totals[key]["score_sum"] += r["score"]
        totals[key]["count"] += 1

    print("\n=== Summary (LLM-as-Judge score, 0-1) ===")
    header = f"{'Strategy':<14} {'Split':<6} {'Avg Score':>9} {'N':>5}"
    print(header)
    print("-" * len(header))
    for (strategy, split), v in sorted(totals.items()):
        avg = v["score_sum"] / v["count"] if v["count"] else 0
        print(f"{strategy:<14} {split:<6} {avg:>9.3f} {v['count']:>5}")


if __name__ == "__main__":
    main()
