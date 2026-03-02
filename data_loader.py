"""
Download and inspect the MemoryAgentBench dataset.
Run directly to preview the dataset: python data_loader.py
"""

from datasets import load_dataset


SPLIT_NAMES = {
    "AR": "Accurate_Retrieval",
    "TTL": "Test_Time_Learning",
    "LRU": "Long_Range_Understanding",
    "CR": "Conflict_Resolution",
}


def load_benchmark(splits: list[str] | None = None) -> dict:
    """
    Load MemoryAgentBench splits from HuggingFace.

    Args:
        splits: list of short names, e.g. ["AR", "TTL"]. None = all splits.

    Returns:
        dict mapping short name -> HuggingFace Dataset object
    """
    full_dataset = load_dataset("ai-hyz/MemoryAgentBench")
    selected = splits or list(SPLIT_NAMES.keys())
    result = {}
    for short in selected:
        full_name = SPLIT_NAMES[short]
        if full_name in full_dataset:
            result[short] = full_dataset[full_name]
        else:
            print(f"Warning: split '{full_name}' not found in dataset.")
    return result


def preview_example(example: dict, max_context_chars: int = 500) -> None:
    """Print a readable summary of one dataset example."""
    context = example.get("context", "")
    questions = example.get("questions", [])
    answers = example.get("answers", [])
    metadata = example.get("metadata", {})

    print(f"  Context length   : {len(context):,} chars")
    print(f"  Questions        : {len(questions)}")
    sessions = metadata.get("haystack_sessions") or []
    print(f"  Sessions (chunks): {len(sessions)}")
    print(f"  Context preview  : {context[:max_context_chars]}...")
    if questions:
        print(f"  First question   : {questions[0]}")
        first_ans = answers[0] if answers else ""
        if isinstance(first_ans, list):
            first_ans = first_ans[0] if first_ans else ""
        print(f"  First answer     : {first_ans}")


if __name__ == "__main__":
    print("Loading MemoryAgentBench from HuggingFace...\n")
    dataset = load_benchmark()

    for short, split_data in dataset.items():
        full_name = SPLIT_NAMES[short]
        print(f"{'='*60}")
        print(f"Split: {short} ({full_name}) — {len(split_data)} examples")
        print(f"{'='*60}")
        if len(split_data) > 0:
            preview_example(split_data[0])
        print()

    print("Dataset loaded successfully.")
