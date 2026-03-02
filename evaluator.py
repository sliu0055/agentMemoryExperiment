"""
LLM-as-Judge evaluator.

Uses OpenAI to score predicted answers against reference answers on a 0-5
rubric, then normalises to [0, 1].  The judge is instructed to be strict but
fair, and to return structured JSON so the score can be parsed reliably.
"""

import json

from llm_client import OpenAIClient

_JUDGE_SYSTEM = """\
You are an expert answer evaluator. Score the predicted answer against the \
reference answer using this rubric:
  5 – Fully correct and complete; matches the reference in all key details.
  4 – Mostly correct; minor omissions or slight wording differences.
  3 – Partially correct; captures the main idea but misses important details.
  2 – Mostly incorrect; only a small part of the reference is reflected.
  1 – Nearly all wrong; maybe a coincidental overlap of one word/entity.
  0 – Completely wrong or off-topic.

Return ONLY a JSON object with two fields:
  {"score": <integer 0-5>, "reason": "<one-sentence explanation>"}"""


class LLMJudge:
    def __init__(self, llm_client: OpenAIClient | None = None):
        self.llm = llm_client or OpenAIClient()

    def score(self, question: str, predicted: str, reference: str) -> tuple[float, str]:
        """
        Score a predicted answer against the reference.

        Returns:
            (normalised_score [0.0–1.0], reason string)
        """
        messages = [
            {"role": "system", "content": _JUDGE_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Question  : {question}\n"
                    f"Reference : {reference}\n"
                    f"Predicted : {predicted}"
                ),
            },
        ]
        resp = self.llm.chat(messages, max_tokens=200)
        content = resp.content.strip()

        # Strip markdown fences if present
        if content.startswith("```"):
            lines = content.split("\n")
            content = "\n".join(lines[1:-1] if lines[-1] == "```" else lines[1:])

        try:
            data = json.loads(content)
            raw_score = float(data.get("score", 0))
            reason = str(data.get("reason", ""))
            normalised = max(0.0, min(1.0, raw_score / 5.0))
            return normalised, reason
        except (json.JSONDecodeError, TypeError, ValueError):
            # Fallback: try to find a digit 0-5 in the raw text
            for ch in content:
                if ch.isdigit() and int(ch) <= 5:
                    return int(ch) / 5.0, content[:120]
            return 0.0, f"parse error: {content[:120]}"
