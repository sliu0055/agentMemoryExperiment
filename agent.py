"""
MemoryAgent: combines a memory strategy with an LLM to answer questions.

Protocol per dataset example:
    agent.reset()                           # clear memory
    agent.process_context(context, meta)    # ingest sessions
    answer, latency_ms, tokens = agent.answer(question)
"""

import time

import config
from llm_client import OpenAIClient, LLMResponse
from memory.base_memory import BaseMemory

_ANSWER_SYSTEM = """\
You are a helpful, factual assistant. Answer the question using ONLY the \
provided memory context. If the context does not contain enough information \
to answer, say "I don't know." Be concise — one or two sentences."""


class MemoryAgent:
    def __init__(
        self,
        memory: BaseMemory,
        llm_client: OpenAIClient | None = None,
    ):
        self.memory = memory
        self.llm = llm_client or OpenAIClient()

    def reset(self) -> None:
        """Clear memory for a fresh example."""
        self.memory.reset()

    def process_context(self, context: str, metadata: dict) -> None:
        """
        Ingest context into memory, splitting by haystack_sessions when available.

        Args:
            context  : full raw context string
            metadata : example metadata dict (may contain 'haystack_sessions')
        """
        sessions: list[str] = metadata.get("haystack_sessions") or []
        if sessions:
            for session_id, session_text in enumerate(sessions):
                if session_text.strip():
                    self.memory.add_session(session_text, session_id)
        else:
            # Fallback: treat entire context as a single session
            self.memory.add_session(context, 0)

    def answer(self, question: str) -> tuple[str, float, int]:
        """
        Retrieve relevant context and generate an answer.

        Returns:
            (answer_text, latency_ms, total_tokens)
        """
        t0 = time.time()

        context = self.memory.retrieve(question)
        user_msg = (
            f"Memory context:\n{context}\n\nQuestion: {question}"
            if context
            else f"Question: {question}"
        )

        messages = [
            {"role": "system", "content": _ANSWER_SYSTEM},
            {"role": "user", "content": user_msg},
        ]

        resp: LLMResponse = self.llm.chat(messages, max_tokens=256)
        latency_ms = (time.time() - t0) * 1000
        total_tokens = resp.input_tokens + resp.output_tokens
        return resp.content.strip(), latency_ms, total_tokens
