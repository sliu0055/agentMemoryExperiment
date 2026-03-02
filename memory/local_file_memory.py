"""
Local-file memory strategy — analogous to Claude.md / CLAUDE.md.

For each ingested session, an LLM extracts key bullet-point facts and appends
them to a local Markdown file.  At query time the *entire* file is returned as
context (no filtering), matching the "always-loaded" semantics of a CLAUDE.md.

Trade-off: the context window grows with every session, but no facts are ever
silently dropped, which is good for recall.
"""

import os
import tempfile

import config
from llm_client import OpenAIClient
from .base_memory import BaseMemory

_EXTRACT_SYSTEM = """\
You are a memory assistant. Extract the key facts, events, decisions, and \
important information from the session text below. Be concise but complete. \
Format the output as Markdown bullet points only — no headings, no prose. \
Focus on information that would be useful for answering future questions."""


class LocalFileMemory(BaseMemory):
    """
    Claude.md-style memory backed by a local Markdown file.

    - Ingestion : LLM summarises each session into bullet points → appended to file
    - Retrieval : full file content is returned (no filtering)
    """

    def __init__(
        self,
        llm_client: OpenAIClient | None = None,
        memory_file: str | None = None,
        max_session_chars: int = config.MAX_SESSION_CHARS,
    ):
        self.llm = llm_client or OpenAIClient()
        self.max_session_chars = max_session_chars
        # Use a fixed path if given; otherwise create a temp file per reset()
        self._fixed_path = memory_file
        self._current_path: str | None = None

    def reset(self) -> None:
        if self._fixed_path:
            path = self._fixed_path
        else:
            # fresh temp file for each experiment example
            fd, path = tempfile.mkstemp(suffix=".md", prefix="agent_memory_")
            os.close(fd)
        self._current_path = path
        with open(self._current_path, "w") as f:
            f.write("# Agent Memory\n\n")

    def add_session(self, session_text: str, session_id: int) -> None:
        if self._current_path is None:
            raise RuntimeError("Call reset() before add_session().")

        truncated = session_text[: self.max_session_chars]
        messages = [
            {"role": "system", "content": _EXTRACT_SYSTEM},
            {"role": "user", "content": f"Session {session_id}:\n\n{truncated}"},
        ]
        response = self.llm.chat(messages, max_tokens=600)
        facts = response.content.strip()

        with open(self._current_path, "a") as f:
            f.write(f"\n## Session {session_id}\n{facts}\n")

    def retrieve(self, query: str) -> str:  # query unused — full file returned
        if self._current_path is None or not os.path.exists(self._current_path):
            return ""
        with open(self._current_path, "r") as f:
            return f.read()
