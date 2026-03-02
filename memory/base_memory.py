"""Abstract base class for all memory strategies."""

from abc import ABC, abstractmethod


class BaseMemory(ABC):
    """
    Common interface for memory strategies.

    Lifecycle per experiment example:
        memory.reset()
        for session_id, session_text in enumerate(sessions):
            memory.add_session(session_text, session_id)
        context = memory.retrieve(question)
    """

    @abstractmethod
    def reset(self) -> None:
        """Clear all stored memories (called at the start of each new example)."""

    @abstractmethod
    def add_session(self, session_text: str, session_id: int) -> None:
        """
        Ingest one session of context into the memory store.

        Args:
            session_text: raw text of the session
            session_id: sequential index of this session
        """

    @abstractmethod
    def retrieve(self, query: str) -> str:
        """
        Retrieve relevant memory for the given query.

        Returns:
            A string of context to be included in the LLM prompt.
        """
