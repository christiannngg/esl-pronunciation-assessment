from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from src.serving.errors import UnknownPromptError


@dataclass(frozen=True)
class PromptWord:
    text: str
    token: str
    phones: tuple[str, ...]


@dataclass(frozen=True)
class Prompt:
    id: str
    text: str
    words: tuple[PromptWord, ...]

    @property
    def transcript(self) -> str:
        return " ".join(word.token for word in self.words)

    @property
    def canonical(self) -> list[dict]:
        return [{"text": word.text, "phones": list(word.phones)} for word in self.words]


class PromptBank:
    def __init__(self, prompts: Sequence[Prompt]):
        self._by_id = {prompt.id: prompt for prompt in prompts}
        if len(self._by_id) != len(prompts):
            raise ValueError("prompt ids must be unique")
        self._pronunciations = self._collect_pronunciations(prompts)

    @classmethod
    def from_file(cls, path: Path) -> PromptBank:
        records = json.loads(Path(path).read_text())
        return cls([cls._parse_prompt(record) for record in records])

    def get(self, prompt_id: str) -> Prompt:
        try:
            return self._by_id[prompt_id]
        except KeyError:
            raise UnknownPromptError(f"Unknown prompt '{prompt_id}'.") from None

    def dictionary_lines(self) -> list[str]:
        return [f"{token}\t{' '.join(phones)}" for token, phones in sorted(self._pronunciations.items())]

    def __iter__(self) -> Iterator[Prompt]:
        return iter(self._by_id.values())

    def __len__(self) -> int:
        return len(self._by_id)

    @staticmethod
    def _parse_prompt(record: dict) -> Prompt:
        words = tuple(PromptWord(w["text"], w["token"], tuple(w["phones"])) for w in record["words"])
        return Prompt(record["id"], record["text"], words)

    @staticmethod
    def _collect_pronunciations(prompts: Sequence[Prompt]) -> dict[str, tuple[str, ...]]:
        pronunciations: dict[str, tuple[str, ...]] = {}
        for prompt in prompts:
            for word in prompt.words:
                if pronunciations.setdefault(word.token, word.phones) != word.phones:
                    raise ValueError(f"token '{word.token}' has conflicting pronunciations")
        return pronunciations
