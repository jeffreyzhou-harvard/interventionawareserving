"""JSONL record written for every agent call in every branch (prompts, outputs, timing)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional


def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass
class GenRecord:
    branch: str
    agent: str
    step: int
    request_id: str
    prompt: str
    output: str
    prompt_hash: str = ""
    prompt_token_ids: Optional[List[int]] = None
    output_token_ids: Optional[List[int]] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    finish_reason: Optional[str] = None
    t_start: float = 0.0
    t_end: float = 0.0
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.prompt_hash:
            self.prompt_hash = prompt_hash(self.prompt)
        self.agent = str(self.agent)
        self.branch = str(self.branch)
        self.step = int(self.step)

    @property
    def latency_s(self) -> float:
        return max(0.0, self.t_end - self.t_start)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> "GenRecord":
        d = json.loads(line)
        return cls(**d)


def write_jsonl(path: Path | str, records: Iterable[GenRecord]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(r.to_json() + "\n")
            n += 1
    return n


def iter_jsonl(path: Path | str) -> Iterator[GenRecord]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield GenRecord.from_json(line)


def read_jsonl(path: Path | str) -> List[GenRecord]:
    return list(iter_jsonl(path))


class JsonlWriter:
    """Append-only writer that flushes after every record (safe if a run is interrupted)."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("a", encoding="utf-8")
        self.count = 0

    def write(self, record: GenRecord) -> None:
        self._f.write(record.to_json() + "\n")
        self._f.flush()
        self.count += 1

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> "JsonlWriter":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
