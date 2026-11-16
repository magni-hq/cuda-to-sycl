from __future__ import annotations

from dataclasses import dataclass, field

from .source import SourceFile


@dataclass
class Diag:
    level: str      # 'note' | 'warning' | 'error'
    code: str
    file: str
    line: int
    message: str
    p: int = -1     # sig index (for inline comments)

    def __str__(self) -> str:
        return f"{self.file}:{self.line}: {self.level}: [{self.code}] {self.message}"


@dataclass
class Diagnostics:
    items: list[Diag] = field(default_factory=list)

    def _add(self, level: str, f: SourceFile, p: int, code: str, msg: str) -> None:
        line = f.line_of(p) if p >= 0 else 0
        d = Diag(level, code, str(f.path), line, msg, p)
        if not any(x.file == d.file and x.line == d.line and x.code == d.code and x.message == d.message
                   for x in self.items):
            self.items.append(d)

    def note(self, f, p, code, msg):
        self._add("note", f, p, code, msg)

    def warn(self, f, p, code, msg):
        self._add("warning", f, p, code, msg)

    def error(self, f, p, code, msg):
        self._add("error", f, p, code, msg)

    def for_file(self, f: SourceFile) -> list[Diag]:
        return [d for d in self.items if d.file == str(f.path)]

    def count(self, level: str) -> int:
        return sum(1 for d in self.items if d.level == level)
