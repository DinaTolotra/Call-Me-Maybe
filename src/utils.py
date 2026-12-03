"""Numerical helpers and file and text validation utilities."""

from pathlib import Path
from os import access, R_OK, W_OK, X_OK
from typing import Generator, Any
from sys import float_info
import numpy as np


class Utils:
    @staticmethod
    def softmax(logits: list[float]) -> list[float]:
        """Convert logits into numerically stable probabilities."""
        if len(logits) == 0:
            return []
        np_logits = np.array(logits)
        exp_logits = np.exp(np_logits - np.max(np_logits))
        return list(exp_logits / np.sum(exp_logits))

    @staticmethod
    def index_sort(
            iterable: list[float],
            count: int
            ) -> list[tuple[int, float]]:
        """Return the indices and values of the highest probabilities."""
        res: list[tuple[int, float]] = []
        working = iterable.copy()
        limit = min(count, len(working))
        while len(res) < limit:
            max_value: float = -float_info.max
            max_index: int = -1
            for i, value in enumerate(working):
                if value > max_value:
                    max_value: float = value
                    max_index: int = i
            if max_index == -1:
                break
            res.append((max_index, max_value))
            working[max_index] = -float_info.max
        return res

    @staticmethod
    def filter_proba(proba: list[float], allowed: set[int]) -> list[float]:
        """Zero all probabilities outside an allowed token-ID set."""
        res: list[float] = []
        for i in range(len(proba)):
            val = proba[i]
            if i not in allowed:
                val = 0.
            res.append(val)
        return res

    @staticmethod
    def batched(
            iterable: list[Any],
            batch_size: int
            ) -> Generator[list[Any], None, None]:
        """Yield successive fixed-size batches from a list."""
        for i in range(0, len(iterable), batch_size):
            yield iterable[i:min(len(iterable), i + batch_size)]

    @staticmethod
    def check_input_file(fn_def_file: str, input_file: str) -> bool:
        """Check that both input files exist and are readable."""
        return (
            Path(fn_def_file).is_file() and
            Path(input_file).is_file() and
            access(fn_def_file, R_OK) and access(input_file, R_OK)
        )

    @staticmethod
    def check_output_file(
            output_file: str,
            protected_files: tuple[str, ...] = ()
            ) -> bool:
        """Check that the output is writable and avoids protected files."""
        try:
            path = Path(output_file)
            if not output_file or path.is_symlink() or path.is_dir():
                return False
            if any(
                    path.resolve() == Path(file).resolve()
                    for file in protected_files
                    ):
                return False
            parent = path.parent
            return (
                parent.is_dir() and
                access(parent, X_OK | W_OK) and
                (not path.exists() or (path.is_file() and access(path, W_OK)))
            )
        except (OSError, RuntimeError):
            return False

    @staticmethod
    def clean(s: str) -> str:
        """Remove extracted delimiters and normalize whitespace and escapes."""
        s = s.removesuffix(";")
        s = s.removeprefix('"')
        s = s.removesuffix('"')
        s = s.replace("\\\\", "\\")
        return s.strip()
