# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import re
import sys
import tokenize
from pathlib import Path
from typing import TextIO

ALLOWED_DIRECTIVES = re.compile(
    r"^#\s*(?:"
    r"noqa\b"
    r"|ruff:\s*noqa\b"
    r"|flake8:\s*noqa\b"
    r"|type:\s*ignore\b"
    r"|pyright:"
    r"|mypy:"
    r"|pylint:"
    r"|fmt:\s*(?:on|off|skip)\b"
    r"|isort:"
    r"|pragma:\s*no\s+(?:cover|branch)\b"
    r"|nosec\b"
    r")",
    re.IGNORECASE,
)

ENCODING = re.compile(r"^#.*?coding[:=]\s*[-\w.]+")
LICENSE_TEMPLATE = Path(__file__).resolve().parents[1] / ".github" / "LICENSE_HEADER.txt"
LICENSE_HEADER = [f"# {line}".rstrip() for line in LICENSE_TEMPLATE.read_text(encoding="utf-8").splitlines()]


def _is_preamble(text: str, line: int) -> bool:
    return (line == 1 and text.startswith("#!")) or (line <= 2 and ENCODING.match(text) is not None)


def is_allowed(comment: str, line: int) -> bool:
    """Check whether a comment is an allowed tool directive."""
    return _is_preamble(comment, line) or ALLOWED_DIRECTIVES.match(comment) is not None


def _license_lines(file: TextIO) -> range:
    for number, text in enumerate(file, start=1):
        if not text.strip() or _is_preamble(text, number):
            continue
        header = [text.rstrip("\n"), *(file.readline().rstrip("\n") for _ in LICENSE_HEADER[1:])]
        if header == LICENSE_HEADER:
            end = number + len(header)
            for line in file:
                if line.strip() and not line.startswith("# Copyright (c) "):
                    break
                end += 1
            return range(number, end)
        break
    return range(0)


def check_file(path: Path) -> bool:
    """Reject ordinary Python comments while preserving tool directives."""
    failed = False

    with tokenize.open(path) as file:
        license_header = _license_lines(file)
        file.seek(0)
        for token in tokenize.generate_tokens(file.readline):
            if token.type != tokenize.COMMENT:
                continue

            line, column = token.start

            if line in license_header or is_allowed(token.string, line):
                continue

            print(f"{path}:{line}:{column + 1}: CMT001 Ordinary comments are forbidden")
            failed = True

    return failed


def main() -> int:
    """Check all supplied Python files."""
    results = [check_file(Path(name)) for name in sys.argv[1:]]
    return int(any(results))


if __name__ == "__main__":
    raise SystemExit(main())
