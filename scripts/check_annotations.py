#!/usr/bin/env python3
"""Fail if any function/method in the given paths lacks a full type annotation.

Pure standard library (``ast``) so CI needs no linter install. Every parameter
(except a method's leading ``self``/``cls``) and every return type must be annotated.

Usage: ``python scripts/check_annotations.py [PATH ...]`` (default: ``src scripts``).
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys

DEFAULT_PATHS: tuple[str, ...] = ("src", "scripts")


def _missing(node: ast.FunctionDef | ast.AsyncFunctionDef, *, is_method: bool) -> list[str]:
    args = node.args
    positional = [*args.posonlyargs, *args.args]
    if is_method and positional and positional[0].arg in {"self", "cls"}:
        positional = positional[1:]
    candidates = [*positional, *args.kwonlyargs]
    if args.vararg is not None:
        candidates.append(args.vararg)
    if args.kwarg is not None:
        candidates.append(args.kwarg)
    problems = [f"param `{a.arg}`" for a in candidates if a.annotation is None]
    if node.returns is None:
        problems.append("return type")
    return problems


def check_file(path: Path) -> list[str]:
    """Return ``path:line: name: missing ...`` messages for one Python file."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out: list[str] = []

    def visit(node: ast.AST, *, in_class: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                problems = _missing(child, is_method=in_class)
                if problems:
                    out.append(f"{path}:{child.lineno}: {child.name}: missing {', '.join(problems)}")
                visit(child, in_class=False)
            elif isinstance(child, ast.ClassDef):
                visit(child, in_class=True)
            else:
                visit(child, in_class=in_class)

    visit(tree, in_class=False)
    return out


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    roots = [Path(p) for p in (args or DEFAULT_PATHS)]
    failures: list[str] = []
    n_files = 0
    for root in roots:
        files = [root] if root.is_file() else sorted(root.rglob("*.py"))
        for file in files:
            n_files += 1
            failures.extend(check_file(file))
    if failures:
        print("\n".join(failures), file=sys.stderr)
        print(f"{len(failures)} missing annotation(s) in {n_files} file(s)", file=sys.stderr)
        return 1
    print(f"OK: all functions fully annotated in {n_files} file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
