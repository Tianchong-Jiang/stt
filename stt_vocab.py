#!/usr/bin/env python3
"""Manage the personal dictation vocabulary: terms that are always put in the Gemini prompt (stdlib only).

The bridge reads the file named by STT_VOCAB_FILE fresh on every transcription, so changes apply to the next
dictation without a restart. One term per line; lines starting with '#' are comments.

  gemini-stt-vocab add TERM [TERM...]   add terms (case-insensitive dedupe)
  gemini-stt-vocab rm TERM [TERM...]    remove terms
  gemini-stt-vocab list                 print the terms

Safe to run concurrently (an exclusive flock guards every edit), so agents can call it whenever they notice a
misheard name. The file defaults to vocab.txt next to this script; set STT_VOCAB_FILE or --file to override.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import sys
from pathlib import Path

MAX_TERM_CHARS = 80


def vocab_path(explicit: str | None = None) -> Path:
    raw = explicit or os.environ.get("STT_VOCAB_FILE", "").strip()
    return Path(raw).expanduser() if raw else Path(__file__).resolve().with_name("vocab.txt")


def is_term(line: str) -> bool:
    return bool(line.strip()) and not line.lstrip().startswith("#")


def normalize(term: str) -> str:
    return " ".join(term.split())


def list_terms(path: Path) -> list[str]:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return []
    return [line.strip() for line in lines if is_term(line)]


def edit(path: Path, command: str, terms: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        lines = handle.read().splitlines()
        if command == "add":
            existing = {line.strip().lower() for line in lines if is_term(line)}
            new = [term for term in dict.fromkeys(terms) if term.lower() not in existing]
            if new:
                handle.seek(0, os.SEEK_END)
                handle.write("".join(term + "\n" for term in new))
            return ("added: " + ", ".join(new)) if new else "already present"
        drop = {term.lower() for term in terms}
        keep = [line for line in lines if not (is_term(line) and line.strip().lower() in drop)]
        handle.seek(0)
        handle.truncate()
        handle.write("".join(line + "\n" for line in keep))
        return f"removed {len(lines) - len(keep)}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", help="vocabulary file (default: $STT_VOCAB_FILE, else vocab.txt in the repo)")
    parser.add_argument("command", choices=("add", "rm", "list"))
    parser.add_argument("terms", nargs="*")
    args = parser.parse_args(argv)
    path = vocab_path(args.file)
    if args.command == "list":
        print("\n".join(list_terms(path)))
        return 0
    terms = [normalize(term) for term in args.terms if term.strip()]
    if not terms:
        parser.error(f"{args.command} needs at least one term")
    bad = [term for term in terms if len(term) > MAX_TERM_CHARS]
    if bad:
        print(f"rejected (longer than {MAX_TERM_CHARS} characters): {bad}", file=sys.stderr)
        return 2
    print(edit(path, args.command, terms))
    return 0


if __name__ == "__main__":
    sys.exit(main())
