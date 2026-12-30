"""Compare the static instruction forms of two explicitly matched Mosaic PTX entry points."""

import argparse
import hashlib
import json
import re

from pathlib import Path


def read_entry(path, name=None):
    """Keep line numbers in the original dump, including inline assembly and nested register scopes."""
    data = path.read_bytes()
    source = data.decode()

    # Braces and semicolons in comments or quoted debug paths have no effect on the entry or instruction boundaries.
    source = re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', lambda m: " " + "\n" * m[0].count("\n"),
                    source, flags=re.S)
    versions = re.findall(r"(?m)^[ \t]*\.version\s+(\d+\.\d+)", source)
    targets = re.findall(r"(?m)^[ \t]*\.target\s+(sm_\w+)", source)
    if len(versions) != 1 or len(targets) != 1:
        raise ValueError(f"{path} needs a single PTX version and target")

    entries = list(re.finditer(r"\.entry\s+([\w$]+)\s*\([^;{}]*\)([^;{}]*)\{", source))
    matches = [entry for entry in entries if name is None or name == entry[1]]
    if len(matches) != 1:
        names = [entry[1] for entry in entries]
        raise ValueError(f"expected one matching entry in {path}, found {len(matches)} among {names}")
    entry, = matches
    depth = 1
    for brace in re.compile(r"[{}]").finditer(source, entry.end()):
        depth += 1 if brace[0] == "{" else -1
        if depth == 0:
            break
    else:
        raise ValueError(f"unterminated entry {entry[1]} in {path}")

    start = source.count("\n", 0, entry.start()) + 1
    end = source.count("\n", 0, brace.start()) + 1
    info = dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(), version=versions[0], target=targets[0],
                entry=entry[1], lines=[start, end], directives=entry[2].strip().splitlines())
    log = path.with_suffix(".ptxas")
    if log != path and log.is_file():
        # The assembler log can describe other entry points in the same module.
        report = log.read_bytes()
        fields = ("Compiling entry", "Function properties", "Used ", "stack frame")
        resources = [line.strip() for line in report.decode().splitlines() if any(text in line for text in fields)]
        info["module_ptxas"] = dict(path=str(log), sha256=hashlib.sha256(report).hexdigest(), resources=resources)

    # A single instruction can span several lines, and inline assembly can place several instructions on one line.
    # Reject unknown statement prefixes so an unexpanded template cannot silently hide the following instruction.
    body = re.sub(r"(?m)^[ \t]*\.loc\b[^\n]*", "", source[entry.end():brace.start()])
    line = source.count("\n", 0, entry.end()) + 1
    instructions = {}
    prefix = r"(?:[\s{}]|[\w$]+\s*:(?!:))*"
    statements = body.split(";")
    if not re.fullmatch(prefix, statements.pop()):
        raise ValueError(f"unterminated statement in entry {entry[1]} in {path}")
    opcode = re.compile(prefix + r"(@!?[%\w$]+\s+)?(\.?[a-z][\w.:]*)")
    for statement in statements:
        match = opcode.match(statement)
        if not match:
            raise ValueError(f"unrecognized PTX statement near line {line} in {path}")
        if not match[2].startswith("."):
            number = line + statement.count("\n", 0, match.start(2))
            stats = instructions.setdefault(match[2], dict(count=0, predicated=0, first_line=number))
            stats["count"] += 1
            stats["predicated"] += int(match[1] is not None)
        line += statement.count("\n")
    if not instructions:
        raise ValueError(f"no instructions in entry {entry[1]} in {path}")
    return info, instructions


def compare(pallas, ryft, pallas_entry=None, ryft_entry=None):
    """Pair full opcodes, including memory space, vector width and synchronization scope."""
    pallas_info, left = read_entry(pallas, pallas_entry)
    ryft_info, right = read_entry(ryft, ryft_entry)
    instructions = {op: dict(pallas=left.get(op), ryft=right.get(op)) for op in sorted(left.keys() | right.keys())}
    return dict(pallas=pallas_info, ryft=ryft_info, static_instructions=instructions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for side in ("pallas", "ryft"):
        parser.add_argument(side, type=Path, help=f"{side} PTX dump")
        parser.add_argument(f"--{side}-entry", help="select an entry by name in a multi-kernel module")
    try:
        print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))
