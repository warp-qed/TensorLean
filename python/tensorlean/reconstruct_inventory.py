"""Inventory the official source records for the FA4 SM90 forward proof.

Run offline against the reference package. This utility has no role in
certificate generation. The result is a source inventory, not a Lean audit.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


def require_match(pattern: str, source: str) -> re.Match[str]:
    match = re.search(pattern, source, re.MULTILINE)
    if match is None:
        raise ValueError(f"Unsupported reference layout, missing {pattern}")
    return match


def section(source: str, field: str, following_field: str) -> str:
    start = require_match(rf"^\s*{field} := \[", source).end()
    stop = require_match(rf"^\s*{following_field} :=", source[start:]).start()
    return source[start : start + stop]


def inventory(package: Path) -> dict:
    internal = package / "Internal"
    functional = []
    for path in (internal / "Functional").glob("Write*.lean"):
        key = require_match(r"^Write(\d+)_Site(\d+)(?:_C(\d+))?$", path.stem)
        source = path.read_text()
        steps = require_match(r"Kernel steps: (\d+), Spec steps: (\d+), Join steps: (\d+)", source)
        plan = require_match(
            r"Replay plan: (\d+) obligations, (\d+) condRules, (\d+) kernel stages, (\d+) spec stages",
            source,
        )
        goal = require_match(r"^- Goal: (.+)$", source)
        functional.append({
            "write_id": int(key[1]),
            "site": int(key[2]),
            "case": None if key[3] is None else int(key[3]),
            "goal": goal[1],
            "theorems": re.findall(r"^theorem (\w+)", source, re.MULTILINE),
            "steps": dict(zip(("kernel", "spec", "join"), map(int, steps.groups()))),
            "replay": dict(zip(
                ("obligations", "conditional_rules", "kernel_stages", "spec_stages"),
                map(int, plan.groups()),
            )),
            "file": str(path.relative_to(package)),
        })
    functional.sort(key=lambda row: (row["write_id"], row["case"] or 0))

    def summary(group: str) -> str:
        source = (internal / group / "Summary.lean").read_text()
        return source[source.index("def summary :") :]

    def count(pattern: str, source: str) -> int:
        return len(re.findall(pattern, source, re.MULTILINE))

    numerics = summary("Numerics")
    write_blocks = (internal / "Numerics/Summary.lean").read_text().split("def summary :", 1)[0]
    numeric_writes = [
        {"write_id": int(write), "site": int(site), "view": int(view)}
        for write, site, view in re.findall(
            r"^def w_(\d+) : WriteSummary :=\s+\{ site := (\d+), outputView := (\d+),",
            write_blocks, re.MULTILINE,
        )
    ]
    keys = {(row["write_id"], row["site"]) for row in numeric_writes}
    if not keys or keys != {(row["write_id"], row["site"]) for row in functional}:
        raise ValueError("Functional cases and numerical records do not join by write ID and site")

    dlf, drf, structural = (summary(group) for group in ("DLF", "DRF", "Structural"))
    structure_writes = section(structural, "writes", "reads")
    structure_reads = section(structural, "reads", "cutLines")
    return {
        "kind": "official_source_inventory",
        "instance": package.name,
        "ptx_sha256": hashlib.sha256((package / "kernel.ptx").read_bytes()).hexdigest(),
        "top_level_checks": re.findall(r"^#check @(.+)$", (package / "Goal.lean").read_text(), re.MULTILINE),
        "dlf": {
            "thread_groups": count(r"^\s*\{ threads :=", dlf),
            "operation_rows": count(r"^\s*\.op ", dlf),
            "loop_rows": count(r"^\s*\.loop ", dlf),
            "synchronization_objects": count(r"^\s*\{ objId :=", dlf),
        },
        "drf": {
            "shared_accesses": count(r"^\s*site :=", section(drf, "sharedAccesses", "globalWrites")),
            "global_writes": count(r"^\s*\{ site :=", section(drf, "globalWrites", "cutLines")),
        },
        "structural": {
            "reads": count(r"^\s*\{ site :=", structure_reads),
            "writes": count(r"^\s*\{ site :=", structure_writes),
        },
        "functional_cases_by_site": dict(Counter(row["site"] for row in functional)),
        "functional": functional,
        "numerics": {
            "writes": numeric_writes,
            "definition_counts": {
                field: count(pattern, require_match(rf"^    {field} := \[([^\]]*)\]", numerics)[1])
                for field, pattern in {
                    "familyDefs": r"\bfd_\d+\b",
                    "wgDefs": r"\bwg_\d+\b",
                    "folds": r"\bfold_\d+\b",
                    "shiftSites": r"\b\d+\b",
                    "averageSites": r"^\s*\(",
                    "zeroOrAtLeastSites": r"^\s*\(",
                }.items()
            },
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    args = parser.parse_args()
    print(json.dumps(inventory(args.package), indent=2, ensure_ascii=False))
