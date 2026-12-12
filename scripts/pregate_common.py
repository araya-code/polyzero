"""Shared by scripts/pregate.py and scripts/pregate_check.py (D43): one definition of the rebuild3 selection
and of program byte-identity, so the driver and the check cannot disagree."""
from pathlib import Path


def rebuild3_names(rows):
    """D43 3(c): the slowest tier 1+2 prop, 43_burger and the fastest tier-1 prop of the gpu45 rows.
    Distinct names, in that order; if the burger is also the slowest t1+2 prop, the second slowest t1+2
    prop takes its place, so there are always 3."""
    t12 = sorted((n for n in rows if rows[n]["tier"] <= 2), key=lambda n: -rows[n]["seconds"])
    t1 = sorted((n for n in rows if rows[n]["tier"] == 1), key=lambda n: rows[n]["seconds"])
    names = [t12[0], "43_burger"]
    if names[0] == "43_burger":
        names[0] = t12[1]
    names.append(next(n for n in t1 if n not in names))
    return names


def same_prog(a_path, b_path):
    """Byte-identical saved programs, line endings normalised (ir.save writes CRLF on Windows)."""
    a_path, b_path = Path(a_path), Path(b_path)
    if not (a_path.exists() and b_path.exists()):
        return False
    return a_path.read_bytes().replace(b"\r\n", b"\n") == b_path.read_bytes().replace(b"\r\n", b"\n")
