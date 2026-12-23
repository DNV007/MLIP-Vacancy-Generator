"""Readers for VASP input files (POTCAR, POSCAR, INCAR), stdlib only.

Copied from vasp_pipeline (convergence_calcs, commit c595414, 2026-12-22); at the
integration into that pipeline these copies become imports again:

- ``potcar_elements``, ``poscar_species`` and their regular expressions: copied from
  vasp_pipeline/core/electrons.py. Changes: none (the ZVAL / NELECT part is left out).
- ``read_incar_text`` with ``_strip_comment`` and ``_logical_lines``: copied from
  vasp_pipeline/core/incar.py. Changes: none (reading from a path, writing, patching
  and hashing are left out; the contents come from ``SinglePointInputs``).
- ``_float``, ``_int``, ``_first``, ``_int_tag``, ``_bool_tag``, ``_expand_array``:
  copied from vasp_pipeline/core/precheck.py. Changes: none.
"""

from __future__ import annotations

import re
from pathlib import Path

# ── POTCAR / POSCAR (vasp_pipeline/core/electrons.py) ─────────────────────────

# Element of each POTCAR block: "   TITEL  = PAW_PBE Mg_pv 13Apr2007" (element before
# the first '_' or '.'), or "   VRHFIN =Mg: p6s2"
_TITEL_RE = re.compile(r"TITEL\s*=\s*\S+\s+([A-Z][a-z]?)(?=[_.\s])")
_VRHFIN_RE = re.compile(r"VRHFIN\s*=\s*([A-Za-z]+)\s*:")


def potcar_elements(potcar_text: str) -> list[str]:
    """Return the element of each POTCAR block (TITEL, else VRHFIN), in file order."""
    titel = _TITEL_RE.findall(potcar_text)
    vrhfin = _VRHFIN_RE.findall(potcar_text)
    return titel if len(titel) >= len(vrhfin) else vrhfin


def poscar_species(poscar_path: str | Path) -> tuple[list[str] | None, list[int]]:
    """
    Return (element symbols or None, per-species atom counts) of a POSCAR/CONTCAR.

    Line 6 holds the element symbols (VASP 5+) and line 7 the counts; in the old
    VASP 4 format line 6 already holds the counts and there are no symbols. VASP 6
    may append a POTCAR hash to a symbol ("Mg/1a2b"), which is stripped.
    """
    lines = Path(poscar_path).read_text().splitlines()

    def _tokens(i: int) -> list[str]:
        return lines[i].split("!")[0].split("#")[0].split() if i < len(lines) else []

    line6, line7 = _tokens(5), _tokens(6)
    if line6 and all(tok.isdigit() for tok in line6):
        return None, [int(tok) for tok in line6]
    if line7 and all(tok.isdigit() for tok in line7):
        symbols = [re.split(r"[/_]", tok)[0] for tok in line6]
        return symbols, [int(tok) for tok in line7]
    raise ValueError(
        f"No species-count line in {poscar_path} (line 6: {line6}, line 7: {line7})"
    )


# ── INCAR (vasp_pipeline/core/incar.py) ───────────────────────────────────────

def _strip_comment(line: str) -> str:
    return line.split("#")[0].split("!")[0].strip()


def _logical_lines(incar_text: str) -> list[str]:
    """
    Comment-free logical lines: a line ending with '\\' continues on the next line
    (VASP syntax, e.g. a long MAGMOM), joined with a single space.
    """
    lines: list[str] = []
    pending = ""
    for raw in incar_text.splitlines():
        line = _strip_comment(raw)
        if line.endswith("\\"):
            pending += line[:-1].strip() + " "
            continue
        lines.append((pending + line).strip())
        pending = ""
    if pending.strip():
        lines.append(pending.strip())
    return [line for line in lines if line]


def read_incar_text(incar_text: str) -> dict[str, str]:
    """Parse INCAR contents into a {TAG: value} dict (same rules as read_incar)."""
    result: dict[str, str] = {}
    for line in _logical_lines(incar_text):
        for segment in line.split(";"):
            segment = segment.strip()
            if not segment or "=" not in segment:
                continue
            tag, _, value = segment.partition("=")
            result[tag.strip().upper()] = value.strip()
    return result


# ── INCAR values (vasp_pipeline/core/precheck.py) ─────────────────────────────

def _float(raw: str) -> float:
    return float(raw.strip().replace("d", "e").replace("D", "e"))


def _int(raw: str) -> int:
    value = _float(raw)
    if value != int(value):
        raise ValueError(raw)
    return int(value)


def _first(raw: str) -> str:
    """Leading token of a scalar tag value (VASP ignores the rest, e.g. '500 eV')."""
    tokens = raw.split()
    return tokens[0] if tokens else raw


def _int_tag(tags: dict[str, str], tag: str, default: int) -> int:
    try:
        return _int(_first(tags[tag])) if tag in tags else default
    except ValueError:
        return default


def _bool_tag(tags: dict[str, str], tag: str) -> bool:
    return tags.get(tag, "").strip().strip(".").upper() in ("TRUE", "T")


def _expand_array(raw: str) -> list[float]:
    """VASP array syntax: '8*0.6 2*5 1' → [0.6]*8 + [5.0]*2 + [1.0]."""
    values: list[float] = []
    for tok in raw.split():
        if "*" in tok:
            count, _, value = tok.partition("*")
            values.extend([_float(value)] * _int(count))
        else:
            values.append(_float(tok))
    return values
