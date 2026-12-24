"""Check the shared DFT inputs against the structures, before any calculation starts.

Nothing is changed here, only checked. The POTCAR (and INCAR) are linked into every
calculation folder, so VASP pairs the POTCAR blocks with the species blocks of each
POSCAR purely by position, and the MAGMOM values with the atoms the same way. The
generator keeps the atom order of the input structure (removing sites, interpolating
and rattling never reorder atoms), so the inputs have to fit that order. A failed
check is a problem of the inputs and has to be fixed outside this module: the run
stops with one ``DftInputError`` listing every problem, and no calculation can be
started from its output.

Two entry points, both used by ``migration_runner`` when ``[dft_setup]`` is enabled:

- ``check_dft_inputs``: before anything is written, against the structure the
  generator starts from (after the optional supercell) and the defect recipe.
- ``check_written_structures``: after generation, before staging, against the POSCAR
  of every structure folder.

The INCAR and POTCAR come as contents (``SinglePointInputs``), so the check is the same
once the inputs come from a database.

Adapted from vasp_pipeline/core/precheck.py (convergence_calcs, commit c595414,
2026-12-22): ``check_potcar``, ``check_magmom``, ``_check_fresh_start``,
``_check_numeric_tags`` and the tag lists; ``SINGLE_POINT_TAGS`` from
vasp_pipeline/single_point/prepare_calc.py. Changes: problems are collected in lists
and raised together instead of going to a ReportBuilder; a POTCAR without TITEL /
VRHFIN headers is an error (there a warning), because no calculation may start
without a passed check; MAGMOM with too many values is an error (there a warning),
because VASP ignores the extra values at the end, which silently shifts every moment
after a removed atom; NELECT is rejected because one from the full cell is wrong for a
vacancy cell (there because the pipeline sets it from `charge`); only the tags read
here are checked as numbers, logical tags on their first token (``_bool_tag`` compares
the whole value, so "LSORBIT = .TRUE. comment" would count as false); fresh-start
values are parsed with ``_int(_first())``; ICHARG may only be 0 or 2 (there only 1/11
are rejected); the single-point tags (NSW, IBRION, ISIF) are checked, not patched.
``_check_ldau`` is adapted from ``check_ldau`` there (same rule: with LDAU = .TRUE.,
LDAUL / LDAUU / LDAUJ have one value per POTCAR block). The species-block, recipe,
duplicate-tag and written-POSCAR checks are new.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from pymatgen.core import Structure

from .single_point_inputs import SinglePointInputs
from .vasp_files import (
    _bool_tag,
    _expand_array,
    _first,
    _int,
    _logical_lines,
    poscar_species,
    potcar_elements,
    read_incar_text,
)

# The values a single point needs (vasp_pipeline/single_point/prepare_calc.py). There
# they are patched into the INCAR; here a different value is an error. Only NSW and
# IBRION are read from this dict (_check_single_point); ISTART and ICHARG are listed
# for completeness but checked by the fresh-start rule (_check_fresh_start), which
# also accepts ICHARG = 0.
SINGLE_POINT_TAGS: dict[str, int] = {"ISTART": 0, "ICHARG": 2, "IBRION": -1, "NSW": 0}

# Tags read here: must parse as numbers.
_INT_TAGS: tuple[str, ...] = ("ISPIN", "ICHARG", "ISTART", "IBRION", "NSW", "ISIF")
_ARRAY_TAGS: tuple[str, ...] = ("MAGMOM", "LDAUL", "LDAUU", "LDAUJ")
# Logical tags read here: evaluated on their first token.
_BOOL_TAGS: tuple[str, ...] = ("LNONCOLLINEAR", "LSORBIT", "LDAU")
_BOOL_VALUES: dict[str, bool] = {"TRUE": True, "T": True, "FALSE": False, "F": False}

# _int / _expand_array raise OverflowError for "inf" or "1e400" (int(inf)).
_BAD_NUMBER = (ValueError, OverflowError)

# How many folder names a grouped problem of the written-POSCAR check lists.
_MAX_FOLDERS_LISTED = 5


class DftInputError(ValueError):
    """The DFT inputs do not fit the structures; no calculation may be started."""

    def __init__(self, problems: Sequence[str], note: str | None = None) -> None:
        self.problems = list(problems)
        lines = [("The DFT inputs failed the check, so no calculation may be started. "
                  "Fix the inputs ([dft_setup] input_dir or the input structure):")]
        lines += [f"  - {problem}" for problem in self.problems]
        if note:
            lines.append(note)
        super().__init__("\n".join(lines))


# ── Helpers ───────────────────────────────────────────────────────────────────

def _text(content: bytes | str) -> str:
    return content.decode("utf-8", errors="replace") if isinstance(content, bytes) else content


def species_blocks(structure: Structure) -> list[tuple[str, int]]:
    """(element, count) of each block of consecutive equal species, as a POSCAR has them."""
    return [(symbol, len(list(group))) for symbol, group in itertools.groupby(
        site.specie.symbol for site in structure)]


def _read_potcar_elements(potcar: bytes | str, errors: list[str]) -> list[str] | None:
    """Element of each POTCAR block, or None (and an error) if no header can be read."""
    text = _text(potcar)
    if not text.strip():
        errors.append("The POTCAR is empty. Provide the real POTCAR, concatenated in "
                      "the order of the species line of the input structure.")
        return None
    elements = potcar_elements(text)
    if not elements:
        errors.append("No TITEL / VRHFIN headers found in the POTCAR, so its element "
                      "order cannot be checked. Provide the real POTCAR, concatenated "
                      "in the order of the species line of the input structure.")
        return None
    return elements


def _check_blocks(elements: Sequence[str], symbols: Sequence[str], where: str,
                  errors: list[str]) -> None:
    if list(symbols) != list(elements):
        errors.append(f"POTCAR elements {' '.join(elements)} do not match the species "
                      f"blocks {' '.join(symbols)} of {where}. VASP pairs them by "
                      "position: concatenate the POTCARs in the order of the POSCAR "
                      "species line (the generator keeps the atom order of the input "
                      "structure).")


def _bool(tags: dict[str, str], tag: str) -> bool:
    """A logical tag, read from its first token (VASP ignores the rest)."""
    return tag in tags and _bool_tag({tag: _first(tags[tag])}, tag)


def _magmom_per_atom(tags: dict[str, str], bad_tags: set[str]) -> int | None:
    """
    Values per atom if VASP reads MAGMOM (ISPIN = 2: 1, non-collinear: 3), else None.
    None as well if a tag deciding this is unusable (already reported).
    """
    if "MAGMOM" not in tags or bad_tags & {"MAGMOM", "ISPIN", "LNONCOLLINEAR", "LSORBIT"}:
        return None
    if _bool(tags, "LNONCOLLINEAR") or _bool(tags, "LSORBIT"):
        return 3
    if "ISPIN" in tags and _int(_first(tags["ISPIN"])) == 2:
        return 1
    return None


def _duplicate_tags(incar_text: str, errors: list[str]) -> set[str]:
    """
    Tags set more than once. read_incar_text keeps the last value, VASP may use
    another, so a duplicate is an error. Same splitting as read_incar_text.
    """
    seen: dict[str, int] = {}
    for line in _logical_lines(incar_text):
        for segment in line.split(";"):
            if "=" in segment:
                tag = segment.partition("=")[0].strip().upper()
                seen[tag] = seen.get(tag, 0) + 1
    duplicates = sorted(tag for tag, n in seen.items() if n > 1)
    if duplicates:
        errors.append(f"The INCAR sets {', '.join(duplicates)} more than once; which "
                      "value VASP uses is not certain. Keep one line per tag.")
    return set(duplicates)


def _read_incar(incar: bytes | str, errors: list[str],
                warnings: list[str]) -> tuple[dict[str, str], set[str]]:
    """INCAR tags and the unusable ones (duplicated or not parsable), with their errors."""
    text = _text(incar)
    tags = read_incar_text(text)
    bad_tags = _duplicate_tags(text, errors)
    bad_tags |= _check_numeric_tags(tags, errors, warnings)
    return tags, bad_tags


# ── INCAR rules (adapted from vasp_pipeline/core/precheck.py) ─────────────────

def _check_numeric_tags(tags: dict[str, str], errors: list[str],
                        warnings: list[str]) -> set[str]:
    """Tags read here must hold numbers (arrays: VASP's n*value syntax). Returns the bad ones."""
    bad: list[str] = []
    bad_tags: set[str] = set()
    trailing: list[str] = []
    for tag in _INT_TAGS:
        if tag not in tags:
            continue
        try:
            _int(_first(tags[tag]))
        except _BAD_NUMBER:
            bad.append(f"{tag} = {tags[tag]} (integer expected)")
            bad_tags.add(tag)
            continue
        if len(tags[tag].split()) > 1:
            trailing.append(f"{tag} = {tags[tag]}")
    for tag in _ARRAY_TAGS:
        if tag in tags:
            try:
                _expand_array(tags[tag])
            except _BAD_NUMBER:
                bad.append(f"{tag} = {tags[tag]} (numbers or n*value expected)")
                bad_tags.add(tag)
    for tag in _BOOL_TAGS:
        if tag not in tags:
            continue
        if _first(tags[tag]).strip(".").upper() not in _BOOL_VALUES:
            bad.append(f"{tag} = {tags[tag]} (.TRUE. or .FALSE. expected)")
            bad_tags.add(tag)
            continue
        if len(tags[tag].split()) > 1:
            trailing.append(f"{tag} = {tags[tag]}")
    if trailing:
        warnings.append(f"INCAR: text after the value is ignored by VASP: "
                        f"{'; '.join(trailing)}. Remove it or make it a comment (# ...).")
    if bad:
        errors.append(f"The INCAR has values VASP cannot read here: {'; '.join(bad)}.")
    return bad_tags


def _check_fresh_start(tags: dict[str, str], bad_tags: set[str], errors: list[str]) -> None:
    """
    Every calculation folder starts without CHGCAR or WAVECAR, so tags that read them
    (ISTART = 1/2/3) are rejected instead of leaving the behaviour to VASP. ICHARG may
    only be 0 or 2 (or unset): 1 and 11 read CHGCAR, 4 reads POT, and >= 10 is
    non-self-consistent. NELECT is rejected too: one from the full cell is wrong for a
    vacancy cell, and neutral cells need none (VASP computes it from the POTCAR).
    """
    if "NELECT" in tags:
        errors.append(f"The INCAR sets NELECT = {tags['NELECT']}. A NELECT from the "
                      "full cell is wrong for a vacancy cell, and a neutral cell needs "
                      "none (VASP computes it from the POTCAR): remove NELECT.")
    if "ISTART" in tags and "ISTART" not in bad_tags:
        value = _int(_first(tags["ISTART"]))
        if value in {1, 2, 3}:
            errors.append(f"The INCAR sets ISTART = {value}, which reads WAVECAR, but every "
                          "calculation folder starts without one. Remove ISTART "
                          "(VASP default 0).")
    if "ICHARG" in tags and "ICHARG" not in bad_tags:
        value = _int(_first(tags["ICHARG"]))
        reasons = []
        if value in {1, 11}:
            reasons.append("reads CHGCAR, but every calculation folder starts without one")
        if value == 4:
            reasons.append("reads the potential from a POT file, which the calculation "
                           "folders do not have")
        if value >= 10:
            reasons.append("keeps the charge density fixed (non-self-consistent), so "
                           "energies and forces are unusable as training data")
        if value not in {0, 2}:
            reason = " and ".join(reasons) or "is not a fresh self-consistent start"
            errors.append(f"The INCAR sets ICHARG = {value}, which {reason}. Use ICHARG "
                          "= 2 (VASP default) or 0, or remove the tag.")


def _check_single_point(tags: dict[str, str], bad_tags: set[str], errors: list[str],
                        warnings: list[str]) -> None:
    """NSW and IBRION as in SINGLE_POINT_TAGS (if set at all); ISIF = 0 only warns."""
    for tag in ("NSW", "IBRION"):
        if tag not in tags or tag in bad_tags:
            continue
        value, needed = _int(_first(tags[tag])), SINGLE_POINT_TAGS[tag]
        if value != needed:
            errors.append(f"The INCAR sets {tag} = {value}, but these are single points: "
                          f"set {tag} = {needed} or remove the tag.")
    if "ISIF" in tags and "ISIF" not in bad_tags and _int(_first(tags["ISIF"])) == 0:
        warnings.append("The INCAR sets ISIF = 0, so VASP computes no stress and the "
                        "training data will have none. Set ISIF = 2 to get it.")


def _check_ldau(tags: dict[str, str], bad_tags: set[str], n_species: int,
                errors: list[str]) -> None:
    """With LDAU = .TRUE., LDAUL / LDAUU / LDAUJ have one value per POTCAR block."""
    if "LDAU" in bad_tags or not _bool(tags, "LDAU"):
        return
    wrong = [f"{tag} has {len(_expand_array(tags[tag]))}"
             for tag in ("LDAUL", "LDAUU", "LDAUJ")
             if tag in tags and tag not in bad_tags
             and len(_expand_array(tags[tag])) != n_species]
    if wrong:
        errors.append(f"LDAU = .TRUE. needs one value per POTCAR block ({n_species}), "
                      f"but {', '.join(wrong)}.")


def _magmom_problem(tags: dict[str, str], per_atom: int, n_atoms: int,
                    detail: str) -> str | None:
    """The MAGMOM count problem for structures of n_atoms atoms, or None if it fits."""
    n_values = len(_expand_array(tags["MAGMOM"]))
    needed = per_atom * n_atoms
    if n_values == needed:
        return None
    what = (f"MAGMOM has {n_values} values, but the structures have {n_atoms} atoms"
            f"{' (3 values per atom, non-collinear)' if per_atom == 3 else ''}: "
            f"MAGMOM needs {needed} values{detail}.")
    if n_values > needed:
        what += (f" VASP would ignore the {n_values - needed} extra value(s) at the end, "
                 "so every moment after a removed atom would silently shift by one "
                 "(an INCAR from the full cell has one value per removed atom too many).")
    return what


def _species_totals(blocks: Sequence[tuple[str, int]]) -> dict[str, int]:
    """Atoms per species over all its blocks, in order of first appearance."""
    totals: dict[str, int] = {}
    for symbol, n in blocks:
        totals[symbol] = totals.get(symbol, 0) + n
    return totals


def _magmom_detail(blocks: Sequence[tuple[str, int]], recipe: Mapping[str, int],
                   per_atom: int) -> str:
    """' (Mg 7, Sc 16, Se 32), e.g. 7*<Mg> 16*<Sc> 32*<Se>' for the vacancy cells."""
    repeated = {symbol for symbol, _ in blocks
                if sum(1 for s, _ in blocks if s == symbol) > 1}
    if not repeated & {s for s, n in recipe.items() if n}:
        counts = []
        for symbol, n in blocks:
            n -= recipe.get(symbol, 0)
            if n > 0:
                counts.append((symbol, n))
        listed = ", ".join(f"{s} {n}" for s, n in counts)
        if per_atom == 3:
            return f" ({listed} atoms), one x y z triple per atom in POSCAR order"
        example = " ".join(f"{n}*<{s}>" for s, n in counts)
        return f" ({listed}), e.g. {example}"
    # A removed species has several blocks: the block counts differ between structures.
    totals = _species_totals(blocks)
    listed = ", ".join(f"{s} {n - recipe.get(s, 0)}" for s, n in totals.items()
                       if n - recipe.get(s, 0) > 0)
    return (f" ({listed} in total; the removed atoms come from different species "
            "blocks in different structures, so take the block counts from each POSCAR)")


# ── Entry points ──────────────────────────────────────────────────────────────

def check_dft_inputs(inputs: SinglePointInputs, structure: Structure,
                     recipe: Mapping[str, int]) -> list[str]:
    """
    Check the INCAR and POTCAR against *structure* (the cell the generator starts
    from, after the optional supercell) and *recipe* (species -> atoms removed).

    Returns the warnings; raises DftInputError listing every problem.
    """
    errors: list[str] = []
    warnings: list[str] = []
    tags, bad_tags = _read_incar(inputs.incar, errors, warnings)
    _check_fresh_start(tags, bad_tags, errors)
    _check_single_point(tags, bad_tags, errors, warnings)

    blocks = species_blocks(structure)
    elements = _read_potcar_elements(inputs.potcar, errors)
    if elements is not None:
        _check_blocks(elements, [s for s, _ in blocks],
                      "the input structure (after the supercell, if any)", errors)
    _check_ldau(tags, bad_tags, len(elements) if elements is not None else len(blocks),
                errors)

    totals = _species_totals(blocks)
    emptied = [s for s, n in recipe.items() if n and n >= totals.get(s, 0)]
    if emptied:
        errors.append(f"The defect recipe removes every {', '.join(emptied)} atom, so the "
                      "POSCARs would have no block for it while the POTCAR still has "
                      "one. Remove fewer atoms of it.")

    per_atom = _magmom_per_atom(tags, bad_tags)
    if per_atom is not None:
        n_atoms = len(structure) - sum(recipe.values())
        problem = _magmom_problem(tags, per_atom, n_atoms,
                                  _magmom_detail(blocks, recipe, per_atom))
        if problem:
            errors.append(problem)

    if errors:
        raise DftInputError(errors)
    return warnings


def structure_folders(output_dir: str | Path) -> list[Path]:
    """Every folder directly under output_dir with a POSCAR (staging links into them)."""
    return [d for d in sorted(Path(output_dir).iterdir())
            if d.is_dir() and (d / "POSCAR").is_file()]


def _grouped(problems: Iterable[tuple[str, str]]) -> list[str]:
    """One line per problem text, naming the folders it occurs in."""
    folders: dict[str, list[str]] = {}
    for text, folder in problems:
        folders.setdefault(text, []).append(folder)
    lines = []
    for text, names in folders.items():
        shown = ", ".join(names[:_MAX_FOLDERS_LISTED])
        more = len(names) - _MAX_FOLDERS_LISTED
        lines.append(f"{text} ({len(names)} folder(s): {shown}"
                     f"{f', and {more} more' if more > 0 else ''})")
    return lines


def check_written_structures(inputs: SinglePointInputs, output_dir: str | Path) -> int:
    """
    Check the POSCAR of every structure folder under *output_dir* against the POTCAR
    (species line) and MAGMOM (atom count). Returns how many were checked; raises
    DftInputError before anything is staged.
    """
    errors: list[str] = []
    elements = _read_potcar_elements(inputs.potcar, errors)
    tags, bad_tags = _read_incar(inputs.incar, errors, [])
    per_atom = _magmom_per_atom(tags, bad_tags)

    problems: list[tuple[str, str]] = []
    folders = structure_folders(output_dir)
    if not folders:
        errors.append(f"No structure folder (subfolder with a POSCAR) was written to "
                      f"{output_dir}, so there is nothing to calculate.")
    for folder in folders:
        try:
            symbols, counts = poscar_species(folder / "POSCAR")
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            problems.append((f"POSCAR is unreadable ({exc})", folder.name))
            continue
        if symbols is None:
            problems.append((("POSCAR has no element symbols (VASP 4 format), so it "
                              "cannot be checked against the POTCAR"), folder.name))
        elif elements is not None and symbols != elements:
            problems.append(((f"POSCAR species blocks {' '.join(symbols)} do not match "
                              f"the POTCAR elements {' '.join(elements)}"), folder.name))
        if per_atom is not None:
            problem = _magmom_problem(tags, per_atom, sum(counts), "")
            if problem:
                problems.append((problem.rstrip("."), folder.name))
    errors += _grouped(problems)

    if errors:
        raise DftInputError(errors, note=(
            f"The structures stay in {output_dir} for inspection; no DFT inputs were "
            "staged and nothing was entered in the database."))
    return len(folders)
