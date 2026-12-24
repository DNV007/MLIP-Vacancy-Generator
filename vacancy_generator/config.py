"""Parsed, validated configuration for the .inp-file-driven migration runner.

``MigrationRunConfig.from_inp_file`` is the single place that turns a raw
``.inp`` file into typed, range-checked values; ``migration_runner.py`` then
works with one object instead of ~30 loose locals. Parsing does not touch the
files the config points to, so it can be unit-tested without them.
"""

from __future__ import annotations

import configparser
import math
import os
from collections.abc import Callable
from dataclasses import MISSING, dataclass, fields
from typing import Any, Optional

_VALID_FAMILY_MODES = {"all", "direct", "tetrahedral", "octahedral"}
# sampling_seed is stored in a SQLite INTEGER column (signed 64 bit).
_MAX_SAMPLING_SEED = 2**63
# Used when [migration] sampling_seed is not given (user decision 2026-12-23).
DEFAULT_SAMPLING_SEED = 42
# Default of [migration] symmetry_tolerance_A (user decision 2026-12-24).
DEFAULT_SYMMETRY_TOLERANCE_A = 0.1


def load_inp_file(path: str) -> configparser.ConfigParser:
    """Parse an INI-style .inp file and return the ConfigParser object."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Input file not found: {path}")
    cfg = configparser.ConfigParser(inline_comment_prefixes=("#", ";"))
    try:
        cfg.read(path)
    except configparser.Error as exc:
        # e.g. a key given twice: one line for the user, not a traceback
        raise ValueError(f"{path}: {' '.join(str(exc).split())}") from exc
    return cfg


# What a getter's value must look like, for the error message of _read.
_EXPECTED_BY_GETTER: dict[str, str] = {
    "getint": "an integer",
    "getfloat": "a number",
    "getboolean": "true or false",
}


def _read(cfg: configparser.ConfigParser, getter: Callable[..., Any], section: str,
          key: str, fallback: Any, expected: str | None = None) -> Any:
    """``getter(section, key, fallback=fallback)`` with a one-line error naming the key.

    *getter* is a bound ConfigParser getter (``cfg.get``, ``cfg.getint``,
    ``cfg.getfloat``, ``cfg.getboolean``). A value of the wrong type raises
    ``ValueError("[section] key must be <expected>, got '<value>'.")``; *expected*
    defaults to the getter's type. A ``configparser.Error`` (e.g. an unescaped ``%``
    in a value) becomes a ``ValueError`` too, so ``migration_runner.main`` prints it
    as one ``ERROR:`` line instead of a traceback.
    """
    try:
        return getter(section, key, fallback=fallback)
    except configparser.InterpolationError as exc:
        raise ValueError(
            f"[{section}] {key}: {' '.join(str(exc).split())} (write %% for a literal %)."
        ) from exc
    except configparser.Error as exc:
        raise ValueError(f"[{section}] {key}: {' '.join(str(exc).split())}") from exc
    except ValueError as exc:
        what = expected or _EXPECTED_BY_GETTER.get(getattr(getter, "__name__", ""),
                                                   "a valid value")
        raw = cfg.get(section, key, raw=True)
        raise ValueError(f"[{section}] {key} must be {what}, got {raw!r}.") from exc


# ---------------------------------------------------------------------------
# [dft_setup]
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DftSetup:
    """Where the shared single-point inputs come from.

    Only the folder path is parsed here; ``file_input_package`` reads the files.
    """

    input_dir: str

    @classmethod
    def from_config(cls, cfg: configparser.ConfigParser) -> Optional["DftSetup"]:
        """Return ``None`` if [dft_setup] is absent or ``enabled = false``."""
        if not cfg.has_section("dft_setup"):
            return None
        if not _read(cfg, cfg.getboolean, "dft_setup", "enabled", True):
            return None

        old_keys = [key for key in cfg.options("dft_setup") if key.startswith("path_to_")]
        if old_keys:
            raise ValueError(
                f"[dft_setup] no longer supports {', '.join(old_keys)}. Set "
                "'input_dir' to a folder with INCAR, POTCAR and optionally KPOINTS."
            )
        input_dir = _read(cfg, cfg.get, "dft_setup", "input_dir", "").strip()
        if not input_dir:
            raise ValueError(
                "Missing required key 'input_dir' under [dft_setup]. Set "
                "'enabled = false' to skip staging the single-point inputs."
            )
        return cls(input_dir=input_dir)


# ---------------------------------------------------------------------------
# [database]
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DatabaseSetup:
    """Where and as what the run is entered into the ML tables.

    Only the values are parsed here; ``ml_database.register`` writes the rows.
    """

    db_path: str
    set_name: str
    author: str
    description: Optional[str] = None

    @classmethod
    def from_config(cls, cfg: configparser.ConfigParser) -> Optional["DatabaseSetup"]:
        """Return ``None`` if [database] is absent or ``enabled = false`` (the default)."""
        if not cfg.has_section("database"):
            return None
        if not _read(cfg, cfg.getboolean, "database", "enabled", False):
            return None

        values = {
            key: _read(cfg, cfg.get, "database", key, "").strip()
            for key in ("db_path", "set_name", "author")
        }
        missing = [key for key, value in values.items() if not value]
        if missing:
            raise ValueError(
                f"Missing required key(s) {', '.join(missing)} under [database]. "
                "Set 'enabled = false' to skip writing to the database."
            )
        description = _read(cfg, cfg.get, "database", "description", "").strip()
        return cls(**values, description=description or None)


# ---------------------------------------------------------------------------
# [slurm]
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SlurmSetup:
    """SLURM settings of the single-point jobs (read by ``ml_database.submit`` only).

    Key names as in vasp_pipeline's pipeline.inp, so the values can be carried over.
    One exception: vasp_pipeline runs its single point with ``slurm_ntasks_relaxation``
    (the INCAR's KPAR / NCORE were chosen for those tasks); here it is ``slurm_ntasks``.
    ``vasp_module`` may stay empty for the generator; ``submit`` requires it.
    """

    slurm_nodes: int = 1
    slurm_ntasks: int = 48
    slurm_time_single_point: str = "02:00:00"
    slurm_mem_per_cpu_mb: int = 2000
    email: str = ""
    vasp_module: str = ""
    vasp_command: str = "vasp"
    venv_path: str = ""

    @classmethod
    def from_config(cls, cfg: configparser.ConfigParser) -> Optional["SlurmSetup"]:
        """Return ``None`` if [slurm] is absent; raise ``ValueError`` on bad values."""
        if not cfg.has_section("slurm"):
            return None
        section = "slurm"
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(cfg.options(section)) - known)
        if unknown:
            # A typo would otherwise fall back to the default without a word
            raise ValueError(
                f"[slurm] unknown key(s): {', '.join(unknown)} — allowed: "
                f"{', '.join(sorted(known))}."
            )
        for key in cfg.options(section):
            if "\n" in _read(cfg, cfg.get, section, key, None):
                raise ValueError(
                    f"[slurm] {key} spans several lines (an indented line below "
                    "a key continues its value) — it is written into the job "
                    "script and must be one line."
                )
        # The dataclass defaults are the fallbacks; every field is an int or a str.
        kwargs: dict[str, Any] = {}
        for field in fields(cls):
            if field.default is MISSING:  # a new field needs a default (the fallback)
                raise TypeError(f"SlurmSetup.{field.name}: no default")
            if field.type == "int":
                kwargs[field.name] = _read(cfg, cfg.getint, section, field.name,
                                           field.default)
            elif field.type == "str":
                kwargs[field.name] = _read(cfg, cfg.get, section, field.name,
                                           field.default).strip()
            else:  # a new field type needs its getter here
                raise TypeError(f"SlurmSetup.{field.name}: unhandled type {field.type}")
        kwargs["venv_path"] = os.path.expanduser(kwargs["venv_path"])
        values = cls(**kwargs)
        values._validate()
        return values

    def _validate(self) -> None:
        # Imported here: slurm.py is standard library only, but lives in ml_database.
        from .ml_database.slurm import wall_time_seconds

        for key in ("slurm_nodes", "slurm_ntasks", "slurm_mem_per_cpu_mb"):
            if getattr(self, key) < 1:
                raise ValueError(f"[slurm] {key} must be >= 1, got {getattr(self, key)}.")
        try:
            wall_time_seconds(self.slurm_time_single_point)
        except ValueError as exc:
            raise ValueError(
                f"[slurm] slurm_time_single_point: {exc} — use e.g. 02:00:00 "
                "(HH:MM:SS) or 1-00:00:00 (D-HH:MM:SS)."
            ) from exc
        if not self.vasp_command:
            raise ValueError("[slurm] vasp_command is empty — e.g. vasp_command = vasp.")


# ---------------------------------------------------------------------------
# Full run config
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MigrationRunConfig:
    """Fully parsed and range-checked contents of a migration-runner .inp file."""

    poscar_file: str
    symprec: float
    match_tol: float

    use_supercell: bool
    min_length: float
    max_atoms: int

    recipe_text: str

    target_family_mode: str
    hop_cutoff: float
    max_candidates: int
    max_assignments: int
    path_images: int
    saddle_shift: float
    both_saddle_sides: bool
    seeds_per_image: int
    rattle_all: bool
    perturb_radius: float
    min_rattle: float
    max_rattle: float
    distance_scale: float
    distance_floor: float
    sampling_seed: int

    write_base_structures: bool
    write_extxyz: bool
    output_dir_raw: str

    # [migration] symmetry_reduction: write one of each set of symmetry-equivalent
    # paths, spread over the part of the path its own symmetry does not repeat
    # (migration_symmetry.py); structure checks only verify.
    symmetry_reduction: bool = False
    # [migration] symmetry_tolerance_A: largest per-site distance (Å) for two unrattled
    # structures to count as the same in the structure checks of symmetry_reduction.
    symmetry_tolerance_a: float = DEFAULT_SYMMETRY_TOLERANCE_A
    dft_setup: Optional[DftSetup] = None
    database: Optional[DatabaseSetup] = None
    slurm: Optional[SlurmSetup] = None

    @classmethod
    def from_inp_file(cls, path: str) -> "MigrationRunConfig":
        cfg = load_inp_file(path)

        recipe_text = _read(cfg, cfg.get, "defect", "recipe", None)
        if recipe_text is None:
            raise ValueError(
                "Missing required key 'recipe' under [defect] in the input file. "
                "Expected format: 'Mg:1' or 'Mg:1, Se:2'."
            )

        def get(section: str, key: str, fallback: str) -> str:
            return _read(cfg, cfg.get, section, key, fallback)

        def get_int(section: str, key: str, fallback: int,
                    expected: str | None = None) -> int:
            return _read(cfg, cfg.getint, section, key, fallback, expected)

        def get_float(section: str, key: str, fallback: float,
                      expected: str | None = None) -> float:
            return _read(cfg, cfg.getfloat, section, key, fallback, expected)

        def get_bool(section: str, key: str, fallback: bool) -> bool:
            return _read(cfg, cfg.getboolean, section, key, fallback)

        config = cls(
            poscar_file=get("structure", "poscar_file", "POSCAR"),
            symprec=get_float("structure", "symprec", 1e-3),
            match_tol=get_float("structure", "match_tol", 1e-4),
            use_supercell=get_bool("supercell", "enabled", False),
            min_length=get_float("supercell", "min_length", 10.0),
            max_atoms=get_int("supercell", "max_atoms", 400),
            recipe_text=recipe_text,
            target_family_mode=get("migration", "target_family", "all"),
            hop_cutoff=get_float("migration", "hop_cutoff", 4.0),
            max_candidates=get_int("migration", "max_candidates", 6),
            max_assignments=get_int("migration", "max_assignments", 5),
            path_images=get_int("migration", "path_images", 5),
            saddle_shift=get_float("migration", "saddle_shift", 0.15),
            both_saddle_sides=get_bool("migration", "both_saddle_sides", False),
            seeds_per_image=get_int("migration", "seeds_per_image", 0),
            rattle_all=get_bool("migration", "rattle_all", True),
            perturb_radius=get_float("migration", "perturb_radius", 4.0),
            min_rattle=get_float("migration", "min_rattle", 0.02),
            max_rattle=get_float("migration", "max_rattle", 0.08),
            distance_scale=get_float("migration", "distance_scale", 0.55),
            distance_floor=get_float("migration", "distance_floor", 0.80),
            sampling_seed=get_int("migration", "sampling_seed", DEFAULT_SAMPLING_SEED,
                                  "an integer >= 0"),
            symmetry_reduction=get_bool("migration", "symmetry_reduction", False),
            symmetry_tolerance_a=get_float("migration", "symmetry_tolerance_A",
                                           DEFAULT_SYMMETRY_TOLERANCE_A,
                                           "a finite number > 0 (Å)"),
            write_base_structures=get_bool("output", "write_base_structures", True),
            write_extxyz=get_bool("output", "write_extxyz", False),
            output_dir_raw=get("output", "output_dir", "").strip(),
            dft_setup=DftSetup.from_config(cfg),
            database=DatabaseSetup.from_config(cfg),
            slurm=SlurmSetup.from_config(cfg),
        )
        config._validate()
        return config

    def _validate(self) -> None:
        if self.symprec <= 0:
            raise ValueError("symprec must be > 0.")
        if self.match_tol <= 0:
            raise ValueError("match_tol must be > 0.")
        if self.use_supercell and self.min_length <= 0:
            raise ValueError("supercell min_length must be > 0.")
        if self.use_supercell and self.max_atoms < 1:
            raise ValueError("supercell max_atoms must be >= 1.")
        if self.target_family_mode not in _VALID_FAMILY_MODES:
            raise ValueError(
                f"Unknown target_family '{self.target_family_mode}'. "
                f"Valid values: {sorted(_VALID_FAMILY_MODES)}"
            )
        if self.hop_cutoff <= 0:
            raise ValueError("hop_cutoff must be > 0.")
        if self.max_candidates < 1:
            raise ValueError(f"max_candidates must be >= 1, got {self.max_candidates}.")
        if self.max_assignments < 1:
            raise ValueError(f"max_assignments must be >= 1, got {self.max_assignments}.")
        if self.path_images < 2:
            raise ValueError("path_images must be at least 2.")
        if self.seeds_per_image < 0:
            raise ValueError(
                f"seeds_per_image must be >= 0 (0 = none), got {self.seeds_per_image}."
            )
        if not 0 <= self.sampling_seed < _MAX_SAMPLING_SEED:
            raise ValueError(
                f"sampling_seed must be >= 0 and < 2**63 (SQLite INTEGER), "
                f"got {self.sampling_seed}."
            )
        if not (math.isfinite(self.symmetry_tolerance_a) and self.symmetry_tolerance_a > 0):
            raise ValueError(
                f"[migration] symmetry_tolerance_A must be a finite number > 0 (Å), got "
                f"{self.symmetry_tolerance_a}."
            )
        if self.seeds_per_image > 0:
            if self.min_rattle < 0:
                raise ValueError("min_rattle must be >= 0.")
            if self.max_rattle < self.min_rattle:
                raise ValueError("max_rattle must be >= min_rattle.")
            if not self.rattle_all and self.perturb_radius < 0:
                raise ValueError("perturb_radius must be >= 0.")
