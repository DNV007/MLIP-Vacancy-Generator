"""Parsed, validated configuration for the .inp-file-driven migration runner.

``MigrationRunConfig.from_inp_file`` is the single place that turns a raw
``.inp`` file into typed, range-checked values; ``migration_runner.py`` then
works with one object instead of ~30 loose locals. Parsing does not touch the
files the config points to, so it can be unit-tested without them.
"""

from __future__ import annotations

import configparser
import os
from dataclasses import dataclass, fields
from typing import Optional

_VALID_FAMILY_MODES = {"all", "direct", "tetrahedral", "octahedral"}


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
        if not cfg.getboolean("dft_setup", "enabled", fallback=True):
            return None

        old_keys = [key for key in cfg.options("dft_setup") if key.startswith("path_to_")]
        if old_keys:
            raise ValueError(
                f"[dft_setup] no longer supports {', '.join(old_keys)}. Set "
                "'input_dir' to a folder with INCAR, POTCAR and optionally KPOINTS."
            )
        input_dir = cfg.get("dft_setup", "input_dir", fallback="").strip()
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
        if not cfg.getboolean("database", "enabled", fallback=False):
            return None

        values = {
            key: cfg.get("database", key, fallback="").strip()
            for key in ("db_path", "set_name", "author")
        }
        missing = [key for key, value in values.items() if not value]
        if missing:
            raise ValueError(
                f"Missing required key(s) {', '.join(missing)} under [database]. "
                "Set 'enabled = false' to skip writing to the database."
            )
        description = cfg.get("database", "description", fallback="").strip()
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
        try:
            for key in cfg.options(section):
                if "\n" in cfg.get(section, key):
                    raise ValueError(
                        f"[slurm] {key} spans several lines (an indented line below "
                        "a key continues its value) — it is written into the job "
                        "script and must be one line."
                    )
            values = cls(
                slurm_nodes=cfg.getint(section, "slurm_nodes", fallback=1),
                slurm_ntasks=cfg.getint(section, "slurm_ntasks", fallback=48),
                slurm_time_single_point=cfg.get(
                    section, "slurm_time_single_point", fallback="02:00:00").strip(),
                slurm_mem_per_cpu_mb=cfg.getint(section, "slurm_mem_per_cpu_mb",
                                                fallback=2000),
                email=cfg.get(section, "email", fallback="").strip(),
                vasp_module=cfg.get(section, "vasp_module", fallback="").strip(),
                vasp_command=cfg.get(section, "vasp_command", fallback="vasp").strip(),
                venv_path=os.path.expanduser(
                    cfg.get(section, "venv_path", fallback="").strip()),
            )
        except configparser.Error as exc:
            raise ValueError(f"[slurm]: {' '.join(str(exc).split())}") from exc
        except ValueError as exc:
            if str(exc).startswith("[slurm]"):
                raise
            raise ValueError(f"[slurm]: {exc}") from exc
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

    dft_setup: Optional[DftSetup] = None
    database: Optional[DatabaseSetup] = None
    slurm: Optional[SlurmSetup] = None

    @classmethod
    def from_inp_file(cls, path: str) -> "MigrationRunConfig":
        cfg = load_inp_file(path)

        try:
            recipe_text = cfg.get("defect", "recipe")
        except (configparser.NoSectionError, configparser.NoOptionError) as exc:
            raise ValueError(
                "Missing required key 'recipe' under [defect] in the input file. "
                "Expected format: 'Mg:1' or 'Mg:1, Se:2'."
            ) from exc

        config = cls(
            poscar_file=cfg.get("structure", "poscar_file", fallback="POSCAR"),
            symprec=cfg.getfloat("structure", "symprec", fallback=1e-3),
            match_tol=cfg.getfloat("structure", "match_tol", fallback=1e-4),
            use_supercell=cfg.getboolean("supercell", "enabled", fallback=False),
            min_length=cfg.getfloat("supercell", "min_length", fallback=10.0),
            max_atoms=cfg.getint("supercell", "max_atoms", fallback=400),
            recipe_text=recipe_text,
            target_family_mode=cfg.get("migration", "target_family", fallback="all"),
            hop_cutoff=cfg.getfloat("migration", "hop_cutoff", fallback=4.0),
            max_candidates=cfg.getint("migration", "max_candidates", fallback=6),
            max_assignments=cfg.getint("migration", "max_assignments", fallback=5),
            path_images=cfg.getint("migration", "path_images", fallback=5),
            saddle_shift=cfg.getfloat("migration", "saddle_shift", fallback=0.15),
            both_saddle_sides=cfg.getboolean("migration", "both_saddle_sides", fallback=False),
            seeds_per_image=cfg.getint("migration", "seeds_per_image", fallback=0),
            rattle_all=cfg.getboolean("migration", "rattle_all", fallback=True),
            perturb_radius=cfg.getfloat("migration", "perturb_radius", fallback=4.0),
            min_rattle=cfg.getfloat("migration", "min_rattle", fallback=0.02),
            max_rattle=cfg.getfloat("migration", "max_rattle", fallback=0.08),
            distance_scale=cfg.getfloat("migration", "distance_scale", fallback=0.55),
            distance_floor=cfg.getfloat("migration", "distance_floor", fallback=0.80),
            sampling_seed=cfg.getint("migration", "sampling_seed", fallback=12345),
            write_base_structures=cfg.getboolean("output", "write_base_structures", fallback=True),
            write_extxyz=cfg.getboolean("output", "write_extxyz", fallback=False),
            output_dir_raw=cfg.get("output", "output_dir", fallback="").strip(),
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
        if self.path_images < 2:
            raise ValueError("path_images must be at least 2.")
        if self.seeds_per_image > 0:
            if self.min_rattle < 0:
                raise ValueError("min_rattle must be >= 0.")
            if self.max_rattle < self.min_rattle:
                raise ValueError("max_rattle must be >= min_rattle.")
            if not self.rattle_all and self.perturb_radius < 0:
                raise ValueError("perturb_radius must be >= 0.")
