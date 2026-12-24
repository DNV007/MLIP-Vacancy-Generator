"""Tests of vacancy_generator/config.py: range checks and value parsing of the .inp file."""

from __future__ import annotations

import configparser
from pathlib import Path

import pytest

from vacancy_generator.config import (
    MigrationRunConfig,
    SlurmSetup,
    _read,
    load_inp_file,
)

_BASE = "[defect]\nrecipe = Mg:1\n"


def _config(tmp_path: Path, body: str) -> MigrationRunConfig:
    path = tmp_path / "run.inp"
    path.write_text(_BASE + body, encoding="utf-8")
    return MigrationRunConfig.from_inp_file(str(path))


class TestRangeChecks:
    @pytest.mark.parametrize("key", ["max_candidates", "max_assignments"])
    @pytest.mark.parametrize("value", [0, -1])
    def test_at_least_one_rejected(self, tmp_path: Path, key: str, value: int):
        with pytest.raises(ValueError, match=rf"{key} must be >= 1, got {value}\."):
            _config(tmp_path, f"[migration]\n{key} = {value}\n")

    @pytest.mark.parametrize("key", ["max_candidates", "max_assignments"])
    def test_one_accepted(self, tmp_path: Path, key: str):
        assert getattr(_config(tmp_path, f"[migration]\n{key} = 1\n"), key) == 1

    def test_negative_seeds_per_image_rejected(self, tmp_path: Path):
        with pytest.raises(ValueError, match=r"seeds_per_image must be >= 0.*got -1\."):
            _config(tmp_path, "[migration]\nseeds_per_image = -1\n")

    def test_zero_seeds_per_image_accepted(self, tmp_path: Path):
        assert _config(tmp_path, "[migration]\nseeds_per_image = 0\n").seeds_per_image == 0

    def test_defaults_unchanged(self, tmp_path: Path):
        config = _config(tmp_path, "")
        assert (config.max_candidates, config.max_assignments, config.seeds_per_image,
                config.path_images, config.hop_cutoff, config.saddle_shift,
                config.rattle_all, config.symprec, config.target_family_mode,
                config.output_dir_raw, config.sampling_seed) == (
            6, 5, 0, 5, 4.0, 0.15, True, 1e-3, "all", "", 42)


class TestValueErrors:
    @pytest.mark.parametrize("section, key, value, expected", [
        ("migration", "max_candidates", "six", "an integer"),
        ("migration", "path_images", "4.5", "an integer"),
        ("supercell", "max_atoms", "many", "an integer"),
        ("migration", "hop_cutoff", "far", "a number"),
        ("structure", "symprec", "1e-3x", "a number"),
        ("migration", "rattle_all", "maybe", "true or false"),
        ("output", "write_extxyz", "2", "true or false"),
        ("supercell", "enabled", "yes please", "true or false"),
    ])
    def test_wrong_type_names_key_type_and_value(self, tmp_path: Path, section: str,
                                                 key: str, value: str, expected: str):
        with pytest.raises(ValueError, match=rf"^\[{section}\] {key} must be {expected}, "
                                             rf"got '{value}'\.$"):
            _config(tmp_path, f"[{section}]\n{key} = {value}\n")

    def test_special_messages_kept(self, tmp_path: Path):
        with pytest.raises(ValueError, match=r"\[migration\] sampling_seed must be an "
                                             r"integer >= 0, got 'x'"):
            _config(tmp_path, "[migration]\nsampling_seed = x\n")
        with pytest.raises(ValueError, match=r"\[migration\] symmetry_tolerance_A must be "
                                             r"a finite number > 0 \(Å\), got 'x'"):
            _config(tmp_path, "[migration]\nsymmetry_tolerance_A = x\n")

    @pytest.mark.parametrize("section, key", [
        ("structure", "poscar_file"),
        ("defect", "recipe"),
        ("migration", "max_candidates"),
        ("output", "output_dir"),
        ("database", "set_name"),
        ("dft_setup", "input_dir"),
    ])
    def test_percent_is_value_error(self, tmp_path: Path, section: str, key: str):
        path = tmp_path / "run.inp"
        body = "" if section == "defect" else _BASE
        extra = "enabled = true\n" if section == "database" else ""
        path.write_text(f"{body}[{section}]\n{extra}{key} = 50%\n", encoding="utf-8")
        with pytest.raises(ValueError, match=rf"^\[{section}\] {key}: .*%% for a literal %"
                           ) as info:
            MigrationRunConfig.from_inp_file(str(path))
        assert not isinstance(info.value, configparser.Error)
        assert isinstance(info.value.__cause__, configparser.InterpolationError)

    def test_escaped_percent_accepted(self, tmp_path: Path):
        assert _config(tmp_path, "[output]\noutput_dir = run_50%%\n").output_dir_raw == "run_50%"

    def test_missing_recipe(self, tmp_path: Path):
        path = tmp_path / "run.inp"
        path.write_text("[structure]\nposcar_file = POSCAR\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Missing required key 'recipe' under"):
            MigrationRunConfig.from_inp_file(str(path))

    def test_read_fallback_and_missing_section(self):
        cfg = configparser.ConfigParser()
        assert _read(cfg, cfg.getint, "nowhere", "key", 7) == 7
        assert _read(cfg, cfg.get, "nowhere", "key", None) is None


class TestSlurmSetupDefaults:
    def _slurm(self, tmp_path: Path, body: str) -> SlurmSetup | None:
        path = tmp_path / "s.inp"
        path.write_text(body, encoding="utf-8")
        return SlurmSetup.from_config(load_inp_file(str(path)))

    def test_dataclass_defaults(self):
        assert SlurmSetup() == SlurmSetup(
            slurm_nodes=1, slurm_ntasks=48, slurm_time_single_point="02:00:00",
            slurm_mem_per_cpu_mb=2000, email="", vasp_module="", vasp_command="vasp",
            venv_path="")

    def test_empty_section_gives_defaults(self, tmp_path: Path):
        assert self._slurm(tmp_path, "[slurm]\n") == SlurmSetup()

    def test_absent_section(self, tmp_path: Path):
        assert self._slurm(tmp_path, _BASE) is None

    def test_values_are_stripped(self, tmp_path: Path):
        cfg = self._slurm(tmp_path, "[slurm]\nvasp_module = chem/vasp   \nslurm_ntasks = 96\n")
        assert cfg.vasp_module == "chem/vasp" and cfg.slurm_ntasks == 96

    def test_non_integer_names_key(self, tmp_path: Path):
        with pytest.raises(ValueError, match=r"^\[slurm\] slurm_ntasks must be an integer, "
                                             r"got 'many'\.$"):
            self._slurm(tmp_path, "[slurm]\nslurm_ntasks = many\n")

    def test_multiline_value_rejected(self, tmp_path: Path):
        with pytest.raises(ValueError, match=r"^\[slurm\] slurm_nodes spans several lines"):
            self._slurm(tmp_path, "[slurm]\nslurm_nodes = 1\n  2\n")

    def test_percent_names_key(self, tmp_path: Path):
        with pytest.raises(ValueError, match=r"^\[slurm\] email: "):
            self._slurm(tmp_path, "[slurm]\nemail = 50%\n")
