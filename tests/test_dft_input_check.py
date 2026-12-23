"""Tests for vacancy_generator.dft_input_check (and the copied vasp_files parsers)."""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import pytest
from pymatgen.core import Lattice, Structure

from vacancy_generator import migration_runner
from vacancy_generator.dft_input_check import (
    DftInputError,
    check_dft_inputs,
    check_written_structures,
    species_blocks,
    structure_folders,
)
from vacancy_generator.single_point_inputs import SinglePointInputs
from vacancy_generator.vasp_files import (
    _expand_array,
    poscar_species,
    potcar_elements,
    read_incar_text,
)

REPO = Path(__file__).resolve().parent.parent
POSCAR_PATH = REPO / "vacancy_generator" / "POSCAR"     # Mg8 Sc16 Se32


def _potcar(*elements: str) -> bytes:
    """POTCAR headers as in a real POTCAR (one block per element)."""
    return "".join(
        f"  PAW_PBE {el} 13Apr2007\n   VRHFIN ={el.split('_')[0]}: p6s2\n"
        f"   TITEL  = PAW_PBE {el} 13Apr2007\n   POMASS =   24.305; ZVAL   =    8.000\n"
        for el in elements).encode()


MGSCSE = _potcar("Mg_pv", "Sc_sv", "Se")


def _inputs(incar: str = "ENCUT = 520\n", potcar: bytes = MGSCSE) -> SinglePointInputs:
    return SinglePointInputs(incar=incar.encode(), potcar=potcar, kpoints=b"mesh")


@pytest.fixture(scope="module")
def spinel() -> Structure:
    return Structure.from_file(str(POSCAR_PATH))


def _problems(exc_info) -> list[str]:
    return exc_info.value.problems


# ── Parsers ───────────────────────────────────────────────────────────────────

class TestParsers:
    def test_real_looking_headers(self):
        assert potcar_elements(MGSCSE.decode()) == ["Mg", "Sc", "Se"]

    def test_real_label_variants(self):
        text = "".join(f"   TITEL  = PAW_PBE {label} 05Dec2013\n   VRHFIN ={el}: s p\n"
                       for label, el in (("Sc_sv_GW", "Sc"), ("Se_GW", "Se"),
                                         ("H.75", "H"), ("H1.25", "H")))
        # TITEL misses "H1.25" (digit after the symbol); VRHFIN has all four blocks.
        assert potcar_elements(text) == ["Sc", "Se", "H", "H"]

    def test_vrhfin_only(self):
        text = "   VRHFIN =Mg: p6s2\n   VRHFIN =Se: s2p4\n"
        assert potcar_elements(text) == ["Mg", "Se"]

    def test_incar_continuation_comments_semicolons(self):
        tags = read_incar_text("ispin = 2 ; NSW = 0 # x\nMAGMOM = 2*1 \\\n 3*0 ! c\n")
        assert tags == {"ISPIN": "2", "NSW": "0", "MAGMOM": "2*1 3*0"}

    def test_expand_array(self):
        assert _expand_array("2*0.5 1 3*2") == [0.5, 0.5, 1.0, 2.0, 2.0, 2.0]

    def test_poscar_species_vasp4(self, tmp_path):
        p = tmp_path / "POSCAR"
        p.write_text("x\n1.0\n1 0 0\n0 1 0\n0 0 1\n1 1\nDirect\n0 0 0\n.5 .5 .5\n")
        assert poscar_species(p) == (None, [1, 1])

    def test_species_blocks_mixed(self):
        s = Structure(Lattice.cubic(5.0), ["Mg", "Se", "Mg", "Se"],
                      [[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]])
        assert species_blocks(s) == [("Mg", 1), ("Se", 1), ("Mg", 1), ("Se", 1)]


# ── check_dft_inputs: POTCAR and recipe ───────────────────────────────────────

class TestPotcar:
    def test_passes(self, spinel):
        assert check_dft_inputs(_inputs(), spinel, {"Mg": 1}) == []

    def test_wrong_order(self, spinel):
        with pytest.raises(DftInputError, match="Sc Mg Se do not match.*Mg Sc Se") as ei:
            check_dft_inputs(_inputs(potcar=_potcar("Sc_sv", "Mg_pv", "Se")), spinel,
                             {"Mg": 1})
        assert len(_problems(ei)) == 1

    def test_missing_element(self, spinel):
        with pytest.raises(DftInputError, match="POTCAR elements Mg Se do not match"):
            check_dft_inputs(_inputs(potcar=_potcar("Mg", "Se")), spinel, {"Mg": 1})

    @pytest.mark.parametrize("potcar", [b"This is a dummy file.\n", b"potcar"])
    def test_no_headers(self, spinel, potcar):
        with pytest.raises(DftInputError, match="No TITEL / VRHFIN headers"):
            check_dft_inputs(_inputs(potcar=potcar), spinel, {"Mg": 1})

    def test_empty(self, spinel):
        with pytest.raises(DftInputError, match="POTCAR is empty"):
            check_dft_inputs(_inputs(potcar=b"  \n"), spinel, {"Mg": 1})

    def test_mixed_species_blocks(self):
        s = Structure(Lattice.cubic(8.0), ["Mg", "Se", "Mg", "Se"],
                      [[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]])
        assert check_dft_inputs(_inputs(potcar=_potcar("Mg", "Se", "Mg", "Se")), s,
                                {"Se": 1}) == []
        with pytest.raises(DftInputError, match="Mg Se do not match.*Mg Se Mg Se"):
            check_dft_inputs(_inputs(potcar=_potcar("Mg", "Se")), s, {"Se": 1})

    def test_recipe_removes_every_atom_of_an_element(self, spinel):
        with pytest.raises(DftInputError, match="removes every Mg atom") as ei:
            check_dft_inputs(_inputs(), spinel, {"Mg": 8})
        assert len(_problems(ei)) == 1


# ── check_dft_inputs: INCAR rules ─────────────────────────────────────────────

class TestIncar:
    def test_nelect(self, spinel):
        with pytest.raises(DftInputError, match="NELECT = 432.*remove NELECT"):
            check_dft_inputs(_inputs("NELECT = 432\n"), spinel, {"Mg": 1})

    @pytest.mark.parametrize("line, match", [
        ("ICHARG = 1", "ICHARG = 1, which reads CHGCAR"),
        ("ICHARG = 11", ("ICHARG = 11, which reads CHGCAR.* and keeps the charge density "
                         r"fixed \(non-self-consistent\)")),
        ("ICHARG = 12", r"ICHARG = 12, which keeps the charge density fixed"),
        ("ICHARG = 4", "ICHARG = 4, which reads the potential from a POT file"),
        ("ICHARG = 5", "ICHARG = 5, which is not a fresh self-consistent start"),
        ("ICHARG = -1", "ICHARG = -1, which is not a fresh"),
        ("ISTART = 1", "ISTART = 1, which reads WAVECAR"),
        ("ISTART = 2", "ISTART = 2, which reads WAVECAR"),
        ("ISTART = 3", "ISTART = 3, which reads WAVECAR"),
    ])
    def test_fresh_start_rejected(self, spinel, line, match):
        with pytest.raises(DftInputError, match=match) as ei:
            check_dft_inputs(_inputs(line + "\n"), spinel, {"Mg": 1})
        assert len(_problems(ei)) == 1

    @pytest.mark.parametrize("line", ["ICHARG = 2", "ISTART = 0", "ICHARG = 0"])
    def test_fresh_start_ok(self, spinel, line):
        assert check_dft_inputs(_inputs(line + "\n"), spinel, {"Mg": 1}) == []

    @pytest.mark.parametrize("line, match", [("NSW = 5", "NSW = 5.*NSW = 0"),
                                             ("IBRION = 2", "IBRION = 2.*IBRION = -1")])
    def test_single_point_rejected(self, spinel, line, match):
        with pytest.raises(DftInputError, match=match):
            check_dft_inputs(_inputs(line + "\n"), spinel, {"Mg": 1})

    def test_single_point_ok(self, spinel):
        incar = "NSW = 0\nIBRION = -1\nISIF = 2\n"
        assert check_dft_inputs(_inputs(incar), spinel, {"Mg": 1}) == []

    def test_isif_zero_warns_only(self, spinel):
        warnings = check_dft_inputs(_inputs("ISIF = 0\n"), spinel, {"Mg": 1})
        assert len(warnings) == 1 and "ISIF = 0" in warnings[0]

    def test_trailing_text_warns(self, spinel):
        warnings = check_dft_inputs(_inputs("NSW = 0 steps\n"), spinel, {"Mg": 1})
        assert any("ignored by VASP" in w for w in warnings)

    @pytest.mark.parametrize("line", ["NSW = zero", "ISPIN = 2.5", "IBRION = inf",
                                      "MAGMOM = 2*a", "ISPIN = inf", "LSORBIT = yes",
                                      "LDAU = maybe", "LDAUU = 3 x"])
    def test_not_a_number(self, spinel, line):
        with pytest.raises(DftInputError, match="VASP cannot read here") as ei:
            check_dft_inputs(_inputs(line + "\nISPIN = 2\n" if "ISPIN" not in line
                                     else line + "\n"), spinel, {"Mg": 1})
        assert len(_problems(ei)) == 1    # no follow-up error from the bad value

    @pytest.mark.parametrize("incar, tags", [
        ("ISPIN = 2\nMAGMOM = 8*0.6 16*1 32*0\nMAGMOM = 7*0.6 16*1 32*0\n", "MAGMOM"),
        ("NSW = 50\nNSW = 0\n", "NSW"),
        ("nsw = 0 ; NSW = 0\n", "NSW"),
        ("ENCUT = 520\nencut = 400\nISIF = 2 ; isif = 3\n", "ENCUT, ISIF"),
    ])
    def test_duplicate_tags(self, spinel, incar, tags):
        with pytest.raises(DftInputError, match=f"sets {tags} more than once") as ei:
            check_dft_inputs(_inputs(incar), spinel, {"Mg": 1})
        assert len(_problems(ei)) == 1    # the duplicated value is not checked further

    def test_ldau(self, spinel):
        ok = "LDAU = .TRUE.\nLDAUL = -1 2 -1\nLDAUU = 0 3 0\nLDAUJ = 3*0\n"
        assert check_dft_inputs(_inputs(ok), spinel, {"Mg": 1}) == []
        bad = "LDAU = .TRUE.\nLDAUL = -1 2\nLDAUU = 0 3 0 0\n"
        with pytest.raises(DftInputError, match=r"one value per POTCAR block \(3\), but "
                                                "LDAUL has 2, LDAUU has 4"):
            check_dft_inputs(_inputs(bad), spinel, {"Mg": 1})
        off = "LDAU = .FALSE.\nLDAUL = -1 2\n"
        assert check_dft_inputs(_inputs(off), spinel, {"Mg": 1}) == []

    def test_all_problems_collected(self, spinel):
        incar = "NELECT = 1\nNSW = 3\nICHARG = 11\nISPIN = 2\nMAGMOM = 56*0.6\n"
        with pytest.raises(DftInputError) as ei:
            check_dft_inputs(_inputs(incar, potcar=b"dummy"), spinel, {"Mg": 1})
        assert len(_problems(ei)) == 5
        assert str(ei.value).count("\n  - ") == 5


# ── check_dft_inputs: MAGMOM ──────────────────────────────────────────────────

class TestMagmom:
    @pytest.mark.parametrize("magmom", ["7*0.6 16*1 32*0", "55*0.6",
                                        " ".join(["0.6"] * 55)])
    def test_right_count_compressed_and_explicit(self, spinel, magmom):
        incar = f"ISPIN = 2\nMAGMOM = {magmom}\n"
        assert check_dft_inputs(_inputs(incar), spinel, {"Mg": 1}) == []

    def test_too_many_full_cell(self, spinel):
        incar = "ISPIN = 2\nMAGMOM = 8*0.6 16*1 32*0\n"
        with pytest.raises(DftInputError) as ei:
            check_dft_inputs(_inputs(incar), spinel, {"Mg": 1})
        (msg,) = _problems(ei)
        assert "MAGMOM has 56 values, but the structures have 55 atoms" in msg
        assert "MAGMOM needs 55 values (Mg 7, Sc 16, Se 32), e.g. 7*<Mg> 16*<Sc> 32*<Se>" \
            in msg
        assert "extra value(s)" in msg

    def test_too_few(self, spinel):
        with pytest.raises(DftInputError, match="MAGMOM has 54 values") as ei:
            check_dft_inputs(_inputs("ISPIN = 2\nMAGMOM = 54*0\n"), spinel, {"Mg": 1})
        assert "extra" not in _problems(ei)[0]

    @pytest.mark.parametrize("incar", ["ISPIN = 1\nMAGMOM = 3*0\n", "MAGMOM = 3*0\n"])
    def test_ignored_without_spin(self, spinel, incar):
        assert check_dft_inputs(_inputs(incar), spinel, {"Mg": 1}) == []

    @pytest.mark.parametrize("flag", ["LSORBIT = .TRUE.  spin-orbit",
                                      "LNONCOLLINEAR = T # comment"])
    def test_noncollinear_trailing_text(self, spinel, flag):
        with pytest.raises(DftInputError, match="needs 165 values"):
            check_dft_inputs(_inputs(f"{flag}\nMAGMOM = 55*0.6\n"), spinel, {"Mg": 1})
        warnings = check_dft_inputs(_inputs(f"{flag}\nMAGMOM = 165*0\n"), spinel,
                                    {"Mg": 1})
        assert ("ignored by VASP" in " ".join(warnings)) == ("spin-orbit" in flag)

    def test_ispin_inf_no_traceback(self, spinel):
        with pytest.raises(DftInputError, match="ISPIN = inf"):
            check_dft_inputs(_inputs("ISPIN = inf\nMAGMOM = 3*0\n"), spinel, {"Mg": 1})

    @pytest.mark.parametrize("flag", ["LNONCOLLINEAR = .TRUE.", "LSORBIT = T",
                                      "LSORBIT = .T."])
    def test_noncollinear(self, spinel, flag):
        assert check_dft_inputs(_inputs(f"{flag}\nMAGMOM = 165*0\n"), spinel,
                                {"Mg": 1}) == []
        with pytest.raises(DftInputError, match="MAGMOM has 55 values.*non-collinear.*"
                                                "needs 165 values"):
            check_dft_inputs(_inputs(f"{flag}\nMAGMOM = 55*0\n"), spinel, {"Mg": 1})

    def test_mixed_blocks_message(self):
        s = Structure(Lattice.cubic(8.0), ["Mg", "Se", "Mg", "Se"],
                      [[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]])
        inputs = _inputs("ISPIN = 2\nMAGMOM = 4*0\n", potcar=_potcar("Mg", "Se", "Mg", "Se"))
        with pytest.raises(DftInputError, match=r"needs 3 values \(Mg 1, Se 2 in total; "
                                                "the removed atoms come from different"):
            check_dft_inputs(inputs, s, {"Mg": 1})
        # removed species only in one block: per-block counts
        inputs = _inputs("ISPIN = 2\nMAGMOM = 4*0\n", potcar=_potcar("Mg", "Se", "Mg", "Se"))
        s2 = Structure(Lattice.cubic(8.0), ["Mg", "Mg", "Se", "Mg"],
                       [[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]])
        with pytest.raises(DftInputError, match=r"needs 3 values \(Mg 2, Mg 1\)"):
            check_dft_inputs(inputs, s2, {"Se": 1})


# ── check_written_structures ──────────────────────────────────────────────────

def _write_folder(out: Path, name: str, structure: Structure) -> Path:
    d = out / name
    d.mkdir(parents=True)
    structure.to(fmt="poscar", filename=str(d / "POSCAR"))
    return d


class TestWrittenStructures:
    @pytest.fixture
    def tree(self, tmp_path, spinel) -> Path:
        out = tmp_path / "out"
        vac = spinel.copy()
        vac.remove_sites([0])
        for i in range(3):
            _write_folder(out, f"Mg1_base{i:04d}", vac)
        (out / "not_a_structure").mkdir()
        return out

    def test_passes(self, tree):
        incar = "ISPIN = 2\nMAGMOM = 7*0.6 16*1 32*0\n"
        assert check_written_structures(_inputs(incar), tree) == 3
        assert [d.name for d in structure_folders(tree)] == [
            "Mg1_base0000", "Mg1_base0001", "Mg1_base0002"]

    def test_species_mismatch_grouped(self, tree):
        with pytest.raises(DftInputError) as ei:
            check_written_structures(_inputs(potcar=_potcar("Se", "Mg", "Sc")), tree)
        (msg,) = _problems(ei)
        assert "Mg Sc Se do not match the POTCAR elements Se Mg Sc (3 folder(s): " \
               "Mg1_base0000, Mg1_base0001, Mg1_base0002)" in msg
        assert "stay in" in str(ei.value) and "nothing was entered" in str(ei.value)

    def test_vasp4_poscar(self, tree):
        p = tree / "Mg1_base0001" / "POSCAR"
        lines = p.read_text().splitlines()
        del lines[5]
        p.write_text("\n".join(lines) + "\n")
        with pytest.raises(DftInputError, match=r"VASP 4 format.*Mg1_base0001\)"):
            check_written_structures(_inputs(), tree)

    def test_magmom_count(self, tree, spinel):
        _write_folder(tree, "Mg1_full", spinel)    # 56 atoms instead of 55
        incar = "ISPIN = 2\nMAGMOM = 7*0.6 16*1 32*0\n"
        with pytest.raises(DftInputError, match=r"MAGMOM has 55 values, but the "
                                                r"structures have 56 atoms.*Mg1_full\)"):
            check_written_structures(_inputs(incar), tree)

    def test_no_folders_is_an_error(self, tmp_path):
        (tmp_path / "empty").mkdir()
        with pytest.raises(DftInputError, match="No structure folder"):
            check_written_structures(_inputs(), tmp_path / "empty")

    def test_many_folders_truncated(self, tmp_path, spinel):
        out = tmp_path / "many"
        for i in range(8):
            _write_folder(out, f"s{i}", spinel)
        with pytest.raises(DftInputError, match=r"8 folder\(s\): s0, s1, s2, s3, s4, "
                                                r"and 3 more"):
            check_written_structures(_inputs(potcar=_potcar("Mg")), out)


# ── Runner integration ────────────────────────────────────────────────────────

def _run_files(tmp_path: Path, potcar: bytes = MGSCSE, incar: str = "ENCUT = 520\n",
               database: bool = False, poscar: Path = POSCAR_PATH,
               extra: str = "", seeds: int = 1) -> tuple[Path, Path]:
    inputs = tmp_path / "inputs"
    inputs.mkdir(parents=True)
    (inputs / "INCAR").write_text(incar)
    (inputs / "POTCAR").write_bytes(potcar)
    (inputs / "KPOINTS").write_text("mesh")
    out = tmp_path / "out"
    db = ""
    if database:
        db = (f"[database]\nenabled = true\ndb_path = {tmp_path / 'ml.db'}\n"
              "set_name = s\nauthor = tester\n")
    inp = tmp_path / "run.inp"
    inp.write_text(textwrap.dedent(f"""\
        [structure]
        poscar_file = {poscar}
        [defect]
        recipe = Mg:1
        [migration]
        target_family = direct
        max_assignments = 1
        path_images = 3
        seeds_per_image = {seeds}
        [output]
        output_dir = {out}
        [dft_setup]
        input_dir = {inputs}
        """) + db + extra)
    return inp, out


class TestRunner:
    def test_failure_before_writing_leaves_no_output(self, tmp_path):
        inp, out = _run_files(tmp_path, potcar=b"This is a dummy file.\n")
        with pytest.raises(DftInputError, match="No TITEL / VRHFIN"):
            migration_runner.run_migration_from_config(str(inp))
        assert not out.exists()

    def test_warning_printed(self, tmp_path, capsys):
        inp, out = _run_files(tmp_path, incar="ENCUT = 520\nISIF = 0\n")
        migration_runner.run_migration_from_config(str(inp))
        assert "WARNING: The INCAR sets ISIF = 0" in capsys.readouterr().out
        assert (out / "INCAR").is_file()

    def test_written_check_stops_before_staging_and_registration(self, tmp_path,
                                                                 monkeypatch):
        pytest.importorskip("h5py")
        inp, out = _run_files(tmp_path, database=True)
        import vacancy_generator.dft_input_check as dic

        # Simulate a written POSCAR that does not fit: the generator itself keeps the
        # order, so break one file right after generation.
        real = dic.check_written_structures

        def corrupt_then_check(inputs, output_dir):
            first = structure_folders(output_dir)[0] / "POSCAR"
            lines = first.read_text().splitlines()
            assert lines[5].split() == ["Mg", "Sc", "Se"]
            lines[5] = "Sc Mg Se"
            first.write_text("\n".join(lines) + "\n")
            return real(inputs, output_dir)

        monkeypatch.setattr(migration_runner, "check_written_structures",
                            corrupt_then_check)
        with pytest.raises(DftInputError, match="do not match the POTCAR") as ei:
            migration_runner.run_migration_from_config(str(inp))
        assert str(out) in str(ei.value)
        folders = structure_folders(out)
        assert folders                                        # kept for inspection
        assert not (out / "INCAR").exists()                   # nothing staged
        assert not any((d / "POTCAR").exists() for d in folders)
        assert not (out / "ml_database.json").exists()        # nothing registered

    def test_main_exit_code(self, tmp_path, monkeypatch, capsys):
        inp, out = _run_files(tmp_path, potcar=b"dummy")
        monkeypatch.setattr(sys, "argv", ["migration_runner", str(inp)])
        with pytest.raises(SystemExit) as ei:
            migration_runner.main()
        assert ei.value.code == 1
        err = capsys.readouterr().err
        assert "ERROR: The DFT inputs failed the check" in err
        assert "Traceback" not in err
        assert not out.exists()

    @pytest.mark.parametrize("database", [False, True])
    @pytest.mark.parametrize("leftover", ["Mg1_old/POSCAR", "Mg1_old/Mg1_old.json",
                                          "KPOINTS", "INCAR"])
    def test_reused_output_dir_refused(self, tmp_path, database, leftover):
        if database:
            pytest.importorskip("h5py")
        inp, out = _run_files(tmp_path, database=database)
        (out / leftover).parent.mkdir(parents=True, exist_ok=True)
        (out / leftover).write_text("old")
        with pytest.raises(FileExistsError, match="Use a fresh output_dir"):
            migration_runner.run_migration_from_config(str(inp))
        assert sorted(p.name for p in out.rglob("*")) == sorted(
            {*Path(leftover).parts})                          # nothing written

    def test_existing_but_unused_output_dir_ok(self, tmp_path):
        inp, out = _run_files(tmp_path, seeds=0)
        (out / "notes").mkdir(parents=True)                   # no POSCAR, no sidecar
        migration_runner.run_migration_from_config(str(inp))
        assert (out / "INCAR").is_file()

    def test_main_clean_error_for_input_loading(self, tmp_path, monkeypatch, capsys):
        inp, _ = _run_files(tmp_path)
        (tmp_path / "inputs" / "KPOINTS").unlink()            # and no KSPACING
        monkeypatch.setattr(sys, "argv", ["migration_runner", str(inp)])
        with pytest.raises(SystemExit) as ei:
            migration_runner.main()
        assert ei.value.code == 1
        err = capsys.readouterr().err
        assert "ERROR:" in err and "KSPACING" in err and "Traceback" not in err

    def test_magmom_counted_on_supercell(self, tmp_path):
        """MAGMOM must fit the supercell minus the vacancy, not the input cell."""
        poscar = tmp_path / "POSCAR"
        Structure(Lattice.cubic(3.0), ["Mg", "Se"],
                  [[0, 0, 0], [0.5, 0.5, 0.5]]).to(fmt="poscar", filename=str(poscar))
        supercell = "[supercell]\nenabled = true\nmin_length = 5.0\nmax_atoms = 20\n"
        potcar = _potcar("Mg_pv", "Se")
        bad, _ = _run_files(tmp_path / "a", potcar=potcar, poscar=poscar, extra=supercell,
                            incar="ISPIN = 2\nMAGMOM = 1*0.6 1*0\n", seeds=0)
        with pytest.raises(DftInputError, match=r"needs 15 values \(Mg 7, Se 8\)"):
            migration_runner.run_migration_from_config(str(bad))
        good, out = _run_files(tmp_path / "b", potcar=potcar, poscar=poscar,
                               extra=supercell, incar="ISPIN = 2\nMAGMOM = 7*0.6 8*0\n",
                               seeds=0)
        migration_runner.run_migration_from_config(str(good))
        folders = structure_folders(out)
        assert folders
        for folder in folders:
            assert sum(poscar_species(folder / "POSCAR")[1]) == 15


class TestKspacing:
    @pytest.mark.parametrize("incar", ["ENCUT = 520 ; KSPACING = 0.3\n",
                                       "kspacing = 0.3\n", "  KSPACING=0.3 # x\n"])
    def test_kspacing_found(self, incar):
        assert "KPOINTS" not in _inputs_no_kpoints(incar).files()

    @pytest.mark.parametrize("incar", ["ENCUT = 520\n", "# KSPACING = 0.3\n",
                                       "ENCUT = 520 ! KSPACING = 0.3\n"])
    def test_no_kspacing_raises(self, incar):
        with pytest.raises(ValueError, match="KSPACING"):
            _inputs_no_kpoints(incar)


def _inputs_no_kpoints(incar: str) -> SinglePointInputs:
    return SinglePointInputs(incar=incar.encode(), potcar=MGSCSE)
