# Code simplification (2026-12-24)

A review of all code for duplicated code and for code that can be simpler. The
behaviour stays the same. The user chose which parts to do.

## Safety net

Before and after the change the output was compared byte for byte:
`migration_runner` for 6 input variants and the interactive modes for 8 scripted
runs. All files were identical. The tests pass (695).

## The four areas

### `.inp` parsing (`config.py`)
- Every value is read through `_read`. A wrong value gives
  `ValueError("[section] key must be <type>, got '<value>'.")`. A `%` in a value
  (configparser interpolation) gives a `ValueError` that says to write `%%`; before it
  was a traceback.
- New range checks: `max_candidates >= 1`, `max_assignments >= 1`,
  `seeds_per_image >= 0`. Before, these were accepted; a negative `max_candidates`
  silently dropped candidates.
- The `SlurmSetup` fallbacks come from the dataclass defaults, so they are written
  once. A new field needs a default.

### Generator
- Shared helpers in `main.py`: `_write_record`, `_write_base_structure`,
  `_make_combo_context`, `_ask_rattle_parameters`.
- `reporting.write_run_outputs` writes the run files for `main.py` and
  `migration_runner.py`.
- `migration_symmetry.enumerate_paths` is the one path numbering, with
  `symmetry_reduction` on and off.
- `diversity.defect_local_soap_vectors` builds the SOAP vectors in one place.
- `io.BASE_STRUCTURE_FILE` is defined once in `io.py`. `ml_database/register.py`
  imports it from there, so `ml_database` now depends on the generator's `io` module.
  Keep this in mind for the merge into vasp_pipeline.
- `raw_combo_to_hash` was removed (redundant).

### Database writer (`ml_database/`)
- `db_interface`: `_fetch`, `_status_fields`, `utc_now`; `record_submission` resets
  the result through `_update_result`.
- `register`: `_path_fields`; the consistency checks are split into small functions.
- Helpers in `collect_result`, counters in `submit`.
- The code copied from vasp_pipeline is unchanged (only a header line in `slurm.py`
  was fixed).

### Tests
- `tests/helpers.py` holds the shared constants and helpers (stdlib-only at import),
  `tests/conftest.py` the session fixture `poscar_structure`.
- New `tests/test_config.py` (34 tests). Weak asserts were made exact.
- The fake SLURM tools in `test_ml_submit.py` start with `python -IS` (faster).
- `tests/simulation.py` was rewritten (user decision 2026-12-24). It re-implemented
  the generator loop, so it could pass while the real code was broken, and some of its
  checks held by construction. It now calls the real entry points and checks the
  written files (folders vs. records, sidecars vs. `metadata.json`, CSV vs. JSON,
  POSCAR compositions, seed amplitudes, path and image indices).
- `tests/test_ml_parsing.py` (ported from vasp_pipeline) is parametrized now, so it
  differs more from the original.

## Left as it is, and why

- **Code copied from vasp_pipeline**: it stays close to the original, so that at the
  merge it can be replaced by imports.
- **The two rattling loops** (base seeds and migration seeds): their random-number
  schemes differ. Merging them would change the rattled POSCARs.
- **The `summary.json` skeletons** of `main.py` and `migration_runner.py`: key order
  and names differ, so one shared function would change the files.
- **`bool` -> `int` casts in `db_interface`**: needed for `numpy.bool_` values, which
  SQLite does not take.
- **Splitting `_write_migration_paths`, `main()` and `run_migration_from_config`, and
  moving the writer code out of `main.py`**: excluded by the user (medium risk, mostly
  mechanical). Open item in `todo/numerical_core.md`.
