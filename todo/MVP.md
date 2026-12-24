# MVP: scope of the current work

Decided 2026-12-22. This file says what the standalone module has to do now. Everything
else is a future bug fix, implementation or improvement and stays in the other to-do
files until the MVP is done.

## Scope

**The standalone module works for our example input.** Nothing more for now: other
materials, other defects and other path types come afterwards.

Example input:

| | |
|---|---|
| Input file | `generate_migration_images.inp` |
| Structure | `input_files/POSCAR`: MgSc2Se4 spinel (Fd-3m), 56 atoms, Mg on the tetrahedral 8a sites |
| Defect | one Mg vacancy (`recipe = Mg:1`), no supercell |
| Paths | `target_family = direct` only: 8a -> 16c -> 8a, the tet-oct-tet path (see `numerical_core.md` 1) |
| Images | `path_images = 8`, `seeds_per_image = 8` rattled copies |
| DFT | single points from `[dft_setup]` (INCAR, POTCAR, optional KPOINTS); job script generated at submission from `[slurm]` |
| Database | standalone SQLite with the two ML tables (`[database]`) |

**Done means:** one generator run of the example input gives only physically sensible,
non-duplicate structures in POTCAR order, every structure is submitted once, and every
finished job's result is in the database, checked at least once on a real calculation.

## Design rule: later integration into vasp_pipeline

The database stays standalone for now. Later, another module will be built from this
code and integrated into the convergence + relaxation + ML pipeline of
`../convergence_calcs/vasp_workflow_refactor` (vasp_pipeline). Keep that in mind for
every decision and design:

- Follow vasp_pipeline's patterns: all SQL in `db_interface.py`, typed dataclasses, one
  transaction per write, status values of `dft_calculations`, collect right after VASP.
- Reuse its code by copying it with an origin header, not by importing it (see
  `documentation/database_decisions.md`); at the integration the copies become imports.
- Keep the input side swappable: a database loader returns the same `SinglePointInputs`
  object that `file_input_package` returns now.
- Schema changes to the ML tables go into `standalone_database/` now and into
  `phd_database`'s schema at the integration.

## What is left for the MVP (proposal 2026-12-22, status 2026-12-24)

Next (2026-12-24): the first real test on JUSTUS 2 (last open item below). Bugs 3 and 5
are done.

From `numerical_core.md`, because the example input is affected:

- [x] 2. Atoms in POTCAR order: checked, not sorted (part of the DFT-input check below)
- [x] 3. Unrattled path images skip the distance filter (fixed 2026-12-24): every
  unrattled image and base is checked; a failing one gives a warning ("the DFT
  calculation may crash"), is not written and its rattled copies are skipped. The
  example gives no warning (closest contact 2.34 Å, Mg-Se limit 1.46 Å)
- [x] 6. `hop_cutoff` fallback (fixed 2026-12-23): without an atom within `hop_cutoff`
  only the nearest shell is used, with a warning. The example now has 4 tet-oct-tet hops
  per vacancy (4 Mg at 4.807 Å); the 7.85 Å hop that came to 1.44 Å of another atom is
  gone
- [x] 5. Exact duplicates (solved 2026-12-24 with `[migration] symmetry_reduction = true`,
  which the example input sets; redesigned the same day): symmetry-equivalent hops are
  written once, a path is reduced only as far as its symmetry allows (a general check,
  no fixed half), the start image is noted on the base instead of written again, and
  the end image is skipped when it is verified equal to the start. The structure checks
  (tolerance 0.1 Å) only verify. The example gives 63 structures instead of 289 (1 base
  + 6 images x (1 + 8 seeds) + 8 rattled copies of the start image; the one-sided bump
  allows no path reduction; 72 with `saddle_shift = 0`). With the option off the
  duplicates are still written (289 structures, 4 start images equal to the base)
- [x] 4. Stale KPOINTS: a run with [dft_setup] or [database] now refuses an output folder
  that already holds structure folders or staged files
- [x] 8. `image_index` missing for unrattled path images (fixed 2026-12-23)
- [x] 9. `sampling_seed` not saved (fixed 2026-12-23: read from the .inp, default 42; written to
  every record, summary.json and the new column `sampling_seed`; `rattling_seed` filled)

New (2026-12-22, adapted from vasp_pipeline's `core/precheck.py`):

- [x] Check of the DFT inputs before anything is written (done 2026-12-22,
  `vacancy_generator/dft_input_check.py`; also rejects duplicate INCAR tags, ICHARG other
  than 0/2, wrong LDAU array lengths) (replaces a plain check for 2):
  POTCAR element order = species blocks of the input structure and of every written
  POSCAR (check only, no reordering; a mismatch is a problem of the inputs, fixed
  outside this module); MAGMOM count = atoms of the vacancy cells (an INCAR from the
  full cell has one value too many, which silently shifts the moments with ISPIN = 2);
  no NELECT; fresh start (no ISTART / ICHARG that read WAVECAR / CHGCAR); single-point
  tags (NSW = 0, IBRION = -1). Any problem: no calculation is started

From `TODO.txt`:

- [x] Submitting jobs (built 2026-12-22, `python -m vacancy_generator.ml_database.submit
  <run.inp>`; adapted from vasp_pipeline's `single_point/run_single_point.py`; tested on
  a fake cluster, not yet on the real one). Individual jobs, no job arrays (decided
  2026-12-23 from the JUSTUS 2 limits: no per-user MaxSubmit/MaxJobs in the QOS,
  MaxJobCount 60000, MaxArraySize 1001; reasons in `documentation/database_decisions.md`).
  `--max-jobs N` keeps at most N jobs of the set in the queue. Still to check: the
  association limits (`sacctmgr show assoc where user=$USER
  format=account,user,maxsubmit,maxjobs,grptres`)
- [x] Whole-pipeline simulation on a fake cluster (2026-12-23,
  `tests/pipeline_simulation.py`): real POTCAR/INCAR/KPOINTS from `example_files/4x4x4`,
  generation -> DB -> submit rounds -> fake VASP -> collect_result; all checks pass
  (63 structures by default with `symmetry_reduction`, ~4 min, mostly the submit rounds;
  289 with `--full`, the option off; 65 / 289 before the symmetry reduction, 79 / 349
  before the fix of 6). No bugs found.
- [ ] First real test: INCAR from `example_files/4x4x4` with `ICHARG = 2` (ICHARG = 1 is
  rejected: the folders have no CHGCAR), `[slurm]` for JUSTUS 2, `submit --max-jobs 1`,
  row checked in the database. Check there: that `module` works inside the batch job
  (not testable locally), the wall time (rattled cells lose the symmetry: ~36 instead of
  10 irreducible k-points, estimated ~50 min on 48 cores vs. 27 min on 24 cores for the
  perfect cell), NCORE/KPAR for 48 cores. Then the whole example run: 63 single points,
  ~63 x 50 min = ~53 h of job time on 48 cores each.
  Before the whole run decide: LORBIT = 11 / NEDOS = 3000 / EMIN / EMAX write ~67 MB per
  single point (vasprun.xml 35 MB, DOSCAR 20 MB, PROCAR 12 MB), ~4.2 GB for 63 (~19.4 GB
  for 289 without the symmetry reduction); not
  needed for training data. ISIF = 3 is harmless with NSW = 0 (ISIF = 2 cleaner).

Already done: structure generation, folder per structure, file input, schema, database
writer (`register`, `collect_result`), environment scripts, DFT-input check, job
submission, whole-pipeline simulation, symmetry reduction of migration paths, distance
filter on unrattled images and bases.

## Not part of the MVP

Stays in the to-do files for later:

- Curved paths (tetrahedral/octahedral) and their pocket heuristic (`numerical_core.md` 1)
- `path_saddle` label for an even number of images (7), defect site numbers (10),
  vacancy clusters (11), code cleanups: not relevant for one Mg vacancy
- Database: set-level totals, extend-or-new dataset, schema version, lock retries,
  moving the output tree, keeping or removing `dft_extraction` (`database.md`)
- Training side: E0s, train/validation/test split, which energy to train on
- Supercells, other defects, interstitials, MD snapshots, other materials
- The interactive generator (`python -m vacancy_generator`)
