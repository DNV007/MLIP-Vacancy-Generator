# To do: numerical core

Known problems in structure generation, sorted by priority (2026-12-20). 1, 3, 5
and 6 affect which structures end up in a dataset. Which ones belong to the MVP
(example input only): see `MVP.md`.

## High: fix before the first real batch of calculations

These put wrong structures or wrong settings into the DFT runs.

1. **Curved paths break across periodic boundaries**: `build_migration_image` in
   `vacancy_generator/migration.py`. The tetrahedral/octahedral branch uses the
   vacancy's raw coordinates (`end_cart`, and the target point built from them)
   instead of its periodic image nearest to the source atom. Example: hop 2 -> 1
   in `input_files/POSCAR` (4.81 Å) has a first step of 3.9 Å and a closest
   contact of 0.74 Å. Direct paths are fine. 18 of the 32 directed nearest Mg-Mg
   hops in that cell cross a boundary; the hops into vacancy 0 that were checked
   do not.
   Fix: use `start_cart + delta` as the end point and shift the target point by
   the same lattice vector.

   **Not fixed for now (decided 2026-12-22):** we work only with direct paths until the
   example system (MgSc2Se4) works; `generate_migration_images.inp` uses
   `target_family = direct`. Curved families stay as they are until then.

   Findings (2026-12-22, `input_files/POSCAR`, spinel Fd-3m, Mg on 8a):
   - The direct path already is the tet-oct-tet path: the midpoint of the 4.81 Å hop
     between neighbouring 8a sites has 6 Se at 2.87 Å, i.e. the empty octahedral 16c
     site (8a -> 16c -> 8a, the known Mg path in spinels).
   - The curved families don't go through real pockets either. The pocket point
     (`estimate_interstitial_target_point`) is a heuristic near the destination vacancy
     (0.30 / 0.42 × nearest-neighbour distance), and the middle image sits on it. With
     the boundary fix applied, the tetrahedral one is 0.77 Å from the vacancy with Se at
     1.95 Å, the octahedral one 1.07 Å from the vacancy with Se at 1.75 Å (Mg-Se bond
     2.55 Å). The distance filter doesn't reject them.

   Suggestions for when we move to other systems/pathways:
   - Fix the boundary bug as above (small).
   - Route curved paths through actual empty sites of the structure (unoccupied
     Wyckoff positions or a Voronoi analysis) instead of the heuristic pocket point.
   - Use a curved path only when the straight line comes too close to an atom.

2. **Atoms are not sorted in POTCAR order**: the POTCAR is only linked into the
   calculation folders, never changed, so every POSCAR has to list its elements in the
   order of the POTCAR. Nothing sorts or checks this now: the order of the input
   structure is kept. With another order VASP uses the wrong potential for an element.
   An input with mixed atoms (Mg Se Mg Se) gives a POSCAR with four element blocks.
   To do:
   - Read the element order from the POTCAR and sort the input structure by it once,
     before the supercell and the defects are made. Then all atom indices in the
     metadata, the forces and the POSCAR stay consistent.
   - Stop with an error if the elements in POTCAR and structure differ. This includes
     a recipe that removes all atoms of an element, because the linked POTCAR would
     then contain one element too many.

   **Decided 2026-12-22: check only, no sorting.** The POTCAR comes from the same folder
   as the structure and the generator keeps the atom order, so a mismatch is a problem
   of the inputs, fixed outside this module. Built as part of the DFT-input check
   (`vacancy_generator/dft_input_check.py`, see `MVP.md`). Left for later (not in the
   example):
   - Input with several blocks of one species (Mg Se Mg Se) and a recipe removing it:
     the MAGMOM count is checked, but the block boundaries differ between structures,
     so one shared MAGMOM can put moments on the wrong species in some folders.
   - A recipe that empties one block of such a species is only caught after the
     structures are written (nothing is staged).

3. **Unrattled path images skip the distance filter**: `_write_migration_paths` in
   `vacancy_generator/main.py`. They are recorded with
   `distance_filter_passed=True` without being checked. The 7.85 Å direct hop
   reaches 1.44 Å, which the filter would reject.

4. **Stale KPOINTS when an output folder is reused**: `SinglePointInputs.stage` in
   `vacancy_generator/single_point_inputs.py`. If an earlier run staged a KPOINTS
   file and the new inputs use KSPACING instead, the old KPOINTS stays in place
   and VASP uses it. Until fixed, start with a fresh output folder.
   **Closed for runs with [dft_setup] or [database] (2026-12-22):** the runner refuses an
   output folder that already holds structure folders or staged files. `stage()` itself
   is unchanged, so only a run without those sections could still reuse a folder.

5. **Exact duplicates are written**: `_write_migration_paths` in
   `vacancy_generator/main.py`. The example input gives 1060 structures, 185
   of them redundant: path starts and ends are the same for all three path families,
   and so are their rattled copies, because the path family is not part of the seed.
   This wastes DFT time, and the same structure can land in both training and test.
   Fix: skip a structure if its `structure_hash` was already written in this run.

## Medium: wasted calculations, but valid data

6. **`hop_cutoff` fallback is too wide**: `find_migration_candidates` in
   `vacancy_generator/migration.py`. If no atom is within the cutoff, all
   same-species atoms become candidates (up to `max_candidates`), while
   `README_inputfile.md` promises only the nearest. With `hop_cutoff = 4.0` and a
   nearest Mg-Mg distance of 4.81 Å this includes a 7.85 Å hop.

## Low: label only

7. **No `path_saddle` label for an even `path_images`**: `_write_migration_paths`
   in `vacancy_generator/main.py`. The label needs a path fraction of exactly 0.5,
   which only an odd number of images has. The example input uses 8.

## Needed by the database

8. **`image_index` is missing for unrattled path images**: `build_migration_record` in
   `vacancy_generator/io.py`. It is only in the folder name, not in the `.json` file.

9. **`sampling_seed` is not saved in migration runs**: `vacancy_generator/migration_runner.py`.
   It is only in the `.inp` file, not in any output file.

10. **Defect site numbers**: the generator's `Mg1` means "one Mg removed", not "Mg on
   site 1"; two removed Mg give `Mg2`. To be decided: should `Mg1`/`Mg2` number the
   symmetry-inequivalent sites of a species (this is how the column `defect_site` is
   described now)? Then the numbering has to be added to the generator.

11. **Two vacancies are always labelled `cluster_2`**: `classify_vacancy_topology` in
   `vacancy_generator/structure_ops.py`. Even 13.6 Å apart, because the limit is
   relative to their own distance. A fixed distance would be needed to tell pairs
   from separate vacancies.

## Code cleanups (no bugs)

- **Duplicated reason-serialisation line** — `distance_filter_reason=json.dumps(reason) if reason else ""`
  is repeated in `vacancy_generator/io.py:225` (`build_seed_record`) and
  `vacancy_generator/io.py:293` (`build_migration_seed_record`). Extract to a
  small `_reason_text(reason: Optional[dict]) -> str` helper.

- **Stale `List[dict]` type hints on record consumers** — these annotate their
  `records` params as `List[dict]`/`List[object]` but now receive
  `List[MetadataRecord]` (dicts are still accepted for SOAP rows, so a
  `Union`/`Sequence` hint would be most accurate):
  - `vacancy_generator/reporting.py:17` — `describe_output_summary(records: List[dict])`
  - `vacancy_generator/reporting.py:35` — `build_dataset_report(records: List[dict], ...)`
  - `vacancy_generator/reporting.py:78` — return `Tuple[List[dict], dict]`
  - `vacancy_generator/io.py:124` — `save_metadata_csv(records: List[object], ...)`

  (The two hints directly touched by the `ComboContext` change —
  `_write_structures` and `_write_migration_paths` in `main.py`, previously
  `-> List[dict]` — were fixed inline to `-> List[MetadataRecord]`.)
