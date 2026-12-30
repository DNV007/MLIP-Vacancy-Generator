# To do: numerical core

Known problems in structure generation, sorted by priority (2026-12-20). 1, 3 (fixed
2026-12-24), 5
(solved with `symmetry_reduction`, 2026-12-24), 6 (fixed 2026-12-23) and 19 (found
2026-12-24, not in the cubic example) affect which structures end up in a dataset. Which ones belong to the MVP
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
   - Found 2026-12-24 with the fix of 3 (the filter now checks unrattled images): with
     `target_family = octahedral` or `all`, one octahedral pocket-path image of the
     example cell comes within 1.32 Å of a Se (allowed 1.458 Å). It is now rejected with
     a warning; before it was written unchecked. One more sign that the pocket points
     need a better method.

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
   `distance_filter_passed=True` without being checked. Before the fix of 6 the
   example had a 7.85 Å direct hop that reached 1.44 Å, which the filter would
   reject. Since that fix (2026-12-23) this hop no longer occurs: the example's 4
   hops per vacancy are tet-oct-tet with a closest approach of 2.41 Å (see 6). The
   risk remains for other structures and paths (curved paths, other systems).
   **Fixed 2026-12-24:** the filter now checks every unrattled path image and every base
   structure (migration mode and the interactive modes), not only rattled copies. A
   failing one gives one warning (atom pair, distance, allowed minimum, "the DFT
   calculation may crash"), is not written (no folder, no database row), is kept as a
   `rejected_<type>` record, and its rattled copies are skipped. The rest of the path
   stays. New `summary.json` counters. The example is unchanged (63 / 72 / 289
   structures, no warning; closest contact 2.34 Å vs. the 1.46 Å Mg-Se limit). Details:
   `README_inputfile.md`, "Distance filter".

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
   Current situation (2026-12-23): the counts above are from before the fix of 6 and
   with all three path families. The example now uses `target_family = direct` only
   and gives 289 structures (1 base + 4 paths x 8 path points x (1 + 8 seeds)). The
   number of duplicates in it has to be recounted when this bug is fixed.
   **Solved with `[migration] symmetry_reduction = true` (2026-12-24):** exact
   duplicates are no longer written. Symmetry-equivalent hops are written once, a
   path is reduced to its fundamental segment [0, t_max] when its symmetry allows it,
   the start image gets no folder when it is verified equal to the base (the base gets
   a note), and the end image is skipped when it is verified equal to the start. The
   example gives 63 structures (1 base + 6 images x (1 + 8 seeds) + 8 rattled copies
   of the start image; the one-sided bump allows no path reduction), 72 with
   `saddle_shift = 0` (t_max = 0.5). **Still present with the option off** (the
   default): then the output is unchanged, 289 structures with the 4 start images
   equal to the base. Duplicates across vacancy combinations are not detected (see
   15). Details:
   `README_inputfile.md`, "Symmetry reduction"; decisions in
   `documentation/database_decisions.md`.

## Medium: wasted calculations, but valid data

6. **`hop_cutoff` fallback is too wide**: `find_migration_candidates` in
   `vacancy_generator/migration.py`. If no atom is within the cutoff, all
   same-species atoms become candidates (up to `max_candidates`), while
   `README_inputfile.md` promises only the nearest. With `hop_cutoff = 4.0` and a
   nearest Mg-Mg distance of 4.81 Å this includes a 7.85 Å hop.
   **Fixed 2026-12-23:** without an atom within the cutoff only the nearest shell is
   used (all atoms within d_min + 0.01 Å, `FALLBACK_SHELL_TOLERANCE_A`), sorted by
   (distance, index) and capped by `max_candidates`. One warning per run;
   `summary.json` counts the cases (`migration_hop_cutoff_fallbacks`) and the
   combinations without any assignment (`migration_combos_without_paths`). The example
   now gives 289 structures instead of 349. Checked for all 8 Mg sites of the 56-atom
   cell: the nearest shell is 4 Mg at 4.807 Å, every path midpoint is an empty 16c
   octahedron (6 Se at 2.87 Å), closest approach 2.41 Å at the shared Se3 face
   (Mg-Se bond 2.55 Å). So all 4 hops per vacancy are tet-oct-tet.

## Later: when moving beyond one vacancy (Mg:1) or to other systems

Not relevant for the example (one vacancy, one shell of equal hops), unless noted.

12. **`max_assignments` picks pairings in backtracking order**:
   `enumerate_migration_assignments` in `vacancy_generator/migration.py`. With a cap,
   all kept paths move the same atom into the first vacancy and only vary the second.
   Choose fairly instead: random with `sampling_seed`, or round-robin over the first
   vacancy's candidates. With `symmetry_reduction` the cap counts only inequivalent
   pairings (2026-12-24), but still in this order.

13. **All sources of an assignment hop at the same time**: with several vacancies, one
   path moves every source atom at once (a concerted multi-atom hop), not separate
   single hops. Decide whether this is wanted.

14. **Optional path check for other systems**: the nearest same-species atom is not
   always on a valid diffusion path. Possible check: the path midpoint is an empty
   site, and the closest approach along the path is not far below the bond length
   (as checked for the spinel in 6). Small cells can also put several periodic images
   of one atom into the nearest shell.

15. **Symmetry reduction: no duplicates across combinations**: `reduce_migration_paths`
   (`vacancy_generator/migration_symmetry.py`) and the checks in `_write_migration_paths`
   (`vacancy_generator/main.py`) work within one vacancy combination. The hop A -> B of
   one combination at t and B -> A of another, inequivalent combination at 1 - t can be
   the same structure (shown in a P4mm test cell). Possible with two or more vacancies
   or inequivalent sites of the removed species; not in the example (Mg:1).

16. **The bump direction and the pocket point are not symmetric**: the saddle bump
   direction and `estimate_interstitial_target_point` are chosen per hop by a
   heuristic, so symmetry-equivalent hops get non-equivalent paths (0.01-0.15 Å apart
   in the example). Worked around with `symmetry_reduction` (2026-12-24): equivalent
   hops' paths are defined as the symmetry image of the representative's path. Without
   the option the heuristic paths are written as before. A symmetric heuristic would
   remove the difference. It also decides whether a path can be reduced: the example's
   one-sided bump (`saddle_shift = 0.15`) breaks the reversal t -> 1 - t, so its path
   is not reduced, while the same path with `saddle_shift = 0` is (t_max = 0.5).

17. **`symmetry_multiplicity` excludes the combination orbit**: it counts equivalent
   hops (hop class size) and the orbit of t under the path's time group within one
   vacancy combination, not the symmetry-equivalent combinations (reduced before) nor
   pairings dropped by `max_assignments`. For
   weighting in training the combination orbit size could be added (a separate field,
   or multiplied in).

18. **Path reduction by translations (multi-hop paths)**: `close_time_group` in
   `vacancy_generator/migration_symmetry.py` supports only maps that send the path ends
   onto the path ends (t -> t, t -> 1 - t), which is all a single hop has. A longer
   path (several hops in a row) can have maps t -> t + b, so that a third of the path
   or less represents the whole path. Such maps raise NotImplementedError now. To do
   when multi-hop paths are built: allow them in `close_time_group` (the rest,
   `fundamental_segment` and `t_orbit_size`, already works on any affine maps) and
   add tests for reduction and for no reduction.

19. **`minimum_image_cartesian_vector` is not a true minimum image in non-orthogonal
   cells**: `vacancy_generator/structure_utils.py` rounds the fractional difference,
   which gives the shortest vector only in orthogonal cells. In a hexagonal (P3_1)
   test cell it gave 3.43 Å instead of 3.04 Å. `minimum_image_cartesian_distance`
   (used by `get_nearby_atom_indices`) rounds the same way. Pre-existing (found
   2026-12-24). Affects `find_migration_candidates` (cutoff and distances),
   `build_migration_image` (the hop vector itself: a path can go to the wrong periodic
   image), `estimate_local_shell_normal`, `estimate_interstitial_target_point`,
   `classify_vacancy_topology` and `make_rattled_copy_near_vacancies`. The cubic
   example is not affected. Fix before using non-orthogonal cells (e.g. search the
   neighbouring cells, or use pymatgen's lattice distance functions).

## Low: label only

7. **No `path_saddle` label for an even `path_images`**: `_write_migration_paths`
   in `vacancy_generator/main.py`. The label needs a path fraction of exactly 0.5,
   which only an odd number of images has. The example input uses 8. A path reduced
   to t_max = 0.5 (`symmetry_reduction`) ends at 0.5, so its last image is labelled
   `path_saddle` for any `path_images`.

## Needed by the database

8. **`image_index` is missing for unrattled path images**: `build_migration_record` in
   `vacancy_generator/io.py`. It is only in the folder name, not in the `.json` file.
   **Fixed 2026-12-23:** `build_migration_record` takes `image_index`; it is in the
   `.json` file, `metadata.csv`/`.json` and the database column `image_index`.

9. **`sampling_seed` is not saved in migration runs**: `vacancy_generator/migration_runner.py`.
   It is only in the `.inp` file, not in any output file.
   **Fixed 2026-12-23:** `sampling_seed` is now read from the `.inp` (default 42 if
   missing, was 12345) and written to every record, `summary.json` and the new database column
   `sampling_seed`; `rattling_seed` is filled for rattled rows. The rattling parameters
   are in `summary.json` too. Details in `documentation/database_decisions.md`.

10. **Defect site numbers**: the generator's `Mg1` means "one Mg removed", not "Mg on
   site 1"; two removed Mg give `Mg2`. To be decided: should `Mg1`/`Mg2` number the
   symmetry-inequivalent sites of a species (this is how the column `defect_site` is
   described now)? Then the numbering has to be added to the generator.

11. **Two vacancies are always labelled `cluster_2`**: `classify_vacancy_topology` in
   `vacancy_generator/structure_ops.py`. Even 13.6 Å apart, because the limit is
   relative to their own distance. A fixed distance would be needed to tell pairs
   from separate vacancies.

## Code cleanups (no bugs)

Simplification review 2026-12-24: see `documentation/code_simplification_2026-12-24.md`.
The duplicated `distance_filter_reason` line is gone (`io._filter_fields`), and the
`reporting.py` record hints are `Sequence[MetadataRecord]` now.

- **Remaining stale type hints**: `vacancy_generator/io.py` `save_metadata_csv(records:
  List[object], ...)` and the return `Tuple[List[dict], dict]` of
  `reporting.build_soap_distance_report` (SOAP rows are still plain dicts, so a
  `Union`/`Sequence` hint would be most accurate).

- **Split the long writer functions** (left out of the 2026-12-24 review, user
  decision): `_write_migration_paths`, `main()` in `main.py` and
  `run_migration_from_config` in `migration_runner.py` are still long, and the writer
  code still lives in `main.py` (`migration_runner` imports the private
  `main._write_migration_paths`). Moving it into its own module is mostly mechanical
  but medium risk, because every output file has to stay byte-identical; do it with
  the same before/after byte comparison.

- **Real SOAP path untested**: `dscribe` does not import in the ASE conda env (its
  Numba needs NumPy <= 2.4, the env has 2.5). `diversity.defect_local_soap_vectors`
  and the SOAP pruning are only tested with a stub descriptor. Now possible: in the
  Python 3.13 venv (`create_venv_py3-13.sh`, numba 0.68) dscribe imports and computes
  SOAP vectors with NumPy 2.5 (checked 2026-12-30).
