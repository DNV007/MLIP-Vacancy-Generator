# Migration image generator — input file guide

This guide covers the config-file-driven migration runner
(`vacancy_generator.migration_runner`).  It generates interpolated atomic
migration paths for MLIP training datasets without any interactive prompts.

## Quick start

```bash
# from the repo root
python -m vacancy_generator.migration_runner generate_migration_images.inp
```

Copy `generate_migration_images.inp`, edit the values for your system, and
re-run the same command.  Every parameter has a sensible default so you only
need to set the ones that matter for your calculation.

---

## What the runner produces

For each symmetry-unique vacancy combination the runner:

1. Finds same-species atoms within `hop_cutoff` of the vacancy (the
   diffusion candidates). If there are none, only the nearest shell is used
   and a warning is printed (see `hop_cutoff` below).
2. Enumerates up to `max_assignments` distinct source→vacancy pairings.
3. Interpolates `path_images` structures along each path (direct linear, or
   curved through a tetrahedral / octahedral interstitial pocket).
4. Optionally writes `seeds_per_image` rattled copies of every image for
   training-set diversity.
5. With `symmetry_reduction = true`, writes only one of each set of
   symmetry-equivalent paths, each only on the part of the path that symmetry
   does not repeat (see [Symmetry reduction](#symmetry-reduction)).

Output files land in a directory named after the POSCAR file and defect
recipe (e.g. `POSCAR_Mg1_migration_dataset/`) unless `output_dir` is set
explicitly.  These files are always written into it:

| File | Contents |
|---|---|
| `metadata.csv` | one row per structure; structures rejected by the distance filter are included with `record_type` `rejected_<type>` and no file (see [Distance filter](#distance-filter)) |
| `metadata.json` | same data in JSON |
| `summary.json` | run parameters and structure counts, incl. the absolute paths of the input structure (`poscar_file_abs`) and of the DFT input folder (`dft_input_dir`, `null` without `[dft_setup]`), `sampling_seed`, the rattling parameters (`perturb_radius_A`, `min_rattle_A`, `max_rattle_A`, `distance_filter_scale`, `distance_filter_floor_A`), `migration_hop_cutoff_fallbacks` (vacancies for which `hop_cutoff` caught no atom and the nearest shell was used, counted once per vacancy and combination) and `migration_combos_without_paths` (vacancy combinations without a distinct candidate atom per vacancy; no paths are written for them); the counters of the symmetry reduction (see [Symmetry reduction](#symmetry-reduction)) |
| `report.json` | aggregated statistics |
| `base_structure.vasp` | the defect-free cell the structures were generated from (the supercell if one was built); all atom indices in the metadata refer to it |

With `[database]` enabled, `ml_database.json` is written as well (see below).

---

## Input file format

The file uses a standard INI format.  Lines beginning with `#` or `;` are
comments and are ignored.

```ini
[section]
key = value   # inline comments are also supported
```

A `%` in a value must be written as `%%` (INI interpolation); a single `%` stops the
run with an error that says so. A value of the wrong type stops the run with
`[section] key must be <type>, got '<value>'.`

---

## Section reference

### `[structure]`

Specifies the input crystal structure.

| Key | Default | Description |
|---|---|---|
| `poscar_file` | `POSCAR` | Path to the POSCAR or CONTCAR file. Relative to the working directory. |
| `symprec` | `1e-3` | Symmetry tolerance passed to spglib (Å). Increase slightly for structures with numerical noise. |
| `match_tol` | `1e-4` | Fractional-coordinate tolerance for site matching when building symmetry maps. |

---

### `[supercell]`

Controls automatic supercell construction.  Disabled by default; enable it
when the primitive cell is too small for meaningful training data.

| Key | Default | Description |
|---|---|---|
| `enabled` | `false` | Set to `true` to build a supercell before generating defects. |
| `min_length` | `10.0` | Each lattice vector of the supercell will be at least this long (Å). |
| `max_atoms` | `400` | Hard cap on supercell size. The smallest valid scaling that satisfies `min_length` without exceeding this limit is chosen. |

---

### `[defect]`

Defines which atoms are removed to create the vacancy.

| Key | Default | Description |
|---|---|---|
| `recipe` | **required** | Comma-separated `species:count` pairs, e.g. `Mg:1` or `Mg:1, Se:2`. Symmetry-unique combinations of the specified atoms are removed one at a time. |

---

### `[migration]`

Controls the migration path geometry and rattling.

#### Path geometry

| Key | Default | Description |
|---|---|---|
| `target_family` | `all` | Path shape family. `direct` = straight line from source to vacancy; `tetrahedral` / `octahedral` = curved path through the nearest interstitial pocket; `all` = generate all three. |
| `hop_cutoff` | `4.0` | Maximum source-to-vacancy distance (Å). Only same-species atoms within this radius are considered as diffusion candidates. If no atom lies within it, only the nearest shell is used: all same-species atoms at most 0.01 Å farther than the nearest one (`FALLBACK_SHELL_TOLERANCE_A` in `migration.py`), still capped by `max_candidates`. Farther shells are never used. The run then prints one warning and counts these cases in `summary.json` (`migration_hop_cutoff_fallbacks`). Set `hop_cutoff` above the nearest-neighbour distance to avoid it. |
| `max_candidates` | `6` | Number of nearest same-species candidates to keep per vacancy. Must be ≥ 1. |
| `max_assignments` | `5` | Maximum number of distinct source→vacancy pairings to generate per vacancy combination. With `symmetry_reduction = true` it counts symmetry-inequivalent pairings only (the merged hop classes, see [Symmetry reduction](#symmetry-reduction)). Must be ≥ 1. |
| `path_images` | `5` | Number of images along each path, including start (fraction = 0) and end (fraction = 1). Must be ≥ 2. |
| `saddle_shift` | `0.15` | Amplitude (Å) of the perpendicular bump applied at the midpoint of each path to mimic the transition-state arc. Set to `0` for a perfectly straight or unperturbed Bézier path. |
| `both_saddle_sides` | `false` | If `true`, each path is written twice — once with the saddle bump pointing in the `+` direction and once in the `−` direction. Doubles the number of output structures. |
| `symmetry_reduction` | `false` | `true` = write only one of each set of symmetry-equivalent paths, each reduced to its smallest segment that symmetry maps onto the whole path (see [Symmetry reduction](#symmetry-reduction)). `false` = every enumerated path and image, as before. |
| `symmetry_tolerance_A` | `0.1` | Only with `symmetry_reduction = true`. Largest per-site distance (Å) at which two unrattled structures count as the same in the structure checks. These checks only verify the reduction (they never merge single images). Must be a finite number > 0. Keep it below half the step between neighbouring images (the run warns otherwise). |
| `sampling_seed` | `42` | Integer seed for the random-number generator used during rattling, `0 <= sampling_seed < 2**63` (it is stored in a SQLite INTEGER column). If the key or the `[migration]` section is missing, 42 is used. A non-integer or out-of-range value stops the run with an error. It is written to every structure's `.json` file, to `metadata.csv`/`.json` and to `summary.json`. With the same seed and parameters the run gives the same dataset. |

#### How the diffusing atom is chosen

The atom that hops into the vacancy must be the **same species** as the
removed atom and must lie within `hop_cutoff` of the vacancy site (or, if
none does, in the nearest shell, see `hop_cutoff`).  The other vacancies of
the combination are never candidates.  Among those candidates the
`max_candidates` nearest ones are retained (ties sorted by atom index) and
combined into up to `max_assignments` injective source→vacancy pairings.
Each pairing becomes an independent migration path.  If no injective
pairing exists (e.g. two vacancies whose only candidate is the same atom),
the combination gets no paths, a warning is printed and it is counted in
`summary.json` (`migration_combos_without_paths`).

#### Symmetry reduction

Off by default (`symmetry_reduction = false`): the structure files, folders and
rattled copies are then the same as without the option (the metadata and
`summary.json` only gain the new keys). With `true` the paths are planned
before anything is written, and structure checks verify the plan while writing.
Nothing is merged or dropped image by image.

**1. Equivalent hops.** The hops of a vacancy combination are grouped into
classes under the symmetry operations that keep the vacancy set (by atom
indices). Two classes are also merged when an operation maps one hop's path
reversed onto the other (e.g. a screw axis or glide plane). Only the first hop
of each class is written. The paths of the other hops are defined as the
symmetry image of that path, including the saddle bump and the pocket point.
They are not built on their own, because the bump direction is chosen per hop
and does not follow the symmetry. `max_assignments` is applied to the merged
classes, so it counts inequivalent pairings only. All pairings are enumerated
for it; more than 10,000 stop the run with an error before any structure folder
is written (`MAX_ENUMERATED_ASSIGNMENTS` in `migration.py`). A whole path is
dropped only if it maps completely onto a kept path (forward or reversed).

**2. Reduction within a path.** This is a general symmetry check, not a fixed
half. Every operation that maps the hop onto itself with vacancy and source
swapped maps the path parameter t onto 1 − t, if it also maps the path curve
(bump and pocket point included) onto itself. These verified maps form a group.
The run computes the smallest segment [0, t_max] whose images under the group
cover the whole path, and spreads the `path_images` points over [0, t_max]. If
there is not enough symmetry, t_max = 1 and the path is not reduced. Examples:
a one-sided bump (`saddle_shift > 0`, one side), inequivalent start and end
sites, or an environment that breaks the reversal. For a single hop only the
reversal is possible (the path ends must map onto the path ends), so t_max is 1
or 0.5. Shifts t → t + b (multi-hop paths, where a third or less of the path
could be enough) are not built yet; such a map stops the run with an error.

**3. Structure checks (verification only).** They compare unrattled structures
with `symmetry_tolerance_A`, the largest per-site distance (default 0.1 Å).
- A reduced path must map onto the rest: for every operation of the group and
  every written image t, the operation image of image t must match the built
  image at g(t), site by site. If not, the whole path is written (t_max = 1) and
  counted in `migration_path_reductions_unverified`.
- The start image (fraction 0) is the vacancy structure itself. When it matches
  the base structure, it gets no folder of its own. The base record then gets a
  note (`notes`, e.g. "also the start image (fraction 0) of migration path(s)
  direct:1 of this combination; no separate folder"). Its rattled copies are
  written for every kept path. Without base structures
  (`write_base_structures = false`) the start image is written once per
  combination, with a note listing its paths.
- The end image (fraction 1, only on unreduced paths) and its rattled copies
  are skipped only when the check confirms that it equals the start image up
  to symmetry. Otherwise they are written.

The start/end comparison uses pymatgen `StructureMatcher` (up to symmetry, atom
order and a translation) with `stol = tolerance / (V/N)^(1/3)`; for tolerances
of at least 0.02 Å an equal `structure_hash` counts as a match at once. The run
warns if the tolerance is more than half the smallest step of the moving atom
between neighbouring images (`migration_min_adjacent_image_shift_A`; example:
0.687 Å).

**`symmetry_multiplicity`.** Every path structure carries the number of
equivalent structures it stands for: the size of its hop class (only enumerated
hops count) times the size of the orbit of its t under the group (1 at a fixed
point such as the midpoint). Rattled copies carry their image's value. The
rattled copies of the start image carry class size × orbit size of t = 0, plus
the class size again if the end image was skipped. It is `null` without the
option and for base structures. It is written to the `.json` file,
`metadata.csv`/`.json` and the database column `symmetry_multiplicity`, e.g. for
weighting in training. It does not count the symmetry-equivalent vacancy
combinations (they are reduced before, as always) nor pairings dropped by
`max_assignments`. `path_t_max` (metadata and `summary.json` only) is the end of
the written segment; the database holds the actual t in `path_fraction`.

Path numbers stay those of a run without the option, so the written paths can
have gaps (e.g. only `path0001`). Image numbers run from 0 to `path_images` − 1
within the written segment.

**Example** (`generate_migration_images.inp`: `input_files/POSCAR` spinel,
`Mg:1`, `direct`, 4 hops at 4.807 Å, `path_images = 8`, `seeds_per_image = 8`):

- `saddle_shift = 0.15` (as in the `.inp`): 63 structures = 1 base + 6 images ×
  (1 + 8 seeds) + 8 rattled copies of the start image. The 4 hops form one
  class. The one-sided bump breaks the reversal, so the path is not reduced
  (t_max = 1). The start image is noted on the base; the end image equals the
  start image and is skipped with its seeds. The images have
  `symmetry_multiplicity` 4, the start copies 8.
- `saddle_shift = 0`: 72 structures = 1 base + 7 images × (1 + 8 seeds) + 8.
  The reversal holds, t_max = 0.5, the images lie at t = k/14. Multiplicity 8,
  4 at the saddle point (t = 0.5).
- `symmetry_reduction = false`: 289.

Known limits (`todo/numerical_core.md`): duplicates across vacancy combinations
are not found (e.g. the hop A→B of one combination at t and B→A of another at
1 − t; possible with two or more vacancies or inequivalent sites, not in the
example).

`summary.json` keys (without the option the counters are 0, the tolerance and the shift `null` and `migration_path_t_max` empty; the two assignment counts are kept in both cases):

| Key | Meaning |
|---|---|
| `migration_symmetry_reduction` | the option (`true` / `false`) |
| `migration_symmetry_tolerance_A` | the tolerance used (`null` without the option) |
| `migration_assignments_enumerated` | source→vacancy pairings found (all of them with the option, else up to `max_assignments`) |
| `migration_assignments_kept` | pairings written per combination, summed (with the option: inequivalent ones, after `max_assignments`) |
| `migration_symmetry_paths_removed` | paths not written because they map onto a kept path |
| `migration_paths_reduced` | kept paths written only on a segment (t_max < 1), verified |
| `migration_path_reductions_unverified` | reductions the structure check did not confirm; written as full paths |
| `migration_path_t_max` | t_max of every kept path (list) |
| `migration_start_images_noted` | start images without a folder of their own, noted on the base (or on the one written start image) |
| `migration_end_images_removed` | end images skipped as equal to the start image |
| `migration_end_images_kept` | end images of unreduced paths that were written |
| `migration_seed_structures_skipped_by_symmetry` | rattled copies not written because of the reduction; an upper bound (it also counts copies that `max_assignments` or the distance filter would have removed) |
| `migration_min_adjacent_image_shift_A` | smallest step (Å) of the moving atom between neighbouring images |

#### Path endpoint

The path always starts at the source atom's equilibrium site and ends at
the **exact lattice position of the removed atom** (the vacancy site in the
parent structure).

#### Rattling

| Key | Default | Description |
|---|---|---|
| `seeds_per_image` | `0` | Number of randomly rattled copies to generate for every path image. Set to `0` to disable rattling entirely. Must be ≥ 0. |
| `rattle_all` | `true` | `true` = displace every atom in the structure (recommended for MLIP training); `false` = displace only atoms within `perturb_radius` of the vacancy. |
| `perturb_radius` | `4.0` | Used only when `rattle_all = false`. Atoms further than this from any vacancy site are left undisplaced. |
| `min_rattle` | `0.02` | Smallest maximum displacement (Å) in the rattling sweep. |
| `max_rattle` | `0.08` | Largest maximum displacement (Å) in the rattling sweep. The `seeds_per_image` copies are distributed linearly between `min_rattle` and `max_rattle`. |
| `distance_scale` | `0.55` | Scale factor applied to the sum of covalent radii when checking the minimum interatomic distance. A structure (rattled or not) is rejected if any pair falls below `distance_scale × (r1 + r2)`. See [Distance filter](#distance-filter). |
| `distance_floor` | `0.80` | Absolute minimum interatomic distance (Å) regardless of species. A pair closer than this is always too close. |

#### Distance filter

Every structure is checked before it is written: the rattled copies, the
unrattled path images and the base structure (since 2026-12-24; before, only
the rattled copies were checked). The minimum for a pair of atoms is
`max(distance_floor, distance_scale × (r_A + r_B))` with the covalent radii,
e.g. 1.46 Å for Mg-Se and 1.71 Å for Mg-Sc with the defaults.

- A rejected rattled copy is not written. The other copies stay.
- A rejected unrattled image or base prints one warning: structure name, the
  atom pair (species and 0-based atom indices), the distance and the allowed
  minimum, and that the DFT calculation may crash. It is not written (no
  folder, no database row) and its rattled copies are skipped, since they start
  from the same geometry. The rest of the path stays.
- A rejected base also rejects the start images of its combination (same
  geometry; no further warnings).
- With `write_base_structures = false` and seeds, the unrattled images are not
  written anyway. They are still checked, and the warning says that their
  rattled copies are skipped. A base that is not written is not checked (the
  start image has the same geometry and is).
- Rejected structures stay in `metadata.csv` / `metadata.json` with
  `record_type` `rejected_<type>` (e.g. `rejected_base`, `rejected_path_start`,
  `rejected_path_image`, `rejected_path_image_seed`), `distance_filter_passed`
  `false` and the reason as JSON in `distance_filter_reason`. Written
  structures record the real result.

`summary.json` counters (always present, 0 if nothing is rejected):

| Key | Meaning |
|---|---|
| `base_structures_rejected_by_distance_filter` | base structures not written |
| `migration_path_images_rejected_by_distance_filter` | unrattled path images rejected (also those not written anyway) |
| `migration_seed_structures_skipped_by_distance_filter` | rattled copies skipped because their image was rejected |
| `migration_seed_structures_rejected` | rattled copies rejected themselves |

The example input (`generate_migration_images.inp`) gives no warning: the
closest contacts are 2.34–2.56 Å in the images (2.555 Å in the base), far above
the 1.46 Å Mg-Se limit. With `target_family = octahedral` or `all`, one image of
an octahedral pocket path comes within 1.32 Å of a Se and is rejected
(`todo/numerical_core.md` 1).

---

### `[output]`

| Key | Default | Description |
|---|---|---|
| `output_dir` | *(auto)* | Directory to write all output files. Leave empty to auto-generate from the POSCAR filename and defect recipe (e.g. `POSCAR_Mg1_migration_dataset`). |
| `write_base_structures` | `true` | Write the unperturbed vacancy structure (no atom displaced along the path) as an additional reference POSCAR. |
| `write_extxyz` | `false` | Also write `.extxyz` files alongside each `.vasp` file. Requires ASE and the pymatgen ASE adaptor. |

---

### `[dft_setup]`

Stages the shared inputs for the DFT single-point calculation of every
generated structure. They come from one folder, `input_dir`:

| File in `input_dir` | Required | Description |
|---|---|---|
| `INCAR` | yes | Single-point settings. |
| `POTCAR` | yes | Must match the species order of the input structure (checked, see below). |
| `KPOINTS` | only without `KSPACING` | May be left out if the INCAR sets `KSPACING`. |

The names must match exactly; other files in the folder are ignored. The parent
structure is still set by `poscar_file` under `[structure]`. The job script is not
taken from here: the submit command generates `single_point.job` in every structure
folder (see [Submitting the calculations](#submitting-the-calculations)). A
`single_point.job` left in `input_dir` is ignored with a warning.

| Key | Default | Description |
|---|---|---|
| `enabled` | `true` | Set to `false` to skip staging. `input_dir` is then not needed. |
| `input_dir` | **required** if enabled | Folder with the files above. Relative to the working directory. |

Each file is copied **once** into the output directory and linked into every
structure folder. The links are relative, so the output directory can be moved
or copied to another machine as a whole — but not once it is registered in the
database (`[database]` below), because the database stores each structure folder
as an absolute path:

```
POSCAR_Mg1_migration_dataset/
├── INCAR, POTCAR, KPOINTS
└── <structure>/
    ├── POSCAR
    ├── <structure>.json
    ├── INCAR, POTCAR, KPOINTS   -> ../
    └── single_point.job         (written by the submit command)
```

Missing files abort the run before any structure is written.

**Check of the DFT inputs.** The POTCAR and INCAR are only linked, never changed,
and the generator keeps the atom order of the input structure. So the inputs are
checked, and **a failed check stops the run** with one message listing every
problem (exit code 1); fix the inputs and run again. The check runs twice (the run then exits with code 1, without a traceback, as it
does for missing `[dft_setup]` files and invalid values in the input file):

1. Before anything is written, against the structure the generator starts from
   (after the supercell, if any) and the defect recipe. A failure leaves no
   output directory.
2. After generation, against the `POSCAR` of every structure folder. A failure
   leaves the structures for inspection, but stages no DFT inputs and enters
   nothing in the database.

| Rule | Error if |
|---|---|
| POTCAR order | no `TITEL` / `VRHFIN` headers; the POTCAR elements differ from the species blocks of the structure or of a written `POSCAR` (a `POSCAR` without element symbols, VASP 4 format, is an error too); the recipe removes every atom of an element |
| Duplicates | an INCAR tag is set more than once (also on one line with `;`, case-insensitive): which value VASP uses is not certain |
| `MAGMOM` | only where VASP reads it (`ISPIN = 2`, or `LNONCOLLINEAR` / `LSORBIT` with 3 values per atom): the number of values (`n*value` expanded) differs from the atom count of the **vacancy cells**, i.e. the structure minus the removed atoms. Too many values is an error as well: VASP would ignore the extra values at the end, so every moment after a removed atom would shift by one. An INCAR from the full cell has one value per removed atom too many. The message gives the counts, e.g. `MAGMOM needs 55 values (Mg 7, Sc 16, Se 32), e.g. 7*<Mg> 16*<Sc> 32*<Se>` |
| `NELECT` | set at all (a full-cell `NELECT` is wrong for a vacancy cell; neutral cells need none) |
| Fresh start | `ISTART = 1`, `2` or `3` (every folder starts without `WAVECAR`); `ICHARG` other than `0` or `2` (or unset): `1` and `11` read `CHGCAR`, `4` reads `POT`, `>= 10` is non-self-consistent, so energies and forces are unusable for training |
| Single point | `NSW` set and not `0`; `IBRION` set and not `-1` |
| `LDAU` | `LDAU = .TRUE.` and `LDAUL`, `LDAUU` or `LDAUJ` do not have one value per POTCAR block |
| Values | `ISPIN`, `ICHARG`, `ISTART`, `IBRION`, `NSW`, `ISIF`, `MAGMOM`, `LDAUL`, `LDAUU` or `LDAUJ` do not parse as numbers; `LNONCOLLINEAR`, `LSORBIT` or `LDAU` is not `.TRUE.` / `.FALSE.` (logical tags are read from their first word) |

`ISIF = 0` (no stress) and text after a value only print a warning. A check
after generation that finds no structure folder at all is an error too.

**Use a fresh `output_dir`.** With `[dft_setup]` or `[database]` enabled, the run
stops before writing anything if `output_dir` already holds structure folders (a
subfolder with a `POSCAR` or `<name>.json`) or staged files (`INCAR`, `POTCAR`,
`KPOINTS`). Leftovers would otherwise be staged, checked or
entered in the database with the new run, and an old `KPOINTS` would stay linked
although the new inputs use `KSPACING`. Other files in the folder are allowed.

### `[database]`

Enters the run into the ML tables (`ml_training_sets`, `ml_training_configuration`,
schema in `standalone_database/`) once all structures are written: one training
set for the run, one configuration per structure folder with status `pending`.
One run is always one new training set.

| Key | Default | Description |
|---|---|---|
| `enabled` | `false` | Set to `true` to write to the database. |
| `db_path` | **required** if enabled | SQLite file. Created from `standalone_database/` if it does not exist. Relative to the working directory. Must be on a file system with working locks across nodes (on JUSTUS 2: `$HOME`). |
| `set_name` | **required** if enabled | Name of the training set; must not exist in the database yet. |
| `author` | **required** if enabled | Stored with the training set. |
| `description` | empty | Optional free text. |

A taken `set_name`, or an output directory that is already registered, aborts
the run before anything is written. Use a fresh output directory for every run:
structure folders left over from an earlier run make the registration fail
(nothing is written). After the run the output directory holds
`ml_database.json` with the absolute database path and the `MLTrainingSetId`.

**Do not move the output directory after registration.** Each configuration
stores its folder as an absolute path (`calculation_dir`); the results are found
by it. Move it before registering, if at all.

An existing output directory can also be entered afterwards:

```bash
python -m vacancy_generator.ml_database.register <output_dir> \
    --db-path ml.db --set-name MgSc2Se4_Mg1 --author "Name" [--description "..."]
```

**Writing the results.** Each job writes its own result right after VASP: the job
script generated by the submit command (see
[Submitting the calculations](#submitting-the-calculations)) runs

```bash
python3 -m vacancy_generator.ml_database.collect_result \
    --calc-dir "<structure folder>" --db-path "<db_path>" --vasp-exit $VASP_EXIT
```

with the repo root on `PYTHONPATH` and the venv of `venv_path` activated (it needs
`pymatgen`, `numpy` and `h5py`; `python_dependencies/` has scripts that create such
an environment). It stores the three energies, forces, stress, convergence, largest
force, the compressed OUTCAR and the cost. It exits with 1 if it cannot write (e.g.
no OUTCAR, folder not registered) and with 2 if the calculation failed (VASP exit
not 0, SCF not converged, energies or forces missing, POSCAR changed since
registration). Without `--db-path` it finds the database through
`../ml_database.json`.

Every collect replaces the stored result as a whole, so a result can be
collected again at any time, e.g. after the job's collect failed because the
database was locked too long:

```bash
python -m vacancy_generator.ml_database.collect_result --vasp-exit 0 --calc-dir <structure folder>
```

(`--vasp-exit 0` only states that VASP itself ended normally; the result is still
`failed` if the OUTCAR shows no converged SCF.)


### `[slurm]`

Settings of the single-point jobs. Read only by the submit command (below); the
generator ignores the section. The key names are those of vasp_pipeline's
`pipeline.inp`, so values can be copied over. Unknown keys (e.g. a typo) and values
that span several lines are errors.

| Key | Default | Description |
|---|---|---|
| `vasp_module` | **required** for submitting | Module(s) loaded in the job (`module load <vasp_module>`), e.g. `chem/vasp/6.6.1`. Several space-separated modules are allowed. Checked with `module avail` before submitting. |
| `vasp_command` | `vasp` | Command that starts VASP in the structure folder. On JUSTUS 2 the `vasp` wrapper starts MPI itself; elsewhere e.g. `mpirun vasp_std`. |
| `slurm_nodes` | `1` | `#SBATCH --nodes`. |
| `slurm_ntasks` | `48` | MPI tasks per node (`#SBATCH --ntasks-per-node`); JUSTUS 2 has 48 cores per node. vasp_pipeline runs its single point with `slurm_ntasks_relaxation`; here it has its own key. KPAR / NCORE of the INCAR must fit it. |
| `slurm_time_single_point` | `02:00:00` | Wall time per job (`MM`, `HH:MM:SS`, `D-HH:MM:SS`, ...). |
| `slurm_mem_per_cpu_mb` | `2000` | MB per MPI task (`#SBATCH --mem-per-cpu`). |
| `email` | empty | SLURM mails on END and FAIL of every job; empty = none. |
| `venv_path` | empty | Python venv activated in every job (`~` is expanded). It needs `numpy`, `pymatgen` and `h5py`. Empty = the `python3` found after `module load` (its packages are then not checked). |

---

## Submitting the calculations

Once the generator has written and registered a run (`[dft_setup]` and `[database]`
enabled), submit its single points with the same input file:

```bash
python -m vacancy_generator.ml_database.submit my_run.inp [--max-jobs N] [--rerun-failed] [--dry-run]
```

It finds the training set by `set_name` in `db_path` (`[database]`) and takes the
job settings from `[slurm]`. Run it on the cluster login node, from the folder the
generator ran in (a relative `db_path` is resolved against the working directory).

**One call at a time.** The command holds a lock (`<db_path>.submit.lock`) while it
runs; a second call for the same database stops at once ("another submit is
running", exit code 1). `--dry-run` takes no lock.

**Checks first.** Before anything is submitted it checks that `sbatch` works, that
`vasp_module` is known to `module avail` (only a warning if there is no `module`
command), that `venv_path` holds `bin/activate`, and it runs the job's own setup
(`module purge`, `module load`, venv activation, `PYTHONPATH`) in a login shell and
checks that its `python3` imports `collect_result` (with `numpy`, `pymatgen`,
`h5py`; with an empty `venv_path` this is the module's `python3`). It also checks
that the database is up to date and that every structure folder that may be
submitted still exists with its `POSCAR`, `INCAR` and `POTCAR`, and that a `KPOINTS`
link there is not broken (VASP would silently use its `KSPACING` default). Any
error: nothing is submitted, exit code 1.

**Per structure** (in `config_index` order):

| Status in the database | What happens |
|---|---|
| `completed` | skipped |
| `pending` / `running` with a job that SLURM still has (queued or running) | skipped; `pending` becomes `running` once SLURM reports the job running |
| `pending` / `running` with a job that has ended, and the folder holds a finished `OUTCAR` (VASP's timing block at the end) | the result is collected now (the job ended before its own collect could write it), not submitted again |
| `pending` / `running` with a job that has ended without a finished `OUTCAR` (time limit, node failure, ...) | submitted again; the old result is cleared when the new job is recorded |
| `pending` without job | submitted |
| `failed` / `cancelled` | skipped and counted. With `--rerun-failed`: if its job is still in SLURM, it waits; otherwise it is submitted again. A failed single point is mostly an unconverged SCF that would fail again with the same INCAR, so look at it first |

Each row is read again right before it is handled. A submission writes
`single_point.job` into the structure folder (generated from `[slurm]`; an earlier
one is overwritten), submits it **held** (`sbatch --hold`), then records the SLURM
job id and the submission time (`slurm_job_id`, `submitted_at`) with status
`pending` — for a rerun the old result is cleared in the same database write — and
only then releases the job (`scontrol release`). So a failed `sbatch` (e.g. the job
limit) leaves the row and its old result untouched, and a failed database write
cancels the job again. Jobs are named `vasp_sp_s<set id>_c<configuration id>`: if
a call stopped between `sbatch` and the database write, the next call finds the
queued job by its name (one `squeue -u $USER` per call), records it and releases it
instead of submitting the folder twice. A recorded job that is still held (e.g.
`scontrol release` failed) is released by the next call. The job
loads the module, activates the venv, removes the outputs of an earlier run in the
folder (`OUTCAR`, `WAVECAR`, `vasprun.xml`, ...; the linked inputs stay), runs
`vasp_command` (output in `vasp.log`, SLURM logs `single_point.<job id>.out/.err`)
and then `collect_result` (see `[database]`). Its exit code is VASP's if VASP failed,
otherwise `collect_result`'s.

| Option | Effect |
|---|---|
| `--max-jobs N` | Keep at most `N` jobs **of this training set** queued or running in SLURM (default: no cap). See below. |
| `--rerun-failed` | Also submit `failed` and `cancelled` structures again. |
| `--dry-run` | Run all checks and list what would be done (and show the first job script), without `sbatch` / `scontrol`, without changing the database or the folders. |

**`--max-jobs N`: a cap on the queue, not on one call.** The call first counts the
structures of the set whose job is pending (held jobs too) or running in SLURM — from
its one `squeue` listing, by recorded job id or by job name, so a queued job it
records now and a held job it releases now count as well — and then submits at most
`N` minus that number (nothing if the set already has `N` or more jobs in SLURM).
Reruns count like new submissions. The rest is counted as "left to submit". So
running the same command again later — by hand or from `cron`, e.g. every 30
minutes — tops the queue up to `N` as jobs finish, like the `%N` throttle of a job
array. Without `--max-jobs` everything that needs a submission is submitted.
`--dry-run --max-jobs N` reports the same numbers without submitting. The summary
shows the cap, e.g. `queue cap (--max-jobs) 50: 47 active, 3 free, 3 submitted now`.
The cap is per training set: jobs of other sets or other work are not counted.

Every structure is its own SLURM job (no job arrays): its job id is stored in its
row, and a single structure can be resubmitted or cancelled on its own.

**Job limits on JUSTUS 2** (checked 2026-12-23): the QOS (`normal`) has no per-user
limit (`MaxSubmitPU` / `MaxJobsPU` empty); the cluster-wide `MaxJobCount` is 60000
and `MaxArraySize` 1001. So `--max-jobs` is not needed to stay within a limit there;
use it to keep a share of the queue for other work or to pace a large set. Check
the limits (they can change, and an account / association can have its own):

```bash
sacctmgr show qos format=name,maxsubmitjobsperuser,maxjobsperuser
sacctmgr show assoc where user=$USER format=account,user,maxsubmit,maxjobs,grptres
scontrol show config | grep -iE 'MaxArraySize|MaxJobCount'
```

At the end it prints how many structures are completed, failed, cancelled, running,
queued, collected now, recorded from the queue, submitted now and left to submit,
and with `--max-jobs` the cap line above.
If `sbatch`, `scontrol` or the database fails in the middle, the loop stops and the
summary is still printed: the structures handled so far keep what was written, and
the next call continues with the rest (exit code 1). Exit code 0 otherwise.

---

## Output file naming

Every structure gets its own folder; the folder name is the structure name, and the
folder holds `POSCAR`, `<name>.json` (its metadata) and the linked DFT inputs
(`.extxyz` only with `write_extxyz = true`). The `.json` file also holds the tokens
below as numbers (`combo_index`, `path_index`, `image_index`, `seed_index`) and the
run's `sampling_seed`. Names follow this pattern:

```
{DefectLabel}_base{combo:04d}                                          # unperturbed vacancy structure
{DefectLabel}_base{combo:04d}_{family}_path{path:04d}_{sign}img{image:03d}            # path image
{DefectLabel}_base{combo:04d}_{family}_path{path:04d}_{sign}img{image:03d}_seed{seed:03d}  # rattled copy
```

e.g. `Mg1_base0001_direct_path0001_pimg003_seed002`.

| Token | Meaning |
|---|---|
| `DefectLabel` | what was removed, e.g. `Mg1` = one Mg (a count, not a site number) |
| `combo` | index of the symmetry-unique vacancy combination (from 1) |
| `family` | `direct`, `tetrahedral` or `octahedral` |
| `path` | index of the source→vacancy assignment (from 1, per combination and family) |
| `sign` | `p` or `m`: side to which the path is bent at the saddle point |
| `image` | position along the path (0 = start, `path_images` − 1 = end) |
| `seed` | rattled copy (from 1) |

With `symmetry_reduction = true` the `.json` file also holds
`symmetry_multiplicity` and `path_t_max`, the base `.json` can hold `notes`,
the path numbers of removed paths are missing from the folder names, and the
image numbers count the images of the written segment (on a reduced path
`path_images` − 1 is t_max, not the end).

---

## Example workflow

```ini
[structure]
poscar_file = MgSe_relaxed.vasp

[supercell]
enabled    = true
min_length = 12.0
max_atoms  = 500

[defect]
recipe = Mg:1

[migration]
target_family    = direct
hop_cutoff       = 4.5
max_candidates   = 4
max_assignments  = 3
path_images      = 9
saddle_shift     = 0.10
both_saddle_sides = false
sampling_seed    = 99

seeds_per_image  = 6
rattle_all       = true
min_rattle       = 0.02
max_rattle       = 0.15
distance_scale   = 0.55
distance_floor   = 0.80

[output]
write_base_structures = true
write_extxyz          = false
```

Run:

```bash
python -m vacancy_generator.migration_runner my_run.inp
```
