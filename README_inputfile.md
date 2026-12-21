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
   diffusion candidates).
2. Enumerates up to `max_assignments` distinct source→vacancy pairings.
3. Interpolates `path_images` structures along each path (direct linear, or
   curved through a tetrahedral / octahedral interstitial pocket).
4. Optionally writes `seeds_per_image` rattled copies of every image for
   training-set diversity.

Output files land in a directory named after the POSCAR file and defect
recipe (e.g. `POSCAR_Mg1_migration_dataset/`) unless `output_dir` is set
explicitly.  These files are always written into it:

| File | Contents |
|---|---|
| `metadata.csv` | one row per written structure |
| `metadata.json` | same data in JSON |
| `summary.json` | run parameters and structure counts, incl. the absolute paths of the input structure (`poscar_file_abs`) and of the DFT input folder (`dft_input_dir`, `null` without `[dft_setup]`) |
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
| `hop_cutoff` | `4.0` | Maximum source-to-vacancy distance (Å). Only same-species atoms within this radius are considered as diffusion candidates. If no atoms pass the cutoff it is ignored and the nearest atom is used instead. |
| `max_candidates` | `6` | Number of nearest same-species candidates to keep per vacancy. |
| `max_assignments` | `5` | Maximum number of distinct source→vacancy pairings to generate per vacancy combination. |
| `path_images` | `5` | Number of images along each path, including start (fraction = 0) and end (fraction = 1). Must be ≥ 2. |
| `saddle_shift` | `0.15` | Amplitude (Å) of the perpendicular bump applied at the midpoint of each path to mimic the transition-state arc. Set to `0` for a perfectly straight or unperturbed Bézier path. |
| `both_saddle_sides` | `false` | If `true`, each path is written twice — once with the saddle bump pointing in the `+` direction and once in the `−` direction. Doubles the number of output structures. |
| `sampling_seed` | `12345` | Integer seed for the random-number generator used during rattling. Fix this value to reproduce the same dataset exactly. |

#### How the diffusing atom is chosen

The atom that hops into the vacancy must be the **same species** as the
removed atom and must lie within `hop_cutoff` of the vacancy site.  Among
those candidates the `max_candidates` nearest ones are retained and
combined into up to `max_assignments` injective source→vacancy pairings.
Each pairing becomes an independent migration path.

#### Path endpoint

The path always starts at the source atom's equilibrium site and ends at
the **exact lattice position of the removed atom** (the vacancy site in the
parent structure).

#### Rattling

| Key | Default | Description |
|---|---|---|
| `seeds_per_image` | `0` | Number of randomly rattled copies to generate for every path image. Set to `0` to disable rattling entirely. |
| `rattle_all` | `true` | `true` = displace every atom in the structure (recommended for MLIP training); `false` = displace only atoms within `perturb_radius` of the vacancy. |
| `perturb_radius` | `4.0` | Used only when `rattle_all = false`. Atoms further than this from any vacancy site are left undisplaced. |
| `min_rattle` | `0.02` | Smallest maximum displacement (Å) in the rattling sweep. |
| `max_rattle` | `0.08` | Largest maximum displacement (Å) in the rattling sweep. The `seeds_per_image` copies are distributed linearly between `min_rattle` and `max_rattle`. |
| `distance_scale` | `0.55` | Scale factor applied to the sum of covalent radii when checking the minimum interatomic distance. A rattled structure is rejected if any pair falls below `distance_scale × (r1 + r2)`. |
| `distance_floor` | `0.80` | Absolute minimum interatomic distance (Å) regardless of species. Rattled structures with any pair closer than this are also rejected. |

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
| `POTCAR` | yes | Must match the species order of the generated POSCARs. |
| `single_point.job` | yes | Job script that starts VASP in the current folder. |
| `KPOINTS` | only without `KSPACING` | May be left out if the INCAR sets `KSPACING`. |

The names must match exactly; other files in the folder are ignored. The parent
structure is still set by `poscar_file` under `[structure]`.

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
├── INCAR, POTCAR, KPOINTS, single_point.job
└── <structure>/
    ├── POSCAR
    ├── <structure>.json
    └── INCAR, POTCAR, KPOINTS, single_point.job   -> ../
```

To start a calculation, submit `single_point.job` from inside its structure
folder. Missing files abort the run before any structure is written.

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

**Writing the results.** Each job writes its own result right after VASP. The
`single_point.job` in `[dft_setup] input_dir` must contain these two lines,
the first one directly after the VASP call:

```bash
VASP_EXIT=$?   # directly after the VASP call
python -m vacancy_generator.ml_database.collect_result --vasp-exit $VASP_EXIT
```

The repo root must be on `PYTHONPATH` in the job (e.g.
`export PYTHONPATH=/path/to/MLIP-Vacancy-Generator:$PYTHONPATH`), and the Python
environment needs `pymatgen`, `numpy` and `h5py`. `python_dependencies/` has scripts that create such an
environment (conda or venv). The command runs in the
structure folder, finds the database through `../ml_database.json` and stores
the three energies, forces, stress, convergence, largest force, the compressed
OUTCAR and the cost. It exits with 1 if it cannot write (e.g. no OUTCAR, folder
not registered) and with 2 if the calculation failed (VASP exit not 0, SCF not
converged, energies or forces missing, POSCAR changed since registration), so
dependent jobs with `afterok` do not start. If the runner finds no
`collect_result` in `single_point.job` while `[database]` is enabled, it prints a
warning.

Every collect replaces the stored result as a whole, so a result can be
collected again at any time, e.g. after the job's collect failed because the
database was locked too long:

```bash
python -m vacancy_generator.ml_database.collect_result --vasp-exit 0 --calc-dir <structure folder>
```

(`--vasp-exit 0` only states that VASP itself ended normally; the result is still
`failed` if the OUTCAR shows no converged SCF.)

---

## Output file naming

Every structure gets its own folder; the folder name is the structure name, and the
folder holds `POSCAR`, `<name>.json` (its metadata) and the linked DFT inputs
(`.extxyz` only with `write_extxyz = true`). Names follow this pattern:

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
