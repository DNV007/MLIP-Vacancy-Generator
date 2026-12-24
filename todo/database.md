_comments are in italic_
# To do: database

Open points from the review of `ml_training_sets` and `ml_training_configuration`
(2026-12-18). Everything decided has moved to `documentation/database_decisions.md`;
the standalone tables are in `standalone_database/`. The numbered points keep their
original numbers, so some numbers are missing.

## Built (2026-12-21, submission 2026-12-22)

The database writer and the submit command are in `vacancy_generator/ml_database/`,
decisions in `documentation/database_decisions.md` ("Writing the database", "Submitting
the calculations"). `running` is set by the submit command from squeue. Tested on a fake
cluster (`tests/pipeline_simulation.py`), not yet run on a real job.

## To build

- Update the set row after the jobs: status, completed_at, convergence_rate, the averages,
  computational_cost_seconds. Nothing does this yet (in collect, or a summary command?)
- Rattling column: applied_rattling is meant as a standard deviation, the generator uses
  a maximum displacement. Change the column or what it stores. Stored empty until then
- rattling_seed: format for the seeded/mlip modes (they don't use a list of numbers).
  Migration runs fill it since 2026-12-23 (numerical_core.md, 9)
- Train/validation/test split: split stays empty for now, needs a rule later (see 1.4 in
  `next_steps.txt` and point 13 below)
- Schema version (`PRAGMA user_version`) like vasp_pipeline; at the latest at the merge
- Many jobs finishing at once: each write waits up to 60 s for the lock (as in
  vasp_pipeline), then collect marks the row failed and logs the re-collect command.
  If that happens in practice: retry with backoff, or submit in batches. Decide together
  with vasp_pipeline, which has the same limit
- Output tree can't be moved after registration (calculation_dir is absolute). If needed:
  look rows up by set id from ml_database.json + folder name and update the path
- If writing ml_database.json fails after the database commit, collect can't find the
  database; rerun collect with --db-path
- `dft_extraction` (pymatgen, CSV/JSON) does the same job as `collect_result` now. Keep
  it, or remove it?
  The folder walk (structure subfolders with a `.json` sidecar) is duplicated in
  `dft_extraction/runner.py` and `ml_database/register.py`; merge it into one helper
  if `dft_extraction` stays, drop it with the module otherwise.
- For the merge: `phd_database` has the old ML tables. Our standalone changes go into
  its `init.sql`, with a new schema version and `upgrade_database.py`. The copied files
  (header "Copied from vasp_pipeline") are then replaced by imports
- Main schema at the merge: the new columns `slurm_job_id`, `submitted_at` (2026-12-22),
  `sampling_seed` (2026-12-23) and `symmetry_multiplicity` (2026-12-24)
- `symmetry_multiplicity` (2026-12-24, generator option `symmetry_reduction`): filled
  from the `.json` file, NULL without the option and for base structures (hop class size
  x size of the t-orbit). Databases without the column are outdated. `path_t_max` is not
  a column (`path_fraction` holds the actual t). The note on a base that is also the
  start image of the paths goes into the existing `notes` column. Not used yet;
  how training weights by it is open. It excludes the vacancy-combination orbit
  (numerical_core.md, 17)
- To report upstream to vasp_pipeline (found while copying, 2026-12-22): `_int` /
  `_expand_array` raise OverflowError for "inf" or "1e400"; the TITEL regex misses labels
  like `H1.25` (VRHFIN covers it); duplicate INCAR tags are not detected (the parser
  keeps the last one); a logical tag with text after the value reads as false

Open decision:
- Does a new generator run with the same parameters extend the existing dataset or create a new one? Until decided: always a new one.
  - Extend: one larger dataset, no need to combine sets later. But path numbers may clash (they are only unique per run), exact duplicates have to be skipped across runs, and a split that was already used would change. With the same sampling_seed the run only repeats the existing structures
  - New: each dataset stays reproducible and unchanged. But datasets have to be combined for training (see point 14), and duplicates between them have to be found then

The generator also has to deliver some values it doesn't write yet, see "Needed by the
database" in `numerical_core.md`.

## To check with the first real data

### 12. HDF5 layout of the structures
Built with the suggested layout (lattice, species, fractional coordinates), marked as
provisional. Can still change as long as no real data is stored.

### 11. Stress units and sign
Built in the ASE convention (see decisions). _At the units we have to look more in depth later on._
Stress of cells with vacuum (slabs) is not bulk stress; don't train on it.

## To discuss before training

### 2. Kind of structure
Nothing says whether a row is a plain vacancy, a rattled copy or a path image
(`record_type` in the generator).

_Let's discuss this; how would mace use that? I guess this would be more towards metadata, maybe structural data._

Answer: MACE reads a label `config_type` for each structure. It can give each type its
own weight in the loss, e.g. path images count more than rattled copies, and it
reports the errors per type. It is not a model input. Because it only
affects training and evaluation, I would put it under metadata.

### 8. Isolated-atom energies (E0s)
Nothing stores them. The fine-tune needs one value per element, or a decision on how
they are estimated. This blocks training, but not the data acquisition.

_For that we have to go into deeper discussion, maybe we'll do a whole database for that separately. The main functionals would be PBE, PBEsol and r2scan we would like to work with._

### 10. Which energy to train on
All three are stored. TOTEN is the one that matches the forces.

_we may discuss if it would work to use only the tetrahedron with blöchl corrections for the energy or if that may be less stable when looking at semiconductors, metals and so on._

Also open: which energy `avg_energy_per_atom_eV` in `ml_training_sets` uses.

Note (2026-12-21): ASE's default energy from a VASP run is E(sigma->0), TOTEN only with
`force_consistent=True`. The example OUTCAR uses Methfessel-Paxton smearing (ISMEAR = 1,
SIGMA = 0.2), where TOTEN and E(sigma->0) differ by 0.8 meV per cell there.

### 13. Grouping for the split
Rattled copies of the same image are near-duplicates. If they land in both training
and test, the test error looks better than it is. The split has to group by defect and
path; the columns for that now exist.

_We may want to discuss that too and find a solution together._

## Later

### 14. Datasets built from sub-datasets
Defect-free bulk structures are probably needed for MD. The idea is to combine
several defect and pristine datasets into one; how is still open. Until then each
training set holds one kind.

_The dataset may also be a combination of multiple defect and pristine datasets. That's something we can take care of after we have the database. So a dataset may be constructed from multiple sub-datasets._

### 16. MD snapshots at finite temperature
E.g. from active learning.

_That's a todo for later too._

### 17. Benchmarking: diffusion coefficients and model versions
_What is the model version?_

Answer: which trained model a result came from. Every fine-tune gives a new MACE model
file, and a diffusion coefficient only means something if you know which model (and
which training set) produced it. Decided: not part of these two tables.

## Original notes on the deliverables

Moved unchanged from `TODO.txt`.

```text
3. Database schema:
What has to be stored in addition to relaxation data for specific single point of structure?
Structural Data:
	Structure (should already be partly done: How can the defect structure be categorised/identified? -> overview table for defect category/density and so on)
Data to learn:
	Energy
	Forces
	Pressure?
Current references are Configuration, Material, Setup; Would relaxation be the better reference instead of Setup? Suggestion: Additional key to relaxation calculation but optional. The relaxation should be found by querying the original structure in the relaxation table and setup id. Once the relaxation is done with a specific setup the structure shouldn't change anymore. There may be an edge case where the structure changes slightly if the relaxation is redone. We are aware of that and will skip that case for now as the structure at the time of the entry will be saved in the table additionally.

4. Database interface for input
The ML tables should be somewhat of a standalone package in the sense that I may extract the code in future and only adapt the database slightly (no references to no ML tables, structure can be provided as input). The requirement is that with small code changes the input changes from database to relaxation, INCAR, POTCAR provided by files from the user without breaking the workflow (change of the interface from db to files). We'll call the package in which the input is provided via INCAR, POTCAR, POSCAR file_input_package.

5. Database interface for output
```
