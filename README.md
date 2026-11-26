# Smite

Smite is a Python toolkit for quasiclassical trajectory calculations for quantum-state resovled molecular collisions and unimolecular dynamics. It supports constant-energy NVE trajectories, thermalized NVT trajectories, analytical and machine-learned potential energy surfaces, ab initio molecular dynamics where the forces are evaluated by external quantum chemistry backends, and nonadiabatic dynamics on coupled electronic states. Alongside trajectories it provides geometry optimization, transition-state and IRC following, coordinate scans, and vibrational and thermochemical analysis.

The public import surface is kept intentionally simple:

```python
from smite import Molecule, Fragment, Collision, Photoionization
```

## Main Capabilities

- Quantum-state resolved molecular collision and unimolecular trajectory simulations.
- NVE dynamics and NVT dynamics through thermostats such as Nose-Hoover and GLE colored-noise thermostat support.
- Analytical and machine-learned PES calculations through `peslib/` and the PES interface.
- Ab initio MD force and energy calls through interfaces such as XTB, ORCA, Psi4, PySCF, SCINE Sparrow, Molpro, and PES-backed calculations.
- Nonadiabatic dynamics by fewest-switches surface hopping on coupled electronic states.
- Time-depedent X-ray and electron scattering form factors (and their spectrum) from trajectories
- Photoionization initial conditions for PEPICO-style experiments.
- Initial condition sampling for translational, rotational, vibrational, thermal, and normal-mode based setups.
- Rigid-fragment propagation with SHAKE/RATTLE constraints and reversible rigid-body drift.
- Geometry optimization, transition-state searches, IRC following, minimum-energy crossing points, and relaxed one- and two-dimensional coordinate scans.
- Vibrational frequency analysis and thermochemistry, including Grimme quasi-RRHO entropies.
- Analysis helpers with short-time FFT for vibrational spectra, time-resolved spectra, energy partitioning, and scattering form factors.
- Independent parallel trajectory scheduling, restartable runs, and a `smite-gui` graphical input builder (under development).

## Nonadiabatic dynamics (surface hopping)

Trajectories can propagate on more than one electronic state using Tully's
fewest-switches surface hopping, with Baeck-An nonadiabatic couplings obtained
from the adiabatic energy gap. Pass `q_integrator="fssh"` to `run_trajectory`
together with one `qcinput` per electronic state, lowest state first:

The quantum step runs after the classical step and the thermostat and acts on
the momenta only. With the default `q_integrator=None` the propagation is
identical to an ordinary single-surface trajectory.

## Potential energy surface library

`peslib/` holds ready-to-use surfaces, selected with `{"qchem": "PES",
"pes_name": ...}` or by pointing `pes_path` at any directory:

| Directory | System | Notes |
| --- | --- | --- |
| `ArH2+` | Ar + H2(+) | |
| `Cl+CH4` | Cl + CH4 | analytic Hessian |
| `F+H2` | F + H2 | |
| `HO2_1Deltag` | HO2, O2(1-Delta-g) channel | Fortran, build with `make` |
| `HO2_3Sigma_negative` | HO2, O2(3-Sigma-minus) channel | Fortran, build with `make` |
| `OH+CH4` | OH + CH4 | analytic Hessian |
| `H2O+Kr+` | H2O + Kr(+), two electronic states | machine-learned, needs the `mlpes` extra |
| `Korny` | Elements, charges and multiplicities in the fitted checkpoint | analytic forces, analytic Hessian for supported Korny-H checkpoints |

Install Korny in the Python environment running Smite with
`python -m pip install -e /path/to/Korny`. Set `qchem="PES"`, `pes_name="Korny"`
and `korny_model` to an absolute Korny checkpoint path. Pass integer `charge`
and `multiplicity` (2S+1) to select the electronic surface. The original DES
checkpoint supports singlets. State-dependent models list supported combinations
in `ForceField.supported_states`. Energies use the dataset's isolated-atom reference.
`korny_dispersion` accepts `off` (default), `ts`, or `d3` (PBE0-D3(BJ) with ATM).
For TS, set `korny_volumes` to the separate checkpoint named in `volumes.json`.
The TS forces include the coordinate response of the predicted volumes.
For Korny-H, use `korny_level="high"` or `"wb97xd3"`. The default is `"high"`.
Supported Korny-H checkpoints provide analytic Hessians through the same PES interface.
Run `python /path/to/Smite/examples/example_korny_water.py /path/to/model.npz`
in a working directory to scan a bond, optimize, compute normal modes, and run NVE dynamics.

Each directory provides a `pes_interface.py` defining a `PESCalculator`
constructed as `PESCalculator(pes_dir, config)`, where `config` is the `qcinput`
dictionary. It must define `energy(q, atoms)` and either `force(q, atoms)` or
`gradient(q, atoms)`. An optional `hessian(q, atoms)` is used when present and
otherwise obtained by central differences. Coordinates are flat Cartesian arrays
in bohr and energies are in Hartree.

The `H2O+Kr+` surfaces are machine-learned Gaussian-process models, one
TorchScript file per electronic state, and are what the surface-hopping example
above runs on. Their interface also exposes `variance(q, atoms)`, the GP
variance, which grows sharply once a trajectory leaves the training region and
is worth monitoring on long runs.

## Installation

### Without quantum chemistry backends

From the repository root, install Smite with only its NumPy and SciPy
dependencies:

```bash
pip install -e .
```

This does not install any quantum chemistry backend. To also install plotting
tools and the graphical input builder without quantum chemistry backends, use:

```bash
pip install -e ".[analysis,gui]"
```

The `all` extra includes PySCF, so use one of the commands above when you want
an installation without quantum chemistry backends. Sparrow is installed
separately by users who need it.

### Optional extras

| Extra | Pulls in | Needed for |
| --- | --- | --- |
| `analysis` | matplotlib | plots produced by the analysis and scan helpers |
| `pyscf` | pyscf | the PySCF force backend |
| `sparrow` | scine-sparrow | the `Sparrow_Py` force backend; requires a compatible Sparrow build (see below) |
| `gui` | PySide6 | the `smite-gui` input builder |
| `mlpes` | torch, scikit-learn | the machine-learned surfaces in `peslib/H2O+Kr+` |
| `dev` | build, pytest | running the test suite and building distributions |
| `all` | matplotlib, pyscf, PySide6 | combined analysis, PySCF, and GUI extras; excludes `sparrow` and `mlpes` |

```bash
pip install -e ".[analysis]"
pip install -e ".[mlpes]"
pip install -e ".[all]"
```

### Installing Sparrow separately

`all` excludes Sparrow. Users who want to use Sparrow are responsible for
installing a backend compatible with their Python version and operating system.
For the `Sparrow_Py` backend, explicitly request the Python package:

```bash
python -m pip install -e ".[sparrow]"
```

For Smite with the prebuilt `scine-sparrow` 5.2.0 package, use **CPython
3.10, 3.11, or 3.12 on Linux x86-64** (glibc 2.28 or newer), as listed in the
[Sparrow PyPI wheels](https://pypi.org/project/scine-sparrow/5.2.0/#files).
Python 3.13 and 3.14 do not have compatible wheels for this release. If using
a virtual environment, create it with a supported interpreter, for example
`python3.12 -m venv .venv-sparrow`, then activate it before installing.
This Python version restriction concerns `Sparrow_Py`; `Sparrow_bin` uses a
separately installed executable rather than the Python bindings.

This requires a compatible `scine-sparrow` distribution. For supported platforms,
source builds, or the separately installed executable used by `Sparrow_bin`, see
the [SCINE installation documentation](https://scine.ethz.ch/download/sparrow).
The `all` extra does not install external quantum chemistry executables.

### Why `mlpes` is not in `all`

`all` deliberately leaves out `mlpes`. PyTorch is a large download, on the order
of a few hundred megabytes, and nothing outside `peslib/H2O+Kr+` uses it: the
whole classical quasiclassical-trajectory side of Smite, every ab initio
backend, the analytic Fortran surfaces, the optimizers, and the thermochemistry
all run without it. Folding it into `all` would impose that cost on everyone who
just wants ordinary QCT runs, so PyTorch is always requested explicitly:

```bash
pip install -e ".[all,mlpes]"
```

Nothing imports PyTorch at module load, so a Smite installed without `mlpes`
behaves normally; only constructing the `H2O+Kr+` calculator raises, and the
tests covering it skip themselves. There is no GPU requirement either -- the
models are small and a CPU-only build is enough:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
```

`scikit-learn` comes along with `mlpes` because `qchem_interfaces/gp_models.py`
imports it; the `peslib/H2O+Kr+` interface itself needs only PyTorch and NumPy.

The graphical input builder is installed as a console script:

```bash
smite-gui
```

The package name is `smite`.

```bash
python -c "import smite; print(smite.__file__)"
python -c "from smite import Molecule, Fragment, Collision; print(Molecule, Fragment, Collision)"
```

## External Programs

Some force backends require separately installed quantum chemistry programs. Smite does not bundle these executables.

Typical `qchem` dictionaries specify the backend, executable path, method settings, charge, multiplicity, scratch directory, and optional wavefunction output behavior:

```python
qcinput = {
    "qchem": "XTB",
    "path": "/path/to/xtb",
    "charge": 0,
    "multiplicity": 1,
    "scratch_dir": "scratch/my_run",
    "wfu": False,
}
```

For ORCA, Psi4, and other electronic-structure codes, method and basis settings depend on the selected method. Composite methods may not need a separate basis entry.

## Examples

Example input scripts are kept in `src/` as `test*.py` files. They are included in source distributions and installed under the distribution data examples directory.

Examples include collision tests, unimolecular dynamics tests, PES-backed runs, XTB/Psi4/PySCF runs, and thermostat tests such as the Nose-Hoover tert-butyl hydroperoxide example.

Run examples from the `src/` directory unless an example says otherwise:

```bash
cd src
python test_tButylOOH_NoseHoover_unimol.py
```

## Time-resolved vibrational spectra

Run a trajectory with `spectrum=True` to retain coordinates and physical
velocities at every integration step. The short-time spectrum follows the
energy-normalized method of Zhang, Xu, and Truhlar (J. Phys. Chem. A 2022,
126, 3006-3014): translation and rotation are projected out at every frame,
velocities are mass weighted, and integration over a frequency interval gives
its short-time-averaged vibrational kinetic energy.

```python
result = molecule.short_time_vibrational_spectrum(
    dt=0.5,                         # fs
    atom_indices=(0, 1),            # optional molecular subsystem
    window_fs=200.0,
    hop_fs=10.0,
    window="boxcar",                # paper-compatible default
    frequency_bands={
        "low": (0.0, 1000.0),
        "stretch": (1000.0, 2500.0),
    },
    max_frequency_cm1=4000.0,
    output_prefix="trajectory_STFT",
)
```

The analysis writes a compressed numerical archive, text tables, a
time-frequency heatmap, and frequency-band energy curves. Band boundaries use
fractional FFT bins. Each band reports its integrated energy, a parabolically
refined peak, spectral centroid, RMS width, and a narrow/expanded energy
sensitivity envelope. The envelope shifts both boundaries by half the physical
window resolution by default.

For reactive trajectories, analyze all candidate bonds and the full system in
one call while tracking fragment identity with hysteretic formation/breaking
distances:

```python
channels = collision.short_time_vibrational_channels(
    dt=0.5,
    channels={
        "O_O": (0, 1),
        "H_O1": (2, 0),
        "H_O2": (2, 1),
        "HOO_all": (0, 1, 2),
    },
    dynamic_bonds={
        "O_O": (0, 1, 1.80, 2.00),   # indices, form A, break A
        "H_O1": (2, 0, 1.35, 1.55),
        "H_O2": (2, 1, 1.35, 1.55),
    },
    channel_frequency_bands={...},
    window_fs=200.0,
    hop_fs=10.0,
)
```

Supplying `potential_energy_hartree` plus its reference zero (or an
`internal_energy_hartree` history) also produces the bound-mode virial
diagnostic `2<T_vib>/<E_internal>` and its plot. It should approach one for a
stationary bound subsystem, not during close reactive interaction where a
fragment energy partition is ambiguous.

Shorter windows improve time localization while longer windows improve true
frequency resolution. The Rayleigh resolution is approximately
`33356 / window_fs` cm-1; increasing `nfft` only makes the plotted frequency
grid finer and does not improve that physical resolution.

## Rigid-fragment propagation

Fragments constructed with `rigid=True` automatically retain all of their
reference intramolecular distances during dynamics.  Constrained
velocity-Verlet/leapfrog uses SHAKE for the position drift and, by default,
RATTLE for the final momentum projection:

```python
rigid_diatom = Fragment.Diatom_Init(
    "H2",
    ["H", "H"],
    req=0.741,
    rigid=True,
)

rigid_diatom.run_trajectory(
    integrator="verlet",
    constraint_algorithm="rattle",
    constraint_tolerance=1.0e-10,
    constraint_velocity_tolerance=1.0e-10,
    constraint_max_iterations=200,
    # ... normal trajectory arguments ...
)
```

Set `constraint_algorithm="shake"` for position-only SHAKE on regular distance
constraint groups. RATTLE is recommended whenever momenta, temperatures, or
thermostats matter. Rigid-body split groups always retain tangent momenta after
force kicks; Andersen updates project rigid momenta for either setting.
Rigid groups belonging to separate collision partners remain independent.

Rigid constraints currently support the `verlet` and `leapfrog` integrators.
Other integrators fail explicitly instead of silently allowing the fragment to
deform. Linear and planar groups with a singular distance-constraint Jacobian,
and groups with more than 32 atoms, use rigid-body Hamiltonian splitting.
The free nonlinear rotation is split symmetrically about the principal axes;
linear rotation is exact. This preserves shape and free angular momentum,
is reversible, and has second-order time accuracy with bounded energy error
for stable timesteps. The method follows
[Dullweber, Leimkuhler and McLachlan (1997)](https://doi.org/10.1063/1.474310).
Large groups retain an O(N) diagnostic constraint set. Mass-weighted fitting is
used to project the starting geometry, rather than to approximate free drift.

## Geometry optimization, transition states, IRC, and scans

`molecule.optimize_geometry(...)` relaxes the current structure in place. The
`optimizer` package drives the same `qcinput` backends for standalone work:

- `optimize_geometry` minimum searches, in internal coordinates by default or
  in Cartesians with `coordinates="cartesian"`, with trust-radius control,
  optional Hessian recalculation, and an optional closing frequency analysis.
- `optimize_transition_state` first-order saddle point searches.
- `follow_irc` intrinsic reaction coordinate following from a transition state
  in mass-weighted coordinates, writing the path and energy profile and
  optionally relaxing and comparing both endpoints.
- `optimize_spin_crossing` minimum-energy crossing points between two spin
  multiplicities.
- `scan_bond`, `scan_angle`, `scan_dihedral`, `scan_coordinate`,
  `scan_coordinate_2d`, `scan_normal_mode`, and `scan_xyz_file` for relaxed and
  rigid scans, including two-dimensional grids and displacement along a normal
  mode.

## Reaction mechanism discovery

Use `smite-react` or `python -m optimizer.reaction_neb` with the same
`qcinput` used for Smite geometry optimization. A reactant by itself starts a
single-ended string search. Supplying a product enables climbing-image NEB.
Ordered intermediate XYZ files can anchor successive segments. Optional
conformer sampling expands each well before path searches.

```bash
smite-react R.xyz --qcinput qc.json --product P.xyz --launches 0 --no-conformers
smite-react R.xyz --qcinput qc.json --product P.xyz --intermediate I.xyz --launches 0 --curvature-polish
```

JSON records the verified network, directional barriers and trial outcomes.
The companion XYZ contains the wells and transition-state geometries.
See the [reaction discovery guide](REACTION_EXPLORATION.md) for input formats,
conformer budgets and Korny-H examples.

## Vibrational analysis and thermochemistry

`frequency_analysis(...)` builds or reads a Hessian, projects out translation
and rotation in the Eckart frame, reports harmonic frequencies, and can write
per-mode normal-mode animations. `thermochemistry_analysis(...)` turns those
frequencies into partition functions and thermodynamic quantities, using either
rigid-rotor harmonic-oscillator vibrational entropies or Grimme's quasi-RRHO
treatment controlled by a frequency cutoff, with configurable symmetry and
chirality numbers.

## X-ray scattering form factors

Time-resolved rotationally averaged scattering from a saved trajectory, in the
independent atom model of Eq. 25 of Moreno-Carrascosa et al.,
*J. Chem. Theory Comput.* **2019**, 15, 2836:

```python
molecule.run_trajectory(..., spectrum=True)          # required: saves the geometries
molecule.get_scattering_form_factors(dt, qmin=0.0, qmax=8.0, nq=600, dpi=600)
```

This writes `<fname>_time_dependent_scattering_form_factors.dat` with columns
`time_fs q_A^-1 elastic inelastic total`, and a three-panel time-versus-q map as
a PNG. `spectrum=True` only saves geometries for an NVE run; with a thermostat
no history is kept and the call raises.

### Fourier transforms

With `fourier=True`, the default, two further transforms are written, each as a
`.dat` and a `.png`:

| Output | Transform | Shows |
| --- | --- | --- |
| `<fname>_scattering_power_spectrum.*` | along **time** | `P(omega, q)`: which vibrational frequencies modulate the scattering at each q. Columns `frequency_cm^-1 q_A^-1 elastic inelastic total`. |
| `<fname>_scattering_pair_distribution.*` | sine transform along **q** | `dPDF(r, t)`: interatomic distances and how they evolve. Columns `time_fs r_A elastic inelastic total`. |

Both transforms are applied to the elastic, inelastic and total channels and
laid out like the direct output: three columns in one `.dat`, three stacked
panels in one `.png`.

Expect the signal to sit in the elastic panel. In the independent atom model the
inelastic term is `sum_i S_i(q)`, a function of the atom list and of q with no
geometry dependence. It is large in the raw intensity -- on formaldehyde, 72% of
the total at `q = 8` A^-1 and 81% at `q = 12` A^-1 -- but constant in time.
Since both transforms subtract the static part, the inelastic panel comes out at
rounding-error level and the total panel reproduces the elastic one. All three
are written so that this is visible in the data rather than taken on trust.

Both transform the **difference** signal, not the raw intensity: the static
scattering is orders of magnitude larger than its modulation and would otherwise
bury the dynamics. `temporal_reference="mean"` removes the time average, which
is what a power spectrum wants; `pdf_reference="first"` subtracts the first
frame, the experimental `dI = I(t) - I(t<0)` convention. Both default to the
**elastic** term, since the inelastic part is a smooth single-atom background
with no interatomic interference.

The frequency axis uses the same `frequency_axis_cm1` as
`molecule.vibrational_spectrum`, so the two are directly comparable. The pair
distribution integrates the modified intensity `q dI(q) / sum_i f_i(q)^2` with a
Gaussian damping that defaults to `ln(10)/qmax^2`, suppressing the ripple from
truncating the integral at `qmax`. Real-space resolution is about `pi/qmax`, so
`qmax=12` A^-1 resolves features roughly 0.26 A apart.

### Short-time spectrum

A single power spectrum assumes the dynamics are stationary over the whole
trajectory. That holds for a vibrating molecule and fails for a reactive one,
where modes appear, shift and vanish. The short-time transform slides a window
along the trajectory instead, giving `P(t, omega)`:

```
<fname>_scattering_short_time_spectrum.dat   # time_fs  frequency_cm^-1  elastic inelastic total
<fname>_scattering_short_time_spectrum.png   # 3 panels, time versus frequency
```

Produced by default (`short_time=True`), controlled with
`short_time_window_fs`, `short_time_hop_fs` and `short_time_q_range`. The window
sets the frequency resolution, roughly `33000 / window_fs` in cm^-1, against the
time resolution it costs. Unset, it takes a quarter of the trajectory capped at
200 fs, with a hop of a quarter window. A trajectory too short to hold a window
simply skips this output rather than failing.

The spectrogram is integrated over q, since resolving time, frequency and q at
once no longer fits the two-axis file layout. `short_time_q_range=(qmin, qmax)`
restricts that integration, which is how a particular distance range is
isolated.

### Re-analysing a finished run

A saved run can be re-transformed with different window settings without
repeating the trajectory:

```python
from analysis.scattering import reanalyze_scattering_short_time

reanalyze_scattering_short_time(
    "ch2o_time_dependent_scattering_form_factors.dat",
    window_fs=150.0, hop_fs=25.0, q_range=(2.0, 8.0), label="_2to8",
)
```

This reads the `.dat` back, applies the transform and writes a new `.dat` and
`.png`. `label` keeps several analyses of the same run side by side.

The underlying pieces are in `analysis.scattering_fourier` and are not specific
to scattering: `short_time_power_spectrum(time_fs, signal, window_fs=..., hop_fs=...)`
takes any evenly sampled `(n_frames, n_channels)` array, and
`read_time_dependent_scattering(path)` returns the saved file as arrays.

Relevant options: `temporal_reference`, `temporal_window`, `pdf_reference`,
`rmin`, `rmax`, `nr`, `pdf_damping`, `short_time`, `short_time_window_fs`,
`short_time_hop_fs`, `short_time_q_range`. Set `fourier=False` to write only the
time-dependent output. The transforms are also usable directly from
`analysis.scattering_fourier` (`temporal_power_spectrum`,
`pair_distribution_function`, `short_time_power_spectrum`,
`modified_scattering`).

Atomic data is read offline from the ESRF DABAX tables shipped in
`src/analysis/data/`: elastic Cromer-Mann coefficients from `f0_InterTables.dat`
and Hubbell inelastic scattering functions from `isf_Hubbell.dat`. Two modules
expose it:

| Module | Coverage |
| --- | --- |
| `analysis.xray_scattering_tables` | all 98 elements present in both source tables; used by `get_scattering_form_factors` |
| `analysis.xray_scattering_tables_hcno` | H, C, N, O only, coefficients hardcoded in the file |

The two agree exactly where they overlap. The lower-level entry points are
`independent_atom_model_scattering(elements, coordinates_angstrom, q)` and the
`XrayScattering` class (`f0`, `isf`, `iam`, `elements`, `ions`).

### Charged fragments

113 ionic species are tabulated and may be used wherever an element symbol is
accepted:

```python
iam = independent_atom_model_scattering(["O2-", "H", "H"], coordinates, q)
```

Spelling is flexible -- `O1-`, `O2-`, `O-2`, `Fe2+`, `Fe+2` and their lowercase
forms all resolve to the same entry, which matters because the source file
itself is inconsistent (it spells two entries `Fe+2` and `Ru+4`). List what is
available with `supported_ions()`.

**The inelastic term for an ion is approximate.** `isf_Hubbell.dat` tabulates
neutral atoms only, so an ion's incoherent scattering function falls back to its
neutral parent: the elastic term is exact for the ion, the inelastic term is
not. The library warns once per ionic species, and
`isf_is_approximated(species)` reports it programmatically.


## Parallel Trajectory Runs

Use `base_seed` to reproduce an ensemble independently of worker scheduling.
An ensemble-level `sampling_seed` is accepted as an alias when `base_seed` is
absent; `base_seed` takes precedence when both are supplied. The runner derives
one seed per trajectory and does not forward a shared seed into each sampler.
Explicit GLE seeds are also derived per trajectory. Seeded results differ from
older versions that reused the same seed for both collision fragments.

Parallel execution is handled by `parallel.trajectory_runner`; the single-trajectory APIs remain unchanged. The runner starts up to `nparallel_jobs` independent trajectories at once, and when one trajectory finishes it immediately starts the next pending trajectory until `total_trajectories` is reached.

```python
from parallel.trajectory_runner import run_parallel_collisions

results = run_parallel_collisions(
    collision_template=reaction,
    total_trajectories=100,
    nparallel_jobs=8,
    nproc_per_job=4,
    run_name="acetone_OH",
    integrator="leapfrog",
    timestep=0.7,
    maxstep=10000,
    iprint=1,
    pairs_to_stop=pairs_to_test,
)
```

Each trajectory gets an isolated output directory such as `acetone_OH/traj_000003/`, with its own trajectory, backup, initial-condition, suppressed-output, and `status.json` files. Temporary quantum chemistry files go separately under `scratch/acetone_OH/traj_000003/` by default. PES trajectories are forced to one core by default; external quantum chemistry backends receive `qchem["nproc"] = nproc_per_job` and `qchem["scratch_dir"]` for that trajectory-specific scratch directory.

During parallel runs, per-trajectory sampling/initial-condition text is written to files named like `initial_conditions_for_traj_000003.dat`. The usual trajectory propagation lines are not printed directly by workers; the parent runner displays only the currently active trajectories in a compact progress table with step, time in fs, energy drift, temperature, and center-of-mass distance when available.

Progress display is controlled with `progress_mode`. Use `progress_mode="table"` for a live table that overwrites the same terminal lines, `progress_mode="log"` for compact line updates in redirected output, `progress_mode="none"` to silence it, or keep the default `progress_mode="auto"` to choose table mode only when stdout is an interactive terminal.

Generated scratch directories, output files, compiled PES binaries, build products, and the `papers/` reference directory are intentionally excluded from package distributions. PES source/interface files are kept in source distributions so they can be rebuilt locally when needed.

## Development Checks
Run the test suite from the repository root:

```bash
python -m pytest
```

Tests that need an optional dependency skip themselves: the `H2O+Kr+` surfaces
are skipped without PyTorch or without the model weights, and the Fortran
surfaces are skipped without `gfortran`.

Basic syntax check:

```bash
cd src
python -m py_compile smite.py core/*.py dynamics/*.py parallel/*.py analysis/*.py qchem_interfaces/*.py integrators/*.py thermostats/*.py fssh/*.py photoionization/*.py optimizer/*.py normalmode/*.py
```

Build a source and wheel distribution from the repository root:

```bash
python -m build
```

Install locally in editable mode while developing:

```bash
pip install -e .
```
