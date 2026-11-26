# Reaction-network exploration in Smite

The extension adds two Python modules to Smite. `optimizer.conformer_search` implements torsion and ring sampling based on Beavyr. `optimizer.reaction_neb` connects wells using climbing-image NEB and explores from a single minimum using a terminal-climbing string. Smite provides the chosen potential, its energy derivatives, BFGS minimum optimization and partitioned rational-function optimization (P-RFO) for transition states.

## Installation and example

The modules are part of Smite. Install the checkout with `python -m pip install -e .`
to use the `smite-react` entry point. The module form works with either an installed
checkout or the Smite source directory on `PYTHONPATH`.

```bash
smite-react --demo
python -m pytest src/tests/test_smite_reaction_exploration.py

cd examples/reaction_exploration
smite-react reactant.xyz --qcinput qc.json --conformers-only --out ensemble.json
smite-react reactant.xyz --qcinput qc.json --product product.xyz --launches 0 --out torsion.json
```

The peroxide example uses an analytical four-atom model. The two minima occur at H–O–O–H dihedrals of ±105°. The lower torsional saddle lies at 180° and its model barrier is 0.131844 eV. The analytical example exercises Smite's peslib API and runs without an external electronic-structure executable.

## Running a mechanism search

Supply atom-mapped XYZ files in Å and a JSON file containing the Smite `qcinput` dictionary, including the electronic state when the backend requires it. All structures in a run must use the same atom inventory and order. Paths inside `qcinput` follow Smite's usual resolution rules. Absolute `pes_path` and executable paths work from any run directory.

| Starting information | Command |
|---|---|
| Reactant only, random and directed launches | `python -m optimizer.reaction_neb R.xyz --qcinput qc.json --drive='+1-2,-2-3' --launches 6 --max-wells 20 --global-cutoff 1.5 --local-cutoff 1.0` |
| Reactant and product, endpoint connection only | `python -m optimizer.reaction_neb R.xyz --qcinput qc.json --product P.xyz --launches 0 --no-conformers` |
| Ordered intermediate wells | `python -m optimizer.reaction_neb R.xyz --qcinput qc.json --intermediate I1.xyz --intermediate I2.xyz --product P.xyz --launches 0` |
| An approximate TS or other shape guide | `python -m optimizer.reaction_neb R.xyz --qcinput qc.json --product P.xyz --guide guess.xyz --launches 0` |
| An isolated conformer search | `python -m optimizer.reaction_neb R.xyz --qcinput qc.json --conformers-only --out conformers.json` |

Repeat `--product` for alternative targets. Repeat `--drive` for multiple launch directions. A signed pair uses one-based atom numbers, with `+` for stretching and `-` for compression. Omitting all drives enables purely random launches. With products supplied, positive `--launches` continues exploring beyond the supplied path.
Intermediate anchors may also be supplied without a product to start searches from the
ordered wells. Every XYZ must preserve the atom identities and order. A guide shapes the
initial band and stays mobile during the search.

## What happens to a structure

1. Smite relaxes the reactant, supplied products and intermediate anchors on the selected PES. A Hessian with positive resolved vibrational curvatures qualifies each minimum. A stationary input that already satisfies the gradient tolerance goes straight to this check.
2. The Python conformer search constructs torsion and ring genes from each new minimum. It samples a population, relaxes candidates with Smite and measures the genes again after relaxation for crossover and mutation. The ring genes span 20 five-membered and 38 six-membered Cremer–Pople templates. A ring flap carries the attached substituents. Filters screen clashes, changing perceived connectivity and duplicate geometries. The mapped-atom RMSD uses proper rotations, heavy atoms and any hydrogens defining a sampled torsion. This preserves distinct OH/peroxide orientations and handedness.
3. For a supplied segment, the input pair is tried first. Additional retained pairs are ranked by aligned RMSD and then by summed energies. Each pair gets its own mobile band. When an interior valley relaxes to a distinct minimum, its ensemble is sampled before the band is divided. Downhill endpoints from newly refined saddles also enter this procedure. A previously sampled minimum reuses its ensemble.
4. The band tangent seeds Smite's P-RFO optimizer. A climbing image that already meets the force criterion goes straight to curvature validation. The code checks the true residual force and requires exactly one negative vibrational curvature with the remaining curvatures resolved. It follows both signs of the corresponding mass-weighted mode by adaptive downhill integration, minimizes each end and records the pair actually connected. Alternative conformers become separate well nodes. An elementary connection needs a verified saddle, including conformer interconversion.
5. The network applies a global ceiling to the saddle and endpoints relative to the selected reference, and a local forward or reverse barrier limit relative to the departing conformer. It determines directed reachability from the input reactant conformer. The default reference is the relaxed input conformer. Supply an absolute `--reference-energy` in eV for a different zero.

## Budgets and output

| Option | Default | Meaning |
|---|---:|---|
| `--conf-window` | 20 kcal/mol | Retain distinct conformers within this family energy window. The seed well is always preserved for path continuity. |
| `--conf-retain` | 5 | Maximum family size supplied to path searches, including the seed. |
| `--conf-relaxations` | 40 | Maximum candidate relaxations per new family, excluding seed relaxation. |
| `--conf-population`, `--conf-generations` | 5, 10 | Population size and maximum generations. |
| `--max-pairs` | 6 | Maximum distinct endpoint conformer pairs per segment. |
| `--max-conformer-links` | 32 | Budget for separate interconversion bands per network. |
| `--launches`, `--max-wells` | 4, 12 | Random single-ended trials per expanded well and maximum wells expanded. |
| `--global-cutoff`, `--local-cutoff` | ∞, ∞ | Network energy limits, both in eV. |
| `--seed` | 0 | Reproducible random-number seed. |
| `--no-conformers` | off | Run path searches on the supplied and discovered wells with no conformer sampling. |
| `--curvature-polish` | off | Try at most two short, residual-reducing Newton steps at the climbing image of each band or string. |

`network.json` stores wells, saddle structures, directional barriers, imaginary-mode displacements, accepted directions, trial issues and conformer-family membership. The companion XYZ contains all located wells and saddles. Use `reachable_wells` and `accepted_directions` for the network after cutoffs. Each accepted triple is ordered as source well, destination well, and edge index. `edges` also records verified connections rejected by a cutoff or disconnected from the reactant. `same_conformer_family` describes ensemble membership, while `perceived_bonds_formed` and `perceived_bonds_broken` describe distance-based changes from the first listed well to the second. All JSON indices start at zero. `--save-paths` adds the actual band profiles and coordinates. `explorer_energy_force_calls` counts calls through the explorer interface. Native Smite optimizer and Hessian evaluations are internal to Smite and their individual backend calls are excluded from that counter.

The finite launch and conformer budgets give a sampled network. Compare independent seeds and increasing budgets to assess coverage. The energy convention is the chosen PES potential energy. This implementation addresses isolated molecules and fixed electronic states. Barrierless capture, separated-fragment asymptotes, symmetry permutations and spin crossings require separate treatment. An electronic or force-field barrier inherits the accuracy of its underlying PES.

## Python and force-field interfaces

```python
import json
from pathlib import Path
from optimizer.conformer_search import ConformerOptions, optimize_conformers
from optimizer.reaction_neb import Explorer, read_xyz

qc = json.loads(Path("qc.json").read_text())
sampling = ConformerOptions(population=8, retain=6, max_relaxations=80, seed=7)
ensemble = optimize_conformers(qc, "R.xyz", options=sampling)
for conformer in ensemble.conformers:
    print(conformer.energy, conformer.x.shape)   # eV, (N, 3) in Å

symbols, reactant = read_xyz("R.xyz")
engine = Explorer.from_smite(symbols, qc, conformers=sampling)
network = engine.explore(reactant, global_cutoff=1.5, local_cutoff=1.0,
                         trials_per_well=6, max_wells=20, seed=7)
```

For the benchmarked Korny-H checkpoint, set `qc.json` as follows.

```json
{
  "qchem": "PES",
  "pes_name": "Korny",
  "korny_model": "/absolute/path/to/Korny/models/korny-h/kh-elem-vib-bh9pair0.npz",
  "korny_level": "high",
  "charge": 0,
  "multiplicity": 1
}
```

Smite uses this checkpoint's analytic nuclear Hessian to qualify minima, initialize P-RFO,
confirm the saddle index and obtain the downhill launch mode. `--curvature-polish` also uses
the Hessian to refine near-converged climbing images. The native Hessian is converted from
eV/Å² to Hartree/bohr² by the peslib adapter.

For a custom PES, point `qcinput` to its adapter in your Smite installation. With the existing peslib protocol, use `{"qchem":"PES","pes_path":"/path/to/korny/interface","wfu":false}`. The directory must provide `pes_interface.py` defining `PESCalculator(pes_dir=..., config=...)`. Smite passes flat coordinates in Bohr. Return energy in Hartree, forces in Hartree/Bohr and, if implemented, a Cartesian Hessian in Hartree/Bohr². The native verifier uses Smite's Hessian dispatch, including the numerical fallback of peslib. An existing Python evaluator can also be supplied using `--pes module:energy_forces` or `Explorer(symbols, energy_forces)`. That callback receives Å and returns eV and eV/Å. The included adapter still sends its minimum and TS searches through Smite.

Rotor and cis/trans overrides on `ConformerOptions` use zero-based atom quadruples. Standalone `optimize_conformers(..., bonds=[...])` accepts explicit zero-based bonds for torsion perception. Use topology-compatible overrides for each structure. For reactive networks with changing connectivity the default is automatic perception. The current port searches unconstrained minima serially. Beavyr's parallel execution, alternative local optimizers and constrained TS-conformer mode are outside this implementation.

## Design sources and verification

The port follows Beavyr's genetic search, local geometry transformations and ring templates. It uses a deterministic NumPy generator, conservative serial budgets and proper-rotation duplicate matching. The Python NEB uses energy-weighted tangents, climbing images, pair-distance initialization and a terminal-climbing string for one-ended searches.

- [Beavyr conformer search, pinned Rust source](https://github.com/peter88szabo/Beavyr/tree/0ec8efe03539e001d2ce959379fb55d4b26288b2/src/optimizer/conformer_search)
- [Smite optimizer, tested source revision](https://github.com/peter88szabo/Smite/tree/8e4595caf2d024628868dae1323254bb3f65bee2/src/optimizer)
- [ASE NEB and IDPP](https://docs.ase-lib.org/ase/neb.html)
- [geomeTRIC NEB](https://github.com/leeping/geomeTRIC/blob/master/geometric/neb.py)
- [Hydra String, one-ended climbing strings](https://github.com/knewhall/Hydra_String)

The included tests cover native Smite conformer relaxation and TS validation, a flexible intermediate discovered between supplied endpoints, all 58 ring templates with substituent motion, a one-ended analytical barrier, ordered intermediates, and the distinction between sampled and connected conformers.

## Korny-H validation examples

Set the absolute checkpoint path in `qc.json` as above and run in a working
directory. Below, `EXAMPLE` is the absolute path to
`Smite/examples/reaction_exploration`.

```bash
smite-react "$EXAMPLE/hcn_hnc/reactant.xyz" --qcinput qc.json \
  --product "$EXAMPLE/hcn_hnc/product.xyz" --guide "$EXAMPLE/hcn_hnc/guide.xyz" \
  --images 9 --launches 0 --no-conformers --save-paths --out hcn-first.json
smite-react "$EXAMPLE/hcn_hnc/reactant.xyz" --qcinput qc.json \
  --intermediate "$EXAMPLE/hcn_hnc/intermediate.xyz" --product "$EXAMPLE/hcn_hnc/product.xyz" \
  --images 9 --launches 0 --no-conformers --curvature-polish --save-paths --out hcn-path.json
python "$EXAMPLE/check_korny_hessian.py" qc.json "$EXAMPLE/hcn_hnc/reactant.xyz" hcn-path.json

smite-react "$EXAMPLE/reactant.xyz" --qcinput qc.json --images 7 --launches 0 \
  --conf-retain 2 --conf-population 2 --conf-generations 0 --conf-relaxations 3 \
  --max-conformer-links 1 --global-cutoff 1 --local-cutoff 1 --curvature-polish \
  --save-paths --out peroxide-network.json
```

The HCN, HNC and guide geometries use the 0°, 180° and 90° frames of Korny's
published HCN/HNC response scan. In the first band, the validated saddle
connected HCN to a bent CNH well on the model surface. The supplied intermediate
XYZ is that well. It enables a second band to HNC. The peroxide example starts
from one structure and uses the conformer search to find the second endpoint.

| Korny-H test | Verified wells reached | Verified saddles | Forward barriers (eV) |
|---|---:|---:|---:|
| HCN and HNC with a mobile guide | 2 | 1 | 1.969682 to the model intermediate |
| HCN, intermediate and HNC | 3 | 2 | 1.969682, 0.031866 |
| Peroxide conformer interconversion | 2 | 1 | 0.017507 from the input conformer |

At the two HCN-path saddles, curvature polishing reduced the maximum force
below 3.3 × 10⁻⁸ eV/Å. Across the HCN input and the two refined saddles, the
largest analytic Hessian discrepancy against central force differences was
4.5 × 10⁻⁸ Hartree/bohr². The bent intermediate and all barriers above are
predictions of the selected force field.

Beavyr's source was used to check the torsion and ring operations, including the
20 five-membered and 38 six-membered templates, substituent motion, screening and
remeasuring genes after relaxation. Smite's search is serial and uses mapped
proper rotations. It includes torsion-defining hydrogens in the similarity test.
Beavyr also supports more population controls, parallel relaxation and
constrained conformer searches.

The single-ended mode is covered by the analytical regression test. In an
additional Korny-H R2 ring-opening check, Smite refined the archived saddle
guess but could not establish two downhill branches to resolved minima. It
therefore reported a failed validation and did not add a network edge.
