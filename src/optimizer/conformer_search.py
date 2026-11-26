"""Python port of Beavyr's torsion-space genetic conformer search for Smite.

Based on peter88szabo/Beavyr, src/optimizer/conformer_search, revision
0ec8efe03539e001d2ce959379fb55d4b26288b2. Coordinates in Angstrom, energies in eV.
Use optimize_conformers(qcinput, xyz) with Smite. For a custom local optimizer,
search_conformers(symbols, x, relax) accepts relax(x) -> Conformer(x, energy).
Atom indices in Python are zero-based. Sampling uses NumPy's seeded generator.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import numpy as np
from scipy.spatial.transform import Rotation

ELEMENTS = "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr".split()
RADII = dict(zip(ELEMENTS, map(float, (
    ".45 .28 1.28 .96 .84 .75 .70 .70 .57 .58 1.66 1.41 1.21 1.11 1.07 1.05 1.02 1.06 "
    "2.03 1.76 1.70 1.60 1.53 1.39 1.39 1.32 1.26 1.24 1.32 1.22 1.22 1.20 1.19 1.20 1.20 1.16 "
    "2.20 1.95 1.90 1.75 1.64 1.54 1.47 1.46 1.42 1.39 1.45 1.44 1.42 1.39 1.39 1.38 1.39 1.40 "
    "2.44 2.15 2.07 2.04 2.03 2.01 1.99 1.98 1.98 1.96 1.94 1.92 1.92 1.89 1.90 1.87 1.87 "
    "1.75 1.70 1.62 1.51 1.44 1.41 1.36 1.36 1.32 1.45 1.46 1.48 1.40 1.50 1.50 "
    "2.60 2.21 2.15 2.06 2.00 1.96 1.90 1.87 1.80 1.69 1.68 1.68 1.65 1.67 1.73 1.76 1.61"
).split())))
RADII.update(D=.45, T=.45)
HYDROGEN = {"H", "D", "T"}
BOHR = 0.52917721092
KCAL_PER_EV = 23.06055


class SearchFailure(RuntimeError):
    """A particular local search could not produce a validated geometry."""


@dataclass
class Conformer:
    x: np.ndarray
    energy: float


@dataclass(frozen=True)
class ConformerOptions:
    population: int = 5
    generations: int = 10
    initial_attempts: int = 100
    mutation_attempts: int = 20
    max_relaxations: int = 40
    rmsd: float = 0.2
    window_kcal: float = 20.
    min_nonbonded_distance: float = 1.30  # geometry screen, Angstrom
    max_bonded_distance: float = 2.15     # geometry screen, Angstrom
    retain: int = 5                  # includes the input well
    seed: int = 0
    rotatable: tuple = ()            # optional explicit dihedral quadruples
    cis_trans: tuple = ()            # explicit two-state dihedral quadruples
    enabled: bool = True

    def __post_init__(self):
        for name in ("population", "generations", "initial_attempts", "mutation_attempts",
                     "max_relaxations", "retain", "seed"):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or value < (0 if name in ("generations", "seed") else 1):
                raise ValueError(f"Invalid conformer option {name}")
        if any(not np.isfinite(v) or v <= 0 for v in (self.min_nonbonded_distance, self.max_bonded_distance)):
            raise ValueError("Screening distances must be positive and finite")
        if not np.isfinite(self.rmsd) or self.rmsd <= 0 or not np.isfinite(self.window_kcal) or self.window_kcal < 0:
            raise ValueError("Invalid conformer RMSD or energy window")


def inferred_bonds(symbols, x):
    """Beavyr's D3-scaled logistic coordination threshold, without fragment links."""
    radii = np.array([RADII.get(s, .77) for s in symbols])
    i, j = np.triu_indices(len(x), 1)
    limit = (4/3) * (radii[i]+radii[j]) / (1+np.log(.6/.4)/7.5)
    mask = np.linalg.norm(x[i]-x[j], axis=1) < limit
    return tuple(zip(i[mask].tolist(), j[mask].tolist()))


def _component(graph, start, blocked):
    seen, stack = set(blocked), [start]
    group = {start}
    while stack:
        for n in graph[stack.pop()]:
            if n not in seen and n not in group:
                group.add(n)
                stack.append(n)
    return tuple(sorted(group))


def _rings(graph):
    found = set()

    def walk(path):
        for atom in graph[path[-1]]:
            if atom == path[0] and len(path) in (5, 6):
                found.add(min(tuple(path), (path[0], *reversed(path[1:]))))
            if atom > path[0] and atom not in path and len(path) < 6:
                walk([*path, atom])
    for atom in range(len(graph)):
        walk([atom])
    return sorted(found)


def _unit(v):
    norm = np.linalg.norm(v)
    if norm < 1e-10:
        raise SearchFailure("Degenerate torsion or ring geometry")
    return v/norm


def _angle(x, atoms):
    a, b, c, d = x[list(atoms)]
    axis = _unit(c-b)
    u, v = a-b, d-c
    u = _unit(u-(u@axis)*axis)
    v = _unit(v-(v@axis)*axis)
    return np.arctan2(np.cross(u, v)@axis, u@v)


def _pucker_targets(n):
    j = np.arange(n)
    phase = 4*np.pi*j/n
    if n == 5:
        return np.array([.79*BOHR*np.sqrt(2/n)*np.cos(phase+np.deg2rad(phi))
                         for phi in range(0, 360, 18)])
    angles = [(0, 0), (180, 0)] + list(itertools.product((90, 50.8, 129.2), range(0, 360, 30)))
    return np.array([1.19*BOHR*(np.sqrt(2/n)*np.sin(t)*np.cos(phase+p) +
                                np.cos(t)*(-1.)**j/np.sqrt(n))
                     for t, p in np.deg2rad(angles)])


@dataclass
class Gene:
    kind: str
    atoms: tuple
    branches: tuple
    targets: np.ndarray | None = None

    def plane(self, x):
        ring = x[list(self.atoms)]
        center = ring.mean(axis=0)
        basis = ring-center
        phi = 2*np.pi*np.arange(len(ring))/len(ring)
        return center, _unit(np.cross(np.sin(phi)@basis, np.cos(phi)@basis))

    def measure(self, x):
        if self.kind == "ring":
            center, normal = self.plane(x)
            z = (x[list(self.atoms)]-center)@normal
            return int(np.argmax(self.targets@z))
        phi = _angle(x, self.atoms)
        return float(np.pi if abs(phi) > np.pi/2 else 0.) if self.kind == "cis_trans" else phi

    def draw(self, rng):
        if self.kind == "ring":
            return int(rng.integers(len(self.targets)))
        if self.kind == "cis_trans":
            return float(np.pi*rng.integers(2))
        return np.deg2rad(rng.integers(-179, 181))

    def apply(self, x, value):
        if self.kind != "ring":
            _, b, c, _ = self.atoms
            axis = _unit(x[c]-x[b])
            rot = Rotation.from_rotvec(axis*(value-_angle(x, self.atoms)))
            ids = list(self.branches)
            x[ids] = x[b] + rot.apply(x[ids]-x[b])
            return
        center, normal = self.plane(x)
        original = x.copy()
        for j, atom in enumerate(self.atoms):
            left = original[self.atoms[j-1]]
            right = original[self.atoms[(j+1) % len(self.atoms)]]
            pivot, axis = (left+right)/2, _unit(right-left)
            offset = original[atom]-pivot
            parallel = (axis@offset)*axis
            perp = offset-parallel
            a, b = perp@normal, np.cross(axis, perp)@normal
            radius = np.hypot(a, b)
            if radius < 1e-10:
                continue
            height = (pivot-center+parallel)@normal
            offset_angle = np.arccos(np.clip((self.targets[int(value), j]-height)/radius, -1., 1.))
            angles = np.arctan2(b, a) + np.array([offset_angle, -offset_angle])
            angles = (angles+np.pi) % (2*np.pi)-np.pi
            rot = Rotation.from_rotvec(axis*angles[np.argmin(abs(angles))])
            ids = list(self.branches[j])
            x[ids] = pivot + rot.apply(original[ids]-pivot)


def prepare_genes(symbols, x, bonds, options):
    graph = [set() for _ in symbols]
    for i, j in bonds:
        if not (0 <= i < j < len(graph)):
            raise ValueError(f"Invalid bond {(i, j)}")
        graph[i].add(j)
        graph[j].add(i)
    genes, axes = [], set()

    def rotor(atoms, kind, explicit):
        a, b, c, d = atoms
        if len(set(atoms)) != 4 or any(i < 0 or i >= len(x) for i in atoms):
            raise ValueError(f"Invalid dihedral {atoms}")
        if not (a in graph[b] and c in graph[b] and d in graph[c]):
            if explicit:
                raise ValueError(f"Dihedral is incompatible with this topology: {atoms}")
            return
        # Remove just the central edge. An alternative path rules out a rigid rotation.
        group = _component(graph, c, {b})
        if any(k in group for k in graph[b]-{c}):
            if explicit:
                raise ValueError(f"Dihedral axis lies in a ring: {atoms}")
            return
        key = tuple(sorted((b, c)))
        if key in axes:
            if explicit:
                raise ValueError(f"Repeated torsion axis {key}")
            return
        try:
            _angle(x, atoms)
        except SearchFailure:
            if explicit:
                raise
            return
        axes.add(key)
        genes.append(Gene(kind, tuple(atoms), group))
    for atoms in options.cis_trans:
        rotor(atoms, "cis_trans", True)
    if options.rotatable:
        for atoms in options.rotatable:
            rotor(atoms, "rotor", True)
    else:
        for b, c in bonds:
            left, right = graph[b]-{c}, graph[c]-{b}
            # A shared neighbor places the proposed axis inside a three-membered ring.
            if not left or not right or left & right:
                continue
            if any(symbols[k] == "C" and len(side) == 3 and all(symbols[n] in HYDROGEN for n in side)
                   for k, side in ((b, left), (c, right))):
                continue

            def pick(side):
                return min(side, key=lambda i: (symbols[i] in HYDROGEN, i))
            rotor((pick(left), b, c, pick(right)), "rotor", False)
    for ring in _rings(graph):
        branches = tuple(_component(graph, a, set(ring)) for a in ring)
        gene = Gene("ring", ring, branches, _pucker_targets(len(ring)))
        try:
            gene.plane(x)
        except SearchFailure:
            continue
        genes.append(gene)
    return genes


@dataclass
class ConformerResult:
    conformers: list
    statistics: dict
    genes: list
    issues: list = field(default_factory=list)


def search_conformers(symbols, geometry, relax, *, options=None, bonds=None):
    """Run a serial Lamarckian GA. A Conformer input is an already validated seed.

    Returns the original minimum first and additional members ordered by energy.
    relax(x) must return a converged minimum or raise SearchFailure. A structure
    which changes its inferred covalent topology is excluded from the family.
    Explicit bonds override rotor perception; inferred topology changes relative
    to the seed are still tested after relaxation.
    """
    options = options or ConformerOptions()
    symbols = tuple(symbols)
    seed = geometry if isinstance(geometry, Conformer) else relax(np.asarray(geometry, float))
    x = np.asarray(seed.x, float)
    if x.shape != (len(symbols), 3) or not np.isfinite(x).all() or not np.isfinite(seed.energy):
        raise ValueError("Invalid seed geometry or energy")
    perceived = inferred_bonds(symbols, x)
    bonds = perceived if bonds is None else tuple(sorted({tuple(sorted(p)) for p in bonds}))
    genes = prepare_genes(symbols, x, bonds, options) if options.enabled else []
    descriptions = [dict(kind=g.kind, atoms=list(g.atoms)) for g in genes]
    stats = dict(attempted=0, relaxed=0, screened=0, duplicate_starts=0, duplicate_minima=0,
                 failed=0, topology_changes=0, generations=0, distinct_minima=1)
    result = ConformerResult([seed], stats, descriptions)
    if not genes:
        return result
    rng = np.random.default_rng(options.seed)
    pairs = np.triu_indices(len(x), 1)
    bond_set = set(bonds)
    bonded = np.array([(i, j) in bond_set for i, j in zip(*pairs)], bool)
    # Include defining hydrogens when the heavy skeleton cannot distinguish a rotor,
    # e.g. H-O-O-H. Proper rotations preserve handedness.
    mask = sorted({i for i, s in enumerate(symbols) if s not in HYDROGEN}
                  | {i for g in genes for i in g.atoms})

    def rmsd(u, v):
        u, v = u[mask]-u[mask].mean(0), v[mask]-v[mask].mean(0)
        u1, _, vt = np.linalg.svd(u.T@v)
        u1[:, -1] *= np.linalg.det(u1@vt)
        return np.sqrt(np.mean(np.sum((u@u1@vt-v)**2, axis=1)))
    starts, pool = [x.copy()], [seed]

    def measure(p):
        return [g.measure(p.x) for g in genes]

    genomes = {id(seed): measure(seed)}

    def attempt(genome):
        stats["attempted"] += 1
        trial = x.copy()
        try:
            for g, val in zip(genes, genome):
                g.apply(trial, val)
        except SearchFailure:
            stats["screened"] += 1
            return False
        dist = np.linalg.norm(trial[pairs[0]]-trial[pairs[1]], axis=1)
        if np.any(dist[bonded] > options.max_bonded_distance) or np.any(dist[~bonded] < options.min_nonbonded_distance):
            stats["screened"] += 1
            return False
        if any(rmsd(trial, p) < options.rmsd for p in starts):
            stats["duplicate_starts"] += 1
            return False
        starts.append(trial.copy())
        stats["relaxed"] += 1
        try:
            p = relax(trial)
        except SearchFailure as exc:
            stats["failed"] += 1
            if str(exc) not in result.issues:
                result.issues.append(str(exc))
            return False
        if np.shape(p.x) != x.shape or not np.isfinite(p.x).all() or not np.isfinite(p.energy):
            stats["failed"] += 1
            return False
        if inferred_bonds(symbols, p.x) != perceived:
            stats["topology_changes"] += 1
            return False
        starts.append(p.x.copy())
        if any(rmsd(p.x, old.x) < options.rmsd for old in pool):
            stats["duplicate_minima"] += 1
            return False
        pool.append(p)
        try:
            genomes[id(p)] = measure(p)
        except SearchFailure:
            # Preserve a valid minimum even if a linear geometry lost its dihedral.
            pass
        return True
    for _ in range(options.initial_attempts):
        if len(pool) >= options.population or stats["relaxed"] >= options.max_relaxations:
            break
        attempt([g.draw(rng) for g in genes])
    for generation in range(1, options.generations+1):
        population = sorted((p for p in pool if id(p) in genomes), key=lambda p: p.energy)[:options.population]
        if len(population) < 2 or stats["relaxed"] >= options.max_relaxations:
            break
        stats["generations"] = generation
        energies = np.array([p.energy for p in population])
        span = np.ptp(energies)
        weights = (energies[-1]-energies)/span if span > 0.001 else np.ones(len(population))
        if weights.sum() < 1.2 or np.count_nonzero(weights) < 2:
            parents = [0, rng.integers(1, len(population))]
        else:
            parents = rng.choice(len(population), 2, replace=False, p=weights/weights.sum())
        a, b = [genomes[id(population[j])] for j in parents]
        if len(genes) > 1 and rng.random() < .95:
            cut = rng.integers(1, len(genes))
            a, b = a[:cut]+b[cut:], b[:cut]+a[cut:]
        for base in (a, b):
            for _ in range(options.mutation_attempts):
                if stats["relaxed"] >= options.max_relaxations:
                    break
                genome = list(base)
                for kind, maximum in (("rotor", 2), ("cis_trans", 1), ("ring", 1)):
                    idx = [i for i, g in enumerate(genes) if g.kind == kind]
                    if idx and rng.random() < .5:
                        for j in rng.choice(idx, rng.integers(1, min(maximum, len(idx))+1), replace=False):
                            genome[j] = genes[j].draw(rng)
                if attempt(genome):
                    break
    stats["distinct_minima"] = len(pool)
    floor = min(p.energy for p in pool)
    in_window = sorted((p for p in pool[1:] if (p.energy-floor)*KCAL_PER_EV <= options.window_kcal),
                       key=lambda p: p.energy)
    result.conformers = [seed, *in_window[:options.retain-1]]
    return result


def optimize_conformers(qcinput, xyz, *, options=None, bonds=None):
    """Smite-native entry point. xyz is an XYZ file path or Smite Cartesian text."""
    from pathlib import Path
    from optimizer.common import _parse_xyz_input
    from optimizer.reaction_neb import Explorer, read_xyz
    if isinstance(xyz, Path) or (isinstance(xyz, str) and "\n" not in xyz and Path(xyz).is_file()):
        atoms, coordinates = read_xyz(xyz)
    else:
        text = xyz.read() if hasattr(xyz, "read") else str(xyz)
        lines = text.strip("\n").splitlines()
        if len(lines) >= 2 and lines[0].strip().isdigit() and not lines[1].strip():
            lines[1] = "Smite conformer input"
        atoms, flat = _parse_xyz_input("\n".join(lines))
        coordinates = flat.reshape(-1, 3)
    engine = Explorer.from_smite(atoms, qcinput)
    return search_conformers(atoms, coordinates, engine.minimum, options=options, bonds=bonds)
