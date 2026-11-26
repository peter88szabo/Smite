#!/usr/bin/env python3
"""Local reaction exploration on a smooth, isolated-molecule potential (Python 3.10+).

Install these modules in Smite's src/optimizer and install Smite (pip install -e .).
Quick test: python -m optimizer.reaction_neb --demo
Example: python -m optimizer.reaction_neb R.xyz --qcinput qc.json --product P.xyz
Conformers alone: python -m optimizer.reaction_neb R.xyz --qcinput qc.json --conformers-only
Native calculations, minimum relaxation, and transition-state refinement use Smite.
Beavyr-style genetic conformer sampling precedes bands and follows new minima.
--pes my_pes:energy_forces adapts an external Python force field to Smite.
Add ordered intermediate wells: --intermediate I1.xyz --intermediate I2.xyz
Reactant only: omit --product; use --drive '+1-2,-2-3' for a stretch/compression
pair (one-based indices), or let random internal displacements seed each launch.
A path guess that need not be a minimum can be passed as --guide guess.xyz
for a single reactant/product pair, or via Explorer.two_ended(..., guides=[...]).
For endpoint connections alone, use --launches 0. Add --save-paths to include
band images and their energies in the output JSON along with wells and saddles.

The PES callback is energy_forces(symbols, positions_A) -> energy_eV, forces_eV_A.
For an ASE Atoms object with a calculator, use ase_potential(template).
Configure charge and spin in your callback/calculator. Supply the SAME atom order
in every input. No atom remapping, periodic boundaries, constraints or spin crossing.
Requires rigid-motion invariance and a conservative energy/force pair.

Design references (independently implemented here):
  ASE, improved tangent, spring projection and pair-distance initialization:
    https://docs.ase-lib.org/_modules/ase/mep/neb.html
  geomeTRIC, force-threshold activation of climbing and local path maxima:
    https://github.com/leeping/geomeTRIC/blob/master/geometric/neb.py
  Hydra String, terminal climbing, arclength redistribution and crest truncation:
    https://github.com/knewhall/Hydra_String/blob/main/climb.m

Two-ended searches use the energy-weighted NEB tangent and a climbing image
(Henkelman & Jonsson, doi:10.1063/1.1323224; Henkelman et al., 10.1063/1.1329672).
The one-ended variant anchors a short string at a minimum, reverses the terminal
force along its tangent and redistributes images in Cartesian arclength (Ren &
Vanden-Eijnden, JCP 138, 134105, 2013). Each candidate undergoes a local saddle
refinement, vibrational Hessian index check, and downhill tracing on both sides.
The numerical downhill traces approximate the mass-weighted gradient paths.

explore() retains validated saddle-mediated connections on one PES. Cutoffs
are in eV; the default global reference is the optimized reactant. An explicit
reference may be used, e.g. the sum of separated-fragment energies. A finite
number of launches samples local exits. Barrierless channels require a separate
capture/dissociation treatment. Identity checks use mapped, properly aligned
geometries. Permutationally equivalent wells can appear as distinct entries. Hessian verification costs O(3N) force calls
per construction; this code is intended for affordable analytical forces.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import importlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import weakref

import numpy as np
from scipy.linalg import null_space
if __package__:
    from .conformer_search import (Conformer as Point, ConformerOptions, SearchFailure,
                                   inferred_bonds, search_conformers)
else:
    from conformer_search import (Conformer as Point, ConformerOptions, SearchFailure,
                                  inferred_bonds, search_conformers)


# Common isotopic masses (u). Specify other elements/isotopologues with masses=.
MASS = dict(H=1.007825, D=2.014102, T=3.016049, He=4.002603, Li=7.016004,
            B=11.009305, C=12., N=14.003074, O=15.994915, F=18.998403,
            Ne=19.992440, Na=22.989770, Mg=23.985042, Al=26.981539,
            Si=27.976927, P=30.973762, S=31.972071, Cl=34.968853,
            Ar=39.962383, K=38.963706, Ca=39.962591, Fe=55.934936,
            Cu=62.929598, Zn=63.929142, Br=78.918338, I=126.90447)


@dataclass(frozen=True)
class Options:
    images: int = 11                 # total per elementary segment, including endpoints
    band_steps: int = 900             # maximum per stage
    band_tol: float = 0.025           # maximum projected atomic force, eV/A
    saddle_tol: float = 0.0003        # maximum true atomic force, eV/A
    minimum_tol: float = 0.0003
    spring: float = 1.5               # eV/A^2
    idpp: bool = True                # pair-distance initialization before physical NEB
    launch_length: float = 0.20       # initial string length, Cartesian norm in A
    hessian_step: float = 0.001       # central difference, Cartesian norm in A
    curvature_tol: float = 0.0005    # projected Cartesian eigenvalue, eV/A^2
    branch_step: float = 0.025        # maximum atomic step along descent, A
    branch_steps: int = 1800
    match_rmsd: float = 0.075         # atom-mapped aligned RMSD in A
    match_max: float = 0.22          # largest individual displacement after alignment, A
    match_energy: float = 0.003       # eV; used together with RMSD
    max_splits: int = 4              # recursion depth for intermediate band wells
    curvature_polish: bool = False  # Newton refinement of a near-converged climbing image

    def __post_init__(self):
        for name in ("images", "band_steps", "branch_steps", "max_splits"):
            if not isinstance(getattr(self, name), (int, np.integer)):
                raise ValueError(f"{name} must be an integer")
        if self.images < 5 or min(self.band_steps, self.branch_steps) < 1:
            raise ValueError("Need at least 5 images and positive iteration limits")
        if self.max_splits < 0:
            raise ValueError("max_splits must be nonnegative")
        for name, value in asdict(self).items():
            if name in ("idpp", "curvature_polish"):
                continue
            if not np.isfinite(value) or (name != "max_splits" and value <= 0):
                raise ValueError(f"Invalid option {name}={value}")


def ase_potential(template):
    """Sequential adapter. template.calc must return unconstrained eV and eV/A."""
    atoms = template.copy()
    atoms.calc = template.calc
    if atoms.calc is None or atoms.constraints or np.any(atoms.pbc):
        raise ValueError("Use an unconstrained isolated ASE molecule with a calculator")

    def evaluate(symbols, positions):
        if tuple(atoms.get_chemical_symbols()) != tuple(symbols):
            raise ValueError("ASE template atom order differs from input")
        atoms.set_positions(positions)
        return atoms.get_potential_energy(), atoms.get_forces()
    return evaluate


def max_atom(a):
    return float(np.max(np.linalg.norm(a, axis=-1)))


def unit(v):
    length = np.linalg.norm(v)
    if length < 1e-12:
        raise SearchFailure("Collapsed image spacing or zero search direction")
    return v / length


def align(x, reference):
    """Proper Kabsch alignment (preserves chirality and atom order)."""
    y = x - x.mean(axis=0)
    z = reference - reference.mean(axis=0)
    u, _, vt = np.linalg.svd(y.T @ z)
    u[:, -1] *= np.linalg.det(u @ vt)
    return y @ u @ vt + reference.mean(axis=0)


def vib_basis(x, masses):
    """Orthonormal columns in mass-weighted space; handles linear molecules."""
    root = np.sqrt(masses)[:, None]
    centered = x - np.average(x, axis=0, weights=masses)
    rigid = []
    for axis in np.eye(3):
        rigid.extend([(root * np.broadcast_to(axis, x.shape)).ravel(),
                      (root * np.cross(axis, centered)).ravel()])
    return null_space(np.array(rigid), rcond=1e-10)


def resample(path, n):
    """Uniform Cartesian arclength, retaining both endpoints."""
    flat = np.asarray(path).reshape(len(path), -1)
    ds = np.linalg.norm(np.diff(flat, axis=0), axis=1)
    keep = np.r_[True, ds > 1e-11]
    if keep.sum() < 2:
        raise SearchFailure("The whole path has zero length")
    s = np.r_[0., np.cumsum(ds)][keep]
    grid = np.linspace(0., s[-1], n)
    out = np.stack([np.interp(grid, s, col) for col in flat[keep].T], axis=1)
    return out.reshape(n, *np.shape(path[0]))


def tangent(images, energies, i):
    fp = images[i+1] - images[i]
    fm = images[i] - images[i-1]
    ep, em = energies[i+1] - energies[i], energies[i-1] - energies[i]
    if ep > 0 > em:
        return unit(fp)
    if em > 0 > ep:
        return unit(fm)
    hi, lo = max(abs(ep), abs(em)), min(abs(ep), abs(em))
    if abs(ep-em) < 1e-13:
        return unit(fp + fm)
    a, b = (hi, lo) if ep > em else (lo, hi)
    return unit(a*fp + b*fm)


def bond_direction(x, changes):
    """Combine (i, j, weight) pair-distance gradients; indices here are zero-based."""
    d = np.zeros_like(x, dtype=float)
    for i, j, weight in changes:
        if i == j or min(i, j) < 0 or max(i, j) >= len(x):
            raise ValueError("Invalid atom index in bond direction")
        v = unit(x[j] - x[i]) * weight
        d[i] -= v
        d[j] += v
    return d


@dataclass
class Step:
    saddle: Point
    ends: tuple[Point, Point]        # identified from downhill branches
    curvature: float                 # lowest mass-weighted curvature, eV/(A^2 u)
    mode: np.ndarray                 # Cartesian displacement, unit Euclidean norm
    fmax: float


@dataclass
class PathResult:
    images: np.ndarray
    energies: np.ndarray
    residual: float
    steps: list
    issues: list
    segments: list = field(default_factory=list)   # sub-bands after automatic splitting
    alternatives: list = field(default_factory=list)   # distinct conformer-pair paths


@contextmanager
def _smite_evaluation():
    """Record geometry-dependent numerical and QC failures at the trial level."""
    from qchem_interfaces.backend_common import QCBackendError, QCExecutableError
    try:
        yield
    except QCExecutableError:
        raise
    except (QCBackendError, np.linalg.LinAlgError) as exc:
        raise SearchFailure(str(exc)) from exc


class _CallbackPES:
    """Smite peslib energy and force interface in Hartree and Bohr."""

    def __init__(self, engine):
        self.engine = weakref.proxy(engine)
        self.last_q = None

    def _evaluate(self, q, atoms):
        from utils.constants import BOHR_TO_ANGSTROM, HARTREE_TO_EV
        if tuple(atoms) != self.engine.symbols:
            raise ValueError("Smite changed the atom order")
        if self.last_q is None or not np.array_equal(q, self.last_q):
            e, f = self.engine.ef(np.asarray(q).reshape(-1, 3)*BOHR_TO_ANGSTROM)
            self.last = (e/HARTREE_TO_EV, f.ravel()*(BOHR_TO_ANGSTROM/HARTREE_TO_EV))
            self.last_q = np.array(q, copy=True)
        return self.last

    def energy(self, q, atoms):
        return self._evaluate(q, atoms)[0]

    def force(self, q, atoms):
        return self._evaluate(q, atoms)[1].copy()


class Explorer:
    def __init__(self, symbols, potential, *, masses=None, options=None, conformers=None, max_pairs=6):
        self.symbols = tuple(symbols)
        if len(self.symbols) < 2:
            raise ValueError("A free molecule needs at least two atoms for internal motion")
        if masses is None:
            from utils.atomic_masses import atomic_masses
            defaults = {**atomic_masses, **MASS}
            missing = set(self.symbols) - defaults.keys()
            if missing:
                raise ValueError(f"Supply masses in u for {sorted(missing)}")
            masses = [defaults[s] for s in self.symbols]
        self.mass = np.asarray(masses, float)
        if self.mass.shape != (len(self.symbols),) or not np.isfinite(self.mass).all() or np.any(self.mass <= 0):
            raise ValueError("Supply one positive finite mass per atom")
        self.potential = potential
        self.opt = options or Options()
        self.calls = 0
        self.curvature_polish_steps = 0

        self.conf = conformers or ConformerOptions()
        if not isinstance(max_pairs, int) or max_pairs < 1:
            raise ValueError("max_pairs must be a positive integer")
        self.max_pairs = max_pairs
        self._families = []
        self._last_hessian = None
        self.optimizer_calls = {"minimum": 0, "transition_state": 0}
        self.native = False
        self.qcinput = dict(qchem="PES", pes_path=str(Path(__file__).resolve().with_name("smite_neb_pes")),
                            reaction_neb_callback=_CallbackPES(self), wfu=False)

    @classmethod
    def from_smite(cls, symbols, qcinput, **kwargs):
        """Use the same native Smite qcinput for every energy, gradient and optimizer."""
        from integrators.gradient import Potential_Energy, force_calc
        from qchem_interfaces.qchem_validation import validate_qchem_input
        from utils.constants import BOHR_TO_ANGSTROM, HARTREE_TO_EV
        config = validate_qchem_input(dict(qcinput))

        def evaluate(elements, x):
            q = (x/BOHR_TO_ANGSTROM).ravel()
            with _smite_evaluation():
                forces = force_calc(config, q, list(elements))
                energy = Potential_Energy(config, None, q, list(elements))
            return energy*HARTREE_TO_EV, np.asarray(forces).reshape(x.shape)*(HARTREE_TO_EV/BOHR_TO_ANGSTROM)
        engine = cls(symbols, evaluate, **kwargs)
        config.setdefault("hessian_dx", engine.opt.hessian_step / BOHR_TO_ANGSTROM)
        engine.qcinput = config
        engine.native = True
        return engine

    def _optimize(self, x, direction=None):
        from optimizer import optimize_geometry, optimize_transition_state
        from utils.constants import BOHR_TO_ANGSTROM, HARTREE_TO_EV
        is_ts = direction is not None
        target = "transition_state" if is_ts else "minimum"
        self.optimizer_calls[target] += 1
        xyz = "\n".join(f"{atom} {p[0]:.15g} {p[1]:.15g} {p[2]:.15g}" for atom, p in zip(self.symbols, x))
        tol = (self.opt.saddle_tol if is_ts else self.opt.minimum_tol)*BOHR_TO_ANGSTROM/HARTREE_TO_EV
        kwargs = dict(backend_optimizer="smite", coordinates="cartesian", maxstep=250,
                      max_gradient=tol/2, rms_gradient=tol/3, trajectory_file=None,
                      verbosity=0, print_report=False)
        with _smite_evaluation(), TemporaryDirectory(prefix="smite-neb-") as tmp:
            if is_ts:
                result = optimize_transition_state(self.qcinput, xyz, **kwargs,
                                                   reaction_mode="direction", reaction_direction=unit(direction).ravel(),
                                                   hess_file=str(Path(tmp)/"ts.hess"), final_hessian=False)
            else:
                result = optimize_geometry(self.qcinput, xyz, method="BFGS", **kwargs)
        if not result.converged:
            raise SearchFailure(f"Smite {target} optimization: {result.message}")
        return np.asarray(result.q).reshape(x.shape)*BOHR_TO_ANGSTROM

    def _family(self, p):
        for source, result in self._families:
            if any(self.same(p, c) for c in result.conformers):
                return [p, *(c for c in result.conformers if not self.same(p, c))]
        result = search_conformers(self.symbols, p, self.minimum, options=self.conf)
        self._families.append((p, result))
        return result.conformers

    def geometry(self, x):
        x = np.asarray(x, float)
        if x.shape != (len(self.symbols), 3) or not np.isfinite(x).all():
            raise ValueError("Expected finite Cartesian positions with shape (natoms, 3)")
        return x.copy()

    def ef(self, x):
        self.calls += 1
        e, f = self.potential(self.symbols, x.copy())
        e, f = float(e), np.asarray(f, float)
        if f.shape != x.shape:
            raise ValueError("PES forces must have the same shape as the coordinates")
        if not np.isfinite(e) or not np.all(np.isfinite(f)):
            raise SearchFailure("PES returned nonfinite energy or forces")
        return e, f

    def same(self, a, b):
        delta = align(a.x, b.x)-b.x
        rmsd = np.sqrt(np.mean(np.sum(delta**2, axis=1)))
        return (rmsd <= self.opt.match_rmsd and max_atom(delta) <= self.opt.match_max
                and abs(a.energy-b.energy) <= self.opt.match_energy)

    def hessian(self, x, mass_weighted=False):
        """Project the native Smite Hessian, or differentiate callback forces in vibrational directions."""
        m = self.mass if mass_weighted else np.ones(len(x))
        basis = vib_basis(x, m)
        cart = basis / np.repeat(np.sqrt(m), 3)[:, None]
        if not cart.shape[1]:
            raise SearchFailure("Geometry has no active vibrational direction")
        if self.native:
            from optimizer.common import _exact_cartesian_hessian
            from utils.constants import BOHR_TO_ANGSTROM, HARTREE_TO_EV
            key = x.tobytes()
            if self._last_hessian is None or self._last_hessian[0] != key:
                with _smite_evaluation(), TemporaryDirectory(prefix="smite-curvature-") as tmp:
                    full = _exact_cartesian_hessian(
                        self.qcinput, list(self.symbols), (x/BOHR_TO_ANGSTROM).ravel(),
                        str(Path(tmp)/"verify.hess"))
                self._last_hessian = (key, full*(HARTREE_TO_EV/BOHR_TO_ANGSTROM**2))
            projected = cart.T @ self._last_hessian[1] @ cart
            return (projected+projected.T)/2, cart
        h = np.empty((cart.shape[1], cart.shape[1]))
        for i, v in enumerate(cart.T):
            ds = self.opt.hessian_step / np.linalg.norm(v)
            dx = ds * v.reshape(x.shape)
            fp = self.ef(x + dx)[1]
            fm = self.ef(x - dx)[1]
            h[:, i] = cart.T @ (fm-fp).ravel() / (2*ds)
        return (h + h.T) / 2, cart

    def minimum(self, x):
        x = self.geometry(x)
        e, f = self.ef(x)
        if max_atom(f) <= self.opt.minimum_tol:
            return self._minimum_index(x, e)
        x = self._optimize(x)
        e, f = self.ef(x)
        if max_atom(f) > self.opt.minimum_tol:
            raise SearchFailure("Smite minimum exceeds the physical force tolerance")
        return self._minimum_index(x, e)

    def _minimum_index(self, x, e):
        lowest = np.linalg.eigvalsh(self.hessian(x)[0])[0]
        if lowest <= self.opt.curvature_tol:
            raise SearchFailure(
                f"Endpoint is not a resolved molecular minimum (lowest curvature {lowest:.4g} eV/A^2)")
        return Point(x.copy(), e)

    def _polish_climber(self, x, force):
        """Take a small Newton step at an index-one climbing image, if it improves."""
        hessian, basis = self.hessian(x)
        curvatures, vectors = np.linalg.eigh(hessian)
        if (np.count_nonzero(curvatures < -self.opt.curvature_tol) != 1
                or np.any(np.abs(curvatures) <= self.opt.curvature_tol)):
            return None
        modes = basis @ vectors
        step = (modes @ ((modes.T @ force.ravel()) / curvatures)).reshape(x.shape)
        step *= min(1.0, 0.025 / max(max_atom(step), 1e-30))
        trial = x + step
        if max_atom(self.ef(trial)[1]) < max_atom(force):
            return trial
        return None

    def _band(self, images, open_end, auxiliary=None):
        """FIRE for a fixed band, or a reparameterized terminal-climbing string."""
        opt = self.opt

        def evaluate(i):
            return self.ef(images[i]) if auxiliary is None else auxiliary(i, images[i])
        energies = np.empty(len(images))
        raw = np.empty_like(images)
        energies[0], raw[0] = evaluate(0)
        if not open_end:
            energies[-1], raw[-1] = evaluate(-1)
        movable = range(1, len(images) if open_end else len(images)-1)
        stages = [False] if auxiliary is not None else ([True] if open_end else [False, True])
        polish_attempts = 0
        for climbing in stages:
            v = np.zeros_like(images)
            dt, alpha, positive = 0.035, 0.1, 0
            tol = opt.band_tol if climbing else max(4*opt.band_tol, 0.08)
            limit = min(200, opt.band_steps) if auxiliary is not None else opt.band_steps
            for iteration in range(limit + 1):
                for i in movable:
                    energies[i], raw[i] = evaluate(i)
                if open_end and iteration and iteration % 30 == 0 and iteration < limit:
                    # Transient wiggles are common while the perpendicular forces
                    # relax. Truncate only after a resolved drop behind a crest.
                    high = np.maximum.accumulate(energies)
                    loss = max(0.001, 0.05*(high[-1]-energies[0]))
                    drops = np.flatnonzero(high-energies > loss)
                    if len(drops):
                        tip = int(np.argmax(energies[:drops[0]+1]))
                        if tip < 1:
                            raise SearchFailure("One-ended launch left the starting basin downhill")
                        images = resample(images[:tip+1], len(images))
                        v.fill(0.)
                        dt, alpha, positive = 0.035, 0.1, 0
                        continue
                peak = 1 + np.argmax(energies[1:-1])
                force = np.zeros_like(images)
                for i in movable:
                    if open_end and i == len(images)-1:
                        tau = unit(images[i] - images[i-1])
                    elif open_end:
                        tau = unit(images[i+1]-images[i])
                    else:
                        tau = tangent(images, energies, i)
                    along = np.vdot(raw[i], tau) * tau
                    if climbing and i == (len(images)-1 if open_end else peak):
                        force[i] = raw[i] - 2*along
                    else:
                        force[i] = raw[i] - along
                        if not open_end:
                            delta = np.linalg.norm(images[i+1]-images[i]) - \
                                np.linalg.norm(images[i]-images[i-1])
                            force[i] += opt.spring * delta * tau
                residual = max_atom(force)
                if (climbing and opt.curvature_polish and iteration < limit
                        and polish_attempts < 2 and residual <= 4 * tol):
                    climber = len(images) - 1 if open_end else peak
                    polish_attempts += 1
                    trial = self._polish_climber(images[climber], raw[climber])
                    if trial is not None:
                        images[climber] = trial
                        self.curvature_polish_steps += 1
                        v.fill(0.)
                        dt, alpha, positive = 0.035, 0.1, 0
                        continue
                if residual <= tol or iteration == limit:
                    break
                if open_end:
                    # String gradient flow. Reparameterizing an inertial optimizer
                    # can transport spurious velocities between images.
                    scale = min(0.035, 0.025/max(residual, 1e-30))
                    images = resample(images + scale*force, len(images))
                    continue
                # FIRE mixes the PREVIOUS velocity with the new force before
                # acceleration. Capping the step also caps its retained velocity.
                if np.vdot(v, force) > 0:
                    speed = np.linalg.norm(v)
                    v = (1-alpha)*v + alpha * speed * (force / np.linalg.norm(force))
                    positive += 1
                    if positive > 5:
                        dt, alpha = min(1.1*dt, 0.15), alpha*0.99
                elif iteration:
                    v.fill(0.)
                    dt, alpha, positive = dt*0.5, 0.1, 0
                v += dt*force
                dx = dt*v
                lengths = np.linalg.norm(np.diff(images, axis=0).reshape(len(images)-1, -1), axis=1)
                limit_dx = min(0.06, 0.20*np.median(lengths))
                max_dx = np.max(np.linalg.norm(dx.reshape(len(dx), -1), axis=1))
                v *= min(1., limit_dx / max(max_dx, 1e-30))
                images += dt*v
            if not climbing and residual > tol:
                # A poorly relaxed tangent can push the climber off the path.
                break
        return images, energies.copy(), residual

    def _idpp(self, images, chain):
        """Image-dependent pair potential, using each unordered pair once."""
        i, j = np.triu_indices(len(self.symbols), 1)
        knots = np.r_[0., np.cumsum([np.linalg.norm(y-x) for x, y in zip(chain, chain[1:])])]
        keep = np.r_[True, np.diff(knots) > 1e-11]
        grid = np.linspace(0., knots[-1], len(images))
        distances = np.array([np.linalg.norm(p[i]-p[j], axis=1) for p in chain])
        targets = np.stack([np.interp(grid, knots[keep], col[keep]) for col in distances.T], axis=1)
        # Exact Cartesian crossings have no pair direction. Seed a small transverse
        # perturbation in interior images; it serves only the auxiliary calculation.
        rng = np.random.default_rng(0)
        for x in images[1:-1]:
            if np.min(np.linalg.norm(x[i]-x[j], axis=1)) < 0.15:
                x += rng.normal(0., 0.025, x.shape)

        def evaluate(index, x):
            vec = x[i]-x[j]
            r = np.linalg.norm(vec, axis=1)
            if np.min(r) < 1e-10:
                raise SearchFailure("Coincident atoms in IDPP path")
            delta = r-targets[index]
            e = np.sum(delta**2/r**4)
            pair = (-2*delta/r**5 + 4*delta**2/r**6)[:, None]*vec
            forces = np.zeros_like(x)
            np.add.at(forces, i, pair)
            np.add.at(forces, j, -pair)
            return e, forces
        return self._band(images, False, auxiliary=evaluate)[0]

    def _saddle(self, x, direction):
        """Refine the band candidate by Smite P-RFO using the path tangent."""
        e, f = self.ef(x)
        if max_atom(f) > self.opt.saddle_tol:
            x = self._optimize(x, direction)
            e, f = self.ef(x)
        vals = np.linalg.eigvalsh(self.hessian(x)[0])
        if max_atom(f) > self.opt.saddle_tol or np.sum(vals < -self.opt.curvature_tol) != 1 or np.any(abs(vals) <= self.opt.curvature_tol):
            raise SearchFailure("Smite candidate failed the force or vibrational index-one check")
        hw, bw = self.hessian(x, mass_weighted=True)
        w, modes = np.linalg.eigh(hw)
        mode = unit((bw @ modes[:, 0]).reshape(x.shape))
        return Point(x, e), float(w[0]), mode, max_atom(f)

    def _descend(self, saddle, mode):
        """Adaptive mass-weighted steepest descent on one side of the saddle."""
        for amplitude in (0.025, 0.0125, 0.00625):
            x = saddle.x + amplitude * mode / max_atom(mode)
            energy, force = self.ef(x)
            if energy < saddle.energy:
                break
        else:
            raise SearchFailure("No downhill departure along the imaginary mode")
        # Integrate dx/ds proportional to F/m, limiting Cartesian motion per atom.
        step = self.opt.branch_step
        for _ in range(self.opt.branch_steps):
            if max_atom(force) < self.opt.minimum_tol:
                return self._minimum_index(x, energy)
            velocity = force / self.mass[:, None]
            direction = velocity / max_atom(velocity)
            predictor = x + step*direction
            _, fp = self.ef(predictor)
            vp = fp / self.mass[:, None]
            dp = vp / max(max_atom(vp), 1e-30)
            trial = x + 0.5*step*(direction+dp)
            et, ft = self.ef(trial)
            error = 0.5*max_atom(direction-dp)
            if et >= energy or error > 0.28:
                step *= 0.5
                if step < 1e-10:
                    raise SearchFailure("Downhill integration stalled")
                continue
            x, energy, force = trial, et, ft
            if error < 0.09:
                step = min(step*1.35, self.opt.branch_step)
        raise SearchFailure("Downhill branch exceeded its step budget")

    def _validate(self, candidate, direction):
        saddle, curvature, mode, fmax = self._saddle(candidate, direction)
        ends, failures = [], []
        for displacement in (-mode, mode):
            try:
                end = self._descend(saddle, displacement)
            except SearchFailure as exc:
                failures.append(str(exc))
                continue
            self._family(end)
            ends.append(end)
        if failures:
            raise SearchFailure("Downhill validation failed: " + " | ".join(dict.fromkeys(failures)))
        if self.same(*ends):
            raise SearchFailure("Both downhill branches reached the same mapped well")
        if any(p.energy >= saddle.energy for p in ends):
            raise SearchFailure("A branch endpoint is not below the saddle")
        return Step(saddle, tuple(ends), curvature, mode, fmax)

    def _pairs(self, a, b):
        left, right = self._family(a), self._family(b)

        def order(pair):
            x, y = pair
            displ = align(y.x, x.x)-x.x
            rms = np.sqrt(np.mean(np.sum(displ*displ, axis=1)))
            return (rms, x.energy+y.energy)
        candidates = sorted(((x, y) for x in left for y in right if not self.same(x, y)), key=order)
        selected = [] if self.same(a, b) else [(a, b)]
        for x, y in candidates:
            if len(selected) >= self.max_pairs:
                break
            if any((self.same(x, u) and self.same(y, v)) or (self.same(x, v) and self.same(y, u))
                   for u, v in selected):
                continue
            selected.append((x, y))
        return selected

    def _aggregate(self, operations):
        primary = None
        failures = []
        for operation in operations:
            try:
                part = operation()
            except SearchFailure as exc:
                failures.append(str(exc))
                continue
            if primary is None:
                primary = part
            else:
                primary.alternatives.append(part)
                primary.issues.extend(part.issues)
                for step in part.steps:
                    if not any(self.same(step.saddle, old.saddle) for old in primary.steps):
                        primary.steps.append(step)
        if primary is None:
            raise SearchFailure("; ".join(dict.fromkeys(failures)) or "No eligible conformer trial")
        primary.issues.extend(failures)
        return primary

    def _connect_families(self, a, b, guides, depth):
        return self._aggregate(
            (lambda x=x, y=y: self._connect(x, y, guides, depth)) for x, y in self._pairs(a, b)
        )

    def two_ended(self, reactant, product, *, guides=()):
        """Relax endpoints and run CI-NEB. Guides shape the initial, mobile band."""
        a, b = self.minimum(reactant), self.minimum(product)
        return self._connect_families(a, b, list(guides), 0)

    def _connect(self, a, b, guides, depth):
        if self.same(a, b):
            raise SearchFailure("Band endpoints relaxed to the same mapped well")
        chain = [a.x]
        for frame in [*guides, b.x]:
            chain.append(align(self.geometry(frame), chain[-1]))
        images = resample(chain, max(self.opt.images, len(chain)))
        if self.opt.idpp:
            # Respect each guide interval when interpolating pair-distance targets.
            images = self._idpp(images, chain)
        images, energies, residual = self._band(images, False)
        result = PathResult(images, energies, residual, [], [])
        if residual > self.opt.band_tol:
            result.issues.append(f"Band residual {residual:.5g} eV/A exceeds tolerance")
        # A multi-step band may have an intermediate minimum. Relax it, then
        # give each elementary segment its own band and climbing image.
        valleys = [i for i in range(1, len(images)-1)
                   if energies[i] < min(energies[i-1], energies[i+1])-1e-7]
        interior = []
        for i in valleys:
            try:
                middle = self.minimum(images[i])
            except SearchFailure as exc:
                result.issues.append(f"Valley image {i}: {exc}")
                continue
            if any(self.same(middle, p) for p in [a, b, *(p for _, p in interior)]):
                continue
            self._family(middle)
            interior.append((i, middle))
        if interior and depth < self.opt.max_splits:
            stops = [(0, a), *interior, (len(images)-1, b)]
            for (i, left), (j, right) in zip(stops, stops[1:]):
                try:
                    sub = self._connect_families(left, right, list(images[i+1:j]), depth+1)
                    result.segments.append(sub)
                    result.steps.extend(sub.steps)
                    result.issues.extend(sub.issues)
                except SearchFailure as exc:
                    result.issues.append(str(exc))
            return result
        peaks = [i for i in range(1, len(images)-1)
                 if energies[i] >= max(energies[i-1], energies[i+1])
                 and energies[i] > min(energies[i-1], energies[i+1])+1e-10]
        if not peaks:
            result.issues.append("No resolved interior energy maximum")
        for i in peaks:
            try:
                step = self._validate(images[i], tangent(images, energies, i))
                if not any(self.same(step.saddle, old.saddle) for old in result.steps):
                    result.steps.append(step)
                if not (any(self.same(a, p) for p in step.ends) and any(self.same(b, p) for p in step.ends)):
                    result.issues.append("Verified saddle connects a different pair of wells")
            except SearchFailure as exc:
                result.issues.append(str(exc))
        return result

    def single_ended(self, reactant, direction=None, *, seed=0):
        """One short string from a minimum. direction is an (N,3) Cartesian array."""
        a = self.minimum(reactant)
        members = self._family(a)
        rng = np.random.default_rng(seed)

        def launch(member):
            # Express the member in the source frame for a caller-supplied direction.
            if direction is None:
                return self._launch(member, rng.normal(size=member.x.shape))
            placed = Point(align(member.x, a.x), member.energy)
            d = direction(placed.x.copy()) if callable(direction) else direction
            return self._launch(placed, d)
        return self._aggregate((lambda m=m: launch(m)) for m in members)

    def _launch(self, a, direction):
        b = vib_basis(a.x, np.ones(len(a.x)))
        d = self.geometry(direction).ravel()
        direction = unit(b @ (b.T @ d)).reshape(a.x.shape)
        images = resample([a.x, a.x+self.opt.launch_length*direction], self.opt.images)
        images, energies, residual = self._band(images, True)
        result = PathResult(images, energies, residual, [], [])
        if residual > self.opt.band_tol:
            result.issues.append(f"String residual {residual:.5g} eV/A exceeds tolerance")
        try:
            step = self._validate(images[-1], images[-1]-images[-2])
            result.steps.append(step)
            if not any(self.same(a, p) for p in step.ends):
                result.issues.append("Verified saddle connects another pair of wells")
        except SearchFailure as exc:
            result.issues.append(str(exc))
        return result

    def explore(self, reactant, *, paths=(), directions=None, trials_per_well=4,
                max_wells=12, global_cutoff=np.inf, local_cutoff=np.inf,
                reference_energy=None, seed=0, guides=(), save_paths=False, max_conformer_links=32):
        """Discover a bounded network. paths is a sequence of ordered anchor lists.

        Example paths=[[I, P], [P2]]. directions(x) yields Cartesian directions in
        addition to trials_per_well random launches. Supply a finite iterable.
        max_wells limits wells expanded with one-ended launches. All supplied
        segments are attempted. Returned edge directions are zero-based well IDs.
        """
        if not all(isinstance(n, (int, np.integer)) for n in (trials_per_well, max_wells, max_conformer_links)):
            raise ValueError("Trial counts must be integers")
        limits = np.array([global_cutoff, local_cutoff], float)
        if min(trials_per_well, max_wells, max_conformer_links) < 0 or np.isnan(limits).any() or np.isneginf(limits).any():
            raise ValueError("Invalid budget or cutoff")
        paths = [list(path) for path in paths]
        guides = list(guides)
        if guides and (len(paths) != 1 or len(paths[0]) != 1):
            raise ValueError("Guides require a single reactant/product segment")
        self._families.clear()
        initial_opt_calls = self.optimizer_calls.copy()
        start_calls = self.calls
        start_polishes = self.curvature_polish_steps
        wells = [self.minimum(reactant)]
        ref = wells[0].energy if reference_energy is None else float(reference_energy)
        if not np.isfinite(ref):
            raise ValueError("Invalid reference energy")
        self._family(wells[0])
        anchors, edges, trials, expanded = {0}, [], [], set()
        rng = np.random.default_rng(seed)

        def register(point):
            for i, old in enumerate(wells):
                if self.same(old, point):
                    return i
            wells.append(point)
            return len(wells)-1

        reports, link_queue, link_keys = [], [], set()

        def sync_families():
            for source, result in self._families[len(reports):]:
                origin = register(source)
                ids = [register(c) for c in result.conformers]
                reports.append(dict(source=origin, members=ids, genes=result.genes,
                                    statistics=result.statistics, issues=result.issues))
                for n in ids:
                    key = tuple(sorted((origin, n)))
                    if origin != n and key not in link_keys:
                        link_queue.append(key)
                        link_keys.add(key)

        def eligible(reachable):
            # Input families can seed independent searches. Other wells must be
            # connected to the reactant before they enter the one-ended frontier.
            active = reachable | anchors
            members = {well for report in reports if active.intersection(report["members"])
                       for well in report["members"]}
            return {well for well in (members | active)
                    if wells[well].energy-ref <= global_cutoff+1e-10}

        def profile(result):
            return dict(positions_A=result.images.tolist(), energies_eV=result.energies.tolist(),
                        residual_eV_A=result.residual, segments=[profile(p) for p in result.segments],
                        alternatives=[profile(p) for p in result.alternatives])

        def collect(result, trial):
            if save_paths:
                trial["profile"] = profile(result)
            trial["issues"].extend(result.issues)
            trial["path_residual_eV_A"] = float(result.residual)
            for step in result.steps:
                ends = sorted(register(p) for p in step.ends)
                if ends[0] == ends[1]:
                    trial["issues"].append("Endpoint identity collapsed at network tolerance")
                    continue
                index = next((k for k, (old, pair) in enumerate(edges)
                              if pair == ends and self.same(old.saddle, step.saddle)), None)
                if index is None:
                    index = len(edges)
                    edges.append((step, ends))
                if index not in trial["edges"]:
                    trial["edges"].append(index)

        def run(kind, source, target, operation):
            trial = dict(kind=kind, source=source, target=target, issues=[], edges=[])
            try:
                collect(operation(), trial)
            except SearchFailure as exc:
                trial["issues"].append(str(exc))
            trials.append(trial)
            sync_families()

        def graph():
            accepted = []
            for k, (step, pair) in enumerate(edges):
                if max(step.saddle.energy, *(wells[n].energy for n in pair))-ref > global_cutoff + 1e-10:
                    continue
                for a, b in (pair, pair[::-1]):
                    if step.saddle.energy-wells[a].energy <= local_cutoff + 1e-10:
                        accepted.append((a, b, k))
            # Endpoint indices from validated descents carry actual connectivity.
            reachable = {0} if wells[0].energy-ref <= global_cutoff + 1e-10 else set()
            frontier = list(reachable)
            adjacent = {}
            for a, b, _ in accepted:
                adjacent.setdefault(a, []).append(b)
            while frontier:
                for b in adjacent.get(frontier.pop(), []):
                    if b not in reachable:
                        reachable.add(b)
                        frontier.append(b)
            return reachable, [item for item in accepted if item[0] in reachable]

        sync_families()
        for path_number, path in enumerate(paths):
            a = 0
            for anchor_number, coordinate in enumerate(path):
                try:
                    b = register(self.minimum(coordinate))
                except SearchFailure as exc:
                    trials.append(dict(kind="anchor relaxation", source=a, target=None, edges=[],
                                       path=path_number, anchor=anchor_number, issues=[str(exc)]))
                    a = None
                    continue
                anchors.add(b)
                self._family(wells[b])
                sync_families()
                if a is not None:
                    pairings = self._pairs(wells[a], wells[b])
                    if not pairings:
                        trials.append(dict(kind="two-ended", source=a, target=b, edges=[],
                                           issues=["Endpoints relaxed to the same mapped well"]))
                    for x, y in pairings:
                        ax, by = register(x), register(y)
                        run("two-ended", ax, by, lambda: self._connect(x, y, guides, 0))
                a = b

        link_count = 0
        while True:
            while link_queue and link_count < max_conformer_links:
                a, b = link_queue.pop(0)
                if any(pair == [a, b] for _, pair in edges):
                    continue
                run("conformer interconversion", a, b, lambda: self._connect(wells[a], wells[b], [], 0))
                link_count += 1
            if len(expanded) >= max_wells or not (directions is not None or trials_per_well):
                break
            reachable, _ = graph()
            waiting = sorted(eligible(reachable)-expanded,
                             key=lambda n: (n not in reachable, wells[n].energy, n))
            if not waiting:
                break
            a = waiting[0]
            expanded.add(a)
            x = wells[a].x
            if directions is not None:
                for d in directions(x.copy()):
                    run("directed string", a, None, lambda: self._launch(wells[a], d))
            for _ in range(trials_per_well):
                d = rng.normal(size=x.shape)
                run("random string", a, None, lambda: self._launch(wells[a], d))

        reachable, accepted = graph()

        def point(p):
            return dict(positions_A=p.x.tolist(), energy_eV=p.energy)
        connections = []
        for step, (a, b) in edges:
            first = set(inferred_bonds(self.symbols, wells[a].x))
            second = set(inferred_bonds(self.symbols, wells[b].x))
            same_family = any(a in report["members"] and b in report["members"] for report in reports)
            connections.append(dict(wells=[a, b], saddle=point(step.saddle), same_conformer_family=same_family,
                                    perceived_bonds_formed=sorted(second-first), perceived_bonds_broken=sorted(first-second),
                                    global_height_eV=step.saddle.energy-ref,
                                    forward_barrier_eV=step.saddle.energy-wells[a].energy,
                                    reverse_barrier_eV=step.saddle.energy-wells[b].energy,
                                    mode=step.mode.tolist(), curvature_eV_A2_u=step.curvature,
                                    saddle_fmax_eV_A=step.fmax))
        return dict(symbols=list(self.symbols), masses_u=self.mass.tolist(),
                    reference_energy_eV=ref, global_cutoff_eV=None if np.isposinf(
                        global_cutoff) else global_cutoff,
                    local_cutoff_eV=None if np.isposinf(local_cutoff) else local_cutoff,
                    wells=[point(p) for p in wells], edges=connections,
                    reachable_wells=sorted(reachable), accepted_directions=accepted,
                    anchor_wells=sorted(anchors), expanded_wells=sorted(expanded),
                    remaining_wells=sorted(eligible(reachable)-expanded), trials=trials,
                    conformer_searches=reports, pending_conformer_links=link_queue,
                    conformer_settings=asdict(self.conf), max_pairs=self.max_pairs,
                    optimizer="Smite", optimizer_calls={k: v-initial_opt_calls[k] for k, v in self.optimizer_calls.items()},
                    explorer_energy_force_calls=self.calls-start_calls, native_qcinput=self.native,
                    curvature_polish_steps=self.curvature_polish_steps-start_polishes,
                    force_evaluations=None if self.native else self.calls-start_calls,
                    seed=seed, options=asdict(self.opt))


def read_xyz(filename):
    lines = Path(filename).read_text().splitlines()
    n = int(lines[0])
    rows = [line.split() for line in lines[2:2+n]]
    if len(rows) != n or any(len(row) < 4 for row in rows) or any(line.strip() for line in lines[2+n:]):
        raise ValueError(f"Expected a single complete XYZ frame: {filename}")
    return tuple(row[0] for row in rows), np.array([row[1:4] for row in rows], float)


def write_results(filename, result):
    dest = Path(filename)
    if dest.suffix.lower() != ".json":
        raise ValueError("--out must have the .json extension")
    xyz = dest.with_suffix(".xyz")
    lines = []

    def add(label, point):
        lines.extend((str(len(result["symbols"])), f"{label} E_eV={point['energy_eV']:.10f}"))
        for s, (x, y, z) in zip(result["symbols"], point["positions_A"]):
            lines.append(f"{s:3s} {x:16.9f} {y:16.9f} {z:16.9f}")
    for i, p in enumerate(result["wells"]):
        add(f"well {i}", p)
    for i, edge in enumerate(result["edges"]):
        add(f"TS {i} wells={edge['wells']}", edge['saddle'])
    data = json.dumps(result, indent=2, allow_nan=False)
    for path, content in ((xyz, "\n".join(lines)), (dest, data)):
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                prefix=f".{path.name}.", delete=False) as tmp:
            temp_path = Path(tmp.name)
            try:
                tmp.write(content+"\n")
            except BaseException:
                temp_path.unlink(missing_ok=True)
                raise
        try:
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def demo_energy_forces(symbols, positions):
    """Example callback. Analytic radial three-well model for exactly two atoms."""
    if len(symbols) != 2:
        raise ValueError("The demo potential is defined for two atoms")
    delta = positions[1]-positions[0]
    length = np.linalg.norm(delta)
    if length < 1e-10:
        raise SearchFailure("Coincident atoms in the demo potential")
    q = length-2.
    p = q*(q*q-1.)
    gradient = 5.4*p*(3*q*q-1.) * delta/length
    return 2.7*p*p, np.stack((gradient, -gradient))


def demo():
    """Exercise all three input modes on the radial three-well model."""
    def geom(r):
        return np.array([[-r/2, 0., 0.], [r/2, 0., 0.]])
    explorer = Explorer(("H", "H"), demo_energy_forces)
    a, i, b = (geom(r) for r in (1., 2., 3.))
    one = explorer.single_ended(a, bond_direction(a, [(0, 1, 1)]))
    two = explorer.two_ended(a, i)
    net = explorer.explore(a, paths=[[i, b]], trials_per_well=0, global_cutoff=0.41)
    for row in (one, two):
        if len(row.steps) != 1 or abs(row.steps[0].saddle.energy-0.4) > 1e-5:
            raise RuntimeError(f"Analytical barrier test failed: {row.issues}")
    if len(net['edges']) != 2 or len(net['reachable_wells']) != 3:
        raise RuntimeError("Three-well connectivity test failed")
    print("Analytic test: one-ended and two-ended barriers = 0.400000 eV; three wells, two saddles.")
    return net


def main():
    import re
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reactant", nargs="?")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--qcinput", help="JSON file containing a Smite qcinput dictionary")
    backend.add_argument(
        "--pes", help="Python module:function, with module on PYTHONPATH or in current directory")
    parser.add_argument("--product", action="append", default=[], metavar="XYZ")
    parser.add_argument("--intermediate", action="append", default=[], metavar="XYZ")
    parser.add_argument("--guide", action="append", default=[], metavar="XYZ")
    parser.add_argument("--drive", action="append", default=[], metavar="PAIRS",
                        help="a launch direction, e.g. '+1-2,-2-3' (stretch, compress); repeat for more")
    parser.add_argument("--global-cutoff", type=float, default=np.inf, help="eV relative to reference")
    parser.add_argument("--local-cutoff", type=float, default=np.inf, help="eV above the departing well")
    parser.add_argument("--reference-energy", type=float, help="absolute reference energy in eV")
    parser.add_argument("--launches", type=int, default=4, help="random launches per expanded well")
    parser.add_argument("--max-wells", type=int, default=12,
                        help="maximum number of wells expanded by launches")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-conformers", action="store_true",
                      help="connect only the supplied or discovered wells without conformer expansion")
    mode.add_argument("--conformers-only", action="store_true",
                        help="sample and relax the reactant conformers, then write the ensemble")
    parser.add_argument("--conf-retain", type=int, default=5,
                        help="retained members per family including the original")
    parser.add_argument("--conf-window", type=float, default=20.,
                        help="conformer retention window in kcal/mol above the family minimum")
    parser.add_argument("--conf-relaxations", type=int, default=40,
                        help="maximum trial relaxations per family, excluding the seed")
    parser.add_argument("--conf-population", type=int, default=5)
    parser.add_argument("--conf-generations", type=int, default=10)
    parser.add_argument("--max-pairs", type=int, default=6,
                        help="maximum endpoint conformer pairs attempted per segment")
    parser.add_argument("--max-conformer-links", type=int, default=32,
                        help="maximum explicit conformer interconversion bands per network")
    parser.add_argument("--images", type=int, default=11)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--masses", type=float, nargs="+", help="masses in u, in input order")
    parser.add_argument("--curvature-polish", action="store_true",
                        help="use the available Hessian to refine near-converged climbing images")
    parser.add_argument("--save-paths", action="store_true",
                        help="include image coordinates and energies in JSON for each trial")
    parser.add_argument("--out", help="JSON output path; a companion multi-frame XYZ is also written")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.demo:
        result = demo()
        if args.out:
            write_results(args.out, result)
        return
    if not (args.reactant and (args.qcinput or args.pes)):
        parser.error("Provide a reactant XYZ and --qcinput qc.json (or --pes module:function), or use --demo")
    if args.conformers_only and (args.product or args.intermediate or args.drive or args.guide):
        parser.error("--conformers-only takes one input geometry")
    if args.intermediate and len(args.product) > 1:
        parser.error("Ordered --intermediate wells accept at most one --product")
    if args.guide and (len(args.product) != 1 or args.intermediate):
        parser.error("--guide requires one reactant/product segment")
    if not args.conformers_only and not (args.product or args.intermediate) and not (args.launches or args.drive or args.max_conformer_links):
        parser.error("Reactant-only input needs a launch or an interconversion budget")
    output = Path(args.out or ("conformers.json" if args.conformers_only else "network.json"))
    if args.qcinput and Path(args.qcinput).resolve() == output.resolve():
        parser.error("Choose an output path different from --qcinput")
    input_files = [args.reactant, *args.product, *args.intermediate, *args.guide]
    if output.suffix.lower() != ".json" or not output.parent.is_dir():
        parser.error("--out must name a .json file in an existing directory")
    if output.with_suffix(".xyz").resolve() in {Path(file).resolve() for file in input_files}:
        parser.error("The companion XYZ would overwrite an input geometry")
    symbols, start = read_xyz(args.reactant)

    def coords(filename):
        other, x = read_xyz(filename)
        if other != symbols:
            raise ValueError(f"Atom count/order differs in {filename}")
        return x
    conf = ConformerOptions(seed=args.seed, window_kcal=args.conf_window, retain=args.conf_retain,
                            max_relaxations=args.conf_relaxations, population=args.conf_population,
                            generations=args.conf_generations, enabled=not args.no_conformers)
    settings = dict(masses=args.masses, options=Options(images=args.images, curvature_polish=args.curvature_polish), conformers=conf,
                    max_pairs=args.max_pairs)
    if args.qcinput:
        config = json.loads(Path(args.qcinput).read_text())
        if not isinstance(config, dict) or "qchem" not in config:
            parser.error("--qcinput expects the Smite dictionary containing the qchem key")
        engine = Explorer.from_smite(symbols, config, **settings)
    else:
        if ":" not in args.pes:
            parser.error("--pes format is module:function")
        module, name = args.pes.rsplit(":", 1)
        sys.path.insert(0, str(Path.cwd()))
        engine = Explorer(symbols, getattr(importlib.import_module(module), name), **settings)
    if args.conformers_only:
        ensemble = search_conformers(symbols, start, engine.minimum, options=conf)
        result = dict(symbols=list(symbols), optimizer="Smite", conformer_settings=asdict(conf),
                      wells=[dict(positions_A=c.x.tolist(), energy_eV=c.energy)
                             for c in ensemble.conformers],
                      edges=[], genes=ensemble.genes, statistics=ensemble.statistics, issues=ensemble.issues)
        write_results(output, result)
        print(f"{len(ensemble.conformers)} retained conformers in {output}")
        return
    anchors = [coords(file) for file in args.intermediate]
    paths = [[*anchors, coords(product)] for product in args.product] if args.product else [anchors] if anchors else []
    drives = []
    for expression in args.drive:
        changes = []
        for token in expression.split(","):
            m = re.fullmatch(r"([+-])(\d+)-(\d+)", token)
            if not m:
                parser.error("Use --drive='+1-2,-2-3' with one-based atom indices")
            changes.append((int(m[2])-1, int(m[3])-1, 1 if m[1] == "+" else -1))
        drives.append(changes)

    def directions(x):
        return (bond_direction(x, changes) for changes in drives)
    result = engine.explore(start, paths=paths, directions=directions if drives else None,
                            guides=[coords(file) for file in args.guide], seed=args.seed, trials_per_well=args.launches,
                            max_wells=args.max_wells, global_cutoff=args.global_cutoff, local_cutoff=args.local_cutoff,
                            reference_energy=args.reference_energy, save_paths=args.save_paths, max_conformer_links=args.max_conformer_links)
    write_results(output, result)
    print(f"{len(result['reachable_wells'])} reachable wells, "
          f"{len(set(d[2] for d in result['accepted_directions']))} accepted saddles, "
          f"{sum(not t['edges'] for t in result['trials'])} trials without a verified edge. "
          f"Results: {args.out or 'network.json'}")


if __name__ == "__main__":
    main()
