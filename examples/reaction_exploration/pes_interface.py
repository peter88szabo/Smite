"""Analytical peroxide torsional benchmark for the native Smite peslib interface.

Stretch and bend terms plus k(cos(phi)-cos(105 degrees))^2. Energies in this
function are eV and coordinates are Angstrom. This is a test potential.
"""
import numpy as np
from utils.constants import BOHR_TO_ANGSTROM, HARTREE_TO_EV


def dot(a, b):
    return np.sum(a*b, axis=-1)


def energy_surface(x):
    left = x[..., 0, :] - x[..., 1, :]
    right = x[..., 3, :] - x[..., 2, :]
    axis = x[..., 2, :] - x[..., 1, :]
    r1, r2, roo = [np.sqrt(dot(v, v)) for v in (left, right, axis)]
    axis = axis / roo[..., None]
    along1, along2 = dot(left, axis), dot(right, axis)
    u, v = left-along1[..., None]*axis, right-along2[..., None]*axis
    cosine = dot(u, v) / np.sqrt(dot(u, u)*dot(v, v))
    cos_bend = np.cos(np.deg2rad(100.))
    stretch = 8*((r1-.97)**2+(r2-.97)**2+(roo-1.46)**2)
    bend = 2*((along1/r1-cos_bend)**2+(-along2/r2-cos_bend)**2)
    return stretch + bend + 0.24*(cosine-np.cos(np.deg2rad(105.)))**2


class PESCalculator:
    def __init__(self, *, pes_dir, config):
        pass

    def coordinates(self, q, atoms):
        if tuple(atoms) != ("H", "O", "O", "H"):
            raise ValueError("The example requires the atom order H O O H")
        return np.asarray(q).reshape(4, 3)*BOHR_TO_ANGSTROM

    def energy(self, q, atoms):
        return energy_surface(self.coordinates(q, atoms))/HARTREE_TO_EV

    def force(self, q, atoms):
        x = self.coordinates(q, atoms)
        # Complex-step differentiation of the analytic model gives all 12 forces.
        directions = np.eye(12).reshape(12, 4, 3)
        grad = energy_surface(x+1e-24j*directions).imag/1e-24
        return -grad*(BOHR_TO_ANGSTROM/HARTREE_TO_EV)
