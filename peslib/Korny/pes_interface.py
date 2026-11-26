"""Single-surface Korny PES. Smite coordinates, energies and forces are in atomic units."""
from pathlib import Path

import numpy as np

from korny.electronic import state_key
from korny.forcefield import ForceField
from korny.kernel_hamiltonian import KornyH
from korny.units import BOHR_A, HARTREE_EV

_NUMBERS = {"H": 1, "D": 1, "T": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9,
            "Si": 14, "P": 15, "S": 16, "Cl": 17, "Br": 35}


class PESCalculator:
    def __init__(self, pes_dir, config):
        if not config.get("korny_model"):
            raise ValueError("Set korny_model to the fitted Korny .npz checkpoint path")
        self.model = ForceField.load(
            Path(config["korny_model"]).expanduser().resolve(),
            dispersion=config.get("korny_dispersion", "off"),
            volumes=config.get("korny_volumes"),
            level=config.get("korny_level", "high"),
        )
        # The cached calculator owns one fixed surface for energies, forces and Hessians.
        charge = config.get("charge", 0)
        mult = config.get("multiplicity", 1)
        if isinstance(self.model, KornyH):
            self.charge, self.multiplicity = state_key(charge, mult)
            hamiltonian = self.model.model
            if hamiltonian.cnk.kind == "cn" and not (hamiltonian.aniso or hamiltonian.lr_disp):
                self.hessian = self._hessian
        else:
            self.charge, self.multiplicity = self.model.validate_state(charge, mult)
        self.last = None

    def _geometry(self, q, atoms):
        try:
            z = np.array([_NUMBERS[a] for a in atoms])
        except KeyError as exc:
            raise ValueError(f"Unsupported Korny element {exc.args[0]}") from exc
        if isinstance(self.model, KornyH):
            missing = sorted(set(z) - set(self.model.elements))
            if missing:
                raise ValueError(f"Korny-H checkpoint has no fitted energy offset for Z={missing}")
        return z, np.asarray(q, dtype=float).reshape(len(z), 3) * BOHR_A

    def _hessian(self, q, atoms):
        z, positions = self._geometry(q, atoms)
        return self.model.hessian(z, positions, charge=self.charge,
                                  multiplicity=self.multiplicity) * BOHR_A**2 / HARTREE_EV

    def _evaluate(self, q, atoms):
        q = np.asarray(q, dtype=float).reshape(-1)
        atoms = tuple(atoms)
        cached = self.last
        if cached is not None and atoms == cached[0] and np.array_equal(q, cached[1]):
            return cached[2]
        z, positions = self._geometry(q, atoms)
        energy, force = self.model.predict(z, positions, charge=self.charge,
                                           multiplicity=self.multiplicity)
        result = energy/HARTREE_EV, force.ravel()*(BOHR_A/HARTREE_EV)
        self.last = atoms, q.copy(), result
        return result

    def energy(self, q, atoms):
        return self._evaluate(q, atoms)[0]

    def force(self, q, atoms):
        return self._evaluate(q, atoms)[1].copy()
