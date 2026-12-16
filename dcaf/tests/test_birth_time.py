from contextlib import nullcontext

import numpy as np

from amuse.datamodel import Particles
from amuse.io import read_set_from_file
from amuse.units import units

from dcaf.dcaf import DcafSystem


class _Logger:
    def timing(self, *args, **kwargs):
        return nullcontext()

    def info(self, *args, **kwargs):
        pass


class _Petar:
    def __init__(self):
        self.particles = Particles()
        self.model_time = 0 | units.Myr

    @property
    def potential_energy(self):
        return 0 | units.J


class _Framework:
    background_gas = None


def _new_system(target_stars, model_time):
    system = DcafSystem.__new__(DcafSystem)
    system.petar_code = _Petar()
    system.target_stars = target_stars
    system.model_time = model_time
    system.stellar_evolution = False
    system.logger = _Logger()
    system._DcafSystem__inject_new_stars_energy = lambda *args, **kwargs: 0 | units.J
    return system


def _target_stars():
    stars = Particles(2)
    stars.mass = [1.0, 2.0] | units.MSun
    stars.radius = [1.0, 1.0] | units.RSun
    stars.position = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]] | units.parsec
    stars.velocity = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]] | units.kms
    stars.is_active = False
    stars.birth_time = [-1.0, -1.0] | units.Myr
    return stars


def test_new_stars_record_birth_time_without_stellar_evolution():
    target_stars = _target_stars()
    system = _new_system(target_stars, 0.25 | units.Myr)

    system._add_new_stars(target_stars[1:2].copy())

    assert target_stars.birth_time[0] == -1.0 | units.Myr
    assert target_stars.birth_time[1] == 0.25 | units.Myr


def test_output_snapshot_preserves_birth_time(tmp_path):
    target_stars = _target_stars()
    target_stars.is_active = True
    target_stars.birth_time = [0.1, 0.25] | units.Myr
    system = _new_system(target_stars, 0.5 | units.Myr)
    system.output_folder = str(tmp_path)
    system.snapshot_basename = "stars_"
    system.framework = _Framework()
    system._DcafSystem__current_snapshot = 0
    system._energy_check = lambda: None
    system._write_energy_row = lambda: None
    system.petar_code.particles.add_particles(target_stars.copy())

    system.write_output()

    saved = read_set_from_file(tmp_path / "stars_000.amuse", format="amuse")
    assert np.allclose(saved.birth_time.value_in(units.Myr), [0.1, 0.25])
