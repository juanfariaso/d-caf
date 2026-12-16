import numpy as np

from amuse.datamodel import Particles
from amuse.units import nbody_system, units

from dcaf.dcaf import DcafSystem
from dcaf.framework.starformation import StarFormationFramework


def _stars(number):
    stars = Particles(number)
    stars.mass = np.ones(number) | units.MSun
    stars.position = np.zeros((number, 3)) | units.parsec
    stars.velocity = np.zeros((number, 3)) | units.kms
    return stars


def test_instantaneous_schedule_promotes_its_first_event():
    framework = StarFormationFramework(_stars(2), star_formation_rate="infty")

    assert framework.get_next_formation_time() == 0 | units.Myr
    event = framework.extract_next_event()
    assert len(event) == 2
    assert framework.get_next_formation_time() is None


def test_validator_includes_the_promoted_first_event():
    framework = StarFormationFramework(_stars(2), star_formation_rate="infty")
    system = DcafSystem.__new__(DcafSystem)
    system.framework = framework
    system.converter = nbody_system.nbody_to_si(2 | units.MSun, 1 | units.parsec)
    system.dt_soft_eff = system.converter.to_si(2**-15 | nbody_system.time)

    system._validate_formation_schedule(2**-15 | nbody_system.time)


def test_empty_schedule_has_no_next_event():
    framework = StarFormationFramework(Particles(), star_formation_rate="infty")

    assert framework.get_next_formation_time() is None
