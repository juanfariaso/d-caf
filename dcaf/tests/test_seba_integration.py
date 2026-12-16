import os

import numpy as np
import pytest

from amuse.datamodel import Particles
from amuse.io import read_set_from_file
from amuse.units import constants
from amuse.units import nbody_system
from amuse.units import units

from dcaf.analysis.multiples import get_orbital_parameters
from dcaf.dcaf import DcafSystem
from dcaf.framework.starformation import StarFormationFramework
from dcaf.io.output import load_binary_events
from dcaf.utilities.parameters import get_default_configuration


pytestmark = pytest.mark.skipif(
    os.environ.get("DCAF_RUN_SEBA_TESTS") != "1",
    reason="Set DCAF_RUN_SEBA_TESTS=1 to run local SeBa worker integration tests.",
)


def test_massive_star_loses_mass_with_seba():
    seba = pytest.importorskip("amuse.community.seba.interface").SeBa()
    try:
        stars = Particles(1)
        stars.mass = 100 | units.MSun
        seba.particles.add_particles(stars)

        initial_mass = seba.particles.mass[0]
        seba.evolve_model(3 | units.Myr)

        assert seba.particles.mass[0] < initial_mass
    finally:
        seba.stop()


def test_single_active_star_syncs_seba_state_and_birth_time(tmp_path):
    pytest.importorskip("amuse.community.petar.interface")

    class Formation(StarFormationFramework):
        def form_stars(self, active_stars):
            return self.extract_next_event()

    stars = Particles(2)
    stars.mass = [100.0, 100.0] | units.MSun
    stars.radius = [10.0, 10.0] | units.RSun
    stars.position = [[-5.0, 0.0, 0.0], [5.0, 0.0, 0.0]] | units.parsec
    stars.velocity = np.zeros((2, 3)) | units.kms
    framework = Formation(
        stars,
        star_formation_rate=30 | (units.MSun / units.Myr),
        nstart=1,
    )

    converter = nbody_system.nbody_to_si(200 | units.MSun, 10 | units.parsec)
    config = get_default_configuration()
    config["petar"].number_of_workers = 1
    config["petar"].redirection = "file"
    config["petar"].dt_soft = 2**-8 | nbody_system.time

    system = DcafSystem(
        framework,
        config=config,
        converter=converter,
        output_folder=str(tmp_path),
        stellar_evolution=True,
        log_level="warning",
    )
    system.dt_out = 3 | units.Myr

    try:
        system.initialize_system()
        assert len(system.petar_code.particles) == 1

        initial_mass = system.target_stars[system.target_stars.is_active].mass[0]
        system.evolve_model(5.5 | units.Myr)
        active_stars = system.target_stars[system.target_stars.is_active]

        assert len(active_stars) == 1
        assert active_stars.mass[0] < initial_mass
        assert np.isclose(
            system.petar_code.particles.mass[0].value_in(units.MSun),
            active_stars.mass[0].value_in(units.MSun),
        )

        system.write_output()
        snapshot = read_set_from_file(tmp_path / "stars_001.amuse", format="amuse")
        assert len(snapshot) == 1
        assert snapshot.birth_time[0] > 0 | units.Myr
    finally:
        if system.seba_code is not None:
            system.seba_code.stop()
        if system.petar_code is not None:
            system.petar_code.stop()


def test_active_petar_binary_is_registered_with_seba(tmp_path):
    pytest.importorskip("amuse.community.petar.interface")

    class Formation(StarFormationFramework):
        def form_stars(self, active_stars):
            return self.extract_next_event()

    stars = Particles(2)
    stars.mass = [10.0, 9.0] | units.MSun
    stars.radius = [5.0, 5.0] | units.RSun
    separation = 0.001 | units.parsec
    relative_velocity = (constants.G * stars.mass.sum() / separation).sqrt()
    stars.position = [[0.0, 0.0, 0.0], [separation.value_in(units.parsec), 0.0, 0.0]] | units.parsec
    stars.velocity = [
        [0.0, (stars.mass[1] / stars.mass.sum() * relative_velocity).value_in(units.kms), 0.0],
        [0.0, (-stars.mass[0] / stars.mass.sum() * relative_velocity).value_in(units.kms), 0.0],
    ] | units.kms
    framework = Formation(
        stars,
        star_formation_rate=30 | (units.MSun / units.Myr),
        nstart=2,
    )

    converter = nbody_system.nbody_to_si(19 | units.MSun, 0.01 | units.parsec)
    config = get_default_configuration()
    config["petar"].number_of_workers = 1
    config["petar"].redirection = "file"
    config["petar"].dt_soft = 2**-8 | nbody_system.time

    system = DcafSystem(
        framework,
        config=config,
        converter=converter,
        output_folder=str(tmp_path),
        stellar_evolution=True,
        log_level="warning",
    )

    try:
        system.initialize_system()
        system._synchronize_seba_binaries()

        assert len(system.seba_code.binaries) == 1
        binary = system.seba_code.binaries[0]
        binary_key = binary.key
        assert {binary.child1.key, binary.child2.key} == set(
            system.petar_code.particles.key
        )

        system._synchronize_seba_binaries()
        assert system.seba_code.binaries[0].key == binary_key

        system.evolve_model(system.model_time + (0.0001 | units.Myr))

        assert len(system.seba_code.binaries) == 1
        assert system.seba_code.binaries[0].key == binary_key
        assert system.seba_code.binaries[0].age > 0 | units.Myr
        assert system.seba_code.model_time == system.model_time
    finally:
        if system.seba_code is not None:
            system.seba_code.stop()
        if system.petar_code is not None:
            system.petar_code.stop()


def test_binary_interaction_updates_resolved_orbit_from_seba(tmp_path):
    pytest.importorskip("amuse.community.petar.interface")

    class Formation(StarFormationFramework):
        def form_stars(self, active_stars):
            return self.extract_next_event()

    stars = Particles(2)
    stars.mass = [10.0, 8.0] | units.MSun
    stars.radius = [1.0, 1.0] | units.RSun
    separation = 3.0 | units.RSun
    relative_velocity = (constants.G * stars.mass.sum() / separation).sqrt()
    stars.position = [
        [
            (-stars.mass[1] / stars.mass.sum() * separation).value_in(units.parsec),
            0.0,
            0.0,
        ],
        [
            (stars.mass[0] / stars.mass.sum() * separation).value_in(units.parsec),
            0.0,
            0.0,
        ],
    ] | units.parsec
    stars.velocity = [
        [
            0.0,
            (stars.mass[1] / stars.mass.sum() * relative_velocity).value_in(
                units.kms
            ),
            0.0,
        ],
        [
            0.0,
            (-stars.mass[0] / stars.mass.sum() * relative_velocity).value_in(
                units.kms
            ),
            0.0,
        ],
    ] | units.kms
    framework = Formation(
        stars,
        star_formation_rate=30 | (units.MSun / units.Myr),
        nstart=2,
    )

    converter = nbody_system.nbody_to_si(18 | units.MSun, 0.01 | units.parsec)
    config = get_default_configuration()
    config["petar"].number_of_workers = 1
    config["petar"].redirection = "file"
    config["petar"].dt_soft = 2**-8 | nbody_system.time

    system = DcafSystem(
        framework,
        config=config,
        converter=converter,
        output_folder=str(tmp_path),
        stellar_evolution=True,
        log_level="warning",
    )
    system.dt_out = 2 | units.Myr

    try:
        system.initialize_system()

        class NoOpDynamics:
            def evolve_model(self, time):
                pass

        # This test isolates the SeBa-to-PeTar coordinate update. Evolving a
        # 3-Rsun binary directly with PeTar for one Myr is not a practical
        # regression-test timescale.
        system.code = NoOpDynamics()
        system.evolve_model(1 | units.Myr)

        assert len(system.seba_code.binaries) == 1
        seba_binary = system.seba_code.binaries[0]
        assert seba_binary.mass_transfer_type > 0

        resolved = system.petar_code.particles
        semi_major_axis, eccentricity, _, _, _ = get_orbital_parameters(
            resolved[0].position - resolved[1].position,
            resolved[0].velocity - resolved[1].velocity,
            resolved[0].mass,
            resolved[1].mass,
        )
        assert np.isclose(
            semi_major_axis.value_in(units.RSun),
            seba_binary.semi_major_axis.value_in(units.RSun),
            rtol=1.0e-6,
        )
        assert np.isclose(eccentricity, seba_binary.eccentricity, rtol=1.0e-6)

        events = load_binary_events(tmp_path)
        assert len(events) == 1
        assert events[0]["event_type"] == "orbit_update"
        assert events[0]["authority"] == "seba"
    finally:
        if system.seba_code is not None:
            system.seba_code.stop()
        if system.petar_code is not None:
            system.petar_code.stop()
