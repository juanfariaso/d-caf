"""
D-CAF: Dynamic Cluster Assembly Framework
"""
from __future__ import annotations
import os
import shutil
import numpy as np

from amuse.datamodel import Particles
from amuse.units.constants import G
from amuse.units import units, nbody_system
from amuse.couple.bridge import Bridge
try: 
    from amuse.community.petar.interface import Petar
    PETAR_INSTALLED = True
except:
    print('Warning PeTar not installed, can not run simulations' )
    PETAR_INSTALLED = False

try: 
    from amuse.community.seba.interface import SeBa
    SEBA_INSTALLED = True
except:
    print('Warning SEBA not installed, can not initalize stellar evolution' )
    SEBA_INSTALLED = False

from amuse.io import write_set_to_file

from dcaf.utilities.parameters import get_default_configuration
from dcaf.utilities.logger import setup_logger
from dcaf.utilities.particles import get_key_positions
from dcaf.analysis.multiples import (
    find_binaries_for_seba,
    get_orbital_parameters,
)

from dcaf.io.restart import get_resume_state
from dcaf.io.output import (
    append_binary_event,
    append_merger_event,
    copy_merger_events,
    find_snapshot_files,
    get_output_lineage,
    get_output_folders,
    load_merger_events,
    SEBA_RESTART_CHECKPOINT_INTERVAL,
    write_resume_provenance,
    write_seba_restart_checkpoint,
)

# from dcaf.framework import StarFormationFramework  

class DcafSystem:
    def __init__(
        self,
        framework,# requires: target_stars, next_formation_time(), form_stars()
        config = None,
        converter = None,
        gas_code = None,
        track_background_gas_energy = True, 
        output_folder = "./dcaf_output/",
        log_level = 'debug',
        stars_per_worker = None,
        workers_step = 5,
        stellar_evolution = False,
        resume = False,
        approximate_binary_resume = False,
    ):
        base_output_folder = output_folder.rstrip("/")
        if base_output_folder == "":
            base_output_folder = "."
        self.base_output_folder = base_output_folder

        self.snapshot_basename = "stars_"
        reuse_empty_output_folder = False

        self.stellar_evolution = stellar_evolution
        self.approximate_binary_resume = approximate_binary_resume
        if self.stellar_evolution and not SEBA_INSTALLED:
            raise ImportError("SeBa not installed. We can not start stellar evolution")

        self.resume = resume
        if self.resume:
            folders = get_output_folders(base_output_folder)
            latest_folder = folders[-1]
            latest_snapshots = find_snapshot_files(
                source_folder=latest_folder,
                snapshot_basename=self.snapshot_basename,
            )

            if len(latest_snapshots) > 0:
                seg = len(folders)
                self.resume_source_folder = latest_folder
                self._resume_branch_folder = latest_folder
                self.output_folder = f"{base_output_folder}_{seg}"
            else:
                if len(folders) < 2:
                    raise FileNotFoundError(
                        f"No previous data to resume in '{base_output_folder}'."
                    )
                previous_folder = folders[-2]
                previous_snapshots = find_snapshot_files(
                    source_folder=previous_folder,
                    snapshot_basename=self.snapshot_basename,
                )
                if len(previous_snapshots) == 0:
                    raise FileNotFoundError(
                        "Found two consecutive empty output folders: "
                        f"'{previous_folder}' and '{latest_folder}'."
                        " Please check, and remove folders with no snapshots."
                    )
                seg = len(folders) - 1
                self.resume_source_folder = previous_folder
                self._resume_branch_folder = previous_folder
                self.output_folder = latest_folder
                reuse_empty_output_folder = True
        else:
            seg = 0
            self.output_folder = base_output_folder

        #where to get the old data
        if not self.resume:
            self.resume_source_folder = None
            self._resume_branch_folder = None

        self.config = config or get_default_configuration()
        self.workers_step = workers_step # how many workers to increase

        self.framework = framework

        self.dt_out = 0.5 | units.Myr   # TODO: move to config
        self.__current_snapshot = 0
        self.stars_per_worker = stars_per_worker
        self._current_workers = None

        # I will move this inside dcaf_output in the future..
        self.gas_code = gas_code
        if self.framework.background_gas:
            self.gas_code = self.framework.background_gas
            if seg == 0:
                self.gas_code.logfilename = "background_gas.dat"
            else:
                self.gas_code.logfilename = f"background_gas_{seg}.dat"

        if reuse_empty_output_folder:
            log_file = os.path.join(self.output_folder, "dcaf.log")
            failed_log_file = os.path.join(self.output_folder, "dcaf.log.failed")
            if os.path.exists(log_file):
                shutil.copyfile(log_file, failed_log_file)

        self.logger = setup_logger(self.output_folder,log_level)
        # Converter: use provided one or derive from framework target stars
        stars0 = framework.target_stars
        if len(stars0) < 2:
            raise ValueError('Framework target stars must have at least two \
            particles')
        if converter is None:
            converter = nbody_system.nbody_to_si(stars0.total_mass(),\
                    stars0.virial_radius())
        self.converter = converter

        # Runtime state
        self.target_stars = stars0
        self.model_time = None

        # Codes 
        self.petar_code = None
        self.seba_code = None
        self.bridge_code = None
        self.code = None
        self._seba_binary_registry = {}

        # Particle channel
        self._channel_code_to_mem = None

        self.dt_soft_eff = None

        # Energy checks
        self._total_energy = [0 |units.J,0 | units.J]  # [previous, current]
        # Energy components for the stars
        # [Tstars, Ustars_self, U_stars_gas]
        self._energy_components = [0 | units.J]*3
        # Cumulative individual energy budgets
        # [ E_new_stars, E_SE, E_gas_evol, E_binaries ]
        self._energy_budgets = [0 | units.J]*4
        self._energy_header_written = False
        # last step, cumulative
        self._energy_errors = [0, 0]
        self._gas_tracker = None
        self._last_energy_check = None
        self.track_background_gas_energy = track_background_gas_energy

    @property
    def formed_stars(self):
        """
        Return the active stars.

        self.target_stars contain all stars that will be in the simulation.
        This function just make it return the ones that have already formed and
        are updated by the evolving codes.
        Before giving th stars, we synchornize the active stars with the ones in
        the codes.
        """
        active_mask = self.target_stars.is_active

        if self.petar_code is not None:
            self.update_formed_stars()

        return self.target_stars[active_mask]

    def update_formed_stars(self):
        with self.logger.timing('[UPDATING STARS] ********************'):
            active_mask = self.target_stars.is_active
            active_stars = self.target_stars[active_mask]
            code_stars = self.petar_code.particles

            assert len(active_stars) == len(code_stars), (
                "[DCAF][SYNC] Active target stars and PeTar particles have "
                f"different lengths: {len(active_stars)} != {len(code_stars)}"
            )

            indices = get_key_positions(code_stars, active_stars.key)
            code_match = code_stars[indices]

            active_stars.x = code_match.x
            active_stars.y = code_match.y
            active_stars.z = code_match.z
            active_stars.vx = code_match.vx
            active_stars.vy = code_match.vy
            active_stars.vz = code_match.vz

            self.target_stars.collection_attributes.code_time = self.petar_code.model_time

    def initialize_system(self):
        """Instantiate PeTar and, if present, Bridge. Also add initial stars,
        or resume from the latest saved snapshot if self.resume is True.
        """
        if not PETAR_INSTALLED:
            print('PeTar not installed. System not initialized')
            return

        with self.logger.timing('[DCAF] Initializing system *********************'):
            # validate dt_soft
            dt_soft = self.config["petar"].dt_soft
            if dt_soft is None:
                raise ValueError('dt_soft must be provided in this implemenation')

            if not (
                dt_soft.unit == nbody_system.time and
                np.isclose(
                    np.log2(dt_soft.value_in(nbody_system.time)),
                    round(np.log2(dt_soft.value_in(nbody_system.time))),
                    atol=1e-12
                )
            ):
                raise ValueError(
                    "[DCAF] dt_soft must be in nbody_system.time units and an "
                    "exact power of 2."
                )

            self.dt_soft_eff = self.converter.to_si(dt_soft)

            # fresh runs need a valid formation schedule
            if not self.resume:
                self._validate_formation_schedule(dt_soft)

            with self.logger.timing('Initializing PeTar'):
                self._setup_petar()

            stars = self.target_stars
            if not hasattr(stars, "birth_time"):
                stars.birth_time = -np.ones(len(stars)) | units.Myr

            if self.stellar_evolution:
                with self.logger.timing('Initializing SeBa'):
                    self._setup_seba()

                    if not hasattr(stars, "initial_mass"):
                        stars.initial_mass = stars.mass.copy()

                    if not hasattr(stars, "stellar_type"):
                        stars.stellar_type = np.zeros(len(stars)) | units.stellar_type

                    if not hasattr(stars, "relative_age"):
                        stars.relative_age = np.zeros(len(stars)) | units.Myr

                    if not hasattr(stars, "relative_mass"):
                        stars.relative_mass = np.zeros(len(stars)) | units.MSun

                    if not hasattr(stars, "core_mass"):
                        stars.core_mass = np.zeros(len(stars)) | units.MSun

                    if not hasattr(stars, "COcore_mass"):
                        stars.COcore_mass = np.zeros(len(stars)) | units.MSun

                    if not hasattr(stars, "in_seba"):
                        stars.in_seba = np.zeros(len(stars), dtype=bool)

                    if not hasattr(stars, "is_merged"):
                        stars.is_merged = np.zeros(len(stars), dtype=bool)

                    if not hasattr(stars, "merged_into"):
                        stars.merged_into = np.full(
                            len(stars),
                            np.iinfo(np.uint64).max,
                            dtype=np.uint64,
                        )

                    if not hasattr(stars, "merger_time"):
                        stars.merger_time = -np.ones(len(stars)) | units.Myr

            # Make sure output directory exists
            os.makedirs(self.output_folder, exist_ok=True)

            # ------------------------------------------------------------
            # Resume branch
            # ------------------------------------------------------------
            if self.resume:
                if self.stellar_evolution:
                    output_folders = get_output_folders(self.base_output_folder)
                    checkpoint_lineage = get_output_lineage(
                        output_folders, self._resume_branch_folder
                    )
                    state = get_resume_state(
                        framework=self.framework,
                        snapshot_basename=self.snapshot_basename,
                        checkpoint_lineage=checkpoint_lineage,
                        approximate_binary_resume=self.approximate_binary_resume,
                    )
                else:
                    state = get_resume_state(
                        framework=self.framework,
                        source_folder=self.resume_source_folder,
                        snapshot_basename=self.snapshot_basename,
                    )
                self.resume_source_folder = state["source_folder"]

                self.logger.info(
                    f"[DCAF] Resume source folder: {state['source_folder']}"
                )

                stars = state["stars"]
                self.model_time = state["model_time"]
                snapshot_index = state["snapshot_index"]

                self.logger.info(
                    f"[DCAF] Resuming from snapshot {snapshot_index:03d} "
                    f"at {self.model_time.in_(units.Myr)}"
                )
                for error in state.get("checkpoint_errors", []):
                    self.logger.warning(
                        "[DCAF][SEBA] Ignored invalid restart checkpoint: "
                        + error
                    )

                merger_events = load_merger_events(
                    self.resume_source_folder, self.model_time
                )
                self.target_stars.is_active = True
                self._replay_merger_events(merger_events)
                copy_merger_events(
                    self.resume_source_folder,
                    self.output_folder,
                    model_time=self.model_time,
                )

                active_mask = self.target_stars.is_active
                active_target_stars = self.target_stars[active_mask]
                assert len(active_target_stars) == len(stars), (
                    "[DCAF][RESUME] Active target stars and resumed stars have "
                    f"different lengths: {len(active_target_stars)} != {len(stars)}. "
                    "Check merger event persistence."
                )

                # copy the framework target stars (original) to the current set.
                # note that both should point to the same set which is the 
                # authoritative copy.
                target_keys = np.asarray(self.target_stars.key).copy()
                for event in merger_events:
                    target_keys[event["consumed_index"]] = event["consumed_key"]
                    target_keys[event["survivor_index"]] = event["survivor_key"]
                target_keys[active_mask] = stars.key
                self.target_stars = self.target_stars.copy_to_new_particles(
                    keys=target_keys
                )
                self.framework.target_stars = self.target_stars

                # the resume stars are the old state stars
                # so now we update the properties of the framework target stars
                # with the advanced stored set.
                resume_match = stars

                active_target_stars = self.target_stars[self.target_stars.is_active]
                resume_positions = get_key_positions(
                    resume_match, active_target_stars.key
                )
                resume_match = resume_match[resume_positions]

                active_target_stars.x = resume_match.x
                active_target_stars.y = resume_match.y
                active_target_stars.z = resume_match.z
                active_target_stars.vx = resume_match.vx
                active_target_stars.vy = resume_match.vy
                active_target_stars.vz = resume_match.vz
                active_target_stars.mass = resume_match.mass

                if hasattr(stars, "radius"):
                    active_target_stars.radius = resume_match.radius

                if hasattr(stars, "birth_time"):
                    active_target_stars.birth_time = resume_match.birth_time

                if self.stellar_evolution:
                    required_attrs = (
                        "birth_time",
                        "initial_mass",
                        "in_seba",
                        "stellar_type",
                        "relative_age",
                        "relative_mass",
                        "core_mass",
                        "COcore_mass",
                    )
                    missing = [
                        name for name in required_attrs if not hasattr(stars, name)
                    ]
                    if missing:
                        raise ValueError(
                            "Resume with stellar evolution requires snapshots "
                            "to contain SeBa restart fields. Missing: "
                            + ", ".join(missing)
                        )

                    active_target_stars.initial_mass = resume_match.initial_mass
                    active_target_stars.in_seba = resume_match.in_seba
                    active_target_stars.stellar_type = resume_match.stellar_type
                    active_target_stars.relative_age = resume_match.relative_age
                    active_target_stars.relative_mass = resume_match.relative_mass
                    active_target_stars.core_mass = resume_match.core_mass
                    active_target_stars.COcore_mass = resume_match.COcore_mass

                self.petar_code.particles.add_particles(active_target_stars.copy())

                if self.stellar_evolution:
                    self.seba_code.evolve_model(self.model_time)
                    self.seba_code.particles.add_particles(active_target_stars.copy())
                    checkpoint = state["seba_checkpoint"]
                    binary_records = checkpoint["binary_records"]
                    if binary_records and not self.approximate_binary_resume:
                        raise RuntimeError(
                            "[DCAF][SEBA] Strict resume selected a checkpoint "
                            "with active binaries."
                        )
                    if binary_records:
                        restored_binaries = Particles(len(binary_records))
                        component_keys = np.asarray(
                            [record["component_keys"] for record in binary_records],
                            dtype=np.uint64,
                        )
                        if component_keys.shape != (len(binary_records), 2):
                            raise ValueError(
                                "[DCAF][SEBA] Invalid component keys in restart "
                                "checkpoint."
                            )
                        if len(np.unique(component_keys)) != component_keys.size:
                            raise ValueError(
                                "[DCAF][SEBA] Restart checkpoint reuses a binary "
                                "component."
                            )
                        primary_positions = get_key_positions(
                            self.seba_code.particles, component_keys[:, 0]
                        )
                        companion_positions = get_key_positions(
                            self.seba_code.particles, component_keys[:, 1]
                        )
                        restored_binaries.child1 = list(
                            self.seba_code.particles[primary_positions]
                        )
                        restored_binaries.child2 = list(
                            self.seba_code.particles[companion_positions]
                        )
                        restored_binaries.semi_major_axis = [
                            record["semi_major_axis_au"]
                            for record in binary_records
                        ] | units.AU
                        restored_binaries.eccentricity = np.asarray(
                            [record["eccentricity"] for record in binary_records]
                        )
                        added_binaries = self.seba_code.binaries.add_particles(
                            restored_binaries
                        )
                        for binary in added_binaries:
                            pair = tuple(
                                sorted(
                                    (int(binary.child1.key), int(binary.child2.key))
                                )
                            )
                            position = np.where(
                                np.all(component_keys == pair, axis=1)
                            )[0]
                            if len(position) != 1:
                                raise RuntimeError(
                                    "[DCAF][SEBA] Could not match a restored binary "
                                    "to its checkpoint record."
                                )
                            record = binary_records[position[0]]
                            self._seba_binary_registry[pair] = {
                                "seba_binary_key": int(binary.key),
                                "semi_major_axis": record["semi_major_axis_au"]
                                | units.AU,
                                "eccentricity": record["eccentricity"],
                            }
                        self.logger.warning(
                            "[DCAF][SEBA] Approximate binary resume recreated "
                            f"{len(binary_records)} SeBa binaries from a checkpoint. "
                            "Their internal SeBa binary-evolution state was reset."
                        )
                    write_resume_provenance(
                        self.output_folder,
                        self.resume_source_folder,
                        snapshot_index,
                        (
                            "approximate_binary"
                            if self.approximate_binary_resume
                            else "strict"
                        ),
                    )

                # disable formation. We assume star formation is over in the
                # resume case.
                # TODO: Make resume branch to work during formation.
                self.framework.formation_sequence = []
                self.framework.formation_times = []
                self.framework._StarFormationFramework__next_formation_time = None
                self.framework._StarFormationFramework__next_stars = None

                self.__current_snapshot = snapshot_index + 1

            # ------------------------------------------------------------
            # Fresh initialization branch
            # ------------------------------------------------------------
            else:
                # get first formation event
                tnext = self.framework.get_next_formation_time()
                if tnext is None:
                    raise Exception('No formation events in framework')

                tnext = self._ceil_to_block(tnext)
                newstars = self.framework.form_stars(Particles())

                self.model_time = tnext
                if self.stellar_evolution:
                    # get seba into the same time as the rest
                    # note that on petar we do this by setting its initial time
                    # to model time. Here we just advance an empty seba
                    self.seba_code.evolve_model(self.model_time)
                self._add_new_stars(newstars)

            # ------------------------------------------------------------
            # Common tail
            # ------------------------------------------------------------
            self.dt_soft_eff = self.petar_code.parameters.dt_soft
            self.logger.info(
                '[DCAF] effective dt_soft changed from'
                f' {self.config["petar"].dt_soft}'
                f' {self.converter.to_nbody(self.dt_soft_eff)}'
                f' ({self.dt_soft_eff.in_(units.Myr)})'
            )

            if abs(
                self.converter.to_nbody(self.dt_soft_eff)
                - self.config["petar"].dt_soft
            ) > 1e-15 | nbody_system.time:
                raise Exception(
                    '[DCAF] effective dt_soft changed from'
                    f' {self.config["petar"].dt_soft}'
                    f' {self.converter.to_nbody(self.dt_soft_eff)}'
                    ' This may happened if dt_soft was not provided in nbody'
                    ' units'
                )

            self.petar_code.parameters.begin_time = self.model_time

            # also advance background gas
            if self.gas_code:
                self.logger.info(
                    '[DCAF] [BGAS] evolved to '
                    f'{self.model_time.in_(units.Myr)}'
                )
                self.gas_code.evolve_model(self.model_time)

            # If on resume and after star formation finish, we decide if we
            # still need the gas, if not we turn it off
            if (
                self.gas_code is not None
                and self.framework.get_next_formation_time() is None
                and hasattr(self.gas_code, "is_gas_relevant")
            ):
                if not self.gas_code.is_gas_relevant(self.formed_stars):
                    self._turn_off_gas()

            # initialize bridge
            if self.gas_code is not None:
                n_timestep = 1
                self._setup_bridge()
                self.bridge_code.time = self.model_time

                self.logger.info(
                    '[DCAF] [BRIDGE] setup with effective time-step: '
                    f'{(self.dt_soft_eff * n_timestep).in_(units.Myr)}'
                )

                self.bridge_code.add_system(self.petar_code, (self.gas_code,), False)
                self.bridge_code.add_system(self.gas_code,)

                if self.track_background_gas_energy:
                    self._gas_tracker = GasEnergyTracker(self)
                    self.bridge_code.add_system(self._gas_tracker)

                self.code = self.bridge_code
            else:
                self.logger.info(
                    '[DCAF][BRIDGE] no BGAS found. Evolving only with PeTar'
                )
                self.bridge_code = None
                self.code = self.petar_code

        # only write initial output for fresh runs
        if not self.resume:
            self.write_output()

    # --- setup helpers -----------------------------------------------------
    def _setup_petar(self,nworkers = None):
        """Initialize PeTar. No particles are added here.
            nworkers: if not given, is retrieved from config
        """
        cfg = self.config["petar"]
        if nworkers is None:
            nworkers = cfg.number_of_workers
        self.petar_code = Petar(self.converter,mode = 'gpu',
                                redirection = cfg.redirection,
                                number_of_workers = nworkers )
        self._current_workers = nworkers

        self.petar_code.parameters.theta = cfg.theta
        self.petar_code.parameters.r_bin = cfg.r_bin
        self.petar_code.parameters.r_out = cfg.r_out 
        self.petar_code.parameters.dt_soft = cfg.dt_soft


    def _setup_seba(self):
        """
        Initialize SeBa. No particles are added here.
        """

        if "stellar_evolution" not in self.config:
            raise ValueError(
                "stellar_evolution=True requires a 'stellar_evolution' "
                "configuration block."
            )

        self.seba_code = SeBa()

        cfg = self.config["stellar_evolution"]
        self.seba_code.parameters.metallicity = cfg.metallicity

    def _synchronize_seba_binaries(self):
        """
        [DOCS-REVIEW] Synchronize persistent SeBa binaries with PeTar pairs.

        The binary finder provides current pair membership and orbital
        properties. Existing pairs keep their SeBa binary records; only newly
        identified pairs receive new records.
        """
        identified_binaries = find_binaries_for_seba(self.petar_code.particles)
        component_keys = identified_binaries["component_keys"]
        pair_keys = [
            tuple(int(component_key) for component_key in pair)
            for pair in component_keys
        ]
        if len(pair_keys) != len(set(pair_keys)):
            raise RuntimeError("[DCAF][SEBA] Duplicate identified binary pairs.")

        identified_pairs = set(pair_keys)
        registered_pairs = set(self._seba_binary_registry)
        missing_pairs = registered_pairs - identified_pairs
        if missing_pairs:
            removed_binary_keys = [
                self._seba_binary_registry[pair]["seba_binary_key"]
                for pair in missing_pairs
            ]
            removed_positions = get_key_positions(
                self.seba_code.binaries, removed_binary_keys
            )
            self.seba_code.binaries.remove_particles(
                self.seba_code.binaries[removed_positions]
            )
            for pair in missing_pairs:
                del self._seba_binary_registry[pair]

        new_indices = [
            i for i, pair in enumerate(pair_keys)
            if pair not in self._seba_binary_registry
        ]
        if new_indices:
            new_binaries = Particles(len(new_indices))
            new_component_keys = component_keys[new_indices]
            primary_positions = get_key_positions(
                self.seba_code.particles, new_component_keys[:, 0]
            )
            companion_positions = get_key_positions(
                self.seba_code.particles, new_component_keys[:, 1]
            )
            new_binaries.child1 = list(self.seba_code.particles[primary_positions])
            new_binaries.child2 = list(
                self.seba_code.particles[companion_positions]
            )
            new_binaries.semi_major_axis = identified_binaries[
                "semi_major_axes"
            ][new_indices]
            new_binaries.eccentricity = identified_binaries["eccentricities"][
                new_indices
            ]
            added_binaries = self.seba_code.binaries.add_particles(new_binaries)
            for binary in added_binaries:
                pair = tuple(sorted((int(binary.child1.key), int(binary.child2.key))))
                if pair not in identified_pairs:
                    raise RuntimeError(
                        "[DCAF][SEBA] SeBa created an unidentified binary pair."
                    )
                if pair in self._seba_binary_registry:
                    raise RuntimeError(
                        "[DCAF][SEBA] Duplicate SeBa binary registry entry."
                    )
                pair_index = pair_keys.index(pair)
                self._seba_binary_registry[pair] = {
                    "seba_binary_key": int(binary.key),
                    "semi_major_axis": identified_binaries["semi_major_axes"][
                        pair_index
                    ],
                    "eccentricity": identified_binaries["eccentricities"][
                        pair_index
                    ],
                }

        binary_states = {}
        for i, pair in enumerate(component_keys):
            child_positions = get_key_positions(
                self.petar_code.particles, pair
            )
            child1, child2 = self.petar_code.particles[child_positions]
            total_mass = child1.mass + child2.mass
            key = pair_keys[i]
            registry_state = self._seba_binary_registry[key]
            binary_position = get_key_positions(
                self.seba_code.binaries, [registry_state["seba_binary_key"]]
            )
            seba_binary = self.seba_code.binaries[binary_position[0]]
            seba_component_positions = get_key_positions(
                self.seba_code.particles, key
            )
            seba_child1, seba_child2 = self.seba_code.particles[
                seba_component_positions
            ]
            relative_position = child1.position - child2.position
            relative_velocity = child1.velocity - child2.velocity
            position_values = relative_position.value_in(units.m)
            velocity_values = relative_velocity.value_in(units.m / units.s)
            separation = np.linalg.norm(position_values)
            angular_momentum = np.cross(position_values, velocity_values)
            angular_momentum_norm = np.linalg.norm(angular_momentum)
            if separation == 0 or angular_momentum_norm == 0:
                raise RuntimeError(
                    "[DCAF][SEBA] Can not preserve the orbital geometry of a "
                    "degenerate binary."
                )

            gravitational_parameter = (
                G * total_mass
            ).value_in(units.m**3 / units.s**2)
            eccentricity_vector = (
                (np.dot(velocity_values, velocity_values)
                 - gravitational_parameter / separation) * position_values
                - np.dot(position_values, velocity_values) * velocity_values
            ) / gravitational_parameter
            eccentricity = np.linalg.norm(eccentricity_vector)
            angular_momentum_direction = angular_momentum / angular_momentum_norm
            if eccentricity > 1.0e-10:
                periapsis_direction = eccentricity_vector / eccentricity
            else:
                periapsis_direction = position_values / separation
            transverse_direction = np.cross(
                angular_momentum_direction, periapsis_direction
            )
            transverse_direction /= np.linalg.norm(transverse_direction)
            true_anomaly = np.arctan2(
                np.dot(position_values, transverse_direction),
                np.dot(position_values, periapsis_direction),
            )
            binary_states[key] = {
                "position": (
                    child1.mass * child1.position + child2.mass * child2.position
                ) / total_mass,
                "velocity": (
                    child1.mass * child1.velocity + child2.mass * child2.velocity
                ) / total_mass,
                "binding_energy": -G * child1.mass * child2.mass / (
                    2 * registry_state["semi_major_axis"]
                ),
                "relative_position": relative_position,
                "relative_velocity": relative_velocity,
                "semi_major_axis": registry_state["semi_major_axis"],
                "eccentricity": registry_state["eccentricity"],
                "masses": (seba_child1.mass, seba_child2.mass),
                "binary_type": seba_binary.binary_type,
                "mass_transfer_type": seba_binary.mass_transfer_type,
                "petar_semi_major_axis": identified_binaries["semi_major_axes"][i],
                "petar_eccentricity": identified_binaries["eccentricities"][i],
                "petar_orbit_changed": (
                    not np.isclose(
                        identified_binaries["semi_major_axes"][i].value_in(units.AU),
                        registry_state["semi_major_axis"].value_in(units.AU),
                        rtol=1.0e-8,
                        atol=0.0,
                    )
                    or not np.isclose(
                        identified_binaries["eccentricities"][i],
                        registry_state["eccentricity"],
                        rtol=1.0e-8,
                        atol=1.0e-10,
                    )
                ),
                "periapsis_direction": periapsis_direction,
                "transverse_direction": transverse_direction,
                "true_anomaly": true_anomaly,
            }
        return binary_states

    def _replay_merger_events(self, merger_events):
        """
        [DOCS-REVIEW] Restore inactive merger components before resume matching.
        """
        for event in merger_events:
            consumed_index = event["consumed_index"]
            survivor_index = event["survivor_index"]
            if not (0 <= consumed_index < len(self.target_stars)):
                raise ValueError("Merger event consumed_index is outside target_stars.")
            if not (0 <= survivor_index < len(self.target_stars)):
                raise ValueError("Merger event survivor_index is outside target_stars.")

            consumed = self.target_stars[consumed_index]
            consumed.is_active = False
            consumed.in_seba = False
            consumed.is_merged = True
            consumed.merged_into = np.uint64(event["survivor_key"])
            consumed.merger_time = event["time_myr"] | units.Myr

    def _handle_seba_mergers(self, binary_states):
        """
        [DOCS-REVIEW] Remove SeBa-merged components from the resolved system.
        """
        for binary_key, state in binary_states.items():
            component_positions = get_key_positions(
                self.seba_code.particles, list(binary_key)
            )
            components = self.seba_code.particles[component_positions]
            zero_mass = components.mass == (0 | units.MSun)
            if not np.any(zero_mass):
                continue
            if np.count_nonzero(zero_mass) != 1:
                raise RuntimeError(
                    "[DCAF][SEBA] A merged binary must have exactly one "
                    "zero-mass component."
                )

            consumed = components[zero_mass][0]
            survivor = components[~zero_mass][0]
            consumed_key = int(consumed.key)
            survivor_key = int(survivor.key)

            target_positions = get_key_positions(
                self.target_stars, [consumed_key, survivor_key]
            )
            consumed_target = self.target_stars[
                target_positions[0]:target_positions[0] + 1
            ]
            survivor_target = self.target_stars[
                target_positions[1]:target_positions[1] + 1
            ]
            if not consumed_target.is_active[0] or not survivor_target.is_active[0]:
                raise RuntimeError(
                    "[DCAF][SEBA] Merger components must both be active."
                )

            petar_positions = get_key_positions(
                self.petar_code.particles, [consumed_key, survivor_key]
            )
            seba_binaries = self.seba_code.binaries
            matching_binaries = [
                i for i, binary in enumerate(seba_binaries)
                if {int(binary.child1.key), int(binary.child2.key)} == set(binary_key)
            ]
            if len(matching_binaries) > 1:
                raise RuntimeError(
                    "[DCAF][SEBA] Duplicate SeBa binary records for merger."
                )
            registry_state = self._seba_binary_registry.pop(
                binary_key, None
            )
            if registry_state is None:
                raise RuntimeError(
                    "[DCAF][SEBA] Merged binary is missing from the registry."
                )
            if (
                matching_binaries
                and int(seba_binaries[matching_binaries[0]].key)
                != registry_state["seba_binary_key"]
            ):
                raise RuntimeError(
                    "[DCAF][SEBA] Registry key does not match the SeBa binary."
                )

            consumed_target.is_active = False
            consumed_target.in_seba = False
            consumed_target.is_merged = True
            consumed_target.merged_into = np.uint64(survivor_key)
            consumed_target.merger_time = self.model_time
            consumed_target.mass = 0 | units.MSun
            survivor_target.position = state["position"]
            survivor_target.velocity = state["velocity"]

            consumed_petar = self.petar_code.particles[
                petar_positions[0]:petar_positions[0] + 1
            ]
            survivor_petar = self.petar_code.particles[
                petar_positions[1]:petar_positions[1] + 1
            ]
            survivor_petar.position = state["position"]
            survivor_petar.velocity = state["velocity"]
            self.petar_code.particles.remove_particles(consumed_petar)

            if matching_binaries:
                self.seba_code.binaries.remove_particles(
                    seba_binaries[matching_binaries]
                )
            self.seba_code.particles.remove_particles(consumed.as_set())

            self._energy_budgets[3] += state["binding_energy"]
            append_merger_event(
                self.output_folder,
                {
                    "time_myr": float(self.model_time.value_in(units.Myr)),
                    "consumed_key": consumed_key,
                    "survivor_key": survivor_key,
                    "consumed_index": int(target_positions[0]),
                    "survivor_index": int(target_positions[1]),
                    "binding_energy_joule": float(
                        state["binding_energy"].value_in(units.J)
                    ),
                },
            )
            self.logger.info(
                "[DCAF][SEBA] Merged "
                f"{consumed_key} into {survivor_key} at "
                f"{self.model_time.in_(units.Myr)}"
            )

    def _setup_bridge(self):
        cfg = self.config["bridge"]
        if cfg.timestep is None:
            timestep = self.dt_soft_eff
        else:
            timestep = cfg.timestep


        self.bridge_code = Bridge(timestep = timestep,
                                  use_threading=cfg.use_threading,
                                  verbose=cfg.verbose)

    def setup_gas(self):
        # TODO: add setup gas routine to StarFormationFramework
        #   I think we dont need this with the current implementation
        pass


    # -- helpers for the restart --------------------------------------------

    def _rebuild_system(self, nworkers):
        """
        Stop current PeTar, create a new instance with nworkers, and re-attach
        it (and Bridge if present) with the existing particles and model_time.
        """
        # grab current state
        old_petar = self.petar_code
        stars     = old_petar.particles.copy()
        t_now     = old_petar.model_time

        # stop old instance
        old_petar.stop()
        if self.bridge_code :
            self.bridge_code.stop()

        # update config so future calls know the current worker count
        # self.config["petar"].number_of_workers = nworkers

        # build new PeTar with same converter/params but new worker count
        self.logger.info(f"[DCAF][SCALING] Rebuilding PeTar with {nworkers} workers")
        self._setup_petar(nworkers = nworkers)  # uses self.config["petar"]

        # restore particles and time
        self.petar_code.particles.add_particles(stars)
        self.petar_code.model_time = t_now
        self.petar_code.parameters.begin_time = t_now

        # rebuild Bridge if we have gas; otherwise just use PeTar directly
        if getattr(self, "gas_code", None) is not None:
            self._setup_bridge()
            self.bridge_code.add_system(self.petar_code, (self.gas_code,), False)
            self.bridge_code.add_system(self.gas_code)
            # if you later have an observer/tracker, re-add it here as well
            if self.track_background_gas_energy:
                self.bridge_code.add_system( self._gas_tracker )
            self.code = self.bridge_code
            self.code.model_time = self.model_time
            self.logger.info("[DCAF][SCALING] Bridge rebuilt after PeTar rescale")
        else:
            self.bridge_code = None
            self.code = self.petar_code


    # --- main loop ---------------------------------------------------------

    def evolve_model(self, t_end):
        """Advance the coupled system to t_end, interleaving outputs and
        formation events."""
        if self.model_time is None:
            raise RuntimeError("Call initialize_system() before evolve_model().")

        self.logger.info(f"[DCAF] Evolving to {t_end.in_(units.Myr)}")

        time = self.model_time
        t_output = self._ceil_to_block( time + self.dt_out )

        while time < t_end:
            # Next event times
            tnext = self.framework.get_next_formation_time()
            if tnext is None:
                tnext = 10*t_end
            tnext = self._ceil_to_block( tnext )

            # 0: finish; 1: output; 2: form stars
            event_times = (t_end, t_output, tnext)
            i_event, t_stop = min(enumerate(event_times), key=lambda x: x[1])

            self.logger.info(
                    f"[DCAF] (next event id: {i_event}) evolving from  "
                    f"{self.model_time.in_(units.Myr)} to "
                    f"{t_stop.in_(units.Myr)}"
                    )

################ Secondary inner loop updating stellar evolution if necessary
            # Evolve dynamics up to t_stop if we actually need to advance time
            n_now = len(self.petar_code.particles)
            if time < t_stop:
                #Check the stellar evolution timestep if present.
                while time < t_stop :
                    t_inner = t_stop # by default we just go to t_stop
                    # If seba has a smaller timestep, we need to reduce the
                    # timestep.
                    if self.stellar_evolution and len(self.seba_code.particles)>0 :
                        seba_timestep = min(self.seba_code.particles.time_step)
                        if len(self.seba_code.binaries) > 0:
                            seba_timestep = min(
                                seba_timestep,
                                min(self.seba_code.binaries.time_step),
                            )
                        t_seba = self.model_time + seba_timestep
                        t_seba = self._ceil_to_block(t_seba)
                        if t_seba < t_stop: 
                            if t_seba <= self.model_time:
                                raise ValueError(
                                    "[DCAF][SEBA] Block-rounded SeBa timestep did not advance time."
                                )
                            t_inner = t_seba

                    # PeTar is not advanced for a single active star, but SeBa
                    # still needs to advance its independent stellar clock.
                    if n_now >= 2 or n_now == 0:
                        with self.logger.timing(f'[DCAF] Evolving to {t_inner} *******'):
                            self.code.evolve_model(t_inner)

                    time = t_inner
                    self.model_time = time

                    # Sync stellar evolution with petar
                    if self.stellar_evolution and len(self.seba_code.particles) > 0:
                        with self.logger.timing('[DCAF][SeBa] syncing SE'):
                            binary_states = self._synchronize_seba_binaries()
                            self.seba_code.evolve_model(self.model_time)
                            self._handle_seba_mergers(binary_states)

                            # Choose one internal orbit while always retaining
                            # PeTar's center-of-mass trajectory.
                            for binary_key, state in binary_states.items():
                                if binary_key not in self._seba_binary_registry:
                                    continue

                                registry_state = self._seba_binary_registry[
                                    binary_key
                                ]
                                binary_position = get_key_positions(
                                    self.seba_code.binaries,
                                    [registry_state["seba_binary_key"]],
                                )
                                seba_binary = self.seba_code.binaries[
                                    binary_position[0]
                                ]
                                post_semi_major_axis = seba_binary.semi_major_axis
                                post_eccentricity = seba_binary.eccentricity
                                component_positions = get_key_positions(
                                    self.seba_code.particles, binary_key
                                )
                                child1, child2 = self.seba_code.particles[
                                    component_positions
                                ]
                                seba_interaction = (
                                    seba_binary.binary_type > 2
                                    or seba_binary.mass_transfer_type != 0
                                )

                                if not seba_interaction:
                                    accepted_semi_major_axis, accepted_eccentricity, _, _, _ = (
                                        get_orbital_parameters(
                                            state["relative_position"],
                                            state["relative_velocity"],
                                            child1.mass,
                                            child2.mass,
                                        )
                                    )
                                    if (
                                        accepted_semi_major_axis <= 0 | units.m
                                        or accepted_eccentricity < 0.0
                                        or accepted_eccentricity >= 1.0
                                    ):
                                        raise RuntimeError(
                                            "[DCAF][SEBA] PeTar produced a non-elliptic "
                                            "binary orbit."
                                        )
                                    seba_binary.semi_major_axis = accepted_semi_major_axis
                                    seba_binary.eccentricity = accepted_eccentricity
                                    registry_state["semi_major_axis"] = accepted_semi_major_axis
                                    registry_state["eccentricity"] = accepted_eccentricity
                                    continue

                                if (
                                    post_semi_major_axis <= 0 | units.m
                                    or post_eccentricity < 0.0
                                    or post_eccentricity >= 1.0
                                ):
                                    raise RuntimeError(
                                        "[DCAF][SEBA] Can not resolve a non-elliptic "
                                        "SeBa binary orbit."
                                    )
                                total_mass = child1.mass + child2.mass
                                semi_latus_rectum = post_semi_major_axis * (
                                    1.0 - post_eccentricity**2
                                )
                                relative_distance = semi_latus_rectum / (
                                    1.0 + post_eccentricity
                                    * np.cos(state["true_anomaly"])
                                )
                                relative_position = relative_distance * (
                                    np.cos(state["true_anomaly"])
                                    * state["periapsis_direction"]
                                    + np.sin(state["true_anomaly"])
                                    * state["transverse_direction"]
                                )
                                relative_speed = (
                                    G * total_mass / semi_latus_rectum
                                ).sqrt()
                                relative_velocity = relative_speed * (
                                    -np.sin(state["true_anomaly"])
                                    * state["periapsis_direction"]
                                    + (
                                        post_eccentricity
                                        + np.cos(state["true_anomaly"])
                                    )
                                    * state["transverse_direction"]
                                )
                                child1_position = state["position"] + (
                                    child2.mass / total_mass * relative_position
                                )
                                child2_position = child1_position - relative_position
                                child1_velocity = state["velocity"] + (
                                    child2.mass / total_mass * relative_velocity
                                )
                                child2_velocity = child1_velocity - relative_velocity

                                target_positions = get_key_positions(
                                    self.target_stars, binary_key
                                )
                                target_pair = self.target_stars[target_positions]
                                target_pair[0].position = child1_position
                                target_pair[1].position = child2_position
                                target_pair[0].velocity = child1_velocity
                                target_pair[1].velocity = child2_velocity

                                petar_positions = get_key_positions(
                                    self.petar_code.particles, binary_key
                                )
                                petar_pair = self.petar_code.particles[
                                    petar_positions
                                ]
                                petar_pair[0].position = child1_position
                                petar_pair[1].position = child2_position
                                petar_pair[0].velocity = child1_velocity
                                petar_pair[1].velocity = child2_velocity

                                post_binding_energy = -G * child1.mass * child2.mass / (
                                    2.0 * post_semi_major_axis
                                )
                                binding_energy_change = (
                                    post_binding_energy - state["binding_energy"]
                                )
                                self._energy_budgets[3] += binding_energy_change
                                registry_state["semi_major_axis"] = post_semi_major_axis
                                registry_state["eccentricity"] = post_eccentricity

                                event_type = "orbit_update"
                                if state["petar_orbit_changed"]:
                                    event_type = "orbit_conflict"
                                    self.logger.warning(
                                        "[DCAF][SEBA] PeTar and SeBa both changed "
                                        f"the orbit of binary {binary_key}; retaining "
                                        "the SeBa internal orbit."
                                    )
                                append_binary_event(
                                    self.output_folder,
                                    {
                                        "event_type": event_type,
                                        "time_myr": float(
                                            self.model_time.value_in(units.Myr)
                                        ),
                                        "component_keys": list(binary_key),
                                        "seba_binary_key": registry_state[
                                            "seba_binary_key"
                                        ],
                                        "authority": "seba",
                                        "binary_type_before": int(
                                            state["binary_type"]
                                        ),
                                        "binary_type_after": int(
                                            seba_binary.binary_type
                                        ),
                                        "mass_transfer_type_before": int(
                                            state["mass_transfer_type"]
                                        ),
                                        "mass_transfer_type_after": int(
                                            seba_binary.mass_transfer_type
                                        ),
                                        "masses_before_msun": [
                                            float(
                                                mass.value_in(units.MSun)
                                            )
                                            for mass in state["masses"]
                                        ],
                                        "masses_after_msun": [
                                            float(child1.mass.value_in(units.MSun)),
                                            float(child2.mass.value_in(units.MSun)),
                                        ],
                                        "semi_major_axis_before_au": float(
                                            state["semi_major_axis"].value_in(units.AU)
                                        ),
                                        "eccentricity_before": float(
                                            state["eccentricity"]
                                        ),
                                        "petar_semi_major_axis_au": float(
                                            state["petar_semi_major_axis"].value_in(
                                                units.AU
                                            )
                                        ),
                                        "petar_eccentricity": float(
                                            state["petar_eccentricity"]
                                        ),
                                        "seba_semi_major_axis_au": float(
                                            post_semi_major_axis.value_in(units.AU)
                                        ),
                                        "seba_eccentricity": float(
                                            post_eccentricity
                                        ),
                                        "petar_relative_position_au": list(
                                            state["relative_position"].value_in(
                                                units.AU
                                            )
                                        ),
                                        "petar_relative_velocity_kms": list(
                                            state["relative_velocity"].value_in(
                                                units.kms
                                            )
                                        ),
                                        "seba_relative_position_au": list(
                                            relative_position.value_in(units.AU)
                                        ),
                                        "seba_relative_velocity_kms": list(
                                            relative_velocity.value_in(units.kms)
                                        ),
                                        "binding_energy_change_joule": float(
                                            binding_energy_change.value_in(units.J)
                                        ),
                                    },
                                )

                            # SeBa ->  target_stars
                            seba_stars = self.seba_code.particles
                            positions = get_key_positions(self.target_stars, seba_stars.key)
                            target_seba_stars = self.target_stars[positions]

                            target_seba_stars.mass = seba_stars.mass
                            target_seba_stars.radius = seba_stars.radius
                            target_seba_stars.stellar_type = seba_stars.stellar_type
                            target_seba_stars.relative_age = seba_stars.relative_age
                            target_seba_stars.relative_mass = seba_stars.relative_mass
                            target_seba_stars.core_mass = seba_stars.core_mass
                            target_seba_stars.COcore_mass = seba_stars.COcore_mass

                            # authoritative target_stars -> active PeTar particles
                            code_positions = get_key_positions(self.petar_code.particles, seba_stars.key)
                            petar_stars = self.petar_code.particles[code_positions]

                            petar_stars.mass = target_seba_stars.mass
                            petar_stars.radius = target_seba_stars.radius

############# Finished the evolution until t_stop (next event)


            # Update clock
            # This is needed in case we skip the above loop (n=1)
            time = t_stop
            self.model_time = time



            # 1) Output event
            if i_event == 1:
                self.write_output()
                t_output += self.dt_out

            # 2) Star-formation event
            if i_event == 2:
                with self.logger.timing('[GENERATE STARS]*********'):
                    new_stars = self.framework.form_stars(self.formed_stars)
                self._add_new_stars(new_stars)


            # Check if we still need the gas, if not, turn it off:

            if (
                self.bridge_code is not None
                and self.gas_code is not None
                and self.framework.get_next_formation_time() is None
                and hasattr(self.gas_code, "is_gas_relevant")
            ):

                if not self.gas_code.is_gas_relevant(self.formed_stars):
                    self._turn_off_gas()



            # check if we need to rescale
            if self.stars_per_worker is not None:
                nstars = len(self.petar_code.particles)
                #desired_workers = max((nstars - 1) // self.stars_per_worker + 1, 1)
                k = (nstars - 1) // self.stars_per_worker   # 0,1,2,...
                desired_workers = max(1 + k * self.workers_step, 1)
                if desired_workers > self._current_workers:
                    self.logger.info(
                        "[DCAF][SCALING] Rescaling PeTar workers from "
                        f"{self._current_workers} to {desired_workers} "
                        f"at N={nstars}"
                    )
                    self._rebuild_system(desired_workers)


    # --- I/O ---------------------------------------------------------------

    def write_output(self):
        with self.logger.timing('[WRITING OUTPUT]', False):
            self.logger.info(
                f"[DCAF] [WRITING OUTPUT] Snap: {self.__current_snapshot}, "
                f"Time {self.model_time.in_(units.Myr)} *************"
            )
            snapshot_index = self.__current_snapshot
            filename = os.path.join(self.output_folder, f"{self.snapshot_basename}{snapshot_index:03d}")

            stars = self.formed_stars
            stars.collection_attributes.model_time = self.model_time
            stars.collection_attributes.code_time = (
                self.target_stars.collection_attributes.code_time
            )
            write_set_to_file(stars, filename + ".amuse", format='amuse')
            self.__current_snapshot += 1

            if (
                self.stellar_evolution
                and snapshot_index % SEBA_RESTART_CHECKPOINT_INTERVAL == 0
            ):
                binary_records = []
                for binary in self.seba_code.binaries:
                    component_keys = tuple(
                        sorted((int(binary.child1.key), int(binary.child2.key)))
                    )
                    registry_state = self._seba_binary_registry.get(component_keys)
                    if registry_state is None:
                        raise RuntimeError(
                            "[DCAF][SEBA] A SeBa binary is missing from the "
                            "restart registry."
                        )
                    binary_records.append(
                        {
                            "component_keys": list(component_keys),
                            "semi_major_axis_au": float(
                                registry_state["semi_major_axis"].value_in(units.AU)
                            ),
                            "eccentricity": float(registry_state["eccentricity"]),
                            "age_myr": float(binary.age.value_in(units.Myr)),
                            "binary_type": int(binary.binary_type),
                            "mass_transfer_type": int(
                                binary.mass_transfer_type
                            ),
                        }
                    )
                write_seba_restart_checkpoint(
                    self.output_folder,
                    snapshot_index,
                    self.model_time,
                    binary_records,
                    self.snapshot_basename,
                )

            if self.framework.background_gas and hasattr(self.framework.background_gas, 'write_output'):
                self.framework.background_gas.write_output()

            self._energy_check()
            self._write_energy_row()

    # --- internals ---------------------------------------------------------

    def _add_new_stars(self, stars):
        with self.logger.timing('[ADDING STARS]', False):
            nactive = len(self.petar_code.particles)
            self.logger.info(f'[ADDING STARS]  Time: {self.model_time.value_in(units.Myr)}  '
                             f'{len(stars)} to {nactive}/{len(self.target_stars)} **************')

            # Add to PeTar
            #if len(self.petar_code.particles) == 0 :
            #    #no stars yet, lets add stars first and use the full code
            #    #potential energy
            #    self.petar_code.particles.add_particles(stars)
            #    self.__inject_new_stars_energy(stars,first_call = True)
            #else:
            #    # regular method, use petar potential method for new stars, 
            #    # and calculate 
            #    self.__inject_new_stars_energy(stars)
            #   


            if len(self.petar_code.particles) == 0 :
                U0 = 0 | units.J
            else:
                U0 = self.petar_code.potential_energy
            self.petar_code.particles.add_particles(stars)
            self.__inject_new_stars_energy(stars,U0=U0)

            positions = get_key_positions(self.target_stars, stars.key)
            target_new_stars = self.target_stars[positions]
            target_new_stars.birth_time = self.model_time

            if self.stellar_evolution:
                target_new_stars.initial_mass = target_new_stars.mass

                #sanity check
                if np.any(target_new_stars.in_seba):
                    raise ValueError(
                        "[DCAF][SEBA] Attempted to register stars already present in SeBa."
                    )

                target_new_stars.in_seba = True
                self.seba_code.particles.add_particles(target_new_stars.copy())


            for s in stars:
                self.logger.info(
                    f"[NEW_STAR] "
                    f"{self.model_time.value_in(units.Myr):.6f} "
                    f"{s.key:d} "
                    f"{s.mass.value_in(units.MSun):.6f} "
                    f"{s.x.value_in(units.parsec):.8f} "
                    f"{s.y.value_in(units.parsec):.8f} "
                    f"{s.z.value_in(units.parsec):.8f} "
                    f"{s.vx.value_in(units.kms):.6f} "
                    f"{s.vy.value_in(units.kms):.6f} "
                    f"{s.vz.value_in(units.kms):.6f}"
                )

    def __inject_new_stars_energy(self, new_stars, U0 = 0 | units.J):
        """
        Add the injected energy of `new_stars` to the budget
        """
        # --- kinetic of new stars
        v2 = new_stars.vx**2 + new_stars.vy**2 + new_stars.vz**2
        dE_kin = 0.5 * (new_stars.mass * v2).sum()

        dE_star = self.petar_code.potential_energy - U0

        # --- gas potential at new-star positions (assumed constant background here)
        if getattr(self, "gas_code", None) is not None:
            phi_gas = self.gas_code.get_potential_at_point(
                0 | units.m, new_stars.x, new_stars.y, new_stars.z
            )
            dE_gas = (new_stars.mass * phi_gas).sum()
        else:
            dE_gas = 0 | units.J

        dE = dE_kin + dE_star + dE_gas

        # add energy to the budget. Should be added to current and last, because
        # they should be equal
        self._total_energy[0] += dE
        self._total_energy[1] += dE
        # add to the individual energy budget for added stars
        self._energy_budgets[0] += dE

        if hasattr(self, "logger"):
            self.logger.debug(
                f"[ADD_STARS] dE_injected={dE.in_(units.J)}; "
                f"E_budget={self._total_energy[1].in_(units.J)}"
            )
        return dE


    def _ceil_to_block(self,t_si):
        """
        Get the closest time to a dt_soft multiple.
        We will perform operations only on those times for better performance
        """
        if self.dt_soft_eff is None:
            raise Exception( 'dt_soft_eff must be updated' )
        dtnb = self.converter.to_nbody(self.dt_soft_eff).number
        knb  = self.converter.to_nbody(t_si).number / dtnb
        k    = np.ceil(knb)                                 # nearest integer index
        return self.converter.to_si( ( k * dtnb)  | nbody_system.time )


    def _energy_check(self):
        first_check = False
        if self._last_energy_check is None:
            self._last_energy_check = self.model_time
            first_check = True

        stars = self.formed_stars
        # Ekin
        v2 = stars.vx**2 + stars.vy**2 + stars.vz**2
        Tstars = 0.5 * (stars.mass * v2).sum()

        # Estars_self (prefer solver-native)
        Ustars_self = self.petar_code.potential_energy

        # E_stars_gas (constant gas)
        if getattr(self, "gas_code", None) is not None:
            phi = self.gas_code.get_potential_at_point(0 | units.m, stars.x, stars.y, stars.z)
            U_stars_gas = (stars.mass * phi).sum()
            #if not np.is_finite(U_stars_gas):
                #print('not finite background gas energy',U_stars_gas)
                #raise Exception
        else:
            U_stars_gas = 0 | units.J

        #current total energy
        Etot = Tstars + Ustars_self + U_stars_gas

        # correcting: add work done by evolving gas potential (dPhi/dt term) ---
        W_gas = 0 | units.J  # work done by the gas
        if (getattr(self, "gas_code", None) is not None and 
            self._gas_tracker is not None ):
            #dt = self.model_time - self._last_energy_check
            #if dt > 0 | units.s:
            #    dphi_dt = self.gas_code.get_potential_derivative_at_point(
            #        stars.x, stars.y, stars.z
            #    )
            #    W_gas = (stars.mass * dphi_dt).sum() * dt

                # add only to the gas-evolution budget
                # (total energy itself is still T + U_self + U_bg)
            W_gas = self._gas_tracker.retrieve_stored_energy()
            self._energy_budgets[2] += W_gas
            #self._energy_components[3] = self.__energy_budgets[2]
            self._total_energy[1] += W_gas
            Etot += W_gas


        if first_check:
            # initial energy: we start with zero difference
            self._total_energy[0] = Etot 
            self._total_energy[1] = Etot

        self._total_energy[0] = self._total_energy[1] 
        self._total_energy[1] = Etot

        # numerical errors 
        eps          = np.abs(self._total_energy[1] - self._total_energy[0])
        Eref  = self._total_energy[1]
        relative_error = abs(eps / Eref) if Eref != (0 | units.J) else 0.0

        self._energy_components = [Tstars, Ustars_self, U_stars_gas, W_gas]
        self._energy_errors[0] = relative_error # step error
        self._energy_errors[1] += relative_error # cumulative error

        self._last_energy_check = self.model_time 

    def _write_energy_row(self):
        """
        Append to energy file
        """
        path = os.path.join(self.output_folder, "energy.dat")
        file_is_new = not os.path.exists(path)

        # extract scalars in SI (J) and time in Myr
        t_myr = float(self.model_time.value_in(units.Myr))
        t_nb = float( self.converter.to_nbody(self.model_time).number )
        vals = [
            float(self._total_energy[1].value_in(units.J)),  # Total energy
            float(self._energy_errors[0] ), # step error
            float(self._energy_errors[1] ), # cumulative error
            float(self._energy_components[0].value_in(units.J)),  # Ekin
            float(self._energy_components[1].value_in(units.J)),  # U_self
            float(self._energy_components[2].value_in(units.J)),  # U_bg
            float(self._energy_components[3].value_in(units.J)),  # W_gas
            float(self._energy_budgets[0].value_in(units.J)),  # E_new_stars
            float(self._energy_budgets[1].value_in(units.J)),  # E_SE
            float(self._energy_budgets[2].value_in(units.J)),  # E_gas_evol
            float(self._energy_budgets[3].value_in(units.J)),  # E_bin
        ]

        with open(path, "a") as f:
            if file_is_new:
                f.write(
                    "# units in Joules by default \n"
                    "# t_Myr t_nb E |dE/E|  sum(|dE/E|) T_*  U_*,*  U_*,gas"
                    "  W_gas  E_new_stars  E_SE   E_gas_evol  E_bin\n"
                )

            line = f"{t_myr:.6e}  {t_nb:.6e}  "
            for v in vals:
                line += f'{v:.6e}  '
            line += '\n'
            f.write(line)

    def _validate_formation_schedule(self,dt_soft_nb):
        """
        Validate that the intended formation schedule do not violate a set of
        rules designed to avoid adding stars twice during the same dt_soft
        block. Dcaf will be delay the formation events to the end of the next
        dt_soft block for better performance, but this means it can not add
        twice on the same block since may cause unintended results.
        Instead of handeling those events in dcaf, we leave the user to handle
        the decission on how to proceed. In case those rules are brokent, we
        raise an informative exception with suggested modifications to either
        the formation schedule or the chosen dt_soft.
        As a rule of thumb, formation events should be separated at least twice
        dt_soft in order to be consistent.

        The scheduled times should follow these rules:
          - First formation time t0 may be < dt_soft (we will place the first add at >= dt_soft).
          - From the first forming block onward, no two formation times may fall in the same dt_soft block.
        """
        dt_soft = self.converter.to_si(dt_soft_nb)
        next_time = self.framework.get_next_formation_time()
        queued_times = getattr(self.framework, "formation_times", None)
        ftimes = [] if queued_times is None else list(queued_times)
        if next_time is not None:
            ftimes.insert(0, next_time)

        if len(ftimes) == 0:
            raise ValueError("[DCAF][VALIDATOR] formation_times is empty.")

        ftimes = [ t.value_in(units.Myr) for t in ftimes ] | units.Myr

        t0 = ftimes[0]

        t_eff0 = dt_soft if t0 < dt_soft else self._ceil_to_block(t0)

        blocks = np.floor(((ftimes - t_eff0) / dt_soft)).astype(int)

        # Check duplicates after the first
        if len(np.unique(blocks[1:])) != len(blocks[1:]):
            # Gaps between consecutive events
            gaps = np.diff(np.array(ftimes))
            min_gap = np.min(gaps[1:]) if len(gaps) > 1 else None

            raise ValueError("\n"
                "[DCAF][VALIDATOR] Two or more formation events fall in the "
                "same dt_soft block. Counting from the first forming block at "
                f"{t_eff0.in_(units.Myr)} "
                f"(minimum width is dt_soft= {dt_soft.in_(units.Myr)})\n"
                f"Currently the minimum space between formation events provided"
                f" is {min_gap.in_(units.Myr) if min_gap else 'N/A'}. "
                " The solution is either decrease dt_soft below the minimum"
                " space between events or increase the space between events "
                " to a value greater than dt_soft. "
                " If using a class inherited from "
                "dcaf.framework.starformation.StarFormationFramework this means "
                "setting the dt_tolerance > dt_soft "
            )

    def _turn_off_gas(self):
        """
        Disable the background gas completely and continue evolving only with PeTar.
        """
        if self.gas_code is None:
            return

        self.logger.info(
            f"[DCAF][BGAS] Turning off gas at {self.model_time.in_(units.Myr)}"
        )

        self.code = self.petar_code
        self.bridge_code = None
        self.gas_code = None
        self.framework.background_gas = None
        self._gas_tracker = None


class GasEnergyTracker:
    """
    This is a helper class to pass into Bridge in order to keep track of the
    work done by the gas at Bridge timestep level for energy conservation check.

    """
    def __init__(self, dcaf):
        self.dcaf = dcaf
        self.model_time = 0 | units.s   # Bridge reads this
        self.W_gas = 0 | units.J
        self._last_sum = None
        self._logfile = open('gas_energy_dbg.log','a')
    def get_gravity_at_point(self, *args, **kwargs):
        zero = 0 | units.ms**2
        return zero, zero, zero
    def get_potential_at_point(self, *args, **kwargs):
        return 0 | (units.kms**2)       # inert potential
    def stop(self, *args, **kwargs):
        pass
        return 
    # Called each Bridge substep
    def evolve_model(self, t_next):
        t_prev = self.model_time
        dt = t_next - t_prev
        stars = self.dcaf.petar_code.particles
        #print('here',type(stars),len(stars))
        #exit()
        if dt > 0 | units.s and getattr(self.dcaf, "gas_code", None) is not None:
            #x, y, z, m = stars.get_values_in_store(attributes=['x','y','z','mass'])

            dphi_dt = self.dcaf.gas_code.get_potential_derivative_at_point(
                stars.x, stars.y, stars.z
            )
            sum_now = (stars.mass * dphi_dt).sum()
            if self._last_sum is not None:
                self.W_gas += 0.5*( self._last_sum + sum_now  )*dt
            self._last_sum = sum_now

        self.model_time = t_next
        self._logfile.write(f'{t_next}   {self.W_gas}')

    def retrieve_stored_energy(self):
        wout = self.W_gas
        self.W_gas = 0 | units.J
        return wout

if __name__ == "__main__":
    pass
