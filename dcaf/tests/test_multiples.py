import numpy as np

from amuse.datamodel import Particles
from amuse.units import units

from dcaf.analysis.multiples import (
    SystemTree,
    find_binaries_for_seba,
    find_hierarchical_binaries,
    flatten_hierarchy_for_seba,
)


def test_flatten_hierarchy_for_seba_keeps_only_direct_stellar_pairs():
    stars = Particles(3)
    stars.mass = [2.0, 1.0, 0.5] | units.MSun

    hierarchy = SystemTree()
    hierarchy.make_leaves(len(stars))
    inner = hierarchy.append_binary(
        0, 1, 1.0 | units.AU, 0.2,
        -1.0 | (units.MSun * units.kms**2), 1.0 | units.yr, 0.5,
    )
    hierarchy.append_binary(
        inner, 2, 20.0 | units.AU, 0.3,
        -1.0 | (units.MSun * units.kms**2), 20.0 | units.yr, 0.25,
    )

    binaries = flatten_hierarchy_for_seba(stars, hierarchy)

    assert len(binaries) == 1
    assert binaries[0].child1.key == stars[0].key
    assert binaries[0].child2.key == stars[1].key
    assert binaries[0].semi_major_axis == 1.0 | units.AU
    assert binaries[0].eccentricity == 0.2


def test_find_binaries_for_seba_returns_bound_pair():
    stars = Particles(2)
    stars.mass = [1.0, 1.0] | units.MSun
    stars.position = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]] | units.AU
    stars.velocity = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]] | units.kms

    binaries = find_binaries_for_seba(stars)

    assert len(binaries) == 1
    assert {binaries[0].child1.key, binaries[0].child2.key} == set(stars.key)
    assert binaries[0].semi_major_axis == 0.5 | units.AU
    assert np.isclose(binaries[0].eccentricity, 1.0)


def test_hierarchy_finder_can_stop_after_one_pairing_layer():
    stars = Particles(3)
    stars.mass = [1.0, 1.0, 1.0] | units.MSun
    stars.position = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [100.0, 0.0, 0.0]] | units.AU
    stars.velocity = np.zeros((3, 3)) | units.kms

    _, hierarchy, _ = find_hierarchical_binaries(stars, max_levels=1)

    # Three stellar leaves plus the single first-round binary parent.
    assert len(hierarchy.parents) == 4
