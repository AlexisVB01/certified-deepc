"""Coverage check: a partition of a box is accepted, and a removed or shrunk piece is found."""
import numpy as np

from certdeepc.coverage import facet_gaps


def gaps(regs, D=3):
    Fx, bx = np.vstack([np.eye(D), -np.eye(D)]), np.ones(2 * D)
    return [g for i in range(len(regs)) for g in facet_gaps((i, regs, Fx, bx, None))[2]]


def partition(D=3):
    """Regions of the signs of two hyperplanes, not facet to facet."""
    h, k = np.array([1.0, 0.5, 0.2]), np.array([-0.3, 1.0, 0.4])
    h, k = h / np.linalg.norm(h), k / np.linalg.norm(k)
    return [(np.vstack([h, k]), np.array([0.1, 0.0])), (np.vstack([h, -k]), np.array([0.1, 0.0])), (-h[None], np.array([-0.1]))]


def test_partition_is_covered():
    assert gaps(partition()) == []


def test_missing_region_is_found():
    assert gaps(partition()[:2]) and gaps(partition()[1:])


def test_thin_gap_is_found():
    r = partition()
    r[2] = (r[2][0], r[2][1] - 1e-5)
    g = gaps(r)
    assert g and max(x["radius"] for x in g) > 0.1
