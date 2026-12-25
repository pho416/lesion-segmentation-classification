"""How much darker a region is than its surroundings, and the group of low-contrast lesions used by the quick tests."""
import numpy as np
from scipy.ndimage import distance_transform_edt

RING = (2, 18)  # the surroundings: pixels between these distances from the region
LOW = 0.8  # lesions at or below this contrast; fixed on 25 December 2026, before the runs it judges


def surroundings(region):
    o = distance_transform_edt(~region)
    return (o > RING[0]) & (o <= RING[1])


def contrast(gray, region):
    """(mean of the ring - mean of the region) / standard deviation of both: above 0 when the region is darker."""
    ring = surroundings(region)
    return float((gray[ring].mean() - gray[region].mean()) / max(gray[ring | region].std(), 1e-6))
