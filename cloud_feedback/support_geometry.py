"""Support target for standing feedback, in MuJoCo's horizontal plane."""
import numpy as np


def foot_support_center(foot_centers, contact_points):
    """Use the average of real ground contacts, inside their convex hull.

    With no contact, return a notional midpoint for the airborne loss only.
    The caller keeps the contact count zero and penalizes loss of support.
    """
    points = np.asarray(contact_points, dtype=np.float64).reshape(-1, 2)
    if len(points):
        # Multiple manifolds can yield identical points; don't weight duplicates.
        return np.unique(points, axis=0).mean(axis=0)
    return np.asarray(foot_centers, dtype=np.float64).reshape(-1, 2).mean(axis=0)
