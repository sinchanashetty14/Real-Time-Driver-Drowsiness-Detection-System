"""
EAR.py - Eye Aspect Ratio calculation module
"""
from scipy.spatial import distance as dist


def eye_aspect_ratio(eye):
    """
    Compute the Eye Aspect Ratio (EAR) for a single eye.

    Formula:
        EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)

    Parameters
    ----------
    eye : array-like of shape (6, 2)
        Six (x, y) landmark coordinates of an eye.

    Returns
    -------
    float
        The computed EAR value. Ranges ~0.0 (closed) to ~0.35 (wide open).
    """
    A = dist.euclidean(eye[1], eye[5])   # vertical distance 1
    B = dist.euclidean(eye[2], eye[4])   # vertical distance 2
    C = dist.euclidean(eye[0], eye[3])   # horizontal distance
    ear = (A + B) / (2.0 * C)
    return ear
