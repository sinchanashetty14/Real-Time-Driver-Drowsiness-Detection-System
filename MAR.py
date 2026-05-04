"""
MAR.py - Mouth Aspect Ratio calculation module
"""
from scipy.spatial import distance as dist


def mouth_aspect_ratio(mouth):
    """
    Compute the Mouth Aspect Ratio (MAR) for yawn detection.

    Formula:
        MAR = (||p51-p59|| + ||p53-p57||) / (2 * ||p49-p55||)
        (Using 0-based indexing within the 20-point mouth slice)

    Parameters
    ----------
    mouth : array-like of shape (20, 2)
        Twenty (x, y) landmark coordinates of the mouth region
        (dlib points 48-67, passed as a sliced array).

    Returns
    -------
    float
        The computed MAR value. High value indicates open mouth / yawning.
    """
    # Vertical distances
    A = dist.euclidean(mouth[2],  mouth[10])   # ~p51-p59
    B = dist.euclidean(mouth[4],  mouth[8])    # ~p53-p57
    # Horizontal distance
    C = dist.euclidean(mouth[0],  mouth[6])    # ~p49-p55
    mar = (A + B) / (2.0 * C)
    return mar
