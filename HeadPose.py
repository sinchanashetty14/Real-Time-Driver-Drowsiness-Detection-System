"""
HeadPose.py - Head tilt / nodding detection module
"""
import numpy as np
import cv2


# 3-D reference points of a generic face model (in mm)
MODEL_POINTS = np.array([
    (0.0,    0.0,    0.0),     # Nose tip
    (0.0,  -330.0, -65.0),     # Chin
    (-225.0, 170.0, -135.0),   # Left eye left corner
    (225.0,  170.0, -135.0),   # Right eye right corner
    (-150.0, -150.0, -125.0),  # Left mouth corner
    (150.0,  -150.0, -125.0),  # Right mouth corner
], dtype=np.float64)

# dlib 68-point indices for the 6 reference landmarks
LANDMARK_INDICES = [30, 8, 36, 45, 48, 54]


def getHeadTiltAndCoords(size, image_points, frame_height):
    """
    Estimate head pose and return tilt angle + 3-D axis points.

    Parameters
    ----------
    size         : tuple (height, width) of the frame
    image_points : np.ndarray of shape (6, 2) – the 6 reference landmarks
    frame_height : int – frame height for focal length estimation

    Returns
    -------
    (tilt_angle, nose_end_2d) : (float, array of shape (2,))
        tilt_angle  – vertical head tilt in degrees
        nose_end_2d – 2-D projection of the forward axis tip (for drawing)
    """
    focal_length = size[1]
    center       = (size[1] / 2, size[0] / 2)

    camera_matrix = np.array([
        [focal_length, 0,            center[0]],
        [0,            focal_length, center[1]],
        [0,            0,            1        ]
    ], dtype=np.float64)

    dist_coeffs = np.zeros((4, 1))   # assume no lens distortion

    success, rotation_vec, translation_vec = cv2.solvePnP(
        MODEL_POINTS, image_points, camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return 0.0, None

    # Project a point 500 mm in front of the nose for visualisation
    nose_end_3d = np.array([(0.0, 0.0, 500.0)])
    nose_end_2d, _ = cv2.projectPoints(
        nose_end_3d, rotation_vec, translation_vec,
        camera_matrix, dist_coeffs
    )

    # Convert rotation vector to Euler angles
    rotation_mat, _ = cv2.Rodrigues(rotation_vec)
    pose_mat        = cv2.hconcat([rotation_mat, translation_vec])
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)

    tilt_angle = float(euler_angles[0])   # pitch (head nod)

    return tilt_angle, nose_end_2d[0][0]
