from dataclasses import dataclass, field
import numpy as np

# MediaPipe Face Landmarker indices (478 points with Iris)
LEFT_EYE_CONTOUR = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_CONTOUR = [33, 160, 158, 133, 153, 144]

# 6-point EAR indices [p1, p2, p3, p4, p5, p6]
EAR_LEFT_IDX = [362, 385, 387, 263, 373, 380]
EAR_RIGHT_IDX = [33, 160, 158, 133, 153, 144]

# Iris indices
LEFT_IRIS_CENTER = 473
RIGHT_IRIS_CENTER = 468

# Outer eye corners (outer-canthal reference)
OUTER_EYE_RIGHT = 33
OUTER_EYE_LEFT = 263

# Eyebrow groups & inner brow points
BROW_RIGHT_IDX = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107]
BROW_LEFT_IDX = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336]
BROW_INNER_RIGHT = 107
BROW_INNER_LEFT = 336
EYE_MID_RIGHT = 159
EYE_MID_LEFT = 386

# Mouth indices for MAR
MOUTH_OUTER_LEFT = 61
MOUTH_OUTER_RIGHT = 291
MOUTH_TOP_OUTER = 0
MOUTH_BOTTOM_OUTER = 17
MOUTH_TOP_INNER = 13
MOUTH_BOTTOM_INNER = 14

# Pose landmarks (MediaPipe Pose Landmarker - 33 points)
POSE_LEFT_SHOULDER = 11
POSE_RIGHT_SHOULDER = 12
POSE_MOUTH_LEFT = 9
POSE_MOUTH_RIGHT = 10

# Canonical 3D face points for OpenCV solvePnP
# Order: Nose tip (1), Chin (152), Right eye outer (33), Left eye outer (263), Mouth right (61), Mouth left (291)
PNP_FACE_INDICES = [1, 152, 33, 263, 61, 291]
CANONICAL_3D_FACE = np.array([
    [0.0, 0.0, 0.0],
    [0.0, -63.6, -12.5],
    [-43.3, 32.7, -26.0],
    [43.3, 32.7, -26.0],
    [-28.9, -28.9, -24.1],
    [28.9, -28.9, -24.1],
], dtype=np.float64)

DEFAULT_INTERVIEW_QUESTIONS = [
    {"id": 1, "category": "INTRODUCTION", "text": "Introduce yourself and walk me through your background."},
    {"id": 13, "category": "PROBLEM SOLVING", "text": "What was the toughest decision or difficult problem you had to solve?"},
    {"id": 42, "category": "COLLABORATION", "text": "Tell me about a time you worked through a disagreement in a team."},
    {"id": 56, "category": "REFLECTION", "text": "Tell me about feedback you received and how you put it into practice."},
]


@dataclass
class PrototypeConfig:
    face_model_path: str = "models/face_landmarker.task"
    pose_model_path: str = "models/pose_landmarker_lite.task"
    camera_index: int = 0
    target_fps: float = 30.0
    gaze_angle_threshold_deg: float = 5.0
    iris_ratio_radius_ratio: float = 0.55
    ear_blink_threshold: float = 0.21
    ear_min_closed_frames: int = 2
    iris_center_tol_h: float = 0.10
    iris_center_tol_v: float = 0.10
    baseline_seconds: float = 3.0
    camera_matrix: np.ndarray = field(default=None)
    dist_coeffs: np.ndarray = field(default_factory=lambda: np.zeros((4, 1), dtype=np.float64))

    def get_camera_matrix(self, width: int, height: int) -> np.ndarray:
        if self.camera_matrix is not None:
            return self.camera_matrix
        focal_length = float(width)
        cx = width / 2.0
        cy = height / 2.0
        return np.array([
            [focal_length, 0.0, cx],
            [0.0, focal_length, cy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)