import math
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from config import (
    BROW_INNER_LEFT,
    BROW_INNER_RIGHT,
    BROW_LEFT_IDX,
    BROW_RIGHT_IDX,
    CANONICAL_3D_FACE,
    EYE_MID_LEFT,
    EYE_MID_RIGHT,
    LEFT_IRIS_CENTER,
    MOUTH_BOTTOM_INNER,
    MOUTH_BOTTOM_OUTER,
    MOUTH_OUTER_LEFT,
    MOUTH_OUTER_RIGHT,
    MOUTH_TOP_INNER,
    MOUTH_TOP_OUTER,
    OUTER_EYE_LEFT,
    OUTER_EYE_RIGHT,
    PNP_FACE_INDICES,
    POSE_LEFT_SHOULDER,
    POSE_MOUTH_LEFT,
    POSE_MOUTH_RIGHT,
    POSE_RIGHT_SHOULDER,
    RIGHT_IRIS_CENTER,
)


def euclidean_2d(p1: np.ndarray, p2: np.ndarray) -> float:
    return float(np.linalg.norm(p1[:2] - p2[:2]))


def compute_ear(pts_px: np.ndarray, idx: List[int]) -> Optional[float]:
    p1, p2, p3, p4, p5, p6 = [pts_px[i, :2] for i in idx]
    denom = 2.0 * np.linalg.norm(p1 - p4)
    if denom <= 1e-6:
        return None
    num = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    return float(num / denom)


def compute_mar(pts_px: np.ndarray) -> Optional[float]:
    p_left = pts_px[MOUTH_OUTER_LEFT, :2]
    p_right = pts_px[MOUTH_OUTER_RIGHT, :2]
    horiz = float(np.linalg.norm(p_left - p_right))
    if horiz <= 1e-6:
        return None
    vert_inner = float(np.linalg.norm(pts_px[MOUTH_TOP_INNER, :2] - pts_px[MOUTH_BOTTOM_INNER, :2]))
    vert_outer = float(np.linalg.norm(pts_px[MOUTH_TOP_OUTER, :2] - pts_px[MOUTH_BOTTOM_OUTER, :2]))
    return float((vert_inner + vert_outer) / (2.0 * horiz))


def compute_iris_centering(
    pts_px: np.ndarray,
    iris_idx: int,
    contour_idx: List[int],
) -> Tuple[Optional[float], Optional[float]]:
    iris_pt = pts_px[iris_idx, :2]
    eye_pts = pts_px[contour_idx, :2]
    min_x, min_y = np.min(eye_pts, axis=0)
    max_x, max_y = np.max(eye_pts, axis=0)
    w = max_x - min_x
    h = max_y - min_y
    if w <= 1e-6 or h <= 1e-6:
        return None, None
    return float((iris_pt[0] - min_x) / w), float((iris_pt[1] - min_y) / h)


def compute_brow_metrics(pts_px: np.ndarray, d_outer_canthal: float) -> Dict[str, Optional[float]]:
    if d_outer_canthal <= 1e-6:
        return {
            "brow_height_left": None,
            "brow_height_right": None,
            "brow_inner_dist": None,
            "brow_asymmetry": None,
        }

    brow_left_centroid = np.mean(pts_px[BROW_LEFT_IDX, :2], axis=0)
    brow_right_centroid = np.mean(pts_px[BROW_RIGHT_IDX, :2], axis=0)

    eye_left_y = pts_px[EYE_MID_LEFT, 1]
    eye_right_y = pts_px[EYE_MID_RIGHT, 1]

    h_left = float(abs(brow_left_centroid[1] - eye_left_y) / d_outer_canthal)
    h_right = float(abs(brow_right_centroid[1] - eye_right_y) / d_outer_canthal)
    d_inner = float(
        np.linalg.norm(pts_px[BROW_INNER_LEFT, :2] - pts_px[BROW_INNER_RIGHT, :2]) / d_outer_canthal
    )
    asym = float(abs(h_left - h_right))

    return {
        "brow_height_left": h_left,
        "brow_height_right": h_right,
        "brow_inner_dist": d_inner,
        "brow_asymmetry": asym,
    }


def estimate_head_pose_pnp(
    pts_px: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> Optional[Dict[str, object]]:
    image_points = pts_px[PNP_FACE_INDICES, :2].astype(np.float64)
    success, rvec, tvec = cv2.solvePnP(
        CANONICAL_3D_FACE,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return None

    r_mat, _ = cv2.Rodrigues(rvec)

    sy = math.sqrt(r_mat[0, 0] ** 2 + r_mat[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(-r_mat[2, 0], sy)
        yaw = math.atan2(r_mat[1, 0], r_mat[0, 0])
        roll = math.atan2(r_mat[2, 1], r_mat[2, 2])
    else:
        pitch = math.atan2(-r_mat[2, 0], sy)
        yaw = math.atan2(-r_mat[1, 2], r_mat[1, 1])
        roll = 0.0

    return {
        "R": r_mat,
        "pitch_deg": float(math.degrees(pitch)),
        "yaw_deg": float(math.degrees(yaw)),
        "roll_deg": float(math.degrees(roll)),
    }


def estimate_camera_gaze_angle(
    pts_norm_3d: np.ndarray,
    r_ch: np.ndarray,
    r_over_r: float = 0.55,
    threshold_deg: float = 5.0,
) -> Dict[str, Optional[float]]:
    if r_over_r <= 0.0 or r_over_r >= 1.0:
        return {"gaze_angle_deg": None, "camera_directed": None}

    d_over_r = math.sqrt(max(0.0, 1.0 - r_over_r ** 2))
    n_hat = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    cam_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    angles = []

    io_dist = float(np.linalg.norm(pts_norm_3d[OUTER_EYE_LEFT] - pts_norm_3d[OUTER_EYE_RIGHT]))
    if io_dist <= 1e-6:
        return {"gaze_angle_deg": None, "camera_directed": None}

    radius_est = 0.5 * io_dist / r_over_r
    d_est = d_over_r * radius_est

    for iris_idx in (RIGHT_IRIS_CENTER, LEFT_IRIS_CENTER):
        if iris_idx >= len(pts_norm_3d):
            continue
        p_iris = pts_norm_3d[iris_idx].astype(np.float64)
        c_eye = p_iris + d_est * n_hat
        g_head = p_iris - c_eye
        norm_g = float(np.linalg.norm(g_head))
        if norm_g <= 1e-8:
            continue
        g_head_unit = g_head / norm_g
        g_cam = r_ch @ g_head_unit
        norm_c = float(np.linalg.norm(g_cam))
        if norm_c <= 1e-8:
            continue
        g_cam_unit = g_cam / norm_c
        dot_clamped = max(-1.0, min(1.0, float(np.dot(g_cam_unit, cam_axis))))
        angles.append(float(math.degrees(math.acos(dot_clamped))))

    if not angles:
        return {"gaze_angle_deg": None, "camera_directed": None}

    mean_angle = float(np.mean(angles))
    return {
        "gaze_angle_deg": mean_angle,
        "camera_directed": bool(mean_angle <= threshold_deg),
    }


def compute_shoulder_metrics(
    pose_px: np.ndarray,
    d_outer_canthal: Optional[float],
) -> Dict[str, Optional[float]]:
    p_ls = pose_px[POSE_LEFT_SHOULDER, :2]
    p_rs = pose_px[POSE_RIGHT_SHOULDER, :2]
    p_mid = 0.5 * (p_ls + p_rs)

    dx = float(p_rs[0] - p_ls[0])
    dy = float(p_rs[1] - p_ls[1])
    shoulder_tilt_deg = float(math.degrees(math.atan2(dy, dx))) if (abs(dx) > 1e-6 or abs(dy) > 1e-6) else None

    mouth_mid = 0.5 * (pose_px[POSE_MOUTH_LEFT, :2] + pose_px[POSE_MOUTH_RIGHT, :2])
    span_px = float(np.linalg.norm(p_ls - p_rs))
    neck_vert_px = float(abs(p_mid[1] - mouth_mid[1]))

    if d_outer_canthal is None or d_outer_canthal <= 1e-6:
        w_norm = None
        d_neck_norm = None
    else:
        w_norm = float(span_px / d_outer_canthal)
        d_neck_norm = float(neck_vert_px / d_outer_canthal)

    return {
        "shoulder_width_norm": w_norm,
        "shoulder_tilt_deg": shoulder_tilt_deg,
        "neck_vertical_norm": d_neck_norm,
    }