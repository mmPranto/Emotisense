from collections import defaultdict
import math
from typing import Any, Dict, List, Optional
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np

from config import (
    EAR_LEFT_IDX,
    EAR_RIGHT_IDX,
    LEFT_EYE_CONTOUR,
    LEFT_IRIS_CENTER,
    OUTER_EYE_LEFT,
    OUTER_EYE_RIGHT,
    PrototypeConfig,
    RIGHT_EYE_CONTOUR,
    RIGHT_IRIS_CENTER,
)
from geometry import (
    compute_brow_metrics,
    compute_ear,
    compute_iris_centering,
    compute_mar,
    compute_shoulder_metrics,
    estimate_camera_gaze_angle,
    estimate_head_pose_pnp,
    euclidean_2d,
)


class EmotiSenseFeatureExtractor:
    """MediaPipe Tasks (1.4.0) FaceLandmarker + PoseLandmarker video extractor."""

    def __init__(self, config: PrototypeConfig):
        self.config = config
        self._last_timestamp_ms: int = -1

        face_opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=config.face_model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        pose_opts = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=config.pose_model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.face_landmarker = vision.FaceLandmarker.create_from_options(face_opts)
        self.pose_landmarker = vision.PoseLandmarker.create_from_options(pose_opts)

        self._closed_frame_streak = 0
        self._in_blink = False
        self._blink_events_total = 0
        self._baseline_samples: Dict[str, List[float]] = defaultdict(list)
        self._baseline_computed: Dict[str, float] = {}

    def close(self) -> None:
        self.face_landmarker.close()
        self.pose_landmarker.close()

    def _next_monotonic_ms(self, elapsed_sec: float) -> int:
        candidate = int(elapsed_sec * 1000.0)
        if candidate <= self._last_timestamp_ms:
            candidate = self._last_timestamp_ms + 1
        self._last_timestamp_ms = candidate
        return candidate

    def _update_blink_state(self, ear_avg: Optional[float]) -> bool:
        if ear_avg is None or math.isnan(ear_avg):
            self._closed_frame_streak = 0
            return False

        blink_detected = False
        if ear_avg < self.config.ear_blink_threshold:
            self._closed_frame_streak += 1
            if self._closed_frame_streak >= self.config.ear_min_closed_frames:
                self._in_blink = True
        else:
            if self._in_blink:
                self._blink_events_total += 1
                blink_detected = True
            self._in_blink = False
            self._closed_frame_streak = 0

        return blink_detected

    def _update_and_get_baseline(self, elapsed_sec: float, key: str, val: Optional[float]) -> Optional[float]:
        if val is None or math.isnan(val):
            return self._baseline_computed.get(key)
        if elapsed_sec <= self.config.baseline_seconds:
            self._baseline_samples[key].append(val)
            self._baseline_computed[key] = float(np.mean(self._baseline_samples[key]))
        return self._baseline_computed.get(key)

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_sec: float,
        start_time_sec: float,
        question_idx: int = 0,
    ) -> Dict[str, Any]:
        h, w, _ = frame_bgr.shape
        elapsed = max(0.0, timestamp_sec - start_time_sec)
        ts_ms = self._next_monotonic_ms(elapsed)

        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        face_res = self.face_landmarker.detect_for_video(mp_image, ts_ms)
        pose_res = self.pose_landmarker.detect_for_video(mp_image, ts_ms)

        has_face = bool(face_res.face_landmarks)
        has_pose = bool(pose_res.pose_landmarks)

        face_norm_3d: Optional[np.ndarray] = None
        face_px: Optional[np.ndarray] = None
        pose_px: Optional[np.ndarray] = None
        pose_norm_4d: Optional[np.ndarray] = None

        if has_face:
            lm_list = face_res.face_landmarks[0]
            face_norm_3d = np.array([[lm.x, lm.y, lm.z] for lm in lm_list], dtype=np.float64)
            face_px = np.column_stack([
                face_norm_3d[:, 0] * w,
                face_norm_3d[:, 1] * h,
                face_norm_3d[:, 2] * w,
            ])

        if has_pose:
            p_list = pose_res.pose_landmarks[0]
            pose_norm_4d = np.array(
                [[lm.x, lm.y, lm.z, getattr(lm, "visibility", 1.0)] for lm in p_list],
                dtype=np.float64,
            )
            pose_px = np.column_stack([
                pose_norm_4d[:, 0] * w,
                pose_norm_4d[:, 1] * h,
                pose_norm_4d[:, 2] * w,
                pose_norm_4d[:, 3],
            ])

        metrics: Dict[str, Optional[float]] = {
            "ear_left": None,
            "ear_right": None,
            "ear_mean": None,
            "mar": None,
            "iris_h_left": None,
            "iris_v_left": None,
            "iris_h_right": None,
            "iris_v_right": None,
            "iris_centered": None,
            "gaze_angle_deg": None,
            "camera_directed": None,
            "head_pitch_deg": None,
            "head_yaw_deg": None,
            "head_roll_deg": None,
            "brow_height_left": None,
            "brow_height_right": None,
            "brow_inner_dist": None,
            "brow_asymmetry": None,
            "shoulder_width_norm": None,
            "shoulder_tilt_deg": None,
            "neck_vertical_norm": None,
            "pitch_baseline_dev": None,
            "brow_asym_baseline_dev": None,
            "neck_baseline_dev": None,
        }

        d_outer_canthal: Optional[float] = None
        if face_px is not None:
            d_outer_canthal = euclidean_2d(face_px[OUTER_EYE_RIGHT], face_px[OUTER_EYE_LEFT])
            ear_l = compute_ear(face_px, EAR_LEFT_IDX)
            ear_r = compute_ear(face_px, EAR_RIGHT_IDX)
            ear_vals = [v for v in (ear_l, ear_r) if v is not None]
            ear_mean = float(np.mean(ear_vals)) if ear_vals else None

            metrics["ear_left"] = ear_l
            metrics["ear_right"] = ear_r
            metrics["ear_mean"] = ear_mean
            metrics["mar"] = compute_mar(face_px)

            ih_l, iv_l = compute_iris_centering(face_px, LEFT_IRIS_CENTER, LEFT_EYE_CONTOUR)
            ih_r, iv_r = compute_iris_centering(face_px, RIGHT_IRIS_CENTER, RIGHT_EYE_CONTOUR)
            metrics["iris_h_left"] = ih_l
            metrics["iris_v_left"] = iv_l
            metrics["iris_h_right"] = ih_r
            metrics["iris_v_right"] = iv_r

            h_candidates = [v for v in (ih_l, ih_r) if v is not None]
            v_candidates = [v for v in (iv_l, iv_r) if v is not None]
            if h_candidates and v_candidates:
                h_mean = float(np.mean(h_candidates))
                v_mean = float(np.mean(v_candidates))
                metrics["iris_centered"] = float(
                    abs(h_mean - 0.5) < self.config.iris_center_tol_h
                    and abs(v_mean - 0.5) < self.config.iris_center_tol_v
                )

            brow_data = compute_brow_metrics(face_px, d_outer_canthal)
            metrics["brow_height_left"] = brow_data["brow_height_left"]
            metrics["brow_height_right"] = brow_data["brow_height_right"]
            metrics["brow_inner_dist"] = brow_data["brow_inner_dist"]
            metrics["brow_asymmetry"] = brow_data["brow_asymmetry"]

            k_mat = self.config.get_camera_matrix(w, h)
            pose_est = estimate_head_pose_pnp(face_px, k_mat, self.config.dist_coeffs)
            if pose_est is not None:
                metrics["head_pitch_deg"] = pose_est["pitch_deg"]
                metrics["head_yaw_deg"] = pose_est["yaw_deg"]
                metrics["head_roll_deg"] = pose_est["roll_deg"]

                if face_norm_3d is not None:
                    gaze_est = estimate_camera_gaze_angle(
                        face_norm_3d,
                        pose_est["R"],
                        r_over_r=self.config.iris_ratio_radius_ratio,
                        threshold_deg=self.config.gaze_angle_threshold_deg,
                    )
                    metrics["gaze_angle_deg"] = gaze_est["gaze_angle_deg"]
                    metrics["camera_directed"] = (
                        float(gaze_est["camera_directed"]) if gaze_est["camera_directed"] is not None else None
                    )

        if pose_px is not None:
            sh_data = compute_shoulder_metrics(pose_px, d_outer_canthal)
            metrics["shoulder_width_norm"] = sh_data["shoulder_width_norm"]
            metrics["shoulder_tilt_deg"] = sh_data["shoulder_tilt_deg"]
            metrics["neck_vertical_norm"] = sh_data["neck_vertical_norm"]

        blink_this_frame = self._update_blink_state(metrics["ear_mean"])

        pitch_base = self._update_and_get_baseline(elapsed, "pitch", metrics["head_pitch_deg"])
        asym_base = self._update_and_get_baseline(elapsed, "asym", metrics["brow_asymmetry"])
        neck_base = self._update_and_get_baseline(elapsed, "neck", metrics["neck_vertical_norm"])

        if metrics["head_pitch_deg"] is not None and pitch_base is not None:
            metrics["pitch_baseline_dev"] = float(metrics["head_pitch_deg"] - pitch_base)
        if metrics["brow_asymmetry"] is not None and asym_base is not None:
            metrics["brow_asym_baseline_dev"] = float(metrics["brow_asymmetry"] - asym_base)
        if metrics["neck_vertical_norm"] is not None and neck_base is not None:
            metrics["neck_baseline_dev"] = float(metrics["neck_vertical_norm"] - neck_base)

        return {
            "timestamp": float(timestamp_sec),
            "elapsed_sec": float(elapsed),
            "question_idx": int(question_idx),
            "has_face": has_face,
            "has_pose": has_pose,
            "valid_frame": has_face,
            "blink_event": int(blink_this_frame),
            "face_landmarks": face_norm_3d.tolist() if face_norm_3d is not None else None,
            "pose_landmarks": pose_norm_4d.tolist() if pose_norm_4d is not None else None,
            "metrics": metrics,
        }


class SecondBucketAggregator:
    """Aggregates frame observations into constant 1-second buckets (t = 1, 2, 3...)."""

    def __init__(self) -> None:
        self.buckets: Dict[int, List[Dict[str, Any]]] = defaultdict(list)

    def add_frame(self, frame_record: Dict[str, Any]) -> Dict[str, Any]:
        sec_idx = max(1, math.ceil(frame_record["elapsed_sec"])) if frame_record["elapsed_sec"] > 0 else 1
        self.buckets[sec_idx].append(frame_record)
        return self.summarize_second(sec_idx)

    def summarize_second(self, sec_idx: int) -> Dict[str, Any]:
        frames = self.buckets[sec_idx]
        valid_frames = [f for f in frames if f["valid_frame"]]
        valid_ratio = float(len(valid_frames) / len(frames)) if frames else 0.0

        metric_keys = list(frames[0]["metrics"].keys()) if frames else []
        agg_metrics: Dict[str, Optional[float]] = {}

        for k in metric_keys:
            vals = [
                f["metrics"][k]
                for f in valid_frames
                if f["metrics"].get(k) is not None and not math.isnan(f["metrics"][k])
            ]
            agg_metrics[f"{k}_mean"] = float(np.mean(vals)) if vals else None
            agg_metrics[f"{k}_std"] = float(np.std(vals)) if vals else None

        blink_count_sec = sum(f.get("blink_event", 0) for f in valid_frames)
        agg_metrics["blink_count_sec"] = float(blink_count_sec)
        agg_metrics["blink_rate_per_min_est"] = float(blink_count_sec * 60.0) if valid_frames else None

        rep_frame = valid_frames[-1] if valid_frames else frames[-1]

        return {
            "timestamp": float(sec_idx),
            "question_idx": rep_frame["question_idx"],
            "total_frames_in_sec": len(frames),
            "valid_frames_in_sec": len(valid_frames),
            "valid_frame_ratio": valid_ratio,
            "face_landmarks": rep_frame["face_landmarks"],
            "pose_landmarks": rep_frame["pose_landmarks"],
            "metrics": agg_metrics,
        }

    def get_all_seconds(self) -> List[Dict[str, Any]]:
        return [self.summarize_second(s) for s in sorted(self.buckets.keys())]