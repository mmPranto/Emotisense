from abc import ABC, abstractmethod
import csv
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional
import cv2
import numpy as np

from config import DEFAULT_INTERVIEW_QUESTIONS, PrototypeConfig
from feature_extractor import EmotiSenseFeatureExtractor, SecondBucketAggregator


class BaseBehaviorPredictor(ABC):
    @abstractmethod
    def predict(self, feature_vector: Dict[str, Optional[float]]) -> Dict[str, float]:
        raise NotImplementedError


class PlaceholderBehaviorPredictor(BaseBehaviorPredictor):
    """Temporary stand-in until your trained model is connected."""

    def predict(self, feature_vector: Dict[str, Optional[float]]) -> Dict[str, float]:
        return {
            "confidence_pct": 76.0,
            "depression_pct": 14.0,
            "model_connected": 0.0,
        }


class InterviewSessionManager:
    def __init__(
        self,
        config: Optional[PrototypeConfig] = None,
        predictor: Optional[BaseBehaviorPredictor] = None,
        output_dir: str = "session_exports",
    ):
        self.config = config or PrototypeConfig()
        self.predictor = predictor or PlaceholderBehaviorPredictor()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.cap: Optional[cv2.VideoCapture] = None
        self.writer: Optional[cv2.VideoWriter] = None
        self.extractor: Optional[EmotiSenseFeatureExtractor] = None
        self.aggregator: Optional[SecondBucketAggregator] = None

        self.active: bool = False
        self.start_time: float = 0.0
        self.session_id: str = ""
        self.candidate_name: str = "Alex Morgan"
        self.questions: List[Dict[str, Any]] = DEFAULT_INTERVIEW_QUESTIONS
        self.current_question_idx: int = 0
        self.question_start_times: Dict[int, float] = {}
        self.question_durations: Dict[int, float] = {}

        self.total_frames: int = 0
        self.valid_face_frames: int = 0
        self.total_blinks: int = 0
        self.second_records: List[Dict[str, Any]] = []
        self.timeline_predictions: List[Dict[str, Any]] = []
        self.video_path: Optional[Path] = None

    def start_session(self, candidate_name: str = "Alex Morgan", save_video: bool = True) -> str:
        if self.active:
            return self.session_id

        self.candidate_name = candidate_name
        self.session_id = time.strftime("IT-%H%M")
        self.cap = cv2.VideoCapture(self.config.camera_index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Unable to open webcam index {self.config.camera_index}")

        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        fps = float(self.cap.get(cv2.CAP_PROP_FPS) or self.config.target_fps)
        if fps <= 1.0:
            fps = self.config.target_fps

        if save_video:
            self.video_path = self.output_dir / f"{self.session_id}_{int(time.time())}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(str(self.video_path), fourcc, fps, (w, h))

        self.extractor = EmotiSenseFeatureExtractor(self.config)
        self.aggregator = SecondBucketAggregator()
        self.second_records = []
        self.timeline_predictions = []
        self.total_frames = 0
        self.valid_face_frames = 0
        self.total_blinks = 0
        self.current_question_idx = 0
        self.start_time = time.perf_counter()
        self.question_start_times = {0: self.start_time}
        self.question_durations = {}
        self.active = True
        return self.session_id

    def set_question(self, new_idx: int) -> None:
        if not self.active:
            return
        now = time.perf_counter()
        prev_idx = self.current_question_idx
        if prev_idx in self.question_start_times:
            self.question_durations[prev_idx] = self.question_durations.get(prev_idx, 0.0) + (
                now - self.question_start_times[prev_idx]
            )
        self.current_question_idx = max(0, min(len(self.questions) - 1, new_idx))
        self.question_start_times[self.current_question_idx] = now

    def step_frame(self) -> Optional[Dict[str, Any]]:
        if not self.active or self.cap is None or self.extractor is None or self.aggregator is None:
            return None

        ret, frame = self.cap.read()
        if not ret or frame is None:
            return None

        now = time.perf_counter()
        if self.writer is not None:
            self.writer.write(frame)

        frame_rec = self.extractor.process_frame(
            frame,
            timestamp_sec=now,
            start_time_sec=self.start_time,
            question_idx=self.current_question_idx,
        )

        self.total_frames += 1
        if frame_rec["has_face"]:
            self.valid_face_frames += 1
        self.total_blinks += frame_rec["blink_event"]

        sec_summary = self.aggregator.add_frame(frame_rec)
        self.second_records = self.aggregator.get_all_seconds()

        pred = self.predictor.predict(sec_summary["metrics"])
        sec_num = int(sec_summary["timestamp"])
        if not self.timeline_predictions or self.timeline_predictions[-1]["second"] != sec_num:
            self.timeline_predictions.append({
                "second": sec_num,
                "question_idx": self.current_question_idx,
                "confidence_pct": pred["confidence_pct"],
                "depression_pct": pred["depression_pct"],
            })
        else:
            self.timeline_predictions[-1].update({
                "confidence_pct": pred["confidence_pct"],
                "depression_pct": pred["depression_pct"],
            })

        elapsed = max(0.001, now - self.start_time)
        fps_actual = self.total_frames / elapsed
        face_cov_pct = (self.valid_face_frames / self.total_frames) * 100.0 if self.total_frames else 0.0
        blink_rate_min = (self.total_blinks / elapsed) * 60.0 if elapsed >= 1.0 else 0.0

        return {
            "frame_bgr": frame,
            "elapsed_sec": elapsed,
            "fps_actual": fps_actual,
            "face_coverage_pct": face_cov_pct,
            "blink_rate_min": blink_rate_min,
            "frame_record": frame_rec,
            "second_summary": sec_summary,
            "prediction": pred,
        }

    def end_session(self) -> Dict[str, Any]:
        now = time.perf_counter()
        if self.active and self.current_question_idx in self.question_start_times:
            self.question_durations[self.current_question_idx] = (
                self.question_durations.get(self.current_question_idx, 0.0)
                + (now - self.question_start_times[self.current_question_idx])
            )

        self.active = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        if self.extractor is not None:
            self.extractor.close()
            self.extractor = None

        records = self.aggregator.get_all_seconds() if self.aggregator is not None else self.second_records
        total_duration = max(1.0, now - self.start_time) if self.start_time else float(len(records))
        session_agg = self._compute_session_aggregate(records)
        final_pred = self.predictor.predict(session_agg)

        face_cov_pct = (self.valid_face_frames / self.total_frames) * 100.0 if self.total_frames else 0.0
        blink_rate_min = (self.total_blinks / total_duration) * 60.0

        gaze_vals = [
            r["metrics"]["camera_directed_mean"]
            for r in records
            if r["metrics"].get("camera_directed_mean") is not None
        ]
        gaze_cam_pct = float(np.mean(gaze_vals) * 100.0) if gaze_vals else 0.0

        yaw_vals = [r["metrics"]["head_yaw_deg_mean"] for r in records if r["metrics"].get("head_yaw_deg_mean") is not None]
        pitch_vals = [r["metrics"]["head_pitch_deg_mean"] for r in records if r["metrics"].get("head_pitch_deg_mean") is not None]
        median_yaw = float(np.median(yaw_vals)) if yaw_vals else 0.0
        median_pitch = float(np.median(pitch_vals)) if pitch_vals else 0.0

        q_breakdown = []
        for idx, q in enumerate(self.questions):
            q_preds = [p["confidence_pct"] for p in self.timeline_predictions if p["question_idx"] == idx]
            q_conf = float(np.mean(q_preds)) if q_preds else final_pred["confidence_pct"]
            q_dur = self.question_durations.get(idx, 0.0)
            q_breakdown.append({
                "index": idx + 1,
                "title": q["text"],
                "duration_sec": q_dur,
                "confidence_pct": round(q_conf, 1),
            })

        json_path, csv_path = self._export_records(records, session_agg, final_pred)

        return {
            "session_id": self.session_id,
            "candidate_name": self.candidate_name,
            "timestamp_label": time.strftime("%d %b %Y, %I:%M %p"),
            "duration_sec": total_duration,
            "total_questions": len(self.questions),
            "overall_confidence_pct": round(final_pred["confidence_pct"], 1),
            "overall_depression_pct": round(final_pred["depression_pct"], 1),
            "analysis_coverage_pct": round(face_cov_pct, 1),
            "gaze_toward_camera_pct": round(gaze_cam_pct, 1),
            "blink_rate_per_min": round(blink_rate_min, 1),
            "median_yaw_deg": round(median_yaw, 1),
            "median_pitch_deg": round(median_pitch, 1),
            "timeline": self.timeline_predictions,
            "question_performance": q_breakdown,
            "json_export_path": str(json_path),
            "csv_export_path": str(csv_path),
            "video_path": str(self.video_path) if self.video_path else None,
        }

    def _compute_session_aggregate(self, records: List[Dict[str, Any]]) -> Dict[str, Optional[float]]:
        if not records:
            return {}
        keys = records[0]["metrics"].keys()
        out: Dict[str, Optional[float]] = {}
        for k in keys:
            vals = [r["metrics"][k] for r in records if r["metrics"].get(k) is not None]
            out[k] = float(np.mean(vals)) if vals else None
        return out

    def _export_records(
        self,
        records: List[Dict[str, Any]],
        session_features: Dict[str, Optional[float]],
        final_prediction: Dict[str, float],
    ):
        json_path = self.output_dir / f"{self.session_id}_report.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "session_id": self.session_id,
                    "seconds": records,
                    "session_features": session_features,
                    "final_prediction": final_prediction,
                },
                f,
                indent=2,
            )

        csv_path = self.output_dir / f"{self.session_id}_timeseries.csv"
        if records:
            metric_cols = sorted(records[0]["metrics"].keys())
            fieldnames = ["timestamp", "question_idx", "total_frames_in_sec", "valid_frames_in_sec", "valid_frame_ratio"] + metric_cols
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for rec in records:
                    row = {
                        "timestamp": rec["timestamp"],
                        "question_idx": rec["question_idx"],
                        "total_frames_in_sec": rec["total_frames_in_sec"],
                        "valid_frames_in_sec": rec["valid_frames_in_sec"],
                        "valid_frame_ratio": rec["valid_frame_ratio"],
                    }
                    for col in metric_cols:
                        row[col] = rec["metrics"].get(col)
                    writer.writerow(row)
        else:
            with open(csv_path, "w", encoding="utf-8") as f:
                f.write("timestamp\n")

        return json_path, csv_path