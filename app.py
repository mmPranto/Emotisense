import time
import cv2
import pandas as pd
import streamlit as st

from config import PrototypeConfig
from session_manager import InterviewSessionManager

st.set_page_config(page_title="EmotiSense", layout="wide", initial_sidebar_state="collapsed")

if "page" not in st.session_state:
    st.session_state.page = "welcome"
if "manager" not in st.session_state:
    st.session_state.manager = InterviewSessionManager(config=PrototypeConfig())
if "report_data" not in st.session_state:
    st.session_state.report_data = None
if "camera_enabled" not in st.session_state:
    st.session_state.camera_enabled = True
if "mic_enabled" not in st.session_state:
    st.session_state.mic_enabled = True

manager: InterviewSessionManager = st.session_state.manager


def format_mmss(seconds: float) -> str:
    s = max(0, int(seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


def render_top_navbar(breadcrumb: str = "", show_session_meta: bool = False, session_id: str = "IT-0248"):
    st.markdown(
        f"""
        <div style="background:#0B1220;color:#F8FAFC;padding:14px 24px;border-radius:10px;
                    display:flex;justify-content:space-between;align-items:center;margin-bottom:18px;">
            <div style="display:flex;align-items:center;gap:14px;">
                <span style="font-size:20px;font-weight:700;letter-spacing:0.3px;">🧠 EmotiSense</span>
                <span style="color:#94A3B8;font-size:13px;">{breadcrumb}</span>
            </div>
            <div style="display:flex;align-items:center;gap:12px;font-size:13px;">
                {"<span style='background:#1E293B;color:#93C5FD;padding:4px 10px;border-radius:999px;font-weight:600;'>SAMPLE SESSION</span>" if show_session_meta else ""}
                {f"<span style='color:#CBD5E1;'>{session_id}</span>" if show_session_meta else "<span style='color:#CBD5E1;'>Need help?</span>"}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==========================================
# PAGE 1: WELCOME / START SCREEN
# ==========================================
if st.session_state.page == "welcome":
    render_top_navbar()

    _, center_col, _ = st.columns([1.2, 1.6, 1.2])
    with center_col:
        st.markdown(
            """
            <div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:16px;
                        padding:36px 32px;text-align:center;box-shadow:0 8px 24px rgba(15,23,42,0.06);margin-top:40px;">
                <div style="background:#EFF6FF;color:#1D4ED8;padding:12px;border-radius:10px;
                            font-size:22px;margin-bottom:20px;">🎥</div>
                <h2 style="margin:0 0 10px 0;color:#0F172A;font-weight:700;">Welcome to EmotiSense!</h2>
                <p style="color:#475569;font-size:15px;line-height:1.5;margin-bottom:22px;">
                    Get ready to begin your interview journey. Track your performance,
                    explore AI-powered insights, and discover visual behavioral cues.
                </p>
                <div style="color:#64748B;font-size:13px;margin-bottom:8px;">
                    🛡️ A focused space for your interview practice.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        if st.button("🎥 Get Start  →", type="primary", use_container_width=True):
            manager.start_session(candidate_name="Alex Morgan", save_video=True)
            st.session_state.page = "live"
            st.rerun()

        st.markdown(
            "<p style='text-align:center;color:#64748B;font-size:13px;margin-top:14px;'>"
            "— Practice with purpose. Reflect with clarity.</p>",
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div style="margin-top:90px;padding-top:14px;border-top:1px solid #E2E8F0;
                    display:flex;justify-content:space-between;color:#94A3B8;font-size:12px;">
            <span>© 2026 Interview Tracker</span>
            <span>Privacy policy &nbsp;&nbsp; Terms of service</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==========================================
# PAGE 2: LIVE INTERVIEW SCREEN
# ==========================================
elif st.session_state.page == "live":
    render_top_navbar(
        breadcrumb="Workspace  /  Live interview",
        show_session_meta=True,
        session_id=manager.session_id or "IT-0248",
    )

    step_out = manager.step_frame() if manager.active else None
    elapsed_sec = step_out["elapsed_sec"] if step_out else 0.0

    head_l, head_r = st.columns([3, 1])
    with head_l:
        st.markdown("### Your interview, in progress &nbsp; <span style='font-size:14px;color:#64748B;font-weight:400;'>Behavioral practice</span>", unsafe_allow_html=True)
    with head_r:
        st.markdown(
            f"<div style='text-align:right;font-size:20px;font-weight:700;'>"
            f"<span style='color:#EF4444;font-size:12px;vertical-align:middle;'>● RECORDING</span> &nbsp; {format_mmss(elapsed_sec)}</div>",
            unsafe_allow_html=True,
        )

    left_col, right_col = st.columns([2.1, 1.0], gap="large")

    with left_col:
        has_face = step_out["frame_record"]["has_face"] if step_out else False
        status_text = "🟢 Face detected · tracking active" if has_face else "🟡 Searching for face..."
        st.caption(status_text)

        if step_out is not None and st.session_state.camera_enabled:
            rgb_frame = cv2.cvtColor(step_out["frame_bgr"], cv2.COLOR_BGR2RGB)
            st.image(rgb_frame, channels="RGB", use_container_width=True)
        else:
            st.info("Camera preview paused or waiting for frame.")

        q_idx = manager.current_question_idx
        q_total = len(manager.questions)
        q_obj = manager.questions[q_idx]

        st.markdown(
            f"""
            <div style="background:#0F172A;color:#F8FAFC;padding:18px 20px;border-radius:12px;margin-top:8px;">
                <div style="color:#60A5FA;font-size:12px;font-weight:700;letter-spacing:0.5px;">
                    QUESTION {q_idx + 1} OF {q_total} · {q_obj['category']}
                </div>
                <div style="font-size:18px;font-weight:500;margin-top:6px;">
                    {q_obj['text']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress((q_idx + 1) / q_total)

        c1, c2, c3, c4 = st.columns([1, 1, 1.2, 1.2])
        with c1:
            if st.button("🎙️ Mic on" if st.session_state.mic_enabled else "🔇 Mic off", use_container_width=True):
                st.session_state.mic_enabled = not st.session_state.mic_enabled
        with c2:
            if st.button("📹 Camera on" if st.session_state.camera_enabled else "🚫 Camera off", use_container_width=True):
                st.session_state.camera_enabled = not st.session_state.camera_enabled
        with c3:
            if st.button("Next Question →", use_container_width=True, disabled=(q_idx >= q_total - 1)):
                manager.set_question(q_idx + 1)
                st.rerun()
        with c4:
            if st.button("📵 End Call", type="primary", use_container_width=True):
                st.session_state.report_data = manager.end_session()
                st.session_state.page = "report"
                st.rerun()

    with right_col:
        pred = step_out["prediction"] if step_out else {"confidence_pct": 0.0, "depression_pct": 0.0}
        m = step_out["frame_record"]["metrics"] if step_out else {}

        g1, g2 = st.columns(2)
        with g1:
            st.metric("Behavioral confidence", f"{pred['confidence_pct']:.0f}%", "CURRENT")
        with g2:
            st.metric("Depression Marker", f"{pred['depression_pct']:.0f}%", "CURRENT")
        st.caption("🟢 ANALYZING")

        st.markdown("---")
        st.markdown("**Facial & gaze features** &nbsp; `MediaPipe Tasks`")
        gaze_label = "Toward camera" if m.get("camera_directed") == 1.0 else ("Away / angled" if m.get("camera_directed") == 0.0 else "—")
        yaw_v = m.get("head_yaw_deg")
        pitch_v = m.get("head_pitch_deg")
        pose_label = f"Yaw {yaw_v:+.0f}° · pitch {pitch_v:+.0f}°" if (yaw_v is not None and pitch_v is not None) else "—"
        blink_v = step_out["blink_rate_min"] if step_out else 0.0

        st.write(f"**Face detected:** {'Yes · tracking' if has_face else 'No'}")
        st.write(f"**Gaze direction:** {gaze_label}")
        st.write(f"**Head pose:** {pose_label}")
        st.write(f"**Blink rate:** {blink_v:.0f} / min")
        st.caption("Illustrative visual features · descriptive only")

        st.markdown("---")
        t1, t2, t3 = st.columns(3)
        t1.metric("Frames / sec", f"{step_out['fps_actual']:.0f}" if step_out else "0")
        t2.metric("Face detected", f"{step_out['face_coverage_pct']:.0f}%" if step_out else "0%")
        t3.metric("Questions", f"{q_idx + 1} / {q_total}")

    if manager.active:
        time.sleep(0.03)
        st.rerun()


# ==========================================
# PAGE 3: FINAL ANALYSIS REPORT SCREEN
# ==========================================
elif st.session_state.page == "report":
    rep = st.session_state.report_data or {}
    render_top_navbar(
        breadcrumb="Workspace  /  Session report",
        show_session_meta=True,
        session_id=rep.get("session_id", "IT-0248"),
    )

    top_l, top_r = st.columns([3, 1])
    with top_l:
        st.markdown("## Final analysis report &nbsp; `✓ Analysis complete`")
        st.caption(
            f"{rep.get('candidate_name', 'Alex Morgan')} · Behavioral practice · "
            f"{rep.get('timestamp_label', '')} · Session {rep.get('session_id', '')}"
        )
    with top_r:
        json_file = rep.get("json_export_path")
        if json_file:
            with open(json_file, "rb") as f:
                st.download_button(
                    "⬇️ Download Report",
                    data=f,
                    file_name=f"{rep.get('session_id', 'session')}_report.json",
                    mime="application/json",
                    type="primary",
                    use_container_width=True,
                )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Interview duration", format_mmss(rep.get("duration_sec", 0)), "complete recording")
    k2.metric("Total questions", str(rep.get("total_questions", 4)), "responses recorded")
    k3.metric("Overall confidence", f"{rep.get('overall_confidence_pct', 0):.0f}%", "behavioral estimate")
    k4.metric("Analysis coverage", f"{rep.get('analysis_coverage_pct', 0):.0f}%", "face detected in frames")

    st.write("")
    c_left, c_right = st.columns([1.6, 1.0], gap="large")

    timeline = rep.get("timeline", [])
    df_tl = pd.DataFrame(timeline) if timeline else pd.DataFrame(
        {"second": [1], "confidence_pct": [rep.get("overall_confidence_pct", 0)], "depression_pct": [rep.get("overall_depression_pct", 0)]}
    )

    with c_left:
        st.subheader("Confidence throughout the interview")
        st.caption("Behavioral estimate across the complete recording")
        st.line_chart(df_tl.set_index("second")[["confidence_pct"]], height=220)

        st.subheader("Depression throughout the interview")
        st.caption("Behavioral estimate across the complete recording")
        st.line_chart(df_tl.set_index("second")[["depression_pct"]], height=220)

    with c_right:
        st.subheader("Observed behavior")
        st.caption("MediaPipe Tasks")
        ob1, ob2, ob3 = st.columns(3)
        ob1.metric("Face detected", f"{rep.get('analysis_coverage_pct', 0):.0f}%")
        ob2.metric("Gaze toward camera", f"{rep.get('gaze_toward_camera_pct', 0):.0f}%")
        ob3.metric("Blink rate", f"{rep.get('blink_rate_per_min', 0):.0f}/min")

        st.write(f"**Median head pose:** Yaw {rep.get('median_yaw_deg', 0):+.0f}° · pitch {rep.get('median_pitch_deg', 0):+.0f}°")
        st.caption("Descriptive visual cues only. Gaze and facial movement do not establish intent, ability, or a clinical condition.")

        st.markdown("---")
        st.subheader("Question-wise performance")
        for item in rep.get("question_performance", []):
            st.write(f"**0{item['index']}** {item['title']} — `{format_mmss(item['duration_sec'])}` · **{item['confidence_pct']:.0f}%**")
            st.progress(min(1.0, max(0.0, item["confidence_pct"] / 100.0)))

    st.write("")
    if st.button("← Start New Practice Session"):
        st.session_state.page = "welcome"
        st.rerun()