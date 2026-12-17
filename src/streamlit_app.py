from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from backend.config.settings import BackendSettings
from backend.imaging import (
    ImageInputError,
    build_activation_overlay,
    build_residual_heatmap,
    decode_xray,
)


st.set_page_config(
    page_title="Knee X-ray Osteoarthritis Review",
    layout="wide",
    initial_sidebar_state="collapsed",
)

VIEW_HEATMAP = "Heatmap"
VIEW_ORIGINAL = "Original"
VIEW_RECON = "Reconstruction"
VIEW_GRADCAM = "Grad-CAM"
VIEW_OPTIONS = [VIEW_HEATMAP, VIEW_ORIGINAL, VIEW_RECON, VIEW_GRADCAM]
HEATMAP_SENSITIVITY = 1
DEMO_IMAGES = {
    "left": ("Data/test/3/9012867L.png", "KL3 ref"),
    "right": ("Data/test/4/9012867R.png", "KL4 ref"),
}

KL_LABELS = {
    "0": "No osteoarthritis",
    "1": "Doubtful OA",
    "2": "Minimal OA",
    "3": "Moderate OA",
    "4": "Severe OA",
}
KL_COLORS = {
    "0": "#6BAED6",
    "1": "#4292C6",
    "2": "#2171B5",
    "3": "#15599E",
    "4": "#0B3C75",
}

st.markdown(
    """
    <style>
    :root {
        --ink: #0F2942;
        --muted: #5A7694;
        --line: #CFE0F5;
        --blue: #1565C0;
        --blue-dark: #0D47A1;
        --blue-soft: #EBF3FC;
        --canvas: #F4F8FD;
        --viewer: #071626;
    }

    html, body, .stApp {
        font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
        background: var(--canvas);
        color: var(--ink);
    }
    .stMarkdown, .stButton button, label, [data-testid="stCaptionContainer"] {
        font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    }
    #MainMenu, footer, [data-testid="stHeader"], [data-testid="stStatusWidget"] {
        display: none !important;
    }
    .block-container {
        max-width: 100% !important;
        padding: 0.5rem 1rem 0.55rem !important;
    }

    /* Top clinical workstation header (blue & white) */
    .app-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.4rem 0.8rem;
        margin-bottom: 0.55rem;
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 10px;
        box-shadow: 0 1px 3px rgba(21, 101, 192, 0.06);
    }
    .app-brand {
        display: flex;
        align-items: center;
        gap: 0.65rem;
    }
    .app-mark {
        width: 1.95rem;
        height: 1.95rem;
        border-radius: 7px;
        background: var(--blue);
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.15rem;
        font-weight: 700;
        flex-shrink: 0;
    }
    .app-title {
        color: var(--ink);
        font-size: 1.02rem;
        font-weight: 700;
        line-height: 1.15;
    }
    .app-sub {
        color: var(--muted);
        font-size: 0.74rem;
        line-height: 1.2;
    }
    .status-chip {
        font-size: 0.72rem;
        font-weight: 600;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        background: var(--blue-soft);
        color: var(--blue);
        border: 1px solid #C2DAF6;
        white-space: nowrap;
    }
    .status-chip.done {
        background: var(--blue);
        color: #FFFFFF;
        border-color: var(--blue);
    }

    /* Left dual X-ray panels (crisp white frame + high-contrast navy-blue viewport) */
    [class*="st-key-panel_"] {
        background: #FFFFFF !important;
        border: 1px solid var(--line) !important;
        border-radius: 10px;
        padding: 0.5rem 0.6rem 0.55rem;
        box-shadow: 0 1px 4px rgba(21, 101, 192, 0.06);
    }
    [class*="st-key-panel_"] [data-testid="stVerticalBlock"] {
        gap: 0.35rem !important;
    }
    .panel-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        min-height: 1.55rem;
        padding: 0 0.05rem;
    }
    .panel-head-left {
        display: flex;
        align-items: center;
        gap: 0.45rem;
        min-width: 0;
    }
    .side-marker {
        width: 1.4rem;
        height: 1.4rem;
        border-radius: 50%;
        border: 1.5px solid var(--blue);
        color: var(--blue);
        background: var(--blue-soft);
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 0.72rem;
        flex-shrink: 0;
    }
    .panel-title {
        color: var(--ink);
        font-weight: 700;
        font-size: 0.88rem;
        white-space: nowrap;
    }
    .panel-meta {
        color: var(--muted);
        font-size: 0.72rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .panel-badge {
        color: #FFFFFF;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 0.14rem 0.52rem;
        border-radius: 999px;
        white-space: nowrap;
        flex-shrink: 0;
    }

    /* Maximize the X-ray viewport area */
    [data-testid="stImage"] {
        background: var(--viewer);
        border: 1px solid #C6DCF4;
        border-radius: 8px;
        height: calc(100vh - 182px);
        min-height: 410px;
        max-height: 78vh;
        display: flex;
        align-items: center;
        justify-content: center;
        overflow: hidden;
    }
    [data-testid="stImage"] > div {
        width: 100%;
        height: 100%;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    [data-testid="stImage"] img {
        width: 100%;
        height: 100%;
        max-height: 100%;
        object-fit: contain !important;
    }

    /* Compact blue & white uploader strip under each viewport */
    [data-testid="stFileUploader"] {
        padding: 0;
    }
    [data-testid="stFileUploaderDropzone"] {
        min-height: 2.2rem !important;
        padding: 0.25rem 0.6rem !important;
        background: var(--blue-soft) !important;
        border: 1px dashed #9AC2EE !important;
        border-radius: 7px !important;
        color: var(--ink) !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--blue) !important;
        background: #E2EEFB !important;
    }
    [data-testid="stFileUploaderDropzoneInstructions"] {
        font-size: 0.74rem !important;
        color: var(--muted) !important;
    }
    [data-testid="stFileUploaderDropzoneInstructions"] small { display: none; }
    [data-testid="stFileUploaderDropzone"] button {
        font-size: 0.73rem !important;
        font-weight: 600 !important;
        padding: 0.18rem 0.6rem !important;
        background: #FFFFFF !important;
        color: var(--blue) !important;
        border: 1px solid #B5D2F2 !important;
        border-radius: 6px !important;
        white-space: nowrap !important;
    }
    [data-testid="stFileUploaderFile"] { display: none; }

    /* Right compact inspector rail (strict alignment & uniform vertical gap) */
    .st-key-inspector_controls,
    .st-key-inspector_results {
        background: #FFFFFF;
        border: 1px solid var(--line) !important;
        border-radius: 10px;
        padding: 0.65rem 0.75rem;
        box-shadow: 0 1px 3px rgba(21, 101, 192, 0.05);
    }
    .st-key-inspector_controls [data-testid="stVerticalBlock"],
    .st-key-inspector_results [data-testid="stVerticalBlock"] {
        gap: 0.45rem !important;
    }
    .rail-kicker {
        color: var(--blue);
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin: 0;
        line-height: 1.2;
    }

    /* Force segmented control to span full width evenly */
    [data-testid="stSegmentedControl"],
    [data-testid="stSegmentedControl"] > div {
        width: 100% !important;
    }
    [data-testid="stSegmentedControl"] [role="radiogroup"],
    [data-testid="stSegmentedControl"] > div > div {
        display: flex !important;
        width: 100% !important;
    }
    [data-testid="stSegmentedControl"] button {
        flex: 1 1 0 !important;
        justify-content: center !important;
        font-size: 0.76rem !important;
        padding-left: 0.35rem !important;
        padding-right: 0.35rem !important;
        white-space: nowrap !important;
    }

    /* Primary button blue & white */
    .st-key-inspector_controls .stButton button[kind="primary"] {
        background: var(--blue) !important;
        border-color: var(--blue) !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
    }
    .st-key-inspector_controls .stButton button[kind="primary"]:hover:not(:disabled) {
        background: var(--blue-dark) !important;
        border-color: var(--blue-dark) !important;
    }

    .rail-hint {
        color: var(--muted);
        font-size: 0.73rem;
        background: var(--blue-soft);
        border: 1px solid #D5E6FA;
        border-radius: 6px;
        padding: 0.32rem 0.55rem;
        margin: 0;
        line-height: 1.3;
        text-align: center;
    }
    .rail-hint b { color: var(--blue); }

    /* Single clean spinning circle during inference (no progress bar) */
    .processing-wrap {
        display: flex;
        justify-content: center;
        align-items: center;
        padding: 0.25rem 0 0.05rem;
    }
    .processing-circle {
        width: 1.45rem;
        height: 1.45rem;
        border: 2.5px solid #D5E6FA;
        border-top-color: var(--blue);
        border-radius: 50%;
        animation: knee-spin 0.75s linear infinite;
    }
    @keyframes knee-spin {
        to { transform: rotate(360deg); }
    }

    /* Compact KL confidence cards inside the right rail */
    .kl-card {
        padding: 0.5rem 0.58rem;
        border: 1px solid #DCE9F8;
        border-radius: 8px;
        background: #F9FCFF;
        margin-bottom: 0.45rem;
    }
    .kl-card:last-of-type { margin-bottom: 0; }
    .kl-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.4rem;
        margin-bottom: 0.15rem;
    }
    .kl-side {
        color: var(--ink);
        font-weight: 700;
        font-size: 0.82rem;
    }
    .kl-pill {
        color: #FFFFFF;
        font-weight: 700;
        font-size: 0.74rem;
        padding: 0.1rem 0.5rem;
        border-radius: 999px;
        white-space: nowrap;
    }
    .kl-sub {
        display: flex;
        justify-content: space-between;
        align-items: center;
        color: var(--muted);
        font-size: 0.72rem;
        margin-bottom: 0.35rem;
    }
    .prob-row {
        display: flex;
        align-items: center;
        gap: 0.4rem;
        margin: 0.11rem 0;
        font-size: 0.71rem;
        color: var(--muted);
        line-height: 1.25;
    }
    .prob-name { width: 2.35rem; flex-shrink: 0; }
    .prob-track {
        flex: 1;
        height: 0.34rem;
        background: #E4EEF9;
        border-radius: 999px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 999px;
        background: #A9C7E8;
    }
    .prob-row.top {
        color: var(--ink);
        font-weight: 700;
    }
    .prob-value {
        width: 2.45rem;
        text-align: right;
        font-variant-numeric: tabular-nums;
        flex-shrink: 0;
    }

    .kl-empty {
        padding: 0.7rem 0.6rem;
        border: 1px dashed var(--line);
        border-radius: 8px;
        background: var(--blue-soft);
        color: var(--muted);
        font-size: 0.75rem;
        line-height: 1.4;
        text-align: center;
    }
    .kl-legend {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        gap: 0.25rem 0.35rem;
        margin-top: 0.2rem;
        padding-top: 0.4rem;
        border-top: 1px solid #E6F0FA;
        font-size: 0.67rem;
        color: var(--muted);
    }
    .legend-dot {
        display: inline-block;
        width: 0.46rem;
        height: 0.46rem;
        border-radius: 50%;
        margin-right: 0.2rem;
        vertical-align: middle;
    }
    .disclaimer {
        color: var(--muted);
        font-size: 0.68rem;
        line-height: 1.35;
        margin-top: 0.25rem;
        padding: 0 0.15rem;
    }

    @media (max-height: 820px) {
        .block-container { padding-top: 0.35rem !important; }
        .app-bar { margin-bottom: 0.4rem; padding: 0.3rem 0.65rem; }
        [data-testid="stImage"] {
            height: calc(100vh - 160px);
            min-height: 330px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_settings():
    return BackendSettings.load()


@st.cache_resource(show_spinner=False)
def start_background_warmup() -> bool:
    """Pre-import heavy ML modules in a daemon thread so the UI opens immediately."""
    def _preload():
        try:
            import torch  # noqa: F401
            import ultralytics  # noqa: F401
            from backend.inference.pipeline import KneeInferencePipeline  # noqa: F401
        except Exception:
            pass

    threading.Thread(target=_preload, name="knee-ml-warmup", daemon=True).start()
    return True


@st.cache_resource(show_spinner=False)
def load_pipeline():
    from backend.inference.pipeline import KneeInferencePipeline

    return KneeInferencePipeline(get_settings())


@st.cache_data(show_spinner=False)
def load_demo_image(relative_path: str) -> bytes:
    return (PROJECT_ROOT / relative_path).read_bytes()


@st.cache_data(show_spinner=False, max_entries=16)
def decode_xray_cached(image_bytes: bytes, max_pixels: int):
    return decode_xray(image_bytes, max_pixels).rgb


def build_view_cache(result: dict) -> dict[str, Any]:
    """Precompute the available display modes once per analysis run."""
    views = {
        VIEW_HEATMAP: build_residual_heatmap(
            result["original"],
            result["reconstructed"],
            result["roi_mask"],
            sensitivity=HEATMAP_SENSITIVITY,
        ),
        VIEW_ORIGINAL: result["original"],
        VIEW_RECON: result["reconstructed"],
    }
    if "gradcam_map" in result:
        views[VIEW_GRADCAM] = build_activation_overlay(
            result["original"],
            result["gradcam_map"],
        )
    return views


def image_identity(image_bytes: bytes | None) -> int | None:
    return hash(image_bytes) if image_bytes is not None else None


def render_panel_header(
    header_slot: Any,
    title: str,
    marker: str,
    meta_text: str,
    side_result: dict | None,
) -> None:
    badge_html = ""
    if side_result is not None:
        grade = str(side_result["predicted_kl_grade"])
        color = KL_COLORS.get(grade, "#1565C0")
        top_prob = side_result["probabilities"].get(grade, 0.0) * 100
        badge_html = (
            f'<span class="panel-badge" style="background:{color}">'
            f"KL {grade} · {top_prob:.0f}%</span>"
        )

    header_slot.markdown(
        f'<div class="panel-head">'
        f'<div class="panel-head-left">'
        f'<span class="side-marker">{marker}</span>'
        f'<span class="panel-title">{title}</span>'
        f'<span class="panel-meta">{meta_text}</span>'
        f"</div>"
        f"{badge_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_knee_panel(
    title: str,
    marker: str,
    panel_key: str,
    uploader_key: str,
    image_key: str,
    demo_image: bytes,
    demo_name: str,
) -> tuple[bytes | None, Any | None, Any | None, Any | None, str]:
    with st.container(key=panel_key):
        header_slot = st.empty()
        image_slot = st.empty()
        uploaded_file = st.file_uploader(
            f"Replace {title.lower()} X-ray",
            type=["png", "jpg", "jpeg"],
            max_upload_size=get_settings().max_upload_bytes // (1024 * 1024),
            key=uploader_key,
            label_visibility="collapsed",
        )

        image_bytes = uploaded_file.getvalue() if uploaded_file is not None else demo_image
        source_name = uploaded_file.name if uploaded_file is not None else demo_name
        st.session_state[image_key] = None

        try:
            rgb = decode_xray_cached(image_bytes, get_settings().max_image_pixels)
        except ImageInputError as exc:
            render_panel_header(header_slot, title, marker, "", None)
            st.error(f"Could not read this image: {exc}")
            return None, None, None, None, ""

        st.session_state[image_key] = image_bytes
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        meta_text = f"{source_name} · {width}×{height}"
        return image_bytes, rgb, image_slot, header_slot, meta_text


def render_compact_kl_card(title: str, result: dict) -> str:
    grade = str(result["predicted_kl_grade"])
    color = KL_COLORS.get(grade, "#1565C0")
    label = KL_LABELS.get(grade, "")
    top_conf = result["probabilities"].get(grade, 0.0) * 100

    rows = []
    for key, probability in result["probabilities"].items():
        key = str(key)
        is_top = key == grade
        top_cls = " top" if is_top else ""
        pct = probability * 100
        fill_style = f"width:{pct:.0f}%;background:{color};" if is_top else f"width:{pct:.0f}%;"
        rows.append(
            f'<div class="prob-row{top_cls}">'
            f'<span class="prob-name">KL {key}</span>'
            f'<div class="prob-track"><div class="prob-fill" style="{fill_style}"></div></div>'
            f'<span class="prob-value">{pct:.0f}%</span>'
            f"</div>"
        )

    return (
        '<div class="kl-card">'
        f'<div class="kl-head">'
        f'<span class="kl-side">{title}</span>'
        f'<span class="kl-pill" style="background:{color}">KL {grade}</span>'
        f"</div>"
        f'<div class="kl-sub"><span>{label}</span><span>Conf: {top_conf:.0f}%</span></div>'
        + "".join(rows)
        + "</div>"
    )


start_background_warmup()
stored_results = st.session_state.get("bilateral_result")
app_bar_slot = st.empty()

# Left (~75%): two large dual X-ray viewports; Right (~25%): compact controls & KL confidence.
viewer_area, inspector_rail = st.columns([3.0, 1.0], gap="small")

with viewer_area:
    left_column, right_column = st.columns(2, gap="small")
    with left_column:
        left_bytes, left_preview, left_slot, left_header, left_meta = render_knee_panel(
            "Left Knee",
            "L",
            "panel_left",
            "left_xray_uploader",
            "left_image_bytes",
            load_demo_image(DEMO_IMAGES["left"][0]),
            f"{Path(DEMO_IMAGES['left'][0]).name} ({DEMO_IMAGES['left'][1]})",
        )
    with right_column:
        right_bytes, right_preview, right_slot, right_header, right_meta = render_knee_panel(
            "Right Knee",
            "R",
            "panel_right",
            "right_xray_uploader",
            "right_image_bytes",
            load_demo_image(DEMO_IMAGES["right"][0]),
            f"{Path(DEMO_IMAGES['right'][0]).name} ({DEMO_IMAGES['right'][1]})",
        )

current_ids = (image_identity(left_bytes), image_identity(right_bytes))
if stored_results and stored_results["image_ids"] != current_ids:
    st.session_state.pop("bilateral_result", None)
    stored_results = None

has_results = stored_results is not None and left_bytes is not None and right_bytes is not None
both_loaded = left_bytes is not None and right_bytes is not None

status_text = "Analysis Complete" if has_results else "Demo Ready"
status_cls = "status-chip done" if has_results else "status-chip"
app_bar_slot.markdown(
    f"""
    <div class="app-bar">
        <div class="app-brand">
            <div class="app-mark">+</div>
            <div>
                <div class="app-title">Knee Osteoarthritis X-ray Workstation</div>
                <div class="app-sub">Bilateral AP/PA Radiograph · Reconstruction Heatmap · KL Grading</div>
            </div>
        </div>
        <span class="{status_cls}">{status_text}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if left_header is not None:
    render_panel_header(
        left_header,
        "Left Knee",
        "L",
        left_meta,
        stored_results["results"][0] if has_results else None,
    )
if right_header is not None:
    render_panel_header(
        right_header,
        "Right Knee",
        "R",
        right_meta,
        stored_results["results"][1] if has_results else None,
    )

with inspector_rail:
    with st.container(key="inspector_controls"):
        st.markdown('<div class="rail-kicker">Viewport &amp; Analysis</div>', unsafe_allow_html=True)
        generate_gradcam = st.checkbox(
            "Generate Grad-CAM",
            value=False,
            disabled=not both_loaded,
            key="generate_gradcam",
        )
        has_gradcam = has_results and all(
            VIEW_GRADCAM in result["views"]
            for result in stored_results["results"]
        )
        view_options = VIEW_OPTIONS if has_gradcam else VIEW_OPTIONS[:-1]
        view_mode = st.segmented_control(
            "View mode",
            view_options,
            default=VIEW_HEATMAP,
            format_func=lambda opt: "Recon" if opt == VIEW_RECON else opt,
            disabled=not has_results,
            key="view_mode",
            label_visibility="collapsed",
        ) or VIEW_HEATMAP

        analyze_clicked = st.button(
            "Analyze both knees",
            type="primary",
            width="stretch",
            disabled=not both_loaded,
        )

        processing_slot = st.empty()
        if has_results and generate_gradcam and not has_gradcam:
            hint_text = "Click <b>Analyze both knees</b> again to generate Grad-CAM."
        elif has_results:
            hint_text = f"Active view: <b>{view_mode}</b>"
        elif not both_loaded:
            hint_text = "Upload one X-ray per knee."
        else:
            hint_text = "Click <b>Analyze both knees</b> to run."
        st.markdown(f'<div class="rail-hint">{hint_text}</div>', unsafe_allow_html=True)

    with st.container(key="inspector_results"):
        st.markdown('<div class="rail-kicker">KL Grade &amp; Confidence</div>', unsafe_allow_html=True)
        results_slot = st.empty()
        if has_results:
            results_slot.markdown(
                render_compact_kl_card("Left Knee (L)", stored_results["results"][0])
                + render_compact_kl_card("Right Knee (R)", stored_results["results"][1]),
                unsafe_allow_html=True,
            )
        else:
            results_slot.markdown(
                '<div class="kl-empty">'
                "Run analysis to view KL grades and confidence."
                "</div>",
                unsafe_allow_html=True,
            )

        legend_items = "".join(
            f'<span><span class="legend-dot" style="background:{KL_COLORS[g]}"></span>KL{g}</span>'
            for g in ("0", "1", "2", "3", "4")
        )
        st.markdown(f'<div class="kl-legend">{legend_items}</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="disclaimer">Research decision-support demo only. Not a clinical diagnosis. '
        "Grad-CAM is experimental and not a validated explanation.</div>",
        unsafe_allow_html=True,
    )

if analyze_clicked and both_loaded:
    processing_slot.markdown(
        '<div class="processing-wrap"><div class="processing-circle"></div></div>',
        unsafe_allow_html=True,
    )
    pipeline = load_pipeline()
    raw_results = pipeline.predict_pair_raw(
        left_bytes,
        right_bytes,
        include_gradcam=generate_gradcam,
    )
    results = [
        {
            "predicted_kl_grade": item["predicted_kl_grade"],
            "probabilities": item["probabilities"],
            "views": build_view_cache(item),
        }
        for item in raw_results
    ]
    st.session_state["bilateral_result"] = {"image_ids": current_ids, "results": results}
    st.rerun()

if has_results:
    results = stored_results["results"]
    for result, slot in zip(results, (left_slot, right_slot)):
        if slot is None:
            continue
        slot.image(
            result["views"].get(view_mode, result["views"][VIEW_HEATMAP]),
            width="stretch",
        )
else:
    if left_slot is not None and left_preview is not None:
        left_slot.image(left_preview, width="stretch")
    if right_slot is not None and right_preview is not None:
        right_slot.image(right_preview, width="stretch")
