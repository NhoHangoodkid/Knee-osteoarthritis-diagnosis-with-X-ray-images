"""Streamlit viewer for bilateral examples from the held-out test split."""

import base64
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image

from src.backend.config.settings import BackendSettings
from src.backend.inference.pipeline import KneeInferencePipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_DATA_DIR = PROJECT_ROOT / "Data" / "test"


def find_bilateral_test_pairs():
    """Return only patients with both left and right images in the test split."""
    patients = {}
    if not TEST_DATA_DIR.is_dir():
        raise FileNotFoundError(f"Test split not found: {TEST_DATA_DIR}")

    for grade_dir in TEST_DATA_DIR.iterdir():
        if not grade_dir.is_dir() or grade_dir.name not in {"0", "1", "2", "3", "4"}:
            continue
        for image_path in grade_dir.iterdir():
            side = image_path.stem[-1:].upper()
            if not image_path.is_file() or image_path.suffix.lower() != ".png":
                continue
            if side not in {"L", "R"} or len(image_path.stem) < 2:
                continue
            patient_id = image_path.stem[:-1]
            patients.setdefault(patient_id, {})[side] = {
                "path": image_path,
                "grade": grade_dir.name,
            }

    return {
        patient_id: sides
        for patient_id, sides in sorted(patients.items())
        if {"L", "R"}.issubset(sides)
    }


def choose_demo_pairs(patients):
    """Choose three stable examples spanning low, medium, and high test grades."""
    if len(patients) < 3:
        raise ValueError("At least three bilateral test pairs are required.")

    chosen = {}
    for target_grade in (0, 2, 4):
        remaining = {
            patient_id: sides
            for patient_id, sides in patients.items()
            if patient_id not in chosen
        }
        patient_id = min(
            remaining,
            key=lambda key: (
                abs(
                    (
                        int(remaining[key]["L"]["grade"])
                        + int(remaining[key]["R"]["grade"])
                    )
                    / 2
                    - target_grade
                ),
                abs(
                    int(remaining[key]["L"]["grade"])
                    - int(remaining[key]["R"]["grade"])
                ),
                key,
            ),
        )
        chosen[patient_id] = remaining[patient_id]
    return chosen


@st.cache_resource(show_spinner="Đang tải các model...")
def load_pipeline():
    """Load model sessions once and reuse them across Streamlit reruns."""
    return KneeInferencePipeline(BackendSettings.load())


def set_selected_pair(patient_id):
    st.session_state["selected_pair_id"] = patient_id


def image_bytes(data_url):
    """Decode an image data URL returned by the existing inference pipeline."""
    _, separator, encoded = data_url.partition(",")
    if not separator:
        raise ValueError("Inference returned an invalid image preview.")
    return base64.b64decode(encoded, validate=True)


def image_for_display(data):
    """Enlarge small previews for the UI without changing model input pixels."""
    with Image.open(BytesIO(data)) as opened_image:
        image = opened_image.convert("RGB")
    target_side = 768
    scale = max(1.0, target_side / max(image.size))
    if scale > 1.0:
        image = image.resize(
            (round(image.width * scale), round(image.height * scale)),
            Image.Resampling.LANCZOS,
        )
    return image


def main():
    st.set_page_config(page_title="Demo X-quang gối", layout="wide")
    st.title("Demo dự đoán KL từ X-quang gối")
    st.caption(
        "Luân phiên xem ba cặp ảnh trái/phải mẫu từ tập test."
    )
    st.warning(
        "Kết quả chỉ phục vụ demo nghiên cứu, không dùng để chẩn đoán y khoa."
    )

    all_patients = find_bilateral_test_pairs()
    if len(all_patients) < 3:
        st.error("Cần ít nhất ba cặp ảnh trái/phải trong Data/test.")
        return

    patients = choose_demo_pairs(all_patients)
    patient_ids = list(patients)
    selected_id = st.selectbox(
        "Cặp ảnh",
        patient_ids,
        format_func=lambda patient_id: f"Cặp {patient_ids.index(patient_id) + 1} — {patient_id}",
        key="selected_pair_id",
    )
    current_index = patient_ids.index(selected_id)
    previous_column, next_column = st.columns(2)
    previous_column.button(
        "← Cặp trước",
        on_click=set_selected_pair,
        args=(patient_ids[(current_index - 1) % len(patient_ids)],),
        width="stretch",
    )
    next_column.button(
        "Cặp tiếp →",
        on_click=set_selected_pair,
        args=(patient_ids[(current_index + 1) % len(patient_ids)],),
        width="stretch",
    )
    selected_pair = patients[selected_id]

    st.subheader("Ảnh đã chọn")
    preview_columns = st.columns(2)
    for column, side, title in (
        (preview_columns[0], "L", "Chân trái"),
        (preview_columns[1], "R", "Chân phải"),
    ):
        with column:
            st.image(
                image_for_display(selected_pair[side]["path"].read_bytes()),
                caption=title,
                width="stretch",
            )
    st.caption(
        "Ảnh preview được phóng lớn để xem; ảnh gốc vẫn được dùng cho inference."
    )

    if st.button("Phân tích hai ảnh", type="primary"):
        with st.spinner("Đang chạy pipeline trên hai ảnh..."):
            result = load_pipeline().predict_pair(
                selected_pair["L"]["path"].read_bytes(),
                selected_pair["R"]["path"].read_bytes(),
                clinical_context_provided=False,
                include_attention=True,
            )
        st.session_state["bilateral_result"] = {
            "patient_id": selected_id,
            "result": result,
        }

    stored = st.session_state.get("bilateral_result")
    if not stored or stored["patient_id"] != selected_id:
        return

    result = stored["result"]
    st.subheader("Kết quả")
    show_heatmap = st.checkbox(
        "Hiện attention map của classifier",
        value=True,
        help="Attention map cho biết các token ảnh được mô hình chú ý; đây không phải lời giải thích chẩn đoán.",
    )

    side_columns = st.columns(2)
    for column, side, title in (
        (side_columns[0], "left", "Chân trái"),
        (side_columns[1], "right", "Chân phải"),
    ):
        side_result = getattr(result, side)
        with column:
            st.subheader(title)
            st.metric("KL dự đoán", side_result.predicted_kl_grade)
            image_name = "classifier_attention" if show_heatmap else "original"
            st.image(
                image_for_display(image_bytes(side_result.images[image_name])),
                caption=(
                    "Ảnh gốc + classifier attention"
                    if show_heatmap
                    else "Ảnh gốc"
                ),
                width="stretch",
            )
    if show_heatmap:
        st.caption(
            "Attention rollout được lấy từ 12 lớp ViT, phóng nội suy lên toàn ảnh "
            "(không giới hạn theo ROI); đây chỉ là trực quan hóa tham khảo."
        )

if __name__ == "__main__":
    main()
