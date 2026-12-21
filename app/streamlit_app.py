import hashlib

import requests
import streamlit as st

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import (
    API_URL,
    APP_NAME,
    MODEL_NAME,
)


st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
)


if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

if "gradcam_image" not in st.session_state:
    st.session_state.gradcam_image = None


st.title(f"{APP_NAME}")

st.caption(
    "AI-powered plant disease screening "
    f"using {MODEL_NAME}"
)


with st.sidebar:

    st.header("System Information")

    st.write(
        f"Model: **{MODEL_NAME}**"
    )

    st.write(
        "Backend: **FastAPI**"
    )

    st.write(
        "Inference: **CPU or CUDA, depending on backend environment**"
    )

    st.divider()

    st.info(
        "This system provides AI-assisted screening "
        "and should not replace professional agricultural diagnosis."
    )


# API advertises experimental crops only once activation files are present.
try:
    crop_info = requests.get(f"{API_URL}/supported-crops", timeout=5)
    crop_info.raise_for_status()
    crop_data = crop_info.json()
    crop_options = tuple(crop_data["crops"])
    crop_organs = {
        name: details["organ"]
        for name, details in crop_data.get("expansion", {}).items()
    }
except (requests.RequestException, KeyError, ValueError, TypeError):
    crop_options = ("Potato", "Tomato", "Grapes")
    crop_organs = {}

crop_organs.setdefault("Potato", "leaf")
crop_organs.setdefault("Tomato", "leaf")
crop_organs.setdefault("Grapes", "leaf")

selected_crop = st.selectbox(
    "Select the crop to analyze",
    options=crop_options,
    index=0,
    help="Potato/Tomato use V2. Other activated crops use separate experimental models.",
)

selected_organ = crop_organs.get(selected_crop, "leaf")

if selected_crop == "Grapes":
    st.warning(
        "Grapes is an experimental four-class model trained on a provisional dataset. "
        "Select it only for confirmed grape leaves. Calibration and similarity advisory "
        "are not proof of field accuracy or crop identity."
    )
elif selected_crop not in ("Potato", "Tomato"):
    st.warning(
        f"Experimental {selected_crop} screening. Upload only a confirmed "
        f"{selected_organ}; crop/organ identity is not automatically verified. "
        "Independent field validation is pending."
    )

uploaded_file = st.file_uploader(
    f"Upload a {selected_crop} {selected_organ} image",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
)


# Never display a prior crop/file result after the user switches selection.
_selection_key = (
    selected_crop,
    uploaded_file.name if uploaded_file is not None else None,
    hashlib.sha256(uploaded_file.getvalue()).hexdigest() if uploaded_file is not None else None,
)
if st.session_state.get("_selection_key") != _selection_key:
    st.session_state["_selection_key"] = _selection_key
    st.session_state.analysis_result = None
    st.session_state.gradcam_image = None

if uploaded_file is not None:

    col1, col2 = st.columns(
        [1, 1]
    )

    with col1:

        st.subheader(
            "Uploaded Image"
        )

        st.image(
            uploaded_file,
            use_container_width=True,
        )

    with col2:

        st.subheader(
            "Analysis"
        )

        analyze = st.button(
            "🔍 Analyze Image",
            type="primary",
            use_container_width=True,
        )

        if analyze:

            with st.spinner(
                "Analyzing image..."
            ):

                try:

                    files = {
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type,
                        )
                    }

                    response = requests.post(
                        f"{API_URL}/predict-crop",
                        files=files,
                        data={"crop": selected_crop},
                        timeout=120,
                    )

                except requests.RequestException as exc:

                    st.error(
                        "Could not connect to the "
                        "FastAPI backend."
                    )

                    st.code(
                        str(exc)
                    )

                    st.stop()

                if response.status_code != 200:

                    st.error(
                        f"API request failed "
                        f"(HTTP {response.status_code})."
                    )

                    try:
                        st.json(
                            response.json()
                        )

                    except Exception:
                        st.write(
                            response.text
                        )

                    st.stop()

                st.session_state.analysis_result = (
                    response.json()["result"]
                )

                st.session_state.gradcam_image = None

            st.success(
                "Analysis completed."
            )


    result = (
        st.session_state.analysis_result
    )


    if result is not None:

        prediction = result[
            "prediction"
        ]

        disease = result[
            "disease"
        ]

        ood = result.get("ood")

        if ood is not None and result.get("experimental"):
            st.subheader(f"{selected_crop} Similarity Advisory")
            st.metric("Nearest training-class similarity", f"{ood['similarity']:.4f}")
            st.caption(f"Internal validation reference threshold: {ood['threshold']:.4f}")
            if ood["is_ood"]:
                st.warning(
                    "Low similarity to the selected model’s training classes. "
                    "Treat this prediction as highly uncertain and request expert review."
                )
            else:
                st.info(
                    "Similarity falls within the internal validation range. "
                    "This does NOT establish crop/organ identity or a correct diagnosis."
                )
            st.caption(ood["warning"])

        elif ood is not None:

            st.subheader(
                "🛡️ Input Novelty Check"
            )

            ood_col1, ood_col2 = st.columns(2)

            with ood_col1:
                if ood["is_ood"]:
                    st.warning(
                        "⚠️ Out-of-distribution"
                    )
                else:
                    st.success(
                        "✅ In-distribution"
                    )

            with ood_col2:
                st.metric(
                    "Similarity",
                    f"{ood['similarity']:.4f}",
                )

            if ood["is_ood"]:
                st.warning(
                    "This image appears different from "
                    "the supported image distribution. "
                    "Treat the prediction with caution."
                )
            else:
                st.success(
                    "The image is consistent with the "
                    "supported image distribution."
                )

            st.caption(
                f"Detection threshold: "
                f"{ood['threshold']:.4f}"
            )

            nearest_class = (
                ood["nearest_class"]
                .replace("___", " - ")
                .replace("_", " ")
            )

            st.caption(
                f"Nearest known class: {nearest_class}"
            )

        st.divider()

        st.subheader(
            "Prediction"
        )

        quality = result.get(
            "image_quality"
        )

        if quality is not None:

            st.subheader(
                "Image Quality"
            )

            quality_col1, quality_col2 = (
                st.columns(2)
            )

            with quality_col1:
                st.metric(
                    "Quality Score",
                    f"{quality['score']:.0f}/100",
                )

            with quality_col2:
                st.metric(
                    "Status",
                    quality["status"].title(),
                )

            if quality["status"] == "good":
                st.success(
                    "Image quality is suitable for analysis."
                )

            elif quality["status"] == "warning":
                st.warning(
                    "Image quality has some limitations. "
                    "Consider uploading a clearer image."
                )

            else:
                st.error(
                    "Image quality is poor. "
                    "A clearer image is recommended."
                )

            for warning in quality["warnings"]:
                st.caption(
                    f"⚠️ {warning}"
                )

            st.divider()

        st.divider()

        st.subheader(
            "Prediction"
        )

        metric1, metric2, metric3 = (
            st.columns(3)
        )

        with metric1:

            st.metric(
                "Crop",
                disease["crop"],
            )

        with metric2:

            st.metric(
                "Disease",
                disease["disease"],
            )

        with metric3:

            st.metric(
                ("Score (validation-calibrated)" if result.get("calibrated") else
                 "Model score (uncalibrated)") if result.get("experimental") else "Confidence",
                f"{prediction['confidence']:.2%}",
            )


        st.divider()

        st.subheader(
            "Top Predictions"
        )

        for index, item in enumerate(
            prediction["top_k"],
            start=1,
        ):

            class_name = item[
                "class"
            ]

            confidence = item[
                "confidence"
            ]

            readable_name = (
                class_name
                .replace(
                    "___",
                    " - ",
                )
                .replace(
                    "_",
                    " ",
                )
            )

            st.write(
                f"**{index}. "
                f"{readable_name}**"
            )

            st.progress(
                min(
                    max(
                        confidence,
                        0.0,
                    ),
                    1.0,
                )
            )

            st.caption(
                f"{confidence:.2%}"
            )


        st.divider()

        if selected_crop not in ("Potato", "Tomato"):
            st.subheader(f"🔬 {selected_crop} Grad-CAM (Experimental)")
            st.caption(
                "The explanation shows the 224×224 center crop actually seen by "
                "the selected model. Highlighted regions are not proof of disease."
            )
            if st.button(f"🧠 Generate {selected_crop} Grad-CAM", use_container_width=True):
                with st.spinner(f"Generating {selected_crop} Grad-CAM explanation..."):
                    try:
                        response = requests.post(
                            f"{API_URL}/explain-crop",
                            data={"crop": selected_crop},
                            files={"file": (
                                uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type
                            )},
                            timeout=120,
                        )
                        if response.status_code == 200:
                            st.session_state.gradcam_image = response.content
                        else:
                            st.error(f"Experimental explanation failed (HTTP {response.status_code}).")
                            try:
                                st.json(response.json())
                            except ValueError:
                                st.write(response.text)
                    except requests.RequestException as exc:
                        st.error(f"Could not reach the API: {exc}")
            if st.session_state.gradcam_image is not None:
                st.image(
                    st.session_state.gradcam_image,
                    caption=f"{selected_crop} Grad-CAM — model center crop; exploratory attention overlay",
                    use_container_width=True,
                )
            st.divider()
        else:
            st.subheader(
                "🔬 Model Explanation"
            )

            st.write(
                "Grad-CAM highlights image regions "
                "that contributed to the model's prediction."
            )

            explain = st.button(
                "🧠 Generate Grad-CAM",
                use_container_width=True,
            )

            if explain:

                with st.spinner(
                    "Generating explanation..."
                ):

                    try:

                        files = {
                            "file": (
                                uploaded_file.name,
                                uploaded_file.getvalue(),
                                uploaded_file.type,
                            )
                        }

                        response = requests.post(
                            f"{API_URL}/explain",
                            files=files,
                            timeout=60,
                        )

                        if response.status_code != 200:

                            st.error(
                                f"Grad-CAM generation failed "
                                f"(HTTP {response.status_code})."
                            )

                            try:
                                st.json(
                                    response.json()
                                )
                            except Exception:
                                st.code(
                                    response.text
                                )

                        else:

                            st.session_state.gradcam_image = (
                                response.content
                            )

                    except requests.RequestException as exc:

                        st.error(
                            "Could not connect to "
                            "the FastAPI backend."
                        )

                        st.code(
                            str(exc)
                        )


            if (
                st.session_state.gradcam_image
                is not None
            ):

                st.image(
                    st.session_state.gradcam_image,
                    caption=(
                        "Grad-CAM attention map"
                    ),
                    use_container_width=True,
                )


            st.divider()

        st.subheader(
            "Disease Information"
        )

        st.write(
            f"**Status:** "
            f"{disease['status']}"
        )

        st.write(
            f"**Severity:** "
            f"{disease['severity']}"
        )

        st.write(
            "**Symptoms**"
        )

        for symptom in disease[
            "symptoms"
        ]:

            st.write(
                f"• {symptom}"
            )


        st.write(
            "**General Management**"
        )

        for action in disease[
            "general_management"
        ]:

            st.write(
                f"• {action}"
            )


        st.write(
            "**Advisory**"
        )

        st.info(
            disease["advisory"]
        )


        if result.get("experimental"):
            st.warning(
                "Experimental crop screening only. Farm-level field validation, "
                "robust unknown-image detection, and agronomist review are pending."
            )
            if disease.get("review_status"):
                st.caption(f"Disease information review: {disease['review_status']}")
            st.caption(f"Model: {result['model']} | Calibration: {result.get('calibration', 'none')}")
            if result.get("calibrated"):
                st.caption(
                    f"Internal validation-set temperature: {result['temperature']:.4f}. "
                    "Calibration is NOT field-validated."
                )
            else:
                st.caption("Scores are uncalibrated until a matching local calibration artifact is fitted.")
        else:
            st.caption(
                f"Model: {result['model']} | "
                f"Calibration temperature: {result['temperature']:.4f}"
            )

else:

    st.info(
        "Upload a clear image of the selected crop and organ to begin."
    )