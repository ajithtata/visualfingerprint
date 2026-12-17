"""
Streamlit Web Application for Visual Fingerprint System.

Features
--------
1. Surface area scanning & verification
2. Manual rectangle selection
3. Automatic boundary detection
4. Camera / photo upload
5. New surface registration
6. Fragment / broken piece identification
7. Fragment simulator
8. Printable marker templates
9. Database explorer

IMPORTANT
---------
In Manual Rectangle mode, ONLY the selected rectangle is sent to
VisualFingerprintEngine.

Workflow:

    Upload image
          |
          v
    Draw rectangle
          |
          v
    Selected ROI
          |
          +-------------------+
          |                   |
          v                   v
      Scan ROI          Register ROI
          |                   |
          v                   v
      Match DB          Generate Hash
"""


# ============================================================================
# IMPORTS
# ============================================================================

import io
import os
import sys

import cv2
import numpy as np

from PIL import Image

import streamlit as st

from pathlib import Path

# Canvas used for manual rectangle selection
from streamlit_drawable_canvas import st_canvas


# ============================================================================
# PROJECT PATH
# ============================================================================

# File:
#
# C:\Users\Adecco-AjithK\Desktop\visual_fingerprint\
#     visual_fingerprint\
#         app.py
#
# PROJECT_ROOT becomes:
#
# C:\Users\Adecco-AjithK\Desktop\visual_fingerprint
#

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================================
# PROJECT IMPORTS
# ============================================================================

from visual_fingerprint.core.engine import VisualFingerprintEngine
from visual_fingerprint.template.generator import TemplateGenerator


# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Visual Fingerprint | Surface PUF & Fragment ID",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================================
# CUSTOM CSS
# ============================================================================

st.markdown(
    """
    <style>

    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E88E5;
        margin-bottom: 0.2rem;
    }

    .sub-header {
        font-size: 1.05rem;
        color: #555;
        margin-bottom: 1.5rem;
    }

    .code-badge {
        background-color: #0d47a1;
        color: #ffffff;
        padding: 8px 16px;
        border-radius: 8px;
        font-family: monospace;
        font-size: 1.4rem;
        font-weight: bold;
        display: inline-block;
        letter-spacing: 1px;
    }

    .match-success {
        background-color: #e8f5e9;
        border-left: 6px solid #2e7d32;
        padding: 14px;
        border-radius: 6px;
        margin-bottom: 15px;
    }

    .metric-card {
        background: #f8f9fa;
        padding: 12px;
        border-radius: 8px;
        border: 1px solid #e0e0e0;
        text-align: center;
    }

    .selection-box {
        background-color: #e3f2fd;
        border-left: 5px solid #1E88E5;
        padding: 12px;
        border-radius: 6px;
        margin: 10px 0;
    }

    .warning-box {
        background-color: #fff3cd;
        border-left: 5px solid #ff9800;
        padding: 12px;
        border-radius: 6px;
        margin: 10px 0;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

SESSION_DEFAULTS = {

    # Scan
    "scan_selected_image": None,
    "scan_selected_roi": None,
    "scan_result": None,

    # Registration
    "registration_selected_image": None,
    "registration_selected_roi": None,
    "registration_result": None,

    # Simulator
    "sim_selected_image": None,
    "sim_selected_roi": None,
    "sim_expected_code": None,
}

for key, value in SESSION_DEFAULTS.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================================
# ENGINE
# ============================================================================

@st.cache_resource
def get_engine(db_path: str = "fingerprints.db"):

    return VisualFingerprintEngine(
        db_path=db_path
    )


engine = get_engine()


# ============================================================================
# IMAGE HELPERS
# ============================================================================

def decode_uploaded_image(uploaded_file):
    """
    Convert Streamlit UploadedFile / CameraInput
    into an OpenCV BGR image.
    """

    if uploaded_file is None:
        return None

    try:

        file_bytes = np.asarray(
            bytearray(
                uploaded_file.getvalue()
            ),
            dtype=np.uint8
        )

        image = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

        return image

    except Exception as exc:

        st.error(
            f"Unable to read image: {exc}"
        )

        return None


def bgr_to_rgb(image):
    """
    Convert OpenCV BGR image to RGB.
    """

    if image is None:
        return None

    if len(image.shape) == 2:

        return cv2.cvtColor(
            image,
            cv2.COLOR_GRAY2RGB
        )

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )


def show_image(
    image,
    caption="",
    width=None
):
    """
    Display OpenCV image safely in Streamlit.
    """

    if image is None:
        return

    rgb = bgr_to_rgb(image)

    if width is not None:

        st.image(
            rgb,
            caption=caption,
            width=width
        )

    else:

        st.image(
            rgb,
            caption=caption,
            use_container_width=True
        )


# ============================================================================
# CANVAS / MANUAL ROI
# ============================================================================

def get_canvas_dimensions(image):
    """
    Calculate canvas dimensions while keeping
    the original aspect ratio.
    """

    h, w = image.shape[:2]

    max_width = 1000

    if w > max_width:

        scale = max_width / w

    else:

        scale = 1.0

    canvas_width = int(w * scale)
    canvas_height = int(h * scale)

    return (
        canvas_width,
        canvas_height,
        scale
    )


def draw_roi_selector(
    image,
    canvas_key
):
    """
    Display image with a rectangle drawing canvas.

    User can draw ONLY one rectangle.

    Returns:
        canvas_result
    """

    rgb_image = bgr_to_rgb(image)

    (
        canvas_width,
        canvas_height,
        scale
    ) = get_canvas_dimensions(image)

    display_image = cv2.resize(
        rgb_image,
        (
            canvas_width,
            canvas_height
        ),
        interpolation=cv2.INTER_AREA
    )

    st.info(
        "🎯 Draw a rectangle around ONLY "
        "the surface area you want to analyze."
    )

    st.caption(
        "The fingerprint engine will ignore everything "
        "outside the rectangle."
    )

    canvas_result = st_canvas(

        fill_color="rgba(30, 136, 229, 0.20)",

        stroke_width=3,

        stroke_color="#1E88E5",

        background_image=Image.fromarray(
            display_image
        ),

        drawing_mode="rect",

        update_streamlit=True,

        height=canvas_height,

        width=canvas_width,

        key=canvas_key
    )

    return canvas_result


def extract_roi_from_canvas(canvas_result, original_image):
    """
    Extract the rectangle selected on the drawable canvas.

    Returns:
        roi: cropped BGR image
        coords: (x1, y1, x2, y2)
    """

    if canvas_result is None:
        return None, None

    json_data = canvas_result.json_data

    if not json_data:
        return None, None

    objects = json_data.get("objects", [])

    if not objects:
        return None, None

    # Find the most recently drawn rectangle
    rect = None

    for obj in reversed(objects):

        # Fabric.js returns "Rect", not "rect"
        obj_type = str(obj.get("type", "")).lower()

        if obj_type == "rect":
            rect = obj
            break

    if rect is None:
        return None, None

    # Canvas coordinates
    left = float(rect.get("left", 0))
    top = float(rect.get("top", 0))

    width = float(rect.get("width", 0))
    height = float(rect.get("height", 0))

    scale_x = float(rect.get("scaleX", 1))
    scale_y = float(rect.get("scaleY", 1))

    width *= scale_x
    height *= scale_y

    if width <= 5 or height <= 5:
        return None, None

    # Get canvas/image scaling
    canvas_width, canvas_height, image_scale = get_canvas_dimensions(
        original_image
    )

    # Convert canvas coordinates to original image coordinates
    x1 = int(left / image_scale)
    y1 = int(top / image_scale)

    x2 = int((left + width) / image_scale)
    y2 = int((top + height) / image_scale)

    # Original image dimensions
    img_h, img_w = original_image.shape[:2]

    # Clamp coordinates
    x1 = max(0, min(x1, img_w - 1))
    y1 = max(0, min(y1, img_h - 1))

    x2 = max(x1 + 1, min(x2, img_w))
    y2 = max(y1 + 1, min(y2, img_h))

    # Extract ROI
    roi = original_image[y1:y2, x1:x2].copy()

    if roi.size == 0:
        return None, None

    return roi, (x1, y1, x2, y2)

def display_roi_information(roi):
    """
    Display ROI dimensions and coordinates.
    """

    if roi is None:
        return

    x1, y1, x2, y2 = roi

    width = x2 - x1
    height = y2 - y1

    st.success(
        f"🎯 Selected Area: "
        f"{width} × {height} pixels"
    )

    st.caption(
        f"Original image coordinates: "
        f"({x1}, {y1}) → ({x2}, {y2})"
    )


# ============================================================================
# RESULT DISPLAY
# ============================================================================

def display_fingerprint_result(result):
    """
    Display registration result.
    """

    if result is None:
        return

    st.markdown("---")

    code = result.get(
        "code"
    )

    if code:

        st.success(
            "🎉 Fingerprint generated successfully!"
        )

        st.markdown(
            f"""
            <div class="code-badge">
                {code}
            </div>
            """,
            unsafe_allow_html=True
        )

    c1, c2 = st.columns(2)

    with c1:

        if "num_keypoints" in result:

            st.metric(
                "Keypoints Extracted",
                result["num_keypoints"]
            )

    with c2:

        if "detection_method" in result:

            st.write(
                f"**Detection Method:** "
                f"{result['detection_method']}"
            )

    if "hex_hash" in result:

        st.write(
            "**Perceptual Hash:**"
        )

        st.code(
            result["hex_hash"]
        )

    canonical = result.get(
        "canonical_image"
    )

    if canonical is not None:

        st.subheader(
            "Canonical Texture"
        )

        show_image(
            canonical,
            caption=(
                "Canonical Normalized "
                "Micro-Texture"
            )
        )


def display_scan_result(result):
    """
    Display scan / verification result.
    """

    if result is None:
        return

    st.markdown("---")

    matched = result.get(
        "matched",
        False
    )

    if matched:

        st.success(
            "✅ VERIFIED MATCH!"
        )

        code = result.get(
            "code",
            "N/A"
        )

        name = result.get(
            "name",
            "Unknown"
        )

        confidence = result.get(
            "confidence",
            0
        )

        inliers = result.get(
            "inliers",
            0
        )

        st.markdown(
            f"""
            <div class="match-success">

                <h3 style="
                    color:#2e7d32;
                    margin:0 0 8px 0;
                ">
                    ✅ Verified Match Confirmed!
                </h3>

                <div>
                    Surface:
                    <strong>{name}</strong>
                </div>

                <div style="margin-top:10px;">
                    Fingerprint Code:
                </div>

                <div style="margin-top:6px;">
                    <span class="code-badge">
                        {code}
                    </span>
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )

        m1, m2, m3 = st.columns(3)

        with m1:

            st.metric(
                "Confidence",
                f"{confidence * 100:.1f}%"
            )

        with m2:

            st.metric(
                "Verified Inliers",
                inliers
            )

        with m3:

            st.metric(
                "Detection Type",
                "Selected ROI"
            )

        visualization = result.get(
            "visualization"
        )

        if visualization is not None:

            st.subheader(
                "Spatial Verification & Alignment"
            )

            show_image(
                visualization,
                caption=(
                    "Query ROI vs Master Surface"
                )
            )

    else:

        st.warning(
            "⚠️ No matching registered "
            "surface found."
        )

        candidate = result.get(
            "candidate_code"
        )

        if candidate:

            st.write(
                "**Generated Candidate Code:**"
            )

            st.markdown(
                f"""
                <span class="code-badge">
                    {candidate}
                </span>
                """,
                unsafe_allow_html=True
            )

        st.info(
            result.get(
                "message",
                "Try registering this surface "
                "first."
            )
        )


# ============================================================================
# SIDEBAR
# ============================================================================

st.sidebar.title(
    "🔍 Visual Fingerprint"
)

st.sidebar.caption(
    "Surface Micro-Texture PUF & Fragment ID"
)

try:

    records = engine.db.list_fingerprints()

except Exception:

    records = []

st.sidebar.metric(
    "Registered Surfaces",
    len(records)
)

st.sidebar.markdown("---")

st.sidebar.info(
    """
    **How it works**

    1. Select or photograph a surface.
    2. Draw a rectangle around the exact area.
    3. The selected area is cropped.
    4. Micro-texture is analyzed.
    5. A fingerprint is generated.
    6. The fingerprint can later be verified.
    7. Fragments can be compared against the master.
    """
)


# ============================================================================
# TABS
# ============================================================================

(
    tab_scan,
    tab_register,
    tab_simulate,
    tab_templates,
    tab_database
) = st.tabs(
    [
        "🔍 Scan & Verify",
        "➕ Register Surface",
        "🧩 Fragment Simulator",
        "🖨️ Printable Templates",
        "🗄️ Database Explorer"
    ]
)


# ============================================================================
# TAB 1 — SCAN & VERIFY
# ============================================================================

with tab_scan:

    st.markdown(
        '<div class="main-header">Scan Surface or Fragment</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-header">'
        'Upload an image, select the exact surface area, '
        'and verify it against registered fingerprints.'
        '</div>',
        unsafe_allow_html=True
    )

    # ------------------------------------------------------------------------
    # INPUT
    # ------------------------------------------------------------------------

    input_source = st.radio(
        "Input Method:",
        [
            "File Upload (Mobile/PC)",
            "Live Camera Capture"
        ],
        horizontal=True,
        key="scan_input_source"
    )

    image_file = None

    if input_source == "File Upload (Mobile/PC)":

        image_file = st.file_uploader(
            "Choose an image",
            type=[
                "jpg",
                "jpeg",
                "png",
                "webp"
            ],
            key="scan_uploader"
        )

    else:

        image_file = st.camera_input(
            "Take a photo",
            key="scan_camera"
        )

    # ------------------------------------------------------------------------
    # SCAN MODE
    # ------------------------------------------------------------------------

    scan_type = st.radio(
        "Scan Mode:",
        [
            "🎯 Manual Rectangle",
            "Auto Detect",
            "Fragment / Cut Piece",
            "Direct Area"
        ],
        index=0,
        horizontal=True,
        key="scan_type"
    )

    # ------------------------------------------------------------------------
    # IMAGE DECODE
    # ------------------------------------------------------------------------

    if image_file is not None:

        img = decode_uploaded_image(image_file)

        if img is None:

            st.error("Unable to decode image.")

        # ====================================================================
        # MANUAL RECTANGLE
        # ====================================================================

        elif scan_type == "🎯 Manual Rectangle":

            st.subheader("Step 1 — Select Scan Area")

            st.info(
                "Draw ONE rectangle around the exact surface "
                "area that you want to scan."
            )

            # ---------------------------------------------------------------
            # Canvas
            # ---------------------------------------------------------------

            canvas_result = draw_roi_selector(
                img,
                "scan_roi_canvas"
            )

            # ---------------------------------------------------------------
            # Extract rectangle
            # ---------------------------------------------------------------

            selected_img, roi = extract_roi_from_canvas(
                canvas_result,
                img
            )
            print(f"Printing ROI {roi}")
            print(f"Printing selected_img {selected_img}")
            # ---------------------------------------------------------------
            # Save new selection
            # ---------------------------------------------------------------

            if selected_img is not None:

                st.session_state[
                    "scan_selected_image"
                ] = selected_img

                st.session_state[
                    "scan_selected_roi"
                ] = roi

                # Clear previous scan result whenever
                # a new rectangle is selected.

                st.session_state[
                    "scan_result"
                ] = None

            # ---------------------------------------------------------------
            # Retrieve current selection
            # ---------------------------------------------------------------

            selected_img = st.session_state.get(
                "scan_selected_image"
            )

            roi = st.session_state.get(
                "scan_selected_roi"
            )

            # ---------------------------------------------------------------
            # SHOW SELECTED AREA
            # ---------------------------------------------------------------

            if selected_img is not None:

                st.subheader(
                    "Step 2 — Selected Scan Area"
                )

                display_roi_information(
                    roi
                )

                show_image(
                    selected_img,
                    caption="ONLY THIS AREA WILL BE SCANNED"
                )

                st.success(
                    "✅ Scan area selected successfully."
                )

            else:

                st.warning(
                    "👆 Draw a rectangle on the image "
                    "to select the area to scan."
                )

            # ---------------------------------------------------------------
            # SCAN BUTTON
            #
            # IMPORTANT:
            # The button is outside the canvas logic.
            # Once a ROI exists, it will be visible.
            # ---------------------------------------------------------------

            st.markdown("---")

            if selected_img is not None:

                st.subheader(
                    "Step 3 — Verify Fingerprint"
                )

                scan_clicked = st.button(
                    "🔍 SCAN SELECTED AREA",
                    type="primary",
                    use_container_width=True,
                    key="scan_selected_button"
                )

                if scan_clicked:

                    # Clear previous result

                    st.session_state[
                        "scan_result"
                    ] = None

                    try:

                        with st.spinner(
                            "Scanning selected area..."
                        ):

                            # =================================================
                            # CRITICAL
                            #
                            # ONLY selected_img is sent to the engine.
                            #
                            # The original photograph is NOT sent.
                            # =================================================

                            result = engine.scan(
                                selected_img,
                                detection_mode="direct",
                                is_fragment=False
                            )

                        st.session_state[
                            "scan_result"
                        ] = result

                    except Exception as exc:

                        st.error(
                            f"❌ Scan failed: {exc}"
                        )

                # -----------------------------------------------------------
                # RESULT
                # -----------------------------------------------------------

                result = st.session_state.get(
                    "scan_result"
                )

                if result is not None:

                    st.markdown("---")

                    st.subheader(
                        "Step 4 — Verification Result"
                    )

                    display_scan_result(
                        result
                    )

            else:

                st.caption(
                    "The Scan Selected Area button will "
                    "appear after you draw a rectangle."
                )

        # ====================================================================
        # AUTO DETECT
        # ====================================================================

        elif scan_type == "Auto Detect":

            st.subheader(
                "Automatic Surface Detection"
            )

            show_image(
                img,
                caption="Input Image"
            )

            if st.button(
                "🔍 SCAN AUTOMATICALLY",
                type="primary",
                use_container_width=True,
                key="scan_auto_button"
            ):

                try:

                    with st.spinner(
                        "Detecting surface and scanning..."
                    ):

                        result = engine.scan(
                            img,
                            detection_mode="auto",
                            is_fragment=False
                        )

                    display_scan_result(
                        result
                    )

                except Exception as exc:

                    st.error(
                        f"❌ Scan failed: {exc}"
                    )

        # ====================================================================
        # FRAGMENT
        # ====================================================================

        elif scan_type == "Fragment / Cut Piece":

            st.subheader(
                "Fragment / Broken Piece"
            )

            show_image(
                img,
                caption="Fragment / Broken Piece"
            )

            if st.button(
                "🧩 SCAN FRAGMENT",
                type="primary",
                use_container_width=True,
                key="scan_fragment_button"
            ):

                try:

                    with st.spinner(
                        "Identifying fragment..."
                    ):

                        result = engine.scan(
                            img,
                            detection_mode="auto",
                            is_fragment=True
                        )

                    display_scan_result(
                        result
                    )

                except Exception as exc:

                    st.error(
                        f"❌ Fragment scan failed: {exc}"
                    )

        # ====================================================================
        # DIRECT AREA
        # ====================================================================

        else:

            st.subheader(
                "Direct Area Scan"
            )

            show_image(
                img,
                caption="Direct Area"
            )

            if st.button(
                "🔍 SCAN FULL IMAGE",
                type="primary",
                use_container_width=True,
                key="scan_direct_button"
            ):

                try:

                    with st.spinner(
                        "Scanning image..."
                    ):

                        result = engine.scan(
                            img,
                            detection_mode="direct",
                            is_fragment=False
                        )

                    display_scan_result(
                        result
                    )

                except Exception as exc:

                    st.error(
                        f"❌ Scan failed: {exc}"
                    )

# ============================================================================
# TAB 2 — REGISTER SURFACE
# ============================================================================

with tab_register:

    st.markdown(
        '<div class="main-header">Register New Surface</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-header">'
        'Create a permanent visual fingerprint for a new surface.'
        '</div>',
        unsafe_allow_html=True
    )

    st.subheader("Step 1 — Add Surface Image")

    registration_input_source = st.radio(
        "Input Method:",
        [
            "File Upload (Mobile/PC)",
            "Live Camera Capture"
        ],
        horizontal=True,
        key="registration_input_source"
    )

    if registration_input_source == "File Upload (Mobile/PC)":

        registration_file = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png", "webp"],
            key="registration_uploader"
        )

    else:

        st.caption(
            "Allow camera access, position the surface in view, then capture a photo."
        )

        registration_file = st.camera_input(
            "Capture surface image",
            key="registration_camera"
        )

    if registration_file is not None:

        registration_img = decode_uploaded_image(
            registration_file
        )

        if registration_img is None:

            st.error("Unable to decode image.")

        else:

            st.subheader("Step 2 — Select Surface Area")

            canvas_result = draw_roi_selector(
                registration_img,
                "registration_roi_canvas"
            )

            selected_img, roi = extract_roi_from_canvas(
                canvas_result,
                registration_img
            )

            if selected_img is not None:

                st.session_state[
                    "registration_selected_image"
                ] = selected_img

                st.session_state[
                    "registration_selected_roi"
                ] = roi

                st.session_state[
                    "registration_result"
                ] = None

            selected_img = st.session_state.get(
                "registration_selected_image"
            )

            roi = st.session_state.get(
                "registration_selected_roi"
            )

            if selected_img is not None:

                st.subheader(
                    "Step 3 — Selected Registration Area"
                )

                display_roi_information(roi)

                show_image(
                    selected_img,
                    caption="ONLY THIS AREA WILL BE REGISTERED"
                )

                st.success(
                    "✅ Registration area selected."
                )

                surface_name = st.text_input(
                    "Surface Name",
                    placeholder="Example: Table Surface A",
                    key="registration_surface_name"
                )

                st.markdown("---")

                register_clicked = st.button(
                    "➕ REGISTER SELECTED SURFACE",
                    type="primary",
                    use_container_width=True,
                    key="register_surface_button"
                )

                if register_clicked:

                    if not surface_name.strip():

                        st.warning(
                            "Please enter a surface name."
                        )

                    else:

                        try:

                            with st.spinner(
                                "Generating visual fingerprint..."
                            ):

                                # IMPORTANT:
                                # Only the selected ROI is sent.
                                result = engine.register(
                                    selected_img,
                                    name=surface_name.strip()
                                )

                            st.session_state[
                                "registration_result"
                            ] = result

                            st.success(
                                "🎉 Surface registered successfully!"
                            )

                        except Exception as exc:

                            st.error(
                                f"❌ Registration failed: {exc}"
                            )

                registration_result = st.session_state.get(
                    "registration_result"
                )

                if registration_result is not None:

                    st.subheader(
                        "Registration Result"
                    )

                    display_fingerprint_result(
                        registration_result
                    )

            else:

                st.warning(
                    "👆 Draw a rectangle around the exact "
                    "surface area you want to register."
                )

# ============================================================================
# TAB 3 — FRAGMENT SIMULATOR
# ============================================================================

with tab_simulate:

    st.markdown(
        '<div class="main-header">Fragment Simulator</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-header">'
        'Create simulated fragments from a registered surface '
        'to test fragment identification.'
        '</div>',
        unsafe_allow_html=True
    )

    st.subheader("Step 1 — Select Registered Surface")

    try:

        records = engine.db.list_fingerprints()

    except Exception as exc:

        records = []
        st.error(
            f"Unable to load registered surfaces: {exc}"
        )

    if not records:

        st.warning(
            "No registered surfaces found. "
            "Register a surface first."
        )

    else:

        # Try to create useful labels from database records
        surface_options = []

        for record in records:

            if isinstance(record, dict):

                code = record.get("code", "Unknown")
                name = record.get("name", "Unnamed Surface")

                surface_options.append(
                    f"{name} — {code}"
                )

            else:

                surface_options.append(
                    str(record)
                )

        selected_surface = st.selectbox(
            "Registered Surface",
            surface_options,
            key="sim_surface_select"
        )

        st.info(
            "Upload an image containing a fragment or "
            "partial section of the selected surface."
        )

        fragment_file = st.file_uploader(
            "Upload Fragment Image",
            type=["jpg", "jpeg", "png", "webp"],
            key="sim_fragment_uploader"
        )

        if fragment_file is not None:

            fragment_img = decode_uploaded_image(
                fragment_file
            )

            if fragment_img is not None:

                st.subheader(
                    "Fragment Preview"
                )

                show_image(
                    fragment_img,
                    caption="Uploaded Fragment"
                )

                if st.button(
                    "🧩 IDENTIFY SIMULATED FRAGMENT",
                    type="primary",
                    use_container_width=True,
                    key="simulate_fragment_button"
                ):

                    try:

                        with st.spinner(
                            "Analyzing fragment..."
                        ):

                            result = engine.scan(
                                fragment_img,
                                detection_mode="auto",
                                is_fragment=True
                            )

                        st.session_state[
                            "sim_expected_code"
                        ] = selected_surface

                        st.session_state[
                            "sim_selected_image"
                        ] = fragment_img

                        display_scan_result(
                            result
                        )

                    except Exception as exc:

                        st.error(
                            f"❌ Fragment analysis failed: {exc}"
                        )

# ============================================================================
# TAB 4 — PRINTABLE TEMPLATES
# ============================================================================

with tab_templates:

    st.markdown(
        '<div class="main-header">Printable Marker Templates</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-header">'
        'Generate printable markers and templates for '
        'surface registration and testing.'
        '</div>',
        unsafe_allow_html=True
    )

    st.subheader("Template Configuration")

    template_name = st.text_input(
        "Template Name",
        value="Visual Fingerprint Surface Frame",
        key="template_name"
    )

    template_type = st.selectbox(
        "Template Type",
        [
            "ArUco 4-Corner Frame",
            "Corner Dot Frame"
        ],
        key="template_type"
    )

    template_size = st.selectbox(
        "Paper Size",
        [
            "A4",
            "A5",
            "Letter"
        ],
        key="template_size"
    )

    marker_count = st.number_input(
        "Number of Templates",
        min_value=1,
        max_value=20,
        value=1,
        step=1,
        key="marker_count"
    )

    st.markdown("---")

    if st.button(
        "🖨️ GENERATE TEMPLATE",
        type="primary",
        use_container_width=True,
        key="generate_template_button"
    ):

        try:

            with st.spinner("Generating printable template..."):

                generator = TemplateGenerator()

                # ------------------------------------------------------------
                # Generate template image
                # ------------------------------------------------------------

                if template_type == "ArUco 4-Corner Frame":

                    template = generator.generate_aruco_framing_template(
                        output_size=1200,
                        marker_size=160,
                        margin=80,
                        window_margin=40
                    )

                else:

                    template = generator.generate_corner_dots_template(
                        output_size=1200,
                        dot_radius=18,
                        margin=120
                    )

                if template is None:
                    st.error("❌ Template generation returned no image.")
                    st.stop()

                # ------------------------------------------------------------
                # Store generated template in session state
                # ------------------------------------------------------------

                st.session_state["generated_template"] = template
                st.session_state["generated_template_name"] = template_name
                st.session_state["generated_template_type"] = template_type

                st.success("✅ Template generated successfully.")

        except Exception as exc:

            st.error(
                f"❌ Template generation failed: {exc}"
            )

    # =========================================================================
    # DISPLAY GENERATED TEMPLATE
    # =========================================================================

    if "generated_template" in st.session_state:

        template = st.session_state["generated_template"]

        st.markdown("---")
        st.subheader("Template Preview")

        # Convert BGR → RGB for Streamlit
        template_rgb = cv2.cvtColor(
            template,
            cv2.COLOR_BGR2RGB
        )

        st.image(
            template_rgb,
            caption=st.session_state.get(
                "generated_template_name",
                "Visual Fingerprint Template"
            ),
            use_container_width=True
        )

        st.markdown("---")

        # =========================================================================
        # PNG DOWNLOAD
        # =========================================================================

        success, png_buffer = cv2.imencode(
            ".png",
            template
        )

        if success:

            png_bytes = png_buffer.tobytes()

            st.download_button(
                "⬇️ Download PNG",
                data=png_bytes,
                file_name="visual_fingerprint_template.png",
                mime="image/png",
                use_container_width=True
            )

        # =========================================================================
        # PDF DOWNLOAD
        # =========================================================================

        try:

            from PIL import Image
            import io

            # Convert OpenCV BGR → RGB
            pil_image = Image.fromarray(
                cv2.cvtColor(template, cv2.COLOR_BGR2RGB)
            )

            # ------------------------------------------------------------
            # Paper dimensions in points
            # 72 points = 1 inch
            # ------------------------------------------------------------

            paper_sizes = {
                "A4": (595.28, 841.89),
                "A5": (419.53, 595.28),
                "Letter": (612.0, 792.0)
            }

            page_width, page_height = paper_sizes[
                template_size
            ]

            # Use portrait page
            page_size = (
                page_width,
                page_height
            )

            pdf_buffer = io.BytesIO()

            pil_image.save(
                pdf_buffer,
                format="PDF",
                resolution=300.0
            )

            pdf_bytes = pdf_buffer.getvalue()

            st.download_button(
                "📄 Download PDF",
                data=pdf_bytes,
                file_name="visual_fingerprint_template.pdf",
                mime="application/pdf",
                use_container_width=True
            )

        except Exception as exc:

            st.warning(
                f"⚠️ PDF generation failed: {exc}"
            )

        # =========================================================================
        # TEMPLATE INFORMATION
        # =========================================================================

        st.markdown("---")

        st.subheader("Template Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric(
                "Template Type",
                st.session_state.get(
                    "generated_template_type",
                    "-"
                )
            )

        with c2:
            st.metric(
                "Paper Size",
                template_size
            )

        with c3:
            st.metric(
                "Resolution",
                "1200 × 1200"
            )

        if template_type == "ArUco 4-Corner Frame":

            st.info(
                """
                **How to use the ArUco template**

                1. Print the template.
                2. Place the four ArUco markers around the surface area.
                3. Position the central frame over the surface you want to register.
                4. Capture the complete frame using your camera.
                5. Use **Auto Detect** in Scan/Register.
                6. The system can detect the four ArUco corners and rectify the surface.
                """
            )

        else:

            st.info(
                """
                **How to use the corner-dot template**

                Place the four corner markers around the surface area
                you want to register or scan.
                """
            )

# ============================================================================
# TAB 5 — DATABASE EXPLORER
# ============================================================================

with tab_database:

    st.markdown(
        '<div class="main-header">Database Explorer</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-header">'
        'View registered visual fingerprints and their stored images.'
        '</div>',
        unsafe_allow_html=True
    )

    # ------------------------------------------------------------------------
    # LOAD DATABASE RECORDS
    # ------------------------------------------------------------------------

    try:

        records = engine.db.list_fingerprints()

    except Exception as exc:

        records = []

        st.error(
            f"❌ Unable to read database: {exc}"
        )

    # ------------------------------------------------------------------------
    # NO RECORDS
    # ------------------------------------------------------------------------

    if not records:

        st.info(
            "No fingerprints are currently registered."
        )

    # ------------------------------------------------------------------------
    # RECORDS EXIST
    # ------------------------------------------------------------------------

    else:

        st.success(
            f"Found {len(records)} registered surface(s)."
        )

        # ====================================================================
        # DATABASE RECORD DISPLAY
        # ====================================================================

        for index, record in enumerate(records, start=1):

            # ---------------------------------------------------------------
            # Make sure we can access dictionary fields
            # ---------------------------------------------------------------

            if isinstance(record, dict):

                # -----------------------------------------------------------
                # Common database fields
                # -----------------------------------------------------------

                code = record.get(
                    "code",
                    record.get("fingerprint_code", "N/A")
                )

                name = record.get(
                    "name",
                    record.get("surface_name", "Unnamed Surface")
                )

                hex_hash = record.get(
                    "hex_hash",
                    record.get("hash", "N/A")
                )

                num_keypoints = record.get(
                    "num_keypoints",
                    "N/A"
                )

                detection_method = record.get(
                    "detection_method",
                    "N/A"
                )

                # -----------------------------------------------------------
                # IMAGE FIELDS
                #
                # We check several possible field names because different
                # database implementations may use different names.
                # -----------------------------------------------------------

                image_data = None

                image_field_names = [
                    "image",
                    "image_path",
                    "filepath",
                    "file_path",
                    "image_file",
                    "canonical_image",
                    "canonical_image_path",
                    "thumbnail",
                    "thumbnail_path"
                ]

                for field_name in image_field_names:

                    if field_name in record:

                        value = record.get(field_name)

                        if value is not None:

                            image_data = value

                            break

                # -----------------------------------------------------------
                # EXPANDER
                # -----------------------------------------------------------

                with st.expander(
                    f"#{index} — {name} — {code}"
                ):

                    # =======================================================
                    # TWO-COLUMN LAYOUT
                    # =======================================================

                    image_column, info_column = st.columns(
                        [1, 2]
                    )

                    # =======================================================
                    # IMAGE
                    # =======================================================

                    with image_column:

                        st.markdown(
                            "**Registered Image**"
                        )

                        if image_data is None:

                            st.warning(
                                "No image stored in this database record."
                            )

                        else:

                            try:

                                # ------------------------------------------------
                                # CASE 1 — OpenCV / NumPy image
                                # ------------------------------------------------

                                if isinstance(
                                    image_data,
                                    np.ndarray
                                ):

                                    show_image(
                                        image_data,
                                        caption=name
                                    )

                                # ------------------------------------------------
                                # CASE 2 — Raw image bytes
                                # ------------------------------------------------

                                elif isinstance(
                                    image_data,
                                    bytes
                                ):

                                    image_array = np.frombuffer(
                                        image_data,
                                        dtype=np.uint8
                                    )

                                    decoded_image = cv2.imdecode(
                                        image_array,
                                        cv2.IMREAD_COLOR
                                    )

                                    if decoded_image is not None:

                                        show_image(
                                            decoded_image,
                                            caption=name
                                        )

                                    else:

                                        st.error(
                                            "Unable to decode stored image."
                                        )

                                # ------------------------------------------------
                                # CASE 3 — Image path
                                # ------------------------------------------------

                                elif isinstance(
                                    image_data,
                                    str
                                ):

                                    image_path = Path(
                                        image_data
                                    )

                                    # ------------------------------------------------
                                    # Try path exactly as stored
                                    # ------------------------------------------------

                                    if image_path.exists():

                                        st.image(
                                            str(image_path),
                                            caption=name,
                                            use_container_width=True
                                        )

                                    # ------------------------------------------------
                                    # Try relative to project root
                                    # ------------------------------------------------

                                    else:

                                        project_image_path = (
                                            PROJECT_ROOT / image_path
                                        )

                                        if project_image_path.exists():

                                            st.image(
                                                str(
                                                    project_image_path
                                                ),
                                                caption=name,
                                                use_container_width=True
                                            )

                                        else:

                                            st.warning(
                                                "Image file not found:"
                                            )

                                            st.code(
                                                str(image_data)
                                            )

                                # ------------------------------------------------
                                # CASE 4 — PIL Image
                                # ------------------------------------------------

                                elif isinstance(
                                    image_data,
                                    Image.Image
                                ):

                                    st.image(
                                        image_data,
                                        caption=name,
                                        use_container_width=True
                                    )

                                # ------------------------------------------------
                                # UNKNOWN IMAGE TYPE
                                # ------------------------------------------------

                                else:

                                    st.warning(
                                        "Unsupported image format."
                                    )

                                    st.write(
                                        type(image_data)
                                    )

                            except Exception as image_exc:

                                st.error(
                                    f"Unable to display image: "
                                    f"{image_exc}"
                                )

                    # =======================================================
                    # FINGERPRINT INFORMATION
                    # =======================================================

                    with info_column:

                        st.markdown(
                            "**Fingerprint Information**"
                        )

                        st.write(
                            f"**Surface Name:** {name}"
                        )

                        st.write(
                            f"**Fingerprint Code:** {code}"
                        )

                        st.write(
                            f"**Keypoints:** {num_keypoints}"
                        )

                        st.write(
                            f"**Detection Method:** "
                            f"{detection_method}"
                        )

                        if hex_hash != "N/A":

                            st.markdown(
                                "**Perceptual Hash:**"
                            )

                            st.code(
                                str(hex_hash)
                            )

                    # =======================================================
                    # RAW DATABASE DATA
                    # =======================================================

                    with st.expander(
                        "View Raw Database Record"
                    ):

                        st.json(
                            record
                        )

            # ----------------------------------------------------------------
            # NON-DICT RECORD
            # ----------------------------------------------------------------

            else:

                with st.expander(
                    f"Fingerprint #{index}"
                ):

                    st.write(record)

        # ====================================================================
        # DATABASE STATISTICS
        # ====================================================================

        st.markdown("---")

        st.subheader(
            "Database Statistics"
        )

        c1, c2 = st.columns(2)

        with c1:

            st.metric(
                "Registered Surfaces",
                len(records)
            )

        with c2:

            st.metric(
                "Database",
                "fingerprints.db"
            )
