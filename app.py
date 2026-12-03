from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError


APERTURES = (2.8, 4.0, 5.6, 8.0, 11.0, 16.0, 22.0, 32.0)
PAPER_LAMBDA_MM = 0.00055


def make_test_chart(width: int = 1200, height: int = 800) -> np.ndarray:
    """Create a high-contrast chart for immediate visual testing."""
    chart = np.full((height, width, 3), 250, dtype=np.uint8)
    dark = (35, 35, 35)
    light = (190, 190, 190)

    for x in range(0, width, 50):
        color = dark if x % 100 == 0 else light
        cv2.line(chart, (x, 0), (x, height - 1), color, 1, cv2.LINE_AA)
    for y in range(0, height, 50):
        color = dark if y % 100 == 0 else light
        cv2.line(chart, (0, y), (width - 1, y), color, 1, cv2.LINE_AA)

    center = (width // 2, height // 2)
    for radius in (35, 70, 120, 190):
        cv2.circle(chart, center, radius, dark, 2, cv2.LINE_AA)
    for angle in range(0, 180, 15):
        radians = np.deg2rad(angle)
        endpoint = (
            int(center[0] + np.cos(radians) * width),
            int(center[1] + np.sin(radians) * width),
        )
        cv2.line(chart, center, endpoint, dark, 1, cv2.LINE_AA)

    cv2.putText(
        chart, "DARKROOM TEST CHART", (45, 70),
        cv2.FONT_HERSHEY_SIMPLEX, 1.15, dark, 2, cv2.LINE_AA,
    )
    cv2.putText(
        chart, "FINE DETAIL  0123456789  ABCDEFG", (45, height - 45),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, dark, 2, cv2.LINE_AA,
    )
    return chart


def get_plane_projection(
    points_xy: np.ndarray,
    paper_width_mm: float,
    paper_height_mm: float,
    lift_mm: float,
    orientation: str,
    lens_to_paper_mm: float,
) -> np.ndarray:
    """Project points on the tilted paper onto the nominal horizontal plane."""
    edge_length = paper_width_mm if orientation in ("Left edge lifted", "Right edge lifted") else paper_height_mm
    theta = np.arcsin(np.clip(lift_mm / edge_length, 0.0, 1.0))
    sine, cosine = np.sin(theta), np.cos(theta)

    axis, sign = {
        "Bottom edge lifted": ("y", -1.0),
        "Top edge lifted": ("y", 1.0),
        "Left edge lifted": ("x", -1.0),
        "Right edge lifted": ("x", 1.0),
    }[orientation]
    x = points_xy[:, 0].astype(np.float64)
    y = points_xy[:, 1].astype(np.float64)
    along_tilt = x if axis == "x" else y
    height = sign * sine * along_tilt
    denominator = lens_to_paper_mm - height
    if np.any(denominator <= 1.0):
        raise ValueError(
            "The lifted paper surface reaches the lens plane. Increase magnification "
            "or focal length, or reduce the edge lift."
        )

    ground_x = x * cosine if axis == "x" else x
    ground_y = y * cosine if axis == "y" else y
    perspective_scale = lens_to_paper_mm / denominator
    return np.column_stack((ground_x * perspective_scale, ground_y * perspective_scale))


def _canvas_points(
    projected_xy: np.ndarray,
    min_x: float,
    max_y: float,
    pixels_per_mm: float,
) -> np.ndarray:
    pixel_x = (projected_xy[:, 0] - min_x) * pixels_per_mm
    pixel_y = (max_y - projected_xy[:, 1]) * pixels_per_mm
    return np.column_stack((pixel_x, pixel_y)).astype(np.float32)


def render_print(
    source_rgb: np.ndarray,
    negative_width_mm: float,
    negative_height_mm: float,
    paper_width_mm: float,
    paper_height_mm: float,
    magnification: float,
    focal_length_mm: float,
    lens_to_paper_mm: float,
    aperture: float,
    circle_of_confusion_mm: float,
    lift_mm: float,
    border_width_mm: float,
    orientation: str,
    focus_offset_mm: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Warp, blur, and return the print, its focus maps, and measured optics."""
    edge_length = paper_width_mm if orientation in ("Left edge lifted", "Right edge lifted") else paper_height_mm
    theta = float(np.arcsin(np.clip(lift_mm / edge_length, 0.0, 1.0)))

    paper_corners = np.array(
        [
            [-paper_width_mm / 2.0, paper_height_mm / 2.0],
            [paper_width_mm / 2.0, paper_height_mm / 2.0],
            [paper_width_mm / 2.0, -paper_height_mm / 2.0],
            [-paper_width_mm / 2.0, -paper_height_mm / 2.0],
        ],
        dtype=np.float64,
    )
    projected_paper = get_plane_projection(
        paper_corners, paper_width_mm, paper_height_mm, lift_mm,
        orientation, lens_to_paper_mm,
    )

    # Keep the displayed paper window fixed; tilt changes its projected contents, not its size.
    canvas_min_x = -paper_width_mm / 2.0
    canvas_max_y = paper_height_mm / 2.0
    pixels_per_mm = min(3.0, 1399.0 / max(paper_width_mm, paper_height_mm))
    output_width = max(2, int(np.ceil(paper_width_mm * pixels_per_mm)) + 1)
    output_height = max(2, int(np.ceil(paper_height_mm * pixels_per_mm)) + 1)
    paper_pixels = _canvas_points(
        projected_paper, canvas_min_x, canvas_max_y, pixels_per_mm
    )

    paper_homography = cv2.getPerspectiveTransform(
        paper_corners.astype(np.float32), paper_pixels
    )

    source = source_rgb
    source_height, source_width = source.shape[:2]

    negative_print_width = negative_width_mm * magnification
    negative_print_height = negative_height_mm * magnification
    image_corners = np.array(
        [
            [-negative_print_width / 2.0, negative_print_height / 2.0],
            [negative_print_width / 2.0, negative_print_height / 2.0],
            [negative_print_width / 2.0, -negative_print_height / 2.0],
            [-negative_print_width / 2.0, -negative_print_height / 2.0],
        ],
        dtype=np.float64,
    )
    projected_image = get_plane_projection(
        image_corners, paper_width_mm, paper_height_mm, lift_mm,
        orientation, lens_to_paper_mm,
    )
    image_pixels = _canvas_points(projected_image, canvas_min_x, canvas_max_y, pixels_per_mm)
    source_corners = np.array(
        [
            [0.0, 0.0],
            [source_width - 1.0, 0.0],
            [source_width - 1.0, source_height - 1.0],
            [0.0, source_height - 1.0],
        ],
        dtype=np.float32,
    )
    image_homography = cv2.getPerspectiveTransform(source_corners, image_pixels)

    paper_mask = np.full((output_height, output_width), 255, dtype=np.uint8)
    printable_corners = np.array(
        [
            [-paper_width_mm / 2.0 + border_width_mm, paper_height_mm / 2.0 - border_width_mm],
            [paper_width_mm / 2.0 - border_width_mm, paper_height_mm / 2.0 - border_width_mm],
            [paper_width_mm / 2.0 - border_width_mm, -paper_height_mm / 2.0 + border_width_mm],
            [-paper_width_mm / 2.0 + border_width_mm, -paper_height_mm / 2.0 + border_width_mm],
        ],
        dtype=np.float64,
    )
    printable_pixels = _canvas_points(
        printable_corners, canvas_min_x, canvas_max_y, pixels_per_mm
    )
    printable_mask = np.zeros((output_height, output_width), dtype=np.uint8)
    cv2.fillConvexPoly(printable_mask, np.round(printable_pixels).astype(np.int32), 255)
    white_border_mask = (paper_mask > 0) & (printable_mask == 0)

    print_canvas = np.full((output_height, output_width, 3), 255, dtype=np.uint8)
    warped = cv2.warpPerspective(
        source, image_homography, (output_width, output_height),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255),
    )
    warped_mask = cv2.warpPerspective(
        np.full((source_height, source_width), 255, dtype=np.uint8),
        image_homography, (output_width, output_height),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    # Crop only after perspective projection, keeping a white inset border on every side.
    warped_mask = cv2.bitwise_and(warped_mask, printable_mask)
    alpha = warped_mask.astype(np.float32)[:, :, None] / 255.0
    print_canvas = np.clip(
        warped.astype(np.float32) * alpha + print_canvas.astype(np.float32) * (1.0 - alpha),
        0, 255,
    ).astype(np.uint8)
    print_canvas[paper_mask == 0] = (190, 190, 190)

    # Invert the plane homography to find each output pixel's height above the easel.
    inverse = np.linalg.inv(paper_homography)
    grid_x, grid_y = np.meshgrid(
        np.arange(output_width, dtype=np.float32),
        np.arange(output_height, dtype=np.float32),
    )
    denominator = inverse[2, 0] * grid_x + inverse[2, 1] * grid_y + inverse[2, 2]
    safe_denominator = np.where(np.abs(denominator) < 1e-8, np.inf, denominator)
    plane_x = (inverse[0, 0] * grid_x + inverse[0, 1] * grid_y + inverse[0, 2]) / safe_denominator
    plane_y = (inverse[1, 0] * grid_x + inverse[1, 1] * grid_y + inverse[1, 2]) / safe_denominator

    axis, sign = {
        "Bottom edge lifted": ("y", -1.0),
        "Top edge lifted": ("y", 1.0),
        "Left edge lifted": ("x", -1.0),
        "Right edge lifted": ("x", 1.0),
    }[orientation]
    coordinate = plane_x if axis == "x" else plane_y
    surface_height = sign * np.sin(theta) * coordinate
    focus_error_mm = np.abs(surface_height - focus_offset_mm).astype(np.float32)
    focus_error_mm[paper_mask == 0] = 0.0

    dof_mm = 2.0 * aperture * circle_of_confusion_mm * (magnification + 1.0)
    diffraction_diameter_mm = (
        1.34 * PAPER_LAMBDA_MM * aperture * (1.0 + magnification)
    )
    geometric_diameter_mm = focus_error_mm / (aperture * (1.0 + magnification))
    blur_radius_mm = 0.5 * np.sqrt(
        geometric_diameter_mm**2 + diffraction_diameter_mm**2
    )
    blur_radius_px = blur_radius_mm * pixels_per_mm
    maximum_blur_px = float(np.max(blur_radius_px[paper_mask > 0]))

    # Blend adjacent Gaussian scales per pixel to approximate a continuous blur field.
    maximum_sigma = float(np.max(blur_radius_px) / 2.0)
    if maximum_sigma >= 0.05:
        level_count = 6
        sigma_levels = np.linspace(0.0, maximum_sigma, level_count)
        scaled_level = blur_radius_px / 2.0 / sigma_levels[-1] * (level_count - 1)
        lower = np.floor(scaled_level).astype(np.int8)
        lower = np.clip(lower, 0, level_count - 1)
        upper = np.minimum(lower + 1, level_count - 1)
        upper_weight = np.clip(scaled_level - lower, 0.0, 1.0).astype(np.float32)
        base_float = print_canvas.astype(np.float32)
        blurred_levels = [
            base_float if sigma == 0.0 else cv2.GaussianBlur(
                base_float, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma),
                borderType=cv2.BORDER_REPLICATE,
            )
            for sigma in sigma_levels
        ]
        result = np.zeros_like(base_float)
        for level, blurred in enumerate(blurred_levels):
            weight = (
                ((lower == level).astype(np.float32) * (1.0 - upper_weight))
                + ((upper == level).astype(np.float32) * upper_weight)
            )
            result += blurred * weight[:, :, None]
        print_canvas = np.clip(result, 0, 255).astype(np.uint8)
        print_canvas[paper_mask == 0] = 255

    print_canvas[white_border_mask] = 255

    metrics = {
        "magnification": magnification,
        "lens_to_negative_mm": focal_length_mm * (1.0 + 1.0 / magnification),
        "lens_to_paper_mm": lens_to_paper_mm,
        "theta_degrees": float(np.degrees(theta)),
        "printable_width_mm": paper_width_mm - 2.0 * border_width_mm,
        "printable_height_mm": paper_height_mm - 2.0 * border_width_mm,
        "dof_mm": float(dof_mm),
        "diffraction_mm": float(diffraction_diameter_mm),
        "maximum_blur_px": maximum_blur_px,
        "pixels_per_mm": float(pixels_per_mm),
    }
    return print_canvas, focus_error_mm, warped_mask, metrics


def add_focus_overlay(
    print_rgb: np.ndarray,
    focus_error_mm: np.ndarray,
    photo_mask: np.ndarray,
    dof_mm: float,
) -> np.ndarray:
    """Tint the sharp depth-of-field band for preview clarity."""
    overlay = print_rgb.copy()
    sharp = (focus_error_mm <= dof_mm / 2.0) & (photo_mask > 0)
    tint = np.zeros_like(overlay)
    tint[:, :] = (95, 205, 120)
    overlay[sharp] = (
        overlay[sharp].astype(np.float32) * 0.70
        + tint[sharp].astype(np.float32) * 0.30
    ).astype(np.uint8)
    return overlay


def load_uploaded_image(uploaded_file) -> np.ndarray:
    """Decode an upload and normalize EXIF orientation and color mode."""
    try:
        with Image.open(uploaded_file) as image:
            oriented = ImageOps.exif_transpose(image).convert("RGB")
            return np.asarray(oriented, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise ValueError(f"Could not read the uploaded image: {error}") from error


def main() -> None:
    st.set_page_config(page_title="Darkroom Enlarger Simulator", layout="wide")
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
            height: 100vh;
            overflow: hidden;
        }
        [data-testid="stHeader"] {
            display: none;
        }
        [data-testid="stMainBlockContainer"] {
            box-sizing: border-box;
            height: 100vh;
            max-height: 100vh;
            overflow: hidden;
            padding: 0.45rem 1rem 0.25rem;
        }
        [data-testid="stVerticalBlock"] {
            gap: 1rem;
        }
        [data-testid="stImage"] img {
            display: block;
            width: 100%;
            max-height: 40vh;
            object-fit: contain;
        }
        [data-testid="stMainBlockContainer"] h1 {
            margin: 0 !important;
            padding: 0 !important;
            font-size: 1.45rem !important;
            line-height: 1.2 !important;
        }
        [data-testid="stMainBlockContainer"] h2,
        [data-testid="stMainBlockContainer"] h3 {
            margin: 0 !important;
            padding: 0 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    title_column, details_column = st.columns([1.5, 1])
    with title_column:
        st.title("Darkroom Enlarger Perspective Simulator")
    with details_column:
        header_details = st.empty()

    st.markdown("<div style='height: 0.35rem'></div>", unsafe_allow_html=True)

    negative_columns = st.columns([1.5, 0.8, 0.8, 0.8, 0.8, 0.9, 1.2])
    with negative_columns[0]:
        uploaded_file = st.file_uploader(
            "Photo", type=("png", "jpg", "jpeg", "tif", "tiff")
        )
    with negative_columns[1]:
        negative_width = st.number_input(
            "Negative width (mm)", min_value=0.1, max_value=500.0, value=36.0, step=0.1
        )
    with negative_columns[2]:
        negative_height = st.number_input(
            "Negative height (mm)", min_value=0.1, max_value=500.0, value=24.0, step=0.1
        )
    with negative_columns[3]:
        paper_width = st.number_input(
            "Easel width (mm)", min_value=10.0, max_value=1000.0, value=150.0, step=1.0
        )
    with negative_columns[4]:
        paper_height = st.number_input(
            "Easel height (mm)", min_value=10.0, max_value=1000.0, value=100.0, step=1.0
        )
    with negative_columns[5]:
        focal_length = st.slider(
            "Focal length f (mm)", min_value=28, max_value=105, value=50, step=1
        )
    with negative_columns[6]:
        lens_to_paper = st.slider(
            "Lens-to-easel distance (mm)", min_value=float(focal_length) + 1.0,
            max_value=5000.0, value=max(340.0, float(focal_length) + 1.0), step=1.0,
            help="Magnification is calculated from this distance and focal length.",
        )

    max_border_width = max(0.0, min(50.0, (min(paper_width, paper_height) - 1.0) / 2.0))
    easel_columns = st.columns([0.75, 0.95, 1.0, 1.0, 1.3, 0.95, 0.9])
    with easel_columns[0]:
        aperture = st.select_slider(
            "Lens aperture", options=APERTURES, value=11.0, format_func=lambda value: f"f/{value:g}"
        )
    with easel_columns[1]:
        circle_of_confusion = st.slider(
            "Circle of confusion c (mm)", min_value=0.05, max_value=0.50,
            value=0.20, step=0.01,
        )
    with easel_columns[2]:
        lift = st.slider("Edge lift (mm)", min_value=0, max_value=120, value=40, step=1)
    with easel_columns[3]:
        border_width = st.slider(
            "Border width per side (mm)",
            min_value=0.0,
            max_value=max_border_width,
            value=min(10.0, max_border_width),
            step=0.5,
            help="Applied to all four sides: a 10 mm border leaves 277 mm of a 297 mm side.",
        )
    with easel_columns[4]:
        orientation = st.selectbox(
            "Lifted edge",
            ("Bottom edge lifted", "Top edge lifted", "Left edge lifted", "Right edge lifted"),
        )
    with easel_columns[5]:
        focus_offset = st.slider(
            "Focus plane offset (mm)", min_value=-50, max_value=50, value=0, step=1,
            help="Offset from the easel center's nominal focus plane.",
        )
    with easel_columns[6]:
        show_focus_overlay = st.checkbox("Overlay sharp DoF zone", value=False)

    if uploaded_file is None:
        source_rgb = make_test_chart()
        source_caption = "Built-in test chart (upload a negative to replace it)."
    else:
        try:
            source_rgb = load_uploaded_image(uploaded_file)
        except ValueError as error:
            st.error(str(error))
            st.stop()
        source_caption = "Uploaded image reference."

    if lens_to_paper <= focal_length:
        st.error(
            "Lens-to-easel distance must be greater than focal length to form a real image."
        )
        st.stop()
    magnification = lens_to_paper / focal_length - 1.0

    tilt_axis_length = paper_width if orientation in ("Left edge lifted", "Right edge lifted") else paper_height
    if lens_to_paper <= lift / 2.0 + 1.0:
        st.error(
            "These settings place the lifted paper at or beyond the lens plane. "
            "Increase lens-to-easel distance or reduce edge lift."
        )
        st.stop()
    if lift > tilt_axis_length:
        st.error("Edge lift cannot exceed the paper dimension across the lifted edge.")
        st.stop()
    if border_width * 2.0 >= min(paper_width, paper_height):
        st.error("Border width must leave a printable area on every side.")
        st.stop()

    try:
        rendered, focus_error, photo_mask, metrics = render_print(
            source_rgb, negative_width, negative_height, paper_width, paper_height,
            magnification, focal_length, lens_to_paper, aperture, circle_of_confusion, lift,
            border_width, orientation, focus_offset,
        )
    except ValueError as error:
        st.error(str(error))
        st.stop()

    dof_mm = metrics["dof_mm"]
    if show_focus_overlay:
        rendered = add_focus_overlay(rendered, focus_error, photo_mask, dof_mm)
    encoded, png_bytes = cv2.imencode(
        ".png", cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR)
    )

    metric_columns = st.columns(6)
    metric_columns[0].metric("Magnification", f"{metrics['magnification']:.2f}×")
    metric_columns[1].metric("Tilt angle", f"{metrics['theta_degrees']:.2f}°")
    metric_columns[2].metric("Print-side DoF", f"{dof_mm:.2f} mm")
    metric_columns[3].metric("Diffraction diameter", f"{metrics['diffraction_mm']:.3f} mm")
    metric_columns[4].metric("Maximum blur radius", f"{metrics['maximum_blur_px']:.2f} px")
    # header_details.caption(
    #     f"Schneider Componon 50 mm · "
    #     f"u {metrics['lens_to_negative_mm']:.1f} mm / v {metrics['lens_to_paper_mm']:.1f} mm"
    # )
    with metric_columns[5]:
        if encoded:
            st.download_button(
                "Download PNG",
                data=png_bytes.tobytes(),
                file_name="darkroom_enlarger_print.png",
                mime="image/png",
                width="stretch",
            )
        else:
            st.error("The simulated print could not be encoded as PNG.")

    print_column, original_column = st.columns(2)
    with print_column:
        st.markdown("**Simulated print**")
        st.image(rendered, width="stretch")
    with original_column:
        st.markdown("**Original reference**")
        st.image(source_rgb, width="stretch", caption=source_caption)


if __name__ == "__main__":
    main()
