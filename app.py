from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError


PAPER_PRESETS = {
    "A4": (210.0, 297.0),
    "A3": (297.0, 420.0),
    "8x10 in": (203.2, 254.0),
    "5x7 in": (127.0, 177.8),
}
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
        chart, "35mm DARKROOM TEST CHART", (45, 70),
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
    aperture: float,
    circle_of_confusion_mm: float,
    lift_mm: float,
    orientation: str,
    focus_offset_mm: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Warp, blur, and return the print, its focus maps, and measured optics."""
    lens_to_paper_mm = focal_length_mm * (1.0 + magnification)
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

    min_x = float(np.min(projected_paper[:, 0]))
    max_x = float(np.max(projected_paper[:, 0]))
    min_y = float(np.min(projected_paper[:, 1]))
    max_y = float(np.max(projected_paper[:, 1]))
    projected_width = max_x - min_x
    projected_height = max_y - min_y
    pixels_per_mm = min(3.0, 1399.0 / max(projected_width, projected_height))
    output_width = max(2, int(np.ceil(projected_width * pixels_per_mm)) + 1)
    output_height = max(2, int(np.ceil(projected_height * pixels_per_mm)) + 1)
    paper_pixels = _canvas_points(projected_paper, min_x, max_y, pixels_per_mm)

    paper_homography = cv2.getPerspectiveTransform(
        paper_corners.astype(np.float32), paper_pixels
    )

    # Crop to the declared negative aspect ratio, preserving the source image's proportions.
    normalized_width = max(2, int(round(1800 * negative_width_mm / max(negative_width_mm, negative_height_mm))))
    normalized_height = max(2, int(round(1800 * negative_height_mm / max(negative_width_mm, negative_height_mm))))
    source_image = Image.fromarray(source_rgb, mode="RGB")
    fitted = ImageOps.fit(source_image, (normalized_width, normalized_height), method=Image.Resampling.LANCZOS)
    source = np.asarray(fitted, dtype=np.uint8)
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
    image_pixels = _canvas_points(projected_image, min_x, max_y, pixels_per_mm)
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

    paper_mask = np.zeros((output_height, output_width), dtype=np.uint8)
    cv2.fillConvexPoly(paper_mask, np.round(paper_pixels).astype(np.int32), 255, cv2.LINE_AA)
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
    alpha = warped_mask.astype(np.float32)[:, :, None] / 255.0
    print_canvas = np.clip(
        warped.astype(np.float32) * alpha + print_canvas.astype(np.float32) * (1.0 - alpha),
        0, 255,
    ).astype(np.uint8)
    print_canvas[paper_mask == 0] = 255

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

    metrics = {
        "magnification": magnification,
        "lens_to_negative_mm": focal_length_mm * (1.0 + 1.0 / magnification),
        "lens_to_paper_mm": lens_to_paper_mm,
        "theta_degrees": float(np.degrees(theta)),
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
    st.title("35mm Darkroom Enlarger Simulator")
    st.caption(
        "A geometric and optical approximation of a tilted-paper enlarger print. "
        "Default lens: Schneider Componon 50 mm on a Durst M301."
    )

    with st.sidebar:
        st.header("Negative and paper")
        uploaded_file = st.file_uploader(
            "Negative image", type=("png", "jpg", "jpeg", "tif", "tiff")
        )
        negative_width = st.number_input(
            "Negative width (mm)", min_value=0.1, max_value=500.0, value=36.0, step=0.1
        )
        negative_height = st.number_input(
            "Negative height (mm)", min_value=0.1, max_value=500.0, value=24.0, step=0.1
        )
        paper_choice = st.selectbox("Paper size", (*PAPER_PRESETS.keys(), "Custom"))
        if paper_choice == "Custom":
            paper_width = st.number_input(
                "Paper width (mm)", min_value=10.0, max_value=1000.0, value=210.0, step=1.0
            )
            paper_height = st.number_input(
                "Paper height (mm)", min_value=10.0, max_value=1000.0, value=297.0, step=1.0
            )
        else:
            paper_width, paper_height = PAPER_PRESETS[paper_choice]

        magnification_mode = st.radio(
            "Image sizing", ("Fit", "Fill", "Explicit magnification"), horizontal=False
        )
        if magnification_mode == "Explicit magnification":
            magnification = st.slider(
                "Magnification (×)", min_value=0.1, max_value=20.0, value=5.8, step=0.1
            )
        else:
            width_factor = paper_width / negative_width
            height_factor = paper_height / negative_height
            magnification = (
                min(width_factor, height_factor)
                if magnification_mode == "Fit"
                else max(width_factor, height_factor)
            )

        st.header("Enlarger and easel")
        focal_length = st.slider(
            "Focal length f (mm)", min_value=28, max_value=105, value=50, step=1
        )
        aperture = st.select_slider(
            "Lens aperture", options=APERTURES, value=11.0, format_func=lambda value: f"f/{value:g}"
        )
        circle_of_confusion = st.slider(
            "Circle of confusion c (mm)", min_value=0.05, max_value=0.50,
            value=0.20, step=0.01,
        )
        lift = st.slider("Edge lift (mm)", min_value=0, max_value=120, value=40, step=1)
        orientation = st.selectbox(
            "Lifted edge",
            ("Bottom edge lifted", "Top edge lifted", "Left edge lifted", "Right edge lifted"),
        )
        focus_offset = st.slider(
            "Focus plane offset (mm)", min_value=-50, max_value=50, value=0, step=1,
            help="Offset from the easel center's nominal focus plane.",
        )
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

    if magnification <= 0:
        st.error("Magnification must be greater than zero.")
        st.stop()

    lens_to_paper = focal_length * (1.0 + magnification)
    tilt_axis_length = paper_width if orientation in ("Left edge lifted", "Right edge lifted") else paper_height
    if lens_to_paper <= lift / 2.0 + 1.0:
        st.error(
            "These settings place the lifted paper at or beyond the lens plane. "
            "Increase magnification or focal length, or reduce edge lift."
        )
        st.stop()
    if lift > tilt_axis_length:
        st.error("Edge lift cannot exceed the paper dimension across the lifted edge.")
        st.stop()

    try:
        rendered, focus_error, photo_mask, metrics = render_print(
            source_rgb, negative_width, negative_height, paper_width, paper_height,
            magnification, focal_length, aperture, circle_of_confusion, lift,
            orientation, focus_offset,
        )
    except ValueError as error:
        st.error(str(error))
        st.stop()

    dof_mm = metrics["dof_mm"]
    if show_focus_overlay:
        rendered = add_focus_overlay(rendered, focus_error, photo_mask, dof_mm)

    metric_columns = st.columns(5)
    metric_columns[0].metric("Magnification", f"{metrics['magnification']:.2f}×")
    metric_columns[1].metric("Tilt angle", f"{metrics['theta_degrees']:.2f}°")
    metric_columns[2].metric("Print-side DoF", f"{dof_mm:.2f} mm")
    metric_columns[3].metric("Diffraction diameter", f"{metrics['diffraction_mm']:.3f} mm")
    metric_columns[4].metric("Maximum blur radius", f"{metrics['maximum_blur_px']:.2f} px")
    st.caption(
        f"Conjugate distances: lens to negative u = {metrics['lens_to_negative_mm']:.1f} mm; "
        f"lens to paper v = {metrics['lens_to_paper_mm']:.1f} mm."
    )

    print_column, original_column = st.columns(2)
    with print_column:
        st.subheader("Simulated print")
        st.image(rendered, use_container_width=True)
        if show_focus_overlay:
            st.caption("Green tint marks the sharp DoF band; blur remains visible outside it.")
    with original_column:
        st.subheader("Original reference")
        st.image(source_rgb, use_container_width=True, caption=source_caption)
        st.caption("The print image is center-cropped to match the selected negative aspect ratio.")

    success, png_bytes = cv2.imencode(".png", cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR))
    if not success:
        st.error("The simulated print could not be encoded as PNG.")
    else:
        st.download_button(
            "Download simulated PNG",
            data=png_bytes.tobytes(),
            file_name="darkroom_enlarger_print.png",
            mime="image/png",
        )


if __name__ == "__main__":
    main()
