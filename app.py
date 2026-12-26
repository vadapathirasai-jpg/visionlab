"""
VisionLab — Interactive Computer Vision Playground.

A modular Streamlit + OpenCV application for local image processing,
background removal, denoising, enhancement, edge detection, and segmentation.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------


def load_env_file(env_path: Path) -> None:
    """Load key=value pairs from a local .env file without overriding existing env vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


load_env_file(Path(__file__).resolve().parent / ".env")

ALLOWED_EXTENSIONS = tuple(
    ext.strip().lower()
    for ext in os.getenv("VISIONLAB_ALLOWED_EXTENSIONS", "png,jpg,jpeg,bmp,webp").split(",")
    if ext.strip()
)
ALLOWED_PIL_FORMATS = {
    "JPEG" if ext == "jpg" else ext.upper() for ext in ALLOWED_EXTENSIONS
}
MAX_IMAGE_PIXELS = int(os.getenv("VISIONLAB_MAX_IMAGE_PIXELS", "40000000"))
DEFAULT_CHECKERBOARD_TILE = int(os.getenv("VISIONLAB_CHECKERBOARD_TILE", "16"))
APP_TITLE = os.getenv("VISIONLAB_TITLE", "VisionLab")

st.set_page_config(
    page_title=f"{APP_TITLE} — Computer Vision Playground",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Validation & Image I/O Utilities
# ---------------------------------------------------------------------------


def format_file_size(num_bytes: int) -> str:
    """Format byte count into a human-readable string."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def ensure_odd_kernel(size: int, minimum: int = 3) -> int:
    """Return an odd integer >= minimum for OpenCV kernel sizes."""
    val = max(int(size), minimum)
    return val if val % 2 == 1 else val + 1


def to_grayscale(rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB or RGBA uint8 image to single-channel grayscale."""
    if rgb.ndim == 2:
        return rgb
    if rgb.shape[2] == 4:
        return cv2.cvtColor(rgb, cv2.COLOR_RGBA2GRAY)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def validate_and_load_image(uploaded_file: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Validate an uploaded Streamlit file and decode it as an RGB uint8 NumPy array.

    Raises:
        ValueError: If the file is empty, unsupported, corrupted, or too large.
    """
    if uploaded_file is None:
        raise ValueError("No file provided.")

    filename = getattr(uploaded_file, "name", "")
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '.{ext}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}."
        )

    raw_bytes = uploaded_file.getvalue()
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            detected_format = (img.format or ext.upper()).upper()
            if detected_format not in ALLOWED_PIL_FORMATS:
                raise ValueError(
                    f"Unsupported image format '{detected_format}'. "
                    f"Allowed: {', '.join(sorted(ALLOWED_PIL_FORMATS))}."
                )
            width, height = img.size
            if width <= 0 or height <= 0:
                raise ValueError("Image dimensions must be positive.")
            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError(
                    f"Image resolution ({width}x{height}) exceeds the safety limit "
                    f"of {MAX_IMAGE_PIXELS:,} pixels."
                )
            # Normalize EXIF orientation and convert to 3-channel RGB
            transposed = ImageOps.exif_transpose(img)
            rgb_img = transposed.convert("RGB")
            rgb_array = np.asarray(rgb_img, dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Could not decode image file: {exc}") from exc

    meta = {
        "filename": filename,
        "width": int(rgb_array.shape[1]),
        "height": int(rgb_array.shape[0]),
        "channels": int(rgb_array.shape[2]),
        "format": detected_format,
        "file_size_bytes": len(raw_bytes),
        "file_size_human": format_file_size(len(raw_bytes)),
    }
    return rgb_array, meta


def encode_image_bytes(image: np.ndarray, fmt: str = "PNG") -> bytes:
    """Encode a NumPy image (Grayscale, RGB, or RGBA uint8) to bytes."""
    fmt_upper = fmt.upper()
    if image.ndim == 2:
        pil_img = Image.fromarray(image, mode="L")
    elif image.shape[2] == 4:
        pil_img = Image.fromarray(image, mode="RGBA")
        if fmt_upper in {"JPG", "JPEG"}:
            pil_img = pil_img.convert("RGB")
    else:
        pil_img = Image.fromarray(image, mode="RGB")

    save_fmt = "JPEG" if fmt_upper == "JPG" else fmt_upper
    buffer = io.BytesIO()
    pil_img.save(buffer, format=save_fmt)
    return buffer.getvalue()


def create_checkerboard_preview(
    rgba: np.ndarray, tile_size: int = DEFAULT_CHECKERBOARD_TILE
) -> np.ndarray:
    """Composite an RGBA uint8 image over a light checkerboard for transparent preview."""
    h, w = rgba.shape[:2]
    y_idx, x_idx = np.indices((h, w))
    checker = ((y_idx // tile_size) + (x_idx // tile_size)) % 2
    bg = np.where(checker[..., None] == 0, 235, 200).astype(np.float32)
    bg_rgb = np.repeat(bg, 3, axis=2)

    alpha = rgba[..., 3:4].astype(np.float32) / 255.0
    fg_rgb = rgba[..., :3].astype(np.float32)
    composited = fg_rgb * alpha + bg_rgb * (1.0 - alpha)
    return np.clip(composited, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Background Removal (Extensible Registry)
# ---------------------------------------------------------------------------


def remove_background_grabcut(
    rgb: np.ndarray,
    iterations: int = 5,
    margin_pct: float = 0.08,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Segment foreground from background using OpenCV GrabCut (GC_INIT_WITH_RECT).

    Args:
        rgb: Input RGB uint8 image.
        iterations: Number of GrabCut EM optimization iterations.
        margin_pct: Fractional border margin inset to define the initial foreground ROI.

    Returns:
        Tuple of (RGBA uint8 image with transparent background, info dict).
    """
    h, w = rgb.shape[:2]
    if h < 10 or w < 10:
        raise ValueError("Image is too small for GrabCut segmentation (minimum 10x10).")

    margin_x = max(1, int(w * margin_pct))
    margin_y = max(1, int(h * margin_pct))
    rect_w = max(2, w - 2 * margin_x)
    rect_h = max(2, h - 2 * margin_y)
    rect = (margin_x, margin_y, rect_w, rect_h)

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    mask = np.zeros((h, w), dtype=np.uint8)
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)

    cv2.grabCut(
        bgr,
        mask,
        rect,
        bgd_model,
        fgd_model,
        iterCount=int(iterations),
        mode=cv2.GC_INIT_WITH_RECT,
    )

    fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(
        np.uint8
    )

    rgba = np.dstack((rgb, fg_mask))
    fg_ratio = float(np.count_nonzero(fg_mask)) / float(h * w) * 100.0
    info = {
        "backend": "grabcut",
        "roi_rect": rect,
        "foreground_coverage_pct": round(fg_ratio, 2),
    }
    return rgba, info


# Registry allows plugging in deep-learning backends (e.g., U2-Net, MODNet)
# without altering the Streamlit UI or calling convention.
BACKGROUND_REMOVAL_BACKENDS: dict[str, Callable[..., tuple[np.ndarray, dict[str, Any]]]] = {
    "grabcut": remove_background_grabcut,
}


def remove_background(
    rgb: np.ndarray, backend: str = "grabcut", **kwargs: Any
) -> tuple[np.ndarray, dict[str, Any]]:
    """Dispatch background removal to the registered backend."""
    if backend not in BACKGROUND_REMOVAL_BACKENDS:
        available = ", ".join(BACKGROUND_REMOVAL_BACKENDS.keys())
        raise NotImplementedError(
            f"Background removal backend '{backend}' is not registered. "
            f"Available backends: {available}."
        )
    return BACKGROUND_REMOVAL_BACKENDS[backend](rgb, **kwargs)


# ---------------------------------------------------------------------------
# Image Denoising Algorithms
# ---------------------------------------------------------------------------


def denoise_gaussian(
    rgb: np.ndarray, kernel_size: int = 5, sigma: float = 1.2
) -> np.ndarray:
    """Apply isotropic Gaussian smoothing."""
    k = ensure_odd_kernel(kernel_size)
    return cv2.GaussianBlur(rgb, (k, k), sigmaX=float(sigma))


def denoise_median(rgb: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Apply non-linear Median filtering (effective for salt-and-pepper noise)."""
    k = ensure_odd_kernel(kernel_size)
    return cv2.medianBlur(rgb, k)


def denoise_bilateral(
    rgb: np.ndarray,
    d: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    """Apply edge-preserving Bilateral filtering."""
    return cv2.bilateralFilter(
        rgb,
        d=int(d),
        sigmaColor=float(sigma_color),
        sigmaSpace=float(sigma_space),
    )


def denoise_bayesian(
    rgb: np.ndarray, kernel_size: int = 5, noise_sigma: float = 15.0
) -> np.ndarray:
    """
    Bayesian MMSE (local Wiener) denoising under a Gaussian noise model.

    Observation model: y = x + n, where n ~ N(0, sigma_n^2).
    Local prior:       x ~ N(mu_local, sigma_x^2) estimated in a k x k window.
    Posterior mean:    x_hat = mu_local + (sigma_x^2 / (sigma_x^2 + sigma_n^2)) * (y - mu_local)
    """
    k = ensure_odd_kernel(kernel_size)
    noise_var = float(noise_sigma) ** 2
    img_f = rgb.astype(np.float32)
    out = np.empty_like(img_f)

    for ch in range(img_f.shape[2]):
        channel = img_f[:, :, ch]
        local_mean = cv2.boxFilter(
            channel, ddepth=-1, ksize=(k, k), borderType=cv2.BORDER_REFLECT
        )
        local_sq_mean = cv2.boxFilter(
            channel * channel, ddepth=-1, ksize=(k, k), borderType=cv2.BORDER_REFLECT
        )
        local_var = np.maximum(0.0, local_sq_mean - local_mean * local_mean)
        signal_var = np.maximum(0.0, local_var - noise_var)

        denom = signal_var + noise_var
        gain = np.where(denom > 1e-8, signal_var / denom, 0.0)
        out[:, :, ch] = local_mean + gain * (channel - local_mean)

    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Image Enhancement Algorithms
# ---------------------------------------------------------------------------


def enhance_brightness_contrast(
    rgb: np.ndarray, brightness: int = 0, contrast: float = 1.0
) -> np.ndarray:
    """Adjust image brightness (beta) and contrast (alpha)."""
    return cv2.convertScaleAbs(rgb, alpha=float(contrast), beta=float(brightness))


def enhance_sharpen(
    rgb: np.ndarray, strength: float = 1.0, sigma: float = 1.5
) -> np.ndarray:
    """Sharpen image using unsharp masking."""
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=float(sigma))
    return cv2.addWeighted(rgb, 1.0 + float(strength), blurred, -float(strength), 0)


def enhance_grayscale(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB image to grayscale."""
    return to_grayscale(rgb)


def enhance_histogram_equalization(rgb: np.ndarray) -> np.ndarray:
    """Equalize luminance histogram in YCrCb color space to preserve color balance."""
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)


def enhance_clahe(
    rgb: np.ndarray, clip_limit: float = 2.0, tile_grid_size: int = 8
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) on LAB L-channel."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid_size), int(tile_grid_size)),
    )
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


# ---------------------------------------------------------------------------
# Edge Detection Algorithms
# ---------------------------------------------------------------------------


def detect_edges_canny(
    rgb: np.ndarray,
    threshold1: int = 100,
    threshold2: int = 200,
    aperture_size: int = 3,
    blur_kernel: int = 3,
) -> np.ndarray:
    """Detect edges using Canny edge detector with optional Gaussian pre-smoothing."""
    gray = to_grayscale(rgb)
    if blur_kernel > 1:
        k = ensure_odd_kernel(blur_kernel)
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    return cv2.Canny(
        gray,
        threshold1=float(threshold1),
        threshold2=float(threshold2),
        apertureSize=int(aperture_size),
    )


def detect_edges_sobel(
    rgb: np.ndarray, ksize: int = 3, direction: str = "Combined"
) -> np.ndarray:
    """Compute Sobel gradient magnitude along X, Y, or Combined axes."""
    gray = to_grayscale(rgb)
    k = ensure_odd_kernel(ksize)
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=k)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=k)

    if direction == "X":
        mag = np.abs(grad_x)
    elif direction == "Y":
        mag = np.abs(grad_y)
    else:
        mag = np.hypot(grad_x, grad_y)

    max_val = float(mag.max())
    if max_val > 0:
        mag = (mag / max_val) * 255.0
    return np.clip(mag, 0, 255).astype(np.uint8)


def detect_edges_laplacian(
    rgb: np.ndarray, ksize: int = 3, blur_kernel: int = 3
) -> np.ndarray:
    """Compute second-order Laplacian edge response."""
    gray = to_grayscale(rgb)
    if blur_kernel > 1:
        bk = ensure_odd_kernel(blur_kernel)
        gray = cv2.GaussianBlur(gray, (bk, bk), 0)
    k = ensure_odd_kernel(ksize, minimum=1)
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=k)
    abs_lap = np.abs(lap)
    max_val = float(abs_lap.max())
    if max_val > 0:
        abs_lap = (abs_lap / max_val) * 255.0
    return np.clip(abs_lap, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Image Segmentation Algorithms
# ---------------------------------------------------------------------------


def segment_binary(
    rgb: np.ndarray, threshold_val: int = 127, invert: bool = False
) -> np.ndarray:
    """Apply global binary thresholding."""
    gray = to_grayscale(rgb)
    thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, mask = cv2.threshold(gray, int(threshold_val), 255, thresh_type)
    return mask


def segment_adaptive(
    rgb: np.ndarray,
    method: str = "Gaussian",
    block_size: int = 11,
    c_val: int = 2,
    invert: bool = False,
) -> np.ndarray:
    """Apply local adaptive thresholding (Mean or Gaussian)."""
    gray = to_grayscale(rgb)
    adaptive_method = (
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        if method == "Gaussian"
        else cv2.ADAPTIVE_THRESH_MEAN_C
    )
    thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    b_size = ensure_odd_kernel(block_size)
    return cv2.adaptiveThreshold(
        gray, 255, adaptive_method, thresh_type, b_size, int(c_val)
    )


def segment_otsu(
    rgb: np.ndarray, blur_kernel: int = 5, invert: bool = False
) -> tuple[np.ndarray, float]:
    """Apply Otsu's automatic variance-minimizing thresholding."""
    gray = to_grayscale(rgb)
    if blur_kernel > 1:
        k = ensure_odd_kernel(blur_kernel)
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    base_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    otsu_val, mask = cv2.threshold(gray, 0, 255, base_type | cv2.THRESH_OTSU)
    return mask, float(otsu_val)


# ---------------------------------------------------------------------------
# Session State & UI Components
# ---------------------------------------------------------------------------


def init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    defaults: dict[str, Any] = {
        "original_image": None,
        "image_meta": None,
        "last_file_signature": None,
        "processed_image": None,
        "processed_params": None,
        "processed_label": None,
        "is_transparent": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def update_processed_result(
    image: np.ndarray,
    label: str,
    params: dict[str, Any],
    is_transparent: bool = False,
) -> None:
    """Store the latest processed output and parameters in session state."""
    st.session_state.processed_image = image
    st.session_state.processed_label = label
    st.session_state.processed_params = params
    st.session_state.is_transparent = is_transparent


def render_comparison_panel(key_prefix: str) -> None:
    """Render side-by-side Original vs Processed comparison, parameters, and download."""
    original = st.session_state.original_image
    processed = st.session_state.processed_image

    if original is None or processed is None:
        return

    st.divider()
    st.subheader(f"Comparison — {st.session_state.processed_label}")

    col_orig, col_proc = st.columns(2)
    with col_orig:
        st.markdown("**Original Image**")
        st.image(original, use_container_width=True)

    with col_proc:
        st.markdown("**Processed Image**")
        if st.session_state.is_transparent and processed.ndim == 3 and processed.shape[2] == 4:
            preview = create_checkerboard_preview(processed)
            st.image(
                preview,
                caption="Checkerboard indicates transparent alpha channel",
                use_container_width=True,
            )
        else:
            st.image(processed, use_container_width=True)

    meta_col, dl_col = st.columns([2, 1])
    with meta_col:
        st.markdown("**Applied Parameters**")
        st.json(st.session_state.processed_params or {})

    with dl_col:
        st.markdown("**Export Result**")
        if st.session_state.is_transparent:
            export_fmt = "PNG"
            st.caption("Transparent output is exported as PNG (RGBA).")
        else:
            export_fmt = st.selectbox(
                "Output format",
                options=["PNG", "JPEG", "WEBP"],
                key=f"{key_prefix}_export_fmt",
            )

        out_bytes = encode_image_bytes(processed, fmt=export_fmt)
        base_name = (st.session_state.image_meta or {}).get("filename", "image").rsplit(
            ".", 1
        )[0]
        ext = export_fmt.lower()
        st.download_button(
            label=f"Download {export_fmt}",
            data=out_bytes,
            file_name=f"{base_name}_processed.{ext}",
            mime=f"image/{'jpeg' if ext == 'jpg' else ext}",
            key=f"{key_prefix}_download_btn",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the VisionLab Streamlit application."""
    init_session_state()

    st.title(f"🔬 {APP_TITLE}")
    st.caption("Interactive Computer Vision Playground powered by OpenCV & Streamlit")

    # ---- Sidebar: Upload, Metadata & Algorithm Quick Selector ----
    with st.sidebar:
        st.header("1. Upload Image")
        uploaded_file = st.file_uploader(
            "Choose an image",
            type=list(ALLOWED_EXTENSIONS),
            help="Supported formats: PNG, JPG, JPEG, BMP, WEBP",
        )

        if uploaded_file is not None:
            sig = (uploaded_file.name, uploaded_file.size)
            if sig != st.session_state.last_file_signature:
                try:
                    rgb_img, meta = validate_and_load_image(uploaded_file)
                    st.session_state.original_image = rgb_img
                    st.session_state.image_meta = meta
                    st.session_state.last_file_signature = sig
                    st.session_state.processed_image = None
                    st.session_state.processed_params = None
                    st.session_state.processed_label = None
                    st.session_state.is_transparent = False
                except ValueError as err:
                    st.error(f"Invalid image: {err}")
                    st.session_state.original_image = None
                    st.session_state.image_meta = None

        if st.session_state.image_meta is not None:
            meta = st.session_state.image_meta
            st.subheader("Image Details")
            m1, m2 = st.columns(2)
            m1.metric("Dimensions", f"{meta['width']} × {meta['height']}")
            m2.metric("Format", meta["format"])
            m3, m4 = st.columns(2)
            m3.metric("File Size", meta["file_size_human"])
            m4.metric("Channels", str(meta["channels"]))

        st.divider()
        st.header("2. Algorithm Defaults")
        default_denoiser = st.selectbox(
            "Preferred Denoising Method",
            ["Gaussian", "Median", "Bilateral", "Bayesian (Gaussian Model)"],
            index=0,
        )
        default_enhancer = st.selectbox(
            "Preferred Enhancement Method",
            [
                "Brightness & Contrast",
                "Sharpening",
                "Grayscale",
                "Histogram Equalization",
                "CLAHE",
            ],
            index=0,
        )
        default_edge = st.selectbox(
            "Preferred Edge Detector",
            ["Canny", "Sobel", "Laplacian"],
            index=0,
        )
        default_seg = st.selectbox(
            "Preferred Segmentation",
            ["Binary Threshold", "Adaptive Threshold", "Otsu Threshold"],
            index=0,
        )

        if st.session_state.processed_image is not None:
            if st.button("Reset Processed Output", use_container_width=True):
                st.session_state.processed_image = None
                st.session_state.processed_params = None
                st.session_state.processed_label = None
                st.session_state.is_transparent = False
                st.rerun()

    # ---- Guard: Require an uploaded image ----
    if st.session_state.original_image is None:
        st.info(
            "Upload an image in the left sidebar (`PNG`, `JPG`, `JPEG`, `BMP`, or `WEBP`) "
            "to get started."
        )
        return

    rgb = st.session_state.original_image

    with st.expander("Original Image Preview", expanded=st.session_state.processed_image is None):
        st.image(rgb, caption=st.session_state.image_meta["filename"], use_container_width=True)

    # ---- Main Processing Tabs ----
    tab_bg, tab_denoise, tab_enhance, tab_edge, tab_seg = st.tabs(
        [
            "🪄 Background Removal",
            "🧹 Denoising",
            "✨ Enhancement",
            "📐 Edge Detection",
            "🎯 Segmentation",
        ]
    )

    # 1. Background Removal
    with tab_bg:
        st.subheader("GrabCut Background Removal")
        col1, col2, col3 = st.columns(3)
        with col1:
            bg_backend = st.selectbox(
                "Backend",
                options=list(BACKGROUND_REMOVAL_BACKENDS.keys()),
                help="Extensible registry (ready for U²-Net / MODNet).",
            )
        with col2:
            gc_iters = st.slider("GrabCut Iterations", min_value=1, max_value=15, value=5)
        with col3:
            gc_margin = st.slider(
                "ROI Border Margin (%)", min_value=1, max_value=30, value=8
            )

        if st.button("Remove Background", type="primary", key="run_bg"):
            progress = st.progress(0, text="Initializing GrabCut...")
            try:
                progress.progress(30, text="Running foreground/background segmentation...")
                rgba, info = remove_background(
                    rgb,
                    backend=bg_backend,
                    iterations=gc_iters,
                    margin_pct=gc_margin / 100.0,
                )
                progress.progress(100, text="Completed!")
                update_processed_result(
                    rgba,
                    label="Background Removal (GrabCut)",
                    params={
                        "backend": bg_backend,
                        "iterations": gc_iters,
                        "roi_margin_pct": gc_margin,
                        **info,
                    },
                    is_transparent=True,
                )
            except Exception as exc:
                st.error(f"Background removal failed: {exc}")
            finally:
                progress.empty()

    # 2. Image Denoising
    with tab_denoise:
        st.subheader("Image Denoising")
        denoise_algo = st.selectbox(
            "Denoising Algorithm",
            ["Gaussian", "Median", "Bilateral", "Bayesian (Gaussian Model)"],
            index=["Gaussian", "Median", "Bilateral", "Bayesian (Gaussian Model)"].index(
                default_denoiser
            ),
            key="tab_denoise_algo",
        )

        params_denoise: dict[str, Any] = {"algorithm": denoise_algo}
        if denoise_algo == "Gaussian":
            c1, c2 = st.columns(2)
            k_size = c1.slider("Kernel Size", 3, 21, 5, step=2, key="gauss_k")
            sigma = c2.slider("Sigma", 0.1, 10.0, 1.2, step=0.1, key="gauss_s")
            params_denoise.update({"kernel_size": k_size, "sigma": sigma})
        elif denoise_algo == "Median":
            k_size = st.slider("Kernel Size", 3, 21, 5, step=2, key="med_k")
            params_denoise.update({"kernel_size": k_size})
        elif denoise_algo == "Bilateral":
            c1, c2, c3 = st.columns(3)
            d_val = c1.slider("Diameter (d)", 3, 21, 9, step=2, key="bil_d")
            s_color = c2.slider("Sigma Color", 10.0, 200.0, 75.0, step=5.0, key="bil_sc")
            s_space = c3.slider("Sigma Space", 10.0, 200.0, 75.0, step=5.0, key="bil_ss")
            params_denoise.update(
                {"d": d_val, "sigma_color": s_color, "sigma_space": s_space}
            )
        else:
            c1, c2 = st.columns(2)
            k_size = c1.slider("Local Window Size", 3, 15, 5, step=2, key="bay_k")
            noise_sig = c2.slider(
                "Noise Std Dev (σ)", 1.0, 60.0, 15.0, step=1.0, key="bay_sig"
            )
            params_denoise.update({"kernel_size": k_size, "noise_sigma": noise_sig})

        if st.button("Apply Denoising", type="primary", key="run_denoise"):
            with st.spinner(f"Applying {denoise_algo} denoising..."):
                try:
                    if denoise_algo == "Gaussian":
                        res = denoise_gaussian(
                            rgb, params_denoise["kernel_size"], params_denoise["sigma"]
                        )
                    elif denoise_algo == "Median":
                        res = denoise_median(rgb, params_denoise["kernel_size"])
                    elif denoise_algo == "Bilateral":
                        res = denoise_bilateral(
                            rgb,
                            params_denoise["d"],
                            params_denoise["sigma_color"],
                            params_denoise["sigma_space"],
                        )
                    else:
                        res = denoise_bayesian(
                            rgb,
                            params_denoise["kernel_size"],
                            params_denoise["noise_sigma"],
                        )
                    update_processed_result(
                        res, label=f"Denoising ({denoise_algo})", params=params_denoise
                    )
                except Exception as exc:
                    st.error(f"Denoising failed: {exc}")

    # 3. Image Enhancement
    with tab_enhance:
        st.subheader("Image Enhancement")
        enhance_algo = st.selectbox(
            "Enhancement Operation",
            [
                "Brightness & Contrast",
                "Sharpening",
                "Grayscale",
                "Histogram Equalization",
                "CLAHE",
            ],
            index=[
                "Brightness & Contrast",
                "Sharpening",
                "Grayscale",
                "Histogram Equalization",
                "CLAHE",
            ].index(default_enhancer),
            key="tab_enhance_algo",
        )

        params_enhance: dict[str, Any] = {"operation": enhance_algo}
        if enhance_algo == "Brightness & Contrast":
            c1, c2 = st.columns(2)
            bright = c1.slider("Brightness", -100, 100, 0, key="enh_bright")
            contrast = c2.slider("Contrast", 0.2, 3.0, 1.0, step=0.05, key="enh_contrast")
            params_enhance.update({"brightness": bright, "contrast": contrast})
        elif enhance_algo == "Sharpening":
            c1, c2 = st.columns(2)
            strength = c1.slider(
                "Sharpening Strength", 0.1, 3.0, 1.0, step=0.1, key="enh_sharp"
            )
            sharp_sigma = c2.slider(
                "Blur Sigma", 0.5, 5.0, 1.5, step=0.1, key="enh_sharp_sigma"
            )
            params_enhance.update({"strength": strength, "sigma": sharp_sigma})
        elif enhance_algo == "CLAHE":
            c1, c2 = st.columns(2)
            clip = c1.slider("Clip Limit", 0.5, 10.0, 2.0, step=0.5, key="enh_clip")
            grid = c2.slider("Tile Grid Size", 2, 16, 8, step=2, key="enh_grid")
            params_enhance.update({"clip_limit": clip, "tile_grid_size": grid})

        if st.button("Apply Enhancement", type="primary", key="run_enhance"):
            with st.spinner(f"Applying {enhance_algo}..."):
                try:
                    if enhance_algo == "Brightness & Contrast":
                        res = enhance_brightness_contrast(
                            rgb,
                            params_enhance["brightness"],
                            params_enhance["contrast"],
                        )
                    elif enhance_algo == "Sharpening":
                        res = enhance_sharpen(
                            rgb,
                            params_enhance["strength"],
                            params_enhance["sigma"],
                        )
                    elif enhance_algo == "Grayscale":
                        res = enhance_grayscale(rgb)
                    elif enhance_algo == "Histogram Equalization":
                        res = enhance_histogram_equalization(rgb)
                    else:
                        res = enhance_clahe(
                            rgb,
                            params_enhance["clip_limit"],
                            params_enhance["tile_grid_size"],
                        )
                    update_processed_result(
                        res, label=f"Enhancement ({enhance_algo})", params=params_enhance
                    )
                except Exception as exc:
                    st.error(f"Enhancement failed: {exc}")

    # 4. Edge Detection
    with tab_edge:
        st.subheader("Edge Detection")
        edge_algo = st.selectbox(
            "Edge Detector",
            ["Canny", "Sobel", "Laplacian"],
            index=["Canny", "Sobel", "Laplacian"].index(default_edge),
            key="tab_edge_algo",
        )

        params_edge: dict[str, Any] = {"algorithm": edge_algo}
        if edge_algo == "Canny":
            c1, c2, c3, c4 = st.columns(4)
            t1 = c1.slider("Lower Threshold", 0, 255, 100, key="canny_t1")
            t2 = c2.slider("Upper Threshold", 0, 255, 200, key="canny_t2")
            ap = c3.selectbox("Aperture Size", [3, 5, 7], index=0, key="canny_ap")
            bk = c4.slider("Pre-Blur Kernel", 1, 9, 3, step=2, key="canny_bk")
            params_edge.update(
                {
                    "threshold1": t1,
                    "threshold2": t2,
                    "aperture_size": ap,
                    "blur_kernel": bk,
                }
            )
        elif edge_algo == "Sobel":
            c1, c2 = st.columns(2)
            k_size = c1.selectbox("Kernel Size", [3, 5, 7], index=0, key="sobel_k")
            direction = c2.selectbox(
                "Gradient Direction", ["Combined", "X", "Y"], index=0, key="sobel_dir"
            )
            params_edge.update({"ksize": k_size, "direction": direction})
        else:
            c1, c2 = st.columns(2)
            k_size = c1.selectbox("Kernel Size", [1, 3, 5, 7], index=1, key="lap_k")
            bk = c2.slider("Pre-Blur Kernel", 1, 9, 3, step=2, key="lap_bk")
            params_edge.update({"ksize": k_size, "blur_kernel": bk})

        if st.button("Detect Edges", type="primary", key="run_edge"):
            with st.spinner(f"Running {edge_algo} edge detection..."):
                try:
                    if edge_algo == "Canny":
                        res = detect_edges_canny(
                            rgb,
                            params_edge["threshold1"],
                            params_edge["threshold2"],
                            params_edge["aperture_size"],
                            params_edge["blur_kernel"],
                        )
                    elif edge_algo == "Sobel":
                        res = detect_edges_sobel(
                            rgb, params_edge["ksize"], params_edge["direction"]
                        )
                    else:
                        res = detect_edges_laplacian(
                            rgb, params_edge["ksize"], params_edge["blur_kernel"]
                        )
                    update_processed_result(
                        res, label=f"Edge Detection ({edge_algo})", params=params_edge
                    )
                except Exception as exc:
                    st.error(f"Edge detection failed: {exc}")

    # 5. Image Segmentation
    with tab_seg:
        st.subheader("Threshold-Based Image Segmentation")
        seg_algo = st.selectbox(
            "Segmentation Method",
            ["Binary Threshold", "Adaptive Threshold", "Otsu Threshold"],
            index=[
                "Binary Threshold",
                "Adaptive Threshold",
                "Otsu Threshold",
            ].index(default_seg),
            key="tab_seg_algo",
        )

        params_seg: dict[str, Any] = {"method": seg_algo}
        if seg_algo == "Binary Threshold":
            c1, c2 = st.columns(2)
            t_val = c1.slider("Threshold Value", 0, 255, 127, key="seg_bin_t")
            inv = c2.checkbox("Invert Mask", value=False, key="seg_bin_inv")
            params_seg.update({"threshold": t_val, "invert": inv})
        elif seg_algo == "Adaptive Threshold":
            c1, c2, c3, c4 = st.columns(4)
            a_method = c1.selectbox(
                "Adaptive Method", ["Gaussian", "Mean"], key="seg_ad_m"
            )
            b_size = c2.slider("Block Size", 3, 51, 11, step=2, key="seg_ad_b")
            c_val = c3.slider("Constant C", -20, 20, 2, key="seg_ad_c")
            inv = c4.checkbox("Invert Mask", value=False, key="seg_ad_inv")
            params_seg.update(
                {
                    "adaptive_method": a_method,
                    "block_size": b_size,
                    "C": c_val,
                    "invert": inv,
                }
            )
        else:
            c1, c2 = st.columns(2)
            bk = c1.slider("Pre-Blur Kernel", 1, 11, 5, step=2, key="seg_otsu_bk")
            inv = c2.checkbox("Invert Mask", value=False, key="seg_otsu_inv")
            params_seg.update({"blur_kernel": bk, "invert": inv})

        if st.button("Segment Image", type="primary", key="run_seg"):
            with st.spinner(f"Running {seg_algo}..."):
                try:
                    if seg_algo == "Binary Threshold":
                        res = segment_binary(
                            rgb, params_seg["threshold"], params_seg["invert"]
                        )
                    elif seg_algo == "Adaptive Threshold":
                        res = segment_adaptive(
                            rgb,
                            params_seg["adaptive_method"],
                            params_seg["block_size"],
                            params_seg["C"],
                            params_seg["invert"],
                        )
                    else:
                        res, otsu_thresh = segment_otsu(
                            rgb, params_seg["blur_kernel"], params_seg["invert"]
                        )
                        params_seg["computed_otsu_threshold"] = otsu_thresh
                    update_processed_result(
                        res, label=f"Segmentation ({seg_algo})", params=params_seg
                    )
                except Exception as exc:
                    st.error(f"Segmentation failed: {exc}")

    # ---- Global Side-by-Side Comparison & Export ----
    render_comparison_panel(key_prefix="main_compare")


if __name__ == "__main__":
    main()
