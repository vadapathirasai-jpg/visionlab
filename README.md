# VisionLab

An interactive, local-first Computer Vision playground built with **Streamlit** and **OpenCV**. Upload images, experiment with classical and statistical image-processing algorithms, remove backgrounds with GrabCut, compare original vs. processed results side by side, and export the output.

---

## Features

- **Image Upload & Validation**: Supports `PNG`, `JPG`, `JPEG`, `BMP`, and `WEBP`. Validates file integrity, resolution limits, and EXIF orientation, and displays dimensions, format, channels, and file size.
- **Background Removal**: OpenCV GrabCut segmentation with configurable iterations and ROI border margin, checkerboard transparency preview, and transparent `RGBA` PNG export. Built with an extensible backend registry (`BACKGROUND_REMOVAL_BACKENDS`) for future integration of deep-learning models such as **U²-Net** or **MODNet**.
- **Image Denoising**:
  - Gaussian smoothing
  - Median filtering
  - Edge-preserving Bilateral filtering
  - **Bayesian MMSE / Local Wiener Denoising** using a Gaussian noise model and local prior estimation
- **Image Enhancement**:
  - Brightness & contrast adjustment
  - Unsharp-mask sharpening
  - Grayscale conversion
  - Luminance histogram equalization (YCrCb)
  - CLAHE (Contrast Limited Adaptive Histogram Equalization in LAB space)
- **Edge Detection**: Canny, Sobel (X, Y, Combined), and Laplacian operators with configurable thresholds and kernel sizes.
- **Image Segmentation**: Global Binary thresholding, Adaptive thresholding (Mean / Gaussian), and Otsu's automatic thresholding.
- **Comparison & Export**: Side-by-side Original vs. Processed view, JSON summary of applied parameters, and one-click download in `PNG`, `JPEG`, or `WEBP`.

---

## Architecture

VisionLab runs as a single-framework **Streamlit** application with all image processing executed locally in memory using **OpenCV (headless)**, **NumPy**, and **Pillow**:

1. **Input Layer (`validate_and_load_image`)**: Verifies uploaded bytes with Pillow, normalizes EXIF orientation, and converts images to `uint8` RGB NumPy arrays stored in `st.session_state`.
2. **Processing Layer**: Pure, stateless OpenCV/NumPy functions grouped by domain (background removal, denoising, enhancement, edge detection, segmentation). Color-space conversions (RGB ↔ BGR, YCrCb, LAB, Grayscale, RGBA) are handled explicitly inside each function.
3. **Presentation Layer**: Sidebar for image upload, metadata, and algorithm defaults; tabbed main workspace for parameter tuning with progress indicators; unified comparison panel for side-by-side visualization and export.

---

## Folder Structure

```text
visionlab/
│
├── app.py
├── requirements.txt
├── Dockerfile
├── .env.example
├── README.md
│
└── .github/
    └── workflows/
        └── containerize.yml
```

---

## Local Installation & Setup

### Prerequisites

- Python **3.11+**
- `pip`

### 1. Create and Activate a Virtual Environment

**Linux / macOS:**

```bash
cd visionlab
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
cd visionlab
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure Environment Variables (Optional)

Copy `.env.example` to `.env` to customize settings such as `VISIONLAB_MAX_IMAGE_PIXELS` or `VISIONLAB_ALLOWED_EXTENSIONS`:

```bash
cp .env.example .env
```

### 4. Run the Application

```bash
streamlit run app.py
```

The app will be available at `http://localhost:8501`.

---

## Docker Build & Run

Build the production image from the `visionlab/` directory:

```bash
docker build -t visionlab:latest .
```

Run the container (optionally passing `--env-file .env`):

```bash
docker run -d --name visionlab --env-file .env -p 8501:8501 visionlab:latest
```

Verify the container healthcheck:

```bash
docker ps
curl -f http://localhost:8501/_stcore/health
```

Stop and remove the container:

```bash
docker stop visionlab && docker rm visionlab
```

---

## Publishing to GitHub Container Registry (GHCR)

The workflow in `.github/workflows/containerize.yml` automatically builds and pushes the Docker image to `ghcr.io/<owner>/<repo>` on every push to `main` or when triggered manually via `workflow_dispatch`.

### Manual Push (Optional)

1. Create a GitHub Personal Access Token (PAT) with `write:packages` scope.
2. Authenticate Docker with GHCR:

```bash
echo "$GHCR_TOKEN" | docker login ghcr.io -u <github-username> --password-stdin
```

3. Tag and push the image:

```bash
docker tag visionlab:latest ghcr.io/<github-username>/visionlab:latest
docker push ghcr.io/<github-username>/visionlab:latest
```

---

## Example Screenshots

> *Add screenshots of your local session below after running the app.*

- **Sidebar & Image Upload**: Displays file validation, dimensions, format, and size metrics.
- **GrabCut Background Removal**: Side-by-side original image and checkerboard transparent preview with PNG download.
- **Denoising & Enhancement Comparison**: Real-time parameter tuning with JSON parameter log.
"# visionlab" 
