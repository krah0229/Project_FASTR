# Project FASTR

Computer vision project, organised in three parts.

| Folder | Status | Contents |
|---|---|---|
| `01_foundations/` | Complete | OpenCV fundamentals: image and video I/O, drawing, filtering, thresholding, edges and contours, motion and face detection |
| `02_research/` | Planned | Research work building on the foundations |
| `03_side_projects/` | Planned | Smaller standalone projects |

## Setup

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    jupyter lab

Open the notebooks from their own folder so the relative paths to `data/` resolve.
