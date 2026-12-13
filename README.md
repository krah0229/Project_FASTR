# Project FASTR

Computer vision project, organised in three parts.

| Folder | Status | Contents |
|---|---|---|
| `foundations/` | Complete | OpenCV fundamentals: image and video I/O, drawing, filtering, thresholding, edges and contours, motion and face detection |
| `research/` | In progress | Computer vision research studies; first: [feature matching reliability](research/feature_matching_reliability/) |
| `applications/` | Planned | Computer vision applications built on the foundations |

## Setup

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    jupyter lab

Open the notebooks from their own folder so the relative paths to `data/` resolve.
