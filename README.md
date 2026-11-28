# Football Player Tracking & Segmentation

![Python](https://img.shields.io/badge/Python-3.11-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-Tracking-green)
![SAM](https://img.shields.io/badge/SAM-Segmentation-purple)

A hybrid computer vision pipeline for football player tracking, SAM-based instance segmentation, trajectory visualization, and motion analysis using Python, OpenCV, and PyTorch.

The idea is simple: select a player, follow their movement throughout a video, segment their silhouette, and visualize their trajectory.

## Demo

![Player tracking and segmentation demo](assets/demo.gif)

## How it works

1. Select a player in the first frame.
2. Track the player using CSRT or KCF.
3. Pass the tracked bounding box to the Segment Anything Model (SAM).
4. Refine the segmentation mask and highlight the player.
5. Update the movement trajectory and save the results.

```text
Input Video → Tracking → SAM Segmentation → Visualization → Output
```

## Features

- Single-player tracking with CSRT and KCF.
- SAM-based segmentation and mask refinement.
- Player highlighting and trajectory visualization.
- Video export, per-frame coordinates (CSV), and processing metrics (JSON).
- CPU and GPU support.
- Modular Python code and basic unit tests.

## Getting started

Clone the repository or download its source code, then create the Conda environment from the project directory:

```bash
conda env create -f environment.yml
conda activate football-tracking
```

Place your input video in `data/football.mp4` and run:

```bash
python main.py --input data/football.mp4 --device cpu --show
```

Select a player and confirm with Enter or Space. Press `q` to stop the preview.

For CUDA-enabled PyTorch, use `--device 0` instead of `--device cpu`. SAM weights may be downloaded on the first run.

If the OpenCV tracker is unavailable because of conflicting OpenCV packages, reinstall `opencv-contrib-python` as the only OpenCV wheel in the environment.

## Project structure

```text
football-player-tracking/
├── main.py
├── src/          # Tracking, segmentation, trajectory and visualization
├── tests/        # Unit tests
├── assets/       # Demo GIF
├── data/         # Input videos
└── outputs/      # Generated results
```

## Results and limitations

The application saves a processed MP4 video, a CSV file containing player coordinates, and a JSON file with processing statistics in `outputs/`.

The current version tracks one manually selected player. Occlusion and tracker drift can affect the results, and automatic re-identification is not implemented. Trajectories are measured in image pixels, not in real-world pitch coordinates.

Run the basic tests with:

```bash
python -m pytest -q
```

## Demo footage and credits

<<<<<<< HEAD
The source footage for the demo is from [SoccerTrack v2](https://github.com/AtomScott/SoccerTrack-v2), match 117092, second half.
=======
## Demo

>>>>>>> 9902dfdeab280042201334b756f2e93d47b761ea

- [Original video](https://huggingface.co/datasets/atomscott/soccertrack-v2/blob/main/videos/117092/117092_panorama_2nd_half.mp4)
- Credit: SoccerTrack v2 dataset authors and contributors.
- Dataset license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ([dataset license notice](https://github.com/AtomScott/SoccerTrack-v2/blob/main/LICENSE-DATA)).
- Modifications: player tracking, segmentation, visual highlighting and trajectory overlays.

The footage retains its original license. The project uses OpenCV, PyTorch and Ultralytics SAM; their respective licensing terms apply separately.
