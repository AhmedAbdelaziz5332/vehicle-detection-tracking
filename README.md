# Vehicle Detection, Tracking & Counting

Counting cars and bicycles in a traffic video with classic computer vision: background subtraction, contour filtering, an aspect-ratio rule for classification, and centroid tracking so each vehicle is counted once. Course project (Computer Vision).

## How it works

1. Read the video frame by frame and resize each frame to 800×600.
2. Background subtraction with `cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=50)`, then a binary threshold at 200 and a 5×5 morphological close to fill holes.
3. Find contours and drop anything under 1,500 px of area (noise).
4. Classify each contour by shape:
   - **Car**: area > 4,000 and width/height ratio > 1.2
   - **Bicycle**: 1,500 < area < 8,000 and width/height ratio <= 1.2
5. Track each object by its centroid: a new contour within 100 px of an existing track updates that track, otherwise it starts a new one. A bicycle track that later looks like a car is relabelled as a car.
6. Count a track once, after it has survived 15 frames. Tracks that go 15 frames without a match are dropped.
7. Draw the boxes, labels and live counters on the frame, and print the final totals when the video ends.

This is a heuristic pipeline, not a trained detector: there is no model and no learned parameters, so it works on a fixed camera view where vehicles move against a mostly static background.

## Result

On the test video used for the project, the final print was:

```
Final -> Cars: 3 | Bicycles: 3
```

## Run it

```
pip install -r requirements.txt
```

Set `video_path` inside the notebook to your own video file (the original path points at a local download folder), then run the single cell. Press `q` in the preview window to stop early. The video is not included in this repository.

## Files

- `vehicle_detection_tracking.ipynb` - the complete pipeline in one runnable cell.
