# Object Detection Lab

This repository documents my work on object detection using YOLOX and the steps required to adapt the original framework for custom experimental needs.

Repository: https://github.com/ZeevWeizmann/object_detection  
Project page: https://zeevweizmann.github.io/object_detection/

---

## Goal of the Lab

The goal of this Lab was to perform a controlled object detection experiment on multiple MOT sequences in order to:

- select five different MOT sequences,
- extract at least two temporally distant frames from each sequence,
- run a pretrained object detector on the selected frames,
- generate visual outputs with drawn bounding boxes,
- save detection results in a structured, machine-readable text format for each frame.

This setup enables both qualitative inspection of detection results and further quantitative processing.
This lab focuses on object detection as a prerequisite for multi-object tracking.

---

## Dataset and Sequences

The experiments were conducted on sequences from the MOT Challenge datasets.

The following five sequences were selected:

- MOT17-02
- MOT17-05
- MOT17-09
- MOT20-01
- MOT20-05

For each sequence, two frames were selected such that the temporal distance between them was at least 100 frames.

Sequences differing only by detector suffix (e.g., `-DPM`, `-FRCNN`, `-SDP`) were treated as the same sequence.
In the implementation, sequence names were normalized by removing the detector-specific suffix
(e.g., `MOT17-02-DPM` → `MOT17-02`).

---

## Model Choice: YOLOX

YOLOX (developed by Megvii) was selected as the object detector in this lab, as it was explicitly introduced and discussed during the lecture.

YOLOX is a modern single-stage object detection algorithm that builds upon the YOLO family while introducing several important improvements:

- **Anchor-free design**, where objects are detected based on center points rather than predefined anchor boxes,
- **Decoupled head architecture**, separating classification and localization tasks for improved convergence,
- **SimOTA label assignment strategy**, based on optimal transport for more effective training,
- strong use of **Non-Maximum Suppression (NMS)** and **Intersection over Union (IoU)** principles,
- advanced data augmentation techniques such as **Mosaic** and **MixUp**.

The architecture follows the standard object detection pipeline presented in the lecture:

- a **backbone** for feature extraction,
- a **neck** for multi-scale feature aggregation,
- and a **head** for bounding box regression and class prediction.

YOLOX is widely used in both academic research and industrial applications, making it a suitable and
relevant choice for experimenting with object detection on MOT datasets.

In this Lab, the **YOLOX-s** model was used for all experiments.

This model was selected as a balanced trade-off between detection accuracy and computational efficiency.
While larger YOLOX variants (e.g., YOLOX-m, YOLOX-l, YOLOX-x) can achieve higher accuracy, they require significantly more computation and slower inference, which is unnecessary for this assignment.

According to the official YOLOX benchmark:

- **Model:** YOLOX-s
- **Input size:** 640
- **mAP (IoU 0.5:0.95, val):** 40.5
- **mAP (IoU 0.5:0.95, test):** 40.5
- **Inference speed (V100):** 9.8 ms
- **Number of parameters:** 9.0M
- **FLOPs:** 26.8G

YOLOX-s provides sufficiently strong detection performance while remaining fast and lightweight.
This makes it well suited for processing multiple MOT frames efficiently and ensures reproducible experimentation within the scope of the object detection assignment.

Official repository:  
https://github.com/Megvii-BaseDetection/YOLOX

---

## Installation

YOLOX was installed from source as follows:

```bash
git clone git@github.com:Megvii-BaseDetection/YOLOX.git
cd YOLOX
pip3 install -v -e .
```

---

## Standard YOLOX Demo

YOLOX provides a demo script for running inference on images.

Example usage:

```bash
python tools/demo.py image \
    -n yolox-s \
    -c /path/to/yolox_s.pth \
    --path assets/dog.jpg \
    --conf 0.25 \
    --nms 0.45 \
    --tsize 640 \
    --save_result \
    --device gpu
```

---

## Limitation of the Demo Script

Although the demo script is suitable for visualization, it has an important limitation.

The script does not save detection results in a textual or structured format
(such as bounding boxes, class identifiers, or confidence scores).

This limitation makes it unsuitable for downstream data processing,
evaluation pipelines, multi-object tracking, logging, or reproducibility.

---

## Motivation for Model-Level Adaptation

To overcome this limitation, it was necessary to work directly with the YOLOX model and its internal data structures.

This involved:

- understanding the YOLOX experiment configuration format,
- inspecting the raw model outputs,
- extracting predictions before visualization,
- converting detections into a structured representation.

As a result, a custom inference pipeline was implemented that allows full access to detection outputs.

---

## Output Format

For each processed frame, two types of outputs are generated:

### Visual Output

- The original frame with detected bounding boxes drawn on it.
- Each bounding box is annotated with the predicted class label and confidence score.

### Text Output

- A text file is saved per frame.
- Each line corresponds to one detected object and contains:
  - detection index,
  - bounding box coordinates (x, y, width, height),
  - confidence score,
  - predicted class label.

---

## Results

Detection results for all selected sequences are included directly in this repository.

The results are organized by normalized sequence name (without detector suffix):

```
results/
├── MOT17-02/
├── MOT17-05/
├── MOT17-09/
├── MOT20-01/
├── MOT20-05/
```

Each sequence directory contains:

- two processed frames with drawn bounding boxes,
- corresponding text files containing detection outputs for each frame.

The full set of results is available at:  
https://github.com/ZeevWeizmann/object_detection/tree/main/results

---

## Project Page

A lightweight project page is available at:

https://zeevweizmann.github.io/object_detection/

---

## Author

Zeev Weizmann  
GitHub: https://github.com/ZeevWeizmann
