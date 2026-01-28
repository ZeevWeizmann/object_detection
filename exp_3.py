from pathlib import Path
import torch
import cv2
import numpy as np

from yolox.exp import get_exp
from yolox.utils import postprocess
from yolox.data.data_augment import ValTransform
from yolox.data.datasets import COCO_CLASSES

DATA_ROOT = Path.home()
RESULTS_ROOT = Path.home() / "results"
WEIGHTS = Path.home() / "yolox_s.pth"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FRAMES_OFFSET = 100

SEQUENCES = [
    ("MOT17", "MOT17-02-DPM"),
    ("MOT17", "MOT17-05-DPM"),
    ("MOT17", "MOT17-09-DPM"),
    ("MOT20", "MOT20-01"),
    ("MOT20", "MOT20-05"),
]
def pick_frames(frames):
    f1 = frames[0]
    for f in frames:
        if int(f.stem) - int(f1.stem) >= FRAMES_OFFSET:
            return f1, f

exp = get_exp(None, "yolox-s")
model = exp.get_model()

ckpt = torch.load(WEIGHTS, map_location=DEVICE)
model.load_state_dict(ckpt["model"])

model.eval()
model.to(DEVICE)

transform = ValTransform() # canonical YOLOX transform

for dataset, seq in SEQUENCES:
    #nice folder structure
    img_dir = DATA_ROOT / dataset / "train" / seq / "img1"

    frames = sorted(
        [p for p in img_dir.iterdir() if p.suffix == ".jpg"],
        key=lambda p: int(p.stem)
    )

    f1, f2 = pick_frames(frames)

    seq_name = "-".join(seq.split("-")[:2])  
    out_dir = RESULTS_ROOT / seq_name
    out_dir.mkdir(parents=True, exist_ok=True)

    for frame_path in (f1, f2):
        img = cv2.imread(str(frame_path))
        h, w = img.shape[:2]

        img_t, _ = transform(img, None, exp.test_size) #preprocess
        img_t = torch.from_numpy(img_t).unsqueeze(0).to(DEVICE) #add batch dim and make tensor

        scale = min(exp.test_size[0] / h, exp.test_size[1] / w) # for rescaling coords later

        # --- inference ---
        with torch.no_grad():
            outputs = model(img_t)
            outputs = postprocess(
                outputs,
                num_classes=exp.num_classes,
                conf_thre=0.1,   
                nms_thre=0.45
            )

        txt_path = out_dir / f"{frame_path.stem}.txt"

        if outputs[0] is not None:
            detections = outputs[0].cpu().numpy()

            with open(txt_path, "w") as f:
                for i, det in enumerate(detections):
                    x1, y1, x2, y2, obj_conf, cls_conf, cls_id = det
                    conf = obj_conf * cls_conf

                    # back to original image coords
                    x1 /= scale
                    y1 /= scale
                    x2 /= scale
                    y2 /= scale

                    left = int(x1)
                    top = int(y1)
                    width = int(x2 - x1)
                    height = int(y2 - y1)

                    class_name = COCO_CLASSES[int(cls_id)]

                    f.write(
                        f"{i} {left} {top} {width} {height} {conf:.4f} {class_name}\n"
                    )

                    cv2.rectangle(
                        img,
                        (left, top),
                        (left + width, top + height),
                        (255,0,0),
                        2
                    )

                    label = f"{class_name} {conf:.2f}"
                    cv2.putText(
                        img,
                        label,
                        (left, max(0, top - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2
                    )

        cv2.imwrite(str(out_dir / frame_path.name), img)
