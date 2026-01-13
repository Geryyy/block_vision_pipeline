import cv2
import os
import numpy as np
from ultralytics import YOLO
from pathlib import Path



def detect_object(weights_path, image, class_id=0):
     # Load model
    model = YOLO(weights_path)
    if isinstance(image, (str, Path)):  # it's a file path
        # Load image to get dimensions
        img = cv2.imread(image)
        if img is None:
            raise FileNotFoundError(f"Image not found at {image}")
        
    elif isinstance(image, np.ndarray):
        img = image
    else:
        raise TypeError("Input must be a path or an image")
    height, width = img.shape[:2]
    # Predict
    results = model(
        source=img,
        imgsz=1024,
        conf=0.1,
        device="0",
        save=False,
        verbose=False
    )

    r = results[0]

    # If img is RGB (common with PIL / matplotlib), convert to BGR for OpenCV
    img_vis = img.copy()
    # if img_vis.shape[2] == 3:
    #     img_vis = cv2.cvtColor(img_vis, cv2.COLOR_RGB2BGR)

    # Loop over detections
    center_ls = []
    if r.boxes is not None:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf[0])
            cls  = int(box.cls[0])

            # Draw box
            cv2.rectangle(img_vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            center_ls.append(center)
            cv2.circle(img_vis, center, 5, (255, 0, 0), -1)

            # Label
            label = f"{model.names[cls]} {conf:.2f}"
            cv2.putText(
                img_vis, label, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
            )

    cv2.imshow("YOLO detections", img_vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return center_ls





if __name__ == "__main__":
    weights_path = "best.pt"  # Path to YOLOv8 segmentation model weights
    image_path = "stacked.png"  # Path to input image

    center_ls = detect_object(weights_path, image_path, class_id=0)  # class_id=0 for 'person' in COCO dataset
