from ultralytics import YOLO

# Load a model
model = YOLO("best.pt")  # load an official model
# model = YOLO("path/to/best.pt")  # load a custom model

source = "stacked_gripper.png"

# Predict with the model
results = model(source, imgsz=1024, conf=0.4)  # predict on an image

# Access the results
print("Nr of results:", len(results))
for result in results:
    # xy = result.masks.xy  # mask in polygon format
    # xyn = result.masks.xyn  # normalized
    # masks = result.masks.data  # mask in matrix format (num_objects x H x W)
    result.show()