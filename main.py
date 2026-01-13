from detection import detect_object
from segmentation import segment_objects, display_masks
import cv2

if __name__ == "__main__":
    src = "stacked.png"

    img = cv2.imread(src)

    center_ls = detect_object("best.pt", src, class_id=0)  
    print(f"Nr of detected objects: {len(center_ls)}")
    segment_results_ls = segment_objects(img, center_ls)
    print(f"Nr of segmented objects: {len(segment_results_ls)}")
    display_masks(img, segment_results_ls)
