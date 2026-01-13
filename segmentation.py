from ultralytics import FastSAM
import cv2
import numpy as np


def display_masks(img_bgr, results):
    masks = results[0].masks.data  # shape: [N, H, W]

    vis = img_bgr.copy()

    for i, mask in enumerate(masks):
        # convert torch mask -> uint8 numpy
        mask = mask.cpu().numpy().astype(np.uint8)

        # colorize mask
        color = np.random.randint(0, 255, size=3, dtype=np.uint8)

        # write index at center of mask
        # ys, xs = np.where(mask > 0)
        # if len(xs) == 0 or len(ys) == 0:
        #     continue
        # x_center = int(np.mean(xs))
        # y_center = int(np.mean(ys))
        # cv2.putText(
        #     vis,
        #     str(i),
        #     (x_center, y_center),
        #     cv2.FONT_HERSHEY_SIMPLEX,
        #     1,
        #     (int(color[0]), int(color[1]), int(color[2])),
        #     2,
        # )

        
        vis[mask > 0] = (
            0.5 * vis[mask > 0] + 0.5 * color
        )

        cv2.imshow(f"mask_{i}", vis)
        cv2.waitKey(0)

        cv2.destroyAllWindows()


def segment_objects(image, center_ls):
    model = FastSAM("FastSAM-x.pt")  # or FastSAM-x.pt

    results_ls = []
    for center in center_ls:
        results = model(image, points=[center], labels=[1], device="cuda", retina_masks=True, imgsz=1024, conf=0.1, iou=0.9)
        results_ls.append(results[0])

    return results_ls





if __name__ == "__main__":
        
    # Define an inference source
    source = "./stacked.png"

    # Create a FastSAM model
    model = FastSAM("FastSAM-x.pt")  # or FastSAM-x.pt

    # Run inference on an image
    # everything_results = model(source, device="cpu", retina_masks=True, imgsz=1024, conf=0.4, iou=0.9)

    clicked_coord = [0,0]
    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            print(f"Clicked at: x={x}, y={y}")
            clicked_coord[0] = x
            clicked_coord[1] = y
            

    img = cv2.imread(source)
    cv2.imshow("Click image", img)
    cv2.setMouseCallback("Click image", on_mouse)

    cv2.waitKey(0)
    cv2.destroyAllWindows()



    # Run inference with bboxes prompt
    # results = model(source, bboxes=[439, 437, 524, 709])

    # Run inference with points prompt
    # results = model(source, points=[[200, 200]], labels=[1])
    results = model(source, points=[clicked_coord], labels=[1], device="cuda", retina_masks=True, imgsz=1024, conf=0.5, iou=0.9)

    # Run inference with texts prompt
    # results = model(source, texts="block", device="cuda", retina_masks=True, imgsz=1024, conf=0.1, iou=0.9)

    img = cv2.imread(source)
    print(f"Number of results: {len(results)}")
    print(f"Number of masks: {results[0].masks.data.shape[0]}")
    display_masks(img, results)

    # Run inference with bboxes and points and texts prompt at the same time
    # results = model(source, bboxes=[439, 437, 524, 709], points=[[200, 200]], labels=[1], texts="a photo of a dog")