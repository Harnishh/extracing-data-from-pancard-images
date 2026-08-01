import cv2
from ultralytics import YOLO

# Load trained model
model = YOLO("best.pt")

# Load image
img_path = r"A:\pancard project\1e27ba3d-58cd3a7114d33522400c2a6a_pan_jpg.rf.8fbe27379dcced85691beacf9261722b_blur.jpg"
img = cv2.imread(img_path)

# Class mapping
classes = {
    0: "dob1",
    1: "father_name1",
    2: "name1",
    3: "pan_number1"
}

# Run prediction
results = model(img_path, conf=0.5)

for r in results:

    boxes = r.boxes.xyxy.cpu().numpy()
    class_ids = r.boxes.cls.cpu().numpy()

    for box, cls in zip(boxes, class_ids):

        x1, y1, x2, y2 = map(int, box)

        # Crop detected region
        crop = img[y1:y2, x1:x2]

        label = classes[int(cls)]

        # Save crop
        save_name = f"{label}_crop.jpg"

        cv2.imwrite(save_name, crop)

        print(f"Saved: {save_name}")

print("All crops saved successfully")