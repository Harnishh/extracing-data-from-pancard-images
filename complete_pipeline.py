import cv2
import easyocr
from ultralytics import YOLO
import json

model = YOLO(r"A:\pancard project\best.pt")

reader = easyocr.Reader(['en'])

classes = {
    0: "dob",
    1: "father_name",
    2: "name",
    3: "pan_number"
}

def extract_pan_details(image_path):

    img = cv2.imread(image_path)

    if img is None:
        raise Exception("Could not load image")

    results = model(image_path, conf=0.4)

    data = {
        "name": "",
        "father_name": "",
        "dob": "",
        "pan_number": ""
    }

    for r in results:

        boxes = r.boxes.xyxy.cpu().numpy()
        class_ids = r.boxes.cls.cpu().numpy()

        for box, cls in zip(boxes, class_ids):

            x1, y1, x2, y2 = map(int, box)

            crop = img[y1:y2, x1:x2]
            result = reader.readtext(
                crop,
                detail=0
            )

            text = " ".join(result).strip()

            label = classes[int(cls)]

            data[label] = text

    return data

image_path = r"A:\pancard project\test.jpg"

details = extract_pan_details(image_path)

print(json.dumps(details, indent=4))