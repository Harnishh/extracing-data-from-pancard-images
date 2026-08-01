import easyocr
import cv2

reader = easyocr.Reader(['en'])

files = [
    "name1_crop.jpg",
    "father_name1_crop.jpg",
    "dob1_crop.jpg",
    "pan_number1_crop.jpg"
]

for file in files:

    img = cv2.imread(file)

    result = reader.readtext(
        img,
        detail=0
    )

    print("\n", file)
    print(result)