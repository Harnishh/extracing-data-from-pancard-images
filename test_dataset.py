import cv2

# Load image
img = cv2.imread(
    "00c9a978-5824b6d556cb8ddc57a31b3d_pan_jpg.rf.d5149e50aa542320b664da32534f0cca.jpg"
)

# Read labels
with open(
    "00c9a978-5824b6d556cb8ddc57a31b3d_pan_jpg.rf.d5149e50aa542320b664da32534f0cca.txt",
    "r"
) as f:

    labels = f.readlines()

# Image dimensions
h, w, _ = img.shape

# FINAL CORRECT CLASS MAPPING
classes = {
    0: "dob",
    1: "father_name",
    2: "name",
    3: "pan_number"
}

# Colors
colors = {
    0: (0, 0, 255),       # Red
    1: (0, 255, 0),       # Green
    2: (255, 0, 0),       # Blue
    3: (255, 255, 0)      # Cyan
}

# Draw boxes
for label in labels:

    cls, x, y, bw, bh = map(float, label.split())

    cls = int(cls)

    # YOLO -> pixel coordinates
    x1 = int((x - bw / 2) * w)
    y1 = int((y - bh / 2) * h)

    x2 = int((x + bw / 2) * w)
    y2 = int((y + bh / 2) * h)

    color = colors[cls]

    # Rectangle
    cv2.rectangle(
        img,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    # Text label
    cv2.putText(
        img,
        classes[cls],
        (x1, max(y1 - 10, 0)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2
    )

# Save output
cv2.imwrite("output.jpg", img)

print("Output image saved successfully")