from PIL import Image

img = Image.open("test.jpg")

# Convert to RGB if needed
if img.mode != "RGB":
    img = img.convert("RGB")

img.save("sample_pan.pdf")