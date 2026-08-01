from ultralytics import YOLO

if __name__ == "__main__":

    # Load pretrained model
    model = YOLO("yolov8s.pt")

    # Train model
    model.train(
        data="data.yaml",
        epochs=50,
        imgsz=960,
        batch=8,
        device=0,
        workers=0,
        amp=False
    )