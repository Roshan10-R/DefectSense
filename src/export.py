from ultralytics import YOLO

def export():
    model = YOLO("models/training/defectsense_v1/weights/best.pt")

    # Export to ONNX
    model.export(
        format="onnx",
        imgsz=640,
        simplify=True,
        opset=12,
    )
    print("ONNX export complete → models/training/defectsense_v1/weights/best.onnx")

    # Export to TFLite 
    model.export(
        format="tflite",
        imgsz=640,
        int8=False,   
    )
    print("TFLite export complete")

if __name__ == "__main__":
    export()