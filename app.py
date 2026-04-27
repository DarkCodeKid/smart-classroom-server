from flask import Flask, request, jsonify
import cv2
import numpy as np
from ultralytics import YOLO

app = Flask(__name__)
model = YOLO("yolov8n.pt")

@app.route("/detect", methods=["POST"])
def detect():

    file = request.files["image"]
    img_bytes = file.read()

    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    h, w, _ = frame.shape

    left = middle = right = 0

    results = model(frame, imgsz=320)

    for r in results:
        for box in r.boxes:
            cls = int(box.cls)

            if model.names[cls] == "person":

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                x_center = (x1 + x2) // 2

                if x_center < w/3:
                    left += 1
                elif x_center < 2*w/3:
                    middle += 1
                else:
                    right += 1

    return jsonify({
        "left": left,
        "middle": middle,
        "right": right
    })

app.run(host="0.0.0.0", port=5000)