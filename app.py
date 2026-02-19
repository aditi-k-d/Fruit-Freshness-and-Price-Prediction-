from flask import Flask, render_template, request, Response, send_from_directory
import os
from ultralytics import YOLO
from pymongo import MongoClient
from werkzeug.utils import secure_filename
import cv2
import atexit
import numpy as np
import pandas as pd
from datetime import datetime
import amla_price_predictor_utils as ppu
from collections import Counter

# Flask setup
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# MongoDB setup
client = MongoClient("mongodb://localhost:27017/")
db = client['fruit_detection']
collection = db['predictions']

# Load YOLO model
model = YOLO("yolov8_model/best.pt")

# Initialize price prediction model
print("\n--- Initializing Pune-Only Price Prediction Model ---")
ppu.initialize_price_model()
print("--- Initialization Complete ---\n")

# -------------------------------------------------------------------
#  YOLO → Quality name normalization
# -------------------------------------------------------------------
QUALITY_MAP = {
    "fresh": "Fresh",
    "good": "Fresh",
    "semi-rotten": "Semi-Rotten",
    "semirotten": "Semi-Rotten",
    "semi rotten": "Semi-Rotten",
    "bad": "Semi-Rotten",
    "rotten": "Rotten",
    "damaged": "Rotten"
}

def map_yolo_label(label):
    """Maps YOLO class names to normalized quality strings."""
    l = label.strip().lower()
    return QUALITY_MAP.get(l, "Semi-Rotten")

# -------------------------------------------------------------------
#  NEW MULTI-DETECTION LOGIC
# -------------------------------------------------------------------
def get_all_detected_categories(results):
    """
    Returns frequency of each detected amla quality instead of collapsing into one.
    Example output:  {"Fresh": 3, "Semi-Rotten": 1, "Rotten": 2}
    """
    try:
        names = results[0].names
        class_ids = results[0].boxes.cls.cpu().numpy().astype(int)

        if len(class_ids) == 0:
            return {"Semi-Rotten": 1}  # default fallback

        mapped = []
        for c in class_ids:
            yolo_label = names[c]
            mapped.append(map_yolo_label(yolo_label))

        return dict(Counter(mapped))

    except Exception as e:
        print("Error in multi mapping:", e)
        return {"Semi-Rotten": 1}


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return "No file uploaded", 400

    file = request.files['file']

    if file.filename == '':
        return "No file selected", 400

    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # ---------------- IMAGE PROCESSING ----------------
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            results = model.predict(source=filepath)

            # MULTI QUALITY EXTRACTION
            quality_counts = get_all_detected_categories(results)
            print("Detected categories:", quality_counts)

            # MULTI PRICE PREDICTION
            multi_price_output = {}
            for quality in quality_counts.keys():
                price, factors = ppu.predict_price(quality)
                multi_price_output[quality] = price

            # Save annotated image
            annotated_filename = 'annotated_' + filename
            annotated_filepath = os.path.join(app.config['UPLOAD_FOLDER'], annotated_filename)
            results[0].save(filename=annotated_filepath)

            # store in MongoDB
            collection.insert_one({
                "timestamp": datetime.now(),
                "original_filename": filename,
                "annotated_filename": annotated_filename,
                "quality_distribution": quality_counts,
                "multi_prices": {k: float(v) for k, v in multi_price_output.items()}
            })

            return render_template(
                "result.html",
                filename=filename,
                annotated_filename=annotated_filename,
                quality_counts=quality_counts,
                multi_prices=multi_price_output
            )

        # ---------------- VIDEO HANDLING (Optional) ----------------
        elif filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
            cap = cv2.VideoCapture(filepath)
            annotated_filename = 'annotated_' + os.path.splitext(filename)[0] + '.mp4'
            annotated_filepath = os.path.join(app.config['UPLOAD_FOLDER'], annotated_filename)

            frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = int(cap.get(cv2.CAP_PROP_FPS) or 20)

            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(annotated_filepath, fourcc, fps, (frame_width, frame_height))

            quality_log = []

            while cap.isOpened():
                success, frame = cap.read()
                if not success:
                    break

                results = model(frame)
                annotated_frame = results[0].plot()
                out.write(annotated_frame)

                quality_counts = get_all_detected_categories(results)
                for k, v in quality_counts.items():
                    quality_log += [k] * v

            cap.release()
            out.release()

            final_quality_counts = dict(Counter(quality_log))
            multi_price_output = {}
            for quality in final_quality_counts.keys():
                price, factors = ppu.predict_price(quality)
                multi_price_output[quality] = price

            collection.insert_one({
                "timestamp": datetime.now(),
                "original_filename": filename,
                "annotated_filename": annotated_filename,
                "quality_distribution": final_quality_counts,
                "multi_prices": {k: float(v) for k, v in multi_price_output.items()}
            })

            return render_template(
                "result.html",
                filename=filename,
                annotated_filename=annotated_filename,
                quality_counts=final_quality_counts,
                multi_prices=multi_price_output
            )

        else:
            os.remove(filepath)
            return "Unsupported file format", 400

    return "Upload failed", 500


# ------------------- CAMERA STREAM -------------------
camera = cv2.VideoCapture(0)
atexit.register(lambda: camera.release())

def generate_frames():
    if not camera.isOpened():
        print("⚠️ Webcam not detected!")
        return

    frame_counter = 0  # used to limit price predictions for speed

    live_prices = {}  # store last price values

    while True:
        success, frame = camera.read()
        if not success:
            break

        # Run YOLO detection
        results = model(frame)
        annotated_frame = results[0].plot()

        # Predict price every 10 frames (~2–3 times/sec)
        if frame_counter % 10 == 0:
            quality_counts = get_all_detected_categories(results)

            live_prices = {}
            for quality in quality_counts.keys():
                price, _ = ppu.predict_price(quality)
                live_prices[quality] = price

        frame_counter += 1

        # Draw prices on top of annotated video
        y_offset = 30
        for quality, price in live_prices.items():
            text = f"{quality}: {price:.2f} INR/Kg"
            cv2.putText(
                annotated_frame,
                text,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
            y_offset += 30

        # Encode and stream
        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        if not ret:
            continue

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' +
               buffer.tobytes() +
               b'\r\n')



@app.route('/video_feed')
def video_feed():
    if not camera.isOpened():
        return "⚠️ No webcam detected.", 503
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


# ------------------ IMPORTANT FIX FOR WINDOWS ------------------
if __name__ == '__main__':
    app.run(debug=False, use_reloader=False)
