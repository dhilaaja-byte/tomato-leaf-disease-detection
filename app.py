
from flask import Flask, render_template, request, url_for
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename
from PIL import Image
from contextlib import closing
from datetime import datetime
import io
import json
import os
import sqlite3
import uuid
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input

app = Flask(__name__)

IS_VERCEL = os.environ.get("VERCEL") == "1" or bool(os.environ.get("VERCEL_ENV"))
DATABASE_URL = os.environ.get("DATABASE_URL") or os.environ.get("POSTGRES_URL")
MAX_VERCEL_UPLOAD_BYTES = 4 * 1024 * 1024

app.config["UPLOAD_FOLDER"] = os.path.join(app.root_path, "static", "uploads")
if IS_VERCEL:
    app.config["MAX_CONTENT_LENGTH"] = MAX_VERCEL_UPLOAD_BYTES
else:
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    os.makedirs(app.instance_path, exist_ok=True)

HISTORY_DATABASE = os.path.join(app.instance_path, "detection_history.sqlite3")
_history_database_initialized = False

MODEL_DIR = os.path.join(app.root_path, "model", "Tomato_Disease_WebApp_Artifacts")
MODEL_PATH = os.path.join(MODEL_DIR, "best_mobilenetv3_tomato.keras")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.json")
MIN_TOMATO_CONFIDENCE = 0.60


def open_history_connection():
    if DATABASE_URL:
        import psycopg
        from psycopg.rows import dict_row

        return psycopg.connect(DATABASE_URL, row_factory=dict_row)

    if IS_VERCEL:
        raise RuntimeError(
            "Set DATABASE_URL or POSTGRES_URL to a persistent PostgreSQL database."
        )

    connection = sqlite3.connect(HISTORY_DATABASE)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_history_database():
    global _history_database_initialized
    if _history_database_initialized:
        return

    if DATABASE_URL:
        create_table_sql = """
            CREATE TABLE IF NOT EXISTS detection_history (
                id BIGSERIAL PRIMARY KEY,
                image_filename TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence DOUBLE PRECISION NOT NULL,
                is_low_confidence BOOLEAN NOT NULL,
                detected_at TEXT NOT NULL
            )
        """
    else:
        create_table_sql = """
            CREATE TABLE IF NOT EXISTS detection_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_filename TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                is_low_confidence INTEGER NOT NULL,
                detected_at TEXT NOT NULL
            )
        """

    with closing(open_history_connection()) as connection:
        connection.execute(create_table_sql)
        connection.commit()
    _history_database_initialized = True


def save_detection_history(image_reference, prediction, is_low_confidence):
    initialize_history_database()
    placeholder = "%s" if DATABASE_URL else "?"
    with closing(open_history_connection()) as connection:
        connection.execute(
            f"""
            INSERT INTO detection_history
                (image_filename, prediction, confidence, is_low_confidence, detected_at)
            VALUES ({placeholder}, {placeholder}, {placeholder}, {placeholder}, {placeholder})
            """,
            (
                image_reference,
                prediction[0],
                prediction[1],
                bool(is_low_confidence),
                datetime.now().astimezone().strftime("%d-%m-%Y %H:%M"),
            ),
        )
        connection.commit()


def load_detection_history():
    initialize_history_database()
    with closing(open_history_connection()) as connection:
        return connection.execute(
            """
            SELECT image_filename, prediction, confidence, is_low_confidence, detected_at
            FROM detection_history
            ORDER BY id DESC
            """
        ).fetchall()


def store_uploaded_image(filename, image_bytes, content_type):
    if IS_VERCEL:
        from vercel.blob import sync as blob

        uploaded = blob.put_blob(
            f"tomato-leaves/{filename}",
            image_bytes,
            access="public",
            content_type=content_type or "image/jpeg",
        )
        return uploaded.url

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    with open(filepath, "wb") as saved_image:
        saved_image.write(image_bytes)
    return filename


def image_url_for_reference(image_reference):
    if IS_VERCEL:
        return image_reference
    return url_for("static", filename=f"uploads/{image_reference}")

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
    model_info = json.load(file)

class_names = model_info["class_names"]
input_height, input_width = model_info["input_shape"][:2]
model = tf.keras.models.load_model(MODEL_PATH)


def predict_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((input_width, input_height))

    image_array = np.asarray(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)
    image_array = preprocess_input(image_array)

    predictions = model.predict(image_array, verbose=0)[0]
    top_index = int(np.argmax(predictions))

    return class_names[top_index], float(predictions[top_index] * 100)


@app.errorhandler(RequestEntityTooLarge)
def handle_upload_too_large(_error):
    return "Ukuran gambar terlalu besar. Batas maksimum unggahan adalah 4 MB.", 413


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/detect", methods=["GET", "POST"])
def detect():

    if request.method == "POST":

        file = request.files.get("file")

        if not file or file.filename == "":
            return "Silakan pilih gambar terlebih dahulu."

        allowed_extensions = {"jpg", "jpeg", "png"}
        extension = file.filename.rsplit(".", 1)[-1].lower()

        if extension not in allowed_extensions:
            return "Format gambar harus JPG, JPEG, atau PNG."

        filename = secure_filename(file.filename)
        filename = f"{uuid.uuid4().hex}_{filename}"
        image_bytes = file.read()
        if not image_bytes:
            return "File gambar kosong."

        prediction = predict_image(image_bytes)
        is_low_confidence = prediction[1] < MIN_TOMATO_CONFIDENCE * 100
        image_reference = store_uploaded_image(
            filename, image_bytes, file.mimetype
        )
        save_detection_history(image_reference, prediction, is_low_confidence)

        return render_template(
            "detect.html",
            image_url=image_url_for_reference(image_reference),
            prediction=prediction,
            is_low_confidence=is_low_confidence
        )

    return render_template(
        "detect.html",
        max_upload_mb=MAX_VERCEL_UPLOAD_BYTES // (1024 * 1024) if IS_VERCEL else None
    )


@app.route("/history")
def detection_history():
    records = []
    for row in load_detection_history():
        record = dict(row)
        record["image_url"] = image_url_for_reference(record["image_filename"])
        records.append(record)
    return render_template("history.html", records=records)


@app.route("/diseases")
def disease_information():
    return render_template("diseases.html")


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=True)

