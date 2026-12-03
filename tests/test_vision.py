
import cv2
import mediapipe as mp
import numpy as np
import random
import time

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==========================================
# CONFIGURACION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
FILTERS_DIR = BASE_DIR / "static" / "filters"

CAMERA_INDEX = 0
GESTURE_CONFIDENCE = 0.80
GESTURE_HOLD_TIME = 0.8

# ==========================================
# HAAR CASCADE
# ==========================================

face_cascade = cv2.CascadeClassifier(
    str(MODELS_DIR / "haarcascade_frontalface_default.xml")
)

if face_cascade.empty():
    raise RuntimeError("No se pudo cargar Haar Cascade")

# ==========================================
# MEDIAPIPE
# ==========================================

options = vision.GestureRecognizerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(
            MODELS_DIR / "gesture_recognizer.task"
        )
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
)

# ==========================================
# CARGAR FILTROS
# ==========================================

filters = {}

for name in ["glasses", "moustache"]:
    path = FILTERS_DIR / f"{name}.png"

    image = cv2.imread(
        str(path),
        cv2.IMREAD_UNCHANGED
    )

    if image is not None:
        filters[name] = image
        print(f"Filtro cargado: {name}")
    else:
        print(f"No se pudo cargar: {path}")

if not filters:
    raise RuntimeError("No hay filtros disponibles")

# ==========================================
# SUPERPOSICION PNG
# ==========================================

def overlay_png(frame, image, x, y, width, height):

    if width <= 0 or height <= 0:
        return frame

    image = cv2.resize(image, (width, height))

    fh, fw = frame.shape[:2]

    x1 = max(0, x)
    y1 = max(0, y)

    x2 = min(fw, x + width)
    y2 = min(fh, y + height)

    if x1 >= x2 or y1 >= y2:
        return frame

    image = image[
        y1 - y:y2 - y,
        x1 - x:x2 - x
    ]

    roi = frame[y1:y2, x1:x2]

    if image.ndim == 2:
        image = cv2.cvtColor(
            image, cv2.COLOR_GRAY2BGR
        )

    if image.shape[2] == 4:

        alpha = image[:, :, 3:4].astype(
            np.float32
        ) / 255.0

        foreground = image[:, :, :3]

        roi[:] = (
            foreground * alpha
            + roi * (1 - alpha)
        ).astype(np.uint8)

    else:
        roi[:] = image[:, :, :3]

    return frame


def apply_filter(frame, face, name):

    x, y, w, h = face

    image = filters[name]

    if name == "glasses":

        width = int(w * 1.05)
        height = int(
            width * image.shape[0] / image.shape[1]
        )

        px = x + (w - width) // 2
        py = y + int(h * 0.35) - height // 2

    else:

        width = int(w * 0.65)
        height = int(
            width * image.shape[0] / image.shape[1]
        )

        px = x + (w - width) // 2
        py = y + int(h * 0.72) - height // 2

    return overlay_png(
        frame, image, px, py, width, height
    )

# ==========================================
# ACCIONES DE LOS GESTOS
# ==========================================

actions = {
    "Thumb_Up": "Aceptar foto",
    "Thumb_Down": "Repetir foto",
    "Victory": "Capturar foto",
    "Pointing_Up": "Cambiar marco",
    "Closed_Fist": "Mezclar filtros",
    "Open_Palm": "Regresar al menu",
    "ILoveYou": "Finalizar sesion"
}

# ==========================================
# CAMARA
# ==========================================

cap = cv2.VideoCapture(
    CAMERA_INDEX,
    cv2.CAP_DSHOW
)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    cap.release()
    cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    raise RuntimeError("No se pudo abrir la camara")

# ==========================================
# VARIABLES
# ==========================================

assignments = []

last_gesture = None
gesture_start = 0
gesture_executed = False

last_action = "Esperando gesto"
last_timestamp = -1

# ==========================================
# BUCLE PRINCIPAL
# ==========================================

try:

    with vision.GestureRecognizer.create_from_options(
        options
    ) as recognizer:

        while True:

            success, frame = cap.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)

            # ----------------------------------
            # DETECTAR ROSTROS
            # ----------------------------------

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(60, 60)
            )

            faces = sorted(
                faces,
                key=lambda face: face[0]
            )

            while len(assignments) < len(faces):
                assignments.append(
                    random.choice(list(filters))
                )

            # ----------------------------------
            # DETECTAR GESTOS
            # ----------------------------------

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = max(
                last_timestamp + 1,
                time.monotonic_ns() // 1_000_000
            )

            last_timestamp = timestamp

            result = recognizer.recognize_for_video(
                mp_image,
                timestamp
            )

            gesture = "None"
            confidence = 0.0

            if result.gestures and result.gestures[0]:

                category = result.gestures[0][0]

                confidence = category.score

                if confidence >= GESTURE_CONFIDENCE:
                    gesture = category.category_name

            # ----------------------------------
            # CONFIRMACION DEL GESTO
            # ----------------------------------

            now = time.monotonic()

            if gesture != last_gesture:

                last_gesture = gesture
                gesture_start = now
                gesture_executed = False

            if (
                gesture in actions
                and not gesture_executed
                and now - gesture_start >= GESTURE_HOLD_TIME
            ):

                last_action = actions[gesture]

                print(f"Accion: {last_action}")

                if gesture == "Closed_Fist":

                    assignments = []

                    for _ in faces:
                        assignments.append(
                            random.choice(list(filters))
                        )

                gesture_executed = True

            # ----------------------------------
            # APLICAR FILTROS
            # ----------------------------------

            for i, face in enumerate(faces):

                frame = apply_filter(
                    frame,
                    face,
                    assignments[i]
                )

            # ----------------------------------
            # INFORMACION EN PANTALLA
            # ----------------------------------

            cv2.rectangle(
                frame,
                (0, 0),
                (frame.shape[1], 145),
                (20, 20, 20),
                -1
            )

            messages = [
                f"Gesture: {gesture}",
                f"Confidence: {confidence:.1%}",
                f"Faces: {len(faces)}",
                f"Action: {last_action}"
            ]

            for i, message in enumerate(messages):

                cv2.putText(
                    frame,
                    message,
                    (20, 30 + i * 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (100, 255, 150),
                    2
                )

            cv2.imshow(
                "Christmas Photobooth - Test",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:

    cap.release()
    cv2.destroyAllWindows()
