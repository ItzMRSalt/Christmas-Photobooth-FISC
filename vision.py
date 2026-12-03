import cv2
import mediapipe as mp
import numpy as np
import random
import time
from collections import OrderedDict
from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE = Path(__file__).resolve().parent
GESTURE_CONFIDENCE = 0.65
OPEN_PALM_CONFIDENCE = 0.55
GESTURE_HOLD_TIME = 0.5
GESTURE_COOLDOWN = 1.5

PHOTO_FILTERS = [
    'Original',
    'Christmas Warm',
    'Frozen',
    'Black & White',
    'Vintage',
    'Christmas Pop'
]

# width relative to face, horizontal center, vertical anchor, image anchor
PLACEMENT = {
    'santa_hat': (1.45, .57, .16, .88),
    'santa_beard': (1.10, .50, .65, .16),
    'reindeer_antlers': (1.65, .50, .20, .90),
    'reindeer_nose': (.24, .50, .57, .50),
    'elf_hat': (1.45, .55, .16, .90),
    'christmas_glasses': (1.12, .50, .40, .68),
}
CHARACTERS = {
    'Santa': ('santa_hat', 'santa_beard'),
    'Rudolph': ('reindeer_antlers', 'reindeer_nose'),
    'Elf': ('elf_hat',),
    'Christmas Party': ('christmas_glasses',),
    'Funny Santa': ('santa_hat', 'christmas_glasses'),
}
ACTIONS = {
    'Thumb_Up': 'Aceptar foto',
    'Thumb_Down': 'Repetir foto',
    'Victory': 'Capturar foto',
    'Pointing_Up': 'Cambiar marco',
    'Closed_Fist': 'Mezclar accesorios',
    'Open_Palm': 'Regresar al menu',
    'ILoveYou': 'Finalizar sesion',
    'OK': 'Cambiar filtro fotografico'
}

def overlay(frame, image, x, y, width, height, cache=None, name=None):
    key = (name, width, height)
    if cache is not None and key in cache:
        image = cache[key]
        cache.move_to_end(key)
    else:
        image = cv2.resize(image, (max(1,width), max(1,height)))
        if cache is not None:
            cache[key] = image
            while len(cache) > 48 or sum(v.nbytes for v in cache.values()) > 24*1024*1024:
                cache.popitem(last=False)
    h,w = frame.shape[:2]
    x1,y1,x2,y2 = max(0,x),max(0,y),min(w,x+width),min(h,y+height)
    if x1 >= x2 or y1 >= y2:
        return
    patch = image[y1-y:y2-y,x1-x:x2-x]
    alpha = patch[:,:,3:4].astype(np.float32)/255
    roi = frame[y1:y2,x1:x2]
    roi[:] = (patch[:,:,:3]*alpha+roi*(1-alpha)).astype(np.uint8)

def is_ok_gesture(landmarks):
    points = np.array(
        [[p.x, p.y, p.z] for p in landmarks],
        dtype=np.float32
    )

    def distance(a, b):
        return np.linalg.norm(points[a] - points[b])

    palm_size = distance(0, 9)

    if palm_size < 0.0001:
        return False

    # Pulgar e indice unidos
    touching = distance(4, 8) / palm_size < 0.28

    # Indice doblado
    index_bent = distance(8, 0) < distance(6, 0) * 1.15

    # Dedos medio, anular y menique extendidos
    extended = all(
        distance(tip, 0) > distance(pip, 0) * 1.15
        for tip, pip in [(12, 10), (16, 14), (20, 18)]
    )

    return touching and index_bent and extended

def apply_photo_filter(frame, filter_id):

    # Original
    if filter_id == 0:
        return frame

    # Christmas Warm
    if filter_id == 1:
        return cv2.transform(
            frame,
            np.array([
                [0.90, 0, 0],
                [0, 1.04, 0],
                [0, 0, 1.12]
            ], dtype=np.float32)
        )

    # Frozen
    if filter_id == 2:
        return cv2.transform(
            frame,
            np.array([
                [1.15, 0, 0],
                [0, 1.02, 0],
                [0, 0, 0.88]
            ], dtype=np.float32)
        )

    # Black & White
    if filter_id == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # Vintage - Sepia
    if filter_id == 4:
        matrix = np.array([
            [0.131, 0.534, 0.272],
            [0.168, 0.686, 0.349],
            [0.189, 0.769, 0.393]
        ], dtype=np.float32)

        return cv2.transform(frame, matrix)

    # Christmas Pop
    if filter_id == 5:
        hsv = cv2.cvtColor(
            frame, cv2.COLOR_BGR2HSV
        ).astype(np.float32)

        hsv[:, :, 1] *= 1.40
        hsv[:, :, 2] *= 1.08

        hsv = np.clip(hsv, 0, 255).astype(np.uint8)

        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    return frame


class VisionEngine:
    def __init__(self):
        self.cascade = cv2.CascadeClassifier(str(BASE/'models/haarcascade_frontalface_default.xml'))
        if self.cascade.empty():
            raise RuntimeError('No se pudo cargar Haar Cascade')
        self.face_detector = None
        model = BASE / 'models' / 'blaze_face_full_range.tflite'
        if model.is_file():
            try:
                self.face_detector = vision.FaceDetector.create_from_options(
                    vision.FaceDetectorOptions(
                        base_options=python.BaseOptions(model_asset_path=str(model)),
                        running_mode=vision.RunningMode.VIDEO,
                        min_detection_confidence=0.45,
                        min_suppression_threshold=0.3))
            except Exception as exc:
                print('Face Detector no disponible:', type(exc).__name__)
        print('Detector facial:', 'MediaPipe' if self.face_detector else 'Haar Cascade')
        self.filters = {}
        for name in PLACEMENT:
            image = cv2.imread(str(BASE/'static/filters'/f'{name}.png'),cv2.IMREAD_UNCHANGED)
            if image is None or image.ndim != 3 or image.shape[2] != 4:
                raise RuntimeError(f'PNG RGBA faltante o invalido: {name}')
            self.filters[name] = image
        self.recognizer = vision.GestureRecognizer.create_from_options(vision.GestureRecognizerOptions(
            base_options=python.BaseOptions(model_asset_path=str(BASE/'models/gesture_recognizer.task')),
            running_mode=vision.RunningMode.VIDEO,num_hands=1))
        self.tracks = {}
        self.next_id = 0
        self.timestamp = -1
        self.candidate = 'None'
        self.candidate_since = 0
        self.fired = False
        self.last_action = -float('inf')
        self.photo_filter_id = 0
        self.wait_for_release = False
        self.overlay_cache = OrderedDict()
        self.visible_tracks = []
        self.last_face_scan = -float("inf")
        self.last_hand_scan = -float("inf")
        self.hand_result = None

    def reset_session(self):
        self.photo_filter_id = 0
        self.tracks.clear()
        self.visible_tracks = []
        self.last_face_scan = -float("inf")
        self.last_hand_scan = -float("inf")
        self.hand_result = None
        self.candidate = 'None'
        self.fired = False
        self.last_action = time.monotonic()
        self.wait_for_release = True

    def close(self):
        self.recognizer.close()
        if self.face_detector is not None:
            self.face_detector.close()

    def detect_faces(self, frame, mp_image):
        h, w = frame.shape[:2]
        if self.face_detector is not None:
            try:
                result = self.face_detector.detect_for_video(mp_image, self.timestamp)
                faces = []
                for detection in result.detections:
                    b = detection.bounding_box
                    x, y = max(0, b.origin_x), max(0, b.origin_y)
                    right = min(w, b.origin_x + b.width)
                    bottom = min(h, b.origin_y + b.height)
                    if right > x and bottom > y:
                        faces.append((x, y, right-x, bottom-y))
                return faces
            except Exception as exc:
                print('Face Detector fallo; usando Haar:', type(exc).__name__)
                self.face_detector.close()
                self.face_detector = None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        return self.cascade.detectMultiScale(gray, scaleFactor=1.08,
                                             minNeighbors=4, minSize=(26,26))

    def update_tracks(self, faces, now):
        self.tracks = {k:v for k,v in self.tracks.items() if now-v['seen'] < 1.0}
        pairs = []
        for i, face in enumerate(faces):
            x,y,w,h = face
            for k,t in self.tracks.items():
                a,b,c,d = t['box']
                distance = np.hypot(x+w/2-a-c/2,y+h/2-b-d/2)
                if distance < max(w,c)*.85:
                    pairs.append((distance,i,k))
        assigned, used = {},set()
        for _,i,k in sorted(pairs):
            if i not in assigned and k not in used:
                assigned[i]=k; used.add(k)
        visible=[]
        for i,face in enumerate(faces):
            if i not in assigned:
                k=self.next_id; self.next_id+=1
                self.tracks[k]={'box':face,'seen':now,'character':random.choice(list(CHARACTERS))}
            else:
                k=assigned[i]; t=self.tracks[k]
                t['box']=tuple(round(.55*a+.45*b) for a,b in zip(t['box'],face)); t['seen']=now
            visible.append(self.tracks[k])
        return visible

    def process(self, frame, allow_effects=True):
        now=time.monotonic()
        face_due = now-self.last_face_scan >= 0.075
        hand_due = now-self.last_hand_scan >= 0.045 or self.hand_result is None
        if face_due or hand_due:
            h,w=frame.shape[:2]
            scale=min(1.0, 960/w)
            small=cv2.resize(frame,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA) if scale<1 else frame
            sh,sw=small.shape[:2]
            rgb=cv2.cvtColor(small,cv2.COLOR_BGR2RGB)
            self.timestamp=max(self.timestamp+1,time.monotonic_ns()//1_000_000)
            mp_image=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
            if face_due:
                faces=self.detect_faces(small,mp_image)
                faces=[(round(x*w/sw),round(y*h/sh),round(bw*w/sw),round(bh*h/sh)) for x,y,bw,bh in faces]
                self.visible_tracks=self.update_tracks(faces,now)
                self.last_face_scan=now
            if hand_due:
                self.hand_result=self.recognizer.recognize_for_video(mp_image,self.timestamp)
                self.last_hand_scan=now
        tracks=self.visible_tracks
        result=self.hand_result
        gesture = 'None'
        confidence = 0.0
        event = None

        if result.hand_landmarks and is_ok_gesture(
            result.hand_landmarks[0]
        ):
            gesture = 'OK'
            confidence = 0.0

        elif result.gestures and result.gestures[0]:
            category = result.gestures[0][0]
            confidence = category.score

            threshold = (
                OPEN_PALM_CONFIDENCE
                if category.category_name == 'Open_Palm'
                else GESTURE_CONFIDENCE
            )

            if confidence >= threshold:
                gesture = category.category_name
        if self.wait_for_release:
            if not result.hand_landmarks:
                self.wait_for_release = False
            else:
                gesture = 'None'
        if gesture!=self.candidate:
            self.candidate=gesture; self.candidate_since=now; self.fired=False
        if hand_due and gesture in ACTIONS and not self.fired and now-self.candidate_since>=GESTURE_HOLD_TIME and now-self.last_action>=GESTURE_COOLDOWN:
            event=gesture; self.fired=True; self.last_action=now
            if event == 'Closed_Fist' and allow_effects:
                for t in tracks:
                    t['character'] = random.choice(
                        [c for c in CHARACTERS
                         if c != t['character']]
                    )

            elif event == 'OK' and allow_effects:
                self.photo_filter_id = (
                    self.photo_filter_id + 1
                ) % len(PHOTO_FILTERS)
        frame = apply_photo_filter(
            frame, self.photo_filter_id
        )
        for t in tracks:
            x,y,w,h=t['box']
            for name in CHARACTERS[t['character']]:
                scale,cx,cy,anchor=PLACEMENT[name]; image=self.filters[name]
                width=max(1,round(w*scale)); height=max(1,round(width*image.shape[0]/image.shape[1]))
                overlay(frame,image,round(x+w*cx-width/2),round(y+h*cy-height*anchor),width,height,self.overlay_cache,name)
        return frame, {
            'gesture': gesture,
            'confidence': confidence,
            'faces': len(tracks),
            'event': event,
            'photo_filter': PHOTO_FILTERS[
                self.photo_filter_id
            ]
        }

if __name__=='__main__':
    engine=VisionEngine()
    cap=cv2.VideoCapture(0,cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release(); cap=cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
    action='Esperando gesto'
    fps=0.0
    previous=time.monotonic()
    try:
        if not cap.isOpened(): raise RuntimeError('No se pudo abrir la camara')
        while True:
            ok,frame=cap.read()
            if not ok: break
            frame,info=engine.process(cv2.flip(frame,1))
            current=time.monotonic()
            fps=0.9*fps+0.1/max(current-previous,0.0001)
            previous=current
            if info['event']:
                action=ACTIONS[info['event']]; print(action)
            cv2.putText(frame,f"{info['gesture']} {info['confidence']:.0%} | Faces: {info['faces']} | FPS: {fps:.1f}",(15,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,0),2)
            cv2.putText(frame,action,(15,60),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,0),2)
            cv2.putText(
                frame,
                f"Filtro: {info['photo_filter']}",
                (15, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                .65,
                (0, 255, 0),
                2
            )
            cv2.imshow('Christmas Photobooth',frame)
            if cv2.waitKey(1)&255==ord('q'): break
    finally:
        cap.release(); engine.close(); cv2.destroyAllWindows()
