from flask import Flask, Response, jsonify, render_template, request, send_from_directory
import cv2, threading, time, uuid, os, secrets, io, re
import qrcode
import json
import csv, zipfile, tempfile
from flask import send_file
from email_sender import send_photos
from flask import abort
from pathlib import Path
from vision import VisionEngine, PHOTO_FILTERS
from PIL import Image
from photostrip import make_strip
import numpy as np
app=Flask(__name__)
BASE=Path(__file__).resolve().parent
lock=threading.RLock()
state='menu'; photos=[]; pending=None; latest=None; deadline=0; frame_id=0; strip=None; error=''; jpeg=None
mural_consent=False
participant=None; mail_status=""; reset_at=0; token=secrets.token_urlsafe(24)
photo_filter=PHOTO_FILTERS[0]; gesture="None"; session_version=0
BASE_URL=os.getenv("BASE_URL","http://192.168.4.22:5000").rstrip("/")

IDLE_TIMEOUT = 60
last_activity = time.monotonic()

STATS_FILE=BASE/'statistics.json'
KEYS=('registered','accepted','completed','cancelled','abandoned','sent','failed')
stats=dict.fromkeys(KEYS,0)
stats_error=''
camera_active=False
try:
    if STATS_FILE.exists():
        data=json.loads(STATS_FILE.read_text(encoding='utf-8'))
        stats.update({k:max(0,int(data.get(k,0))) for k in KEYS})
except Exception as exc:
    stats_error='No se pudieron cargar las estadisticas: '+str(exc)

def bump(key):
    global stats_error
    stats[key]+=1
    try:
        tmp=STATS_FILE.with_suffix('.tmp')
        tmp.write_text(json.dumps(stats,indent=2),encoding='utf-8')
        tmp.replace(STATS_FILE)
        stats_error=''
    except OSError as exc:
        stats_error=str(exc)

def reset():
    global state,photos,pending,strip,participant,mail_status,token,reset_at,frame_id,photo_filter,session_version,jpeg,latest,gesture
    global last_activity, error, mural_consent
    mural_consent=False
    last_activity=time.monotonic(); error=""
    jpeg=None; latest=None; gesture="None"
    frame_id=0; photo_filter=PHOTO_FILTERS[0]; session_version+=1
    state="menu"; photos=[]; pending=None; strip=None; participant=None; mail_status=""; token=secrets.token_urlsafe(24); reset_at=0

def deliver(person,folder):
    global mail_status,reset_at
    try:
        send_photos(person[0],person[1],folder); result="Correo enviado correctamente"
    except Exception as exc:
        print("Error SMTP:",type(exc).__name__); result="No se pudo enviar. Guarda el photostrip o avisa al encargado."
    with lock:
        bump("sent" if result.startswith("Correo enviado") else "failed")
        mail_status=result; reset_at=time.monotonic()+15 if result.startswith("Correo enviado") else 0

colors = [(35,35,185), (65,115,20), (170,95,25)]

FRAME_DIR = BASE / 'static' / 'frames'
FRAME_DIR.mkdir(parents=True, exist_ok=True)

custom_frames = []
frame_cache = {}

for path in sorted(FRAME_DIR.glob('*.png')):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if image is not None and image.ndim == 3 and image.shape[2] == 4:
        custom_frames.append(image)
        print(f'Marco cargado: {path.name}')
    else:
        print(f'Marco invalido: {path.name}')

TOTAL_FRAMES = len(colors) + len(custom_frames)

def decorate(img):
    img = img.copy()
    h, w = img.shape[:2]

    # Marcos originales
    if frame_id < len(colors):
        c = colors[frame_id]

        cv2.rectangle(img, (0, 0), (w-1, h-1), c, 24)

        for x in range(25, w-15, 45):
            cv2.circle(img, (x, 12), 5, (235,235,235), -1)
            cv2.circle(img, (x, h-13), 5, (235,235,235), -1)

        return img

    # Marcos PNG transparentes
    index = frame_id - len(colors)
    key = (index, w, h)

    if key not in frame_cache:
        resized = cv2.resize(
            custom_frames[index],
            (w, h),
            interpolation=cv2.INTER_AREA
        )

        alpha = resized[:, :, 3:4].astype(np.float32) / 255.0
        foreground = resized[:, :, :3].astype(np.float32) * alpha

        frame_cache[key] = (foreground, 1.0 - alpha)

    foreground, background_alpha = frame_cache[key]

    img = (
        foreground + img.astype(np.float32) * background_alpha
    ).astype(np.uint8)

    return img

def finish():
    global state,strip,mail_status
    if not photos:return
    folder=BASE/'photos'/uuid.uuid4().hex; folder.mkdir(parents=True)
    images=[]
    for i,p in enumerate(photos):
        im=Image.fromarray(cv2.cvtColor(p,cv2.COLOR_BGR2RGB))
        im.save(folder/f'photo_{i+1}.jpg',quality=94)
        images.append(im)
    make_strip(images,folder/'strip.jpg')
    if mural_consent:
        (folder/'mural.ok').touch()
    strip=f'{folder.name}/strip.jpg'; state='done'; bump('completed')
    if participant:
        mail_status='Enviando correo...'; threading.Thread(target=deliver,args=(participant,folder),daemon=True).start()

def action(a):
    global state,photos,pending,deadline,frame_id,strip,last_activity
    valid = (state=="live" and (a in ("Victory","Pointing_Up","Closed_Fist","OK","Open_Palm") or (a=="ILoveYou" and photos))) or (state=="review" and a in ("Thumb_Up","Thumb_Down","Open_Palm"))
    if valid: last_activity=time.monotonic()
    if state=='done' and mail_status=='Enviando correo...': return
    if a=='start' and state in ('menu','done'):
        reset()
        photos=[]; pending=None; strip=None; state='live'
    elif a=='Open_Palm' and state in ('live','review','done'):
        if state in ('live','review'): bump('cancelled')
        reset()
    elif state=='live':
        if a=='Victory': deadline=time.monotonic()+3; state='countdown'
        elif a=='Pointing_Up': frame_id=(frame_id+1)%TOTAL_FRAMES
        elif a=='ILoveYou': finish()
    elif state=='review':
        if a=='Thumb_Down': pending=None; state='live'
        elif a=='Thumb_Up' and pending is not None:
            photos.append(pending); pending=None; bump("accepted")
            if len(photos)==3: finish()
            else: state='live'

ACTIVE_STATES = ('live', 'countdown', 'review')

def worker():
    global latest,jpeg,state,pending,error,photo_filter,gesture,last_activity,camera_active
    cap=None; engine=None; seen_version=-1
    try:
        engine=VisionEngine()
        while True:
            with lock:
                if state in ('live','review') and time.monotonic()-last_activity>=IDLE_TIMEOUT:
                    print('Sesion cerrada por inactividad'); bump('abandoned')
                    reset()
                if state=='done' and reset_at and time.monotonic()>=reset_at:
                    reset()
                version=session_version
                current=state
                if current not in ACTIVE_STATES:
                    latest=None; jpeg=None; gesture='None'
            if current not in ACTIVE_STATES:
                if cap is not None:
                    cap.release(); cap=None
                    camera_active=False
                    print('Camara liberada: esperando registro')
                time.sleep(.1)
                continue
            if cap is None:
                cap=cv2.VideoCapture(0,cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap.release(); cap=cv2.VideoCapture(0)
                if not cap.isOpened():
                    cap.release(); cap=None
                    with lock: error='No se pudo abrir la camara. Reintentando...'
                    time.sleep(1)
                    continue
                cap.set(3,1280); cap.set(4,720)
                camera_active=True
                print('Camara activada')
            if seen_version!=version:
                engine.reset_session(); seen_version=version
            ok,img=cap.read()
            if not ok:
                cap.release(); cap=None
                camera_active=False
                with lock: error='No se pudo leer la camara. Reintentando...'; jpeg=None
                time.sleep(.5)
                continue
            img,info=engine.process(cv2.flip(img,1), allow_effects=current=='live')
            with lock:
                if version!=session_version or state not in ACTIVE_STATES: continue
                error=''
                photo_filter=info['photo_filter']; gesture=info['gesture']
                latest=decorate(img)
                if state==current and state in ('live','review') and info['event']:
                    action(info['event'])
                if state not in ACTIVE_STATES:
                    latest=None; jpeg=None; gesture='None'
                    continue
                if state=='countdown' and time.monotonic()>=deadline:
                    pending=latest.copy(); state='review'; last_activity=time.monotonic()
                display=pending if state=='review' else latest
                ok,buf=cv2.imencode('.jpg',display)
                if ok: jpeg=buf.tobytes()
    except Exception as e:
        with lock: error=str(e)
    finally:
        if cap is not None: cap.release()
        camera_active=False
        if engine is not None: engine.close()

@app.route('/')
def home():
    if request.remote_addr not in ('127.0.0.1','::1'): return render_template('register.html',token=token)
    return render_template('booth.html')
@app.route('/qr')
def qr():
    with lock: url=BASE_URL+'/register?t='+token
    b=io.BytesIO(); qrcode.make(url).save(b,format='PNG'); return Response(b.getvalue(),mimetype='image/png',headers={'Cache-Control':'no-store'})
@app.route('/register',methods=['GET','POST'])
def register():
    with lock:
        if request.method=='GET': return render_template('register.html',token=request.args.get('t',''))
        global participant,state,mural_consent
        if state!='menu' or request.form.get('token')!=token: return render_template('register.html',message='Sesion ocupada o QR vencido. Escanea el QR actual.'),409
        name=request.form.get('name','').strip(); email=request.form.get('email','').strip()
        if not name or len(name)>100 or len(email)>254 or not re.fullmatch(r'[^\s@]+@[^\s@]+\.[^\s@]+',email) or request.form.get('consent')!='yes': return render_template('register.html',token=token,error='Revisa los datos y acepta el consentimiento.'),400
        action('start'); participant=(name,email); mural_consent=request.form.get("mural_consent")=="yes"; bump("registered"); return render_template('register.html',message='Registro completado. Mira la pantalla del Photobooth.')
@app.before_request
def protect_booth():
    if request.endpoint in ('video','status','command','preview','saved','qr','admin','admin_stats','mural','mural_list','mural_photo','manage_mural','manage_preview','reset_stats','export_stats','backup_photos') and request.remote_addr not in ('127.0.0.1','::1'): abort(403)

@app.route('/admin')
def admin():
    return render_template('admin.html')

@app.route('/admin/stats')
def admin_stats():
    with lock:
        response=jsonify(stats=stats.copy(),state=state,camera_active=camera_active,error=error,stats_error=stats_error,mail_status=mail_status)
        response.headers['Cache-Control']='no-store'
        return response

@app.route('/admin/stats/reset',methods=['POST'])
def reset_stats():
    global stats_error
    if not request.is_json: abort(415)
    if request.get_json(silent=True) != {'confirm': True}: abort(400)
    with lock:
        if state != 'menu': abort(409)
        new=dict.fromkeys(KEYS,0)
        try:
            tmp=STATS_FILE.with_suffix('.tmp')
            tmp.write_text(json.dumps(new,indent=2),encoding='utf-8')
            tmp.replace(STATS_FILE)
        except OSError:
            abort(500)
        stats.update(new); stats_error=''
        return jsonify(ok=True)

@app.route('/admin/stats/export')
def export_stats():
    out=io.StringIO(newline='')
    writer=csv.writer(out,delimiter=';')
    writer.writerow(['Indicador','Total'])
    with lock:
        writer.writerows((k,stats[k]) for k in KEYS)
    return send_file(io.BytesIO(out.getvalue().encode('utf-8-sig')),mimetype='text/csv',as_attachment=True,download_name='estadisticas_fisc.csv',max_age=0)

@app.route('/admin/backup')
def backup_photos():
    archive=tempfile.TemporaryFile(mode='w+b')
    try:
        with lock:
            if state != 'menu': abort(409)
            with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED) as z:
                z.writestr('statistics.json',json.dumps(stats,indent=2))
                root=BASE/'photos'
                if root.exists():
                    for folder in root.iterdir():
                        if folder.is_symlink() or not folder.is_dir() or not re.fullmatch(r'[0-9a-f]{32}',folder.name): continue
                        for f in folder.iterdir():
                            if not f.is_symlink() and f.is_file() and re.fullmatch(r'(photo_[1-3]\.jpg|strip\.jpg|mural\.(ok|hidden))',f.name):
                                z.write(f,f.relative_to(BASE).as_posix())
        archive.seek(0)
        response=send_file(archive,mimetype='application/zip',as_attachment=True,download_name='respaldo_fisc.zip',max_age=0)
        return response
    except BaseException:
        archive.close()
        raise

@app.route('/admin/mural',methods=['GET','POST'])
def manage_mural():
    with lock:
        root=BASE/'photos'
        def entries():
            return [f for f in root.iterdir() if f.is_dir() and not f.is_symlink() and re.fullmatch(r'[0-9a-f]{32}',f.name) and (f/'strip.jpg').is_file() and ((f/'mural.ok').is_file() or (f/'mural.hidden').is_file())] if root.exists() else []
        if request.method=='POST':
            if not request.is_json: abort(415)
            data=request.get_json(); op=data.get('op'); sid=data.get('id')
            if op=='clear':
                for f in entries():
                    if (f/'mural.ok').exists(): (f/'mural.ok').replace(f/'mural.hidden')
            elif op=='restore_all':
                for f in entries():
                    if (f/'mural.hidden').is_file(): (f/'mural.hidden').replace(f/'mural.ok')
            else:
                f=next((f for f in entries() if f.name==sid),None)
                if f is None: abort(404)
                if op=='hide' and (f/'mural.ok').exists(): (f/'mural.ok').replace(f/'mural.hidden')
                elif op=='restore' and (f/'mural.hidden').exists(): (f/'mural.hidden').replace(f/'mural.ok')
                elif op=='delete':
                    if state=='done' and strip and strip.split('/')[0]==sid and mail_status=='Enviando correo...': abort(409)
                    import shutil
                    shutil.rmtree(f)
                else: abort(400)
        return jsonify(items=[dict(id=f.name,visible=(f/'mural.ok').exists()) for f in sorted(entries(),key=lambda f:f.stat().st_mtime,reverse=True)]),200,{'Cache-Control':'no-store'}

@app.route('/admin/mural/preview/<sid>')
def manage_preview(sid):
    if not re.fullmatch(r'[0-9a-f]{32}',sid): abort(404)
    f=BASE/'photos'/sid
    if not ((f/'mural.ok').is_file() or (f/'mural.hidden').is_file()): abort(404)
    return send_from_directory(f,'strip.jpg',max_age=0)

@app.route('/mural')
def mural():
    return render_template('mural.html')

@app.route('/mural/list')
def mural_list():
    folders=sorted((BASE/'photos').glob('*/mural.ok'),key=lambda p:p.stat().st_mtime,reverse=True)
    items=[]
    for marker in folders:
        if not re.fullmatch(r'[0-9a-f]{32}',marker.parent.name): continue
        if (marker.parent/'strip.jpg').is_file():
            items.append('/mural/photo/'+marker.parent.name+'/strip.jpg')
        if len(items)>=60: break
    return jsonify(items=items[:60]),200,{'Cache-Control':'no-store'}

@app.route('/mural/photo/<session>/<name>')
def mural_photo(session,name):
    if not re.fullmatch(r'[0-9a-f]{32}',session) or name != 'strip.jpg': abort(404)
    folder=BASE/'photos'/session
    if not (folder/'mural.ok').is_file(): abort(404)
    return send_from_directory(folder,name,max_age=0)

@app.route('/video')
def video():
    def stream():
        while True:
            with lock:
                if state not in ACTIVE_STATES: return
                data=jpeg
            if data: yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'+data+b'\r\n'
            time.sleep(.05)
    return Response(stream(),mimetype='multipart/x-mixed-replace; boundary=frame')
@app.route('/status')
def status():
    with lock: return jsonify(state=state,count=len(photos),remaining=max(0,int(np.ceil(deadline-time.monotonic()))) if state=='countdown' else 0,strip=strip,error=error,mail_status=mail_status,qr_token=token,frame_number=frame_id+1,total_frames=TOTAL_FRAMES,photo_filter=photo_filter,gesture=gesture,idle_remaining=max(0,int(np.ceil(IDLE_TIMEOUT-(time.monotonic()-last_activity)))) if state in ("live","review") else None)
@app.route('/action',methods=['POST'])
def command():
    with lock:
        a=(request.get_json(silent=True) or {}).get('action')
        if a not in ('OK','Closed_Fist'): action(a)
    return jsonify(ok=True)
@app.route('/preview/<int:i>')
def preview(i):
    with lock:
        if i>=len(photos): return '',404
        ok,b=cv2.imencode('.jpg',photos[i]); return Response(b.tobytes(),mimetype='image/jpeg') if ok else ('',500)
@app.route('/photos/<path:name>')
def saved(name): return send_from_directory(BASE/'photos',name)
if __name__=='__main__':
    threading.Thread(target=worker,daemon=True).start(); app.run(host='0.0.0.0',port=int(os.getenv('APP_PORT','5000')),threaded=True,use_reloader=False)
