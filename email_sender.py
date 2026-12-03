import os, ssl, smtplib
from html import escape
from email.message import EmailMessage
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / '.env')
def send_photos(name, recipient, folder):
    sender=os.environ['MAIL_SENDER']; password=os.environ['MAIL_PASSWORD'].replace(' ','')
    msg=EmailMessage(); msg['From']=sender; msg['To']=recipient; msg['Subject']='Christmas Photobooth FISC - Tus fotografías'
    msg.set_content(f'Hola {name},\n\nGracias por participar. Adjuntamos tus fotografias navidenas.\n\nFelices fiestas!')
    msg.add_alternative(f"""<!doctype html><html lang="es"><body style="margin:0;background:#f8eee0;font-family:Arial,sans-serif;color:#183d2d"><table role="presentation" width="100%" cellpadding="0" cellspacing="0"><tr><td align="center" style="padding:24px 12px"><table role="presentation" width="100%" style="max-width:580px;background:#fffaf0;border:1px solid #d4b268;border-radius:12px" cellpadding="0" cellspacing="0"><tr><td style="background:#164b35;color:#fff4df;text-align:center;padding:28px 18px"><div style="color:#e4c989;font-size:14px;letter-spacing:2px">FELICES FIESTAS</div><h1 style="margin:12px 0">Christmas Photobooth FISC</h1><div>Por los Operadores</div></td></tr><tr><td style="padding:28px"><h2>¡Hola, {escape(name)}!</h2><p>Gracias por compartir este momento navideño con nosotros.</p><p>Adjuntamos tus fotografías y tu photostrip para que puedas guardar y compartir tus recuerdos.</p><p style="color:#8b2929;font-weight:bold">¡Felices fiestas!</p></td></tr><tr><td style="background:#f0e3cc;padding:18px;text-align:center;font-size:13px">Photobooth FISC · Por los Operadores</td></tr></table></td></tr></table></body></html>""", subtype='html')
    for p in sorted(Path(folder).glob('*.jpg')):
        msg.add_attachment(p.read_bytes(),maintype='image',subtype='jpeg',filename=p.name)
    with smtplib.SMTP('smtp.gmail.com',587,timeout=30) as smtp:
        smtp.starttls(context=ssl.create_default_context()); smtp.login(sender,password); smtp.send_message(msg)
