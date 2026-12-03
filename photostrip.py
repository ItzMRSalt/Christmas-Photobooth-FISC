from PIL import Image, ImageDraw, ImageFont, ImageOps
from pathlib import Path

def font(size, bold=False):
    for name in (('arialbd.ttf','DejaVuSans-Bold.ttf') if bold else ('arial.ttf','DejaVuSans.ttf')):
        try: return ImageFont.truetype(name,size)
        except OSError: pass
    return ImageFont.load_default(size=size)

def make_strip(images, destination):
    w=900; h=230+len(images)*465+125
    canvas=Image.new('RGB',(w,h),'#fff4df'); d=ImageDraw.Draw(canvas)
    green='#174b36'; red='#a82b35'; gold='#b99449'
    d.rounded_rectangle((12,12,w-13,h-13),radius=30,outline=green,width=12)
    d.rounded_rectangle((29,29,w-30,h-30),radius=22,outline=gold,width=3)
    def center(y,text,size,color,bold=False):
        d.text((w//2,y),text,font=font(size,bold),fill=color,anchor='mt')
    def sprig(x,y,sign):
        for i in range(4):
            xx=x+sign*i*22; yy=y+i*8
            d.ellipse((xx-12,yy-24,xx+12,yy+12),fill=green)
        for dx,dy in [(0,0),(14,9),(-12,10)]:
            d.ellipse((x+dx-7,y+dy-7,x+dx+7,y+dy+7),fill=red)
    sprig(65,65,1); sprig(w-65,65,-1)
    center(55,'CHRISTMAS',32,red,True)
    center(100,'PHOTOBOOTH FISC',57,green,True)
    center(175,'RECUERDOS DE NAVIDAD',22,gold,True)
    for i,im in enumerate(images):
        y=230+i*465
        d.rounded_rectangle((53,y-5,w-53,y+435),radius=10,fill=green)
        fitted=ImageOps.contain(im.convert('RGB'),(780,420),Image.Resampling.LANCZOS)
        canvas.paste(fitted,((w-fitted.width)//2,y+5+(420-fitted.height)//2))
    center(h-105,'Por los Operadores',32,green,True)
    center(h-62,'¡Felices fiestas!',24,red)
    canvas.save(destination,quality=94,subsampling=0)
