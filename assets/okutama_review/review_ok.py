from PIL import Image,ImageDraw,ImageOps
from cohort_ok import P,read_tracks,image_path
import json,math
raw=P/'raw/TestSetFrames'
clips=json.loads((P/'clips.json').read_text())
for start in range(0,len(clips),5):
    sheet=Image.new('RGB',(900,min(5,len(clips)-start)*145),'white');draw=ImageDraw.Draw(sheet)
    for row,c in enumerate(clips[start:start+5]):
        video=c['video'];records=read_tracks(raw,video)
        for col,t in enumerate((c['a'],(c['a']+c['b'])//2,c['b'])):
            im=Image.open(image_path(raw,video,t)).convert('RGB');assert im.size==(1280,720)
            boxes=[records[t][i][1] for i in (c['i'],c['j'])]
            x=min(b[0] for b in boxes);y=min(b[1] for b in boxes);X=max(b[2] for b in boxes);Y=max(b[3] for b in boxes)
            pad=.38*max(Y-y,X-x);region=(max(0,math.floor(x-pad)),max(0,math.floor(y-pad)),min(1280,math.ceil(X+pad)),min(720,math.ceil(Y+pad)))
            scale=min(290/(region[2]-region[0]),118/(region[3]-region[1]))
            crop=im.crop(region);crop=crop.resize(tuple(round(sz*scale) for sz in crop.size),Image.Resampling.LANCZOS)
            d=ImageDraw.Draw(crop)
            for box,color in zip(boxes,('yellow','cyan')):
                d.rectangle([(round((box[0]-region[0])*scale),round((box[1]-region[1])*scale)),(round((box[2]-region[0])*scale),round((box[3]-region[1])*scale))],outline=color,width=1)
            xx,yy=300*col,row*145;sheet.paste(crop,(xx,yy));draw.text((xx,yy+118),f"{start+row:02} {video} {c['label']}  tracks {c['i']}/{c['j']}  f{t}",fill='black')
    sheet.save(P/f'visual-{start}.jpg',quality=95)
