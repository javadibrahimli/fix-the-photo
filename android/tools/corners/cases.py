"""Generate perspective targets. Truth is the unfolded sheet."""
import cv2 as cv
import numpy as np
from pathlib import Path
import json, sys

out = Path(sys.argv[1]).resolve()
out.mkdir(exist_ok=True, parents=True)
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv)>2 else 381)
truth = {}
y,x = np.indices((640,800))
for kind in 'control white darker folded creased dim clutter combined empty'.split():
    for i in range(12):
        q = np.array([[176,67],[592,55],[631,557],[190,586]]) + rng.integers(-48,49,(4,2))
        dark = kind in ('dim','combined')
        bg,fg = dict(control=(80,218), darker=(240,231), dim=(31,48),
                     combined=(45,54)).get(kind,(228,234+i%6))
        a = np.full(x.shape, bg, np.float32)
        if kind in ('combined','clutter','empty'):
            cv.circle(a,(115,145),67,90,-1)
            cv.rectangle(a,(687,170),(797,494),112,-1)
        if kind != 'empty':
            p = q.copy()
            if kind in ('folded','combined'):
                p = np.roll(q,i%4,axis=0)
                p = np.vstack([p[0]*.77+p[1]*.23,p[1:],p[0]*.77+p[-1]*.23]).astype(int)
            mask = cv.fillPoly(np.zeros_like(a),[p],1)
            if i%2:
                a -= cv.GaussianBlur(np.roll(mask,5,0),(13,13),3)*9
            paper = np.full_like(a,fg)
            if kind in ('creased','combined'):
                for j in range(10):
                    d = x-400+rng.uniform(-2,2)*(y-310)+rng.uniform(-240,240)
                    paper += 10*np.exp(-(d/9)**2)-14*np.exp(-((d-8)/6)**2)
            for j in range(166,490,24):
                for k in range(266,522,37):
                    cv.line(paper,(k,j),(k+int(rng.integers(12,32)),j-1),18,2)
            a = np.where(mask,paper,a)
            if kind in ('clutter','combined'):
                cv.ellipse(a,(200,356),(94,49),24,0,360,22,-1)
        a += (x/800-.5)*16 - (15 if dark else 30)*np.exp(-((x+y-790)/145)**2)
        a += rng.normal(0,2 if dark else 1,a.shape)
        name = f'{kind}_{i:02}'
        cv.imwrite(str(out/(name+'.jpg')),a.clip(0,255).astype('uint8'),[cv.IMWRITE_JPEG_QUALITY,92])
        truth[name] = q.tolist() if kind!='empty' else []
(out/'truth.json').write_text(json.dumps(truth))
(out/'paths.txt').write_text(''.join(str(out/(n+'.jpg'))+'\n' for n in truth))
