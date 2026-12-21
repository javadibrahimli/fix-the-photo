"""Original document fixtures. Run with the pinned main checkout on PYTHONPATH."""
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from bbl.preprocess.geometry import detect_page,rectify_rgb
from bbl.preprocess.orientation.fusion import estimate_rotation
out=Path(__file__).resolve().parents[1]/'app/src/androidTest/assets/fixtures'
def sheet(i):
    im=Image.new('RGB',(820,1100),(244,244,239))
    draw=ImageDraw.Draw(im)
    ink='#172846'
    accent=['#106666','#994224','#5744a1','#1955a0'][i]
    def text(x,y,txt,size=24,bold=False,color=ink):
        font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',size)
        draw.text((x,y),txt,font=font,fill=color)
    text(55,52,'FIELD NOTES     /     DATA SERIES                                       0'+str(i+1),22,True,accent)
    draw.line((55,98,765,98),ink,3)
    text(55,140,['Wind patterns','City gardens','Solar energy','Transit report'][i],65,True)
    text(55,235,'Quarterly measurements   /   Year 2026',28)
    data=[ [31,52,43,62,48,84,60,78], [80,66,51,47,34,36,52,63], [33,41,58,72,88,64,41,22], [43,65,41,54,77,38,62,75] ][i]
    for j in range(5): draw.line((55,340+j*70,765,340+j*70),'#c1c9cf',2)
    for j,v in enumerate(data):
        x=68+88*j
        draw.rounded_rectangle((x,620-2.8*v,x+61,620),5,fill=accent)
        text(x+14,578-2.8*v,str(v),26,True)
        text(x+15,638,'0'+str(j+1),24)
    text(55,730,'Reading the chart',36,True,accent)
    for j,line in enumerate(['Each column represents one station. The numbers above','the bars show the average for the observation period.','All eight sites were sampled at the same time of day.','Which station recorded the highest average value?']):
        text(55,801+j*43,line,27)
    draw.line((55,1007,765,1007),ink,2)
    text(55,1030,'IMAGE LAB      /      Teaching dataset      •      Synthetic values',20,True)
    return np.array(im)[:,:,::-1]
cases=[('perspective',[(373,63),(1044,207),(946,1112),(88,919)],0),
 ('texture',[(204,99),(961,69),(1022,1056),(175,1098)],0),
 ('turn',[(154,75),(982,105),(1056,1071),(101,1102)],2),
 ('screen',[(427,333),(788,357),(760,831),(395,801)],0)]
for i,(name,q,turn) in enumerate(cases):
    rng=np.random.default_rng(11)
    w=h=1200
    src=np.rot90(sheet(i),turn).copy()
    y,x=np.indices((h,w))
    bg=[74,217,98,19][i]+(x+y-1200)*[.016,.003,.025,.003][i]+rng.normal(0,[3,14,2,1][i],(h,w))
    img=np.clip(bg[:,:,None]+[[21,7,-7],[0,2,3],[5,-7,10],[10,5,1]][i],0,255).astype('uint8')
    q=np.float32(q)
    H=cv2.getPerspectiveTransform(np.float32([[0,0],[819,0],[819,1099],[0,1099]]),q)
    cv2.warpPerspective(src,H,(w,h),dst=img,borderMode=cv2.BORDER_TRANSPARENT)
    path=out/('sample_'+name+'.jpg')
    cv2.imwrite(str(path),img,[cv2.IMWRITE_JPEG_QUALITY,94])
    img=cv2.imread(str(path))
    page,_=detect_page(img)
    rect=rectify_rgb(img[:,:,::-1].copy())[:,:,::-1].copy()
    angle=estimate_rotation(rect,page['found'],paper=i!=3)
    print(name,page['found'],page.get('reason'),np.linalg.norm(np.array(page.get('corners') or q)-q,axis=1).round(1),angle,flush=True)
    assert page['found'] and np.max(np.linalg.norm(np.array(page['corners'])-q,axis=1))<10
    assert angle['confident'] and angle['clockwise']==turn*90
