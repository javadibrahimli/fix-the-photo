"""Render the LaTeX subset in the catalogue offline. Needs matplotlib."""
from pathlib import Path
import matplotlib
matplotlib.rcParams["mathtext.fontset"]="stix"
from matplotlib.mathtext import math_to_image
from matplotlib.font_manager import FontProperties
from PIL import Image, ImageOps
import json
root=Path(__file__).resolve().parents[1]/'app/src/main/assets/education'
catalog = json.loads((root/'steps.json').read_text())
catalog["Handwriting"] = {"formula":r"P(k)=\frac{1}{8}\sum_{v=1}^{2}\sum_{r=0}^{3}p_{v,r}((k-r)\,\mathrm{mod}\,4)"}
for key,row in catalog.items():
    dest=root/(key+'.png')
    math_to_image('$'+row['formula']+'$',dest,prop=FontProperties(size=20),dpi=400,format='png')
    alpha=ImageOps.invert(Image.open(dest).convert('L'))
    image=Image.new('RGBA',alpha.size,'black')
    image.putalpha(alpha)
    ImageOps.expand(image, border=14, fill=(0,0,0,0)).save(dest)
