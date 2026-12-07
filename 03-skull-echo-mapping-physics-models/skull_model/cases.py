import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import slice_name, val_ernie, TEST
VAL = [slice_name(z, a) for z, a in val_ernie()]
DIP = [slice_name(z, a) for z, a in [(160, 145), (160, 190), (172, 175), (172, 190)]]   # trainable ernie slices with diploe
THICK = [f"p{s}" for s in range(1150, 1156)]                                             # thick procedural skulls
TESTN = [slice_name(z, a) for z, a in TEST]
SEL = VAL + DIP + THICK
SETS = dict(val=VAL, dip=DIP, thick=THICK, sel=SEL, test=TESTN)
def get(s):
    return SETS[s] if s in SETS else s.split(",")
