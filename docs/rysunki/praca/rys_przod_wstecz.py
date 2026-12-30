"""Rysunek do pracy (sekcja 3.1): przesuwanie pikseli w przód kontra wypełnianie wstecz.

Ta sama mapa prędkości w obu wariantach: przepływ DIS (OpenCV, bez uczenia) A -> B
+ velocity_from_flow z src/raft_geom.py.
  w przód: każdy piksel p obrazu A trafia do q = p - u(p) t_A(p) (zaokrąglone do piksela);
           miejsca, do których nic nie trafiło, to dziury (zaznaczone kolorem),
  wstecz:  backward_flow + warp, czyli geometria v1 opisana w pracy.
Uruchom z katalogu repo:  python docs/rysunki/praca/rys_przod_wstecz.py [nazwa_próbki]
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from model import warp  # noqa: E402
from raft_geom import backward_flow, readout_time, base_grid, velocity_from_flow  # noqa: E402

NAME = sys.argv[1] if len(sys.argv) > 1 else "x4k_val_00273_02"
SAMPLE = ROOT / "examples" / NAME
OUT = Path(__file__).parent / "przod_wstecz"
HOLE = np.array([1.0, 0.0, 1.0])                            # kolor dziur: magenta

meta = json.loads((SAMPLE / "meta.json").read_text())
k = meta["b_rot_k"]
rgb = lambda name: cv2.imread(str(SAMPLE / name))[..., ::-1].astype(np.float32) / 255
rs_a = rgb("rs_a.png")
rs_b = np.ascontiguousarray(np.rot90(rgb("rs_b.png"), -k))   # do układu kamery A
gs_a = rgb("gs_a.png")
S = rs_a.shape[0]

gray = lambda im: cv2.cvtColor((im * 255).round().astype(np.uint8), cv2.COLOR_RGB2GRAY)
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
d = torch.from_numpy(dis.calc(gray(rs_a), gray(rs_b), None)).permute(2, 0, 1)[None].float()

T = torch.tensor([meta["readout_a_s"] * 1000])
sync = torch.tensor([meta["sync_offset_s"] * 1000])
base = torch.tensor([meta["baseline_px"]])
u, _ = velocity_from_flow(d, T, sync, base, k)

# wstecz (nasza metoda)
fl, _ = backward_flow(u, T, sync, k)
a_t = torch.from_numpy(rs_a).permute(2, 0, 1)[None]
back = warp(a_t, fl)[0].permute(1, 2, 0).clamp(0, 1).numpy()

# w przód: piksel p -> q = p - u(p) t_A(p)
xs, ys = base_grid(1, S, S, "cpu")
tA = readout_time(xs, ys, S, T, sync, k, "a")
qx = (xs - u[:, 0] * tA)[0].round().long().numpy()
qy = (ys - u[:, 1] * tA)[0].round().long().numpy()
ok = (qx >= 0) & (qx < S) & (qy >= 0) & (qy < S)
fwd = np.tile(HOLE, (S, S, 1)).astype(np.float32)
hits = np.zeros((S, S), int)
fwd[qy[ok], qx[ok]] = rs_a[ok]
np.add.at(hits, (qy[ok], qx[ok]), 1)
print(f"{NAME}: dziury {100 * (hits == 0).mean():.1f}% pikseli, "
      f"kolizje (>=2 piksele) {100 * (hits >= 2).mean():.1f}%, |u| max {u.norm(dim=1).max():.2f} px/ms, "
      f"T = {T.item():.1f} ms")

plt.rcParams.update({"font.family": "Calibri", "font.size": 11})
fig, axes = plt.subplots(1, 4, figsize=(10, 2.85))
for ax, img, title in zip(axes, (rs_a, fwd, back, gs_a),
                          ("(a) obraz RS kamery A", "(b) przesuwanie w przód", "(c) wypełnianie wstecz",
                           "(d) wzorzec GS")):
    ax.imshow(img, interpolation="nearest")
    ax.set_title(title, fontsize=11, pad=4)
    ax.axis("off")
fig.tight_layout(pad=0.3, w_pad=0.6)
for ext in ("pdf", "png"):
    fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300, facecolor="white")
print(f"zapisano {OUT}.pdf/.png")
