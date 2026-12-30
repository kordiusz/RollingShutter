import sys, json, torch, numpy as np, cv2
from pathlib import Path
sys.path.insert(0, "src")
from raft_geom import RaftGeom, RSSampleDataset, correct_from_flow, correct_ab
torch.set_grad_enabled(False); torch.set_num_threads(8)
ck = torch.load("data/analiza_agent/ckpt/raft_unet_ft_best.pt", map_location="cpu", weights_only=False)
m = RaftGeom(pretrained=False, iters=12).eval()
m.raft.load_state_dict({k[10:]: v for k, v in ck["model"].items() if k.startswith("geom.raft.")})
out = Path("docs/rysunki/praca/dane_v1_v2"); out.mkdir(exist_ok=True)
# próbki: najsilniejszy RS, po 3 na scenę walidacyjną
rows = []
for d in Path("data/rs_video_x4k/val").iterdir():
    a = cv2.imread(str(d / "rs_a.png")).astype(np.float32) / 255; g = cv2.imread(str(d / "gs_a.png")).astype(np.float32) / 255
    src = json.load(open(d / "meta.json"))["source"].replace("\\", "/").split("/")[1][:9]
    rows.append((10 * np.log10(1 / ((a - g) ** 2).mean()), src, d))
rows.sort(); cnt = {}; pick = []
for p, s, d in rows:
    if cnt.get(s, 0) < 3: cnt[s] = cnt.get(s, 0) + 1; pick.append(d)
res = []
for d in pick:
    ds = RSSampleDataset.__new__(RSSampleDataset); ds.dirs = [d]; b = ds[0]
    a, bb = b["rs_a"][None], b["rs_b"][None]; T, sync, base = b["T"][None], b["sync"][None], b["base"][None]
    d2 = m.flow_ab(torch.cat([a, bb]), torch.cat([bb, a]))
    p1, _ = correct_from_flow(a, d2[:1], T, sync, base)
    p2, aux = correct_ab(a, bb, d2[:1], d2[1:], T, sync, base)
    gs = b["gs_a"][None]
    e1 = (p1.clamp(0, 1) - gs).abs().mean(1)[0].numpy(); e2 = (p2.clamp(0, 1) - gs).abs().mean(1)[0].numpy()
    gain = e1 - e2; gain[:, :24] = 0; gain[:, -24:] = 0; gain[:24] = 0; gain[-24:] = 0   # bez brzegów kadru
    k = cv2.boxFilter(gain, -1, (64, 64)); y, x = np.unravel_index(k.argmax(), k.shape)
    res.append((float(k.max()), d.name, int(x), int(y)))
    np.savez_compressed(out / f"{d.name}.npz", a=a[0].numpy(), v1=p1[0].clamp(0,1).numpy(), v2=p2[0].clamp(0,1).numpy(),
                        gs=gs[0].numpy(), from_b=aux["from_b"][0, 0].numpy())
    print(d.name, f"{k.max():.4f}", x, y, flush=True)
res.sort(reverse=True); print("TOP", res[:10])
