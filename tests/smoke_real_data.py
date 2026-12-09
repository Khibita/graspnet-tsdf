""" Prueba con datos reales (escenas 90-99 de train_4, sin etiquetas): dataset, augmentation,
    identidad VT == baseline, métrica propia y coste de I/O/TSDF.
    Uso: python tests/smoke_real_data.py <root con scenes/> <checkpoint original> """
import os, sys, time
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for d in ['models', 'dataset', 'utils', 'pointnet2']:
    sys.path.append(os.path.join(ROOT, d))
from graspnet import GraspNet, pred_decode
from graspnet_vt import GraspNetVT, load_pretrained_vt
from graspnet_dataset import GraspNetDataset, collate_fn
from graspnet_dataset_tsdf import GraspNetDatasetTSDF
from tsdf_volume import TSDFConfig, build_tsdf
from tsdf_metrics import grasp_tsdf_violations

root, ckpt = sys.argv[1], sys.argv[2]
dev = torch.device('cuda')
mk = lambda cls, **kw: cls(root, None, None, camera='kinect', split='train', num_points=20000,
                           remove_outlier=True, load_label=False, **kw)
base_ds, ds = mk(GraspNetDataset), mk(GraspNetDatasetTSDF)
idx = 90 * 256 + 100          # escena 90, frame 100 (no es una de las 6 vistas)

# 1) augmentation: la matriz recuperada reproduce la nube aumentada
ds.augment = True; np.random.seed(3)
cloud = np.random.rand(500, 3)
st = np.random.get_state(); out, _ = ds.augment_data(cloud.copy(), []); A = ds._aug
np.random.set_state(st); ref, _ = GraspNetDataset.augment_data(ds, cloud.copy(), [])
assert np.allclose(out, ref) and np.allclose(out, cloud @ A.T, atol=1e-5), 'aug_mat no reproduce la augmentation'
assert abs(np.linalg.det(A)) > 0.99
print('OK aug_mat; det =', np.linalg.det(A).round(3))
ds.augment = False

# 2) muestra real
s = ds[idx]
print({k: (v.shape, v.dtype) for k, v in s.items()})
batch = collate_fn([s])
batch = {k: v.to(dev) for k, v in batch.items()}

# 3) identidad VT == baseline con datos reales
cfg = TSDFConfig()
base = GraspNet(is_training=False).to(dev).eval(); base.load_state_dict(torch.load(ckpt)['model_state_dict'])
net = GraspNetVT(is_training=False, tsdf_cfg=cfg).to(dev); load_pretrained_vt(net, ckpt); net.eval()
with torch.no_grad():
    e0 = base(dict(batch)); e1 = net(dict(batch))
assert torch.equal(e0['objectness_score'], e1['objectness_score']) and torch.equal(e0['view_score'], e1['view_score'])
print('OK identidad con datos reales')

# 4) estadísticas del TSDF en los seeds objeto (el seed está sobre la superficie visible: TSDF(centro) ~ 0)
tsdf, weight = e1['tsdf_volume']
print('voxels observados: %.1f%%' % (100 * float((weight > 0).float().mean())))
feat = e1['tsdf_feat'][0]      # (54, M)
obj = e1['objectness_score'][0].argmax(0) == 1
c = feat[13][obj]
print('seeds objeto: %d, TSDF(centro) media %.2f, |.|<0.3 en %.0f%%, peso medio centro %.2f' % (
    int(obj.sum()), float(c.mean()), 100 * float((c.abs() < 0.3).float().mean()), float(feat[27 + 13][obj].mean() * 6)))

# 5) métrica propia sobre agarres decodificados con la etapa 2 (modelo original, entrada real)
with torch.no_grad():
    preds = pred_decode(e1)
    net.is_training = False
t = preds[0]
v = grasp_tsdf_violations(t[:, 13:16], t[:, [4, 7, 10]], batch['frame_pose'][0], tsdf[0], weight[0], cfg)
print('agarres: %d, center_neg %.1f%%, path_neg %.1f%%' % (len(t), 100 * float(v['center_neg'].float().mean()),
                                                         100 * float(v['path_neg'].float().mean())))

# 6) coste de I/O y TSDF
def bench(dataset, n=12, workers=4):
    dl = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=workers, collate_fn=collate_fn)
    it = iter(dl); next(it); t0 = time.time(); k = 0
    for _ in range(n // 2):
        next(it); k += 2
    return (time.time() - t0) / k
ds_idx = lambda d: torch.utils.data.Subset(d, list(range(90 * 256, 90 * 256 + 40)))
tb, tt = bench(ds_idx(base_ds)), bench(ds_idx(ds))
print('dataloader por muestra (4 workers): baseline %.3fs, +6 profundidades %.3fs' % (tb, tt))
d = batch['tsdf_depths'][0]
torch.cuda.synchronize(); t0 = time.time()
for _ in range(5): build_tsdf(d, batch['tsdf_poses'][0], batch['tsdf_K'][0], 1000., cfg)
torch.cuda.synchronize(); print('build_tsdf (GPU, %s voxels): %.3fs' % (cfg.dims, (time.time() - t0) / 5))
print('memoria GPU pico: %.0f MB' % (torch.cuda.max_memory_allocated() / 2**20))
