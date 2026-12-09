""" Identidad inicial con el modelo preentrenado + objectness invariante tras entrenar.
    Uso: python tests/test_vt_model.py /ckpt/checkpoint-rs.tar """
import os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for d in ['models', 'pointnet2', 'utils']:
    sys.path.append(os.path.join(ROOT, d))
from graspnet import GraspNet
from graspnet_vt import GraspNetVT, load_pretrained_vt
from tsdf_volume import TSDFConfig

ckpt_path = sys.argv[1]
dev = torch.device('cuda')
torch.manual_seed(0); np.random.seed(0)
B, N, M = 2, 20000, 1024
cfg = TSDFConfig(origin=(-0.2, -0.2, -0.04), size=(0.4, 0.4, 0.32), voxel_size=0.008)
H, W = 120, 160


def make_inputs():
    cloud = torch.rand(B, N, 3, device=dev) * torch.tensor([0.3, 0.3, 0.1], device=dev) + torch.tensor([-0.1, -0.1, 0.4], device=dev)
    depth = (torch.rand(B, 6, H, W, device=dev) * 200 + 400).int()   # profundidades de mentira (mm)
    poses = torch.eye(4, device=dev).repeat(B, 6, 1, 1)
    poses[..., 2, 3] = -0.45                                           # cámaras a 45 cm mirando +z hacia la mesa
    K = torch.tensor([[200., 0, 80.], [0, 200., 60.], [0, 0, 1.]], device=dev).repeat(B, 1, 1)
    return {'point_clouds': cloud, 'tsdf_depths': depth, 'tsdf_poses': poses, 'tsdf_K': K,
            'tsdf_factor_depth': torch.full((B, 1), 1000., device=dev),
            'frame_pose': torch.eye(4, device=dev).repeat(B, 1, 1), 'aug_mat': torch.eye(3, device=dev).repeat(B, 1, 1)}

base = GraspNet(is_training=False).to(dev).eval()
base.load_state_dict(torch.load(ckpt_path)['model_state_dict'])
net = GraspNetVT(is_training=False, tsdf_cfg=cfg).to(dev)
load_pretrained_vt(net, ckpt_path)
net.eval()

# 1) identidad inicial (exacta) en objectness y view_score
inp = make_inputs()
with torch.no_grad():
    e0 = base({k: v for k, v in inp.items()})
    e1 = net({k: v for k, v in inp.items()})
assert torch.equal(e0['objectness_score'], e1['objectness_score']), 'objectness inicial difiere'
assert torch.equal(e0['view_score'], e1['view_score']), 'view_score inicial difiere'
assert torch.equal(e0['grasp_top_view_inds'], e1['grasp_top_view_inds'])
print('OK identidad inicial: max|dif| =', float((e0['view_score'] - e1['view_score']).abs().max()))

# 2) entrenar unos pasos solo con la rama nueva: objectness no cambia, view_score sí, lo original no se mueve
net.is_training = True; net.skip_stage2 = True
net.freeze_original().train()
assert all(not m.training for m in [net.view_estimator.backbone, net.view_estimator.vpmodule.bn1,
                                    net.view_estimator.vpmodule.bn2, net.grasp_generator])
assert net.view_estimator.vpmodule.tsdf_bn.training
orig_state = {k: v.clone() for k, v in net.state_dict().items() if 'tsdf_' not in k}
opt = torch.optim.Adam(net.new_parameters(), lr=1e-2)
assert not any(p.requires_grad for n, p in net.named_parameters() if 'tsdf_' not in n)
for step in range(5):
    inp = make_inputs()
    vp = net.view_estimator(dict(inp))          # solo etapa 1 (las etiquetas GT no hacen falta para este test)
    target = torch.rand_like(vp['view_score'])
    loss = ((vp['view_score'] - target) ** 2).mean() + torch.nn.functional.cross_entropy(
        vp['objectness_score'], torch.randint(0, 2, (B, M), device=dev))
    opt.zero_grad(); loss.backward(); opt.step()
net.eval()
with torch.no_grad():
    inp = make_inputs()
    e0 = base(dict(inp)); net.is_training = False
    e2 = net(dict(inp))
assert torch.equal(e0['objectness_score'], e2['objectness_score']), 'objectness cambió tras entrenar'
d = float((e0['view_score'] - e2['view_score']).abs().max())
assert d > 0, 'view_score no cambió: la rama no aprende'
for k, v in net.state_dict().items():
    if 'tsdf_' not in k:
        assert torch.equal(v, orig_state[k]), 'se modificó un parámetro/buffer original: ' + k
print('OK objectness idéntico tras entrenar; max|dif view_score| = %.4f' % d)
print('Parámetros nuevos:', sum(p.numel() for p in net.new_parameters()))
