""" Tests de tsdf_volume con una esfera sintética. Uso: python tests/test_tsdf_volume.py """
import os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT, 'models'))
from tsdf_volume import TSDFConfig, build_tsdf, sample_tsdf_points, sample_tsdf_cube, seeds_to_table

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
H, W = 240, 320
K = torch.tensor([[300., 0, 160.], [0, 300., 120.], [0, 0, 1.]])
CENTER = np.array([0.0, 0.0, 0.10]); RADIUS = 0.05
cfg = TSDFConfig(origin=(-0.2, -0.2, -0.04), size=(0.4, 0.4, 0.32), voxel_size=0.004, mu=0.02)


def look_at_pose(eye, target):
    z = target - eye; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4); T[:3, :3] = np.stack([x, y, z], 1); T[:3, 3] = eye
    return T.astype(np.float32)


def render_sphere(T):
    """ Profundidad (z de cámara, en mm) de la esfera por intersección rayo-esfera. """
    v, u = np.mgrid[0:H, 0:W]
    d = np.stack([(u - 160.) / 300., (v - 120.) / 300., np.ones_like(u, dtype=float)], -1)   # rayos z=1
    o = T[:3, 3]; Rm = T[:3, :3]
    dw = d @ Rm.T
    oc = o - CENTER
    a = (dw ** 2).sum(-1); b = 2 * (dw @ oc); c = oc @ oc - RADIUS ** 2
    disc = b ** 2 - 4 * a * c
    t = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a), 0)   # z de cámara = t (rayos z=1)
    return np.where((disc > 0) & (t > 0), t * 1000., 0).astype(np.uint16)


poses = [look_at_pose(CENTER + 0.4 * np.array([np.cos(a), np.sin(a), 0.8]), CENTER)
         for a in np.arange(6) * 2 * np.pi / 6]
depths = torch.from_numpy(np.stack([render_sphere(T) for T in poses]).astype(np.int32)).to(dev)
poses_t = torch.from_numpy(np.stack(poses)).to(dev)
NV = int(os.environ.get("NV", 6))
tsdf, wt = build_tsdf(depths[:NV], poses_t[:NV], K, 1000.0, cfg)
print('tsdf', tuple(tsdf.shape), 'obs voxels', int((wt > 0).sum()))


def at(pts):
    p = torch.tensor(pts, dtype=torch.float32, device=dev).view(1, -1, 3)
    v, w = sample_tsdf_points(tsdf[None], wt[None], p, cfg)
    return v[0].cpu().numpy(), w[0].cpu().numpy()

# dirección de la cámara 0 hacia la esfera (punto visible), normal exterior n
n0 = poses[0][:3, 3] - CENTER; n0 /= np.linalg.norm(n0)
surf = CENTER + RADIUS * n0
v, w = at([surf, surf + 0.01 * n0, surf + 0.03 * n0, surf - 0.01 * n0, CENTER])
print('surf, +1cm, +3cm, -1cm, centro ->', v.round(2), w.round(1))
# con 1 vista el valor es exacto (±0.02); con varias, las vistas oblicuas sesgan el TSDF proyectivo
assert abs(v[0]) < 0.3, 'en la superficie el TSDF debe ser ~0'
assert 0.3 < v[1] < 0.9, '1cm fuera con mu=2cm -> ~+0.5'
assert v[2] > 0.95, 'lejos delante -> truncado a +1'
assert -0.8 < v[3] < -0.3, '1cm dentro -> ~-0.5'
assert w[4] == 0 and v[4] == 0, 'el centro (a > mu detrás de la superficie) no está observado'
assert w[1] >= 1

# muestreo del cubo: eje de la normal; aug_mat = rotación Z + flip, frame de entrada = cámara 0
rng = np.random.RandomState(0)
th = 0.4; c, s = np.cos(th), np.sin(th)
flip = np.diag([-1., 1, 1]); rot = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
A = (rot @ flip).astype(np.float32)
T0 = poses[0]
# seed en superficie, definido en la mesa; su coordenada aumentada = A @ (R^T (p - t))
seed_table = (CENTER + RADIUS * n0).astype(np.float32)
seed_cam = T0[:3, :3].T @ (seed_table - T0[:3, 3])
seed_aug = A @ seed_cam
args = (tsdf[None], wt[None])
t_ = lambda x: torch.from_numpy(np.asarray(x, dtype=np.float32)).to(dev)[None]
tc, wc = sample_tsdf_cube(*args, t_(seed_aug).view(1, 1, 3), t_(A), t_(T0), cfg, stride=0.01)
tc, wc = tc[0, 0].cpu().numpy(), wc[0, 0].cpu().numpy()
# referencia directa: offsets en el frame aumentado -> mesa a mano
from tsdf_volume import cube_offsets
offs = cube_offsets(0.01).numpy()
ref_pts = np.stack([T0[:3, :3] @ (A.T @ (seed_aug + o)) + T0[:3, 3] for o in offs])
rv, rw = at(ref_pts)
assert np.allclose(tc, rv, atol=1e-4) and np.allclose(wc, rw, atol=1e-4), 'cubo != referencia manual'
assert abs(tc[13]) < 0.3, 'el centro del cubo está en la superficie'
# el cubo debe tener valores >0 hacia el exterior y <0 hacia el interior, en el eje de la normal (frame aumentado)
n_aug = A @ (T0[:3, :3].T @ n0)
proj = offs @ n_aug
assert tc[proj > 0.006].mean() > 0.2 and tc[proj < -0.006].mean() < -0.2, 'signo del TSDF respecto a la normal'
print('cubo: media fuera %.2f, dentro %.2f' % (tc[proj > 0.006].mean(), tc[proj < -0.006].mean()))

# caso "frame de entrada entre las 6 vistas" vs "no": mismos valores en seeds de la superficie visible
T_in = look_at_pose(CENTER + 0.4 * np.array([np.cos(0.3), np.sin(0.3), 0.8]), CENTER)   # no está en las 6
n1 = T_in[:3, 3] - CENTER; n1 /= np.linalg.norm(n1)
s1 = (CENTER + RADIUS * n1).astype(np.float32)
sc = T_in[:3, :3].T @ (s1 - T_in[:3, 3])
tc1, _ = sample_tsdf_cube(*args, t_(sc).view(1, 1, 3), t_(np.eye(3)), t_(T_in), cfg, stride=0.01)
assert abs(tc1[0, 0, 13].item()) < 0.3
# seed fuera del volumen -> 0 / peso 0
tcf, wcf = sample_tsdf_cube(*args, t_([5., 5., 5.]).view(1, 1, 3), t_(np.eye(3)), t_(np.eye(4)), cfg)
assert float(wcf.abs().sum()) == 0 and float(tcf.abs().sum()) == 0
print('OK test_tsdf_volume')
