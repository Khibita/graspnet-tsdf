""" Comprobaciones de graspnet_dataset_v2.py (sin etiquetas pesadas: load_label=False).

    python test_dataset_v2.py --dataset_root ../../dataset --tsdf_root ../../tsdf
    (necesita al menos scene_0000 generada con generate_tsdf.py)
"""
import argparse
import numpy as np
from graspnet_dataset_v2 import GraspNetDatasetV2

ap = argparse.ArgumentParser()
ap.add_argument('--dataset_root', required=True); ap.add_argument('--tsdf_root', required=True)
a = ap.parse_args()

ds = GraspNetDatasetV2(a.dataset_root, [], {}, camera='realsense', split='train', load_label=False,
                       augment=True, tsdf_root=a.tsdf_root, use_tsdf=True)

# 1) augment_data: la matriz A guardada cumple  nube_aumentada = A @ nube_camara (y es ortogonal)
ok = True
for seed in range(20):
    np.random.seed(seed)
    cloud = np.random.rand(500, 3).astype(np.float32)
    out, _ = ds.augment_data(cloud.copy(), [])
    A = ds._A
    ok &= np.allclose(out, cloud @ A.T, atol=1e-5) and np.allclose(A @ A.T, np.eye(3), atol=1e-6)
print('1) A coincide con la augmentation (20 semillas):', ok)

# 2) T_cam2table: lleva un punto aumentado de vuelta a la mesa igual que T_i sobre el punto original
ok = True
for seed in range(20):
    np.random.seed(seed)
    p = np.random.rand(1, 3)
    out, _ = ds.augment_data(p.copy(), [])
    d = ds._tsdf_data(0)                                    # escena 0, frame 0 (usa ds._A de la llamada anterior)
    Ti = np.load(ds.scene_dirs['scene_0000'] + '/realsense/cam0_wrt_table.npy') @ \
         np.load(ds.scene_dirs['scene_0000'] + '/realsense/camera_poses.npy')[0]
    ref = (Ti @ np.append(p[0], 1))[:3]
    got = (d['T_cam2table'] @ np.append(out[0], 1))[:3]
    ok &= np.allclose(ref, got, atol=1e-4)
print('2) T_cam2table desaugmenta y pasa a la mesa:', ok)

# 3) formas, tipos y claves (get_data, sin augmentation)
ds.augment = False
s = ds.get_data(0)
for k in ('tsdf_volume', 'tsdf_meta', 'T_cam2table'):
    print('3) %-12s %s %s' % (k, s[k].shape, s[k].dtype))
print('   claves:', sorted(s.keys()), '| ninguna con "list":', not any('list' in k for k in s))
print('   tsdf_meta =', s['tsdf_meta'], '(esperado [-0.5 -0.55 -0.04 0.004])')
print('   T_cam2table sin augmentation = T_0 de la mesa:', np.allclose(
    s['T_cam2table'], np.load(ds.scene_dirs['scene_0000'] + '/realsense/cam0_wrt_table.npy') @
    np.load(ds.scene_dirs['scene_0000'] + '/realsense/camera_poses.npy')[0], atol=1e-5))
