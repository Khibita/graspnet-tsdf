""" Visor de regiones del TSDF para UNA semilla .

    Guarda tres nubes de puntos .ply, todas en el frame de la MESA (el mismo que el TSDF):
        ROJO     la nube M: las 1024 semillas que recibe ApproachNet (la nube N de 20000 puntos reducida con FPS)
        AMARILLO la semilla elegida (una bolita de 3 mm de radio para que se vea entre los puntos rojos)
        VERDE    los 300 centros de las regiones de esa semilla:  q_j = s + r * v_j   (r = 20 mm, v_j = direccion j)
    Opcional (--con_tsdf): AZUL la superficie del TSDF de la escena, para ver las regiones contra la geometria.

    COMO SE OBTIENE LA NUBE M
    -------------------------
    En la red, las semillas son sa2_xyz del backbone: FPS (furthest point sampling) de la nube N a 2048 puntos (SA1) y de
    esos 2048 a 1024 (SA2). Aqui se repite ese procedimiento en numpy (FPS empezando por el indice 0, como el kernel de
    CUDA), asi que NO hace falta GPU ni el checkpoint. La nube N es la que entrega el dataset, con la augmentation si se
    activa con --augment, exactamente como la recibe el modelo.

    Para cada region se imprime lo que ve el muestreador (el mismo TSDFDirectionSampler que usara la red):
    libre (tsdf > 0.3), superficie (|tsdf| <= 0.3), interior (tsdf < -0.3) y sin informacion (conf < 0.1).

    Ejemplos (dentro del contenedor, en graspnet-baseline/dataset):
      python visualize_regions.py --dataset_root ../../dataset --tsdf_root ../../tsdf --scene 0 --frame 0 --out_dir ../../align_out
      ... --seed_idx 100                     # otra semilla (indice entre las 1024 de la nube M)
      ... --near 0.0 0.1 0.02                # la semilla mas cercana a ese punto de la mesa (metros)
      ... --augment --aug_seed 3             # con la augmentation del entrenamiento
      ... --con_tsdf                         # guarda tambien la superficie del TSDF (azul)
    Para verlo en el ordenador:  python view_regions_ply.py --dir <carpeta con los .ply>
"""
import os
import sys
import argparse
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)
sys.path.append(os.path.join(HERE, '..', 'models'))
from visualize_alignment import _Una, tsdf_mesh          # dataset restringido a una escena y malla del TSDF (Open3D)
from tsdf_sampler import TSDFDirectionSampler

RED, YELLOW, GREEN, BLUE = (0.9, 0.1, 0.1), (1.0, 0.85, 0.0), (0.1, 0.75, 0.2), (0.1, 0.2, 0.95)


def fps(xyz, n):
    """ Furthest point sampling (indices). Empieza en el punto 0 y va tomando el mas lejano de los ya elegidos,
        como el kernel de CUDA que usa PointNet++. xyz (K,3) -> (n,) indices. """
    idx = np.zeros(n, np.int64)
    dist = np.full(len(xyz), np.inf)            # distancia de cada punto al conjunto ya elegido
    last = 0
    for i in range(1, n):
        dist = np.minimum(dist, ((xyz - xyz[last]) ** 2).sum(1))
        last = int(dist.argmax())
        idx[i] = last
    return idx


def get_sample(ds, scene, frame, augment, aug_seed):
    """ La muestra tal como la recibe el modelo: nube (frame de camara aumentado), T_cam2table, volumen y meta. """
    i = [k for k, (s, f) in enumerate(zip(ds.scenename, ds.frameid)) if s == scene and f == frame]
    assert len(i) == 1, 'no encuentro %s frame %d' % (scene, frame)
    ds.augment = augment
    np.random.seed(aug_seed)
    d = ds.get_data(i[0])
    return (d['point_clouds'].astype(np.float64), d['T_cam2table'].astype(np.float64),
            d['tsdf_volume'], d['tsdf_meta'], ds._A.copy())


def tsdf_colors(tsdf, conf):
    """ Degradado por region: tsdf +1 verde (libre) -> 0 amarillo (superficie) -> -1 rojo (interior).
        Las regiones sin informacion (conf < 0.1) en gris. """
    t = np.clip(tsdf, -1, 1)
    r = np.clip(1.0 - t, 0, 1)            # +1 -> 0, 0 -> 1, -1 -> 1
    g = np.clip(1.0 + t, 0, 1)            # +1 -> 1, 0 -> 1, -1 -> 0
    c = np.stack([r, g * 0.8, np.zeros_like(t)], 1)
    c[conf < 0.1] = (0.6, 0.6, 0.6)
    return c


def save_points(path, pts, color):
    import open3d as o3d
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(np.asarray(pts, np.float64))
    color = np.asarray(color, np.float64)
    pc.colors = o3d.utility.Vector3dVector(color if color.ndim == 2 else np.tile(color, (len(pts), 1)))
    o3d.io.write_point_cloud(path, pc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_root', default='/workspace/data/dataset/'); 
    ap.add_argument('--tsdf_root', default='/workspace/data/tsdf/')
    ap.add_argument('--camera', default='realsense'); 
    ap.add_argument('--scene', type=int, default=0)
    ap.add_argument('--frame', type=int, default=0, help='Indice de vista (0 a 255)')


    ap.add_argument('--augment', action='store_true')
    ap.add_argument('--aug_seed', type=int, default=0)
    ap.add_argument('--no_remove_outlier', action='store_true', help='por defecto como en train.py (remove_outlier=True)')
    ap.add_argument('--seed_idx', type=int, default=0, help='indice de la semilla entre las 1024 de la nube M')
    
    ap.add_argument('--near', type=float, nargs=3, default=None, help='elige la semilla mas cercana a este punto (mesa, m)')
    ap.add_argument('--region_radius', type=float, default=0.02)
    ap.add_argument('--out_dir', default='../../align_out')
    ap.add_argument('--con_tsdf', action='store_true')
    a = ap.parse_args()

    scene = 'scene_%04d' % a.scene
    _Una.only = a.scene
    ds = _Una(a.dataset_root, [], {}, camera=a.camera, split='train' if a.scene < 100 else 'test_seen',
              load_label=False, remove_outlier=not a.no_remove_outlier, tsdf_root=a.tsdf_root, use_tsdf=True)

    # --- 1) la muestra: nube N en el frame de camara (aumentado) y su transformacion a la mesa ---
    cloud, T, vol, meta, A = get_sample(ds, scene, a.frame, a.augment, a.aug_seed)
    R, t = T[:3, :3], T[:3, 3]
    print('%s frame %d | nube N: %d puntos | augmentation: %s' % (scene, a.frame, len(cloud), 'si' if a.augment else 'no'))

    # --- 2) la nube M: las semillas (FPS 20000 -> 2048 -> 1024, como SA1 y SA2 del backbone) ---
    s1 = cloud[fps(cloud, 2048)]
    seeds_cam = s1[fps(s1, 1024)]                                  # (1024, 3) en el frame de camara aumentado
    seeds_table = seeds_cam @ R.T + t                              # (1024, 3) en la mesa

    # --- 3) la semilla elegida ---
    if a.near is not None:
        k = int(np.argmin(np.linalg.norm(seeds_table - np.array(a.near), axis=1)))
    else:
        k = a.seed_idx
    assert 0 <= k < len(seeds_cam), 'seed_idx debe estar en [0, %d)' % len(seeds_cam)
    print('semilla %d | en la mesa: (%.3f, %.3f, %.3f) m' % (k, *seeds_table[k]))

    # --- 4) las 300 regiones de esa semilla, con el mismo muestreador que usara la red ---
    sampler = TSDFDirectionSampler(num_view=300, region_radius=a.region_radius, conf_max=8.0, tsdf_channels=2)
    out = sampler(torch.from_numpy(seeds_cam[k]).float().view(1, 1, 3), torch.from_numpy(vol).unsqueeze(0),
                  torch.from_numpy(meta).unsqueeze(0), torch.from_numpy(T).float().unsqueeze(0))[0, :, 0].numpy()
    tsdf, conf = out[:300], out[300:]
    q_cam = seeds_cam[k] + sampler.offsets.numpy()                 # q_j = s + r * v_j  (frame de camara)
    q_table = q_cam @ R.T + t                                      # los mismos puntos en la mesa

    info = conf >= 0.1
    print('300 regiones (radio %.0f mm): libre %d | superficie %d | interior %d | sin informacion %d' % (
        a.region_radius * 1000, (info & (tsdf > 0.3)).sum(), (info & (np.abs(tsdf) <= 0.3)).sum(),
        (info & (tsdf < -0.3)).sum(), (~info).sum()))

    # --- 5) guardar los .ply ---
    os.makedirs(a.out_dir, exist_ok=True)
    tag = '%s_f%04d_s%04d' % (scene, a.frame, k)
    rng = np.random.RandomState(0)
    ball = rng.randn(300, 3); ball /= np.linalg.norm(ball, axis=1, keepdims=True)
    save_points(os.path.join(a.out_dir, 'regiones_1_nubeM_%s.ply' % tag), seeds_table, (0.6, 0.1, 0.8))      # nube M en morado
    save_points(os.path.join(a.out_dir, 'regiones_2_semilla_%s.ply' % tag), seeds_table[k] + 0.003 * ball, YELLOW)
    save_points(os.path.join(a.out_dir, 'regiones_3_centros300_%s.ply' % tag), q_table, tsdf_colors(tsdf, conf))
    if a.con_tsdf:
        mesh = tsdf_mesh(vol, meta[:3], float(meta[3]))
        save_points(os.path.join(a.out_dir, 'regiones_0_tsdf_%s.ply' % tag), np.asarray(mesh.vertices), BLUE)
    print('guardado en', os.path.abspath(a.out_dir), '(regiones_*_%s.ply)' % tag)


if __name__ == '__main__':
    main()
