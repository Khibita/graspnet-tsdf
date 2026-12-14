""" Genera, offline y en CPU (Open3D UniformTSDFVolume), un TSDF por escena y cámara.

    Salida:  <out_root>/<escena>/<camara>/tsdf.npz
        vol         (2, Z, Y, X) float16   canales [w*tsdf, w],  w = min(w, 8),  tsdf normalizado en [-1, 1]
        origin      (3,) float32           esquina mínima del volumen en el FRAME DE LA MESA (metros)
        voxel_size  float
        shape       (3,) int32             (Z, Y, X)
    La caja es FIJA e igual en todas las escenas (--box_origin / --box_size): la forma es siempre la misma
    y no hace falta relleno ni meta.json.

    CONVENCIÓN DE VOXELS (medida con Open3D 0.13 sobre un plano sintético):
        el centro del voxel (i, j, k) en (x, y, z) está en  origin + (idx + 0.5) * voxel_size
        (por tanto grid_sample con align_corners=False sobre el volumen completo es coherente con ella).
    Signo: tsdf > 0 espacio libre (delante de la superficie), < 0 detrás. Voxel no observado: tsdf = 0, w = 0.
    Open3D devuelve el volumen en orden (X, Y, Z); aquí se guarda como (Z, Y, X) (transpuesta).

    Pose cámara->mesa de la vista i:  T_i = cam0_wrt_table @ camera_poses[i];  extrínseca de Open3D = inv(T_i).

    Ejemplos:
        python generate_tsdf.py --dataset_root ../../dataset --out_root ../../tsdf --scenes 0          # prueba
        python generate_tsdf.py --dataset_root ../../dataset --out_root ../../tsdf --scenes 0-129 --num_workers 2
"""
import os
import sys
import time
import argparse
import resource
import numpy as np
import scipy.io as scio
from PIL import Image
from multiprocessing import Pool

NUM_VIEWS = 256
W_CLIP = 8.0


def find_scene_dir(root, scene, camera):
    """ root/scenes/<s>, root/<s>, o dentro de cualquier subcarpeta (p. ej. test_seen/): solo vale si tiene la cámara. """
    subs = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    for base in [os.path.join(root, 'scenes'), root] + [os.path.join(root, d) for d in subs] + \
                [os.path.join(root, d, 'scenes') for d in subs]:
        p = os.path.join(base, scene)
        if os.path.isfile(os.path.join(p, camera, 'camera_poses.npy')):
            return p
    return None


def parse_scenes(spec):
    out = []
    for part in spec.split(','):
        if '-' in part:
            a, b = part.split('-'); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def load_scene(scene_dir, camera):
    sdir = os.path.join(scene_dir, camera)
    poses = np.load(os.path.join(sdir, 'camera_poses.npy'))
    align = np.load(os.path.join(sdir, 'cam0_wrt_table.npy'))
    meta = scio.loadmat(os.path.join(sdir, 'meta', '0000.mat'))
    K = meta['intrinsic_matrix'].astype(np.float64)
    factor = float(np.squeeze(meta['factor_depth']))
    return sdir, align @ poses, K, factor            # T[i] = cam0_wrt_table @ camera_poses[i]


def read_depth(sdir, i):
    return np.ascontiguousarray(np.array(Image.open(os.path.join(sdir, 'depth', '%04d.png' % i))).astype(np.uint16))


def build_scene(scene_dir, camera, a):
    import open3d as o3d
    sdir, T, K, factor = load_scene(scene_dir, camera)
    vox = a.voxel_size
    lo = np.array(a.box_origin, dtype=np.float64)            # caja FIJA (frame de la mesa), igual para todas las escenas
    n = np.round(np.array(a.box_size) / vox).astype(int)     # (nx, ny, nz) voxels de la caja
    res = int(n.max())                                       # UniformTSDFVolume es cúbico: se recorta después
    vol = o3d.pipelines.integration.UniformTSDFVolume(
        length=res * vox, resolution=res, sdf_trunc=a.sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor, origin=lo.reshape(3, 1))
    h, w = read_depth(sdir, 0).shape
    intr = o3d.camera.PinholeCameraIntrinsic(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    dummy = o3d.geometry.Image(np.zeros((h, w, 3), np.uint8))
    for i in range(0, NUM_VIEWS, a.step):
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            dummy, o3d.geometry.Image(read_depth(sdir, i)), depth_scale=factor,
            depth_trunc=a.depth_trunc, convert_rgb_to_intensity=False)
        vol.integrate(rgbd, intr, np.linalg.inv(T[i]))
    raw = np.asarray(vol.extract_volume_tsdf()).reshape(res, res, res, 2)        # (X, Y, Z, [tsdf, w])
    raw = raw[:n[0], :n[1], :n[2]]
    wgt = np.minimum(raw[..., 1], W_CLIP)
    out = np.stack([wgt * raw[..., 0], wgt], axis=0)                              # (2, X, Y, Z)
    out = np.ascontiguousarray(out.transpose(0, 3, 2, 1)).astype(np.float16)      # (2, Z, Y, X)
    return out, lo.astype(np.float32)


def job(args):
    scene, a = args
    out_path = os.path.join(a.out_root, scene, a.camera, 'tsdf.npz')
    if os.path.isfile(out_path) and not a.overwrite:
        return scene, 'ya existe', 0.0
    scene_dir = find_scene_dir(a.dataset_root, scene, a.camera)
    if scene_dir is None:
        return scene, 'NO ENCONTRADA (sin carpeta %s)' % a.camera, 0.0
    t0 = time.time()
    vol, origin = build_scene(scene_dir, a.camera, a)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + '.tmp.npz'
    np.savez_compressed(tmp, vol=vol, origin=origin, voxel_size=np.float64(a.voxel_size),
                        shape=np.array(vol.shape[1:], np.int32))
    os.replace(tmp, out_path)                                # un corte no deja un archivo a medias
    return scene, 'ok forma(Z,Y,X)=%s' % (vol.shape[1:],), time.time() - t0


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    #Directorios del dataset y de donde guardamos el tsdf , si se cambian pasalos como argumentos
    ap.add_argument('--dataset_root', default="/workspace/data/dataset/"); ap.add_argument('--out_root', default="/workspace/data/tsdf/")

    ap.add_argument('--camera', default='realsense'); ap.add_argument('--scenes', default='0')
    ap.add_argument('--step', type=int, default=1); ap.add_argument('--voxel_size', type=float, default=0.004)
    ap.add_argument('--sdf_trunc', type=float, default=0.02)
    ap.add_argument('--box_origin', type=float, nargs=3, default=[-0.50, -0.55, -0.04], help='esquina minima de la caja fija (m, frame mesa)')
    ap.add_argument('--box_size', type=float, nargs=3, default=[0.76, 0.72, 0.32], help='tamano de la caja fija (m)')
    ap.add_argument('--depth_trunc', type=float, default=1.5); ap.add_argument('--num_workers', type=int, default=1)
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()
    scenes = ['scene_%04d' % i for i in parse_scenes(a.scenes)]
    jobs = [(s, a) for s in scenes]
    t0 = time.time()
    if a.num_workers > 1:
        with Pool(a.num_workers) as pool:
            for s, msg, dt in pool.imap_unordered(job, jobs):
                print('%s: %s (%.1f s)' % (s, msg, dt), flush=True)
    else:
        for j in jobs:
            s, msg, dt = job(j)
            print('%s: %s (%.1f s)' % (s, msg, dt), flush=True)
    print('total %.1f s | memoria máx. (este proceso) %.0f MB' %
          (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    for s in scenes[:1]:
        f = os.path.join(a.out_root, s, a.camera, 'tsdf.npz')
        if os.path.isfile(f):
            print('tamaño de %s: %.1f MB' % (f, os.path.getsize(f) / 1e6))
