""" Demo: TSDF de TODA la escena con Open3D (fusiona todas sus vistas) y muestra solo ese TSDF.

    python demo_tsdf_scene.py                         # primera escena de work/graspnet_data
    python demo_tsdf_scene.py --scene scene_0003 --camera realsense
    python demo_tsdf_scene.py --view_step 4           # más rápido: usa 1 de cada 4 vistas
    python demo_tsdf_scene.py --no_vis                # sin ventana, solo guarda el .ply

    Frame de la mesa (cam0_wrt_table @ camera_poses[i]), malla coloreada.
    Dependencias: numpy, scipy, pillow, open3d.
"""
import os
import time
import argparse
import numpy as np
import scipy.io as scio
from PIL import Image
import open3d as o3d

DEFAULT_ROOT = '/workspace/work/graspnet_data'
# misma zona que TSDFConfig (frame de la mesa): origen y tamaño en metros
ORIGIN = np.array([-0.50, -0.55, -0.04]); SIZE = np.array([0.76, 0.72, 0.32])


def has_scene(path, camera):
    return os.path.isfile(os.path.join(path, camera, 'camera_poses.npy'))


def find_scene(root, scene, camera):
    """ Busca la escena en root/scenes/, root/ o en subcarpetas (solo vale si contiene la cámara). """
    subs = [d for d in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, d))]
    for base in [os.path.join(root, 'scenes'), root] + [os.path.join(root, d) for d in subs] + \
                [os.path.join(root, d, 'scenes') for d in subs]:
        p = os.path.join(base, scene)
        if os.path.isdir(p) and has_scene(p, camera):
            return p
    return None


def first_scene(root, camera):
    names = set()
    subs = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    for base in [os.path.join(root, 'scenes'), root] + [os.path.join(root, d) for d in subs] + \
                [os.path.join(root, d, 'scenes') for d in subs]:
        if os.path.isdir(base):
            names |= {n for n in os.listdir(base) if n.startswith('scene_') and has_scene(os.path.join(base, n), camera)}
    return sorted(names)[0] if names else None


def fuse(sdir, indices, K, factor, voxel, mu, align, poses, trunc=2.0):
    vol = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel, sdf_trunc=mu, color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    first = np.array(Image.open(os.path.join(sdir, 'depth', '%04d.png' % indices[0])))
    h, w = first.shape
    intr = o3d.camera.PinholeCameraIntrinsic(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    for i in indices:
        color = np.ascontiguousarray(np.array(Image.open(os.path.join(sdir, 'rgb', '%04d.png' % i)))[..., :3])
        depth = np.ascontiguousarray(np.array(Image.open(os.path.join(sdir, 'depth', '%04d.png' % i))).astype(np.uint16))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(color), o3d.geometry.Image(depth),
            depth_scale=factor, depth_trunc=trunc, convert_rgb_to_intensity=False)
        vol.integrate(rgbd, intr, np.linalg.inv(align @ poses[i]))   # extrínseca = mesa -> cámara
    mesh = vol.extract_triangle_mesh()
    mesh.crop(o3d.geometry.AxisAlignedBoundingBox(ORIGIN, ORIGIN + SIZE))   # solo la zona de trabajo
    mesh.compute_vertex_normals()
    return mesh


def raw_cloud(sdir, indices, K, factor, align, poses, step=4, trunc=2.0):
    """ Nube fusionada SIN TSDF: retroproyecta cada vista y la pasa a la mesa (para comparar con la malla). """
    pts, cols = [], []
    for i in indices:
        color = np.array(Image.open(os.path.join(sdir, 'rgb', '%04d.png' % i)))[..., :3]
        d = np.array(Image.open(os.path.join(sdir, 'depth', '%04d.png' % i))).astype(np.float32) / factor
        v, u = np.nonzero((d > 0.1) & (d < trunc))
        v, u = v[::step], u[::step]; z = d[v, u]
        p = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z, np.ones_like(z)])
        pts.append(((align @ poses[i]) @ p)[:3].T); cols.append(color[v, u] / 255.0)
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(np.concatenate(pts)); pc.colors = o3d.utility.Vector3dVector(np.concatenate(cols))
    pc = pc.crop(o3d.geometry.AxisAlignedBoundingBox(ORIGIN, ORIGIN + SIZE))
    return pc.voxel_down_sample(0.002)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=DEFAULT_ROOT); ap.add_argument('--scene', default=None)
    ap.add_argument('--camera', default='realsense')
    ap.add_argument('--view_step', type=int, default=1); ap.add_argument('--voxel', type=float, default=0.002)
    ap.add_argument('--mu', type=float, default=0.02); ap.add_argument('--no_vis', action='store_true')
    ap.add_argument('--points', action='store_true', help='muestra la nube fusionada sin TSDF (diagnóstico)')
    ap.add_argument('--out', default='.')
    a = ap.parse_args()

    scene = a.scene or first_scene(a.root, a.camera)
    if scene is None:
        raise SystemExit('No encuentro escenas con la cámara "%s" en %s (prueba --camera kinect)' % (a.camera, a.root))
    scene_dir = find_scene(a.root, scene, a.camera)
    if scene_dir is None:
        raise SystemExit('La escena %s no tiene la cámara %s en %s' % (scene, a.camera, a.root))
    sdir = os.path.join(scene_dir, a.camera)
    print('escena:', scene_dir, '| cámara:', a.camera)

    poses = np.load(os.path.join(sdir, 'camera_poses.npy'))
    align = np.load(os.path.join(sdir, 'cam0_wrt_table.npy'))
    meta = scio.loadmat(os.path.join(sdir, 'meta', '0000.mat'))
    K = meta['intrinsic_matrix']; factor = float(np.squeeze(meta['factor_depth']))
    all_idx = list(range(0, len(poses), a.view_step))

    if a.points:
        pc = raw_cloud(sdir, all_idx, K, factor, align, poses)
        print('nube cruda fusionada: %d puntos' % len(pc.points))
        o3d.io.write_point_cloud(os.path.join(a.out, '%s_nube.ply' % scene), pc)
        if not a.no_vis:
            o3d.visualization.draw_geometries([pc, o3d.geometry.TriangleMesh.create_coordinate_frame(0.1, ORIGIN)],
                                              window_name='nube cruda %s (sin TSDF)' % scene)
        return
    t = time.time(); full = fuse(sdir, all_idx, K, factor, a.voxel, a.mu, align, poses)
    print('TSDF de la escena con %d imágenes: %d vértices, %d triángulos, %.1f s'
          % (len(all_idx), len(full.vertices), len(full.triangles), time.time() - t))

    os.makedirs(a.out, exist_ok=True)
    ply = os.path.join(a.out, '%s_tsdf.ply' % scene)
    o3d.io.write_triangle_mesh(ply, full)
    print('guardado', os.path.abspath(ply))

    if not a.no_vis:
        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=ORIGIN)
        o3d.visualization.draw_geometries([full, axes], window_name='TSDF de %s' % scene)


if __name__ == '__main__':
    main()
