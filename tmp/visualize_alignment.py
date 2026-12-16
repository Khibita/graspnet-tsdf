""" Comprobación visual local de alineación entre la nube de entrada N y el TSDF.

    Ejemplos de uso:
      python visuals/visualize_alignment.py
      python visuals/visualize_alignment.py --frame 40 --augment --seed 2
      python visuals/visualize_alignment.py --augment --wrong
"""
import os
import sys
import argparse
import numpy as np
import open3d as o3d

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
sys.path.append(os.path.join(ROOT_DIR, 'dataset'))

from graspnet_dataset_v2 import GraspNetDatasetV2


class _Una(GraspNetDatasetV2):
    """ Restringe GraspNetDatasetV2 a una sola escena y asegura scene_dirs. """
    only = 0
    sceneIds = property(lambda self: ['scene_%04d' % self.only], lambda self, v: None)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not hasattr(self, 'scene_dirs'):
            self.scene_dirs = {
                s: os.path.join(self.root, 'scenes', s)
                for s in self.sceneIds
            }


def tsdf_mesh(vol, origin, vox):
    """ Extrae la malla del TSDF con UniformTSDFVolume de Open3D. """
    w = vol[1].astype(np.float64)
    t = np.where(w > 0, vol[0].astype(np.float64) / np.maximum(w, 1e-6), 0.0)
    Z, Y, X = t.shape
    res = max(X, Y, Z)

    raw = np.zeros((res, res, res, 2), np.float64)
    raw[:X, :Y, :Z, 0] = t.transpose(2, 1, 0)
    raw[:X, :Y, :Z, 1] = w.transpose(2, 1, 0)

    v3 = o3d.pipelines.integration.UniformTSDFVolume(
        length=res * vox,
        resolution=res,
        sdf_trunc=0.02,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
        origin=np.asarray(origin, np.float64).reshape(3, 1),
    )
    v3.inject_volume_tsdf(o3d.utility.Vector2dVector(raw.reshape(-1, 2)))
    mesh = v3.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color([0.72, 0.72, 0.72])
    return mesh


def describe_A(A):
    flip = A[0, 0] < 0
    ang = np.degrees(np.arctan2(A[2, 1], A[1, 1]))
    return 'flip=%s | giro_x=%+.1f deg' % ('si' if flip else 'no', ang)


def get_view(ds, scene, frame, seed, augment, wrong):
    idx = [i for i, (s, f) in enumerate(zip(ds.scenename, ds.frameid)) if s == scene and f == frame]
    assert len(idx) == 1, 'No se encuentra %s frame %d' % (scene, frame)

    ds.augment = augment
    np.random.seed(seed)
    d = ds.get_data(idx[0])

    cloud = d['point_clouds'].astype(np.float64)
    T = d['T_cam2table'].astype(np.float64)
    if wrong:
        T = ds._load_scene_tsdf(scene)[2][frame].astype(np.float64)

    p_table = cloud @ T[:3, :3].T + T[:3, 3]
    return p_table, d['tsdf_volume'], d['tsdf_meta'], ds._A.copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_root', default='/workspace/data/dataset/')
    ap.add_argument('--tsdf_root', default='/workspace/data/tsdf/')
    ap.add_argument('--scene', type=int, default=0)
    ap.add_argument('--frame', type=int, default=0, help='Indice de vista (0 a 255)')
    ap.add_argument('--camera', default='realsense')

    ap.add_argument('--augment', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--wrong', action='store_true', help='Control negativo: usa Ti sin deshacer A')
    ap.add_argument('--show_mesh', action='store_true', help='Muestra la malla gris en lugar de solo puntos')
    ap.add_argument('--point_size', type=float, default=3.0)
    ap.add_argument('--no_remove_outlier', action='store_true')
    a = ap.parse_args()

    scene = 'scene_%04d' % a.scene
    _Una.only = a.scene
    ds = _Una(
        a.dataset_root, [], {},
        camera=a.camera,
        split='train' if a.scene < 100 else 'test_seen',
        load_label=False,
        remove_outlier=not a.no_remove_outlier,
        tsdf_root=a.tsdf_root,
        use_tsdf=True,
    )

    p, vol, meta, A = get_view(ds, scene, a.frame, a.seed, a.augment, a.wrong)
    print('Vista %3d | %s%s' % (a.frame, describe_A(A), ' | CONTROL --wrong' if a.wrong else ''))

    origin = meta[:3].astype(np.float64)
    vox = float(meta[3])
    shape = vol.shape[1:]
    mesh = tsdf_mesh(vol, origin, vox)

    # Nube de entrada (rojo)
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(p)
    pc.paint_uniform_color([0.9, 0.15, 0.15])

    # Superficie del TSDF en puntos (azul)
    ts = o3d.geometry.PointCloud()
    ts.points = mesh.vertices
    ts.paint_uniform_color([0.15, 0.35, 0.95])

    # Caja del volumen TSDF (verde) y ejes de la mesa
    box = o3d.geometry.AxisAlignedBoundingBox(origin, origin + np.array([shape[2], shape[1], shape[0]]) * vox)
    box.color = (0.1, 0.7, 0.1)
    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=(0, 0, 0))

    geoms = [pc, box, axes] + ([mesh] if a.show_mesh else [ts])

    vis = o3d.visualization.Visualizer()
    vis.create_window('Alineacion N (rojo) vs TSDF (azul) - %s frame %d' % (scene, a.frame))
    for g in geoms:
        vis.add_geometry(g)
    vis.get_render_option().point_size = a.point_size
    vis.run()
    vis.destroy_window()


if __name__ == '__main__':
    main()