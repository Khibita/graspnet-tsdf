""" Tarea 2b: comprueba que la nube de entrada (N puntos) y el TSDF estan alineados.

    Usa GraspNetDatasetV2, asi que nube, augmentation (A), T_cam2table y volumen son exactamente los que recibe el modelo.
    La nube (frame de camara aumentado) se pasa a la mesa con T_cam2table y se dibuja junto a la superficie del TSDF
    (extractor de Open3D). Colores:   AZUL = superficie del TSDF sin punto de la nube cerca
                                      ROJO = punto de la nube sin superficie del TSDF cerca
                                      MORADO = coinciden (a menos de --thr, 8 mm por defecto)
    Si la alineacion es buena, casi todo lo que ve la nube sale morado. La superficie azul que queda es lo que el TSDF
    conoce y esta vista no ve (otras camaras), y es normal.

    Ver una vista:
      python visualize_alignment.py --dataset_root ../../dataset --tsdf_root ../../tsdf --scene 0 --frame 0
      ... --augment --seed 3            # con la augmentation del entrenamiento
      ... --augment --seed 3 --wrong    # CONTROL NEGATIVO: T_i sin deshacer la augmentation (debe verse desalineado)
      ... --frame 0,40,120              # varias vistas a la vez (nubes juntas)
      ... --thr 0.006 --show_mesh       # umbral de coincidencia / dibujar tambien la malla gris
      ... --out_dir ../../align_out --no_vis     # guarda mesh.ply y nube.ply (para verlos en otra maquina)

    Informe numerico (sin ventana) de todos los casos: sin augmentation, con augmentation (6 semillas) y control negativo,
    en las vistas 0, 40 y 120:
      python visualize_alignment.py --dataset_root ../../dataset --tsdf_root ../../tsdf --scene 0 --report

    Estadisticas por vista:  conf>0 (puntos dentro de lo observado), mediana de |tsdf|, % con |tsdf|<0.3
    (1 voxel = 4 mm = 0.2 de tsdf). Bien alineado: mediana pequena (~0.1) y % alto; el control negativo debe empeorar mucho.
"""
import os
import sys
import argparse
import numpy as np
from scipy.ndimage import map_coordinates

BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # .../graspnet-baseline/como lo haya nombrado
ROOT_DIR = os.path.dirname(BASE_DIR)                    # .../graspnet-baseline
sys.path.append(os.path.join(ROOT_DIR, 'dataset')) #porque hacer todo esto ?? es que al final este codigo solo es una comprobacion de por medio, no es codigo que se vaya usar

from graspnet_dataset_v2 import GraspNetDatasetV2

PALETTE = [(0.9, 0.2, 0.2), (0.1, 0.4, 0.9), (0.1, 0.7, 0.3), (0.9, 0.6, 0.1)]
CONF_MAX = 8.0


class _Una(GraspNetDatasetV2):
    """ GraspNetDatasetV2 restringido a una escena (el constructor base recorre las 100 o 30 escenas del split). """
    only = 0
    sceneIds = property(lambda self: ['scene_%04d' % self.only], lambda self, v: None)


def sample_tsdf(vol, origin, vox, p_table):
    """ TSDF interpolado trilinealmente en puntos (n,3) de la mesa. Mismo criterio que el muestreador:
        centro del voxel idx en origin + (idx + 0.5) * vox, interpolacion de [w*tsdf, w] y tsdf = a / b. """
    v = vol.astype(np.float32)
    c = ((p_table - origin) / vox - 0.5)[:, ::-1].T                     # (3,n) en orden (z,y,x)
    a = map_coordinates(v[0], c, order=1, mode='constant', cval=0.0)
    b = map_coordinates(v[1], c, order=1, mode='constant', cval=0.0)
    tsdf = np.where(b < 1e-3, 0.0, a / (b + 1e-6))
    return tsdf, np.clip(b / CONF_MAX, 0, 1)


def tsdf_mesh(vol, origin, vox):
    """ Malla con el extractor de Open3D (UniformTSDFVolume cubico, relleno con peso 0). """
    import open3d as o3d
    w = vol[1].astype(np.float64)
    t = np.where(w > 0, vol[0].astype(np.float64) / np.maximum(w, 1e-6), 0.0)
    Z, Y, X = t.shape
    res = max(X, Y, Z)
    raw = np.zeros((res, res, res, 2), np.float64)                      # (X, Y, Z, [tsdf, peso])
    raw[:X, :Y, :Z, 0] = t.transpose(2, 1, 0)
    raw[:X, :Y, :Z, 1] = w.transpose(2, 1, 0)
    v3 = o3d.pipelines.integration.UniformTSDFVolume(
        length=res * vox, resolution=res, sdf_trunc=0.02,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor, origin=np.asarray(origin, np.float64).reshape(3, 1))
    v3.inject_volume_tsdf(o3d.utility.Vector2dVector(raw.reshape(-1, 2)))
    mesh = v3.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color([0.72, 0.72, 0.72])
    return mesh


def describe_A(A):
    flip = A[0, 0] < 0
    ang = np.degrees(np.arctan2(A[2, 1], A[1, 1]))
    return 'flip=%s giro_x=%+.1f deg' % ('si' if flip else 'no', ang)


def get_view(ds, scene, frame, seed, augment, wrong):
    """ Devuelve nube en la mesa (N,3), colores (N,3), T usada (4,4), A (3,3). """
    idx = [i for i, (s, f) in enumerate(zip(ds.scenename, ds.frameid)) if s == scene and f == frame]
    assert len(idx) == 1, 'no encuentro %s frame %d' % (scene, frame)
    ds.augment = augment
    np.random.seed(seed)
    d = ds.get_data(idx[0])
    cloud = d['point_clouds'].astype(np.float64)                        # frame de camara aumentado
    T = d['T_cam2table'].astype(np.float64)
    if wrong:                                                           # T_i sin Aᵀ: ignora la augmentation
        T = ds._load_scene_tsdf(scene)[2][frame].astype(np.float64)
    p = cloud @ T[:3, :3].T + T[:3, 3]
    return p, d['cloud_colors'], T, d['tsdf_volume'], d['tsdf_meta'], ds._A.copy()


def stats(vol, meta, p):
    t, c = sample_tsdf(vol, meta[:3].astype(np.float64), float(meta[3]), p)
    obs = c > 0
    return {'conf>0 %': 100 * obs.mean(), 'med|tsdf|': np.median(np.abs(t[obs])) if obs.any() else float('nan'),
            '|tsdf|<0.3 %': 100 * (obs & (np.abs(t) < 0.3)).mean()}, t, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_root', required=True); ap.add_argument('--tsdf_root', required=True)
    ap.add_argument('--camera', default='realsense'); ap.add_argument('--scene', type=int, default=0)
    ap.add_argument('--frame', default='0', help='una vista o lista separada por comas')
    ap.add_argument('--augment', action='store_true'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--wrong', action='store_true', help='control negativo: no deshace la augmentation')
    ap.add_argument('--thr', type=float, default=0.008, help='distancia (m) para contar como coincidencia')
    ap.add_argument('--show_mesh', action='store_true'); ap.add_argument('--point_size', type=float, default=3.0)
    ap.add_argument('--no_remove_outlier', action='store_true', help='por defecto como en train.py (remove_outlier=True)')
    ap.add_argument('--report', action='store_true'); ap.add_argument('--out_dir', default=None)
    ap.add_argument('--no_vis', action='store_true')
    a = ap.parse_args()

    scene = 'scene_%04d' % a.scene
    _Una.only = a.scene
    ds = _Una(a.dataset_root, [], {}, camera=a.camera, split='train' if a.scene < 100 else 'test_seen',
              load_label=False, remove_outlier=not a.no_remove_outlier, tsdf_root=a.tsdf_root, use_tsdf=True)

    if a.report:
        print('%-28s %-8s %-8s %-10s %-12s %s' % ('caso', 'vista', 'conf>0 %', 'med|tsdf|', '|tsdf|<0.3 %', 'augmentation'))
        for frame in (0, 40, 120):
            cases = [('sin augmentation', 0, False, False)]
            cases += [('con augmentation s=%d' % s, s, True, False) for s in range(6)]
            cases += [('CONTROL --wrong s=%d' % s, s, True, True) for s in range(3)]
            for name, seed, aug, wrong in cases:
                p, _, T, vol, meta, A = get_view(ds, scene, frame, seed, aug, wrong)
                st, _, _ = stats(vol, meta, p)
                print('%-28s %-8d %-8.1f %-10.3f %-12.1f %s' % (name, frame, st['conf>0 %'], st['med|tsdf|'],
                                                               st['|tsdf|<0.3 %'], describe_A(A)))
        return

    import open3d as o3d
    from scipy.spatial import cKDTree
    frames = [int(f) for f in a.frame.split(',')]
    pts, mesh = [], None
    for k, frame in enumerate(frames):
        p, col, T, vol, meta, A = get_view(ds, scene, frame, a.seed + k, a.augment, a.wrong)
        st, t, c = stats(vol, meta, p)
        print('vista %3d | %s%s | conf>0 %.1f %% | med|tsdf| %.3f | |tsdf|<0.3 %.1f %%' % (
            frame, describe_A(A), ' | T SIN Aᵀ (--wrong)' if a.wrong else '', st['conf>0 %'], st['med|tsdf|'], st['|tsdf|<0.3 %']))
        pts.append(p)
        if mesh is None:
            mesh = tsdf_mesh(vol, meta[:3], float(meta[3]))
            origin, vox, shape = meta[:3].astype(np.float64), float(meta[3]), vol.shape[1:]
    cloud = np.concatenate(pts)
    surf = np.asarray(mesh.vertices)                                     # superficie del TSDF (vertices, cada ~4 mm)

    d_c, _ = cKDTree(surf).query(cloud)                                  # nube -> superficie TSDF
    d_s, _ = cKDTree(cloud).query(surf)                                  # superficie TSDF -> nube
    hit_c, hit_s = d_c < a.thr, d_s < a.thr
    print('nube: %.1f %% de los puntos coinciden con el TSDF (a < %.0f mm), mediana de distancia %.1f mm'
          % (100 * hit_c.mean(), a.thr * 1000, 1000 * np.median(d_c)))
    print('TSDF: %.1f %% de su superficie tiene un punto de la nube cerca (el resto lo ven otras camaras)' % (100 * hit_s.mean()))

    RED, BLUE, PURPLE = (0.9, 0.1, 0.1), (0.1, 0.2, 0.95), (0.6, 0.1, 0.8)
    pc = o3d.geometry.PointCloud(); pc.points = o3d.utility.Vector3dVector(cloud)
    pc.colors = o3d.utility.Vector3dVector(np.where(hit_c[:, None], PURPLE, RED))
    ts = o3d.geometry.PointCloud(); ts.points = o3d.utility.Vector3dVector(surf)
    ts.colors = o3d.utility.Vector3dVector(np.where(hit_s[:, None], PURPLE, BLUE))

    if a.out_dir:
        os.makedirs(a.out_dir, exist_ok=True)
        o3d.io.write_point_cloud(os.path.join(a.out_dir, 'nube_%s.ply' % scene), pc)
        o3d.io.write_point_cloud(os.path.join(a.out_dir, 'tsdf_puntos_%s.ply' % scene), ts)
        o3d.io.write_triangle_mesh(os.path.join(a.out_dir, 'mesh_%s.ply' % scene), mesh)
        print('guardado en', os.path.abspath(a.out_dir))
    if not a.no_vis:
        box = o3d.geometry.AxisAlignedBoundingBox(origin, origin + np.array([shape[2], shape[1], shape[0]]) * vox)
        box.color = (0.1, 0.7, 0.1)
        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=(0, 0, 0))   # origen de la mesa
        geoms = [ts, pc, box, axes] + ([mesh] if a.show_mesh else [])
        vis = o3d.visualization.Visualizer()
        if not vis.create_window('nube N (rojo) + TSDF (azul), coinciden = morado  (%s)' % scene):
            raise SystemExit('No hay pantalla (DISPLAY) para abrir la ventana: usa --out_dir <carpeta> --no_vis y mira los .ply en tu ordenador')
        for g in geoms:
            vis.add_geometry(g)
        vis.get_render_option().point_size = a.point_size
        vis.run(); vis.destroy_window()

if __name__ == '__main__':
    main()
