""" Abre los .ply de visualize_alignment.py: nube (rojo = sin TSDF cerca, morado = coincide) y TSDF (azul = sin nube cerca).

    python view_alignment_ply.py --dir ../work/align_out                  # los dos
    python view_alignment_ply.py --dir ../work/align_out --only nube      # solo la nube de puntos
    python view_alignment_ply.py --dir ../work/align_out --only tsdf      # solo el TSDF
"""
import argparse
import glob
import os
import open3d as o3d

ap = argparse.ArgumentParser()
ap.add_argument('--dir', required=True)
ap.add_argument('--point_size', type=float, default=3.0)
ap.add_argument('--only', choices=['nube', 'tsdf'], default=None, help='mostrar solo uno')
a = ap.parse_args()

pats = {'tsdf': 'tsdf_puntos_*.ply', 'nube': 'nube_*.ply'}
files = sorted(f for k, p in pats.items() if a.only in (None, k) for f in glob.glob(os.path.join(a.dir, p)))
assert files, 'no hay .ply (tsdf_puntos_*.ply / nube_*.ply) en %s' % a.dir
geoms = [o3d.io.read_point_cloud(f) for f in files]
geoms.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=(0, 0, 0)))   # origen de la mesa

vis = o3d.visualization.Visualizer()
vis.create_window('alignment: ' + ', '.join(os.path.basename(f) for f in files))
for g in geoms:
    vis.add_geometry(g)
vis.get_render_option().point_size = a.point_size
vis.run()
vis.destroy_window()
