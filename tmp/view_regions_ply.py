""" Abre los .ply de visualize_regions.py: rojo = nube M (semillas), amarillo = semilla elegida, verde = sus 300 centros
    de region, azul (si se guardo con --con_tsdf) = superficie del TSDF.

    python view_regions_ply.py --dir ../work/align_out
    python view_regions_ply.py --dir ../work/align_out --solo 2 3        # solo la semilla (2) y sus 300 centros (3)
    (0 = tsdf, 1 = nube M, 2 = semilla, 3 = centros)
"""
import argparse
import glob
import os
import open3d as o3d

ap = argparse.ArgumentParser()
ap.add_argument('--dir', required=True)
ap.add_argument('--point_size', type=float, default=3.0)
ap.add_argument('--solo', type=int, nargs='*', default=None, help='que capas mostrar (0 tsdf, 1 nube M, 2 semilla, 3 centros)')
a = ap.parse_args()

files = sorted(glob.glob(os.path.join(a.dir, 'regiones_*.ply')))
files = [f for f in files if a.solo is None or int(os.path.basename(f).split('_')[1]) in a.solo]
assert files, 'no hay regiones_*.ply en %s' % a.dir
print('\n'.join(os.path.basename(f) for f in files))
geoms = [o3d.io.read_point_cloud(f) for f in files]
geoms.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=(0, 0, 0)))   # origen de la mesa

vis = o3d.visualization.Visualizer()
vis.create_window('regiones: rojo nube M, amarillo semilla, verde 300 centros')
for g in geoms:
    vis.add_geometry(g)
vis.get_render_option().point_size = a.point_size
vis.run()
vis.destroy_window()
