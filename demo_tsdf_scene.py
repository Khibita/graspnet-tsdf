"""TSDF de una escena, siguiendo el tutorial "RGBD integration" de Open3D.
 
    python demo_tsdf_scene.py
    python demo_tsdf_scene.py /workspace/data/dataset/scenes/scene_0003/kinect
"""
import os
import argparse
import numpy as np
import scipy.io as scio
import open3d as o3d
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sdir', nargs='?', default='/workspace/data/dataset/scenes/scene_0000/realsense')
    sdir = ap.parse_args().sdir
    print('escena:', sdir)
 
    poses = np.load(os.path.join(sdir, 'camera_poses.npy'))      # cámara i -> cámara 0
    align = np.load(os.path.join(sdir, 'cam0_wrt_table.npy'))    # cámara 0 -> mesa
    meta = scio.loadmat(os.path.join(sdir, 'meta', '0000.mat'))
    K = meta['intrinsic_matrix']
    factor = float(np.squeeze(meta['factor_depth']))
 
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=0.002,
        sdf_trunc=0.02,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
 
    for i in range(len(poses)):
        if i%10==0: print('Integrando imagen %d/%d' % (i + 1, len(poses)))
        color = o3d.io.read_image(os.path.join(sdir, 'rgb', '%04d.png' % i))
        depth = o3d.io.read_image(os.path.join(sdir, 'depth', '%04d.png' % i))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color, depth, depth_scale=factor, depth_trunc=2.0, convert_rgb_to_intensity=False)
        h, w = np.asarray(depth).shape
        intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        volume.integrate(rgbd, intrinsic, np.linalg.inv(align @ poses[i]))
 
    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    o3d.visualization.draw_geometries([mesh])
 
 
if __name__ == '__main__':
    main()
 