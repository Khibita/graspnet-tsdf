""" GraspNetDataset + TSDF por escena (Tarea 2 de TSDF_INTEGRATION_PROMPT.md).

    No modifica graspnet_dataset.py: es una subclase. Con use_tsdf=False se comporta igual que GraspNetDataset.

    Con use_tsdf=True, get_data_label y get_data devuelven ademas:
        tsdf_volume   (2, Z, Y, X) float16   canales [w*tsdf, w] (forma fija de la caja: 2, 80, 180, 190)
        tsdf_meta     (4,) float32           [ox, oy, oz, voxel_size]  (esquina minima del volumen, frame de la mesa)
        T_cam2table   (4, 4) float32         T_i @ blockdiag(A^T, 1): del frame de camara AUMENTADO al de la mesa
    donde T_i = cam0_wrt_table @ camera_poses[frame] y A es la matriz 3x3 de la augmentation
    (nube aumentada = A @ nube_camara; identidad si no hay augmentation).

    Los .npz salen de dataset/generate_tsdf.py: <tsdf_root>/<escena>/<camara>/tsdf.npz.
    Ninguna clave nueva contiene la palabra 'list'. collate_fn no hace falta tocarlo.
"""
import os
import sys
from collections import OrderedDict

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)
from graspnet_dataset import GraspNetDataset, load_grasp_labels, collate_fn  # noqa: F401  (se reexportan)


class GraspNetDatasetV2(GraspNetDataset):
    def __init__(self, *args, tsdf_root=None, use_tsdf=False, tsdf_cache_size=4, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_tsdf = use_tsdf
        self.tsdf_root = tsdf_root
        self.tsdf_cache_size = tsdf_cache_size
        self._tsdf_cache = OrderedDict()        # LRU pequena por escena (una por proceso de DataLoader)
        self._A = np.eye(3)
        if use_tsdf:
            assert tsdf_root is not None, 'use_tsdf=True necesita tsdf_root'

    # ---------- augmentation: mismo sorteo que GraspNetDataset.augment_data, pero guardando A ----------
    def augment_data(self, point_clouds, object_poses_list):
        from data_utils import transform_point_cloud
        A = np.eye(3)
        # Flipping along the YZ plane
        if np.random.random() > 0.5:
            flip_mat = np.array([[-1, 0, 0],
                                 [ 0, 1, 0],
                                 [ 0, 0, 1]])
            point_clouds = transform_point_cloud(point_clouds, flip_mat, '3x3')
            for i in range(len(object_poses_list)):
                object_poses_list[i] = np.dot(flip_mat, object_poses_list[i]).astype(np.float32)
            A = flip_mat @ A
        # Rotation along up-axis/Z-axis
        rot_angle = (np.random.random() * np.pi / 3) - np.pi / 6  # -30 ~ +30 degree
        c, s = np.cos(rot_angle), np.sin(rot_angle)
        rot_mat = np.array([[1, 0, 0],
                            [0, c, -s],
                            [0, s, c]])
        point_clouds = transform_point_cloud(point_clouds, rot_mat, '3x3')
        for i in range(len(object_poses_list)):
            object_poses_list[i] = np.dot(rot_mat, object_poses_list[i]).astype(np.float32)
        A = rot_mat @ A                                 # nube aumentada = rot @ flip @ nube_camara
        self._A = A
        return point_clouds, object_poses_list

    # ---------- TSDF ----------
    def _load_scene_tsdf(self, scene):
        if scene in self._tsdf_cache:
            self._tsdf_cache.move_to_end(scene)
            return self._tsdf_cache[scene]
        f = os.path.join(self.tsdf_root, scene, self.camera, 'tsdf.npz')
        if not os.path.isfile(f):
            raise FileNotFoundError('falta %s: ejecuta dataset/generate_tsdf.py para esa escena' % f)
        with np.load(f) as z:
            vol = z['vol']                                           # (2, Z, Y, X) float16
            meta = np.concatenate([z['origin'].astype(np.float32),
                                   np.array([float(z['voxel_size'])], np.float32)])
        sdir = os.path.join(self.scene_dirs[scene], self.camera)
        T_all = (np.load(os.path.join(sdir, 'cam0_wrt_table.npy')) @ np.load(os.path.join(sdir, 'camera_poses.npy')))
        entry = (vol, meta, T_all.astype(np.float32))
        self._tsdf_cache[scene] = entry
        if len(self._tsdf_cache) > self.tsdf_cache_size:
            self._tsdf_cache.popitem(last=False)
        return entry

    def _tsdf_data(self, index):
        scene = self.scenename[index]
        vol, meta, T_all = self._load_scene_tsdf(scene)
        B = np.eye(4, dtype=np.float32)
        B[:3, :3] = self._A.T                                        # aumentado -> camara original
        return {'tsdf_volume': vol,
                'tsdf_meta': meta.copy(),
                'T_cam2table': (T_all[self.frameid[index]] @ B).astype(np.float32)}

    def get_data_label(self, index):
        self._A = np.eye(3)
        ret = super().get_data_label(index)      # si augment=True, augment_data deja la matriz en self._A
        if self.use_tsdf:
            ret.update(self._tsdf_data(index))
        return ret

    def get_data(self, index, return_raw_cloud=False):
        self._A = np.eye(3)
        ret = super().get_data(index, return_raw_cloud)
        if self.use_tsdf and not return_raw_cloud:
            ret.update(self._tsdf_data(index))
        return ret
