""" Métrica propia: agarres predichos que entran por TSDF negativo.

    Un agarre (centro p, dirección de aproximación a, ambos en el frame de la cámara de entrada)
    entra por la dirección -a: el gripper parte de p - t*a (t>0) y avanza hacia p. Con la
    convención de GraspNet (approaching = -grasp_top_view_xyz) eso es p + t*v_j.
        center_neg: TSDF(p) < -thr y observado
        path_neg:   algún punto p - t*a, t∈(0, max_dist], con TSDF < -thr y observado
                    (el gripper pasa por detrás de una superficie = dentro de un objeto)
    El TSDF es el de las 6 vistas fusionadas; se mide igual para baseline y modelo con TSDF.
"""
import os
import sys
import numpy as np
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT_DIR, 'models'))
from tsdf_volume import sample_tsdf_points


@torch.no_grad()
def grasp_tsdf_violations(centers, approaching, frame_pose, tsdf, weight, cfg,
                          thr=0.3, max_dist=0.04, step=0.004, min_weight=0.5):
    """ centers, approaching: (G,3) tensores en el frame de la cámara de entrada (sin augmentation).
        frame_pose (4,4); tsdf, weight (X,Y,Z). Devuelve dict con máscaras bool (G,). """
    G = centers.shape[0]
    if G == 0:
        z = torch.zeros(0, dtype=torch.bool, device=centers.device)
        return {'center_neg': z, 'path_neg': z}
    R, t = frame_pose[:3, :3], frame_pose[:3, 3]
    ts = torch.arange(0, max_dist + 1e-9, step, device=centers.device)            # incluye t=0 (el centro)
    pts = centers.unsqueeze(1) - ts.view(1, -1, 1) * approaching.unsqueeze(1)    # (G,T,3)
    pts = pts.view(-1, 3) @ R.t() + t
    val, w = sample_tsdf_points(tsdf[None], weight[None], pts[None], cfg)
    neg = ((val[0] < -thr) & (w[0] >= min_weight)).view(G, -1)
    return {'center_neg': neg[:, 0], 'path_neg': neg.any(dim=1)}


@torch.no_grad()
def stage1_violation_rate(end_points, cfg, seed_mask=None, **kw):
    """ Proxy barato en entrenamiento/validación: fracción de seeds (opcionalmente solo los de
        seed_mask (B,M) bool) cuya vista top-1 entra por TSDF negativo. Usa end_points['tsdf_volume']. """
    tsdf, weight = end_points['tsdf_volume']
    A = end_points['aug_mat']
    out = {'center_neg': [], 'path_neg': []}
    for b in range(tsdf.shape[0]):
        c = end_points['fp2_xyz'][b] @ A[b]                      # deshace la augmentation (A^T p)
        a = -end_points['grasp_top_view_xyz'][b] @ A[b]
        v = grasp_tsdf_violations(c, a, end_points['frame_pose'][b], tsdf[b], weight[b], cfg, **kw)
        for k in out:
            m = v[k] if seed_mask is None else v[k][seed_mask[b]]
            out[k].append(m.float())
    return {k: torch.cat(v).mean() for k, v in out.items()}
