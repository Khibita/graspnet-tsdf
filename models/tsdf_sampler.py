""" Muestreador de regiones vecinas del TSDF (Tarea 3 de TSDF_INTEGRATION_PROMPT.md). Sin parametros.

    Para cada semilla s (frame de camara aumentado) toma un cubo 3x3x3 de 27 regiones de centros s + o,
    o in {-d, 0, +d}^3, con los ejes del frame de CAMARA. Cada region es el TSDF interpolado
    trilinealmente en su centro (no un voxel concreto) y da dos valores:
        tsdf  en [-1, 1]  (0 superficie, > 0 espacio libre, < 0 interior)
        conf  en [0, 1]   (peso de fusion / conf_max; distingue superficie de desconocido)

    Volumen: (B, 2, Z, Y, X), canales [w*tsdf, w] con w ya recortado a conf_max (generate_tsdf.py).
    Se interpolan los dos canales y despues:  tsdf = a / (b + 1e-6)  (0 donde b < 1e-3),  conf = clamp(b/conf_max, 0, 1)
    Fuera del volumen, padding 'zeros' da b = 0 -> conf = 0.

    Convencion de voxels (medida): el centro del voxel idx esta en origin + (idx + 0.5) * voxel_size.
    Con F.grid_sample(align_corners=False) el centro del pixel i esta en (2i+1)/N - 1, asi que la coordenada
    normalizada es 2 * ((p - origin) / voxel_size) / N - 1, que es coherente con esa convencion.

    Orden de las 27 regiones: for i in (-1,0,1) for j in (-1,0,1) for k in (-1,0,1), offset (i,j,k)*d en (x,y,z).
    Salida: (B, 54, M) = concat([tsdf (B,27,M), conf (B,27,M)], dim=1).
"""
import itertools
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TSDFNeighborSampler(nn.Module):
    def __init__(self, region_spacing=0.01, conf_max=8.0):
        super().__init__()
        self.region_spacing = float(region_spacing)
        self.conf_max = float(conf_max)
        offs = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=np.float32) * self.region_spacing
        self.register_buffer('offsets', torch.from_numpy(offs))        # (27, 3), indice 13 = centro

    def forward(self, seed_xyz, vol, meta, T):
        """ seed_xyz (B,M,3) frame de camara aumentado; vol (B,2,Z,Y,X); meta (B,4)=[ox,oy,oz,voxel]; T (B,4,4)
            camara aumentada -> mesa. Devuelve (B, 54, M). """
        B, M, _ = seed_xyz.shape
        vol = vol.float()
        Z, Y, X = vol.shape[2:]
        pts = seed_xyz.unsqueeze(2) + self.offsets.view(1, 1, 27, 3)                       # (B,M,27,3) camara
        R, t = T[:, :3, :3], T[:, :3, 3]
        pts = torch.matmul(pts.view(B, M * 27, 3), R.transpose(1, 2)) + t.unsqueeze(1)    # (B,M*27,3) mesa
        origin = meta[:, :3].view(B, 1, 3).to(pts.dtype)
        voxel = meta[:, 3].view(B, 1, 1).to(pts.dtype)
        idx = (pts - origin) / voxel                                                       # (x,y,z) en voxels desde el borde
        dims = pts.new_tensor([X, Y, Z]).view(1, 1, 3)
        grid = 2.0 * idx / dims - 1.0                                                      # ultimo eje (x,y,z) <-> (W,H,D)=(X,Y,Z)
        out = F.grid_sample(vol, grid.view(B, M, 27, 1, 3), mode='bilinear',
                            padding_mode='zeros', align_corners=False)                     # (B,2,M,27,1)
        a, b = out[:, 0, :, :, 0], out[:, 1, :, :, 0]                                      # (B,M,27)
        tsdf = a / (b + 1e-6)
        tsdf = torch.where(b < 1e-3, torch.zeros_like(tsdf), tsdf)
        conf = torch.clamp(b / self.conf_max, 0.0, 1.0)
        return torch.cat([tsdf.transpose(1, 2), conf.transpose(1, 2)], dim=1)              # (B,54,M)
