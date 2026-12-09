""" Muestreador del TSDF por direccion de aproximacion (Tarea 3, version 2 de TSDF_INTEGRATION_PROMPT_v2.md).

    IDEA EN POCAS PALABRAS
    ----------------------
    ApproachNet puntua, para cada semilla, 300 direcciones de aproximacion posibles. Aqui, para cada semilla s y para
    cada una de esas 300 direcciones v_j, miramos el TSDF en un punto un poco desplazado de la semilla en esa direccion:

        q_j = s + r * v_j          (r = region_radius = 20 mm; no hay region central)

    y preguntamos "que hay en q_j?": espacio libre, superficie, interior de un objeto o zona desconocida. Eso da, por
    semilla, un vector con 300 valores de tsdf (+ 300 de confianza), uno por direccion, en el mismo orden que view_score.

    QUE ES CADA NUMERO
    ------------------
    Cada region (cada q_j) es el TSDF interpolado trilinealmente en ese punto (usa los 8 voxels vecinos) y da:
        tsdf  en [-1, 1]  (0 superficie, > 0 espacio libre, < 0 interior)
        conf  en [0, 1]   (peso de fusion / conf_max; distingue "superficie" de "zona no observada")

    COMO ESTA GUARDADO EL VOLUMEN
    -----------------------------
    vol: (B, 2, Z, Y, X) con canales [w*tsdf, w] y w ya recortado a conf_max (lo hace generate_tsdf.py).
    Se guarda w*tsdf (y no tsdf) para poder interpolar sin que los voxels sin observar (w = 0) contaminen el resultado:
    se interpolan los dos canales y despues se divide:
        a = interp(w*tsdf);  b = interp(w)
        tsdf = a / (b + 1e-6)   (0 donde b < 1e-3)
        conf = clamp(b / conf_max, 0, 1)
    Fuera del volumen, el padding 'zeros' da b = 0 -> conf = 0.

    CONVENCION DE VOXELS (medida): el centro del voxel idx esta en origin + (idx + 0.5) * voxel_size.
    Con F.grid_sample(align_corners=False) el centro del pixel i esta en (2i+1)/N - 1, asi que la coordenada
    normalizada es 2 * ((p - origin) / voxel_size) / N - 1, coherente con esa convencion.

    SALIDA
    ------
    (B, tsdf_channels * V, M). Con 2 canales = concat([tsdf (B,V,M), conf (B,V,M)], dim=1); el canal j de cada bloque
    es la direccion j (template_views[j] = generate_grasp_views(V)[j], igual que view_score de ApproachNet).
    Con tsdf_channels = 1 solo se devuelve el bloque de tsdf.
"""
import os
import sys
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F

# generate_grasp_views vive en utils/loss_utils.py: se importa (no se reimplementa) para tener EXACTAMENTE las mismas
# 300 direcciones y el mismo orden que ApproachNet.
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT_DIR, 'utils'))
from loss_utils import generate_grasp_views


class TSDFDirectionSampler(nn.Module):
    """ Modulo SIN parametros entrenables: solo lee el TSDF. """

    def __init__(self, num_view=300, region_radius=0.02, conf_max=8.0, tsdf_channels=2):
        super().__init__()
        assert tsdf_channels in (1, 2), 'tsdf_channels debe ser 1 (tsdf) o 2 (tsdf, conf)'
        self.num_view = int(num_view)            # V: numero de direcciones (300)
        self.region_radius = float(region_radius)  # r en metros (0.02 = 20 mm)
        self.conf_max = float(conf_max)          # peso a partir del cual conf = 1 (el mismo recorte de generate_tsdf.py)
        self.tsdf_channels = int(tsdf_channels)  # 2: tsdf + conf, 1: solo tsdf
        # Desplazamientos fijos r * v_j, uno por direccion, en el frame de CAMARA. Forma (V, 3).
        # Es un buffer (no un parametro): se mueve con .to(device) pero no se entrena.
        self.register_buffer('offsets', self.region_radius * generate_grasp_views(self.num_view))
        self._warned = False                     # para avisar solo una vez

    @torch.no_grad()                             # no hay gradientes que propagar por el TSDF
    def forward(self, seed_xyz, vol, meta, T):
        """ seed_xyz (B,M,3) semillas en el frame de camara aumentado
            vol      (B,2,Z,Y,X) volumen [w*tsdf, w]
            meta     (B,4) = [ox, oy, oz, voxel_size]: esquina minima del volumen (frame de la mesa) y tamano de voxel
            T        (B,4,4) pasa del frame de camara aumentado al de la mesa
            Devuelve (B, tsdf_channels * V, M). """
        B, M, _ = seed_xyz.shape
        V = self.num_view
        vol = vol.float()                        # el .npz esta en float16; grid_sample trabaja en float32
        Z, Y, X = vol.shape[2:]

        # --- aviso: si las 300 regiones estan muy juntas (menos que un voxel), ven los mismos voxels y sobran ---
        # separacion media entre vecinos en una esfera de 300 puntos ~ 0.205 * r
        if not self._warned:
            self._warned = True
            vox_min = float(meta[:, 3].min())
            if 0.205 * self.region_radius < vox_min:
                warnings.warn('region_radius=%.1f mm: la separacion entre regiones vecinas (~%.1f mm) es menor que el '
                              'voxel (%.1f mm); las regiones seran redundantes' %
                              (self.region_radius * 1000, 0.205 * self.region_radius * 1000, vox_min * 1000))

        # --- paso 1: los 300 puntos q_j = s + r * v_j alrededor de cada semilla (todavia en el frame de camara) ---
        # seed_xyz (B,M,1,3) + offsets (1,1,V,3)  ->  (B,M,V,3)
        pts = seed_xyz.unsqueeze(2) + self.offsets.view(1, 1, V, 3)

        # --- paso 2: pasar esos puntos al frame de la mesa, que es donde esta el TSDF ---
        # p_mesa = R @ q + t   (en fila: q @ R^T + t). Se aplana (M, V) en una sola dimension para hacer un matmul.
        R, t = T[:, :3, :3], T[:, :3, 3]
        pts = torch.matmul(pts.view(B, M * V, 3), R.transpose(1, 2)) + t.unsqueeze(1)    # (B, M*V, 3) en la mesa

        # --- paso 3: coordenadas de voxel continuas ---
        # (p - origen) / voxel_size = cuantos voxels hay desde la esquina minima del volumen hasta el punto, en (x,y,z).
        origin = meta[:, :3].view(B, 1, 3).to(pts.dtype)
        voxel = meta[:, 3].view(B, 1, 1).to(pts.dtype)
        idx = (pts - origin) / voxel

        # --- paso 4: normalizar a [-1, 1] como pide F.grid_sample ---
        # El ultimo eje del grid es (x, y, z) y corresponde a las dimensiones (X, Y, Z) del volumen, que esta
        # almacenado como (C, Z, Y, X). Con align_corners=False esta formula es coherente con "centro del voxel en
        # origin + (idx + 0.5) * voxel_size".
        dims = pts.new_tensor([X, Y, Z]).view(1, 1, 3)
        grid = 2.0 * idx / dims - 1.0

        # --- paso 5: interpolacion trilineal (8 voxels vecinos por punto) de los dos canales a la vez ---
        # El grid se da como (B, M, V, 1, 3) -> salida (B, 2, M, V, 1). Fuera del volumen, 'zeros' da 0 en ambos canales.
        out = F.grid_sample(vol, grid.view(B, M, V, 1, 3), mode='bilinear',
                            padding_mode='zeros', align_corners=False)
        a, b = out[:, 0, :, :, 0], out[:, 1, :, :, 0]                  # a = interp(w*tsdf), b = interp(w); (B, M, V)

        # --- paso 6: recuperar el tsdf real y la confianza ---
        # tsdf = a / b es el promedio ponderado SOLO de los voxels con informacion; si casi no hay peso (b < 1e-3)
        # no hay informacion y se deja en 0 (junto con conf = 0, la red sabe que es "desconocido").
        tsdf = a / (b + 1e-6)
        tsdf = torch.where(b < 1e-3, torch.zeros_like(tsdf), tsdf)
        tsdf = tsdf.transpose(1, 2)                                    # (B, V, M): el canal j = direccion j
        if self.tsdf_channels == 1:
            return tsdf
        conf = torch.clamp(b / self.conf_max, 0.0, 1.0).transpose(1, 2)  # (B, V, M)
        return torch.cat([tsdf, conf], dim=1)                          # (B, 2V, M): primero los 300 tsdf, luego los 300 conf
