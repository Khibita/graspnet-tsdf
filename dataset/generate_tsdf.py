""" Genera, offline y en CPU (Open3D UniformTSDFVolume), un TSDF por escena

    Salida: <out_root>/<escena>/<camara>/tsdf.npz
        vol         (2, Z, Y, X) float16   canales [w*tsdf, w],  w = min(w, 8),  tsdf normalizado en [-1, 1]
        origin      (3,) float32           esquina mínima del volumen en el FRAME DE LA MESA (metros)
        voxel_size  float
        shape       (3,) int32             (Z, Y, X)

    Ejemplos:
        python generate_tsdf.py --scene 0                  # procesa solo scene_0000
        python generate_tsdf.py --scene scene_0005         # procesa solo scene_0005
        python generate_tsdf.py --num_workers 2            # procesa todas las escenas disponibles
"""
import os
import time
import argparse
import resource
import numpy as np
import scipy.io as scio
from PIL import Image
from multiprocessing import Pool

NUM_VIEWS = 256
W_CLIP = 8.0


def load_scene(scene_dir, camera):
    sdir = os.path.join(scene_dir, camera)
    poses = np.load(os.path.join(sdir, 'camera_poses.npy'))
    align = np.load(os.path.join(sdir, 'cam0_wrt_table.npy'))
    meta = scio.loadmat(os.path.join(sdir, 'meta', '0000.mat'))
    K = meta['intrinsic_matrix'].astype(np.float64)
    factor = float(np.squeeze(meta['factor_depth']))
    return sdir, align @ poses, K, factor


def read_depth(sdir, i):
    return np.ascontiguousarray(np.array(Image.open(os.path.join(sdir, 'depth', '%04d.png' % i))).astype(np.uint16))


def build_scene(scene_dir, camera, a):
    import open3d as o3d

    # 1. Datos de escena y dimensiones del volumen
    sdir, T, K, factor = load_scene(scene_dir, camera)
    vox = a.voxel_size
    lo = np.array(a.box_origin, dtype=np.float64)
    n = np.round(np.array(a.box_size) / vox).astype(int) #dimensiones de la representacion , queremos un rectangulo
    res = int(n.max()) #como o3d solo trabaja los tsdf como cubos haremos un cubo con la dimension mas alta de las 3, despues ya recortaremos en paso 4


    # 2. Inicializar volumen TSDF RECUERDA ES UN CUBO(res³), en frame de la mesa e intrínsecas de cámara
    vol = o3d.pipelines.integration.UniformTSDFVolume(
        length=res * vox, resolution=res, sdf_trunc=a.sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor, origin=lo.reshape(3, 1))
    
    h, w = read_depth(sdir, 0).shape
    intr = o3d.camera.PinholeCameraIntrinsic(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    dummy = o3d.geometry.Image(np.zeros((h, w, 3), np.uint8)) # Open3D 0.13 requiere RGB aunque NoColor esté activo, eh tesla k80 eres mi enemigo


    # 3. Fusionar vistas de profundidad
    for i in range(0, NUM_VIEWS, a.step):
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            dummy, o3d.geometry.Image(read_depth(sdir, i)), depth_scale=factor,
            depth_trunc=a.depth_trunc, convert_rgb_to_intensity=False)
        vol.integrate(rgbd, intr, np.linalg.inv(T[i]))


    # 4. Recortar a las, ponderar canales [w*tsdf, w], para que? estamos cocinando tu confia carlos
    raw = np.asarray(vol.extract_volume_tsdf()).reshape(res, res, res, 2)
    raw = raw[:n[0], :n[1], :n[2]]
    wgt = np.minimum(raw[..., 1], W_CLIP)
    out = np.stack([wgt * raw[..., 0], wgt], axis=0)
    out = np.ascontiguousarray(out.transpose(0, 3, 2, 1)).astype(np.float16)
    return out, lo.astype(np.float32)


def job(args):
    scene, scene_dir, a = args
    out_path = os.path.join(a.out_root, scene, a.camera, 'tsdf.npz') #Generamos la cadena de texto del directorio final
    if os.path.isfile(out_path) and not a.overwrite: #En caso de existir y que el overwrite no este activo cerramos el subproceso
        return scene, 'ya existe jaja salu2', 0.0

    t0 = time.time()
    vol, origin = build_scene(scene_dir, a.camera, a)
    os.makedirs(os.path.dirname(out_path), exist_ok=True) 
    tmp = out_path + '.tmp.npz' 
    np.savez_compressed(tmp, vol=vol, origin=origin, voxel_size=np.float64(a.voxel_size),
                        shape=np.array(vol.shape[1:], np.int32))
    os.replace(tmp, out_path)
    return scene, 'ok forma(Z,Y,X)=%s' % (vol.shape[1:],), time.time() - t0


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    #Directorios y archivos a usar
    ap.add_argument('--dataset_root', default="/workspace/data/dataset/")
    ap.add_argument('--out_root', default="/workspace/data/tsdf/")
    ap.add_argument('--scene', default=None, help='Nombre o numero de escena (ej. 0 o scene_0000). Si se omite, procesa todas.')
    ap.add_argument('--camera', default='realsense')

    #Parametros utiles en la hora de ejecucion
    ap.add_argument('--step', type=int, default=1, help='Define el paso a la hora de coger imagenes')
    ap.add_argument('--num_workers', type=int, default=1)
    ap.add_argument('--overwrite', action='store_true')
    
    #Tsdf parametros, solo nos define la resolucion de la reconstruccion tsdf, te recomiendo no tocar
    ap.add_argument('--voxel_size', type=float, default=0.004)
    ap.add_argument('--sdf_trunc', type=float, default=0.02)
    ap.add_argument('--box_origin', type=float, nargs=3, default=[-0.50, -0.55, -0.04], help='esquina minima de la caja fija (m, frame mesa)')
    ap.add_argument('--box_size', type=float, nargs=3, default=[0.76, 0.72, 0.32], help='tamano de la caja fija (m)')
    ap.add_argument('--depth_trunc', type=float, default=1.5)

    param = ap.parse_args()


    #Dataset
    scenes_base = os.path.join(param.dataset_root, 'scenes')
    if param.scene: #Este caso es para hacer el tsdf de una escena, solo se hace comprobacion si es un numero para ponerlo en formato o si se ha pasado el nombre completo 
        scenes = ['scene_%04d' % int(param.scene) if param.scene.isdigit() else param.scene]
    else: #En caso de no pasar argumento de escena , consideramos rehacer todas las escenas.
        scenes = sorted(d for d in os.listdir(scenes_base) if os.path.isdir(os.path.join(scenes_base, d)))

    info2workers = [(s, os.path.join(scenes_base, s), param) for s in scenes] #la info que necesita cada subprocesos, (name_escena dicc_scena y los parametros)
    #tecnicamente no hace falta pasar param, a cada subproceso pero hay gente que le gusta ejecutar codigo en substimas en windows o MAcos y despues soy yo el "vegano" por ejecutarlo en linux en fin
    t0 = time.time()

    if param.num_workers > 1: #Paralelizado 
        with Pool(param.num_workers) as pool:
            for s, msg, dt in pool.imap_unordered(job, info2workers): #porque unordered? simple nos da igual el orden,el orden son los padres jaja salu2
                print('%s: %s (%.1f s)' % (s, msg, dt), flush=True)
    else:  
        for info in info2workers: #es necesario hacerlo asi ? no, voy a rescribir el codigo para un solo proceso? tampoco
            s, msg, dt = job(info)
            print('%s: %s (%.1f s)' % (s, msg, dt), flush=True)

    print('total %.1f s | memoria máx. (este proceso) %.0f MB' %
          (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    
    for s in scenes[:1]:
        FileRute = os.path.join(param.out_root, s, param.camera, 'tsdf.npz')
        if os.path.isfile(FileRute):
            print('tamaño de %s: %.1f MB' % (FileRute, os.path.getsize(FileRute) / 1e6))