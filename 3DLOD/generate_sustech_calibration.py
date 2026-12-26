#!/usr/bin/env python3
"""Generate SUSTechPOINTS front.json from exported CameraInfo and static TF.
Fails safely if a static LiDAR->camera optical-frame path is unavailable.
"""
import argparse, json
from collections import deque
from pathlib import Path
import numpy as np

def matrix(tf):
    x,y,z,w = map(float, tf['quaternion_xyzw'])
    n=np.linalg.norm([x,y,z,w]);
    if n < 1e-10: raise ValueError('Zero quaternion')
    x,y,z,w=np.array([x,y,z,w])/n
    R=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    T=np.eye(4);T[:3,:3]=R;T[:3,3]=tf['translation_xyz'];return T

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',required=True,type=Path,help='SUSTechPOINTS data root containing segment_XX')
    ap.add_argument('--segments',nargs='+',type=int,default=None)
    ap.add_argument('--camera-frame',default='zed2i_left_camera_optical_frame')
    ap.add_argument('--lidar-frame',help='Override LiDAR frame from frames.json')
    ap.add_argument('--overwrite',action='store_true')
    args=ap.parse_args()
    scenes=[args.data/f'segment_{i:02d}' for i in args.segments] if args.segments else sorted(args.data.glob('segment_*'))
    for scene in scenes:
        meta=scene/'metadata'
        try:
            infos=json.loads((meta/'camera_info.json').read_text()); frames=json.loads((meta/'frames.json').read_text()); tfs=json.loads((meta/'tf_static.json').read_text())
            if not infos or not frames: raise ValueError('Missing camera_info or frames')
            lidar=(args.lidar_frame or frames[0]['lidar_frame']).lstrip('/')
            cam=args.camera_frame.lstrip('/')
            info=next((v for v in infos if v['frame_id']==cam),None)
            if info is None: raise ValueError(f'No CameraInfo for {cam}; available: {sorted({v["frame_id"] for v in infos})}')
            # CameraInfo P is the rectified intrinsic matrix for image_rect_color.
            P=np.array(info['P'],dtype=float).reshape(3,4)
            K=P[:,:3]
            if abs(np.linalg.det(K))<1e-10: raise ValueError('Invalid projection matrix')
            graph={}
            for tf in tfs:
                parent,child=tf['parent'].lstrip('/'),tf['child'].lstrip('/')
                T=matrix(tf) # parent <- child
                graph.setdefault(child,[]).append((parent,T))
                graph.setdefault(parent,[]).append((child,np.linalg.inv(T)))
            queue=deque([(lidar,np.eye(4),[lidar])]);seen={lidar}; result=None
            while queue:
                node,T_node_lidar,path=queue.popleft()
                if node==cam: result=(T_node_lidar,path);break
                for nxt,T_nxt_node in graph.get(node,[]):
                    if nxt not in seen:
                        seen.add(nxt);queue.append((nxt,T_nxt_node@T_node_lidar,path+[nxt]))
            if result is None:
                raise ValueError(f'No static TF path from {lidar} to {cam}. Available static frames: {sorted(graph)}. Do not substitute an example extrinsic.')
            T,path=result
            target=scene/'calib/camera/front.json';target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists() and not args.overwrite: raise FileExistsError(f'{target} exists (use --overwrite)')
            target.write_text(json.dumps({'extrinsic':T.flatten().tolist(),'intrinsic':K.flatten().tolist()},indent=2)+'\n')
            print(f'{scene.name}: created {target}; TF path: {" -> ".join(path)}; LiDAR frame: {lidar}; camera frame: {cam}; image: {info["width"]}x{info["height"]}')
        except (ValueError,KeyError,FileNotFoundError,FileExistsError) as exc:
            print(f'{scene.name}: SKIPPED: {exc}')
if __name__=='__main__': main()
