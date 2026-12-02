"""Run 2D ICP and occupancy mapping on synthetic scans or decoded PointCloud2."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from m1.runtime import setup
setup(__file__)
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from m1.Chapter11.mapping import apply, reconstruct


def synthetic_scans():
    rng=np.random.default_rng(42)
    landmarks=rng.uniform([-6,-4],[6,4],(1500,2))
    scans=[];truth=[]
    for i in range(20):
        angle=i*0.003
        pose=np.eye(3);pose[:2,:2]=[[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]]
        pose[:2,2]=[0.06*i,0.02*np.sin(i/4)]
        scans.append(apply(landmarks,np.linalg.inv(pose))+rng.normal(0,0.002,landmarks.shape))
        truth.append(pose[:2,2])
    return scans,np.array(truth)


def read_bag(path,topic,maximum):
    from rosbags.highlevel import AnyReader
    scans=[]
    with AnyReader([Path(path)]) as reader:
        connections=[c for c in reader.connections if c.topic==topic and c.msgtype=='sensor_msgs/msg/PointCloud2']
        if not connections:
            raise ValueError(f"No decoded PointCloud2 topic {topic} in the recording")
        for connection,stamp,raw in reader.messages(connections=connections):
            message=reader.deserialize(raw,connection.msgtype)
            fields={f.name:f for f in message.fields}
            if any(name not in fields or fields[name].datatype!=7 for name in ['x','y','z']):
                raise ValueError('Expected FLOAT32 x/y/z PointCloud2 fields')
            dtype=np.dtype({'names':['x','y','z'],'formats':[('>' if message.is_bigendian else '<')+'f4']*3,
                'offsets':[fields[n].offset for n in ['x','y','z']],'itemsize':message.point_step})
            rows=[]
            for row in range(message.height):
                start=row*message.row_step
                points=np.frombuffer(message.data[start:start+message.width*message.point_step],dtype=dtype)
                xyz=np.column_stack([points[n] for n in ['x','y','z']])
                rows.append(xyz)
            xyz=np.concatenate(rows)
            xyz=xyz[np.isfinite(xyz).all(axis=1)]
            xyz=xyz[(xyz[:,2]>-1)&(xyz[:,2]<2)]
            if len(xyz)>=10: scans.append(xyz[::max(1,len(xyz)//5000),:2])
            if len(scans)>=maximum: break
    if len(scans)<2: raise ValueError('Need at least two nonempty scans')
    return scans,None


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--bag',type=Path)
    parser.add_argument('--topic',default='/os_cloud_node/points')
    parser.add_argument('--max-scans',type=int,default=20)
    args=parser.parse_args()
    scans,truth=read_bag(args.bag,args.topic,args.max_scans) if args.bag else synthetic_scans()
    resolution=0.05
    occupancy,origin,trajectory=reconstruct(scans,resolution)
    metrics={'mode':'real decoded PointCloud2 bag' if args.bag else 'synthetic geometry test; not real sensor SLAM',
       'scans':len(scans),'points':sum(map(len,scans)),'occupied_cells':int(np.count_nonzero(occupancy))}
    if truth is not None:
        error=float(np.sqrt(np.mean(np.sum((trajectory-truth)**2,axis=1))))
        assert error<0.05,error
        metrics['trajectory_rmse_m']=error
    assert metrics['occupied_cells']>100
    np.savez_compressed('offline_map.npz',occupancy=occupancy,origin=origin,resolution=resolution,trajectory=trajectory)
    plt.imsave('offline_occupancy.png',occupancy,cmap='gray',origin='lower')
    Path('offline_mapping.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2))

if __name__=='__main__': main()
