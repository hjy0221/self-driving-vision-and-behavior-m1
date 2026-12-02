"""Exercise real ROS1 bag IO with a generated PointCloud2 fixture.

This verifies format/endian/padding, not an actual Ouster sensor recording.
"""
import importlib.util
from pathlib import Path
import sys
import tempfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rosbags.rosbag1 import Writer
from rosbags.typesys import Stores, get_typestore
from dataclasses import fields
spec=importlib.util.spec_from_file_location('offline_mapping',ROOT/'m1/Chapter11/02_offline_mapping.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
types=get_typestore(Stores.ROS1_NOETIC)
Time=types.types['builtin_interfaces/msg/Time']
Header=types.types['std_msgs/msg/Header']
PointField=types.types['sensor_msgs/msg/PointField']
Cloud=types.types['sensor_msgs/msg/PointCloud2']
with tempfile.TemporaryDirectory(prefix='m1-bag-') as directory:
    path=Path(directory)/'fixture.bag'
    with Writer(path) as writer:
        conn=writer.add_connection('/os_cloud_node/points','sensor_msgs/msg/PointCloud2',typestore=types)
        for i in range(3):
            xyz=np.column_stack([np.arange(12,dtype=np.float32)*0.1+i*0.01,np.zeros(12),np.ones(12)*0.2]).astype('>f4')
            # Two organized rows, each with 8 bytes of padding.
            raw=b''.join(xyz[j:j+6].tobytes()+bytes(8) for j in [0,6])
            cloud=Cloud(header=Header(seq=i,stamp=Time(sec=i,nanosec=0),frame_id='os_sensor'),
                height=2,width=6,fields=[PointField(name=n,offset=k*4,datatype=7,count=1) for k,n in enumerate(['x','y','z'])],
                is_bigendian=True,point_step=12,row_step=80,data=np.frombuffer(raw,np.uint8),is_dense=True)
            writer.write(conn,i*1_000_000_000,types.serialize_ros1(cloud,'sensor_msgs/msg/PointCloud2'))
    scans,truth=module.read_bag(path,'/os_cloud_node/points',3)
    assert len(scans)==3 and all(s.shape==(12,2) for s in scans)
    assert np.isclose(scans[0][-1,0],1.1)
    assert np.isclose(scans[2][0,0],0.02)
    assert truth is None
    print('PASS: generated ROS1 PointCloud2 fixture, 3 scans, big endian, organized rows with padding. Real Ouster bag remains untested.')
