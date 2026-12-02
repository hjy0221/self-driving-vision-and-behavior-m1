"""Check material outputs and numerical invariants after sequential execution."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
ART=Path(__import__('os').environ.get('M1_ARTIFACTS',str(ROOT/'artifacts')))
checks={}
for chapter,names in {
 1:['out_images/flip.jpg','out_images/blur.jpg','out_images/gamma.jpg','out_images/hog_ped.jpg','out_calibration/calib_chess.png','out_calibrated/DSC_3657.JPG'],
 7:['traffic.keras'],8:['behave.keras','offline_steering.json'],
 9:['fc_densenet.keras'],10:['offline_pid.csv'],11:['offline_map.npz','offline_occupancy.png'],
}.items():
    for name in names:
        path=ART/f'Chapter{chapter}'/name
        assert path.is_file() and path.stat().st_size>0,path
        if path.suffix.lower() in ['.jpg','.png']:
            image=cv2.imread(str(path));assert image is not None and image.size>0,path
        checks[str(path.relative_to(ART))]=path.stat().st_size
cap=cv2.VideoCapture(str(ART/'Chapter3/video-sd-out.mp4'))
assert cap.isOpened()
frames=0
while True:
    ok,frame=cap.read()
    if not ok: break
    assert frame.shape==(600,1024,3),frame.shape
    frames+=1
cap.release();assert frames>=30,frames
checks['decoded_lane_video_frames']=frames
prepared=list((ART/'Chapter8/dataset_out').rglob('*.jpg'))
assert len(prepared)==8180,len(prepared)
from m1.Chapter8.behavioral import expand_name
for original in prepared[::max(1,len(prepared)//32)]:
    if original.stem.endswith('_ORIG'):
        seq,camera,steer,throttle,brake,kind=expand_name(str(original))
        mirrors=list(original.parent.glob(original.stem.rsplit('_',4)[0]+'*_MIRROR.jpg'))
        # Pair by sequence and camera. Steering must invert under mirroring.
        mirrors=[p for p in mirrors if expand_name(str(p))[:2]==(seq,camera)]
        assert len(mirrors)==1,(original,mirrors)
        assert abs(expand_name(str(mirrors[0]))[2]+steer)<1e-9
checks['prepared_driving_images']=len(prepared)
from m1.Chapter9.segmentation import convert_to_segmentation_label,convert_from_segmentation_label
raw=np.zeros((1,13,3),np.uint8);raw[0,:,2]=np.arange(13)
labels=convert_to_segmentation_label(raw,13)
assert np.all(labels.sum(axis=-1)==1)
assert np.array_equal(convert_from_segmentation_label(labels)[0],raw)
checks['segmentation_labels']='13-class label roundtrip passed'
from m1.Chapter2.fakeSerial import Serial
serial=Serial();assert serial.write(b'test')==4
assert serial.read(1)==b'W'
serial.read(1000);assert serial.readline()==b''
serial.close()
try: serial.write(b'x')
except OSError: pass
else: raise AssertionError('Closed serial port accepted write')
checks['serial']='bytes IO, exhausted buffer and closed-port checks passed'
notebook=json.loads((ART/'Chapter3/executed_lane_detection.ipynb').read_text())
cells=[c for c in notebook['cells'] if c['cell_type']=='code']
assert all(c['execution_count'] is not None for c in cells)
assert not any(o['output_type']=='error' for c in cells for o in c['outputs'])
checks['executed_notebook_cells']=len(cells)
(ROOT/'reports/output_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks,indent=2))
