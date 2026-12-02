"""Run inference with every bundled trained model, without legacy bytecode."""
import os
from pathlib import Path
import sys
import tempfile
import json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from m1.runtime import configure_tensorflow
configure_tensorflow()
from m1.models import load_book_model
import keras
results=[]
# A fresh cwd intentionally prevents smoke checkpoints from hiding upstream H5 files.
with tempfile.TemporaryDirectory(prefix='m1-legacy-') as directory:
    os.chdir(directory)
    for chapter,name in [('Chapter5','mnist'),('Chapter6','mnist'),('Chapter6','cifar10'),('Chapter8','behave'),('Chapter9','fc_densenet'),('Chapter9','fc_densenet_bad')]:
        keras.backend.clear_session()
        model=load_book_model(chapter,name)
        shape=tuple(model.inputs[0].shape[1:])
        prediction=model(np.zeros((1,*shape),np.float32),training=False).numpy()
        assert np.isfinite(prediction).all()
        path=Path(directory)/(chapter+'_'+name+'.keras')
        model.save(path)
        restored=keras.models.load_model(path,compile=False)
        actual=restored(np.zeros((1,*shape),np.float32),training=False).numpy()
        assert np.allclose(actual,prediction,rtol=1e-4,atol=1e-5),(chapter,name)
        result={'chapter':chapter,'model':name,'input':shape,'output':prediction.shape,'status':'PASS: real forward + native save/reload equality'}
        results.append(result);print(result,flush=True)
(ROOT/'reports/legacy_model_checks.json').write_text(json.dumps(results,indent=2)+'\n')
