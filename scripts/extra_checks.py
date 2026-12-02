import ast
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'m1'))

if sys.argv[1]=='notebook':
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client.kernelspec import KernelSpecManager
    import json
    kernelroot=ROOT/'.cache/jupyter/kernels/m1-python311'
    kernelroot.mkdir(parents=True,exist_ok=True)
    (kernelroot/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'M1 Python 3.11','language':'python'}))
    os.environ['JUPYTER_PATH']=str(ROOT/'.cache/jupyter')
    os.environ['JUPYTER_RUNTIME_DIR']=str(ROOT/'.cache/jupyter/runtime')
    Path(os.environ['JUPYTER_RUNTIME_DIR']).mkdir(parents=True,exist_ok=True)
    notebook=nbformat.read(ROOT/'m1/Chapter3/02_lane_detection_notebook.ipynb',as_version=4)
    client=NotebookClient(notebook,timeout=120,kernel_name='m1-python311',resources={'metadata':{'path':str(ROOT)}})
    client.execute()
    output_root=Path(os.environ.get('M1_ARTIFACTS',str(ROOT/'artifacts'))).resolve()
    nbformat.write(notebook,output_root/'Chapter3/executed_lane_detection.ipynb')
    print('Executed all',sum(c.cell_type=='code' for c in notebook.cells),'notebook code cells; no errors allowed.')
elif sys.argv[1]=='architectures':
    from m1.runtime import configure_tensorflow
    configure_tensorflow()
    import keras
    import numpy as np
    for chapter,filename in [(4,'01_cnn.py'),(6,'01_cnn_improved.py')]:
        source=ROOT/f'm1/Chapter{chapter}'/filename
        sys.path.insert(0,str(source.parent))
        tree=ast.parse(source.read_text())
        # Import definitions only; this does not execute the training entry point.
        nodes=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef)) and not (isinstance(n,ast.ImportFrom) and n.module=='m1.runtime')]
        ns={'__file__':str(source),'num_classes':10,'x_train':np.zeros((1,28,28,1),np.float32),'QUICK':True}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),ns)
        names=[n.name for n in nodes if isinstance(n,ast.FunctionDef) and (n.name.startswith('create_model_') or n.name in ['Dave2','conv_net','fc_dense_net'])]
        for name in names:
            keras.backend.clear_session()
            if name=='conv_net':
                ns['num_classes']=13;model=ns[name]((32,32,3),36)
            elif name=='fc_dense_net':
                ns['num_classes']=13;model=ns[name]((32,32,3))
            else:
                model=ns[name]()
            shape=tuple(model.inputs[0].shape[1:])
            pred=model(np.zeros((1,*shape),np.float32),training=False).numpy()
            assert np.isfinite(pred).all(),name
            print(f'Forward only Chapter{chapter}/{name}: {shape} -> {pred.shape}',flush=True)
else:
    raise ValueError(sys.argv[1])
