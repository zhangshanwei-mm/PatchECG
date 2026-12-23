"""Use original PM inference and preserve continuous scores. All outputs under PM."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import patchecg_paths as paths
import json, hashlib, os, time
import numpy as np
import torch
import pandas as pd
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("method", choices=["Ours", "BRITS", "GRU-D"])
    parser.add_argument("--model-root", type=Path, help="Parent of model/ or of the selected PatchECG variant")
    parser.add_argument("--variant", default="net1d_optimized")
    args = parser.parse_args()
    PM = paths.OUTPUT / 'revision/PM'
    ROOT = paths.PROJECT
    device=torch.device(args.device)
    m=args.method
    output=PM/'table'/m
    work=PM/'method'/m
    work.mkdir(parents=True,exist_ok=True)
    output.mkdir(parents=True,exist_ok=True)
    weights=[]
    if m=='Ours':
        base=args.model_root or paths.CHECKPOINTS
        src=paths.SRC / 'training'
        weights=[base/f'{args.variant}/model/{k}fold/checkpoint_30.pth' for k in range(1,6)]
        sources=['evaluate_net1d_optimized.py']
    elif m=='BRITS':
        base=args.model_root or paths.BASELINE_MODELS / 'brits'
        src=paths.BASELINE / 'brits/src'
        weights=[base/f'model/multilabel/fold{k}/best.pt' for k in range(1,6)]
        sources=['evaluate.py','constants.py','pm_data.py','model.py','data.py','metrics.py']
    elif m=='GRU-D':
        base=args.model_root or paths.BASELINE_MODELS / 'grud'
        src=paths.BASELINE / 'grud'
        weights=[base/f'model/subclasses/grud_fold{k}.pt' for k in range(1,6)]
        sources=['evaluate.py','config.py','external_data.py','model.py','metrics.py','data_utils.py']
    else: raise ValueError(m)
    sys.path.insert(0,str(src))
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    info=dict(torch=torch.__version__,method=m,started=time.strftime('%F %T'),
              source=str(src),checkpoint_sha256={str(p):digest(p) for p in weights},
              script_sha256={name:digest(src/name) for name in sources},device=os.environ.get('CUDA_VISIBLE_DEVICES', 'default'))
    (work/'run.json').write_text(json.dumps(info,indent=2)+'\n')
    if m=='Ours':
        import evaluate_net1d_optimized as ev
        prep=ev.prepare_external_dataset
        save=ev.save_auroc_outputs
        state={}
        def capture(*a,**kw):
            out=prep(*a,**kw)
            state['records']=out[0]
            return out
        def save_predictions(labels,scores,fold,*a,**kw):
            records=state['records']
            np.savez_compressed(output/f'fold{fold}_predictions.npz',labels=labels.astype(np.uint8),scores=scores,
              classes=np.array(ev.LABELS),signal_key=records.signal_key.to_numpy(dtype=str),
              ptb_ecg_id=records.ptb_ecg_id.to_numpy(dtype=int))
            return save(labels,scores,fold,*a,**kw)
        ev.prepare_external_dataset=capture
        ev.save_auroc_outputs=save_predictions
        sys.argv=[ev.__file__,'--encoder-type','net1d','--checkpoint-pattern',
           str(base/args.variant/'model/{fold}fold/checkpoint_30.pth'),
           '--reference-src',str(paths.MODELS),'--image-dir',str(output/'image'),
           '--table-dir',str(output),'--method-name','Ours-Net1D-v2-tuned','--normalization','auto',
           '--mask-rule','all','--device',str(device),'--batch-size','16','--num-workers','0']
        info['args']=sys.argv
        ev.main()
    elif m=='BRITS':
        import evaluate as ev
        ev.CACHE_DIR=work/'cache'
        sys.argv=[ev.__file__,'--target','pm','--result-root',str(output),'--model-root',str(base/'model'),
            '--device',str(device),'--batch-size','512','--num-workers','0','--force-pm-cache']
        info['args']=sys.argv
        ev.main()
    elif m=='GRU-D':
        import config
        config.ROOT_DIR=PM
        config.MODEL_DIR=base/"model"
        config.RESULT_DIR=output
        import evaluate as ev
        assert ev.RESULT_DIR==output and ev.MODEL_DIR==base/'model'
        info['args']={'modes':['pm'],'batch_size':128,'num_workers':0,'folds':[1,2,3,4,5]}
        for fold in range(1,6):
            model,checkpoint,path=ev.load_model('subclasses',fold,device)
            ev.evaluate_pm(fold,model,checkpoint,device,128,0)
            del model,checkpoint
            if device.type=='cuda':torch.cuda.empty_cache()
    info['completed']=time.strftime('%F %T')
    (work/'run.json').write_text(json.dumps(info,indent=2)+'\n')
    print('COMPLETE',m)


if __name__ == "__main__":
    main()
