"""Run the existing eva_PM code with its own defaults. Save the otherwise
in-memory final weights and test predictions, without changing training."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import patchecg_paths as paths
import os, time, json, hashlib, importlib
import numpy as np, torch, pandas as pd
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("method", choices=["SimMTM", "Medformer", "TimeXer"])
    parser.add_argument("fold", type=int, choices=range(1, 6))
    args = parser.parse_args()
    PM = paths.OUTPUT / 'revision/PM'
    ROOT = paths.PROJECT
    group=args.method
    fold=args.fold
    assert fold in range(1,6) and group in ('Medformer','TimeXer','SimMTM')
    is_sim=group=='SimMTM'
    m='SimMTM-Zero' if is_sim else group
    project=ROOT/'baseline'/(group+'-main')
    if is_sim:
        project=project/'SimMTM_Classification'
    src=project/'eva_PM/code'
    dest=PM/'method'/m/f'fold{fold}'
    dest.mkdir(exist_ok=True,parents=True)
    sys.path.insert(0,str(src))
    module=importlib.import_module('train_evaluate_pmcardio')
    util=importlib.import_module('pm_common')
    sys.argv=[str(src/'train_evaluate_pmcardio.py'),'--fold',str(fold),'--project-root',str(project),
              '--output-root',str(PM/'table'/m),'--device',args.device]
    args=module.parse_args()
    print('Original PM entry point',src,'args',vars(args),flush=True)
    records=util.validate_and_select_signal_rows(pd.read_csv(args.data_csv))
    manifest=dict(source=str(src),method=group,torch=torch.__version__,device=os.environ.get('CUDA_VISIBLE_DEVICES', 'default'),
                  fold=fold,args=vars(args),started=time.strftime('%F %T'),script_hashes={
                  p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in src.glob('*.py')})
    (dest/'run.json').write_text(json.dumps(manifest,default=str,indent=2)+'\n')
    original_save=module.save_auroc_outputs
    original_predict=module.predict
    saved=False
    def predict_and_save(*a,**kw):
        nonlocal saved
        if not saved:
            state={'model_state':a[0].state_dict(),'fold':fold,'config':{k:str(v) for k,v in vars(args).items()}}
            if is_sim:
                state['classifier_state']=a[1].state_dict()
            torch.save(state,dest/'final.pt.tmp')
            (dest/'final.pt.tmp').replace(dest/'final.pt')
            saved=True
        return original_predict(*a,**kw)
    def save_with_scores(labels,scores,k,output_root,method,dpi):
        assert k==fold and labels.shape==scores.shape==(700,23) and np.isfinite(scores).all()
        model=({'zero':'SimMTM-Zero','knn':'SimMTM-KNN','saits':'SimMTM-SAITS'}[output_root.name] if is_sim else group)
        table=PM/'table'/model
        table.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(table/f'fold{k}_predictions.npz',labels=labels.astype(np.uint8),scores=scores,
            signal_key=records.signal_key.to_numpy(dtype=str),ptb_ecg_id=records.ptb_ecg_id.to_numpy(dtype=int),
            classes=np.array(util.LABELS))
        if is_sim and model!=m:
            target=PM/'method'/model/f'fold{k}'
            target.mkdir(exist_ok=True,parents=True)
            (target/'shared_classifier.json').write_text(json.dumps(dict(trained_with=m,
                    classifier=str((dest/'final.pt').relative_to(PM)),source=str(src),imputation=output_root.name),indent=2)+'\n')
        return original_save(labels,scores,k,table,method,dpi)
    module.predict=predict_and_save
    module.save_auroc_outputs=save_with_scores
    module.main()
    assert saved
    manifest['completed']=time.strftime('%F %T')
    manifest['weights_sha256']=hashlib.sha256((dest/'final.pt').read_bytes()).hexdigest()
    (dest/'run.json').write_text(json.dumps(manifest,default=str,indent=2)+'\n')
    print('COMPLETE',group,fold,flush=True)


if __name__ == "__main__":
    main()
