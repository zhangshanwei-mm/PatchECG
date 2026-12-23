"""Fit only the five missing SAITS imputers. Reconstructed from archived configuration and fold logs."""
from pathlib import Path
import os,sys,json,time,csv
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import patchecg_paths as paths
sys.path[:0] = [str(paths.SRC / "experiments/missingness"), str(paths.BASELINE / "SAITS-main")]
import exp_common as ec
from ptbxl_reference import load_reference
from modeling.saits import SAITS
def build(dev,fast=False):
    model=SAITS(n_groups=2,n_group_inner_layers=1,d_time=1000,d_feature=12,d_model=256,d_inner=128,n_head=4,d_k=64,d_v=64,dropout=0.1,input_with_mask=True,param_sharing_strategy='inner_group',MIT=True,diagonal_attention_mask=True,device=dev).to(dev)
    if fast:
        blocks=[*model.layer_stack_for_first_block,*model.layer_stack_for_second_block]
        for l in blocks[:-1]:
            a=l.slf_attn.attention
            assert a.dropout.p==0 and a.temperature==8
            a.forward=lambda q,k,v,mask:(torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask.eq(0),dropout_p=0.),None)
    return model

def train(f):
    if not 1 <= f <= 5:
        raise ValueError("Fold must be in 1..5")
    out = paths.OUTPUT / "baseline/SimMTM1000/saits"
    out.mkdir(parents=True, exist_ok=True)
    done=out/f'fold{f}.json'
    assert not done.exists()
    seed=202612140+f
    dev=torch.device('cuda:0')
    torch.cuda.set_per_process_memory_fraction(0.19,0)
    ec.set_seed(seed,deterministic=False)
    torch.backends.cuda.matmul.allow_tf32=True
    a=ec.load_cache()
    _,_,(ids,folds,labels,patients)=load_reference()
    assert np.array_equal(a['ecg_ids'],ids) and np.array_equal(a['folds'],folds)
    tr=np.flatnonzero(~np.isin(folds,[2*f-1,2*f])); va=np.flatnonzero(folds==2*f-1);te=np.flatnonzero(folds==2*f)
    assert not set(patients[tr]) & set(patients[va]) and not set(patients[te]) & set(patients[np.r_[tr,va]])
    print('training',f,len(tr),len(va),seed,dev,time.ctime(),flush=True)
    data=torch.from_numpy(a['signals'][tr]).float()
    val=torch.from_numpy(a['signals'][va]).float()
    rng=np.random.RandomState(40)
    def visible(x):
        n=x.numel(); mask=np.ones(n,bool)
        mask[rng.choice(n,int(.1*n),replace=False)]=False
        return torch.from_numpy(mask.reshape(x.shape))
    base=visible(data);valmask=visible(val)
    model=build(dev,True)
    opt=torch.optim.Adam(model.parameters(),lr=1.e-3)
    best=float("inf");history=[];epochs=10
    start=time.time()
    for epoch in range(1,epochs+1):
        model.train()
        running=torch.zeros((),device=dev)
        for no,batch in enumerate(torch.randperm(len(data)).split(64)):
            opt.zero_grad(set_to_none=True)
            for i in batch.split(16):
                x=data[i].to(dev);b=base[i].to(dev)
                obs=b.reshape(len(i),-1)
                idx=torch.arange(12000,device=dev).expand(len(i),-1)
                count=obs.sum(1,keepdims=True)
                take=torch.where(obs,idx,12000).sort(1).values
                drawn=take.gather(1,(torch.rand(len(i),2400,device=dev)*count).long())
                valid=idx[:,:2400]<(0.2*count).round()
                mit=torch.zeros((len(i),12001),device=dev,dtype=torch.bool)
                mit.scatter_(1,torch.where(valid,drawn,12000),True)
                mit=mit[:,:12000].reshape_as(b);m=b&~mit
                inputs=dict(X=x*m,missing_mask=m.float(),X_holdout=x,indicating_mask=mit.float())
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    z=model(inputs,'train')
                    loss=z['reconstruction_loss']+z['imputation_loss']
                (loss*(len(i)/len(batch))).backward()
                running+=loss.detach()*len(i)
            opt.step()
            if no in (0,100,200):
                print('step',epoch,no,'loss',round(float(running)/min(len(data),64*(no+1)),6),'elapsed',round(time.time()-start,1),'peak_MB',round(torch.cuda.max_memory_reserved()/2**20),flush=True)
        model.eval()
        err=torch.zeros((),device=dev,dtype=torch.float64)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            for vx,b in zip(val.split(16),valmask.split(16)):
                x=vx.to(dev);m=b.to(dev)
                y=model.impute(dict(X=x*m,missing_mask=m.float()))[0]
                err+=((x-y).abs()*(~m)).sum()
        mae=float(err)/int((~valmask).sum())
        assert np.isfinite(mae)
        meta=dict(epoch=epoch,fold=f,seed=seed,train_n=len(tr),validation_n=len(va),validation_mae=mae,test_strat_fold=2*f,patient_overlap=0,fit='new fold-specific SAITS',optimization='Adam lr 0.001; 64 per step, 16 per microbatch; BF16; ORT+MIT',static_missing=0.1,MIT_draw_fraction=0.2)
        if mae<best:
            best=mae;bestmeta=meta.copy()
            tmp=out/f'fold{f}.part.pt'
            torch.save(dict(**meta,state_dict=model.state_dict()),tmp)
            tmp.replace(out/f'fold{f}.pt')
        history.append(dict(**meta,loss=float(running)/len(data),elapsed=round(time.time()-start,1)))
        (out/f'history{f}.json').write_text(json.dumps(history,indent=2))
        print('epoch',epoch,'mae',mae,'best',best,'sec',history[-1]['elapsed'],flush=True)
    done.write_text(json.dumps(bestmeta,indent=2))
    print('complete',f,bestmeta,flush=True)
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", type=int, choices=range(1, 6))
    train(parser.parse_args().fold)
