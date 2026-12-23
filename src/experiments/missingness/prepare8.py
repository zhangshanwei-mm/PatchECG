"""Link digitized records by verified source order and check the time alignment of each lead."""
import argparse
import csv
import json
import hashlib
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import patchecg_paths as paths
from ptbxl_reference import load_reference, CACHE


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(2**20), b""):
            h.update(part)
    return h.hexdigest()

import h5py
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5", type=Path, default=paths.ARCHIVE.parent / "data/2024cinc/from_picture_to_signal.h5")
    parser.add_argument("--out", type=Path, default=paths.OUTPUT / "digitized")
    args = parser.parse_args()
    H, H5 = args.out, args.h5
    H.mkdir(parents=True, exist_ok=True)

    def write(filename, rows):
        with (H / Path(filename).name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    ref,counts,(ecg,folds,y,patients)=load_reference()
    ix=np.flatnonzero(y.sum(1)>0)
    assert len(ix)==21388
    H8=H/'inputs';H8.mkdir(exist_ok=True)
    sig=np.load(CACHE/'signals.npy',mmap_mode='r')
    with h5py.File(H5,'r') as h:
        assert np.array_equal(h['labels'][:],y[ix])
        assert h['signals'].shape==(21388,12,1000)
        a=h['signals'][:].astype('float32')
        print('signals',a.shape,'keys',list(h.keys()))
    assert np.isfinite(a).all() and not (a==0).all((1,2)).any()
    true_location=np.full((len(ix),1000,12),np.nan,np.float32)
    metrics=[];match=[];wrong=[];aligned=[]
    def corr(x,z):
        x=x-x.mean(1,keepdims=True);z=z-z.mean(1,keepdims=True)
        return (x*z).sum(1)/np.maximum(1.e-20,np.sqrt((x*x).sum(1)*(z*z).sum(1)))
    tail=(a[:,np.arange(12)!=1,250:]!=0).any((1,2))
    ii=np.count_nonzero(a[:,1],axis=1)
    testrows=np.isin(folds[ix],[2,4,6,8,10])
    print('II <= 250',np.sum(ii<=250),'test',np.sum(ii[testrows]<=250))
    assert ii[testrows].min()>250
    for j,lead in enumerate(['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']):
        start=j//3*250;n=1000 if j==1 else 250
        x=a[:,j,:n]
        z=sig[ix,start:start+n,j]
        true_location[:,start:start+n,j]=x
        curve=corr(x,z)
        match.append(curve)
        wrong.append(corr(x,np.roll(z,1,0)))
        shifts=[float(np.median(corr(x,sig[ix,k*250:k*250+n,j]))) for k in (range(4) if j!=1 else [0])]
        assert np.argmax(shifts)*250==start
        row=dict(lead=lead,offset=start,length=n,median_corr=float(np.median(curve)),median_corr_shifted=float(np.median(wrong[-1])),
            median_sd_ratio=float(np.median(x.std(1)/np.maximum(z.std(1),1e-12))),correlations_per_time_slot=json.dumps(shifts),
            nonzero_after_window=int((a[:,j,n:]!=0).any(1).sum()))
        print(row)
        metrics.append(row)
    scores=np.median(match,axis=0);ctrl=np.median(wrong,axis=0)
    assert np.min(scores)>.4 and np.median(scores)>.90 and abs(np.median(ctrl))<0.05
    rows=[]
    for f in range(6):
        idx=np.arange(len(ix)) if not f else np.flatnonzero(folds[ix]==2*f)
        t=ix[idx]
        if f:
            assert np.array_equal(t,ref[f][0])
            np.savez_compressed(H8/f'fold{f}.npz',signals=true_location[idx],labels=y[t],ecg_ids=ecg[t],source_indices=t,h5_rows=idx)
        rows.append(dict(fold=f if f else 'all',n_ecgs=len(t),patients=len(np.unique(patients[t])),
            label_matches=int((y[t]==y[ix[idx]]).all(1).sum()),ii_nonzero_min=int(ii[idx].min()),ii_n_le250=int((ii[idx]<=250).sum()),extra_short_lead_tail_records=int(tail[idx].sum()),
            correlation_min=float(np.min(scores[idx])),correlation_median=float(np.median(scores[idx])),wrong_row_control_median=float(np.median(ctrl[idx]))))
    print(rows)
    write('method/lead_alignment.csv',metrics);write('method/sample_alignment.csv',rows);write('method/fold_counts.csv',counts)
    (H/'h5_metadata.json').write_text(json.dumps(dict(source=str(H5),sha256=digest(H5),ecg_ids_in_h5=False,layout='3 x 4 plus a 10-second lead II',h5_rows=len(ix),test_rows=sum(r['n_ecgs'] for r in rows[1:]),test_patients=sum(r['patients'] for r in rows[1:]),mask='Known layout support. Keep zeros within observed segments, discard values beyond expected segment length.',identity='Inferred by labeled PTB-XL order. All 23 labels match, each waveform checked using correlation. No direct IDs in file.'),indent=2))
    print('PREP DONE')
if __name__=='__main__':main()
