import csv
import gc
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score
from data.logo_dataset import LOGODataset, GENERATORS
from train_clip import set_seed, train_epoch, validate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'logo'
DEVICE = torch.device('cuda:0')

@torch.inference_mode()
def predict(model, loader):
    model.eval()
    rows = []
    for batch in loader:
        maps = model(batch['image'].to(DEVICE)).sigmoid().cpu().numpy()
        masks = batch['mask'].numpy() >= .5
        for m, target, label, base in zip(maps, masks, batch['label'], batch['base_id']):
            p = m >= .5
            inter = np.count_nonzero(p & target)
            union = np.count_nonzero(p | target)
            k = max(1, int(m.size * .01))
            score = float(np.partition(m.ravel(), -k)[-k:].mean())
            rows.append(dict(base_id=int(base), label=int(label), score=score,
                             iou=inter/max(union,1), f1=2*inter/max(np.count_nonzero(p)+np.count_nonzero(target),1)))
    return rows

def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def run(name, cls, generator):
    dest=OUT/name/generator; dest.mkdir(parents=True, exist_ok=True)
    done=dest/'summary.json'
    if done.exists():
        return json.loads(done.read_text(encoding='utf-8'))
    set_seed(42)
    train,val,test=[LOGODataset(s,generator) for s in ('train','val','test')]
    assert not (train.base_ids & val.base_ids or train.base_ids & test.base_ids or val.base_ids & test.base_ids)
    loaders=[DataLoader(d,batch_size=4,shuffle=i==0,num_workers=0) for i,d in enumerate((train,val,test))]
    model=cls().to(DEVICE)
    opt=torch.optim.AdamW(model.decoder.parameters(),lr=.001,weight_decay=.0001)
    best=-1.; history=[]
    for epoch in range(1,21):
        loss=train_epoch(model,loaders[0],opt,DEVICE)
        metrics=validate(model,loaders[1],DEVICE)
        iou=float(metrics['iou'])
        history.append(dict(epoch=epoch,train_loss=float(loss),val_iou=iou,val_f1=float(metrics['f1'])))
        print(name,generator,epoch,history[-1],flush=True)
        if iou>best:
            best=iou; best_epoch=epoch
            torch.save(model.decoder.state_dict(),dest/'best_decoder.pt')
        write_csv(dest/'history.csv',history)
    model.decoder.load_state_dict(torch.load(dest/'best_decoder.pt',map_location=DEVICE,weights_only=True))
    vr=predict(model,loaders[1]); tr=predict(model,loaders[2])
    real=sorted([r['score'] for r in vr if not r['label']],reverse=True)
    threshold=real[int(len(real)*.01)]
    y=np.array([r['label'] for r in tr]); s=np.array([r['score'] for r in tr]); edits=[r for r in tr if r['label']]
    result=dict(method=name,excluded_generator=generator,train_images=len(train),val_images=len(val),test_images=len(test),best_epoch=best_epoch,val_iou=best,roc_auc=float(roc_auc_score(y,s)),ap=float(average_precision_score(y,s)),mean_iou=float(np.mean([r['iou'] for r in edits])),mean_f1=float(np.mean([r['f1'] for r in edits])),threshold=threshold,test_fpr=float(np.mean(s[y==0]>threshold)),test_tpr=float(np.mean(s[y==1]>threshold)))
    write_csv(dest/'per_image.csv',tr)
    done.write_text(json.dumps(result,indent=2),encoding='utf-8')
    del model,opt; gc.collect(); torch.cuda.empty_cache()
    return result

def main():
    from models.clip_probe import CLIPEditDetector
    from models.siglip_probe import SigLIPEditDetector
    assert torch.cuda.is_available()
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,cls in [('CLIP',CLIPEditDetector),('SigLIP',SigLIPEditDetector)]:
        for g in GENERATORS:
            rows.append(run(name,cls,g)); write_csv(OUT/'summary.csv',rows)
    print('LOGO COMPLETE',flush=True)

if __name__=='__main__': main()
