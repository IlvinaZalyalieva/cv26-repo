import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

ROOT=Path(__file__).resolve().parents[1]
DS=ROOT/'data'/'dataset'
OUT=ROOT/'results'/'final_experiments'
V=['original','jpeg50','resize05','screenshot','text_overlay']
METHODS={'CLIP':'clip/distortions','SigLIP':'siglip/distortions','TruFor':'trufor/test'}

def features(path):
    with Image.open(path) as im:
        a=np.asarray(im.convert('RGB'))
    g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    h,w=g.shape
    dx=np.abs(np.diff(g,axis=1)); dy=np.abs(np.diff(g,axis=0))
    lap=cv2.Laplacian(g,cv2.CV_32F)
    f=[h,w,h/w,g.mean(),g.std(),np.mean(lap**2)]
    for d,axis in [(dx,1),(dy,0)]:
        f.extend([d.mean(),d.std(),*np.quantile(d,[.5,.9,.99]),(d<.005).mean()])
        for k in range(8):
            b=d[:,k::8] if axis==1 else d[k::8,:]
            f.append(b.mean())
    for b in [g[:max(1,h//50)],g[-max(1,h//50):],g[:,:max(1,w//50)],g[:,-max(1,w//50):],g[h//4:3*h//4,w//4:3*w//4]]:
        f.extend([b.mean(),b.std(),(b<.05).mean(),(b>.95).mean()])
    for b in np.array_split(g,4,axis=0):
        for c in np.array_split(b,4,axis=1):
            f.extend([c.mean(),c.std(),np.mean(cv2.Laplacian(c,cv2.CV_32F)**2)])
    return np.asarray(f,dtype=np.float32)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(DS/'variants.csv'); d=d[d.variant.isin(V)].reset_index(drop=True)
    assert len(d)==4945 and d.file.is_unique
    assert d.groupby('base_id').split.nunique().max()==1
    X=np.stack([features(DS/p) for p in tqdm(d.file,desc='Image features')]); assert np.isfinite(X).all()
    train=d.split.eq('train'); val=d.split.eq('val'); test=d.split.eq('test')
    model=RandomForestClassifier(n_estimators=250,min_samples_leaf=2,random_state=42,n_jobs=-1,class_weight='balanced')
    model.fit(X[train],d.loc[train,'variant']); joblib.dump(model,OUT/'distortion_classifier.joblib')
    reports={}
    for split,mask in [('val',val),('test',test)]:
        part=d.loc[mask,['file','base_id','class','variant']].copy(); part['predicted_variant']=model.predict(X[mask]); part['label']=part['class'].eq('edited').astype(int)
        part.to_csv(OUT/f'{split}_routing.csv',index=False)
        reports[split]={'accuracy':accuracy_score(part.variant,part.predicted_variant),'classification':classification_report(part.variant,part.predicted_variant,labels=V,output_dict=True,zero_division=0)}
        cm=confusion_matrix(part.variant,part.predicted_variant,labels=V); pd.DataFrame(cm,index=V,columns=V).to_csv(OUT/f'{split}_confusion.csv')
        if split=='test':
            fig,ax=plt.subplots(figsize=(7,6)); ax.imshow(cm,cmap='Blues'); ax.set_xticks(range(5),V,rotation=30,ha='right'); ax.set_yticks(range(5),V); ax.set_xlabel('Predicted'); ax.set_ylabel('True')
            for i in range(5):
                for j in range(5): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
            fig.tight_layout(); fig.savefig(OUT/'routing_confusion.png',dpi=200); plt.close(fig)
    (OUT/'routing_metrics.json').write_text(json.dumps(reports,indent=2),encoding='utf-8')
    route=pd.read_csv(OUT/'test_routing.csv'); rows=[]; details=[]
    for method,folder in METHODS.items():
        p=ROOT/'results'/folder; summary=pd.read_csv(p/'summary.csv').set_index('variant'); thresholds=summary.adaptive_threshold.to_dict(); fixed=float(summary.loc['original','fixed_threshold'])
        for v in V:
            a=pd.read_csv(p/v/'per_image.csv'); b=route[route.variant.eq(v)]; m=a.merge(b[['base_id','label','predicted_variant']],on=['base_id','label'],validate='one_to_one'); assert len(m)==len(a)==len(b)==199
            m['method']=method; m['variant']=v; m['routed_threshold']=m.predicted_variant.map(thresholds); assert m.routed_threshold.notna().all()
            for mode,t in [('fixed',fixed),('oracle',thresholds[v]),('automatic',m.routed_threshold)]:
                pred=m.score>t; m[mode+'_detected']=pred.astype(int)
                rows.append(dict(method=method,variant=v,mode=mode,fpr=float(pred[m.label.eq(0)].mean()),tpr=float(pred[m.label.eq(1)].mean()),n_real=int(m.label.eq(0).sum()),n_edited=int(m.label.eq(1).sum())))
            details.append(m)
    r=pd.DataFrame(rows); r.to_csv(OUT/'calibration_comparison.csv',index=False); pd.concat(details).to_csv(OUT/'calibration_per_image.csv',index=False)
    avg=r.groupby(['method','mode'],sort=False)[['fpr','tpr']].mean().reset_index(); avg.to_csv(OUT/'calibration_average.csv',index=False)
    for metric in ['fpr','tpr']:
        ax=avg.pivot(index='method',columns='mode',values=metric).reindex(columns=['fixed','oracle','automatic']).plot.bar(rot=0); ax.set_ylabel(metric.upper()); ax.figure.tight_layout(); ax.figure.savefig(OUT/f'calibration_{metric}.png',dpi=200); plt.close(ax.figure)
    # Compare LOGO and in-domain models on identical test subsets.
    logo=ROOT/'results'/'logo'; comparisons=[]
    for method,folder in list(METHODS.items())[:2]:
        baseline=pd.read_csv(ROOT/'results'/folder/'original'/'per_image.csv')
        for gen in ['lama','sd15','sd2']:
            a=pd.read_csv(logo/method/gen/'per_image.csv'); m=a.merge(baseline,on=['base_id','label'],suffixes=('_logo','_seen'),validate='one_to_one'); assert len(m)==len(a)
            for name in ['logo','seen']:
                e=m[m.label.eq(1)]; comparisons.append(dict(method=method,generator=gen,protocol=name,n=len(m),roc_auc=roc_auc_score(m.label,m['score_'+name]),mean_iou=e['iou_'+name].mean(),mean_f1=e['f1_'+name].mean()))
    pd.DataFrame(comparisons).to_csv(OUT/'logo_matched_comparison.csv',index=False)
    print(avg.to_string(index=False)); print('Routing test accuracy:',reports['test']['accuracy']); print('FINAL EXPERIMENTS COMPLETE')

if __name__=='__main__': main()
