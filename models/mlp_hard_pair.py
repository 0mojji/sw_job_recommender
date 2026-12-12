"""Single-label job-role recommendation: identical-split baseline vs AML-inspired hard pairs.

Requires: pip install numpy pandas scipy scikit-learn torch matplotlib

Examples:
 python mlp_hard_pair_experiment.py --data single_role_jobs.csv --out results
 python mlp_hard_pair_experiment.py --data single_role_jobs.csv --out results --seeds 42 43 44 --epochs 120

Important:
 - All preprocessing, TF-IDF pair mining and reference centroids are fitted on TRAIN folds only.
 - TF-IDF cosine selects hard positives (same label, smallest cosine) and
   hard negatives (different label, largest cosine). Exact-identical
   feature vectors with conflicting labels are excluded from hard negatives.
 - 'MLP + hard pair' here means contrastive pair regularization,
   NOT a faithful reproduction of the full AML adversarial discriminator.
 - Uses the team's per-sample Top-K metrics and weighted per-role F1,
   plus top-1 macro F1 for class imbalance.
"""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, accuracy_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold


def canonical_tech(s):
    return list(dict.fromkeys(t.strip() for t in str(s).split('|') if t.strip()))


def load_data(path):
    df = pd.read_csv(path, encoding='utf-8-sig')
    for c in ('기술스택','모집분야'):
        if c not in df.columns:
            raise ValueError(f'Missing required column: {c}')
    df = df.dropna(subset=['기술스택','모집분야']).copy()
    df['tech_tokens'] = df['기술스택'].map(canonical_tech)
    df['role'] = df['모집분야'].astype(str).str.strip()
    df = df[(df['tech_tokens'].map(len)>0)&(df['role'].str.len()>0)]
    # Reject multilabel records to keep the class definitions identical.
    df = df[~df['role'].str.contains('|',regex=False)]
    counts = df['role'].value_counts()
    excluded = counts[counts<5].to_dict()
    df = df[df['role'].map(counts)>=5].reset_index(drop=True)
    df['tech_text'] = df['tech_tokens'].map(lambda z: '|'.join(z))
    df['tech_group'] = df['tech_tokens'].map(lambda z:'|'.join(sorted(set(z))))
    return df, excluded


def sparse_vectors(train_tokens, test_tokens):
    vocab = {t:i for i,t in enumerate(sorted({token for ts in train_tokens for token in ts}))}
    def encode(xs):
        out = np.zeros((len(xs), len(vocab)),dtype=np.float32)
        for i, ts in enumerate(xs):
            for token in ts:
                if token in vocab:
                    out[i,vocab[token]]=1.0
        return out
    return encode(train_tokens),encode(test_tokens),vocab


class MLP(nn.Module):
    def __init__(self, features, classes):
        super().__init__()
        self.fc1=nn.Linear(features,64)
        self.fc2=nn.Linear(64,32)
        self.drop=nn.Dropout(0.20)
        self.head=nn.Linear(32,classes)
    def forward(self,x):
        z=torch.tanh(self.fc2(self.drop(F.relu(self.fc1(x)))))
        return self.head(z),F.normalize(z,p=2,dim=1)


def tfidf_cosine_mats(train_texts,test_texts, ytrain, n_classes):
    vectorizer=TfidfVectorizer(analyzer=lambda s:[t for t in s.split('|') if t],norm='l2')
    ztrain=vectorizer.fit_transform(train_texts)
    ztest=vectorizer.transform(test_texts)
    centers=[]
    for c in range(n_classes):
        ix=np.flatnonzero(ytrain==c)
        cent=np.asarray(ztrain[ix].mean(axis=0)).ravel() if len(ix) else np.zeros(ztrain.shape[1])
        norm=np.linalg.norm(cent)
        centers.append(cent/max(norm,1e-12))
    baseline=cosine_similarity(ztest,np.vstack(centers))
    sim=cosine_similarity(ztrain)
    return baseline,sim


def mine_pairs(y, sim, mode, seed, k=2):
    rng=np.random.default_rng(seed)
    a_pos=[];b_pos=[];a_neg=[];b_neg=[]
    same_ambiguous=0
    similarities_p=[]; similarities_n=[]
    for i in range(len(y)):
        same=np.flatnonzero(y==y[i]);same=same[same!=i]
        different=np.flatnonzero(y!=y[i])
        # Two distinct jobs can have *identical* tech inputs despite different labels;
        # the model cannot possibly place those feature-identical embeddings apart.
        same_ambiguous += int(np.any(sim[i,different]>=(1-1e-8)))
        feasible=different[sim[i,different]<(1-1e-8)]
        if mode=='hard':
            # Stable ranking keeps deterministic ties (there are many zero-similarity pairs).
            same=same[np.argsort(sim[i,same],kind='stable')[:k]]
            feasible=feasible[np.argsort(-sim[i,feasible],kind='stable')[:k]]
        elif mode=='random':
            same=rng.choice(same,size=min(k,len(same)),replace=False)
            feasible=rng.choice(feasible,size=min(k,len(feasible)),replace=False)
        else:
            raise ValueError(mode)
        for j in same:
            a_pos.append(i);b_pos.append(j);similarities_p.append(sim[i,j])
        for j in feasible:
            a_neg.append(i);b_neg.append(j);similarities_n.append(sim[i,j])
    return (np.asarray(a_pos,dtype=np.int64),np.asarray(b_pos,dtype=np.int64),
            np.asarray(a_neg,dtype=np.int64),np.asarray(b_neg,dtype=np.int64),
            {'positive_pairs':len(a_pos),'negative_pairs':len(a_neg),
             'positive_avg_cosine':float(np.mean(similarities_p)) if similarities_p else None,
             'negative_avg_cosine':float(np.mean(similarities_n)) if similarities_n else None,
             'anchors_with_identical_opposite_labels':same_ambiguous})


def train_mlp(x,y, n_classes, seed, epochs, mode, sim=None, lambda_pair=0.20, margin=0.30):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    model=MLP(x.shape[1],n_classes)
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.003,weight_decay=0.001)
    xt=torch.tensor(x,dtype=torch.float32)
    yt=torch.tensor(y,dtype=torch.long)
    if mode != 'none':
        a,b,c,d,diag=mine_pairs(y,sim,mode,seed,k=2)
        a=torch.tensor(a,dtype=torch.long);b=torch.tensor(b,dtype=torch.long)
        c=torch.tensor(c,dtype=torch.long);d=torch.tensor(d,dtype=torch.long)
    else:
        diag=None
    for epoch in range(epochs):
        model.train();optimizer.zero_grad(set_to_none=True)
        logits,z=model(xt)
        classification=F.cross_entropy(logits,yt)
        if mode=='none':
            loss=classification
        else:
            pos=(1.0-(z[a]*z[b]).sum(dim=1)).mean()
            neg=F.relu((z[c]*z[d]).sum(dim=1)-margin).mean()
            loss=classification+lambda_pair*(pos+neg)
        loss.backward();optimizer.step()
    return model,diag


def pred_scores(model, x):
    model.eval()
    with torch.no_grad():
        out,_=model(torch.tensor(x,dtype=torch.float32))
    return out.detach().cpu().numpy()


def metrics(y, scores, classes, ks=(3,5)):
    sorted_pred=np.argsort(-scores,axis=1,kind='stable')
    top1=sorted_pred[:,0]
    result={'top1_accuracy':float(accuracy_score(y,top1)),
            'top1_macro_f1':float(f1_score(y,top1,average='macro',labels=np.arange(len(classes)),zero_division=0)),
            'top1_weighted_f1':float(f1_score(y,top1,average='weighted',labels=np.arange(len(classes)),zero_division=0))}
    for k in ks:
        rank=sorted_pred[:,:k]
        hits=np.any(rank==y[:,None],axis=1).astype(float)
        p=hits/k;r=hits
        f=np.where(hits>0,2/(k+1),0.0)
        result[f'hit_at_{k}']=float(hits.mean())
        result[f'precision_at_{k}']=float(np.mean(p))
        result[f'recall_at_{k}']=float(np.mean(r))
        result[f'sample_f1_at_{k}']=float(np.mean(f))
        class_f1=[];supports=[]
        for cls in range(len(classes)):
            tp=np.sum((y==cls)&np.any(rank==cls,axis=1))
            fp=np.sum((y!=cls)&np.any(rank==cls,axis=1))
            fn=np.sum((y==cls)&~np.any(rank==cls,axis=1))
            prec=tp/(tp+fp) if tp+fp else 0.
            rec=tp/(tp+fn) if tp+fn else 0.
            fscore=(2*prec*rec/(prec+rec)) if prec+rec else 0.
            class_f1.append(fscore);supports.append(int(np.sum(y==cls)))
        result[f'weighted_f1_at_{k}']=float(np.average(class_f1,weights=supports))
        result[f'macro_f1_at_{k}']=float(np.mean(class_f1))
    return result


def run(data,out, seeds, epochs, group_aware=False, lambda_pair=0.20, margin=0.30):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    df,excluded=load_data(data)
    roles=sorted(df.role.unique()); labels={r:i for i,r in enumerate(roles)}
    y=df.role.map(labels).to_numpy()
    g=df.tech_group.to_numpy()
    models=['TFIDF_Cosine','MLP','MLP_RandomPair','MLP_HardPair']
    all_rows=[]; predictions=[]; pair_stats=[]; per_role=[]; fold_scores=[]
    for seed in seeds:
        if group_aware:
            splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed)
            splits=splitter.split(df,y,g)
        else:
            splitter=StratifiedKFold(n_splits=5,shuffle=True,random_state=seed)
            splits=splitter.split(df,y)
        scores_by_model={m:np.full((len(df),len(roles)),-1000,dtype=float) for m in models}
        for fold,(train_idx,test_idx) in enumerate(splits,1):
            train=df.iloc[train_idx];test=df.iloc[test_idx]
            y_train=y[train_idx];y_test=y[test_idx]
            train_x,test_x,vocab=sparse_vectors(train.tech_tokens.tolist(),test.tech_tokens.tolist())
            tfidf_pred,sim=tfidf_cosine_mats(train.tech_text.tolist(),test.tech_text.tolist(),y_train,len(roles))
            scores_by_model['TFIDF_Cosine'][test_idx]=tfidf_pred
            for mode,name in [('none','MLP'),('random','MLP_RandomPair'),('hard','MLP_HardPair')]:
                model,diag=train_mlp(train_x,y_train,len(roles),seed*100+fold,epochs,mode,sim,lambda_pair=lambda_pair,margin=margin)
                pred=pred_scores(model,test_x)
                scores_by_model[name][test_idx]=pred
                if diag:
                    pair_stats.append({'seed':seed,'fold':fold,'model':name,**diag})
            if group_aware:
                leakage=len(set(train.tech_group).intersection(set(test.tech_group)))
                if leakage:raise RuntimeError('Group split leaked identical tech stacks')
            for model_name in models:
                s=scores_by_model[model_name][test_idx]
                fold_scores.append({'seed':seed,'fold':fold,'model':model_name,'n_test':len(test_idx),**metrics(y_test,s,roles)})
        for model_name in models:
            s=scores_by_model[model_name]
            row={'seed':seed,'model':model_name,'n_samples':len(df),**metrics(y,s,roles)}
            all_rows.append(row)
            ranked=np.argsort(-s,axis=1,kind='stable')
            for i in range(len(df)):
                predictions.append({'seed':seed,'index':i,'model':model_name,
                                    'true_role':df.role.iloc[i],
                                    'tech_stack':df.기술스택.iloc[i],
                                    'top1':roles[ranked[i,0]],
                                    'top3':' | '.join(roles[t] for t in ranked[i,:3]),
                                    'hit3':int(y[i] in ranked[i,:3]),
                                    'hit5':int(y[i] in ranked[i,:5])})
            for class_idx,cls in enumerate(roles):
                true=y==class_idx
                p1=ranked[:,0]==class_idx
                p3=np.any(ranked[:,:3]==class_idx,axis=1)
                def f1_for(pred):
                    tp=np.sum(pred&true);fp=np.sum(pred&~true);fn=np.sum(~pred&true)
                    return 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
                per_role.append({'seed':seed,'model':model_name,'role':cls,'support':int(sum(true)),
                                 'top1_f1':f1_for(p1),'top3_f1':f1_for(p3),
                                 'top3_recall':float(np.mean(p3[true]))})
        print(f'Seed {seed}: '+ ' / '.join(f'{r["model"]}:Top1 {r["top1_accuracy"]:.3f},MacroF1 {r["top1_macro_f1"]:.3f},Hit3 {r["hit_at_3"]:.3f}' for r in all_rows if r['seed']==seed), flush=True)
    all_df=pd.DataFrame(all_rows);pred_df=pd.DataFrame(predictions);per_role_df=pd.DataFrame(per_role)
    metrics_cols=[c for c in all_df.columns if c not in ('seed','model','n_samples')]
    summary=all_df.groupby('model')[metrics_cols].agg(['mean','std'])
    summary.columns=['_'.join(x) for x in summary.columns]
    summary=summary.reset_index()
    for df_,name in [(all_df,'metrics_by_seed.csv'),(summary,'metrics_summary.csv'),
                     (pred_df,'predictions.csv'),(per_role_df,'per_role.csv'),
                     (pd.DataFrame(pair_stats),'pair_diagnostics.csv'),
                     (pd.DataFrame(fold_scores),'fold_metrics.csv')]:
        df_.to_csv(out/name,index=False,encoding='utf-8-sig')
    config={'data_path':str(data),'rows':len(df),'num_classes':len(roles),
            'excluded_roles_under_5':excluded,'classes':df.role.value_counts().to_dict(),
            'distinct_tech_groups':int(df.tech_group.nunique()),
            'ambiguous_tech_groups':int((df.groupby('tech_group').role.nunique()>1).sum()),
            'seeds':seeds,'epochs':epochs,'lambda_pair':lambda_pair,'margin':margin,
            'n_hard_positive_per_anchor':2,'n_hard_negative_per_anchor':2,
            'group_aware':group_aware, 'tfidf_pair_fit':'train-only'}
    (out/'experiment_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\nAverage metrics (percent):\n',
          (summary.set_index('model')[["top1_accuracy_mean","top1_macro_f1_mean","hit_at_3_mean","weighted_f1_at_3_mean","hit_at_5_mean"]]*100).round(2).to_string(),flush=True)
    return all_df,summary,config


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='single_role_jobs.csv')
    p.add_argument('--out',default='mlp_hard_pair_results')
    p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44])
    p.add_argument('--epochs',type=int,default=120)
    p.add_argument('--lambda-pair',type=float,default=0.20)
    p.add_argument('--margin',type=float,default=0.30)
    p.add_argument('--group-aware',action='store_true',help='Evaluate unseen technical-stack groups using StratifiedGroupKFold')
    args=p.parse_args()
    torch.set_num_threads(1)
    run(args.data,args.out,args.seeds,args.epochs,args.group_aware,args.lambda_pair,args.margin)

if __name__=='__main__':
    main()
