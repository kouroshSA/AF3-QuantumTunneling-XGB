#!/usr/bin/env python3
"""Multi-seed cross-dataset XGBoost. Train on (pos,neg) with N seeds, predict MED4
(test_pos,test_neg) each time. Report MED4 ROC/PR-AUC mean +/- std across seeds and
the seed-ensemble (mean-probability) AUC + operating point at 0.5.
Usage: xgb_cross_multiseed.py <pos> <neg> <test_pos> <test_neg> <label> <outdir> [n_seeds] [seed0]
"""
import sys, numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, f1_score
import xgboost as xgb
pos,neg,tp,tn_,label,outdir=sys.argv[1:7]
N=int(sys.argv[7]) if len(sys.argv)>7 else 100
S0=int(sys.argv[8]) if len(sys.argv)>8 else 42
def load(a,b):
    A=pd.read_csv(a); B=pd.read_csv(b); A["Label"]=1; B["Label"]=0
    return pd.concat([A,B],ignore_index=True)
tr=load(pos,neg); te=load(tp,tn_)
feats=[c for c in tr.columns if c not in ("Interaction","Label") and pd.api.types.is_numeric_dtype(tr[c])]
feats=[c for c in feats if c in te.columns and tr[c].notna().any()]
imp=SimpleImputer(strategy="median")
Xtr=imp.fit_transform(tr[feats]); Xte=imp.transform(te[feats]); ytr=tr.Label.values; yte=te.Label.values
rocs,prs=[],[]; proba_sum=np.zeros(len(yte))
for s in range(S0,S0+N):
    clf=xgb.XGBClassifier(n_estimators=800,learning_rate=0.05,max_depth=4,subsample=0.9,
                          colsample_bytree=0.9,eval_metric="logloss",random_state=s,n_jobs=8)
    clf.fit(Xtr,ytr); p=clf.predict_proba(Xte)[:,1]
    rocs.append(roc_auc_score(yte,p)); prs.append(average_precision_score(yte,p)); proba_sum+=p
rocs=np.array(rocs); prs=np.array(prs); ens=proba_sum/N
ens_roc=roc_auc_score(yte,ens); ens_pr=average_precision_score(yte,ens)
pred=(ens>=0.5).astype(int); tn,fp,fn,tp2=confusion_matrix(yte,pred).ravel()
lines=[f"=== {label}: multi-seed MED4 cross-test (N={N} seeds {S0}-{S0+N-1}) ===",
       f"features {len(feats)} | train n={len(tr)} ({int(ytr.sum())}/{int((ytr==0).sum())}) | test MED4 n={len(te)} ({int(yte.sum())}/{int((yte==0).sum())})",
       f"MED4 ROC-AUC = {rocs.mean():.4f} +/- {rocs.std():.4f}   (min {rocs.min():.3f}, max {rocs.max():.3f})",
       f"MED4 PR-AUC  = {prs.mean():.4f} +/- {prs.std():.4f}",
       f"seed-ENSEMBLE ROC-AUC = {ens_roc:.4f}   PR-AUC = {ens_pr:.4f}",
       f"ensemble @0.5: acc={(tp2+tn)/len(yte):.3f} F1={f1_score(yte,pred):.3f} TPR(PRS)={tp2/(tp2+fn):.3f} FPR(RRS)={fp/(fp+tn):.3f}"]
rep="\n".join(lines); print(rep)
open(f"{outdir}/xgb_{label}_multiseed_metrics.txt","w").write(rep+"\n")
pd.DataFrame({"seed":range(S0,S0+N),"roc_auc":rocs,"pr_auc":prs}).to_csv(f"{outdir}/xgb_{label}_multiseed_perseed.csv",index=False)
