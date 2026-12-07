"""Independent synthetic benchmark; no client or production data."""
from pathlib import Path
import numpy as np, pandas as pd, json, joblib
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss,confusion_matrix
from sklearn.inspection import permutation_importance
ROOT=Path(__file__).resolve().parents[1]
for p in ['data','reports','models']: (ROOT/p).mkdir(exist_ok=True)
SPECS={
'fraud':(50000,10000,['amount_ratio','velocity','new_device','new_beneficiary','geo_anomaly','auth_failure','tenure_months'],[.55,.25,1.1,.9,1.1,1.5,-.012],-6.5,100,2),
'dlp':(10000,2000,['sensitivity','external_destination','unmanaged_device','permission_mismatch','file_volume','encrypted','prior_alerts'],[.7,1.2,.7,1.5,.15,-.6,.25],-5.6,40,1),
'recommendation':(15000,3000,['policy_signal','report_rate','context_ambiguity','repeat_signal','language_uncertainty','educational_context','source_quality'],[1.4,.7,.4,.8,.25,-1.1,-.6],-5.0,30,1)}
def generate(kind,n,seed,shift=False):
    rng=np.random.default_rng(seed); _,_,cols,w,intercept,_,_=SPECS[kind]
    if kind=='fraud':
        x=np.column_stack([rng.lognormal(.1,.7,n),rng.poisson(2,n),rng.binomial(1,.12,n),rng.binomial(1,.16,n),rng.binomial(1,.08,n),rng.binomial(1,.04,n),rng.integers(1,121,n)])
    elif kind=='dlp':
        x=np.column_stack([rng.integers(0,4,n),rng.binomial(1,.25,n),rng.binomial(1,.15,n),rng.binomial(1,.12,n),rng.poisson(3,n),rng.binomial(1,.55,n),rng.poisson(.6,n)])
    else:
        x=np.column_stack([rng.integers(0,4,n),rng.gamma(1,.5,n),rng.binomial(1,.3,n),rng.binomial(1,.15,n),rng.binomial(1,.2,n),rng.binomial(1,.2,n),rng.integers(0,3,n)])
    group=rng.choice(['A','B'],n,p=[.65,.35]); x=x.astype(float)
    if shift: x[:,0]*=1.3; x[:,1]+=rng.binomial(1,.25,n)
    logits=intercept+x@np.array(w)+rng.normal(0,.65,n)
    if shift: logits+=.65*x[:,2]-.3*x[:,0]+.3
    y=rng.binomial(1,1/(1+np.exp(-logits)))
    # Missing values introduced AFTER generating latent outcome; group excluded from features.
    x[rng.random(x.shape)<(.035 if shift else .015)]=np.nan
    df=pd.DataFrame(x,columns=cols); df.insert(0,'case_id',[f'{kind}-{seed}-{i:06}' for i in range(n)]); df['event_order']=np.arange(n); df['audit_group']=group; df['label']=y
    return df

def metrics(y,p,t):
    tn,fp,fn,tp=confusion_matrix(y,p>=t,labels=[0,1]).ravel(); div=lambda a,b:float(a/b) if b else None
    return dict(threshold=float(t),n=len(y),positives=int(sum(y)),tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn),recall=div(tp,tp+fn),precision=div(tp,tp+fp),fpr=div(fp,fp+tn),f1=div(2*tp,2*tp+fp+fn),alert_rate=div(tp+fp,len(y)),pr_auc=float(average_precision_score(y,p)) if len(set(y))>1 else None,roc_auc=float(roc_auc_score(y,p)) if len(set(y))>1 else None,brier=float(brier_score_loss(y,p)))
def psi(a,b):
    edges=np.unique(np.quantile(a,np.linspace(0,1,11))); edges[0]=-np.inf; edges[-1]=np.inf
    if len(edges)<2:return 0.
    u=np.histogram(a,edges)[0]/len(a); v=np.histogram(b,edges)[0]/len(b); u=np.maximum(u,1e-6); v=np.maximum(v,1e-6); return float(sum((v-u)*np.log(v/u)))
def main():
    results=[]; thresholds=[]; groups=[]; cases=[]; drift=[]; importance=[]; calibration=[]; uncertainty=[]; quality=[]; stresses=[]
    for j,(kind,(n,ns,cols,w,intercept,miss_cost,fp_cost)) in enumerate(SPECS.items()):
        df=generate(kind,n,100+j); stress=generate(kind,ns,200+j,True); a,b=int(.6*n),int(.8*n); df['split']=np.select([df.event_order<a,df.event_order<b],['train','validation'],default='holdout'); stress['split']='shift'; pd.concat([df,stress]).to_csv(ROOT/'data'/f'{kind}.csv',index=False)
        tr,va,te=df.iloc[:a],df.iloc[a:b],df.iloc[b:]; X=lambda d:d[cols]; y=lambda d:d.label.to_numpy()
        for split,d in [('train',tr),('validation',va),('holdout',te),('shift',stress)]:
            for c in cols: quality.append(dict(use_case=kind,split=split,feature=c,missing_rate=d[c].isna().mean(),prevalence=d.label.mean(),duplicate_ids=d.case_id.duplicated().sum()))
        models={'logistic':make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),LogisticRegression(max_iter=500)), 'boosted':HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,random_state=42)}
        scores={}
        for name,m in models.items():
            m.fit(X(tr),y(tr)); pv=m.predict_proba(X(va))[:,1]; scores[name]=average_precision_score(y(va),pv)
        name=max(scores,key=scores.get); m=models[name]; pv=m.predict_proba(X(va))[:,1]; pt=m.predict_proba(X(te))[:,1]; ps=m.predict_proba(X(stress))[:,1]
        # Threshold selection uses validation ONLY. Illustrative minimum recall and maximum alert capacity.
        candidates=[]
        for t in np.linspace(.005,.8,160):
            r=metrics(y(va),pv,t); r.update(use_case=kind,cost=miss_cost*r['fn']+fp_cost*r['fp']); r['feasible']=r['recall']>=.65 and r['alert_rate']<=.25; candidates.append(r)
        feasible=[r for r in candidates if r['feasible']]; chosen=min(feasible or candidates,key=lambda r:r['cost']); t=chosen['threshold']; thresholds.extend(candidates)
        joblib.dump(m,ROOT/'models'/f'{kind}.joblib')
        for modelname,model in models.items():
            p=model.predict_proba(X(te))[:,1]; results.append(dict(use_case=kind,model=modelname,split='holdout',selected=modelname==name,validation_pr_auc=scores[modelname],**metrics(y(te),p,t if modelname==name else .5)))
        # Untrained transparent rule baseline; rank score from predeclared weights, not fitted.
        # Fixed independent rule: flag combinations of the first three feature signals.
        rule=(X(te).iloc[:,0].fillna(0)>2).astype(int)+(X(te).iloc[:,1].fillna(0)>1).astype(int)+(X(te).iloc[:,2].fillna(0)>0).astype(int)
        results.append(dict(use_case=kind,model='fixed_rule',split='holdout',selected=False,**metrics(y(te),rule.to_numpy()/3,2/3)))
        results.append(dict(use_case=kind,model=name,split='shift',selected=True,**metrics(y(stress),ps,t)))
        drift.append(dict(use_case=kind,score_psi=psi(pt,ps),holdout_prevalence=y(te).mean(),shift_prevalence=y(stress).mean(),threshold=t,validation_constraints_met=bool(feasible)))
        for g in ['A','B']:
            mask=te.audit_group.to_numpy()==g; groups.append(dict(use_case=kind,group=g,**metrics(y(te)[mask],pt[mask],t)))
        imp=permutation_importance(m,X(te),y(te),scoring='average_precision',n_repeats=3,random_state=42,n_jobs=1)
        for c,v in zip(cols,imp.importances_mean): importance.append(dict(use_case=kind,feature=c,pr_auc_drop=v))
        for k in range(10):
            mask=(pt>=k/10)&(pt< (k+1)/10 if k<9 else pt<=1); 
            if mask.any(): calibration.append(dict(use_case=kind,bin=k,n=int(mask.sum()),mean_score=pt[mask].mean(),observed_rate=y(te)[mask].mean()))
        rng=np.random.default_rng(77+j); boot=[]
        for _ in range(200):
            ix=rng.integers(0,len(te),len(te)); rr=metrics(y(te)[ix],pt[ix],t); boot.append([rr['recall'],rr['precision'],rr['fpr']])
        for k,key in enumerate(['recall','precision','fpr']):
            z=np.array([v[k] for v in boot if v[k] is not None]); uncertainty.append(dict(use_case=kind,metric=key,lower=np.quantile(z,.025),upper=np.quantile(z,.975)))
        # Robustness: mask a key feature, no retraining.
        pert=X(te).copy(); pert[cols[0]]=np.nan; pp=m.predict_proba(pert)[:,1]; stresses.append(dict(use_case=kind,scenario='first_feature_unavailable',**metrics(y(te),pp,t)))
        # Case review: model counterfactual sensitivity, not proven root cause or real appeal.
        err=np.where((pt>=t)!=y(te))[0]; fp_idx=[i for i in err if pt[i]>=t]; fn_idx=[i for i in err if pt[i]<t]; chosen_idx=fp_idx[:10]+fn_idx[:10]
        for i in chosen_idx:
            row=X(te).iloc[[i]].copy(); variants=pd.concat([row]*len(cols),ignore_index=True)
            for k,c in enumerate(cols): variants.loc[k,c]=X(tr)[c].median()
            alt=m.predict_proba(variants)[:,1]; k=int(np.argmax(abs(alt-pt[i]))); cases.append(dict(use_case=kind,case_id=te.iloc[i].case_id,error='false_positive' if pt[i]>=t else 'false_negative',score=pt[i],threshold=t,ground_truth=int(y(te)[i]),largest_tested_sensitivity=cols[k],counterfactual_score=alt[k],crosses_threshold=bool((alt[k]>=t)!=(pt[i]>=t)),review_status='simulated; human adjudication required',proposed_action='review restriction' if pt[i]>=t else 'investigate missed risk'))
    for name,rows in [('metrics',results),('threshold_grid',thresholds),('subgroup_metrics',groups),('exception_cases',cases),('drift',drift),('feature_importance',importance),('calibration',calibration),('bootstrap_intervals',uncertainty),('data_quality',quality),('robustness',stresses)]: pd.DataFrame(rows).to_csv(ROOT/'reports'/f'{name}.csv',index=False)
    print(pd.DataFrame(results).query('selected == True')[['use_case','model','split','n','positives','threshold','recall','precision','fpr','pr_auc']].to_string(index=False))
if __name__=='__main__': main()
