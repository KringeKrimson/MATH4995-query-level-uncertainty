"""Frozen Qwen paired AUROC/selection definitions; no inference, no automatic unseal."""
import hashlib
import numpy as np

SEED='MATH4995-QWEN-R0R2-v1-2026-10-26'


def ranks(s):
    order=np.argsort(s,kind='stable');z=np.asarray(s)[order]
    starts=np.r_[0,np.flatnonzero(z[1:]!=z[:-1])+1];ends=np.r_[starts[1:],len(s)]
    r=np.empty(len(s));r[order]=np.repeat((starts+ends+1)/2,ends-starts);return r


def auc(y,s):
    y=np.asarray(y,bool);p=int(y.sum());n=len(y)-p
    return None if not p or not n else float((ranks(s)[y].sum()-p*(p+1)/2)/(p*n))


def paired_interval(y,raw,norm,replicates=10000):
    y=np.asarray(y,bool);pos=np.flatnonzero(y);neg=np.flatnonzero(~y)
    if not len(pos) or not len(neg):return None
    rng=np.random.Generator(np.random.PCG64(4995));lab=np.r_[np.ones(len(pos),bool),np.zeros(len(neg),bool)];delta=[]
    for _ in range(replicates):
        ix=np.r_[rng.choice(pos,len(pos),replace=True),rng.choice(neg,len(neg),replace=True)]
        delta.append(auc(lab,np.asarray(norm)[ix])-auc(lab,np.asarray(raw)[ix]))
    return np.quantile(delta,[.025,.975],method='linear').tolist()


def summary(records,partition):
    if partition not in ['development','sealed_test'] or len(records)!=(100 if partition=='development' else 2000):raise ValueError('Exact partition only')
    if any(r['partition']!=partition for r in records):raise ValueError('Mixed partitions')
    y=np.array([r['correct'] for r in records],bool);ids=[r['question_id'] for r in records]
    tie=[hashlib.sha256((SEED+':'+q).encode()).hexdigest() for q in ids];k=len(y)//4
    out=dict(status='EXPLORATORY_DEVELOPMENT_ONLY' if partition=='development' else 'PROSPECTIVE_QWEN_TEST_PRIMARY',n=len(y),positive=int(y.sum()),accuracy=float(y.mean()),methods={})
    for score in ['ic','intermediate_only','naive_average','top_right']:
        v={n:np.array([r['scientific_scores'][n][score] for r in records]) for n in ['R0','R2']}
        selected={n:set(sorted(range(len(y)),key=lambda i:(-v[n][i],tie[i]))[:k]) for n in v}
        a,b=ranks(v['R0']),ranks(v['R2']);den=np.std(a)*np.std(b)
        i,j=np.triu_indices(len(y),1)
        out['methods'][score]=dict(R0_auroc=auc(y,v['R0']),R2_auroc=auc(y,v['R2']),
            spearman=None if den==0 else float(np.corrcoef(a,b)[0,1]),strict_pair_reversals=int((np.sign(v['R0'][i]-v['R0'][j])*np.sign(v['R2'][i]-v['R2'][j])<0).sum()),
            accepted_k=k,accepted_overlap=len(selected['R0']&selected['R2']),churn=1-len(selected['R0']&selected['R2'])/k,
            accepted_errors={n:int((~y[list(selected[n])]).sum()) for n in v})
    r0=np.array([r['scientific_scores']['R0']['ic'] for r in records]);r2=np.array([r['scientific_scores']['R2']['ic'] for r in records])
    ci=paired_interval(y,r0,r2);estimate=None if auc(y,r0) is None else auc(y,r2)-auc(y,r0)
    interpretation='undefined_one_class' if ci is None else ('practically_small' if ci[0]>-.01 and ci[1]<.01 else 'meaningful_positive' if ci[0]>.01 else 'meaningful_negative' if ci[1]<-.01 else 'unresolved')
    out['primary_R2_minus_R0']=dict(estimate=estimate,interval95=ci,practical_margin=[-.01,.01],replicates=10000,seed=4995,interpretation=interpretation if partition=='sealed_test' else 'exploratory_only',small_class_warning=min(int(y.sum()),int((~y).sum()))<100)
    out['supplementary_evaluators']={key:dict(positive=sum(r['evaluation'][key] for r in records),disagreements=sum(r['evaluation'][key]!=r['correct'] for r in records)) for key in ['primary_rouge_correct','strict_alias_em_correct','max_alias_rouge_correct']}
    out['token_f1_mean_continuous']=float(np.mean([r['evaluation']['max_alias_token_f1'] for r in records]))
    out['generation']=dict(cap_count=sum(r['hit_length_limit'] for r in records),token_quantiles=np.quantile([r['generated_tokens'] for r in records],[0,.5,.95,1]).tolist())
    return out
