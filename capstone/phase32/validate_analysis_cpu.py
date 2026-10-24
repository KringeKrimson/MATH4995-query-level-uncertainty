"""Synthetic analysis checks only; no reserved model outcomes or test data."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from capstone.phase32.analyze_development import auc,auc_pairs,rank_changes,bootstrap
from capstone.phase32.verify_analysis import pair_bootstrap

def main():
    for seed in range(20):
        rng=np.random.default_rng(seed);y=np.r_[np.ones(17),np.zeros(23)];s=rng.integers(0,6,len(y));assert abs(auc(y,s)-auc_pairs(y,s))<1e-14
    assert auc([1,0],[1,0])==1 and auc([1,0],[0,1])==0 and auc([1,0],[1,1])==.5
    assert auc([1,1],[0,1]) is None
    assert rank_changes([1,2,3],[2,4,6])['strict_order_reversals']==0
    assert rank_changes([1,2,3],[3,2,1])['strict_order_reversals']==3
    result=bootstrap([1,0,1,0],[.9,.1,.5,.3],[.9,.1,.5,.3],100);assert result['interval95']==[0.,0.]
    a=bootstrap([1,0,1,0],[.9,.1,.5,.3],[.8,.7,.1,.2],100);b=bootstrap([1,0,1,0],[.9,.1,.5,.3],[.8,.7,.1,.2],100);assert a==b
    fixture=np.random.default_rng(7);y=np.r_[np.ones(17),np.zeros(23)];first=fixture.integers(0,6,40);second=fixture.integers(0,6,40)
    assert np.allclose(bootstrap(y,first,second,400)['interval95'],pair_bootstrap(y,first,second,400),rtol=0,atol=1e-12)
    for rel in ['analyze_development.py','plot_development.py','verify_analysis.py']:compile((Path(__file__).parent/rel).read_text(),rel,'exec')
    out=Path(__file__).parent/'evidence';out.mkdir(exist_ok=True)
    report={'status':'SYNTHETIC_DEVELOPMENT_ANALYSIS_CPU_PASS','tie_aware_rank_AUROC_vs_independent_pairs':True,'perfect_reversed_tied_one_class_cases':True,'positive_scale_ranking_and_reversal_counts':True,'paired_bootstrap_identity_zero_and_seed_reproducibility':True,'independent_pair_matrix_bootstrap_interval_agreement':True,'development_or_test_outcomes_read':False,'new_GPU_inference':False}
    (out/'analysis_cpu_validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
