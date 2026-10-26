"""Freeze Qwen source/statistical/model/cohort identities before any pretrained run."""
import inspect
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from capstone.phase4b import adapter as a


def main():
    from transformers.models.qwen2 import modeling_qwen2
    manifest=json.loads((a.HERE/'cohort_manifest_v1.json').read_text())
    audit=json.loads((a.HERE/'evidence/cpu_validation.json').read_text())
    assert audit['status']=='QWEN_PHASE4B_CPU_VALIDATION_PASS'
    for rel,expected in audit['source_sha256'].items():
        if a.sha(ROOT/rel)!=expected:raise ValueError('Scientific code changed since CPU validation: '+rel)
    paths=[a.HERE/n for n in ['adapter.py','workflow.py','statistics.py','analyze_development.py','protocol_v1.json','generation_effective_v1.json','public_key_v1.pem','cohort_manifest_v1.json']]
    paths += [ROOT/n for n in ['capstone/triviaqa_v2/evaluation.py','capstone/triviaqa_v2/workflow.py','capstone/triviaqa/workflow.py','capstone/kaggle/support.py','capstone/extension_g/checkpoints.py','capstone/phase32/test_workflow/sealing.py','capstone/phase32/verify_analysis.py','capstone/phase21/proposal_v0.1.json','capstone/requirements-smoke.txt','capstone/kaggle/requirements-kaggle.txt','capstone/triviaqa_v2/requirements.txt']]
    lock=dict(version='QWEN-R0R2-code-analysis-lock-v1',date_hong_kong='2026-10-26',source_sha256={str(p.relative_to(ROOT)):a.sha(p) for p in paths},
        cohort_sha256=a.sha(a.HERE/'cohort_manifest_v1.json'),public_key_sha256=a.sha(a.HERE/'public_key_v1.pem'),
        modeling_qwen2_sha256=a.sha(Path(inspect.getsourcefile(modeling_qwen2))),
        partition_hashes={k:v['sha256'] for k,v in manifest['partitions'].items()},
        primary='AUROC(R2 weighted IC)-AUROC(R0 weighted IC)',variants=['R0','R2'],practical_margin=[-.01,.01],
        bootstrap=dict(replicates=10000,rng='NumPy PCG64',seed=4995,unit='paired correctness-class-stratified queries',interval='percentile [2.5,97.5], linear quantiles; fixed observed class counts'),
        selection=dict(coverage=.25,development_k=25,test_k=500,ties='SHA256(predeclared Qwen seed + colon + source ID)'),
        alpha=1,centers=[36,5],shape=[37,1,6,2048],final_entry_unchanged=True,
        evaluator='canonical-reference full-answer ROUGE-L F1 strictly >0.3, reconstructed',
        no_outcome_selection_or_refit=True,pretrained_execution_authorized=False,test_unseal_authorized=False)
    path=a.HERE/'analysis_lock_v1.json'
    if path.exists():
        if json.loads(path.read_text())!=lock:raise ValueError('Frozen lock differs; explicit transparent new version required')
    else:a.write_json(path,lock)
    l,t=a.weights();a.write_json(a.HERE/'evidence/positional_weights.json',dict(layer_weights=l.tolist(),token_weights=t.tolist(),final_layer_mass=float(l[-1]),
        intermediate_mass=float(l[:-1].sum()),top_right_joint_mass=float(l[-1]*t[-1]),question_token_total_mass=float(t[0]),
        suffix_token_total_mass=float(t[1:].sum()),last_three_token_mass=float(t[-3:].sum()),
        positions=['last question token','im_end','newline','im_start','assistant','newline']))
    print('Qwen code/analysis/cohort lock frozen; no pretrained execution authorized.')


if __name__=='__main__':main()
