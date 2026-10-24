"""Materialize the approved G controls without rewriting historical proposals."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    proposal=json.loads((ROOT/'capstone/phase21/proposal_v0.1.json').read_text())
    baseline=json.loads((ROOT/'capstone/triviaqa_v2/protocol.json').read_text())
    manifest=ROOT/'capstone/phase3/cohort_manifest_v1.json'
    data={'version':'MATH4995-G-protocol-v1','date_hong_kong':'2026-10-24','authority':'Phase3 user request: reservation, CPU implementation, reference notebook preparation only; stop before GPU',
          'research_plan_sha256':sha(ROOT/'capstone/research/2026-10-14_RESEARCH_DIRECTIONS_EXPANDED.md'),
          'phase21_spec_sha256':sha(ROOT/'capstone/phase21/proposal_v0.1.json'),'baseline_protocol_sha256':sha(ROOT/'capstone/triviaqa_v2/protocol.json'),
          'cohort_manifest_sha256':sha(manifest),'model':proposal['model'],'baseline_runtime':proposal['baseline_runtime'],'prompts':proposal['prompts'],
          'generation':proposal['generation'],'evaluation':proposal['evaluation'],'confidence':dict(proposal['confidence'],extension_readouts_implemented=True),
          'G_controls':dict(proposal['future_G_controls'],implementation='capstone/extension_g/readouts.py',scientific_backend='CPU torch float32, one thread; FP16 active head/norm weights upcast; float64 scale reduction and aggregation; version/source provenance locked'),
          'reference_only_policy':{'questions':500,'assessment_prefill_only':True,'generate_answers':False,'evaluate_correctness':False,'reason':'Assessment prompt depends only on question; returned states and selected positions unchanged. Reference fit needs raw margins, not answers/labels.'},
          'analysis':{'primary':'sealed-test AUROC(R2 IC) minus AUROC(R0 IC)','bootstrap':proposal['future_G_controls']['bootstrap'],'practical_margin_auroc':0.01,'test_n':2000,'sample_extension_after_test':False,'one_class_auc':'undefined; do not replace test set','ties':'half credit',
             'secondary_descriptive_only':['R1 and R3','naive-average AUROC','cellwise AUROC','margin/RMS/saturation','rank changes','accepted-answer error at top25% coverage, k=500','R0/R2 accepted-set churn = 1 - intersection/500'],
             'coverage_tie_rule':'ascending SHA256(cohort_seed + colon + source_ID), no labels','bootstrap_conditioning':'observed correctness class counts; paired shared query indices across variants','confidence_target':'approved lexical proxy, not semantic truth','primary_interpretation':'95% interval wholly above +.01 or below -.01: material change; wholly within +/-.01: practically small; otherwise unresolved. Excluding zero separately reported.'},
          'permissions':{'CPU_implementation':True,'cohort_reserved':True,'GPU_execution':False,'development_test_inference':False,'test_unsealing':False},
          'limitations':['historical concrete examples and full scoring environment unavailable','train-source prospective experiment, not direct Table1 reproduction','lexical evaluator/reference noise and verbosity retained','operational text deduplication cannot exclude all semantic dependence or model pretraining exposure']}
    assert data['research_plan_sha256']==proposal['authority']['sha256']
    assert data['generation']['max_new_tokens']==baseline['answer_generation']['max_new_tokens']==128
    p=ROOT/'capstone/phase3/protocol_v1.json';p.write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':main()
