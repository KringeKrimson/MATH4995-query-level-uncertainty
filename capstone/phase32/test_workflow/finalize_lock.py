"""Hash the fixed scientific/analysis implementation; no research data reads."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent

def main():
    paths=['capstone/phase3/cohort_manifest_v1.json','capstone/phase3/protocol_v1.json','capstone/phase31/development_protocol_v1.json','capstone/phase31/evidence/frozen_temperatures_v1.json','capstone/extension_g/development.py','capstone/extension_g/readouts.py','capstone/extension_g/reference.py','capstone/extension_g/checkpoints.py','capstone/triviaqa_v2/workflow.py','capstone/triviaqa_v2/evaluation.py','capstone/triviaqa_v2/protocol.json','capstone/triviaqa/workflow.py','capstone/kaggle/support.py','ql_uncertainty/internal_confidence.py','ql_uncertainty/prompt.py','ql_uncertainty/utils.py','capstone/phase32/analyze_development.py','capstone/phase32/verify_analysis.py','capstone/phase32/development_analysis_spec_v1.json']
    paths += [str(p.relative_to(ROOT)) for p in HERE.glob('*.py') if p.name!='finalize_lock.py']
    paths += [str((HERE/n).relative_to(ROOT)) for n in ['protocol_v1.json','public_key_v1.pem','requirements-sealing.txt']]
    lock={'version':'G-test-code-analysis-lock-v1','code_analysis_finalized':True,'source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sorted(paths)},'n_test_fixed':2000,'primary':'AUROC(R2 IC)-AUROC(R0 IC)','bootstrap':{'replicates':10000,'seed':4995,'rng':'NumPy PCG64','method':'paired_class_stratified_query_percentile','confidence':.95},'practical_margin':.01,'boundary_touch':'unresolved','test_k25_percent':500,'temperature_refit':False,'primary_method_selection':False,'execution_authorized':False,'unseal_authorized':False,'requirement':'CPU preparation must PASS; this lock never grants execution or unseal authorization'}
    (HERE/'code_analysis_lock_v1.json').write_text(json.dumps(lock,indent=2)+'\n')
    print('Code/analysis lock written. No test text/gold/outcomes read; no GPU/unseal authorization.')
if __name__=='__main__':main()
