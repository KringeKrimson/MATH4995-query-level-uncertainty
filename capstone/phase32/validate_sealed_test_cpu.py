"""CPU fixtures for test preparation. Never opens reserved test text/gold/outcomes."""
import copy,json,sys,tempfile,shutil,os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from cryptography.exceptions import InvalidTag
from safetensors.torch import load_file
from capstone.phase32.test_workflow import sealing as s,runner as r,test_statistics as stats
from capstone.triviaqa_v2 import workflow as w

def reject(fn):
    try:fn()
    except (ValueError,InvalidTag,RuntimeError):return
    raise AssertionError('Invalid/unauthorized operation accepted')

def main():
    torch.set_num_threads(1);checks={}
    forbidden=os.path.realpath(ROOT/'outputs/research-cohort-v1/sealed/sealed_test.jsonl')
    def block_test_file(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.path.realpath(args[0])==forbidden:raise AssertionError('Actual reserved test source must not be opened in preparation')
    sys.addaudithook(block_test_file)
    protocol,expected,lock=r.metadata()
    assert len(expected)==2000 and all(x['partition']=='sealed_test' for x in expected)
    assert not protocol['execution_authorized'] and not protocol['unseal_authorized']
    checks['metadata_only2000_exact_membership_and_frozen_source_temperature_public_key_lock']=True
    reject(lambda:r.run(SimpleNamespace(execute_test_gpu=False)))
    reject(lambda:r.unseal_results(SimpleNamespace(authorize_unseal_results=False)))
    reject(lambda:stats.analyze(Path('forbidden-test-outcomes'),Path('unused'),False))
    checks['GPU_unseal_and_analysis_denied_before_any_test_or_private_key_read']=True
    # New development artifacts are exposed data; only these science caches are
    # used to validate the role adapter. No test source file is opened.
    base=ROOT/'outputs/phase32-execution-2026-10-24/gpu-version-361672148/raw/math4995-g-development-v1'
    context=load_file(str(base/'provenance/readout_context/weights.safetensors'));head=context['yes_no_head_rows_fp16'];gamma=context['final_rmsnorm_weight_fp16'];cfg=w.load_config(ROOT/'capstone/triviaqa_v2/protocol.json');temp=torch.tensor(json.loads((ROOT/protocol['temperature_file']).read_text())['temperatures_applied_float32'])
    for folder in sorted((base/'records').iterdir()):
        source=json.loads((folder/'record.json').read_text());tensors=torch.load(folder/'states.pt',map_location='cpu',weights_only=True);record=dict(source,partition='sealed_test',role='sealed_test');row={k:record[k] for k in ['question_id','question','question_sha256','component_id','partition','source_split','canonical_answer','aliases','normalized_aliases']}
        r.validate_payload(row,record,tensors,cfg,head,gamma,temp)
        assert record['generated_answer']==source['generated_answer'] and record['evaluation']==source['evaluation'] and record['scientific_scores']==source['scientific_scores']
    checks['same_science_validator_and_role_adapter_on_all500_exposed_development_caches']=True
    reject(lambda:r.validate_payload(row,dict(record,role='development_only'),tensors,cfg,head,gamma,temp))
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp);private=tmp/'keys/private.pem';public=tmp/'public.pem';s.keypair(private,public);binding={'scope':'SYNTHETIC_FIXTURE','question_id':'fixture','run_identity_sha256':'synthetic','analysis_lock_sha256':'synthetic'}
        payload=s.payload(record,tensors);blob=s.seal(payload,public.read_bytes(),binding);assert s.unseal(blob,private.read_bytes(),binding)==payload
        restored,restored_t=s.unpack(s.unseal(blob,private.read_bytes(),binding));assert restored==record
        assert all(torch.equal(restored_t[k],v) for k,v in tensors.items())
        reject(lambda:s.unseal(blob[:-1]+bytes([blob[-1]^1]),private.read_bytes(),binding))
        reject(lambda:s.unseal(blob,private.read_bytes(),dict(binding,question_id='other')))
        other_private=tmp/'other/private.pem';other_public=tmp/'other-public.pem';s.keypair(other_private,other_public);reject(lambda:s.unseal(blob,other_private.read_bytes(),binding))
        reject(lambda:s.keypair(private,public));assert private.stat().st_mode&0o777==0o600
    checks['exact_encrypted_tensor_JSON_roundtrip_AEAD_tamper_wrong_query_wrong_key_rejection_and_no_key_overwrite']=True
    # Complete2000 checkpoint fixture contains ONLY synthetic encrypted markers,
    # metadata IDs and public source/context, never actual test outcomes.
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)/'encrypted';out.mkdir();ident=r.identity(r.HERE/'protocol_v1.json');ident['data_sha256']=protocol['test_data_sha256'];ident['versions']=json.loads((ROOT/'capstone/phase3/protocol_v1.json').read_text())['baseline_runtime']
        w.write_json(out/'manifest.json',{'identity':ident,'sessions':[]});r.ref.source_snapshot(out,ident)
        runtime=json.loads((out/'provenance/runtime.json').read_text());runtime.update(working_tree_status='',cuda_visible_devices='0',CPU_threads=1,run_type='Batch');w.write_json(out/'provenance/runtime.json',runtime)
        public=(r.HERE/'public_key_v1.pem').read_bytes();marker='SYNTHETIC-SENSITIVE-MARKER'
        for index,start in enumerate(range(0,2000,25)):
            for e in expected[start:start+25]:r.commit(out,e['question_id'],{'fixture':marker},{'fixture':torch.tensor([1])},ident,public)
            r.chunk(out,index,[x['question_id'] for x in expected[start:start+25]],ident)
        for p in (out/'records').rglob('*'):
            if p.is_file():assert marker.encode() not in p.read_bytes()
        result=r.public_audit(out);assert result['records']==2000 and result['chunks']==80 and not result['outcomes_decrypted']
        with patch.object(r,'read_authorized_rows',return_value=expected),patch.object(r,'identity',return_value=ident),patch('transformers.AutoModelForCausalLM.from_pretrained',side_effect=AssertionError('No model allocation for complete checkpoint')):
            assert r.run(SimpleNamespace(execute_test_gpu=True,out=out,data=Path('not-opened')))==result
        duplicate=expected[0]['question_id'];reject(lambda:r.commit(out,duplicate,{}, {},ident,public))
        saved=out/'records'/duplicate/'payload.sealed';raw=saved.read_bytes();saved.write_bytes(raw+b'corrupt');reject(lambda:r.read_receipt(out,duplicate,ident));saved.write_bytes(raw)
        restored=Path(tmp)/'restored';r.cp.restore(out,restored);assert r.public_audit(restored)==result
    checks['synthetic2000_encrypted_atomic_commits80_chunks_no_plaintext_corruption_restore_and_complete_no_model']=True
    for p in r.HERE.glob('*.py'):compile(p.read_text(),str(p),'exec')
    # A metadata-only preflight uses the real lock, but never test rows.
    protocol,expected,lock=r.metadata();assert len(expected)==2000
    report={'status':'SEALED_TEST_WORKFLOW_CPU_PREPARATION_PASS','checks':checks,'real_test_questions_references_or_outcomes_opened':False,'real_test_GPU_inference':False,'real_test_results_unsealed':False,'reserved_test_source_open_blocked_by_process_audit_hook':True,'fixture_note':'Actual exposed development caches for numerical parity; synthetic ciphertext/metadata for2000 checkpoint recovery. No pretrained test execution is claimed.'}
    dest=ROOT/'capstone/phase32/evidence/sealed_test_cpu_validation.json';dest.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
