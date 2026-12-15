"""Independent downloaded-reference audit; no inference, labels or downstream outcomes."""
import argparse,csv,hashlib,json,math,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from capstone.extension_g import reference as ref
from capstone.triviaqa_v2 import workflow as w

def main():
    from transformers import AutoTokenizer
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--data',type=Path,default=ROOT/'outputs/phase3-reference-input/reference-questions.jsonl');args=p.parse_args()
    if args.out.resolve().is_relative_to(args.base.resolve()):raise ValueError('Keep audit outside immutable raw outputs')
    args.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1);base=args.base
    before={str(p.relative_to(base)):w.sha(p) for p in base.rglob('*') if p.is_file()}
    rows=ref.load_rows(args.data);cfg=w.load_config(ROOT/'capstone/triviaqa_v2/protocol.json')
    tok=AutoTokenizer.from_pretrained(cfg['model_name'],revision=cfg['model_revision'],cache_dir=str(ROOT/'.hf-cache'),local_files_only=True,trust_remote_code=False);tok.pad_token=tok.eos_token
    standard=ref.audit(base,rows,cfg,tok,args.data)
    manifest=json.loads((base/'manifest.json').read_text());runtime=json.loads((base/'provenance/runtime.json').read_text())
    assert runtime['git_commit']=='771d8888a30d2341cab6ba6ebce407da41ed9354'
    assert len(manifest['sessions'])==1 and manifest['sessions'][0]['pending']==500 and manifest['sessions'][0]['model_allocations']==1 and 'T4' in manifest['sessions'][0]['gpu']
    assert manifest['identity']['versions']=={'torch':'2.6.0+cu124','transformers':'4.49.0','numpy':'1.26.4','tokenizers':'0.21.4','accelerate':'1.4.0','huggingface-hub':'0.36.2'}
    assert manifest['identity']['python'].startswith('3.11.13') and runtime['run_type']=='Batch'
    state=json.loads((base/'execution_status.json').read_text());assert state=={'status':'REFERENCE_EXTRACTION_COMPLETE_REVIEW_REQUIRED','records':500,'model_answers':0,'correctness_labels':0}
    expected_ids=[r['question_id'] for r in rows];assert {p.name for p in (base/'records').iterdir()}==set(expected_ids)
    assert len(list((base/'chunks').glob('*.zip')))==len(list((base/'chunks').glob('*.json')))==20
    # Inspect every archived member independently of the chunk sidecar verifier.
    for index in range(20):
        selected=expected_ids[index*25:(index+1)*25];expected={str(p.relative_to(base)):w.sha(p) for q in selected for p in (base/'records'/q).iterdir()}
        with zipfile.ZipFile(base/'chunks'/f'chunk-{index:03d}.zip') as z:
            assert len(z.namelist())==len(set(z.namelist()))==50 and set(z.namelist())==set(expected)
            assert z.testzip() is None
            for name,digest in expected.items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
    margins=[];max_ic=0.;max_probability=0.;lengths=[]
    for row in rows:
        folder=base/'records'/row['question_id'];r=json.loads((folder/'record.json').read_text());t=torch.load(folder/'states.pt',map_location='cpu',weights_only=True)
        assert not {'generated_answer','generated_token_ids','evaluation','correct','label','canonical_answer','aliases','normalized_aliases'}&set(r)
        l=[math.exp(-(32-i)**2) for i in range(33)];l=[v/sum(l) for v in l];token=[math.exp(-(2-i)**2) for i in range(3)];token=[v/sum(token) for v in token]
        rebuilt=math.fsum(float(t['p_yes_layer_selected'][i,j])*l[i]*token[j] for i in range(33) for j in range(3))
        max_ic=max(max_ic,abs(rebuilt-r['ic']));assert abs(rebuilt-r['ic'])<=1e-12
        max_probability=max(max_probability,(torch.softmax(t['yes_no_logits_selected'],dim=-1)[:,:,0].double()-t['p_yes_layer_selected']).abs().max().item())
        lengths.append(len(r['assessment_input_ids']));margins.append(t['scientific_R0_margins'].numpy())
    values=np.stack(margins);assert values.shape==(500,33,3) and values.dtype==np.float32 and np.isfinite(values).all()
    # Scalar fsum reduction shares neither Torch's nor NumPy's reduction path.
    scale=np.array([math.sqrt(math.fsum(float(v)*float(v) for v in values[:,l,:].ravel())/1500) for l in range(33)],dtype=np.float64)
    temp=np.maximum(scale,1e-6)/max(float(scale[-1]),1e-6);temp[-1]=1
    saved=json.loads((base/'frozen_temperatures_v1.json').read_text());assert saved['kind']=='FROZEN_REFERENCE_500' and not saved['labels_used'] and saved['query_ids']==expected_ids
    np.testing.assert_allclose(scale,saved['reference_scale_float64'],rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(temp,saved['temperatures_float64'],rtol=1e-12,atol=1e-12)
    assert temp.astype(np.float32).tolist()==saved['temperatures_applied_float32'] and np.isfinite(temp).all() and (temp>0).all() and temp[-1]==1
    assert before=={str(p.relative_to(base)):w.sha(p) for p in base.rglob('*') if p.is_file()}
    result={'status':'REFERENCE500_INDEPENDENT_DOWNLOADED_AUDIT_PASS','queries':500,'unique_ids':500,'chunks':20,'chunk_members':1000,'source_commit':runtime['git_commit'],'cohort_manifest_sha256':manifest['identity']['cohort_sha256'],'temperature_sha256':w.sha(base/'frozen_temperatures_v1.json'),'max_original_IC_scalar_reconstruction_error':max_ic,'max_saved_FP16_logit_probability_replay_error':max_probability,'max_scale_absolute_error_scalar_fsum':float(np.max(np.abs(scale-np.array(saved['reference_scale_float64'])))),'max_temperature_absolute_error_scalar_fsum':float(np.max(np.abs(temp-np.array(saved['temperatures_float64'])))),'assessment_token_range':[min(lengths),max(lengths)],'layer_scale_range':[float(scale.min()),float(scale.max())],'temperature_range':[float(temp.min()),float(temp.max())],'layers_at_scale_floor':np.flatnonzero(scale<1e-6).tolist(),'standard_cpu_audit':standard,'model_session':manifest['sessions'][0],'raw_bytes_unchanged':True,'no_reference_gold_or_correctness_or_generation':True,'development_inference':False,'test_outcomes_accessed':False,'source_identity':manifest['identity']}
    w.write_json(args.out/'independent_audit.json',result)
    with (args.out/'layer_scales_temperatures.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,lineterminator='\n',fieldnames=['returned_entry','scale_float64','temperature_float64','temperature_applied_float32']);writer.writeheader()
        for i in range(33):writer.writerow({'returned_entry':i,'scale_float64':saved['reference_scale_float64'][i],'temperature_float64':saved['temperatures_float64'][i],'temperature_applied_float32':saved['temperatures_applied_float32'][i]})
    print(json.dumps({k:v for k,v in result.items() if k!='source_identity'},indent=2))
if __name__=='__main__':main()
