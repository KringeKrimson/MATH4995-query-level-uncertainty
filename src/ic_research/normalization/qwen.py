"""Qwen-only fixed R0/R2 adapter. Importing this module never loads model weights."""
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, GenerationConfig

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / 'experiments/normalization/qwen'
METADATA = ROOT/'outputs/phase4a-2026-10-26/qwen-metadata'
YES, NO, EPS = 9454, 2753, 1e-6
SUFFIX = [151645, 198, 151644, 77091, 198]


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical(x): return json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()
def digest(x): return hashlib.sha256(canonical(x)).hexdigest()
def read_jsonl(p): return [json.loads(line) for line in Path(p).read_text().split('\n') if line.strip()]


def write_json(p, x):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(p.suffix+'.tmp')
    temp.write_text(json.dumps(x, indent=2, allow_nan=False)+'\n'); temp.replace(p)


@lru_cache(maxsize=1)
def config():
    c = json.loads((HERE/'protocol_v1.json').read_text())
    if c['model']['model_revision'] != 'aa8e72537993ba99e69dfaafa59ed015b17504d1': raise ValueError('Qwen revision')
    return c


def tokenizer(path=METADATA):
    for name,expected in config()['model']['metadata_sha256'].items():
        if sha(Path(path)/name)!=expected:raise ValueError('Pinned tokenizer/model metadata bytes: '+name)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if tok.encode('Yes', add_special_tokens=False) != [YES] or tok.encode('No', add_special_tokens=False) != [NO]: raise ValueError('Yes/No tokenizer identity')
    if tok.decode([YES]) != 'Yes' or tok.decode([NO]) != 'No': raise ValueError('Yes/No decoding')
    return tok


def generation():
    # Construct afresh: never inherit sampled decoding/repetition penalty from model config.
    return GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=128, use_cache=True,
        eos_token_id=[151645,151643], pad_token_id=151643, bos_token_id=151643,
        repetition_penalty=1., length_penalty=1., no_repeat_ngram_size=0,
        temperature=None, top_p=None, top_k=None, forced_bos_token_id=None,
        forced_eos_token_id=None, bad_words_ids=None, return_dict_in_generate=False,
        output_scores=False)


def prompts(tok, question):
    if not isinstance(question, str) or not question.strip(): raise ValueError('Empty question')
    if any(t in question for t in ['<|im_start|>', '<|im_end|>', '<|endoftext|>']): raise ValueError('Reserved native ChatML text')
    result = {}
    for kind in ['answer', 'assessment']:
        messages = [{k:v.replace('{question}', question) for k,v in m.items()} for m in config()['prompts'][kind+'_message_template']]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = tok(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
        ids, offsets = encoded['input_ids'], encoded['offset_mapping']
        if len(ids)+(128 if kind=='answer' else 0)>4096: raise ValueError(kind+' context overflow')
        if ids[-5:] != SUFFIX: raise ValueError('Native suffix mismatch')
        start = text.rfind(question); end = start+len(question)
        positions = list(range(len(ids)-6, len(ids)))
        overlap = [i for i in positions if offsets[i][0]<end and offsets[i][1]>start]
        if overlap != [len(ids)-6]: raise ValueError('Six-window question overlap')
        result[kind+'_messages'] = messages; result[kind+'_prompt'] = text; result[kind+'_input_ids'] = ids
        if kind=='assessment':
            result.update(selected_positions=positions, selected_token_ids=ids[-6:],
                selected_tokens=tok.convert_ids_to_tokens(ids[-6:]), selected_offsets=[list(x) for x in offsets[-6:]],
                question_character_span=[start,end], question_overlap_positions=overlap,
                selected_causal_context_contains_question=True)
    return result


def plan_hash(plan): return digest(plan)


def weights():
    l=np.exp(-(np.arange(37,dtype=float)-36)**2); l/=l.sum()
    t=np.exp(-(np.arange(6,dtype=float)-5)**2); t/=t.sum()
    return l,t


def tensor_sha(t):
    t=t.detach().cpu().contiguous()
    return hashlib.sha256(str((str(t.dtype),tuple(t.shape))).encode()+t.view(torch.uint8).numpy().tobytes()).hexdigest()


def summarize(prob):
    l,t=weights(); p=prob.double().numpy()
    final=float(l[-1]*np.sum(p[-1]*t)); intermediate=float(np.sum(p[:-1]*l[:-1,None]*t)/l[:-1].sum())
    return dict(ic=float(np.sum(p*l[:,None]*t)), naive_average=float(p.mean()),
        top_right=float(p[-1,-1]), shared_final=final, intermediate_only=intermediate,
        saturated_zero=int((p==0).sum()), saturated_one=int((p==1).sum()))


@torch.no_grad()
def readouts(states, head, gamma):
    if torch.get_num_threads()!=1 or any(x.device.type!='cpu' for x in [states,head,gamma]): raise ValueError('One-thread CPU scientific backend')
    if states.shape!=(37,1,6,2048) or head.shape!=(2,2048) or gamma.shape!=(2048,): raise ValueError('Qwen tensor shapes')
    if any(x.dtype!=torch.float16 or not torch.isfinite(x).all() for x in [states,head,gamma]): raise ValueError('Finite shared FP16 cache')
    h,w,g=states.squeeze(1).float(),head.float(),gamma.float()
    z0=torch.nn.functional.linear(h,w)
    norm=h[:-1]*torch.rsqrt(h[:-1].square().mean(-1,keepdim=True)+EPS)
    z2=torch.cat([torch.nn.functional.linear(norm*g,w),z0[-1:]],0)
    tensors={'hidden_selected':states, 'state_mean_square':h.square().mean(-1),
             'state_rms_with_epsilon':(h.square().mean(-1)+EPS).sqrt()}
    scores={}
    for name,z in [('R0',z0),('R2',z2)]:
        m=z[...,0]-z[...,1]; p=torch.sigmoid(m)
        if name=='R2': m[-1]=tensors['R0_margins'][-1]; p[-1]=tensors['R0_p_yes'][-1]
        tensors.update({name+'_logits':z,name+'_margins':m,name+'_p_yes':p}); scores[name]=summarize(p)
    return scores,tensors


def active_context(model, full_size=True):
    c=model.config
    if model.lm_head.bias is not None or model.model.norm.variance_epsilon!=EPS: raise ValueError('Norm/head definition')
    if model.lm_head.weight.data_ptr()!=model.model.embed_tokens.weight.data_ptr(): raise ValueError('Head is not tied')
    if full_size and (c.num_hidden_layers!=36 or c.hidden_size!=2048 or not c.tie_word_embeddings or c.use_sliding_window): raise ValueError('Model architecture')
    if any(not torch.isfinite(p).all() for p in model.parameters()): raise ValueError('Nonfinite cast model parameters')
    if full_size and any(p.dtype!=torch.float16 for p in model.parameters()): raise ValueError('FP16 backbone required')
    head=model.lm_head.weight[[YES,NO]].detach().cpu().clone()
    gamma=model.model.norm.weight.detach().cpu().clone()
    return head,gamma


@torch.no_grad()
def assessment(model, tok, plan, *, fixture_model=False):
    """One native backbone prefill; two-row head avoids full-vocabulary layer grids."""
    inputs=tok(plan['assessment_prompt'],add_special_tokens=False,return_tensors='pt',truncation=False).to(model.device)
    if inputs.input_ids[0].tolist()!=plan['assessment_input_ids']: raise ValueError('Input IDs changed')
    seen={}
    def final_hook(module,args,output):
        seen['pre']=args[0][:,-6:].detach().cpu().clone()
        seen['post']=output[:,-6:].detach().cpu().clone()
    hook=model.model.norm.register_forward_hook(final_hook)
    try: result=model.model(**inputs,output_hidden_states=True,use_cache=False,return_dict=True)
    finally: hook.remove()
    count,width=(model.config.num_hidden_layers+1,model.config.hidden_size) if fixture_model else (37,2048)
    if len(result.hidden_states)!=count: raise ValueError('Returned state count')
    states=torch.stack([x[:,-6:].detach().cpu() for x in result.hidden_states])
    if states.shape!=(count,1,6,width) or not torch.equal(states[-1],seen['post']): raise ValueError('Final normalized return state')
    # Separate native FP16 projection and two-choice softmax, never substituted for scientific F32.
    gpu_states=torch.stack([x[:,-6:] for x in result.hidden_states]).squeeze(1)
    logits=torch.nn.functional.linear(gpu_states,model.lm_head.weight[[YES,NO]])
    p=torch.softmax(logits,dim=-1)[...,0]
    tensors={'native_logits_fp16':logits.detach().cpu(),'native_p_yes_fp16':p.detach().cpu(),
             'final_pre_norm_selected':seen['pre'],'final_native_normalized_selected':seen['post']}
    del inputs,result,gpu_states,logits,p
    return states,tensors


def validate_science(states,head,gamma,scores,tensors):
    """Independent float64 mathematical validator; tolerances frozen in v0.1."""
    if states.shape!=(37,1,6,2048) or states.dtype!=torch.float16 or not torch.isfinite(states).all(): raise ValueError('State cache')
    h=states.squeeze(1).double(); w=head.double(); g=gamma.double(); l,t=weights()
    if abs(sum(l)-1)>1e-12 or abs(sum(t)-1)>1e-12: raise ValueError('Weight normalization')
    for name in ['R0','R2']:
        x=h if name=='R0' else torch.cat([h[:-1]/torch.sqrt((h[:-1]**2).mean(-1,keepdim=True)+EPS)*g,h[-1:]])
        z=x@w.T; m=z[...,0]-z[...,1]
        sm,sp,sz=[tensors[name+'_'+k] for k in ['margins','p_yes','logits']]
        if any(a.shape!=shape or a.dtype!=torch.float32 or not torch.isfinite(a).all() for a,shape in [(sm,(37,6)),(sp,(37,6)),(sz,(37,6,2))]): raise ValueError('Scientific cache dimensions/precision')
        if not torch.allclose(sm.double(),m,atol=2e-4,rtol=2e-5): raise ValueError('FP64 projection reference')
        if not torch.equal(sm,sz[...,0]-sz[...,1]): raise ValueError('Saved logit/margin relation')
        if not ((sp>=0)&(sp<=1)).all() or (sp.double()-torch.sigmoid(sm.double())).abs().max()>2e-7: raise ValueError('Sigmoid reference')
        ic=math.fsum(float(sp[i,j])*float(l[i])*float(t[j]) for i in range(37) for j in range(6))
        expected=summarize(sp)
        if abs(scores[name]['ic']-ic)>1e-12 or any(abs(scores[name][k]-v)>1e-12 for k,v in expected.items()): raise ValueError('Scalar IC/components')
    for key in ['logits','margins','p_yes']:
        if not torch.equal(tensors['R0_'+key][-1],tensors['R2_'+key][-1]): raise ValueError('Final row not invariant')
    if abs((scores['R2']['ic']-scores['R0']['ic'])-l[:-1].sum()*(scores['R2']['intermediate_only']-scores['R0']['intermediate_only']))>1e-12: raise ValueError('Decomposition')
