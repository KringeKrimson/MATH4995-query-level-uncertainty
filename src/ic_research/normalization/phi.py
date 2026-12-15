"""G v1: common CPU float32 readouts of immutable selected states; no inference/labels."""
import hashlib,json
import numpy as np
import torch
EPS=1e-5
FLOOR=1e-6

def tensor_sha(t):
    t=t.detach().cpu().contiguous()
    return hashlib.sha256(str((str(t.dtype),tuple(t.shape))).encode()+t.view(torch.uint8).numpy().tobytes()).hexdigest()

def inputs(states,head,gamma):
    if states.device.type!='cpu' or head.device.type!='cpu' or gamma.device.type!='cpu':raise ValueError('Scientific readout is fixed to CPU float32')
    if states.ndim!=4 or states.shape[1]!=1 or states.shape[2]!=3 or states.shape[0]<2:raise ValueError('Expected returned-layer x 1 x last-three-token x width')
    if head.shape!=(2,states.shape[-1]) or gamma.shape!=(states.shape[-1],):raise ValueError('Shared two-row head/norm dimensions')
    if not all(torch.isfinite(x).all() for x in [states,head,gamma]):raise ValueError('Nonfinite cached inputs')
    if torch.get_num_threads()!=1:raise ValueError('Set torch CPU threads to one for the locked scientific backend')
    return states.squeeze(1).float(),head.float(),gamma.float()

def raw_logits(states,head):
    if states.device.type!='cpu' or head.device.type!='cpu' or torch.get_num_threads()!=1:raise ValueError('Locked CPU backend required')
    if states.ndim!=4 or states.shape[1:3]!=(1,3) or head.shape!=(2,states.shape[-1]):raise ValueError('Raw projection dimensions')
    if not torch.isfinite(states).all() or not torch.isfinite(head).all():raise ValueError('Nonfinite raw inputs')
    return torch.nn.functional.linear(states.squeeze(1).float(),head.float())

def weights(layers,tokens=3):
    if layers<2 or tokens!=3:raise ValueError('Returned entries and three selected tokens')
    l=np.exp(-np.square(np.arange(layers,dtype=np.float64)-(layers-1)));l/=l.sum()
    t=np.exp(-np.square(np.arange(tokens,dtype=np.float64)-2));t/=t.sum()
    return l,t

def summarize(margins,final_probabilities=None):
    if margins.dtype!=torch.float32 or not torch.isfinite(margins).all():raise ValueError('Finite common float32 margins required')
    p=torch.sigmoid(margins)
    if final_probabilities is not None:p[-1]=final_probabilities
    l,t=weights(len(p));a=p.double().numpy()
    return {'margins':margins,'p_yes':p,'ic':float(np.sum(a*l[:,None]*t[None,:],dtype=np.float64)),
            'naive_average':float(a.mean()),'top_right':float(a[-1,-1]),
            'saturated_zero':int((p==0).sum()),'saturated_one':int((p==1).sum())}

@torch.no_grad()
def scientific_readouts(states,head,gamma,temperature=None):
    h,w,g=inputs(states,head,gamma)
    raw=raw_logits(states,head);m=raw[:,:,0]-raw[:,:,1]
    result={'R0':summarize(m)};last_logits=raw[-1].clone();last_margin=m[-1].clone();last_p=result['R0']['p_yes'][-1].clone()
    normalized=h[:-1]*torch.rsqrt(h[:-1].square().mean(-1,keepdim=True)+EPS)
    for name,intermediate in [('R1',normalized),('R2',normalized*g)]:
        logits=torch.cat([torch.nn.functional.linear(intermediate,w),last_logits[None]],dim=0)
        margins=logits[:,:,0]-logits[:,:,1];margins[-1]=last_margin
        result[name]=summarize(margins,last_p)
    if temperature is not None:
        t=torch.as_tensor(temperature,dtype=torch.float32,device='cpu')
        if t.shape!=(len(h),) or not torch.isfinite(t).all() or not (t>0).all() or t[-1]!=1:raise ValueError('Finite positive per-layer temperatures; final exactly one')
        margins=m/t[:,None];margins[-1]=last_margin
        result['R3']=summarize(margins,last_p)
    for value in result.values():
        if not torch.equal(value['p_yes'][-1],last_p) or not torch.equal(value['margins'][-1],last_margin):raise AssertionError('Final returned state readout changed')
    return result

def fit_reference_temperatures(margins,ids,expected_reference_ids,provenance):
    """Only complete 500-reference raw margins. No label/answer argument exists."""
    if len(ids)!=500 or len(set(ids))!=500 or set(ids)!=set(expected_reference_ids) or len(expected_reference_ids)!=500:raise ValueError('Exactly the locked 500 unique reference IDs are required')
    if provenance.get('partition')!='reference' or not provenance.get('cohort_manifest_sha256') or not provenance.get('context_weights_sha256') or not provenance.get('source_identity_sha256'):raise ValueError('Reference-only provenance required')
    if set(provenance)-{'partition','cohort_manifest_sha256','context_weights_sha256','source_identity_sha256','fixture_only'}:raise ValueError('Unexpected reference provenance or label field')
    if margins.dtype!=torch.float32 or margins.ndim!=3 or margins.shape!=(500,33,3) or not torch.isfinite(margins).all():raise ValueError('Finite float32 500 x layers x three raw margins')
    # Stable reference reduction of already common-float32 raw margins, no labels.
    s=margins.double().square().mean((0,2)).sqrt();t=s.clamp_min(FLOOR)/s[-1].clamp_min(FLOOR);t[-1]=1
    applied=t.float()
    if not torch.isfinite(applied).all() or not (applied>0).all():raise ValueError('Unrepresentable positive temperature')
    return {'version':'G-temperature-v1','kind':'SYNTHETIC_FIXTURE_ONLY' if provenance.get('fixture_only') else 'FROZEN_REFERENCE_500',
            'provenance':provenance,'query_ids':list(ids),'raw_margin_tensor_sha256':tensor_sha(margins),
            'reference_scale_float64':s.tolist(),'temperatures_float64':t.tolist(),'temperatures_applied_float32':applied.tolist(),
            'formula':'sqrt(mean(raw_float32_margin^2 over 500 x 3)); float64 reduction; max(scale,1e-6)/max(final_scale,1e-6); T_final=1',
            'labels_used':False}
