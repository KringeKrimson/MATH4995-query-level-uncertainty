"""CPU metadata/tokenizer and tiny RANDOM model audit. NEVER loads pretrained weights."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
from transformers.models.qwen2 import modeling_qwen2

ROOT = Path(__file__).resolve().parents[2]
REVISION = 'aa8e72537993ba99e69dfaafa59ed015b17504d1'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--metadata', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1); torch.manual_seed(4995)
    cfg = json.loads((a.metadata/'config.json').read_text())
    assert cfg['num_hidden_layers'] == 36 and cfg['hidden_size'] == 2048
    assert cfg['rms_norm_eps'] == 1e-6 and cfg['tie_word_embeddings']
    index = json.loads((a.metadata/'model.safetensors.index.json').read_text())
    assert 'model.norm.weight' in index['weight_map']
    tok = AutoTokenizer.from_pretrained(a.metadata, local_files_only=True, trust_remote_code=False)
    assert tok.encode('Yes', add_special_tokens=False) == [9454]
    assert tok.encode('No', add_special_tokens=False) == [2753]
    protocol = json.loads((ROOT/'capstone/phase3/protocol_v1.json').read_text())
    fixtures = []
    for q in ['What is the capital of France?', 'Who wrote Hamlet?', 'CPU-only synthetic probe 123.', 'Synthetic U+0085 \u0085 inside a question?']:
        row = {'question': q}
        for kind in ['answer', 'assessment']:
            messages = [{k: v.replace('{question}', q) for k, v in m.items()} for m in protocol['prompts'][kind+'_message_template']]
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            ids = tok(text, add_special_tokens=False)['input_ids']
            assert ids == tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            assert ids == tok(text)['input_ids']  # pinned tokenizer adds no extra BOS
            assert ids[-5:] == [151645, 198, 151644, 77091, 198]
            offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)['offset_mapping']
            start = text.rfind(q); end = start+len(q)
            overlaps = [i for i in range(len(ids)-6, len(ids)) if offsets[i][0] < end and offsets[i][1] > start]
            assert overlaps == [len(ids)-6]
            row[kind] = {'messages': messages, 'complete_prompt': text, 'prompt_token_count': len(ids),
                         'tail_ids': ids[-12:], 'tail_tokens': tok.convert_ids_to_tokens(ids[-12:]),
                         'selected_absolute_positions': list(range(len(ids)-6, len(ids))),
                         'selected_ids': ids[-6:], 'selected_tokens': tok.convert_ids_to_tokens(ids[-6:]),
                         'selected_offsets': offsets[-6:], 'question_character_span': [start, end],
                         'selected_positions_overlapping_question': overlaps}
        fixtures.append(row)
    # Native implementation contract tested with a tiny, seeded RANDOM CPU model.
    # This is not an inference test of any pretrained Qwen checkpoint.
    tiny = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                       num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                       rms_norm_eps=cfg['rms_norm_eps'], tie_word_embeddings=True,
                       use_sliding_window=False, sliding_window=None,
                       _attn_implementation='eager')
    model = Qwen2ForCausalLM(tiny).eval()
    assert next(model.parameters()).device.type == 'cpu'
    # Non-unit gamma verifies learned channel multiplication rather than scalar RMS only.
    with torch.no_grad(): model.model.norm.weight.copy_(torch.linspace(.5, 1.5, 16))
    captured = {}
    hook = model.model.norm.register_forward_pre_hook(lambda m, args: captured.update(pre=args[0].detach().clone()))
    with torch.no_grad(): output = model(torch.tensor([[1, 3, 8, 2]]), output_hidden_states=True, use_cache=False)
    hook.remove()
    states = output.hidden_states
    assert len(states) == 3 and states[0].shape == (1, 4, 16)
    assert torch.equal(states[0], model.model.embed_tokens(torch.tensor([[1, 3, 8, 2]])))
    pre = captured['pre']
    expected = pre*torch.rsqrt(pre.square().mean(-1, keepdim=True)+1e-6)*model.model.norm.weight
    assert torch.equal(states[-1], expected)
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    assert model.lm_head.bias is None
    assert torch.equal(output.logits, model.lm_head(states[-1]))
    # Count prospective full-size parameters by shape only; NEVER instantiate full model.
    h, v, i, n, kv, heads = [cfg[k] for k in ['hidden_size','vocab_size','intermediate_size','num_hidden_layers','num_key_value_heads','num_attention_heads']]
    kvh = kv*(h//heads)
    # Embedding tied to output; per block q/k/v/o matrices, q/k/v biases, MLP, two norms.
    params = v*h+n*(2*h*h+2*h*kvh+h+2*kvh+3*h*i+2*h)+h
    weight_bytes = index['metadata']['total_size']
    assert params*2 == weight_bytes
    result = {'status': 'CPU_METADATA_TOKENIZER_AND_RANDOM_ARCHITECTURE_TEST_PASS',
              'date_hong_kong': '2026-10-26', 'model': 'Qwen/Qwen2.5-3B-Instruct', 'revision': REVISION,
              'revision_resolution': 'Public HfApi.model_info, gated=False; snapshot_download allowlist of nine metadata/tokenizer files only',
              'pretrained_weights_downloaded_or_loaded': False, 'gpu_inference_executed': False,
              'metadata_sha256': {p.name: sha(p) for p in sorted(a.metadata.iterdir()) if p.is_file()},
              'config': cfg, 'upstream_generation_config': json.loads((a.metadata/'generation_config.json').read_text()),
              'chat_template': tok.chat_template, 'tokenizer_class': type(tok).__name__,
              'yes_no': {s: {'id': tok.encode(s, add_special_tokens=False)[0], 'decoded': tok.decode(tok.encode(s, add_special_tokens=False))} for s in ['Yes','No']},
              'suffix_ids': [151645, 198, 151644, 77091, 198],
              'proposed_last_six': 'one terminal question token plus five ChatML suffix tokens for audited fixtures; verify every reserved question before inference',
              'returned_entry_count': 37, 'returned_entries': '0 embeddings; 1..35 residuals before subsequent blocks; 36 final norm output. Final pre-norm block output not returned separately.',
              'norm_and_head_source': inspect.getsourcefile(modeling_qwen2),
              'transformers_version': transformers.__version__,
              'modeling_qwen2_sha256': sha(Path(inspect.getsourcefile(modeling_qwen2))),
              'native_norm_source': inspect.getsource(modeling_qwen2.Qwen2RMSNorm),
              'tiny_random_CPU_contract_checks': ['embedding entry', 'N+1 returned states', 'final entry equals normalized final-block output', 'non-unit gamma channel scaling', 'tied bias-free output head', 'returned logits equal output projection'],
              'parameters_shape_count': params, 'weight_index_bytes': weight_bytes,
              'fp16_weights_gib': weight_bytes/2**30,
              'selected_state_bytes_per_query': 37*6*2048*2,
              'license_sha256': sha(a.metadata/'LICENSE')}
    (a.out/'qwen_cpu_audit.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    (a.out/'qwen_prompt_fixtures.json').write_text(json.dumps(fixtures, indent=2)+'\n')
    print(json.dumps({k: result[k] for k in ['status','revision','parameters_shape_count','fp16_weights_gib','yes_no','returned_entry_count']}))


if __name__ == '__main__': main()
