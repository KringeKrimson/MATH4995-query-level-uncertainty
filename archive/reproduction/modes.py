"""Prompt/position plans only. No changes to ql_uncertainty or its method."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ql_uncertainty.utils import create_prompt, last_index

CURRENT = 'CURRENT_CODE_BEHAVIOR'
REFERENCE = 'PAPER_REFERENCE_BEHAVIOR'
MODES = (CURRENT, REFERENCE)


def load_inputs():
    rows = [json.loads(s) for s in (ROOT/'capstone/data/gsm8k_phi3_first20.jsonl').read_text().splitlines()][:10]
    refs = [json.loads(s) for s in (ROOT/'capstone/data/authors_gsm8k_phi3_first20.jsonl').read_text().splitlines()][:10]
    if len(rows) != 10 or any(r['query'] != s['query'] for r, s in zip(rows, refs)):
        raise ValueError('First ten samples/reference queries do not align.')
    return rows, refs


def plan(tokenizer, question, mode, reference_tokens):
    messages = create_prompt(question, [])
    if mode == REFERENCE:
        suffix = ' </Question>'
        if not messages[-1]['content'].endswith(suffix):
            raise ValueError('Upstream prompt changed; reference reconstruction must be reviewed.')
        messages[-1]['content'] = messages[-1]['content'][:-len(suffix)]
    elif mode != CURRENT:
        raise ValueError(mode)
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded = tokenizer(prompt, padding=True, return_tensors='pt', truncation=True)
    ids = encoded.input_ids[0].tolist()
    if ids != tokenizer(prompt, truncation=False)['input_ids']:
        raise ValueError('Unexpected truncation.')
    tokens = tokenizer.convert_ids_to_tokens(ids)
    start = last_index(tokens, 'Question') + 2
    retained = tokens[start:]
    if mode == REFERENCE and retained != reference_tokens:
        raise ValueError('Reconstructed retained token sequence differs from the stored reference.')
    expected = 2 if mode == CURRENT else 3
    positions = list(range(start, len(tokens)))[-3:]
    if len(positions) != expected:
        raise ValueError(f'{mode}: expected {expected} selected tokens, got {len(positions)}')
    if tokens[-2:] != ['<|end|>', '<|assistant|>']:
        raise ValueError('Pinned Phi-3 suffix changed.')
    targets = [tokenizer.encode(w, add_special_tokens=False) for w in ('Yes', 'No')]
    decoded = [tokenizer.decode(x).strip() for x in targets]
    if targets != [[3869], [1939]] or decoded != ['Yes', 'No']:
        raise ValueError(f'Unexpected Yes/No encoding: {targets}, {decoded}')
    return {'mode': mode, 'messages': messages, 'prompt': prompt, 'input_ids': ids,
            'input_tokens': tokens, 'retained_start_position': start,
            'retained_token_count': len(retained), 'selected_positions': positions,
            'selected_token_ids': [ids[i] for i in positions],
            'selected_tokens': [tokens[i] for i in positions],
            'selected_relative_positions': list(range(-expected, 0)),
            'end_tokens': [{'position': i, 'relative_position': i-len(tokens),
                            'token': tokens[i], 'token_id': ids[i]}
                           for i in range(max(0, len(tokens)-12), len(tokens))],
            'yes_no_ids': targets, 'yes_no_decoded': decoded,
            'reference_retained_tokens_match': mode == REFERENCE,
            'reference_prompt_status': 'token-position reconstruction; historical system prompt unknown'}


def main():
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser(description='Offline tokenizer audit; no weights or inference.')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads((ROOT/'capstone/config.json').read_text())
    tokenizer = AutoTokenizer.from_pretrained(cfg['model_name'], revision=cfg['model_revision'],
                                             cache_dir=str(ROOT/'.hf-cache'), local_files_only=True,
                                             trust_remote_code=False)
    tokenizer.pad_token = tokenizer.eos_token
    rows, refs = load_inputs()
    samples = [{'source_index': r['source_index'], 'raw_question': r['query'],
                'modes': {m: plan(tokenizer, r['query'], m, ref['query_tokens']) for m in MODES}}
               for r, ref in zip(rows, refs)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'status': 'PASS', 'inference_performed': False,
                                    'samples': samples}, indent=2, ensure_ascii=False)+'\n')
    print('PASS: ten questions, both prompt plans, IDs and reference token sequences checked offline.')


if __name__ == '__main__':
    main()
