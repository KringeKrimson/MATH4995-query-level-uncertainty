"""Read-only Phase 2.1 evidence: frozen answers, evaluator fixtures, exposure counts.

No model loading, inference, readout variants, future sampling or partitioning.
Requires the local historical evidence downloads and cached validation Parquet.
"""
import argparse
import csv
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'capstone/triviaqa'))
import workflow as w


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        # The downloaded author files use JSON Lines despite .json suffixes.
        yield from (json.loads(line) for line in stream if line.strip())


def verify_inventory(actual, expected):
    if actual != expected:
        raise ValueError('Historical exposure inventory missing, added or changed; preserve and investigate')


def main():
    from rouge_score.rouge_scorer import RougeScorer
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    base = ROOT / 'outputs/triviaqa-pilot-execution-2026-10-23/gpu-version-361508749/triviaqa-debug20'
    assert not args.out.resolve().is_relative_to(base.resolve())
    args.out.mkdir(parents=True, exist_ok=True)
    before = {str(p.relative_to(base)): digest(p) for p in sorted(base.rglob('*')) if p.is_file()}
    archive = base.with_suffix('.zip')
    assert digest(archive) == '7857ca4ccd315682730b62154000471cddba643d03606c8782c25aa60c172d61'
    rows = w.read_jsonl(ROOT / 'capstone/triviaqa/data/debug20.jsonl')
    scorer = RougeScorer(['rougeL'], use_stemmer=False)
    prior = {}
    with (ROOT / 'capstone/checks/triviaqa_pilot_2026-10-23/evaluator_comparison.csv').open() as stream:
        prior = {r['question_id']: r for r in csv.DictReader(stream)}
    review_ids = ['odql_109', 'wh_2069', 'qw_2634', 'sfq_19244', 'qw_15800', 'odql_12441']
    cases, lengths, flags = [], [], []
    for row in rows:
        record = w.valid_saved(base / 'records' / row['question_id'])
        assert record is not None
        assert all(record[k] == v for k, v in row.items())
        answer, reference = record['generated_answer'], row['canonical_answer']
        score = scorer.score(reference, answer)['rougeL']
        aliases = sorted(set(row['aliases'] + row['normalized_aliases'] + [reference]))
        maximum = max(scorer.score(a, answer)['rougeL'].fmeasure for a in aliases)
        assert int(prior[row['question_id']]['strict_em_label']) == record['correct'] == w.label_answer(answer, row)
        assert abs(score.fmeasure-float(prior[row['question_id']]['rougeL_f1_canonical'])) < 1e-12
        assert abs(maximum-float(prior[row['question_id']]['rougeL_f1_max_alias'])) < 1e-12
        ids = record['generated_token_ids']
        capped = len(ids) == 64 and ids[-1] not in [32000, 32001, 32007]
        assert capped == record['hit_length_limit']
        lengths.append(len(ids)); flags.append(capped)
        if row['question_id'] in review_ids:
            cases.append({**row, 'generated_answer': answer, 'generated_token_ids': ids,
                          'automatic_labels': {'strict_alias_em': record['correct'],
                                               'canonical_rougeL_f1_gt_0_3_proxy': int(score.fmeasure > .3),
                                               'max_alias_rougeL_f1_gt_0_3_proxy': int(maximum > .3)},
                          'canonical_rougeL': dict(zip(['precision','recall','f1'], score)),
                          'max_alias_rougeL_f1': maximum,
                          'generated_token_count_including_stop_if_present': len(ids),
                          'stop_token_present_at_end': ids[-1] in [32000,32001,32007],
                          'hit_length_limit': capped,
                          'answer_messages': record['answer_messages'],
                          'assessment_messages': record['assessment_messages'],
                          'selected_tokens': record['selected_tokens'],
                          'record_sha256': digest(base/'records'/f"{row['question_id']}.json")})
    # Synthetic lexical counterexamples, not generated answers or new labels.
    fixtures = {
        'correct_year_not_in_single_range_reference': scorer.score('1718 - 1779', '1750')['rougeL'].fmeasure,
        'negation_still_passes_lexical_threshold': scorer.score('MEUSE', 'not Meuse')['rougeL'].fmeasure,
        'wrong_death_year_still_passes_threshold': scorer.score('1718 - 1779', '1718 1900')['rougeL'].fmeasure}
    assert fixtures['correct_year_not_in_single_range_reference'] == 0
    assert fixtures['negation_still_passes_lexical_threshold'] > .3
    assert fixtures['wrong_death_year_still_passes_threshold'] > .3
    assert w.question_key('Who wrote Hamlet?') == w.question_key(' WHO wrote Hamlet！ ')
    assert w.question_key('born in 1718?') != w.question_key('born in 1779?')

    evidence = ROOT.parent / '.audit/evidence'
    paths = sorted(set(list((evidence/'hf/label').glob('*.json')) +
                       list((evidence/'hf-compact').glob('*.jsonl.gz')) +
                       list((ROOT/'eval_ql_uncertainty').rglob('*.json'))))
    # This phase's checked-in receipt freezes the complete available inventory.
    # A missing redundant file must not silently weaken the exclusion claim.
    frozen = json.loads((Path(__file__).parent/'evidence/cpu_validation.json').read_text())
    expected_inventory = {r['path']:r['sha256'] for r in frozen['author_source_inventory']}
    actual_inventory = {str(path.relative_to(ROOT.parent)):digest(path) for path in paths}
    verify_inventory(actual_inventory, expected_inventory)
    author_keys, trivia_keys, inventory = set(), set(), []
    for path in paths:
        keys = set(); count = 0
        for record in read_rows(path):
            if isinstance(record.get('query'), str):
                keys.add(w.question_key(record['query'])); count += 1
        assert count, f'No query text: {path}'
        author_keys |= keys
        if 'trivia' in path.name:
            trivia_keys |= keys
        inventory.append({'path': str(path.relative_to(ROOT.parent)), 'sha256': digest(path),
                          'rows': count, 'unique_question_hashes': len(keys)})
    debug_keys = {w.question_key(r['question']) for r in rows}
    gsm = w.read_jsonl(ROOT/'capstone/data/gsm8k_phi3_first20.jsonl')
    debug_keys |= {w.question_key(r.get('question', r.get('query'))) for r in gsm}
    cfg = json.loads((ROOT/'capstone/triviaqa/protocol.json').read_text())
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg['model_name'], revision=cfg['model_revision'],
        cache_dir=str(ROOT/'.hf-cache'), local_files_only=True, trust_remote_code=False)
    tokenizer.pad_token = tokenizer.eos_token
    plans = [w.prompts(tokenizer, r['question'], cfg) for r in rows]
    for row, plan in zip(rows, plans):
        saved = json.loads((base/'records'/f"{row['question_id']}.json").read_text())
        assert all(saved[k] == v for k,v in plan.items())
        assert len(plan['answer_input_ids'])+128 <= 4096
    tokenizer_config = ROOT/'.hf-cache/models--microsoft--Phi-3-mini-4k-instruct/snapshots'/cfg['model_revision']/'tokenizer_config.json'
    prompt_keys = {w.question_key(r['question']) for r in cfg['answer_examples']}
    prompt_keys |= {w.question_key(r['query']) for r in cfg['assessment_examples']}
    all_excluded = author_keys | debug_keys | prompt_keys
    source = ROOT/'outputs/triviaqa-source-cache/datasets--mandarjoshi--trivia_qa/snapshots/0f7faf33a3908546c6fd5b73a660e0f8ff173c2f/unfiltered.nocontext/validation-00000-of-00001.parquet'
    assert digest(source) == '58925ac87e2e2031154899e9c1226f15d81e1675237da1a308e234b77b7bdcaf'
    # Only source IDs and question text for exclusion counts. No candidate
    # answers, output scores, selection, partitions or candidate IDs are saved.
    candidates = pq.read_table(source, columns=['question_id','question']).to_pylist()
    source_keys = {w.question_key(r['question']) for r in candidates}
    broad_upper = len(source_keys - trivia_keys - {w.question_key(r['question']) for r in rows})
    assert broad_upper == 1355 and broad_upper < 3000
    after = {str(p.relative_to(base)): digest(p) for p in sorted(base.rglob('*')) if p.is_file()}
    assert before == after
    receipt = {
        'status': 'PHASE21_CPU_EVIDENCE_PASS_PROTOCOL_NOT_APPROVED',
        'date_hong_kong': '2026-10-24', 'gpu_inference_executed': False,
        'extension_G_implemented': False, 'future_cohort_selected': False,
        'frozen_pilot_file_count': len(before), 'frozen_pilot_unchanged': before == after,
        'frozen_pilot_tree_sha256': hashlib.sha256(json.dumps(before,sort_keys=True).encode()).hexdigest(),
        'raw_archive_sha256': digest(archive), 'pilot_questions':20,
        'all_twenty_existing_automatic_labels_and_rouge_scores_reproduced': True,
        'generation': {'cap_hits': sum(flags), 'cap_fraction':sum(flags)/20,
                       'token_total_including_stop_if_present':sum(lengths),
                       'median_tokens':statistics.median(lengths), 'maximum_tokens':max(lengths),
                       'noncapped_mean_tokens':statistics.mean(n for n,f in zip(lengths,flags) if not f)},
        'synthetic_lexical_counterexamples':fixtures,
        'tokenizer_only_audit': {'all_20_prompt_plans_identical_to_frozen_pilot': True,
            'assessment_token_range': [min(len(p['assessment_input_ids']) for p in plans),max(len(p['assessment_input_ids']) for p in plans)],
            'maximum_answer_input_tokens':max(len(p['answer_input_ids']) for p in plans),
            'all_20_answer_inputs_fit_proposed_128_token_budget':True,
            'future_source_context_fit_verified':False,
            'tokenizer_config_sha256':digest(tokenizer_config)},
        'exposure': {'source_validation_rows':len(candidates), 'unique_validation_question_hashes':len(source_keys),
                     'all_author_unique_question_hashes':len(author_keys),
                     'trivia_author_unique_question_hashes':len(trivia_keys),
                     'trivia_author_plus_pilot_remaining_upper_bound':broad_upper,
                     'remaining_after_all_local_exact_exclusions_before_near_dedup':len(source_keys-all_excluded),
                     'pilot_overlap_with_trivia_author_hashes':sum(w.question_key(r['question']) in trivia_keys for r in rows),
                     'all_exclusion_hash_count':len(all_excluded),
                     'all_exclusion_set_sha256':hashlib.sha256(('\n'.join(sorted(all_excluded))+'\n').encode()).hexdigest(),
                     'candidate_labels_or_scores_inspected':False,
                     'near_duplicate_filter_executed':False},
        'author_source_inventory':inventory,
        'package_versions':{name:importlib.metadata.version(name) for name in ['rouge-score','pyarrow']},
        'limitation':'Counts establish validation-split infeasibility, not clean train eligibility or complete semantic deduplication.'}
    (args.out/'cases.json').write_text(json.dumps(sorted(cases,key=lambda r:review_ids.index(r['question_id'])),indent=2,ensure_ascii=False)+'\n')
    (args.out/'cpu_validation.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='author_source_inventory'},indent=2))


if __name__ == '__main__':
    main()
