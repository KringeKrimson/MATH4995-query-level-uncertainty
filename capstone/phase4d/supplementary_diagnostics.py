"""Fixed descriptive tables from the already validated local analysis; no inference."""
import argparse
import collections
import csv
import json
from pathlib import Path


def summarize(base):
    summary=json.loads((base/'summary.json').read_text())
    audit=json.loads((base/'independent_numpy_scientific_audit.json').read_text())
    assert summary['status']=='PROSPECTIVE_QWEN_TEST_PRIMARY'
    assert audit['status']=='ALL2000_SECOND_SCIENTIFIC_RECONSTRUCTION_PASS_BEFORE_STATISTICS'
    rows=list(csv.DictReader((base/'per_example.csv').open()))
    assert len(rows)==len({r['question_id'] for r in rows})==summary['n']==2000
    def boolean(value):
        assert value in ['True','False','1','0']
        return value in ['True','1']
    assert sum(boolean(r['primary_correct']) for r in rows)==summary['positive']
    result=dict(status='FIXED_DESCRIPTIVE_DIAGNOSTICS_ONLY_NO_NEW_LABELS_OR_THRESHOLDS',evaluator_confusion={},weighted_score_ties={})
    for name,column in [('strict_alias_em_correct','strict_alias_correct'),('max_alias_rouge_correct','max_alias_rouge_correct')]:
        result['evaluator_confusion'][name]={f'primary_{x}_diagnostic_{y}':sum(boolean(r['primary_correct'])==x and boolean(r[column])==y for r in rows) for x in [False,True] for y in [False,True]}
        assert sum(boolean(r[column]) for r in rows)==summary['supplementary_evaluators'][name]['positive']
    for variant in ['R0','R2']:
        counts=collections.Counter(float(r[variant+'_ic']) for r in rows)
        result['weighted_score_ties'][variant]=dict(unique_scores=len(counts),tied_unordered_pairs=sum(n*(n-1)//2 for n in counts.values()))
    result['EOS_count']=summary['generation_details']['EOS_count']
    (base/'supplementary_diagnostics.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis',type=Path,required=True)
    print(json.dumps(summarize(parser.parse_args().analysis),indent=2))
