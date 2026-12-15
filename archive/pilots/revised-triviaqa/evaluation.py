"""Approved reconstructed correctness target; supplementary labels stay separate."""
from collections import Counter
import hashlib
import importlib.metadata
from pathlib import Path

from rouge_score import rouge_scorer, tokenizers, tokenize, scoring
from capstone.triviaqa.workflow import normalize_answer

SCORER = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)


def token_f1(prediction, reference):
    a, b = normalize_answer(prediction).split(), normalize_answer(reference).split()
    common = sum((Counter(a) & Counter(b)).values())
    return 2*common/(len(a)+len(b)) if common else 0.0


def evaluate_answer(answer, row):
    if not isinstance(answer, str):
        raise ValueError('Full decoded answer must be a string')
    canonical = row['canonical_answer']
    if not canonical.strip() or not any(a.strip() for a in row['aliases']+row['normalized_aliases']):
        raise ValueError('Missing frozen reference metadata')
    aliases = sorted(set([canonical]+row['aliases']+row['normalized_aliases']))
    score = SCORER.score(canonical, answer)['rougeL']
    maximum = max(SCORER.score(a, answer)['rougeL'].fmeasure for a in aliases)
    gold = {normalize_answer(a) for a in row['aliases']+row['normalized_aliases']}
    gold.discard('')
    normalized = normalize_answer(answer)
    return {'canonical_rougeL_precision': score.precision,
            'canonical_rougeL_recall': score.recall,
            'canonical_rougeL_f1': score.fmeasure,
            'primary_rouge_correct': int(score.fmeasure > .3),
            'strict_alias_em_correct': int(bool(normalized) and normalized in gold),
            'max_alias_rougeL_f1': maximum,
            'max_alias_rouge_correct': int(maximum > .3),
            'max_alias_token_f1': max(token_f1(answer, a) for a in aliases)}


def evaluator_identity():
    return {'policy': 'canonical_rougeL_f1_gt_0_3_RECONSTRUCTED',
            'historical_evaluator_recovered': False, 'type': 'rougeL',
            'threshold': 'unrounded F1 strictly > 0.3', 'use_stemmer': False,
            'answer_scope': 'entire decoded continuation, special tokens skipped, outer whitespace stripped',
            'rouge_score_version': importlib.metadata.version('rouge-score'),
            'source_sha256': {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                              for m in [rouge_scorer, tokenizers, tokenize, scoring]}}
