"""CPU/stdlib-only numerical and artifact contracts for dual-mode runs."""
import hashlib
import math

CURRENT = 'CURRENT_CODE_BEHAVIOR'
REFERENCE = 'PAPER_REFERENCE_BEHAVIOR'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def question_hash(question):
    return hashlib.sha256(question.encode()).hexdigest()


def decay(length):
    weights = [math.exp(-(length-1-i)**2) for i in range(length)]
    return [w/sum(weights) for w in weights]


def validate(record):
    mode = record['mode']
    require(mode in (CURRENT, REFERENCE), 'Unknown mode')
    k = 2 if mode == CURRENT else 3
    layers = record['num_hidden_layers'] + 1
    require(record['num_hidden_layers'] == (2 if record['tiny_validation'] else 32), 'Hidden layer count')
    matrix = record['p_yes_layer_selected']
    require(len(matrix) == layers and all(len(r) == k for r in matrix), 'Selected matrix dimensions')
    retained = record['p_yes_layer_retained']
    require(len(retained) == layers and all(len(r) == record['retained_token_count'] for r in retained),
            'Retained matrix dimensions')
    require(all(matrix[i] == retained[i][-k:] for i in range(layers)), 'Selected/retained matrix mismatch')
    require(all(math.isfinite(v) and 0 <= v <= 1 for row in retained for v in row), 'P(YES) range/finite check')
    require(record['yes_no_ids'] == [[3869], [1939]] and record['yes_no_decoded'] == ['Yes', 'No'], 'Yes/No decode')
    require(record['question_sha256'] == question_hash(record['raw_question']), 'Question identity')
    positions = record['selected_positions']
    require(positions == list(range(len(record['input_ids'])-k, len(record['input_ids']))), 'Token positions')
    require(record['selected_relative_positions'] == list(range(-k, 0)), 'Relative positions')
    require(record['selected_tokens'] == [record['input_tokens'][i] for i in positions], 'Token strings')
    require(record['selected_token_ids'] == [record['input_ids'][i] for i in positions], 'Token IDs')
    require(record['selected_tokens'][-2:] == ['<|end|>', '<|assistant|>'], 'Chat suffix')
    require(record['layer_indices'] == list(range(layers)), 'Layer indexing')
    require(record['locality_w'] == 1.0, 'Attenuation setting')
    for name, length in [('layer_weights', layers), ('token_weights', k)]:
        weights = record[name]
        require(all(math.isfinite(w) and w >= 0 for w in weights), 'Invalid attenuation weight')
        require(len(weights) == length and abs(sum(weights)-1) <= 1e-12, 'Weight normalization')
        require(all(abs(a-b) <= 1e-12 for a,b in zip(weights, decay(length))), 'Attenuation formula')
    rebuilt = sum(matrix[l][n]*record['layer_weights'][l]*record['token_weights'][n]
                  for l in range(layers) for n in range(k))
    require(abs(rebuilt-record['ic']) <= 1e-12, 'IC reconstruction')
    require(abs(rebuilt-record['reconstructed_ic']) <= 1e-12, 'Saved IC reconstruction')
    require(abs(matrix[-1][-1]-record['top_right_p_yes']) <= 1e-12, 'Top-right P(YES)')
    require(abs(sum(map(sum,matrix))/(layers*k)-record['naive_average_p_yes']) <= 1e-12, 'Naive average')
    return True


def compare(current, reference):
    validate(current)
    validate(reference)
    require(current['mode'] == CURRENT and reference['mode'] == REFERENCE, 'Mode order')
    for key in ['source_index', 'raw_question', 'question_sha256', 'layer_indices', 'yes_no_ids', 'tiny_validation']:
        require(current[key] == reference[key], f'Paired identity mismatch: {key}')
    require(current['selected_tokens'] == reference['selected_tokens'][-2:] and
            current['selected_token_ids'] == reference['selected_token_ids'][-2:], 'Shared suffix alignment')
    require(current['messages'][:-1] == reference['messages'][:-1], 'System instruction differs')
    require(current['messages'][-1]['content'] == reference['messages'][-1]['content']+' </Question>', 'Prompt delta')
    # Align by suffix-relative position; the unavailable current -3 column stays null.
    differences = [[None]+[b-a for a,b in zip(cr, rr[-2:])]
                   for cr,rr in zip(current['p_yes_layer_selected'], reference['p_yes_layer_selected'])]
    return {'source_index': current['source_index'], 'raw_question': current['raw_question'],
            'question_sha256': current['question_sha256'], 'difference_sign': 'REFERENCE minus CURRENT',
            'delta_top_right_p_yes': reference['top_right_p_yes']-current['top_right_p_yes'],
            'delta_naive_average_p_yes': reference['naive_average_p_yes']-current['naive_average_p_yes'],
            'delta_ic': reference['ic']-current['ic'],
            'delta_p_yes_layer_relative_token': differences, 'relative_positions': [-3,-2,-1],
            'current_aligned_p_yes': [[None]+r for r in current['p_yes_layer_selected']],
            'reference_aligned_p_yes': reference['p_yes_layer_selected'], 'sanity_checks': 'PASS'}
