
from __future__ import annotations

import copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch


def _pack(value):
    if isinstance(value, pd.DataFrame):
        return {'__disco_type__': 'dataframe', 'columns': _pack(value.columns.tolist()),
                'index': _pack(value.index.tolist()), 'index_name': _pack(value.index.name),
                'data': [_pack(value.iloc[:, i].tolist()) for i in range(value.shape[1])],
                'dtypes': [str(t) for t in value.dtypes]}
    if isinstance(value, np.ndarray):
        return {'__disco_type__': 'array', 'data': _pack(value.tolist()), 'dtype': str(value.dtype), 'shape': list(value.shape)}
    if isinstance(value, np.generic):
        return value.item()
    if value is pd.NA:
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _pack(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_pack(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool, torch.Tensor)):
        return value
    raise TypeError(f'Unsupported output value: {type(value).__name__}')


def _unpack(value):
    if isinstance(value, list):
        return [_unpack(v) for v in value]
    if isinstance(value, dict):
        if value.get('__disco_type__') == 'dataframe':
            cols = _unpack(value['columns'])
            series = [pd.Series(_unpack(v), dtype=dtype) for v, dtype in zip(value['data'], value['dtypes'])]
            frame = pd.concat(series, axis=1) if series else pd.DataFrame()
            frame.columns = cols
            frame.index = pd.Index(_unpack(value['index']), name=_unpack(value['index_name']))
            return frame
        if value.get('__disco_type__') == 'array':
            return np.asarray(_unpack(value['data']), dtype=value['dtype']).reshape(value['shape'])
        return {k: _unpack(v) for k, v in value.items()}
    return value


def _write(path, value):
    with Path(path).open('xb') as handle:
        torch.save(_pack(value), handle)


def _read(path):
    return _unpack(torch.load(path, map_location='cpu', weights_only=True))


def save_cv_results(cv_results, output_dir):
    """Save the complete CV result dict to a new CV_results.pt; return its path.

    Values may contain DataFrames, arrays, tensors and primitive containers.
    Optional selected_model and threshold_result entries are preserved.
    Existing files are not overwritten.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / 'CV_results.pt'
    _write(path, cv_results)
    return path


def load_cv_results(output_dir):
    """Load CV_results.pt from output_dir using restricted CPU deserialization."""
    return _read(Path(output_dir) / 'CV_results.pt')


def _same(left, right):
    """Compare packed CV values without changing their representation."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return left.shape == right.shape and left.dtype == right.dtype and torch.allclose(left, right, rtol=0, atol=0, equal_nan=True)
    if isinstance(left, float) and isinstance(right, float) and np.isnan(left) and np.isnan(right):
        return True
    return left == right


def save_standard_outputs(output_dir, config, selected_model, threshold_result,
                          module1_model, module2_model, module1_summary, module2_summary,
                          feature_names, data_split, development_latents, test_latents,
                          development_predictions, test_predictions,
                          development_records, test_records, test_metrics, cv_results):
    """Save final-model DISCO artifacts for development and independent test.

    data_split is a DataFrame with sample_id, patient, condition, cohort
    (development/test). Latent DataFrames have sample_id and latent_file;
    their NPZs must come from the same final Module 1. Predictions are DataFrames
    from predict and records are its aligned per-sample interpretation dicts.
    config is the initial nested configuration; selected_model and
    threshold_result are returned by the CV helpers. Returns output_dir.
    No existing output files are overwritten.
    """
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    cv_payload = {**cv_results, 'selected_model': selected_model, 'threshold_result': threshold_result}
    cv_path = root / 'CV_results.pt'
    if cv_path.exists():
        if not _same(_pack(load_cv_results(root)), _pack(cv_payload)):
            raise ValueError('Existing CV_results.pt differs from the supplied CV results, selection or threshold')
    else:
        save_cv_results(cv_payload, root)
    from .cross_validation import evaluate_predictions
    threshold = float(threshold_result['threshold'])
    development_predictions = development_predictions.copy()
    test_predictions = test_predictions.copy()
    for frame in (development_predictions, test_predictions):
        frame['predicted_label'] = (frame['predicted_probability'] >= threshold).astype(int)
    test_metrics = evaluate_predictions(test_predictions, threshold=threshold)
    names = np.asarray(feature_names, dtype=str).tolist()
    split = data_split.copy().rename(columns={'tissue_id': 'sample_id'})
    split['sample_id'] = split['sample_id'].astype(str)
    ids = split['sample_id'].tolist()
    roles = split['cohort'].tolist()
    if split.sample_id.duplicated().any() or set(roles) != {'development', 'test'}:
        raise ValueError('data_split must contain unique sample IDs and development/test cohorts')
    latents = pd.concat([development_latents.assign(cohort='development'), test_latents.assign(cohort='test')], ignore_index=True)
    latents['sample_id'] = latents['sample_id'].astype(str)
    latents = latents.set_index('sample_id')
    records = {str(r['sample_id']): r for r in [*development_records, *test_records]}
    predictions = pd.concat([development_predictions.assign(cohort='development'), test_predictions.assign(cohort='test')], ignore_index=True)
    predictions['sample_id'] = predictions['sample_id'].astype(str)
    if set(ids) != set(latents.index) or len(latents) != len(ids) or set(ids) != set(records) or len(development_records) + len(test_records) != len(ids) or set(ids) != set(predictions.sample_id) or len(predictions) != len(ids):
        raise ValueError('Cohort, latent, record and prediction sample IDs must match')
    if any(latents.loc[sid, 'cohort'] != role for sid, role in zip(ids, roles)) or any(predictions.set_index('sample_id').loc[sid, 'cohort'] != role for sid, role in zip(ids, roles)):
        raise ValueError('Latent and prediction cohorts must match data_split')
    k = int(selected_model['n_prototypes'])
    if module2_model.prototype_attention.prototypes.shape[0] != k:
        raise ValueError('Selected prototype count differs from the final Module 2 model')
    embeddings = []
    ordered = []
    selected_samples = []
    for sid, role in zip(ids, roles):
        record = records[sid]
        with np.load(latents.loc[sid, 'latent_file'], allow_pickle=False) as latent:
            cell_ids = latent['cell_id'].astype(str)
            if not np.array_equal(cell_ids, np.asarray(record['cell_id']).astype(str)) or not np.array_equal(latent['feature_names'].astype(str), names):
                raise ValueError(f'Cell or feature order differs for {sid}')
            if (record['attention'].shape != (k, len(cell_ids)) or
                record['similarity'].shape != (k, len(cell_ids)) or
                record['m_pattern'].shape != (len(names), k) or
                record['m_pattern_scaled'].shape != (len(names), k)):
                raise ValueError(f'Prototype or feature dimensions differ for {sid}')
            embeddings.append({'sample_id': sid, 'sample_role': role,
                               'condition': int(split.set_index('sample_id').loc[sid, 'condition']),
                               'cell_id': cell_ids.tolist(), 'cell_types': latent['cell_types'].astype(str).tolist(),
                               'coords_raw': torch.from_numpy(latent['coords_raw'].copy()),
                               'z': torch.from_numpy(latent['z'].copy())})
        ordered.append(record)
        prototypes = []
        for prototype_id, attention in enumerate(record['attention']):
            indices = np.flatnonzero(attention > 0)
            prototypes.append({'prototype_id': prototype_id, 'cell_index': torch.from_numpy(indices),
                               'cell_id': cell_ids[indices].tolist(),
                               'similarity': torch.as_tensor(record['similarity'][prototype_id, indices].copy()),
                               'attention_weight': torch.as_tensor(attention[indices].copy())})
        selected_samples.append({'sample_id': sid, 'sample_role': role, 'prototypes': prototypes})
    prototype_ids = list(range(k))
    # Preserve the existing lupus scoring definition: mean absolute per-sample
    # additive gene contribution, evaluated on final development records only.
    from .io import protein_contribution_table
    development_ordered = [record for record, role in zip(ordered, roles) if role == 'development']
    ranking = protein_contribution_table(development_ordered, np.asarray(names)).rename(columns={'protein_name': 'feature_name'})
    effective_config = copy.deepcopy(config)
    effective_config['module2']['n_prototypes'] = k
    effective_config['module2']['classification_threshold'] = float(threshold_result['threshold'])
    args = {'config': effective_config, 'initial_config': config, 'feature_names': names,
            'sample_ids': ids, 'sample_metadata': split, 'selected_model': selected_model,
            'threshold_result': threshold_result, 'threshold_source': 'development_oof_selected_candidate',
            'module1_summary': module1_summary, 'module2_summary': module2_summary}
    payloads = {
        'args.pt': args,
        'module1.pt': {'state_dict': module1_model.state_dict(), **module1_summary},
        'module2.pt': {'state_dict': module2_model.state_dict(), **module2_summary},
        'cell_embeddings.pt': {'sample_ids': ids, 'sample_roles': roles, 'feature_names': names, 'samples': embeddings},
        'PET.pt': {'sample_ids': ids, 'sample_roles': roles, 'feature_names': names, 'prototype_ids': prototype_ids,
                   'm_pattern': torch.as_tensor(np.stack([r['m_pattern'] for r in ordered])),
                   'm_pattern_scaled': torch.as_tensor(np.stack([r['m_pattern_scaled'] for r in ordered]))},
        'DSP_ranking.pt': {'feature_names': names, 'feature_contribution_ranking': ranking.to_dict(orient='list'), 'cohort': 'development'},
        'selected_cells.pt': {'sample_ids': ids, 'sample_roles': roles, 'prototype_ids': prototype_ids, 'samples': selected_samples},
        'predictions.pt': {'development_predictions': development_predictions, 'test_predictions': test_predictions,
                           'test_metrics': test_metrics, 'threshold': float(threshold_result['threshold'])},
        'data_split.pt': {'data_split': split},
    }
    for filename, payload in payloads.items():
        _write(root / filename, payload)
    return root


def load_standard_outputs(output_dir, files=None):
    """Load selected artifacts by name, or all ten when files is None."""
    root = Path(output_dir)
    names = ('args', 'module1', 'module2', 'cell_embeddings', 'PET', 'DSP_ranking',
             'selected_cells', 'predictions', 'CV_results', 'data_split')
    requested = names if files is None else ([files] if isinstance(files, str) else list(files))
    for name in requested:
        if name not in names:
            raise ValueError(f'Unsupported output {name!r}; choose from {names}')
        if not (root / f'{name}.pt').is_file():
            raise FileNotFoundError(f'Missing DISCO output: {root / (name + ".pt")}')
    return {name: _read(root / f'{name}.pt') for name in requested}


def load_standard_model(output_dir, device='cpu'):
    """Restore both models, ordered features, selected parameters and threshold.

    Uses the package architectures and restricted checkpoint deserialization.
    Returns eval-mode module1/module2, config, feature_names, selected_model,
    threshold_result, threshold and device; no prediction is performed.
    """
    from model.module1 import Module1System
    from model.module2 import build_model
    root = Path(output_dir)
    args = _read(root / 'args.pt')
    m1 = _read(root / 'module1.pt')
    m2 = _read(root / 'module2.pt')
    config = args['config']
    device = torch.device(device)
    module1 = Module1System(len(args['feature_names']), int(m1['n_control']), int(m1['n_disease']),
                            int(config['module1']['latent_dim']), config['module1']['pooling'],
                            float(config['module1']['lambda_grl'])).to(device)
    module1.load_state_dict(m1['state_dict'])
    module2 = build_model(len(args['feature_names']), int(config['module1']['latent_dim']), config['module2']).to(device)
    module2.load_state_dict(m2['state_dict'])
    module1.eval()
    module2.eval()
    return {'module1': module1, 'module2': module2, 'config': config, 'feature_names': args['feature_names'],
            'selected_model': args['selected_model'], 'threshold_result': args['threshold_result'],
            'threshold': args['threshold_result']['threshold'], 'device': device}
