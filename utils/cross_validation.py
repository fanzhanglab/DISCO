"""Patient-grouped DISCO cross-validation and prediction evaluation.

"""
from __future__ import annotations

import copy
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss, roc_curve
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


def _metadata(metadata):
    data = pd.DataFrame(metadata).copy()
    if 'sample_id' not in data and 'tissue_id' in data:
        data = data.rename(columns={'tissue_id': 'sample_id'})
    for key in ('sample_id', 'patient', 'condition'):
        if key not in data or data[key].isna().any():
            raise ValueError(f'Metadata requires nonmissing {key}')
    data['sample_id'] = data['sample_id'].astype(str)
    data['patient'] = data['patient'].astype(str)
    if data['sample_id'].str.strip().eq('').any() or data['patient'].str.strip().eq('').any():
        raise ValueError('Sample and patient IDs must not be empty')
    if data['sample_id'].duplicated().any() or not set(data['condition']).issubset({0, 1}) or data['condition'].nunique() != 2:
        raise ValueError('Sample IDs must be unique and conditions must include binary labels 0 and 1')
    if data.groupby('patient')['condition'].nunique().max() != 1:
        raise ValueError('Each patient must have exactly one condition')
    return data


def _validate_splits(metadata, splits):
    data = _metadata(metadata)
    splits = pd.DataFrame(splits).copy()
    if 'sample_id' not in splits and 'tissue_id' in splits:
        splits = splits.rename(columns={'tissue_id': 'sample_id'})
    if not {'sample_id', 'outer_fold', 'role'}.issubset(splits.columns) or splits[['sample_id','outer_fold','role']].isna().any().any():
        raise ValueError('Splits require sample_id, outer_fold, and role')
    splits['sample_id'] = splits['sample_id'].astype(str)
    if not splits.outer_fold.map(lambda x: isinstance(x, (int, np.integer)) and not isinstance(x, bool) and x > 0).all():
        raise ValueError('outer_fold values must be positive integers')
    roles = {'fitting', 'early_stop_validation', 'outer_holdout'}
    if set(splits.role) != roles or not len(splits.outer_fold.unique()) >= 2:
        raise ValueError('Splits require at least two folds and all three roles')
    ids = set(data.sample_id)
    for fold, frame in splits.groupby('outer_fold'):
        if frame.sample_id.duplicated().any() or set(frame.sample_id) != ids:
            raise ValueError(f'Fold {fold} must contain every development sample exactly once')
        merged = frame[['sample_id', 'role']].merge(data, on='sample_id', validate='one_to_one')
        if merged.groupby('patient').role.nunique().max() != 1:
            raise ValueError(f'Fold {fold} splits a patient across roles')
        if set(merged.role) != roles or (merged.groupby('role').condition.nunique() != 2).any():
            raise ValueError(f'Fold {fold} requires both classes in every role')
    counts = splits.loc[splits.role.eq('outer_holdout'), 'sample_id'].value_counts()
    if set(counts.index) != ids or not counts.eq(1).all():
        raise ValueError('Each sample must be outer holdout exactly once')
    # Metadata supplied with splits is untrusted: use the authoritative samples.
    return splits[['sample_id', 'outer_fold', 'role']].merge(data, on='sample_id', validate='many_to_one')


def create_cv_splits(metadata, n_folds=5, random_seed=20260820, validation_fraction=0.2):
    """Create patient-stratified outer and early-stopping splits.

    metadata is a DataFrame or records with unique sample_id (or tissue_id),
    patient, and condition (0 or 1). Each patient has one condition. n_folds
    defaults to 5, random_seed to 20260820, and validation_fraction to 0.2.
    Return a DataFrame with one sample per fold and role fitting,
    early_stop_validation, or outer_holdout. Each sample is held out once.
    Raise ValueError if the cohort cannot support stratified patient splits.
    """
    data = _metadata(metadata)
    if not isinstance(n_folds, int) or n_folds < 2 or not 0 < validation_fraction < 1:
        raise ValueError('n_folds must be >= 2 and validation_fraction between 0 and 1')
    patients = data[['patient', 'condition']].drop_duplicates().sort_values('patient').reset_index(drop=True)
    if patients.condition.value_counts().min() < n_folds:
        raise ValueError(f'Each condition needs at least {n_folds} patients')
    outer = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_seed)
    frames = []
    for fold, (_, holdout) in enumerate(outer.split(patients, patients.condition), 1):
        hold = set(patients.iloc[holdout].patient)
        inner_patients = patients.loc[~patients.patient.isin(hold)].reset_index(drop=True)
        inner = StratifiedShuffleSplit(n_splits=max(1, round(1.0 / validation_fraction)), test_size=validation_fraction, random_state=random_seed + fold)
        try:
            for fitting, validation in inner.split(inner_patients, inner_patients.condition):
                if inner_patients.iloc[fitting].condition.nunique() == 2 and inner_patients.iloc[validation].condition.nunique() == 2:
                    break
            else:
                raise ValueError('no inner split contains both classes')
        except ValueError as exc:
            raise ValueError(f'Fold {fold}: cannot construct stratified fitting and early-stop groups: {exc}') from exc
        fit = set(inner_patients.iloc[fitting].patient)
        val = set(inner_patients.iloc[validation].patient)
        frame = data.copy()
        frame['outer_fold'] = fold
        frame['role'] = np.where(frame.patient.isin(hold), 'outer_holdout', np.where(frame.patient.isin(fit), 'fitting', 'early_stop_validation'))
        if not set(frame.loc[frame.role.eq('early_stop_validation'), 'patient']) == val:
            raise ValueError('Unexpected inner split assignment')
        frames.append(frame.sort_values(['role', 'patient', 'sample_id']))
    return _validate_splits(data, pd.concat(frames, ignore_index=True))


def _prediction_arrays(predictions, probabilities=None):
    if probabilities is None:
        frame = pd.DataFrame(predictions)
        label = next((x for x in ('condition', 'true_label', 'true_condition') if x in frame), None)
        if label is None or 'predicted_probability' not in frame:
            raise ValueError('Predictions require condition/true_label/true_condition and predicted_probability')
        y, p = np.asarray(frame[label]), np.asarray(frame['predicted_probability'], dtype=float)
    else:
        y, p = np.asarray(predictions), np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) == 0 or len(y) != len(p) or not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Labels must be nonempty binary 0/1 and probabilities finite values in [0, 1] of equal length')
    return y.astype(int), p


def evaluate_predictions(predictions, probabilities=None, threshold=0.5):
    """Evaluate binary sample predictions at a fixed threshold (default 0.5).

    predictions is a DataFrame with condition, true_label, or true_condition
    and predicted_probability, or a 0/1 label vector when probabilities is
    a matching vector. Probabilities must be finite and in [0, 1]. Return a
    dict of AUROC, log_loss, threshold, accuracy, sensitivity, specificity,
    balanced_accuracy, TN, FP, FN and TP. Undefined class metrics are NaN.
    Raise ValueError for malformed input or a nonfinite threshold.
    """
    y, p = _prediction_arrays(predictions, probabilities)
    if not np.isfinite(threshold):
        raise ValueError('threshold must be finite')
    pred = p >= threshold
    tn = int(((y == 0) & ~pred).sum()); fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum()); tp = int(((y == 1) & pred).sum())
    sensitivity = tp / (tp + fn) if tp + fn else float('nan')
    specificity = tn / (tn + fp) if tn + fp else float('nan')
    return {'AUROC': float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float('nan'),
            'log_loss': float(log_loss(y, p, labels=[0, 1])), 'threshold': float(threshold),
            'accuracy': float((pred == y).mean()), 'sensitivity': sensitivity, 'specificity': specificity,
            'balanced_accuracy': (sensitivity + specificity) / 2, 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp}


def select_classification_threshold(predictions, probabilities=None):
    """Maximize pooled OOF balanced accuracy; choose the last tied ROC threshold.

    Accept the same DataFrame or label/probability vectors as
    evaluate_predictions. Requires both classes. Select using complete pooled
    development OOF predictions for the selected candidate only; no test data.
    Return a dict with threshold and performance metrics at that threshold.
    Raise ValueError for invalid inputs or if no finite threshold exists.
    """
    if probabilities is None and isinstance(predictions, pd.DataFrame):
        if 'K' in predictions and predictions['K'].nunique() != 1:
            raise ValueError('Threshold selection requires OOF predictions for one candidate')
        sample_column = next((k for k in ('sample_id', 'tissue_id') if k in predictions), None)
        if sample_column and (predictions[sample_column].isna().any() or predictions[sample_column].duplicated().any()):
            raise ValueError('OOF predictions must contain each sample once')
    y, p = _prediction_arrays(predictions, probabilities)
    if len(np.unique(y)) != 2:
        raise ValueError('Threshold selection requires both classes')
    fpr, tpr, thresholds = roc_curve(y, p)
    scores = (tpr + 1 - fpr) / 2
    valid = np.isfinite(thresholds)
    if not valid.any():
        raise ValueError('No finite ROC threshold is available')
    best = np.max(scores[valid])
    index = np.flatnonzero(valid & (scores == best))[-1]
    threshold = float(thresholds[index])
    return {'threshold': threshold, 'performance': evaluate_predictions(y, p, threshold)}


def select_best_model(cv_results):
    """Select K by mean fold AUROC, log loss, then K; take median best epochs.

    cv_results contains fold_metrics (outer_fold, K, AUROC, log_loss),
    module1_epochs (outer_fold, best_epoch), and module2_epochs (outer_fold,
    K, best_epoch) DataFrames. Return n_prototypes, module1_epochs,
    module2_epochs, performance_summary DataFrame and selected_performance.
    Inputs must cover each fold with finite metrics and positive integer epochs;
    invalid or incomplete inputs raise ValueError. No test data are used.
    """
    metrics = pd.DataFrame(cv_results['fold_metrics'])
    epochs1 = pd.DataFrame(cv_results['module1_epochs'])
    epochs2 = pd.DataFrame(cv_results['module2_epochs'])
    summary = metrics.groupby('K', as_index=False).agg(mean_AUROC=('AUROC', 'mean'), sd_AUROC=('AUROC', 'std'), mean_log_loss=('log_loss', 'mean'))
    if not np.isfinite(metrics[['AUROC', 'log_loss']].to_numpy(dtype=float)).all() or metrics.duplicated(['outer_fold', 'K']).any():
        raise ValueError('CV metrics must be finite and unique per fold and candidate')
    folds = set(metrics.outer_fold)
    if any(set(g.outer_fold) != folds for _, g in metrics.groupby('K')) or set(epochs1.outer_fold) != folds or epochs1.outer_fold.duplicated().any():
        raise ValueError('All candidates and Module 1 epochs must cover the same folds')
    summary = summary.sort_values(['mean_AUROC', 'mean_log_loss', 'K'], ascending=[False, True, True]).reset_index(drop=True)
    k = int(summary.iloc[0].K)
    if 'splits' in cv_results and 'oof_predictions' in cv_results:
        splits = pd.DataFrame(cv_results['splits']).rename(columns={'tissue_id': 'sample_id'})
        oof = pd.DataFrame(cv_results['oof_predictions']).rename(columns={'tissue_id': 'sample_id'})
        expected = splits.loc[splits.role.eq('outer_holdout'), ['outer_fold', 'sample_id']].copy()
        actual = oof.loc[oof.K.eq(k), ['outer_fold', 'sample_id']].copy()
        expected['sample_id'] = expected['sample_id'].astype(str)
        actual['sample_id'] = actual['sample_id'].astype(str)
        if (actual.duplicated().any() or len(actual) != len(expected) or
            not actual.sort_values(['outer_fold', 'sample_id']).reset_index(drop=True).equals(
                expected.sort_values(['outer_fold', 'sample_id']).reset_index(drop=True))):
            raise ValueError('Selected candidate must have one OOF prediction for each outer holdout sample')
    selected = epochs2.loc[epochs2.K.eq(k)]
    if set(selected.outer_fold) != folds or selected.outer_fold.duplicated().any():
        raise ValueError('Selected candidate epochs must cover each fold once')
    for values in (epochs1.best_epoch, selected.best_epoch):
        numbers = pd.to_numeric(values, errors='coerce').to_numpy(dtype=float)
        if not np.isfinite(numbers).all() or (numbers < 1).any() or (numbers != np.floor(numbers)).any():
            raise ValueError('Selected epochs must be positive integers')
    return {'n_prototypes': k, 'module1_epochs': int(np.median(epochs1.best_epoch)), 'module2_epochs': int(np.median(selected.best_epoch)), 'performance_summary': summary, 'selected_performance': summary.iloc[0].to_dict()}


def run_cross_validation(samples, config, candidate_k, output_dir, device, n_folds=None, random_seed=None, validation_fraction=None, splits=None):
    """Run patient-grouped CV using the existing two DISCO trainers.

    samples is a list of development sample dictionaries: sample_id and patient
    strings; condition 0/1; float32 x (cells, features); float32 coords_raw
    (cells, 2); int64 knn_idx and float32 knn_dist (cells, neighbors);
    feature_names (features,), cell_id and cell_types (cells,). Cell IDs and
    types support interpretation; use empty type strings when unavailable.
    config supplies cross_validation, runtime, module1 and module2 settings.
    candidate_k is a sequence of distinct integers >= 2. output_dir must be a
    new path; device is a torch device or string. n_folds, random_seed and
    validation_fraction default to config. Optional splits is a DataFrame from
    create_cv_splits. The caller excludes independent test patients.

    Return a dict of splits, candidate_k, fold_metrics, oof_predictions,
    module1_epochs, module2_epochs and performance_summary. DataFrames contain
    fold/candidate IDs, sample IDs and best epochs. Checkpoints and fold-specific
    latents are written to output_dir. Invalid samples, splits or parameters
    raise ValueError; output_dir already existing raises FileExistsError.
    """
    import torch
    from .train_module1 import train_module1
    from .train_module2 import train_module2
    from .inference import export_latents, make_inference_loader, predict
    from .utils import set_seed
    samples = list(samples)
    if not samples:
        raise ValueError('samples must contain development samples')
    required = ('sample_id', 'patient', 'condition', 'x', 'coords_raw', 'knn_idx', 'knn_dist', 'feature_names', 'cell_id', 'cell_types')
    for sample in samples:
        missing = [key for key in required if key not in sample]
        if missing:
            raise ValueError(f'Sample is missing required fields: {missing}')
        x = np.asarray(sample['x'])
        idx = np.asarray(sample['knn_idx'])
        dist = np.asarray(sample['knn_dist'])
        if x.ndim != 2 or not x.shape[0] or not x.shape[1] or x.dtype != np.float32:
            raise ValueError('x must be a nonempty float32 array of shape (cells, features)')
        n, g = x.shape
        if (np.asarray(sample['coords_raw']).shape != (n, 2) or
            np.asarray(sample['coords_raw']).dtype != np.float32 or dist.dtype != np.float32 or
            idx.ndim != 2 or idx.shape[0] != n or idx.shape[1] == 0 or
            idx.dtype != np.int64 or dist.shape != idx.shape or
            (idx < 0).any() or (idx >= n).any() or
            len(sample['feature_names']) != g or len(sample['cell_id']) != n or len(sample['cell_types']) != n):
            raise ValueError(f"Sample {sample['sample_id']} has incompatible coordinates, graph, features or cells")
    metadata = _metadata([{k: s[k] for k in ('sample_id', 'patient', 'condition')} for s in samples])
    needed = {'cross_validation': ('n_folds', 'split_seed', 'validation_fraction'),
              'runtime': ('matmul_precision', 'deterministic', 'allow_tf32'),
              'module1': ('latent_dim', 'batch_size_samples', 'num_workers', 'learning_rate', 'weight_decay', 'max_epochs', 'min_epochs', 'patience', 'min_delta', 'pooling', 'lambda_grl', 'tau', 'infonce_chunk_size'),
              'module2': ('prototype_dim', 'topk_cells', 'temperature', 'batch_size_samples', 'num_workers', 'learning_rate', 'weight_decay', 'max_epochs', 'min_epochs', 'patience', 'min_delta', 'l1_weight', 'group_weight', 'diversity_weight', 'consistency_weight', 'view_keep_fraction', 'positive_class_weight', 'gradient_clip', 'classification_threshold')}
    for section, keys in needed.items():
        missing = [key for key in keys if key not in config.get(section, {})]
        if missing:
            raise ValueError(f'config[{section!r}] is missing: {missing}')
    for section in ('module1', 'module2'):
        settings = config[section]
        if settings['batch_size_samples'] < 2 or settings['learning_rate'] <= 0 or settings['max_epochs'] < settings['min_epochs'] or settings['min_epochs'] < 1:
            raise ValueError(f'Invalid training settings in config[{section!r}]')
    if config['module1']['batch_size_samples'] % 2:
        raise ValueError('Module 1 batch_size_samples must be even for balanced sampling')
    cv = config['cross_validation']
    seed = int(cv['split_seed'] if random_seed is None else random_seed)
    n_folds = int(cv['n_folds'] if n_folds is None else n_folds)
    validation_fraction = float(cv['validation_fraction'] if validation_fraction is None else validation_fraction)
    assignments = create_cv_splits(metadata, n_folds, seed, validation_fraction) if splits is None else _validate_splits(metadata, splits)
    candidates = list(candidate_k)
    if not candidates or any(not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 2 for k in candidates) or len(set(candidates)) != len(candidates):
        raise ValueError('candidate_k must contain unique integers >= 2')
    features = np.asarray(samples[0]['feature_names']).astype(str)
    if any(not np.array_equal(features, np.asarray(s['feature_names']).astype(str)) for s in samples):
        raise ValueError('All sample feature orders must match')
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    device = torch.device(device)
    torch.set_float32_matmul_precision(config['runtime']['matmul_precision'])
    by_id = {str(s['sample_id']): s for s in samples}
    metrics, predictions, e1, e2 = [], [], [], []
    for fold, frame in assignments.groupby('outer_fold', sort=True):
        fold = int(fold); fold_seed = seed + fold * 1000
        folder = output / f'fold_{fold:02d}'
        fit = [by_id[x] for x in frame.loc[frame.role.eq('fitting'), 'sample_id']]
        val = [by_id[x] for x in frame.loc[frame.role.eq('early_stop_validation'), 'sample_id']]
        ordered = [by_id[x] for x in frame.sample_id]
        set_seed(fold_seed, config['runtime']['deterministic'], config['runtime']['allow_tf32'])
        m1, s1 = train_module1(fit, val, len(features), copy.deepcopy(config['module1']), fold_seed + 100, device, folder / 'module1')
        e1.append({'outer_fold': fold, 'best_epoch': s1['best_epoch']})
        latent = export_latents(ordered, m1, device, folder / 'module1' / 'latent_Z').merge(frame[['sample_id', 'role']], on='sample_id', validate='one_to_one')
        del m1
        for k in candidates:
            cfg = copy.deepcopy(config['module2']); cfg['n_prototypes'] = int(k)
            set_seed(fold_seed + 200 + k, config['runtime']['deterministic'], config['runtime']['allow_tf32'])
            model, s2 = train_module2(latent[latent.role.eq('fitting')], latent[latent.role.eq('early_stop_validation')], len(features), int(config['module1']['latent_dim']), cfg, fold_seed + 200 + k, device, folder / 'module2' / f'K_{k}')
            e2.append({'outer_fold': fold, 'K': k, 'best_epoch': s2['best_epoch']})
            loader = make_inference_loader(latent[latent.role.eq('outer_holdout')], int(cfg['batch_size_samples']), False, fold_seed + 300 + k, int(cfg['num_workers']), device.type == 'cuda')
            pred, records = predict(model, loader, device)
            del records, loader, model
            pred.insert(0, 'K', k); pred.insert(0, 'outer_fold', fold)
            predictions.append(pred)
            metrics.append({'outer_fold': fold, 'K': k, **evaluate_predictions(pred, threshold=float(cfg['classification_threshold']))})
        del latent, fit, val, ordered
    metric_frame = pd.DataFrame(metrics)
    summary = metric_frame.groupby('K', as_index=False).agg(mean_AUROC=('AUROC', 'mean'), sd_AUROC=('AUROC', 'std'), mean_log_loss=('log_loss', 'mean'))
    return {'splits': assignments, 'candidate_k': candidates, 'fold_metrics': metric_frame, 'oof_predictions': pd.concat(predictions, ignore_index=True), 'module1_epochs': pd.DataFrame(e1), 'module2_epochs': pd.DataFrame(e2), 'performance_summary': summary}
