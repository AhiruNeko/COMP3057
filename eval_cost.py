import argparse
import copy
import csv
from datetime import datetime
import gc
import json
import logging
import platform
from statistics import fmean, pstdev
import time
from zoneinfo import ZoneInfo

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from data import (apply_overrides, build_dataset, collate_patches, data_rules, fixed_noise_time,
                  load_data_config, prepare_splits, read_config, resolve_path)
from model import NeighborInterpolationBaseline, UNetFlowMatching, make_masked_image
from randomness import seed_everything, seed_worker

VARIANTS = {'basic': (False, False), 'transformer': (True, False),
            'film': (False, True), 'transformer_film': (True, True)}


def validate_config(config):
    if set(config['checkpoints']) != set(VARIANTS):
        raise ValueError(f'checkpoints must specify exactly {list(VARIANTS)}')
    for name, value in config['checkpoints'].items():
        if not isinstance(value, str) or not value:
            raise ValueError(f'Provide a checkpoint path for {name}')
    options = config['evaluation']
    if options['split'] not in ('test', 'validation'):
        raise ValueError('evaluation.split must be test or validation')
    for key in ('batch_size', 'masks_per_image', 'sampling_steps'):
        value = options[key]
        if type(value) is not int or value <= 0:
            raise ValueError(f'evaluation.{key} must be a positive integer')
    if type(options['num_workers']) is not int or options['num_workers'] < 0:
        raise ValueError('evaluation.num_workers must be nonnegative')
    if type(config['cpu_threads']) is not int or config['cpu_threads'] <= 0:
        raise ValueError('cpu_threads must be positive')


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_data_rules(settings, trained):
    current, original = data_rules(settings), data_rules(trained)
    current.pop('mask_sizes')
    original.pop('mask_sizes')
    if current != original:
        raise ValueError('Data split/input rules differ from training; only mask_sizes may change')


def load_model(name, config, settings, device):
    if name == 'baseline':
        return NeighborInterpolationBaseline().to(device).eval()
    checkpoint = torch.load(resolve_path(config['checkpoints'][name]),
                            map_location='cpu', weights_only=True)
    check_data_rules(settings, checkpoint['data_config'])
    model_config = checkpoint['config']['model']
    actual = model_config['use_transformer'], model_config['use_film']
    if actual != VARIANTS[name]:
        raise ValueError(f'{name}: checkpoint module flags are {actual}, expected {VARIANTS[name]}')
    if model_config['mask_fill_value'] != 0:
        raise ValueError('Cost evaluation expects the current mask_fill_value=0 convention')
    model = UNetFlowMatching(**model_config)
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.to(device).eval()


def prepare_inputs(config, settings):
    """Input: cost and shared data settings. Output: fixed CPU batches, mask manifest and split counts."""
    options = config['evaluation']
    splits = prepare_splits(settings)
    dataset = build_dataset(settings, options['split'], splits=splits,
                            masks_per_image=options['masks_per_image'])
    loader = DataLoader(dataset, batch_size=options['batch_size'], shuffle=False,
                        num_workers=options['num_workers'], worker_init_fn=seed_worker,
                        collate_fn=collate_patches,
                        generator=torch.Generator().manual_seed(config['seed']))
    noise_seed = config['seed'] + (60000 if options['split'] == 'test' else 50000)
    batches, manifest = [], []
    for batch in loader:
        noise, _ = fixed_noise_time(batch, noise_seed, torch.device('cpu'))
        masked = make_masked_image(batch['image'] * 2 - 1, batch['mask'], 0.)
        batches.append(dict(masked=masked, mask=batch['mask'], noise=noise,
                            heights=batch['height'].tolist(), widths=batch['width'].tolist(),
                            indices=batch['index'].tolist(), sizes=batch['mask_size'].tolist()))
        for i, index in enumerate(batch['index'].tolist()):
            ys, xs = batch['mask'][i, 0].nonzero(as_tuple=True)
            manifest.append(dict(index=index, photo=dataset.paths[index // dataset.masks_per_image],
                                 mask_size=int(batch['mask_size'][i]), x=int(xs.min()), y=int(ys.min())))
    if not batches:
        raise ValueError('No evaluation examples')
    return batches, manifest, splits['counts']


def move_input(batch, device, neural):
    return {**batch, 'masked': batch['masked'].to(device), 'mask': batch['mask'].to(device),
            'noise': batch['noise'].to(device) if neural else None}


def reconstruct(model, batch, steps, neural):
    if neural:
        return model.sample(batch['masked'], batch['mask'], num_steps=steps, noise=batch['noise'])

    result = batch['masked'].clone()
    for i, (height, width) in enumerate(zip(batch['heights'], batch['widths'])):
        result[i:i+1, :, :height, :width] = model(
            batch['masked'][i:i+1, :, :height, :width],
            batch['mask'][i:i+1, :, :height, :width])
    return result


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def measure(model, batch, steps, neural, device):
    """Input: model, batch, sampling steps, method flag and device. Output: synchronized reconstruction time in ms and peak CUDA allocation in MiB, or None on CPU."""
    synchronize(device)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    result = reconstruct(model, batch, steps, neural)
    synchronize(device)
    elapsed = (time.perf_counter() - start) * 1000
    peak = (torch.cuda.max_memory_allocated(device) / 1024**2
            if device.type == 'cuda' else None)
    del result
    return elapsed, peak


@torch.inference_mode()
def evaluate_cost(config):
    """Input: cost configuration with four checkpoints. Output: run directory and parameter/time/memory report for all models and baseline."""

    # Validate configuration and initialize the runtime.
    config = copy.deepcopy(config)
    validate_config(config)
    seed_everything(config['seed'])
    torch.set_num_threads(config['cpu_threads'])
    requested = config['device']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if requested == 'auto' else torch.device(requested)
    if device.type not in ('cuda', 'cpu'):
        raise ValueError('Cost evaluation supports CPU or CUDA')
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    if device.type == 'cuda':
        device = torch.device('cuda', torch.cuda.current_device() if device.index is None else device.index)
        torch.cuda.set_device(device)

    # Prepare fixed evaluation inputs.
    settings = load_data_config(config['data_config'])
    batches, manifest, counts = prepare_inputs(config, settings)

    # Check all checkpoints before benchmarking.
    for name in VARIANTS:
        model = load_model(name, config, settings, torch.device('cpu'))
        del model

    # Create outputs and record the runtime environment.
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f')
    run_dir = resolve_path(config['output']['root']) / stamp
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / 'config.json', config)
    write_json(run_dir / 'data_config.json', settings)
    write_json(run_dir / 'inputs.json', manifest)
    write_json(run_dir / 'split_counts.json', counts)
    environment = dict(device=str(device), torch_version=str(torch.__version__),
                       cuda_version=torch.version.cuda, python=platform.python_version(),
                       platform=platform.platform(), precision='float32; no autocast',
                       cpu_threads=config['cpu_threads'],
                       deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                       float32_matmul_precision=torch.get_float32_matmul_precision(),
                       cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                       cudnn_benchmark=torch.backends.cudnn.benchmark,
                       cudnn_version=torch.backends.cudnn.version(),
                       gpu_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                       gpu_total_memory_mib=(torch.cuda.get_device_properties(device).total_memory / 1024**2
                                             if device.type == 'cuda' else None))
    write_json(run_dir / 'environment.json', environment)

    # Initialize benchmark logging and result collection.
    logger = logging.getLogger(f'comp3057.eval_cost.{stamp}')
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handlers = [logging.StreamHandler(), logging.FileHandler(run_dir / 'eval_cost.log', encoding='utf-8')]
    for handler in handlers:
        handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
        logger.addHandler(handler)
    names = ['baseline', *VARIANTS]
    rows, parameters = [], {}
    options = config['evaluation']
    try:
        logger.info('Device=%s | GPU=%s | photos=%d | examples=%d | batch=%d | steps=%d',
                    device, environment['gpu_name'], counts['total'][options['split']], len(manifest),
                    options['batch_size'], options['sampling_steps'])
        if device.type == 'cpu':
            logger.warning('CPU run: CUDA peak memory is unavailable (null), not zero.')

        # Benchmark each method in a single pass.
        for name in names:
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()

            # Load the method and count its parameters.
            model = load_model(name, config, settings, device)
            parameters[name] = sum(p.numel() for p in model.parameters())
            neural = name != 'baseline'
            begin = len(rows)

            # Measure batch reconstruction time and peak GPU memory.
            for index, cpu_batch in enumerate(tqdm(batches, desc=name,
                                                    disable=not config['output']['progress'])):
                batch = move_input(cpu_batch, device, neural)
                elapsed, peak = measure(model, batch, options['sampling_steps'], neural, device)
                rows.append(dict(method=name, batch=index,
                                 examples=len(batch['indices']), latency_ms=elapsed,
                                 peak_allocated_mib=peak))
                del batch
            logger.info('%s | parameters=%d | mean batch latency=%.3f ms',
                        name, parameters[name], fmean(row['latency_ms'] for row in rows[begin:]))

            # Release the method before loading the next one.
            del model
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()

        # Aggregate measurements and save benchmark reports.
        summary = []
        for name in names:
            selected = [row for row in rows if row['method'] == name]
            latency = [row['latency_ms'] for row in selected]
            peaks = [row['peak_allocated_mib'] for row in selected if row['peak_allocated_mib'] is not None]
            summary.append(dict(method=name, parameters=parameters[name], parameters_m=parameters[name]/1e6,
                                mean_batch_latency_ms=fmean(latency), batch_latency_std_ms=pstdev(latency),
                                amortized_ms_per_example=sum(latency)/sum(row['examples'] for row in selected),
                                peak_allocated_mib=max(peaks) if peaks else None,
                                measured_batches=len(selected), measured_examples=sum(row['examples'] for row in selected)))
        definitions = dict(
            time='Synchronized wall-clock reconstruction call only; context encoding + all Euler steps for neural methods. Excludes loading, transfer, normalization, RNG, metrics, saving.',
            memory='Maximum CUDA allocated bytes / 2^20, including model, resident inputs and activations/output; excludes allocator-reserved cache. Maximum over measured batches. Null on CPU.',
            baseline='Nearest observed pixel on each unpadded photograph; includes result assembly for the batch.',
            average='Mean/std over measured batch calls (population std). Amortized ms/example = total measured ms / total examples; NOT single-image latency unless batch_size=1.',
            caveat='One pass per method in fixed order, without warmup. First-call initialization overhead is included. GPU clocks and competing workloads are not controlled. Float32 precision.')
        report = dict(environment=environment, definitions=definitions, summary=summary)
        write_json(run_dir / 'metrics.json', report)
        write_csv(run_dir / 'metrics.csv', summary)
        write_csv(run_dir / 'per_batch.csv', rows)
        lines = ['RECONSTRUCTION COST BENCHMARK', f'Device: {device} | GPU: {environment["gpu_name"]}',
                 f'Examples per method: {len(manifest)} | Batch size: {options["batch_size"]} | Euler steps: {options["sampling_steps"]}',
                 'Single pass per method; no warmup.', '',
                 'Method | Parameters (M) | Batch latency mean +/- std (ms) | Amortized ms/example | Peak allocated (MiB)']
        for row in summary:
            memory = 'N/A (CPU)' if row['peak_allocated_mib'] is None else f'{row["peak_allocated_mib"]:.2f}'
            lines.append(f'{row["method"]} | {row["parameters_m"]:.6f} | '
                         f'{row["mean_batch_latency_ms"]:.3f} +/- {row["batch_latency_std_ms"]:.3f} | '
                         f'{row["amortized_ms_per_example"]:.3f} | {memory}')
        lines.extend(['', *[f'{key}: {value}' for key, value in definitions.items()]])
        (run_dir / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        logger.info('\n%s', '\n'.join(lines))
        logger.info('Results: %s', run_dir)
        return {'run_dir': str(run_dir), **report}

    # Close logging resources.
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config/eval_cost/default.yaml')
    parser.add_argument('--set', dest='overrides', action='extend', nargs='+', default=[],
                        metavar='KEY=VALUE', help='Override existing config keys, including checkpoints.*')
    args = parser.parse_args(argv)
    try:
        config = apply_overrides(read_config(args.config), args.overrides)
        validate_config(config)
    except (ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    evaluate_cost(config)


if __name__ == '__main__':
    main()
