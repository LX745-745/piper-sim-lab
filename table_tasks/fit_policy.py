"""Fit the Vision-BC policy from a recorded PiPER dataset archive."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile

import numpy as np


def feature(image):
    if image.shape == (256, 512, 3):
        first, second = np.hsplit(image, 2)
        return (feature(first) + feature(second)) * .5
    r, g, b = image.astype(np.float32).transpose(2, 0, 1)
    y, x = np.where((r > 70) & (b > 50) & (r > 1.6 * g) & (b > 1.42 * g))
    if len(x) < 30:
        raise ValueError('The tool is outside the reset wrist view')
    return np.array([x.mean(), y.mean()])


def check_fit(archive_path, output, allow_synthetic=False):
    signals, targets = [], []
    with tarfile.open(archive_path) as archive:
        manifest_bytes = archive.extractfile('manifest.json').read()
        manifest = json.loads(manifest_bytes)
        synthetic = manifest.get('synthetic_fixture') is True
        if synthetic and not allow_synthetic:
            raise ValueError('Pass --allow-synthetic to fit the synthetic smoke fixture')
        action_size = manifest.get('action_size', 7)
        image_shape = tuple(manifest.get('image_shape', (256, 256, 3)))
        seeds = set()
        for split, info in manifest['splits'].items():
            for row in info['files']:
                seed, count = row['seed'], row['frames']
                if seed in seeds or (not synthetic and not row['replay']['success']):
                    raise ValueError('Ineligible or overlapping dataset seed')
                seeds.add(seed)
                contents = archive.extractfile(split + '/' + row['file']).read()
                if sha256(contents).hexdigest() != row['sha256']:
                    raise ValueError(f'Hash mismatch for {row["file"]}')
                with np.load(io.BytesIO(contents), allow_pickle=False) as data:
                    states, actions = data['states'], data['actions']
                    images = data['images']
                    if (states.shape != (count, action_size) or actions.shape != (count, action_size)
                            or images.shape != (count, *image_shape) or images.dtype != np.uint8
                            or not np.isfinite(actions).all() or not np.isfinite(states).all()
                            or data['task'].item() != manifest['task'] or data['control_dt'].item() != .05):
                        raise ValueError(f'Invalid recorded trajectory {row["file"]}')
                    if split == 'train':
                        signals.append(feature(images[0]))
                        targets.append(actions)
        (output / 'dataset_manifest.json').write_bytes(manifest_bytes)
    targets = np.stack(targets)
    signals = np.stack(signals)
    mean, scale = signals.mean(0), np.maximum(signals.std(0), 1.)
    inputs = np.column_stack([np.ones(len(signals)), (signals - mean) / scale])
    basis, _, rank, _ = np.linalg.lstsq(inputs, targets.reshape(len(signals), -1), rcond=None)
    if rank != 3:
        raise ValueError('The vision dataset has insufficient two-axis variation')
    coefficient = basis.reshape(3, *targets.shape[1:])
    np.savez_compressed(output / 'policy.npz', coefficient=coefficient, feature_mean=mean, feature_std=scale,
                        task=manifest['task'], control_dt=.05,
                        feature='mean_wrist_cloth_centroids' if action_size == 14 else 'magenta_tool_centroid',
                        training_seeds=[r['seed'] for r in manifest['splits']['train']['files']])
    training = {'method': 'vision-conditioned behavioral cloning by least squares',
                'inputs': 'both reset wrist RGB views' if action_size == 14 else 'reset wrist camera RGB',
                'training_episodes': len(signals), 'action_steps': targets.shape[1], 'action_size': action_size,
                'training_rmse': np.sqrt(np.mean(((inputs @ basis).reshape(targets.shape)-targets)**2, axis=(0, 1))).tolist()}
    if synthetic:
        training['synthetic_fixture'] = True
    (output / 'training.json').write_text(json.dumps(training, indent=2))
    print(json.dumps(training), flush=True)
    return manifest

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='Recorded dataset.tar from the simulator')
    parser.add_argument('output', type=Path, help='New output directory for policy.npz and training.json')
    parser.add_argument('--allow-synthetic', action='store_true', help='Fit a schema-only synthetic smoke fixture')
    args = parser.parse_args()
    if not args.archive.is_file():
        parser.error(f'Dataset archive not found: {args.archive}')
    args.output.mkdir(parents=True, exist_ok=False)
    check_fit(args.archive, args.output, allow_synthetic=args.allow_synthetic)


if __name__ == '__main__':
    main()
