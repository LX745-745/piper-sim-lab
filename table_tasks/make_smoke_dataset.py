"""Create a tiny synthetic PiPER dataset to check the offline training commands."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile

import numpy as np


TASK = 'synthetic PiPER Vision-BC training smoke check'
IMAGE_SHAPE = (256, 512, 3)
ACTION_SIZE = 14
STEPS = 4
CONTROL_DT = .05
SPLITS = {
    'train': [(100, 90, 90), (101, 90, 130), (102, 130, 90), (103, 130, 130)],
    'validation': [(1000, 100, 100)],
    'test': [(2000, 120, 120)],
}


def episode(seed, x, y):
    images = np.zeros((STEPS, *IMAGE_SHAPE), dtype=np.uint8)
    for offset in (0, 256):
        images[:, y:y + 8, offset + x:offset + x + 8] = (180, 40, 140)
    states = np.zeros((STEPS, ACTION_SIZE), dtype=np.float32)
    targets = np.arange(STEPS, dtype=np.float32)[:, None] * .015
    actions = states + targets + np.linspace(-.02, .02, ACTION_SIZE, dtype=np.float32) * (x - y) / 40
    buffer = io.BytesIO()
    np.savez_compressed(buffer, images=images, states=states, actions=actions, task=TASK,
                        control_dt=CONTROL_DT, seed=seed, timestamps=np.arange(STEPS) * CONTROL_DT,
                        phases=np.repeat('synthetic', STEPS))
    return buffer.getvalue()


def add(archive, name, contents):
    member = tarfile.TarInfo(name)
    member.size = len(contents)
    archive.addfile(member, io.BytesIO(contents))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New .tar archive to create')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {'task': TASK, 'synthetic_fixture': True, 'control_dt': CONTROL_DT,
                'action_size': ACTION_SIZE, 'image_shape': IMAGE_SHAPE, 'splits': {}}
    with tarfile.open(args.output, 'x') as archive:
        for split, samples in SPLITS.items():
            files = []
            for seed, x, y in samples:
                contents = episode(seed, x, y)
                filename = f'episode_{seed:05d}.npz'
                add(archive, f'{split}/{filename}', contents)
                files.append({'file': filename, 'seed': seed, 'frames': STEPS,
                              'sha256': sha256(contents).hexdigest(), 'replay': {'verified': False}})
            manifest['splits'][split] = {'count': len(files), 'files': files}
        add(archive, 'manifest.json', json.dumps(manifest).encode('utf-8'))
    print(f'Synthetic training smoke archive: {args.output}')


if __name__ == '__main__':
    main()
