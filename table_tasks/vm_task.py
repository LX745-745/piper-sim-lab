"""Collect, validate, and execute learned actions in independent PiPER table scenes."""
import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import importlib
import json
import multiprocessing
import os
from pathlib import Path
import re
import sys

from manip import Arm, Demonstrator, FRAME_DT, HERE, cv2, np, video_frame

SPLITS = {'train': (100, 24), 'validation': (1000, 6), 'test': (2000, 6)}


def check_replay(sim, seed, actions):
    sim.reset(seed)
    for step in actions:
        sim.step(step)
    return sim.metrics()


def collect_episode(sim, task, seed, folder, negative=False):
    sim.reset(seed)
    teacher = Demonstrator(sim, folder is not None)
    error = None
    try:
        sim.demonstrate(teacher, negative=negative)
    except ValueError as exc:
        error = str(exc)
    report = {'seed': seed, 'xy': sim.xy.tolist(), 'frames': sim.steps, **sim.metrics(),
              'error': error, 'stages': teacher.stages}
    if folder is None or not report['success'] or error:
        return report, None
    images, states, actions, phases = zip(*teacher.frames)
    actions = np.stack(actions)
    replay = check_replay(sim, seed, actions)
    if not replay['success']:
        raise RuntimeError(f'Seed {seed} failed physical replay')
    path = folder / f'episode_{seed:05d}.npz'
    np.savez_compressed(path, images=np.stack(images), states=np.stack(states), actions=actions,
                        phases=np.asarray(phases), task=task, seed=seed, xy=report['xy'], control_dt=FRAME_DT,
                        timestamps=np.arange(len(images)) * FRAME_DT)
    return report, {'file': path.name, 'seed': seed, 'frames': len(images),
                    'sha256': sha256(path.read_bytes()).hexdigest(), 'replay': replay}


def collect_worker(module, task, seed, folder):
    sim = importlib.import_module(module).TaskSim()
    try:
        return collect_episode(sim, task, seed, folder)
    finally:
        sim.close()


def collection(scene, args):
    if args.command == 'probe':
        sim = scene.TaskSim(render=False)
        try:
            passed = True
            for seed in range(args.seed, args.seed + args.count):
                report, _ = collect_episode(sim, scene.TASK, seed, None, args.negative)
                print(json.dumps(report), flush=True)
                passed &= report['success'] != args.negative and not report['error']
            return 0 if passed else 1
        finally:
            sim.close()
    dest = HERE / 'runs' / args.run / 'dataset'
    dest.mkdir(parents=True, exist_ok=False)
    splits = getattr(scene, 'COLLECTION_SPLITS', SPLITS)
    manifest = {'task': scene.TASK, 'control_dt': FRAME_DT, 'action_size': scene.TaskSim.ACTION_SIZE,
                'image_shape': scene.TaskSim.IMAGE_SHAPE, 'splits': {}}
    workers = getattr(scene, 'COLLECTION_WORKERS', 1)
    executor = None
    sim = None
    try:
        folders = {split: dest / split for split in splits}
        for folder in folders.values():
            folder.mkdir()
        jobs = {}
        if workers > 1:
            os.environ.setdefault('LP_NUM_THREADS', '1')
            executor = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'))
            for split, (seed_start, count) in splits.items():
                jobs[split] = [executor.submit(collect_worker, scene.__name__, scene.TASK, seed, folders[split])
                               for seed in range(seed_start, seed_start + count)]
        else:
            sim = scene.TaskSim()
        for split, (seed_start, count) in splits.items():
            folder = folders[split]
            seeds = range(seed_start, seed_start + count)
            if executor is None:
                episodes = (collect_episode(sim, scene.TASK, seed, folder) for seed in seeds)
            else:
                episodes = (job.result() for job in jobs[split])
            entries, attempts = [], []
            for report, entry in episodes:
                attempts.append(report)
                if entry is not None:
                    entries.append(entry)
                (folder / 'summary.json').write_text(json.dumps(attempts, indent=2))
                print(json.dumps({k: v for k, v in report.items() if k != 'stages'}), flush=True)
            if not entries:
                raise RuntimeError(f'No successful demonstrations in {split}')
            manifest['splits'][split] = {'attempts': len(attempts), 'count': len(entries),
                                        'attempted_seeds': [row['seed'] for row in attempts], 'files': entries}
        (dest / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    finally:
        if executor is not None:
            executor.shutdown(cancel_futures=True)
        if sim is not None:
            sim.close()
    return 0


def observation(sim, include_image=True):
    result = {'state': sim.state().tolist(), 'metrics': sim.metrics(), 'step': sim.steps}
    if not include_image:
        return result
    rgb = cv2.cvtColor(sim.image(), cv2.COLOR_RGB2BGR)
    valid, png = cv2.imencode('.png', rgb, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not valid:
        raise RuntimeError('Unable to encode a lossless wrist observation')
    result['image'] = base64.b64encode(png).decode()
    return result


def serve(scene, args):
    dest = HERE / 'runs' / args.run / 'remote_videos' / args.split
    dest.mkdir(parents=True, exist_ok=args.only_seed is not None)
    sim = scene.TaskSim()
    video = None
    initialized = False
    try:
        for line in sys.stdin:
            try:
                req = json.loads(line)
                if req['operation'] == 'reset':
                    if video is not None:
                        video.release()
                        video = None
                    seed = int(req['seed'])
                    if args.only_seed is not None and (initialized or args.only_seed != seed):
                        raise ValueError('This process has one reserved evaluation seed')
                    sim.reset(seed)
                    initialized = True
                    if req.get('video'):
                        movie = dest / f'seed{seed}.mp4'
                        if movie.exists():
                            raise ValueError(f'Video already exists for seed {seed}')
                        video = cv2.VideoWriter(str(movie), cv2.VideoWriter_fourcc(*'mp4v'),
                                                1 / FRAME_DT, sim.VIDEO_SIZE)
                        if not video.isOpened():
                            raise RuntimeError('Unable to initialize video writer')
                        video_frame(video, sim, 'VISION-BC')
                    result = observation(sim)
                    result['task'] = scene.TASK
                elif req['operation'] == 'step' and initialized:
                    actions = np.asarray(req['actions'], dtype=float)
                    if (actions.ndim != 2 or actions.shape[1] != sim.ACTION_SIZE or not 1 <= len(actions) <= 50
                            or not np.isfinite(actions).all()):
                        raise ValueError(f'Expected 1–50 finite controls with {sim.ACTION_SIZE} values each')
                    applied = []
                    for action in actions:
                        sim.step(action)
                        applied.append(sim.data.ctrl.tolist())
                        if video is not None:
                            video_frame(video, sim, 'VISION-BC')
                    result = observation(sim, include_image=req.get('include_image', True))
                    result['applied'] = applied
                elif req['operation'] == 'close':
                    print('{"ok":true}', flush=True)
                    break
                else:
                    raise ValueError('Invalid operation or scene not reset')
                print(json.dumps(result, allow_nan=False), flush=True)
            except (ValueError, RuntimeError, KeyError) as exc:
                print(json.dumps({'error': str(exc)}), flush=True)
    finally:
        if video is not None:
            video.release()
        sim.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=('fold', 'fold_dual'))
    subs = parser.add_subparsers(dest='command', required=True)
    probe = subs.add_parser('probe')
    probe.add_argument('--seed', type=int, default=100)
    probe.add_argument('--count', type=int, default=1)
    probe.add_argument('--negative', action='store_true')
    subs.add_parser('collect').add_argument('run')
    server = subs.add_parser('serve')
    server.add_argument('run')
    server.add_argument('split', choices=('validation', 'test'))
    server.add_argument('--only-seed', type=int)
    args = parser.parse_args()
    if hasattr(args, 'run') and not re.fullmatch(r'[A-Za-z0-9_]{1,60}', args.run):
        parser.error('Invalid run ID')
    scene = importlib.import_module('fold_soft_scene' if args.task == 'fold' else args.task + '_scene')
    return serve(scene, args) if args.command == 'serve' else collection(scene, args)


if __name__ == '__main__':
    raise SystemExit(main())
