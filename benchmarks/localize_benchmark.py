"""
Benchmark and parity check for `octopi localize` (watershed route).

    # time localization on a list of runs and write the picks
    python localize_benchmark.py run --config config.json --runs runs.txt \
        --seg-uri predict:ensemble/1 --pick-uri cpu-bincount/0 --workers 8 --out result.json

    # one-to-one comparison of two pick sessions
    python localize_benchmark.py parity --config config.json --runs runs.txt \
        --a cpu-bincount/0 --b cpu-baseline/0

`run` reports wall time, per-stage seconds (from the `timings` hook of
`extract_coordinates`), read/write seconds, CPU utilisation and peak memory.
`parity` matches picks one-to-one, unlike `octopi evaluate`, which lets several
predictions match one reference.
"""
import argparse, json, os, resource, time

import numpy as np

_CTX = {}


def read_runs(value):
    text = open(value).read() if os.path.exists(value) else value
    return [r.strip() for r in text.replace('\n', ',').split(',') if r.strip()]


def _plain(args):
    return {k: v for k, v in vars(args).items() if k != 'func'}


def split_uri(uri):
    """'name:user/session' -> (name, user, session); 'user/session' -> (user, session)."""
    name, _, rest = uri.rpartition(':')
    user, session = rest.split('/')
    return (name, user, session) if name else (user, session)


# ----------------------------------------------------------------- run

def _init(config, objects, seg_info, opts):
    import copick
    _CTX.update(root=copick.from_file(config), objects=objects, seg_info=seg_info, opts=opts)


def _work(run_id):
    from copick_utils.io import readers
    import inspect
    from octopi.extract.localize import extract_coordinates

    # older checkouts lack the timing hook or the GPU route
    known = inspect.signature(extract_coordinates).parameters
    has_hook = 'timings' in known
    opts, seg_info = _CTX['opts'], _CTX['seg_info']
    voxel = opts['voxel_size']
    rec = {'run': run_id, 'start': time.time(), 'stages': {}, 'picks': {}, 'counters': {}}
    run = _CTX['root'].get_run(run_id)
    if run is None:
        rec['error'] = 'run not found'
        return rec

    t = time.perf_counter()
    seg = readers.segmentation(run, voxel, seg_info[0], user_id=seg_info[1],
                               session_id=seg_info[2], raise_error=False)
    rec['read_s'] = time.perf_counter() - t
    if seg is None:
        rec['error'] = 'no segmentation'
        return rec
    rec['shape'] = list(seg.shape)

    extract_s = write_s = 0.0
    gpu_args = {}
    if 'device' in known:
        from octopi.extract.helpers import resolve_device, upload_segmentation
        from octopi.extract.helpers import is_out_of_memory
        # as in process_localization: only the watershed method uses the GPU, the volume is
        # uploaded once per run, and if it does not fit every class falls back by itself
        gpu_args['device'] = resolve_device(opts['device']) if opts['method'] == 'watershed' else 'cpu'
        if gpu_args['device'] != 'cpu':
            import torch
            torch.cuda.reset_peak_memory_stats(gpu_args['device'])
            t = time.perf_counter()
            try:
                gpu_args['seg_gpu'] = upload_segmentation(seg, gpu_args['device'])
                torch.cuda.synchronize(gpu_args['device'])
            except RuntimeError as e:
                if not is_out_of_memory(e):
                    raise
            rec['upload_s'] = time.perf_counter() - t
            extract_s += rec['upload_s']
    for name, label, radius in _CTX['objects']:
        if gpu_args:
            gpu_args['counters'] = rec['counters'].setdefault(name, {})
        t = time.perf_counter()
        points = extract_coordinates(
            seg, radius * opts['radius_min_scale'] / voxel, radius * opts['radius_max_scale'] / voxel,
            label, opts['method'], opts['filter_size'], **({'timings': rec['stages']} if has_hook else {}), **gpu_args)
        extract_s += time.perf_counter() - t
        # same threshold and output convention as process_localization, except that an
        # empty result is written too, so a reused session never keeps stale picks
        points = points.reshape(-1, 3) if points.size > 2 else np.empty((0, 3))
        rec['picks'][name] = len(points)

        t = time.perf_counter()
        points = points[:, [2, 1, 0]] * voxel
        orientations = np.zeros([len(points), 4, 4])
        orientations[:, :3, :3] = np.identity(3)
        orientations[:, 3, 3] = 1
        picks = run.new_picks(object_name=name, session_id=opts['pick_session_id'],
                              user_id=opts['pick_user_id'], exist_ok=True)
        picks.from_numpy(points, orientations)
        write_s += time.perf_counter() - t

    usage = resource.getrusage(resource.RUSAGE_SELF)
    rec.update(extract_s=extract_s, write_s=write_s, end=time.time(), pid=os.getpid(),
               cpu_s=usage.ru_utime + usage.ru_stime, peak_rss_gb=usage.ru_maxrss / 1024 ** 2)
    if gpu_args.get('device', 'cpu') != 'cpu':
        rec['peak_cuda_gb'] = torch.cuda.max_memory_allocated(gpu_args['device']) / 1024 ** 3
        rec['peak_cuda_reserved_gb'] = torch.cuda.max_memory_reserved(gpu_args['device']) / 1024 ** 3
    return rec


def run(args):
    import copick
    import multiprocess as mp
    from octopi.utils import io

    seg_info = split_uri(args.seg_uri)
    pick_user, pick_session = split_uri(args.pick_uri)
    root = copick.from_file(args.config)

    # same label resolution as octopi.workflows.localize
    labels = io.get_config(args.config, seg_info[0], 'segment', seg_info[1], seg_info[2]).get('labels', {})
    objects = [(o.name, int(labels[o.name]), float(o.radius))
               for o in root.pickable_objects if o.is_particle and o.name in labels]
    opts = dict(voxel_size=args.voxel_size, method=args.method, filter_size=args.filter_size,
                radius_min_scale=args.radius_min_scale, radius_max_scale=args.radius_max_scale,
                pick_user_id=pick_user, pick_session_id=pick_session, device=args.device)
    run_ids = read_runs(args.runs)

    t0 = time.time()
    with mp.get_context('spawn').Pool(args.workers, _init, (args.config, objects, seg_info, opts)) as pool:
        records = list(pool.imap_unordered(_work, run_ids, chunksize=1))
    t1 = time.time()

    ok = [r for r in records if 'error' not in r]
    if not ok:
        failed = {r['run']: r['error'] for r in records}
        print(f'No run was localized. Failed runs: {failed}')
        if args.out:
            with open(args.out, 'w') as f:
                json.dump({'args': _plain(args), 'summary': {'n_runs': 0, 'n_failed': len(records)},
                           'runs': records}, f, indent=2)
        raise SystemExit(1)
    by_pid = {}
    for r in ok:  # rusage is cumulative per worker: keep each worker's last record
        if r['pid'] not in by_pid or r['end'] > by_pid[r['pid']]['end']:
            by_pid[r['pid']] = r
    busy = t1 - min(r['start'] for r in ok)  # excludes worker startup
    stages = {}
    for r in ok:
        for k, v in r['stages'].items():
            stages[k] = stages.get(k, 0.0) + v
    n_class_calls = len(ok) * len(objects)
    summary = {
        'n_runs': len(ok), 'n_failed': len(records) - len(ok), 'workers': args.workers,
        'classes': [o[0] for o in objects],
        'wall_s': t1 - t0, 'startup_s': (t1 - t0) - busy,
        'wall_s_per_run': (t1 - t0) / len(ok), 'runs_per_s_after_startup': len(ok) / busy,
        'read_s_per_run': sum(r['read_s'] for r in ok) / len(ok),
        'extract_s_per_run': sum(r['extract_s'] for r in ok) / len(ok),
        'write_s_per_run': sum(r['write_s'] for r in ok) / len(ok),
        'stage_s_per_class': {k: v / n_class_calls for k, v in stages.items()},
        # worker CPU time includes startup, so divide by the wall time that includes it too
        'cpu_utilisation': sum(r['cpu_s'] for r in by_pid.values()) / ((t1 - t0) * args.workers),
        'peak_rss_gb_max_worker': max(r['peak_rss_gb'] for r in by_pid.values()),
        'peak_rss_gb_sum_workers': sum(r['peak_rss_gb'] for r in by_pid.values()),
        'picks': {o[0]: sum(r['picks'][o[0]] for r in ok) for o in objects},
    }
    summary['counters'] = {}
    for r in ok:
        for name, counters in r['counters'].items():
            total = summary['counters'].setdefault(name, {})
            for k, v in counters.items():
                total[k] = total.get(k, 0) + v
    gpu = [r for r in ok if 'peak_cuda_gb' in r]
    if gpu:  # per worker process
        summary['upload_s_per_run'] = sum(r['upload_s'] for r in gpu) / len(gpu)
        summary['peak_cuda_gb'] = max(r['peak_cuda_gb'] for r in gpu)
        summary['peak_cuda_reserved_gb'] = max(r['peak_cuda_reserved_gb'] for r in gpu)

    print(json.dumps(summary, indent=2))
    if args.out:
        with open(args.out, 'w') as f:
            json.dump({'args': _plain(args), 'summary': summary, 'runs': records}, f, indent=2)


# -------------------------------------------------------------- parity

def _load(root, run, user, session, name):
    path = os.path.join(root, 'ExperimentRuns', run, 'Picks', f'{user}_{session}_{name}.json')
    if not os.path.exists(path):
        return np.empty((0, 3))
    with open(path) as f:
        points = json.load(f).get('points', [])
    return np.array([[p['location'][k] for k in 'xyz'] for p in points], float).reshape(-1, 3)


def match_one_to_one(a, b, max_dist):
    """Distances of the one-to-one matched pairs of (a, b) that lie within max_dist."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    if not len(a) or not len(b):
        return np.empty(0)
    d = cdist(a, b)
    rows, cols = linear_sum_assignment(np.where(d <= max_dist, d, 1e9))
    d = d[rows, cols]
    return d[d <= max_dist]


def parity(args):
    config = json.load(open(args.config))
    names = [o['name'] for o in config['pickable_objects'] if o.get('is_particle')]
    root_a = args.root_a or config['overlay_root'].replace('local://', '')
    root_b = args.root_b or root_a
    a_id, b_id = split_uri(args.a), split_uri(args.b)
    max_dist = args.max_dist_voxels * args.voxel_size
    run_ids = read_runs(args.runs)

    # a missing pick file means "no picks" only if the run and the session really exist
    for root, (user, session) in ((root_a, a_id), (root_b, b_id)):
        run_dirs = [os.path.join(root, 'ExperimentRuns', r) for r in run_ids]
        missing = [d for d in run_dirs if not os.path.isdir(d)]
        if not run_ids or missing:
            raise SystemExit(f'{len(missing)} of {len(run_ids)} runs not found under {root}: {missing[:3]}')
        if not any(f.startswith(f'{user}_{session}_') for d in run_dirs
                   if os.path.isdir(os.path.join(d, 'Picks')) for f in os.listdir(os.path.join(d, 'Picks'))):
            raise SystemExit(f'no picks for {user}/{session} under {root}')

    rows, failed = [], False
    print(f"{'class':22s} {'n_a':>6s} {'n_b':>6s} {'match':>6s} {'exact':>6s} {'F1':>7s} {'med_vox':>8s} {'p99_vox':>8s}")
    for name in names:
        n_a = n_b = 0
        dists = []
        for run_id in run_ids:
            a, b = _load(root_a, run_id, *a_id, name), _load(root_b, run_id, *b_id, name)
            n_a, n_b = n_a + len(a), n_b + len(b)
            dists.extend(match_one_to_one(a, b, max_dist) / args.voxel_size)
        d = np.array(dists)
        f1 = 2 * len(d) / (n_a + n_b) if n_a + n_b else 1.0
        row = dict(name=name, n_a=n_a, n_b=n_b, matched=len(d), exact=int((d <= 1e-6).sum()), f1=f1,
                   median_voxels=float(np.median(d)) if len(d) else None,
                   p99_voxels=float(np.percentile(d, 99)) if len(d) else None)
        rows.append(row)
        failed |= f1 < args.min_f1
        med, p99 = (f'{row[k]:8.4f}' if len(d) else f"{'-':>8s}" for k in ('median_voxels', 'p99_voxels'))
        print(f"{name:22s} {n_a:6d} {n_b:6d} {len(d):6d} {row['exact']:6d} {f1:7.4f} {med} {p99}")
    print(f"gate: F1 >= {args.min_f1} per class, one-to-one within {args.max_dist_voxels} voxel(s): "
          f"{'FAIL' if failed else 'PASS'}")
    if args.out:
        with open(args.out, 'w') as f:
            json.dump({'args': _plain(args), 'classes': rows, 'passed': not failed}, f, indent=2)
    raise SystemExit(1 if failed else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('run', help='time localization and write picks')
    p.add_argument('--config', required=True)
    p.add_argument('--runs', required=True, help='file or comma-separated list of run IDs')
    p.add_argument('--seg-uri', required=True, help='name:user/session')
    p.add_argument('--pick-uri', required=True, help='user/session for the picks written')
    p.add_argument('--voxel-size', type=float, default=10.0)
    p.add_argument('--method', default='watershed')
    p.add_argument('--filter-size', type=int, default=10)
    p.add_argument('--radius-min-scale', type=float, default=0.4)
    p.add_argument('--radius-max-scale', type=float, default=1.0)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--device', default='auto', help='auto, cpu, cuda or cuda:N')
    p.add_argument('--out', help='write the full result as JSON')
    p.set_defaults(func=run)

    p = sub.add_parser('parity', help='one-to-one comparison of two pick sessions')
    p.add_argument('--config', required=True, help='copick config (object names, default overlay root)')
    p.add_argument('--runs', required=True)
    p.add_argument('--a', required=True, help='user/session under test')
    p.add_argument('--b', required=True, help='user/session used as reference')
    p.add_argument('--root-a', help='overlay root of a (default: overlay_root of --config)')
    p.add_argument('--root-b', help='overlay root of b (default: same as a)')
    p.add_argument('--voxel-size', type=float, default=10.0)
    p.add_argument('--max-dist-voxels', type=float, default=1.0)
    p.add_argument('--min-f1', type=float, default=0.99)
    p.add_argument('--out')
    p.set_defaults(func=parity)

    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
