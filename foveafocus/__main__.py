"""Run FoveaFocus from raw screenshots to one scored prediction per task."""
import argparse
import json
import os
from pathlib import Path

from foveafocus.backends import MODEL_NAMES


def main():
    root = Path.cwd()
    parser = argparse.ArgumentParser(prog='foveafocus', description=__doc__)
    parser.add_argument('--backend', choices=MODEL_NAMES, default='qwen3')
    parser.add_argument('--benchmark', choices=('screenspot-pro', 'osworld-g'), default='screenspot-pro',
                        help='OSWorld-G uses the Refined instructions and clickable targets.')
    parser.add_argument('--dataset', type=Path, help='Root of the selected benchmark.')
    parser.add_argument('--model-dir', type=Path, help='Local weights and tokenizer for the selected backend.')
    parser.add_argument('--out', type=Path, help='Run directory; identical runs resume their own checkpoints.')
    parser.add_argument('--gpus', nargs='+', type=int, default=list(range(8)), help='Physical GPU IDs, one replica per GPU.')
    parser.add_argument('--limit', type=int, help='Evaluate the first K IDs in deterministic hash order.')
    parser.add_argument('--port-base', type=int, default=10320)
    parser.add_argument('--status', action='store_true', help='Read saved progress without loading a model.')
    args = parser.parse_args()
    out = (args.out or root/'result'/args.backend/args.benchmark).expanduser().resolve()
    if args.status:
        state = out/'status.json'
        print(state.read_text().strip() if state.is_file() else f'No run status at {out}')
        for stage in ('direct8', 'crop_zoom', 'gated_refinement'):
            print(stage, sum(1 for _ in (out/stage/'records').glob('*.json')))
        summary = out/'evaluation_only/summary.json'
        if summary.exists():
            r = json.loads(summary.read_text())
            print(f"{r['correct']}/{r['n']}  {r['accuracy_pct']:.2f}%")
        return
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if not 1 <= args.port_base <= 43000:
        parser.error('--port-base must leave room for the vLLM worker ports')
    os.environ['FOVEAFOCUS_BACKEND'] = args.backend
    if args.model_dir is not None:
        os.environ['FOVEAFOCUS_MODEL_DIR'] = str(args.model_dir.expanduser().resolve())
    else:
        os.environ.setdefault('FOVEAFOCUS_MODEL_DIR', str(root.parent/'models'/MODEL_NAMES[args.backend]))
    name = 'ScreenSpot-Pro' if args.benchmark == 'screenspot-pro' else 'OSWorld-G'
    default = Path(os.environ.get('FOVEAFOCUS_DATASET', root.parent/'datasets'/name))
    dataset = (args.dataset or default).expanduser().resolve()
    from foveafocus.runner import run
    run(out, args.benchmark, dataset, args.limit, args.gpus, args.port_base)


if __name__ == '__main__':
    main()
