from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / 'src'
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from gtcrn_framework.data_prep import audit_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, default=None)
    parser.add_argument('--min-duration', type=float, default=0.05)
    parser.add_argument('--max-duration', type=float, default=30.0)
    args = parser.parse_args()

    splits = {}
    warning = False
    for split in ('train', 'valid', 'test'):
        clean_dir = args.root / split / 'clean'
        noisy_dir = args.root / split / 'noisy'
        if not clean_dir.exists() and not noisy_dir.exists():
            continue
        report = audit_split(args.root, split, min_duration=args.min_duration, max_duration=args.max_duration)
        report_dict = {
            'paired_count': report.paired_count,
            'clean_only': report.clean_only,
            'noisy_only': report.noisy_only,
            'too_short': report.too_short,
            'too_long': report.too_long,
            'sample_rates': report.sample_rates,
            'clean_count': report.clean_count,
            'noisy_count': report.noisy_count,
        }
        if report.clean_only or report.noisy_only or report.too_short or report.too_long or len(report.sample_rates) > 1:
            warning = True
        splits[split] = report_dict

    payload = {
        'root': str(args.root),
        'splits': splits,
        'summary': {
            'status': 'warning' if warning else 'ok',
            'split_count': len(splits),
        },
    }

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')

    print(json.dumps(payload, ensure_ascii=False))


if __name__ == '__main__':
    main()
