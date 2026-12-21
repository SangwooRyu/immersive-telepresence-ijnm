"""Print frame counts for dataset sequences id1 through id8."""

import argparse
from pathlib import Path


def analyze_dataset(data_root):
    print('Seq Name | Num Frames')
    for idx in range(1, 9):
        seq_name = f'id{idx}'
        img_dir = data_root / seq_name / 'ori_imgs'
        exts = (".jpg", ".jpeg", ".png")
        num_frames = sum(
            1 for path in img_dir.iterdir()
            if path.is_file() and path.suffix.lower() in exts
        )
        print(f'{seq_name}      | {num_frames}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(__file__).resolve().parent / "NeRFBlendshape" / "dataset",
        help="Dataset root directory (default: NeRFBlendshape/dataset)",
    )
    args = parser.parse_args()
    try:
        analyze_dataset(args.data_root)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
