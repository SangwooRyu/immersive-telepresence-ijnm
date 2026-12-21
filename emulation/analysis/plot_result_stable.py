"""Plot stable emulation evaluation results as FPS/latency/PSNR bars."""

from pathlib import Path

from emulation.analysis._plot_result import main


if __name__ == "__main__":
    main(
        Path("runs/emulation/stable/analysis/policy_summary.csv"),
        Path("runs/emulation/stable/analysis/result_stable.png"),
        "Stable Emulation Evaluation",
    )
