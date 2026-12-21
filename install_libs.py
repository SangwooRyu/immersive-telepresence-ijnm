"""Download external libraries at fixed revisions; keep them out of Git."""

from pathlib import Path
import os
import shutil
import subprocess
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parent
SOURCES = (
    (
        "https://github.com/yfeng95/DECA.git",
        "a11554ae2a2b0f3998cf1fa94dd4db03babb34a2",
        "decalib",
        "libs/deca/decalib",
    ),
    (
        "https://github.com/PeterL1n/RobustVideoMatting.git",
        "53d74c6826735f01f4406b5ca9075eee27bec094",
        "model",
        "libs/rvm",
    ),
)


def install() -> None:
    git = shutil.which("git")
    if git is None:
        windows_git = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/cmd/git.exe"
        if not windows_git.is_file():
            raise RuntimeError("Git is required to install the external libraries")
        git = str(windows_git)

    temporary_root = PROJECT_ROOT / "tmp"
    temporary_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vv-tele-libs-", dir=temporary_root) as temporary:
        for index, (url, revision, source_dir, destination_dir) in enumerate(SOURCES):
            checkout = Path(temporary) / str(index)
            subprocess.run([git, "clone", "--no-checkout", url, str(checkout)], check=True)
            subprocess.run([git, "-C", str(checkout), "checkout", "--detach", revision], check=True)

            # Preserve the existing checkpoint loading behavior on both CUDA
            # variants, including PyTorch versions defaulting to weights_only=True.
            if source_dir == "decalib":
                deca_file = checkout / source_dir / "deca.py"
                source = deca_file.read_text(encoding="utf-8")
                original = "checkpoint = torch.load(model_path)"
                if source.count(original) != 1:
                    raise RuntimeError("Unexpected DECA checkpoint loader; installation stopped")
                deca_file.write_text(
                    source.replace(original, "checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)"),
                    encoding="utf-8",
                )

            destination = PROJECT_ROOT / destination_dir
            shutil.copytree(checkout / source_dir, destination, dirs_exist_ok=True)
            license_dir = destination.parent if source_dir == "decalib" else destination
            shutil.copy2(checkout / "LICENSE", license_dir / "LICENSE")
            print(f"Installed {destination_dir} at {revision}")


if __name__ == "__main__":
    install()
