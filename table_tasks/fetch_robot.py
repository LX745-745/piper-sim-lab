"""Download the pinned upstream model without including it in this repository."""
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / 'vendor' / 'agx_arm_sim'
REMOTE = 'https://github.com/agilexrobotics/agx_arm_sim.git'
REVISION = 'f8cd8b147c75d59e14f90fb0646770eefa268ed0'
MODEL = Path('mujoco/agilex_arm/agilex_piper')


def git(*args):
    subprocess.run(['git', '-C', str(VENDOR), *args], check=True)


def main():
    if not (VENDOR / '.git').is_dir():
        VENDOR.mkdir(parents=True, exist_ok=False)
        git('init', '--quiet')
        git('remote', 'add', 'origin', REMOTE)
    git('fetch', '--depth', '1', REMOTE, REVISION)
    git('checkout', REVISION, '--', 'README.md', MODEL.as_posix())
    print(VENDOR / MODEL)


if __name__ == '__main__':
    main()
