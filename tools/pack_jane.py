"""Phylotic `.jane` container packer (thin CLI alias over pack_optc.py)."""
import runpy
from pathlib import Path
if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("pack_optc.py")), run_name="__main__")
