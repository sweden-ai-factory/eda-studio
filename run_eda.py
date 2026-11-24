"""Start EDA Studio from source:  python run_eda.py  [--serve | --browser | --debug]"""
import multiprocessing
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "backend"))

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from edastudio.desktop import main

    main()
