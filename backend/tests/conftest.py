import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# keep tests away from the user's real recent-files list / logs
os.environ["APPDATA"] = tempfile.mkdtemp(prefix="eda_test_appdata_")
# pre-trained model weights: never download during tests - use a local copy if one is given (EDA_TEST_MODEL_DIR)
os.environ["EDA_MODEL_DIR"] = os.environ.get("EDA_TEST_MODEL_DIR") or tempfile.mkdtemp(prefix="eda_test_models_")
