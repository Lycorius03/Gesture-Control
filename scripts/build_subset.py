import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from gesture_recognition.data.builder import SubsetBuilder


if __name__ == "__main__":
    # Build the Jester subset 按固定规则构建实验子集
    SubsetBuilder(PROJECT).build()
