import csv
import json
from pathlib import Path

import yaml


class ExperimentLog:
    def __init__(self, directory):
        self.directory = Path(directory)

    def prepare(self, config, environment):
        if self.directory.exists() and any(self.directory.iterdir()):
            raise FileExistsError("Output directory is not empty; resume or choose a new directory")

        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "config.yaml").write_text(
            yaml.safe_dump(config.to_dict(), sort_keys=False),
            encoding="utf-8",
        )
        self.write_json("environment.json", environment)

    def write_json(self, name, value):
        # Replace the log after writing 写完临时文件后替换日志
        temporary = self.directory / (name + ".tmp")
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(self.directory / name)

    def history(self, rows):
        self.write_csv("history.csv", rows)

    def write_csv(self, name, rows):
        temporary = self.directory / (name + ".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(self.directory / name)
