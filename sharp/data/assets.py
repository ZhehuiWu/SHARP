"""Resolve the downloaded data and checkpoint paths."""
import hashlib
import json
from functools import cached_property
from pathlib import Path

from .io import read_json


def asset_path(root, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Expected a relative asset path: {name}")
    return root / relative


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Assets:
    def __init__(self, config=None, root=None):
        default = Path(__file__).with_name("assets.json")
        path = Path(config or default).resolve()
        if root is None:
            catalog = read_json(path)
            self.layout = (path.parent / catalog["layout"]).resolve()
            self.test_data = (path.parent / catalog["test_data"]).resolve()
        else:
            root = Path(root).expanduser().resolve()
            self.layout = root / "checkpoints/layout.json"
            self.test_data = root / "test_data"

    @property
    def runtime_root(self):
        return self.layout.parent / "runtime"

    @cached_property
    def layout_document(self):
        if not self.layout.is_file():
            raise FileNotFoundError(f"Missing {self.layout}. See README.md for test assets.")
        return read_json(self.layout)

    @cached_property
    def roots(self):
        return {name: asset_path(self.runtime_root, self.layout_document[name])
                for name in ("archive", "data_root")}

    @property
    def archive(self):
        return self.roots["archive"]

    @property
    def root(self):
        return self.roots["data_root"]

    @property
    def references(self):
        return asset_path(self.archive, self.layout_document["references"])

    def resolve_frozen_path(self, path):
        """Resolve a bundle-relative tool or weight path."""
        relative = asset_path(Path(), path)
        if not relative.parts:
            return self.runtime_root
        prefix = relative.parts[0]
        directories = self.layout_document.get("runtime_directories", {})
        directory = asset_path(self.runtime_root, directories.get(prefix, prefix))
        return directory.joinpath(*relative.parts[1:])

    def relocate_tool(self, record):
        tool = dict(record["tool"])
        for key in ("workspace", "checkpoint"):
            tool[key] = str(self.resolve_frozen_path(tool[key]))
        return dict(record, tool=tool)

    def file(self, name):
        relative = self.layout_document["files"][name]
        root = self.root if name == "source_contract" else self.archive
        path = asset_path(root, relative)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. See README.md for test assets.")
        return path

    def original_rows(self, domain):
        base = self.references / domain
        rows = {}
        for index in range(8):
            path = base / f"shard_{index:02d}" / "rows.jsonl"
            for line in path.read_text().splitlines():
                row = json.loads(line)
                if row["id"] in rows:
                    raise ValueError(f"Duplicate reference ID {row['id']}")
                rows[row["id"]] = row
        expected = set(read_json(self.file("manifest"))[domain])
        if set(rows) != expected:
            raise ValueError(f"Reference coverage differs from frozen {domain} manifest")
        return rows
