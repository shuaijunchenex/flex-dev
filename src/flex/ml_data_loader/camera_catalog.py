from __future__ import annotations

from pathlib import Path

from flex.ml_data_loader.image_benchmark_data import ImageCatalog, ImageRecord, content_hash, prepare_dataset


class CameraCatalogLoader:
    """
    " Load an image catalog by dataset name.

    ``office_caltech10`` and ``imagenette_v2`` use the checked benchmark catalogs; any other
    name is read as ``root/<domain>/<class>/<image>`` (Office-Home, DomainNet), optionally
    restricted to a list of classes.
    """

    IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
    BENCHMARKS = ("office_caltech10", "imagenette_v2")

    @staticmethod
    def load(dataset: str, root: str | Path, *, classes: list[str] | None = None,
             domains: list[str] | None = None, download: bool = False) -> ImageCatalog:
        if dataset in CameraCatalogLoader.BENCHMARKS:
            if classes or domains:
                raise ValueError(f"{dataset} has a fixed class and domain set")
            return prepare_dataset(dataset, root, download=download)
        return CameraCatalogLoader.folder_catalog(dataset, root, classes=classes, domains=domains)

    @staticmethod
    def folder_catalog(name: str, root: str | Path, *, classes: list[str] | None = None,
                       domains: list[str] | None = None) -> ImageCatalog:
        """
        " ``root/<domain>/<class>/<image>``; sample ids are ``<domain>/<class>/<file>``
        """
        root = Path(root)
        if not root.is_dir():
            raise FileNotFoundError(f"{name} data not found under {root}")
        domain_dirs = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
        if domains is not None:
            missing = set(domains) - {d.name for d in domain_dirs}
            if missing:
                raise ValueError(f"Missing domains under {root}: {sorted(missing)}")
            domain_dirs = [d for d in domain_dirs if d.name in domains]
        found = sorted({c.name for d in domain_dirs for c in d.iterdir() if c.is_dir()})
        if classes is not None:
            missing = set(classes) - set(found)
            if missing:
                raise ValueError(f"Missing classes under {root}: {sorted(missing)}")
            found = sorted(classes)
        records = {}
        for domain in domain_dirs:
            for folder in sorted(c for c in domain.iterdir() if c.is_dir() and c.name in found):
                for path in sorted(folder.iterdir()):
                    if path.suffix.lower() in CameraCatalogLoader.IMAGE_EXTENSIONS:
                        sid = f"{domain.name}/{folder.name}/{path.name}"
                        records[sid] = ImageRecord(sid, found.index(folder.name), "all", domain.name, path)
        if not records:
            raise ValueError(f"No images found under {root}")
        fingerprint = content_hash([(r.sample_id, r.label) for r in records.values()])
        return ImageCatalog(name, tuple(found), records, fingerprint)
