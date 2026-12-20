"""Build a self-contained submission without raw survey data or virtual environments."""

from hashlib import sha256
from zipfile import ZipFile, ZIP_DEFLATED
from pypdf import PdfReader
from src.common import ROOT


def main():
    paths = [ROOT / x for x in ["AGENTS.md", "README.md", "requirements.txt", ".gitignore"]]
    for folder in ["app", "src", "reports", "configs", "docs", "outputs"]:
        paths.extend(
            p
            for p in (ROOT / folder).rglob("*")
            if p.is_file()
            and p.suffix in {".py", ".md", ".pdf", ".csv", ".png", ".json", ".joblib"}
            and "__pycache__" not in p.parts
        )
    paths.extend((ROOT / "data/processed").glob("*.csv"))
    paths.extend((ROOT / "data").rglob(".gitkeep"))
    assert len(PdfReader(ROOT / "reports/slides/BRFSS-2022.pdf").pages) == 20
    assert len(PdfReader(ROOT / "reports/report.pdf").pages) >= 16
    name = ROOT / "BRFSS-2022-BTL.zip"
    with ZipFile(name, "w", ZIP_DEFLATED) as z:
        manifest = []
        for p in sorted(paths):
            relative = p.relative_to(ROOT).as_posix()
            assert not relative.endswith((".parquet", "split.csv", "_nans.csv", ".zip"))
            z.write(p, relative)
            manifest.append(sha256(p.read_bytes()).hexdigest() + "  " + relative)
        z.writestr("SHA256SUMS.txt", "\n".join(manifest) + "\n")
    with ZipFile(name) as z:
        assert z.testzip() is None
        for row in z.read("SHA256SUMS.txt").decode().splitlines():
            expected, path = row.split("  ", 1)
            assert sha256(z.read(path)).hexdigest() == expected
        print(name.name, len(z.namelist()), name.stat().st_size)


if __name__ == "__main__":
    main()
