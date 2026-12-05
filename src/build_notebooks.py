"""Convierte los scripts `src/nb_src/*.py` (celdas separadas por `# %%`) en notebooks .ipynb.

Uso:  python src/build_notebooks.py
Una celda que empieza con `# %% [markdown]` se convierte en markdown; el resto de
líneas de esa celda deben comenzar con `# ` (se elimina el prefijo).
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "nb_src"
OUT = ROOT / "notebooks"


def parse(text: str):
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        body = "\n".join(buf).strip("\n")
        if not body.strip():
            return
        if kind == "md":
            lines = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines()]
            cells.append(nbf.v4.new_markdown_cell("\n".join(lines)))
        else:
            cells.append(nbf.v4.new_code_cell(body))

    for line in text.splitlines():
        if line.startswith("# %%"):
            flush()
            kind = "md" if "[markdown]" in line else "code"
            buf = []
        else:
            buf.append(line)
    flush()
    return cells


def main():
    """Sin argumentos construye todos; con argumentos (p. ej. `03 05`) solo los que empiezan con ese prefijo."""
    import sys
    OUT.mkdir(exist_ok=True)
    wanted = sys.argv[1:]
    for src in sorted(SRC.glob("*.py")):
        if wanted and not src.stem.startswith(tuple(wanted)):
            continue
        nb = nbf.v4.new_notebook()
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nb.cells = parse(src.read_text(encoding="utf-8"))
        dst = OUT / (src.stem + ".ipynb")
        nbf.write(nb, dst)
        print("escrito", dst.relative_to(ROOT))


if __name__ == "__main__":
    main()
