"""Times of the executed notebook: python notebooks/build/timings.py [notebook] (default notebooks/thesis_notebook.ipynb).

nbconvert --execute records in each code cell when the kernel received it and when it replied (metadata.execution); the time
of a cell is shell.execute_reply minus iopub.execute_input. build.py writes the section of every cell in metadata.section.
Prints, as Markdown: the time of every code cell, the sum per section in the order of the notebook (with the title of the
section, its first heading), the total, and the cells above 30 seconds.
"""
import re
import sys
from datetime import datetime
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]
SLOW = 30.0                                  # seconds: the cells listed apart


def seconds(cell):
    """Execution time of a code cell, or None if the notebook was not executed by nbconvert."""
    ex = cell.metadata.get("execution", {})
    if "iopub.execute_input" not in ex or "shell.execute_reply" not in ex:
        return None
    t = lambda k: datetime.fromisoformat(ex[k].replace("Z", "+00:00"))
    return (t("shell.execute_reply") - t("iopub.execute_input")).total_seconds()


def heading(source):
    """The first Markdown heading of a cell, without the #s; None if it has none."""
    m = re.search(r"^#+\s+(.+)$", source, re.M)
    return m.group(1).strip() if m else None


def main(path):
    nb = nbformat.read(str(path), as_version=4)
    cells, sections = [], {}                 # sections: name -> [title, code cells, seconds], in order of appearance
    for i, c in enumerate(nb.cells):
        sec = c.metadata.get("section", "?")
        entry = sections.setdefault(sec, [None, 0, 0.0])
        if c.cell_type == "markdown" and entry[0] is None:
            entry[0] = heading(c.source)
        if c.cell_type == "code":
            s = seconds(c)
            if s is None:
                sys.exit(f"cell {i} has no execution times: run nbconvert --execute first")
            first = next((l for l in c.source.splitlines() if l.strip() and not l.startswith("#")), "")
            cells.append((i, sec, first[:70], s))
            entry[1] += 1
            entry[2] += s
    total = sum(s for *_, s in cells)
    print(f"# Times of {path.name}\n\n{len(cells)} code cells, {total:.1f} s in total.\n")
    print("| section | title | code cells | seconds |\n|---|---|---:|---:|")
    for sec, (title, n, s) in sections.items():
        print(f"| {sec} | {title or ''} | {n} | {s:.2f} |")
    print(f"| total | | {len(cells)} | {total:.2f} |\n")
    slow = [c for c in cells if c[3] > SLOW]
    print(f"Cells above {SLOW:g} s: " + (", ".join(f"cell {i} ({sec}, {s:.1f} s)" for i, sec, _, s in slow) or "none") + "\n")
    print("| cell | section | first line | seconds |\n|---:|---|---|---:|")
    for i, sec, first, s in cells:
        print(f"| {i} | {sec} | `{first.replace('|', '/')}` | {s:.2f} |")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "notebooks" / "thesis_notebook.ipynb")
