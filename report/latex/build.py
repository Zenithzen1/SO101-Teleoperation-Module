"""Build the report PDFs with pdflatex (3 passes; latexmk needs Perl, which MiKTeX here lacks).

    python report/latex/build.py            -> teleop_report.pdf, test_records.pdf
    python report/latex/build.py --sync     -> also copy to OneDrive as TELEOP_REPORT.pdf / TEST_RECORDS.pdf
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = {"teleop_report": "TELEOP_REPORT.pdf", "test_records": "TEST_RECORDS.pdf"}
ONEDRIVE = Path.home() / "OneDrive" / "Robotic Arm" / "Reports"


def build(name):
    for ext in ("aux", "toc", "out"):          # a half-written aux from an interrupted run breaks pass 1
        (HERE / f"{name}.{ext}").unlink(missing_ok=True)
    for i in range(3):
        p = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"], cwd=HERE,
                           capture_output=True, text=True, encoding="latin-1")
        if p.returncode:
            err = [ln for ln in p.stdout.splitlines() if ln.startswith("!") or re.match(r"l\.\d+", ln)]
            sys.exit(f"{name}: pdflatex failed on pass {i + 1}:\n" + "\n".join(err[:10]))
    log = (HERE / f"{name}.log").read_text(encoding="latin-1")
    issues = re.findall(r"(Overfull \\hbox \((\d+\.\d+)pt too wide\).*?lines? \d+(?:--\d+)?)", log)
    big = [s for s, w in issues if float(w) > 5]
    undef = re.findall(r"LaTeX Warning: (?:Reference|Citation) `([^']+)' .* undefined", log)
    pages = re.search(r"Output written on .*?\((\d+) pages", p.stdout)
    print(f"{name}.pdf: {pages.group(1) if pages else '?'} pages, {len(big)} overfull boxes > 5pt, "
          f"{len(set(undef))} undefined refs")
    for s in big[:8]:
        print("   ", s)
    for u in sorted(set(undef)):
        print("    undefined:", u)


if __name__ == "__main__":
    for name in DOCS:
        build(name)
    for ext in ("aux", "log", "out", "toc", "lof"):
        for f in HERE.glob(f"*.{ext}"):
            f.unlink()
    if "--sync" in sys.argv:
        ONEDRIVE.mkdir(parents=True, exist_ok=True)
        for name, upper in DOCS.items():
            shutil.copy2(HERE / f"{name}.pdf", ONEDRIVE / upper)
            print("synced ->", ONEDRIVE / upper)
