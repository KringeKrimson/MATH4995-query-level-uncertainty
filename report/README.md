# HKUST MATH4995 final report

**Course submission** — Tuesday, 22 December 2026, 23:59 Hong Kong time, via Canvas. Weight 20%. The target is 8–12 pages excluding references and appendices. The draft uses the official NeurIPS 2026 preprint style with an HKUST course title block.

## Build

Use Python 3.11 and a TeX Live installation with `latexmk`, `pdflatex`, BibTeX and the standard packages in [`main.tex`](main.tex). From the repository root:

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r report/requirements.txt
sh report/build.sh
```

The first build fetches the official ZIP, verifies the archive and style SHA-256, and installs the unchanged style at `report/neurips_2026.sty`. To build offline, first run `python report/fetch_style.py --archive /path/to/official.zip` with a copy of the linked official ZIP. The installed file is ignored by Git. [NeurIPS 2026 template source](https://neurips.cc/Conferences/2026/CallForPapers)

If a macOS shell finds an incompatible Perl before the system Perl, put `/usr/bin` ahead of that Perl in `PATH` and retain TeX Live on `PATH`.

The build writes `report/build/main.pdf`. It creates vector PDF figures and LaTeX tables from the frozen [held-out contrasts](../capstone/phase4d/evidence/study_comparison.csv) and [threshold-transfer results](../capstone/phase5/evidence/threshold_transfer.csv). It needs no raw captures, model weights or notebooks. The report appendix lists the sources and evidentiary status of the results.

## Private course copy

Copy `report/author.private.tex.example` to `report/author.private.tex`, fill in the ID locally, and run `sh report/build.sh --private`. This writes `report/build/private.pdf`. Review the title block and page count before uploading that file to Canvas. The private author file and build directory are Git-ignored. The default build always writes the ID-free `report/build/main.pdf`.

Before submission, review the draft with course feedback, confirm the title-block details and resolve the commented draft TODOs.
