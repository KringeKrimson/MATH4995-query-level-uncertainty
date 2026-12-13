# HKUST MATH4995 final report

**Course submission** — Tuesday, 22 December 2026, 23:59 Hong Kong time, via Canvas. Weight 20%. The target is 8–12 pages excluding references and appendices. The draft uses the official NeurIPS 2026 preprint style with an HKUST course title block.

[Read the completed research report (PDF)](MATH4995-final-report.pdf). This copy is generated from the tracked source and aggregate tables. The Canvas title block is configured locally using the private build below.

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

The build writes `report/build/main.pdf`. The [main source](main.tex), [appendices](appendix.tex) and [bibliography](references.bib) use the frozen [held-out contrasts](../capstone/phase4d/evidence/study_comparison.csv), [threshold-transfer results](../capstone/phase5/evidence/threshold_transfer.csv) and [Portfolio B tables and figures](../capstone/portfolio_b/evidence/). The build renders four publication-specific vector figures into `report/build/generated/publication/` at the NeurIPS text width of 5.5 inches. [Plot code](publication_figures.py) · [Shared style](publication.mplstyle)

The archived Portfolio B figures and checksums remain at their original paths. The report build uses frozen aggregate inputs only. The [revision summary](REVISION_SUMMARY.md) records verification and items for personal review.

## Private course copy

Copy `report/author.private.tex.example` to `report/author.private.tex`, fill in the ID locally, and run `sh report/build.sh --private`. This writes `report/build/private.pdf`. Review the title block and page count before uploading that file to Canvas. The private author file and build directory are Git-ignored. The default build always writes the ID-free `report/build/main.pdf`.

The revised draft is ready for personal and independent scientific review. For Canvas, build the private copy and verify the cover details in the final single PDF.
