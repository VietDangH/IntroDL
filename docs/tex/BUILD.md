# Building the report and slides

This directory is the single LaTeX source for the final deliverables. Use pdfLaTeX and BibTeX from a recent TeX Live installation. The Vietnamese member names need the `vntex` package for the T5 font encoding (`tlmgr install vntex` on TinyTeX; Overleaf and full TeX Live include it). In Overleaf select `main_revised.tex` (`report.tex` loads the same document). Locally, run from this directory:

```sh
mkdir -p build
pdflatex -output-directory=build main_revised.tex
(cd build && BIBINPUTS=.. bibtex main_revised)
pdflatex -output-directory=build main_revised.tex
pdflatex -output-directory=build main_revised.tex
pdflatex -output-directory=build slides.tex
pdflatex -output-directory=build slides.tex
cp build/main_revised.pdf ../report.pdf
cp build/slides.pdf ../slides.pdf
```

Chapters live in `revised/`, appendices in `chapters/appendix.tex` and `revised/10_supplement.tex`. Running `python publish.py` from `code/` regenerates `figures/matched.pdf`, `figures/training.pdf` and every table except `tables/cases.tex`.

Earlier report and slide sources are archived outside the repository.
