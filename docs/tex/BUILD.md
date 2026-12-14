# Academic report

Compile from this folder. In Overleaf, set the main document to `report.tex` and choose pdfLaTeX with BibTeX. A recent TeX Live installation with the recommended, extra, pictures, science and Latin Modern packages is sufficient.

```sh
pdflatex -halt-on-error report.tex
bibtex report
pdflatex -halt-on-error report.tex
pdflatex -halt-on-error report.tex
```

- Edit the institutional details, course code, instructor, class, date and student table in `front/cover.tex`. The three name rows are examples of the layout. Add or remove rows to fit the group. An optional `figures/university-logo.pdf` replaces the original rotation illustration.
- The chapters, bibliography, plots, numerical tables and inline TikZ diagrams are included. The project figures are vector PDFs. No network, external graphics conversion, Python or model weights are required for compilation.
- Build the presentation separately by running pdfLaTeX twice on `slides.tex`. Keep its three PNGs in `figures/`.
