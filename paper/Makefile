LATEX = pdflatex -interaction=nonstopmode -halt-on-error
BIBTEX = bibtex

all: main.pdf

main.pdf: main.tex references.bib tables figures
	$(LATEX) main
	$(BIBTEX) main || true
	$(LATEX) main
	$(LATEX) main

tables figures:
	@true

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.fdb_latexmk *.fls

distclean: clean
	rm -f main.pdf

.PHONY: all clean distclean tables figures
