TECTONIC = tectonic -X compile
FIGURES = $(wildcard figures/paper-20261127/*.pdf figures/paper-20261127/*.tex) figures/summary-20261203/fig-summary.pdf
DEPS = preamble.tex references.bib references-pending.bib acl.sty acl_natbib.bst $(FIGURES)

all: main.pdf

main.pdf: main.tex $(DEPS)
	$(TECTONIC) main.tex

clean:
	rm -f *.aux *.log *.bbl *.blg *.out *.fls *.fdb_latexmk *.synctex.gz

.PHONY: all clean
