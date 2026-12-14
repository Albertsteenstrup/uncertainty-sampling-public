TECTONIC = tectonic -X compile
DEPS = preamble.tex references.bib references-pending.bib acl.sty acl_natbib.bst

all: main.pdf

main.pdf: main.tex $(DEPS)
	$(TECTONIC) main.tex

clean:
	rm -f *.aux *.log *.bbl *.blg *.out *.fls *.fdb_latexmk *.synctex.gz

.PHONY: all clean
