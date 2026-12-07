# make        build main.pdf
# make watch  rebuild on every save
# make clean  remove build output
#
# Figures come from ../paper/figs/ and report/figs/; tables from ../paper/tables/;
# references from ../paper/refs.bib. Nothing is copied, so the report and paper stay in step.

main.pdf: main.tex frontpage.tex $(wildcard chapters/*.tex figs/* ../paper/figs/* ../paper/tables/*) ../paper/refs.bib
	tectonic --synctex --keep-logs main.tex

watch:
	tectonic -X watch

clean:
	rm -f main.pdf main.log main.synctex.gz main.aux main.bbl main.blg main.out main.toc

.PHONY: watch clean
