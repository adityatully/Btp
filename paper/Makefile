# make        build main.pdf
# make watch  rebuild on every save
# make figs   regenerate figures and tables from the run folders
# make clean  remove build output

main.pdf: main.tex refs.bib $(wildcard sections/*.tex figs/* tables/*)
	tectonic --synctex --keep-logs main.tex

watch:
	tectonic -X watch

figs:
	@for s in scripts/*.py; do [ -e "$$s" ] || continue; echo "$$s"; uv run python "$$s" || exit 1; done

clean:
	rm -f main.pdf main.log main.synctex.gz

.PHONY: watch figs clean
