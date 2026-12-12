# make        build main.pdf
# make watch  rebuild on every save
# make clean  remove build output
#
# Figures come from figs/, ../report/figs/ and ../paper/figs/; tables from ../paper/tables/.
# Nothing is copied, so the slides, report and paper stay in step.

main.pdf: main.tex $(wildcard sections/*.tex figs/* ../report/figs/* ../paper/figs/* ../paper/tables/*)
	tectonic --synctex --keep-logs main.tex

watch:
	tectonic -X watch

clean:
	rm -f main.pdf main.log main.synctex.gz main.aux main.nav main.out main.snm main.toc main.vrb

.PHONY: watch clean

figs/suites.tex figs/stage-ratios.tex figs/optimum.tex: figs/make_tables.py ../report/chapters/05_results.tex ../paper/tables/stages.tex
	python3 figs/make_tables.py

main.pdf: figs/suites.tex figs/stage-ratios.tex figs/optimum.tex

figs/slide-coverage.pdf: figs/make_coverage.py ../paper/tables/specialists.tex ../paper/tables/stages.tex
	MPLBACKEND=Agg ../.venv/bin/python figs/make_coverage.py

main.pdf: figs/slide-coverage.pdf

figs/slide-forest.pdf: figs/make_forest.py ../paper/tables/specialists.tex
	MPLBACKEND=Agg ../.venv/bin/python figs/make_forest.py

figs/slide-optimum.pdf: figs/make_optimum.py figs/optimum.tex
	MPLBACKEND=Agg ../.venv/bin/python figs/make_optimum.py

main.pdf: figs/slide-forest.pdf figs/slide-optimum.pdf

figs/target-cards.tex: figs/make_target_cards.py ../benchmarks/test_s5_v1.json
	python3 figs/make_target_cards.py

main.pdf: figs/target-cards.tex
