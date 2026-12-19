#!/usr/bin/env bash
# Compile la présentation du jalon 2 : pdflatex (deux passes), puis copie dans docs/presentations/.
set -euo pipefail
cd "$(dirname "$0")"
NAME=jalon2
for _ in 1 2; do pdflatex -interaction=nonstopmode -halt-on-error "$NAME.tex" >/dev/null; done
rm -f "$NAME".{aux,log,nav,out,snm,toc,vrb}
cp "$NAME.pdf" ../presentations/jalon2_FUNERIA.pdf
echo "OK : $(pwd)/$NAME.pdf (copié dans docs/presentations/)"
