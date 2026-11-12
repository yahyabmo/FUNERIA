#!/usr/bin/env bash
# Compile la présentation (deux passes pour les superpositions TikZ).
set -euo pipefail
cd "$(dirname "$0")"
if ! kpsewhich beamer.cls >/dev/null; then
  # Arbre TeX extrait sans droits root : apt-get download texlive-{latex-recommended,latex-extra,pictures,lang-french} + dpkg -x
  export TEXMFHOME="${TEXMFHOME:-$HOME/.local/texdeb/root/usr/share/texlive/texmf-dist}"
fi
for _ in 1 2; do pdflatex -interaction=nonstopmode -halt-on-error rapport_avancement.tex >/dev/null; done
rm -f rapport_avancement.{aux,log,nav,out,snm,toc,vrb}
echo "OK : $(pwd)/rapport_avancement.pdf"
