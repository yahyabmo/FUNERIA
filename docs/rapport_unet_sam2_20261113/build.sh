#!/usr/bin/env bash
# Compile la présentation : pdflatex (deux passes) s'il est installé, sinon tectonic via pixi.
# Copie ensuite le PDF dans docs/presentations/.
set -euo pipefail
cd "$(dirname "$0")"
NAME=rapport_unet_sam2
if command -v pdflatex >/dev/null && kpsewhich beamer.cls >/dev/null; then
  for _ in 1 2; do pdflatex -interaction=nonstopmode -halt-on-error "$NAME.tex" >/dev/null; done
  rm -f "$NAME".{aux,log,nav,out,snm,toc,vrb}
else
  # Sans TeX système : tectonic (XeTeX, paquets téléchargés à la demande) dans un env. pixi jetable
  PIXI="$(command -v pixi || echo "$HOME/.pixi/bin/pixi")"
  "$PIXI" exec -s tectonic tectonic -X compile "$NAME.tex"
fi
cp "$NAME.pdf" ../presentations/rapport_unet_sam2_FUNERIA.pdf
echo "OK : $(pwd)/$NAME.pdf (copié dans docs/presentations/)"
