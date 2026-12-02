# IE643 poster

- `poster.html` is the source. It is a single A1 page (594 × 841 mm) laid out like the reference poster.
- `poster.pdf` is the printable output.
- `make_figures.py` regenerates `assets/`. It produces the logos, the workflow chart, the analysis and comparison plots, the qualitative grid from the Stage-2 report zip, and the GitHub QR code.
- `poster.tex` is a text-only LaTeX version (no equations, novelty-focused) with dashed boxes where each image goes. Build it with `pdflatex poster.tex`; `poster_latex_preview.pdf` shows the result.
- `figure1_intro.png` and `figure3_architecture.png` are hand-made figures.

## Rebuild

```bash
pip install matplotlib pillow numpy qrcode pymupdf
python poster/make_figures.py
cd poster && google-chrome --headless=new --no-sandbox --no-pdf-header-footer \
  --print-to-pdf=poster.pdf "file://$PWD/poster.html"
```

The poster uses the TeX Gyre Pagella font (`apt install fonts-texgyre`).

Text in red (`class="fill"`) is a placeholder. Replace it before printing: the team name, members, roll numbers, and the demo-video QR code.
