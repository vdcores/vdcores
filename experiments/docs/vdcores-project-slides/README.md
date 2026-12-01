# VDCores and CPU/GPU feedback — slides

13 slides: component map, experiment overview, then a task/comparison slide and a results slide for each of the four experiments. Next steps and evidence locations close the deck. Attention has only a conventional baseline.

## Read and edit

- `vdcores-project-overview.pdf`: compiled slideshow.
- `main.tex`: Beamer entry point, containing the complete shortened deck.
- `figures/`: vector plots included by the LaTeX source.
- `data/`: verbatim copies of the three reviewed raw result JSON files.
- `make_figures.py`: regenerates plots from those raw samples.

Open this folder in the built-in LaTeX editor, or compile twice in this folder:

```bash
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

A normal TeX installation with Beamer, Latin Modern, PGF/TikZ and booktabs is
sufficient. Figures are already included; regenerating them is optional and uses
Python with Matplotlib and NumPy: `python3 make_figures.py`.

## Original evidence locations

Within the VDCores repository, see:

- `experiments/results/cpu_gpu_chain/2026-11-01T204345Z-gh200/`
- `experiments/results/bridge_components/2026-11-01T204515Z-gh200/`
- `experiments/results/vdcores_feedback/2026-11-01T205000Z-gh200/`
- `experiments/docs/GH200_RESULTS_REVIEW.md`
- `experiments/docs/GH200_RUN_PLAN.md`

Result directories contain source archives, hashes, build logs and reproduction
instructions. The embedded JSON copies retain the recorded environment and source
hashes. The slides report a standalone bridge benefit and a conventional attention
baseline; they do not claim a custom-counter attention speedup.

## Present with private notes

Open `presenter.html` in a desktop browser and click **Open audience window**.
Share only the window titled **VDCores — Audience** in your meeting application.
Keep the presenter window on your computer for notes and navigation. Sharing the
entire screen also exposes your notes. Use Previous/Next or arrow keys to move.
The file includes all 13 slide images and works offline. Allow its popup if asked.
`speaker-notes.md` contains the same roughly 7–9 minute spoken script.
