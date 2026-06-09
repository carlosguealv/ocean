# Meow Test

A small local web app for collecting two-part personality data:

1. **Part one** — IPIP-50 Big-Five Markers (Goldberg, 1992; IPIP, public domain), shown verbatim with the original 5-point response scale.
2. **Part two (DPO section)** — 100 forced-choice A/B scenario items, 20 from each domain in `ocean_dpo_items.csv`. This is the section used for DPO training; the IPIP-50 above is the separate OCEAN questionnaire.

## Run it

```bash
npm install
npm run dev
```

The app opens at <http://localhost:5173>. Each `npm run dev` starts the cycle from scratch (name → IPIP-50 → DPO-100 → thank-you screen with confetti, `cat.jpg`, and IPIP-50 scores).

## How responses are saved

When the volunteer hits **submit** at the end of part two, the app POSTs all 150 answers to `/api/save` (a small middleware inside `vite.config.js`) and a CSV is written to:

```
responses/<name>.csv
```

New responses (to the 100-question DPO section) land in `responses/`. Earlier runs that used the older 15-item subset are archived in `old_dpo_responses/`.

If a file with that name already exists, the next save becomes `<name>-1.csv`, `<name>-2.csv`, and so on, so collisions can never overwrite earlier data. Names are sanitized (non-alphanumerics → `_`) before being used as filenames.

Each saved CSV has 4 columns and exactly 150 rows:

```
section,item_id,question,answer
ipip,IPIP_01,"Am the life of the party.","Moderately Accurate"
...
ocean,O01,"A friend invites you to a small gallery showing...","Head to the gallery and see what the work is about."
...
```

## Project layout

```
ocean/
├── cat.jpg                      shown on the thank-you screen
├── ocean_dpo_items.csv          source of the 100 DPO scenario items (single source of truth)
├── package.json
├── vite.config.js               dev server + /api/save + /cat.jpg middleware
├── index.html
├── responses/                   live folder — new 100-question responses land here
├── old_dpo_responses/           archived responses from earlier 15-item-subset runs
├── dist/                        production build output (npm run build)
├── src/                         the data-collection web app
│   ├── main.jsx
│   ├── App.jsx                  stage machine: welcome → ipip → ocean → done
│   ├── styles.css               minimal black/white/grey
│   ├── data/
│   │   ├── ipip.js              50 IPIP statements + 5-point scale
│   │   └── ocean.js             100 DPO scenario items (auto-generated from the CSV)
│   └── components/
│       ├── Welcome.jsx
│       ├── IpipTest.jsx
│       ├── OceanTest.jsx
│       └── ThankYou.jsx
├── experiment/                  Python research side: DPO training, OLMo evals,
│                                persona-alignment analysis, plots (see scale_to_100.py)
├── experiment_artifacts/        outputs from experiment runs (reports, figures, logs)
└── main/                        trained adapters + agent answer dumps from the experiments
```

The `src/` web app and the `experiment/` Python code are two halves of the same
project: the app collects human responses, and `experiment/` uses them to train
and evaluate DPO models. This README covers the data-collection app; the
research scripts in `experiment/` are documented in their own files.

## Notes for analysis

- The CSV stores the **picked answer text** (not the numeric score). For IPIP, you can recover the 1–5 score from the label using the order in `IPIP_OPTIONS`. For the DPO items, you can join `item_id` against `ocean_dpo_items.csv` to recover the trait, A/B direction, and rationale.
- Each row in `responses/<name>.csv` is one of the 150 data points the volunteer produced (50 IPIP + 100 DPO).
- To change the DPO item bank, edit `ocean_dpo_items.csv` and rerun `python experiment/scale_to_100.py`'s generators (it regenerates `src/data/ocean.js` and `experiment/data_ocean.py` from the CSV).
