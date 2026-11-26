# Lab04 AI — segmentacja BDD100K

Workflow jak w Computational-Linguistics/lab03: `./shell.sh`, `tb`, `jnb`, `./start.sh`.

## Pierwszy raz

1. Edytuj [`_config_/config.env`](_config_/config.env) (porty Jupyter/TensorBoard).
2. `docker compose --env-file _config_/config.env build`
3. `./scripts/drun sync`
4. `./scripts/drun verify` — CUDA w kontenerze (powinny być widoczne 2 GPU)

## Dane

- Obrazy/etykiety: `../data` (mount RO w kontenerze jako `/workspace/data/raw`).
- Maski: `data_derived/masks/{train,val,test}/*.png`, etykiety YOLO: `data_derived/yolo/<split>/labels/`.
- `main.py` sam generuje brakujące maski w liczbie wynikającej z aktywnych presetów.
  Ręcznie: `python src/data/prepare.py [--split val] [--limit N]` (`--limit` = obrazów na split).

## Trening

Jeden kod dla smoke i FULL — różni się flagą **`SMOKE_TEST`** w [`src/finetune_presets.py`](src/finetune_presets.py) (ta sama flaga steruje `training_presets.py`):

- `SMOKE_TEST = True` → wpisy `{**FT_X, **_SEG_SMOKE}` (dry run, ≤ 15 min, `run_group=None`)
- `SMOKE_TEST = False` → wpisy FULL z `run_group="full_run"` (opcjonalnie; bez grupy ścieżki jak wcześniej)

Zapis wag:

- bez grupy: `saved_models/finetuned/<arch>/<run>/` lub `saved_models/pretrained/from_scratch/<arch>/<run>/`
- z grupą: `saved_models/<phase>/groups/<grupa>/<arch>/<run>/` + pusty plik `_FINISHED_` po udanym treningu

Ewaluacja:

- sesja: `model_evaluations/<run>___main___<data>/{finetuned,from_scratch}/`
- grupa: `model_evaluations/groups/<grupa>/<kind>/<arch>/` (+ `_FINISHED_` i `eval_source.json`)

Przy `run_group` kolejka pomija modele z `_FINISHED_` (log: `PROGRESS LOG - [i/n] SKIPPED: ...`). W każdym runie: `mem_log.csv` (RAM/GPU).

```bash
./normal_process_start.sh       # smoke / agent / pierwszy plan (Docker, GPU)
./background_process_start.sh   # FULL w tle (tylko użytkownik)
```