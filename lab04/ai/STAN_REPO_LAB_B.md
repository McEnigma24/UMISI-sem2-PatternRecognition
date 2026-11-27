# Stan repo `lab04/ai` pod kątem Lab B (zadania 1 i 2)

Stan na 2026-11-26 (wieczór). Wszystkie liczby pochodzą z plików w repo (ścieżki podane przy każdej sekcji).

## TL;DR

- **Zadania 1–2 są domknięte raportowo** w [`notebooks/lab_b_yolo_hybrid.ipynb`](notebooks/lab_b_yolo_hybrid.ipynb) + [`notebooks/lab_b_pipeline.py`](notebooks/lab_b_pipeline.py) / [`notebooks/lab_b_helpers.py`](notebooks/lab_b_helpers.py): cache predykcji w `model_evaluations/lab_b/preds/`, recall wg koloru i wysokości ramki, galerie, STOP (conf 0,10/0,25/0,50), hybryda A/B/C, fps, porównanie modeli (`comparison_test.csv`, `f1_vs_fps.png`). Wyniki liczbowe: [`model_evaluations/lab_b/task1_2_summary.json`](model_evaluations/lab_b/task1_2_summary.json).
- **Nocny YOLO11m-seg FULL** przygotowany (etykiety `yolo_boxes`, `time_hours=4.75`, smoke OK). Uruchomienie: `cd lab04/ai && ./background_process_start.sh`. Wiersz YOLO-ft w porównaniu pojawi się po runie z `best.pt` (auto-wykrywanie w pipeline).
- **Grid `compare_grid_test.jpg`, który wygląda jak szum, pochodzi z SMOKE testu** (sesja `8204429541___main___2026-11-25_02-34`): każdy model trenował na **16 obrazach przez 1 epokę**, a ewaluacja szła na **8 obrazach**. To test, czy pipeline się nie wysypuje, a nie wytrenowane modele. Do tego renderer rysuje ramkę wokół każdej plamki o powierzchni co najmniej 6 px, zawsze z etykietą `1.00`, co wizualnie potęguje bałagan.
- **Jedyne sensownie wytrenowane modele segmentacji** to SegFormer-B2 (`8204858826`, 75 min, około 1,1 epoki, test mIoU_fg 0,313) i Mask2Former (`8204850579`, 75 min, około 0,36 epoki, tylko wyniki na val). Wagi UNet++ i YOLO11m-seg pochodzą wyłącznie ze smoke testów i są bezużyteczne.
- Te modele segmentacji **nie są wymagane** w zadaniach 1–2. Mogą posłużyć jako dodatkowe porównanie w notebooku, bo test z lab A (830 obrazów) jest w całości podzbiorem testu 100k i nie trafił do treningu (zweryfikowane, szczegóły w sekcji 4).

---

## 1. Co wymaga polecenie (Lab B, `Lab_B_YOLO_Hybrydowe.pdf`)

| Nr | Treść | Status |
|---|---|---|
| 1 | Gotowy YOLO z COCO: jakie sygnalizatory i znaki STOP wykrywa; dlaczego model COCO nie wykrywa wszystkich znaków | **Zrobione** (2026-11-26) |
| 2 | Hybryda: kolor w ROI z YOLO ustalany metodą klasyczną (np. HSV) | **Zrobione** (B poprawiony, C jako LR, heatmapy, fps) |
| 3 | Fine-tuning YOLO na 5 klasach (tylko z GPU) | pomijamy |
| 4–5 | Porównanie z lab A, fps, P/R/F1, przykłady błędów, wnioski | pomijamy jako osobne zadania, ale część tych elementów i tak wchodzi do raportu z zadań 1–2 |

Zasady z polecenia: ten sam test co w lab A, próg IoU ≥ 0,5, parametry dobierane tylko na train/val. Notebook ich przestrzega.

---

## 2. Notebook `notebooks/lab_b_yolo_hybrid.ipynb`: co jest i jakie wyniki daje

Wyniki zapisane w [`model_evaluations/lab_b/`](model_evaluations/lab_b/) (`task1_2_summary.json`, `val_conf_sweep.csv`, `test_tl_detection.csv`, `hybrid_A_results.csv`, `hybrid_B_results.csv`).

### 2.1 Dane

Podział odtworzony 1:1 z `classic_ours/forth_task/traffic_lights.ipynb`: **train 2976 / val 454 / test 830** (obrazy 10k + etykiety 100k). W teście jest 2159 świateł: green 739, red 372, unknown 1021, yellow 27.

### 2.2 Zadanie 1: YOLO11m-seg (COCO), klasa 9 `traffic light` i 11 `stop sign`

Rozmiar wejścia (`imgsz`) wybrany na val (próg conf 0,05):

| imgsz | P | R | F1 |
|---|---|---|---|
| 640 | 0,426 | 0,343 | 0,380 |
| **1280** | 0,407 | 0,509 | **0,452** |

Próg conf wybrany na val: **0,10** (F1 = 0,480).

**Test (830 obrazów), detekcja świateł jako jednej klasy:**

| Metoda | TP | FP | FN | Precision | Recall | F1 | fps |
|---|---|---|---|---|---|---|---|
| Lab A, klasyczny detektor kolegi | 288 | 2728 | 1871 | 0,095 | 0,133 | 0,111 | nie mierzono |
| **YOLO11m-seg COCO** | 963 | 901 | 1196 | **0,517** | **0,446** | **0,479** | około 21 (batch 1, z dekodowaniem JPEG) |

Recall w podziale na kolor GT (policzony z macierzy pomyłek):

| Kolor GT | YOLO (hybryda) | Lab A |
|---|---|---|
| green | 377/739 = 51% | 192/739 = 26% |
| red | 196/372 = 53% | 49/372 = 13% |
| yellow | 14/27 = 52% | 5/27 = 19% |
| unknown | 376/1021 = 37% | 42/1021 = 4% |

**Znaki STOP a wszystkie znaki BDD (`traffic sign`):**

| split | detekcje STOP | % detekcji trafiających w jakiś znak GT (IoU ≥ 0,5) | recall względem wszystkich znaków |
|---|---|---|---|
| val | 24 | 83% | 1,1% (z 1763) |
| test | 62 | 79% | 1,6% (z 3027) |

Wniosek, który już jest w notebooku: COCO ma tylko `stop sign` i `traffic light`, a BDD `traffic sign` obejmuje wszystkie tablice. Detekcje STOP są zwykle trafne, ale pokrywają ułamek procenta znaków.

### 2.3 Zadanie 2: hybryda YOLO + kolor HSV

- **A**: dokładny port `light_color` kolegi (zakresy HSV lamp; wygrywa kolor z największym udziałem pikseli, a poniżej 2% wynik to `unknown`).
- **B**: te same zakresy HSV plus tylko jasne piksele (V ≥ próg) plus położenie lampy w pionie. Grid dobierany na val; wynik: `min_fraction=0.01, v_min=180, pos_w=0.35`.

| Trafność koloru | A | B | Lab A (kolega) |
|---|---|---|---|
| Na ramkach GT testu (tzw. oracle, sam klasyfikator koloru) | 56,1% | 57,9% | brak |
| Na światłach poprawnie zlokalizowanych (TP) | 59,2% (z 963) | 61,6% (z 963) | 70,5% (z 288) |
| TP tylko świecące (red/yellow/green) | 72,4% (425/587) | 77,5% (455/587) | 80,1% (197/246) |
| TP `unknown` | 38,6% | 36,7% | 14,3% |

Macierz pomyłek A (wiersze to prawda, kolumny predykcja; kolejność red / yellow / green / unknown):

```
red      117   53   10   16
yellow     0   13    1    0
green      5   54  295   23
unknown    5  169   57  145
```

**Dlaczego hybryda ma niższą ogólną trafność koloru niż lab A (59–62% wobec 70,5%), choć detekcja jest 4× lepsza?** Te dwie liczby liczone są na innych populacjach świateł:
- detektor klasyczny generuje kandydatów **z tych samych masek HSV**, którymi potem ustala kolor, więc jego TP to prawie wyłącznie świecące lampy, które maska już „widzi" (tylko 15% jego TP to `unknown`);
- YOLO znajduje też światła zgaszone, boczne i tylne (39% jego TP to `unknown`), a metoda HSV z natury radzi sobie z nimi słabo.

Główny błąd to **`unknown` mylone z `yellow`** (169 przypadków): żółte pasmo HSV łapie ciepłe światło, obudowy w słońcu i latarnie.

### 2.4 Problemy w notebooku (do poprawy)

1. **Wariant B, martwy parametr `min_fraction`.** B porównuje `scores[best] / total` z `min_fraction`, ale przy trzech kolorach ten stosunek jest zawsze ≥ 1/3, więc progi 0,01–0,10 nigdy nie działają. `unknown` pojawia się tylko wtedy, gdy w ramce nie ma ani jednego jasnego, kolorowego piksela. Do tego skala punktacji miesza „masę jasności" z „liczbą pikseli × pozycja", co jest dość arbitralne. Dlatego B poprawia kolory świecące (red i green), ale **nie umie** rozpoznać `unknown`.
2. **Brak analizy, jakie światła YOLO wykrywa**: recall wg rozmiaru ramki (małe, średnie, duże) i wg koloru. Polecenie mówi wprost „zobacz, jakie sygnalizatory…".
3. **Brak galerii STOP** (trafienia, FP) i przykładów FN dla świateł.
4. **Brak przykładów błędów koloru** (wycinki ROI z kolorem prawdziwym i przewidzianym).
5. **Brak fps hybrydy** (YOLO + kolor); mierzone jest tylko YOLO na 100 obrazach.
6. **STOP liczony z progiem conf świateł (0,10)**, a nie z własnym progiem dobranym na val.
7. **Brak sekcji „Wnioski"** z liczbami i wyjaśnieniem różnicy 59% wobec 70,5% (sekcja 2.3).
8. Kosmetyka: `read_objects` wołane dwa razy na obraz; kernel uruchomiony z hosta (`.venv`), a nie z Dockera. Na wyniki nie wpływa.

---

## 3. Trening segmentacji w repo (`src/main.py`, presety, `model_evaluations/`)

To osobny pipeline (segmentacja 6 klas: tło, znak, obudowa, czerwone, żółte, zielone), uruchamiany przez `normal_process_start.sh` lub `background_process_start.sh`. **Do zadań 1–2 nie jest potrzebny.**

### 3.1 Które runy są prawdziwe, a które to smoke

| Sesja (`model_evaluations/…`) | Typ | Co zawiera | Wynik |
|---|---|---|---|
| `8204858847___main___2026-11-20_03-19` | **FULL (przerwany)** | SegFormer-B2 i Mask2Former (bez testu) | SegFormer test (20k obrazów): **mIoU 0,427, mIoU_fg 0,313**, det F1 0,346, 10,2 img/s. M2F val: mIoU_fg 0,249, det F1 0,374. Brak `summary.json`; log `nohup.out` urywa się w trakcie ewaluacji M2F; UNet++ i YOLO w ogóle się nie zaczęły |
| `8204429541___main___2026-11-25_02-34` | **SMOKE** | 4 modele, trening na 16 obrazach / 1 epoka, ewaluacja na 8 obrazach | mIoU_fg około 0 dla wszystkich, **stąd ten grid** |
| `8204859436`, `8204860318`, `8204866524` | SMOKE | jw. (`8204866524` ma też modele trenowane od zera) | około 0 |
| `8204860401`, `8204860567`, `8204862129` | SMOKE częściowe lub zepsute | 1–2 modele, jeden pusty `metrics_test.json` | — |
| `8204859504`, `…605`, `…783`, `…916`, `…955`, `8204860472`, `8204863929` | puste katalogi | przerwane starty z debugowania | — |

### 3.2 Wagi w `saved_models/finetuned/`

| Model | Run z sensownymi wagami | Ile trenował | Uwagi |
|---|---|---|---|
| SegFormer-B2 | `segformer_b2/8204858826___ft-b2___2026-11-20_03-19` (`segformer_b2_best_miou.pt`) | 75 min, 9640 kroków × batch 8, czyli około 1,1 epoki z 70k | **jedyny w pełni oceniony**; overlaye z testu wyglądają sensownie |
| Mask2Former Swin-T | `mask2former_swin_t/8204850579___ft-m2f___2026-11-20_05-37` (`…_best_miou.pt`) | 75 min, 4182 z 11666 kroków, czyli około 0,36 epoki | mocno niedotrenowany, wyniki tylko na val |
| UNet++ ConvNeXt-T | brak (tylko smoke) | 16 obrazów | wagi bezużyteczne |
| YOLO11m-seg (fine-tune) | brak (tylko smoke) | 16 obrazów, imgsz 640 | wagi bezużyteczne |

Pozostałe katalogi runów (około 25) to smoke testy albo puste starty, czyli śmieci z debugowania. Można je usunąć, ale to decyzja do podjęcia, nie konieczność.

### 3.3 Dlaczego `compare_grid_test.jpg` wygląda tak źle

1. **To smoke test** (16 obrazów treningowych, 4 kroki optymalizatora). SegFormer produkuje szum, Mask2Former zalewa obraz jedną klasą (zielone), a UNet++ i YOLO nie wykrywają prawie nic. To zachowanie oczekiwane, a nie błąd treningu.
2. **Renderer**: maska semantyczna jest zamieniana na ramki przez spójne składowe (`src/models/segformer.py`, `_instances_from_sem`): każda plamka ≥ 6 px dostaje ramkę z twardo wpisanym `score=1.0` (`src/render/visualize.py`). Przy zaszumionej masce daje to setki ramek „swiatlo_zolte 1.00" jedna na drugiej.
3. Dla porównania overlaye z pełnego runu SegFormera (`model_evaluations/8204858847___main___2026-11-20_03-19/finetuned/segformer_b2/test/*_overlay.png`) pokazują pojedyncze, sensowne ramki znaków.

### 3.4 Pułapki w pipeline segmentacji (na przyszłość, nie blokują zadań 1–2)

- W `src/finetune_presets.py` jest ustawione `SMOKE_TEST = False` z `run_group="full_run"`, a katalog `groups/` nie istnieje. **Uruchomienie `normal_process_start.sh` w tym stanie odpali pełny trening wszystkich 4 modeli** (po około 75 min każdy plus ewaluacja na 30k obrazów).
- Budżet `time_budget_min=75` przy 70k obrazów wystarcza na około 1 epokę SegFormera i około 1/3 epoki Mask2Formera (`epochs=25` jest w praktyce martwe).
- Trening idzie na wycinkach 1024×576, a inferencja na pełnej klatce 1280×720.
- Metryka `det_*` w tym pipeline to dopasowanie **masek** per klasa (6 klas), a nie ramek z połączonymi kolorami świateł. **Nie jest porównywalna** z P/R/F1 z lab A i z notebooka.
- Ewaluacja segmentacji obejmuje 20k obrazów testu 100k, a nie 830 z lab A.
- **Pełny run SegFormera przez cały czas był w rozgrzewce LR.** `warmup_cosine_scheduler` (`src/lit/optim.py`) liczy rozgrzewkę jako 5% z `steps_per_epoch × epochs` = 8750 × 25 × 0,05 ≈ 10,9 tys. kroków, a run zrobił 9640. Współczynnik uczenia rósł liniowo do około 88% szczytu i ani razu nie zaczął maleć. Ten sam problem dotyczy Mask2Formera. Wniosek: przy budżecie czasu `epochs` trzeba ustawiać na tyle, ile realnie się zmieści.
- **Brak ciepłego startu.** Każdy trening buduje model od wag pobranych (Cityscapes lub COCO). `SEG_RESUME` i `resolve_resume_from_env_or_arg` (`src/_utils_/run_paths/paths.py`) są zdefiniowane, ale nic ich nie używa. Dotrenowanie SegFormera wymagałoby nowego, jawnego klucza presetu z wagami startowymi.
- **YOLO ignoruje `time_budget_min`.** Ten limit działa tylko w Lightning; ultralytics kończy po `epochs` (25 epok przy 70k obrazów i imgsz 1024 to kilka dni). Ultralytics ma parametr `time` (godziny; po pierwszej epoce przelicza epoki i harmonogram LR pod budżet), ale `src/models/yolo11_seg.py` celowo go nie przekazuje.
- **Etykiety YOLO (stary katalog `yolo/`):** ~11% strat przy poligonach z maski — naprawione w `data_derived/yolo_boxes/` (prostokąty BDD per obiekt; test lab A: 2159/2159 obudów, 3027/3027 znaków).

---

## 4. Czy modele z repo można uczciwie porównać na teście z lab A?

Sprawdzone skryptem na `../data`:
- wszystkie 830 obrazów testu lab A ma etykiety w `labels/100k/test` i obrazy w `images/100k/test`;
- **0** z nich jest w maskach `train` (70k) lub `val` (10k) pipeline'u segmentacji; wszystkie 830 są w maskach `test`.

Czyli SegFormer i Mask2Former **nie widziały** tych obrazów w treningu i można je ocenić na tych samych 830 obrazach tą samą metryką co YOLO i lab A. Wystarczy zamienić maskę z klas 2–5 na ramki świateł, a kolor brać z klasy lampy w ramce. Wczytywanie jest gotowe: `infer.load_run_model(run_dir)` i `infer.predict_image(adapter, model, bgr)`.

---

## 5. Wyniki po domknięciu (2026-11-26)

Źródło: `model_evaluations/lab_b/task1_2_summary.json`, `comparison_test.csv`.

| Metryka | Wartość |
|---|---|
| YOLO11m-seg COCO test F1 | 0,479 (conf 0,10, imgsz 1280) |
| Hybryda kolor B na TP | 62,7% (A: 59,2%; C: 45,7%) |
| FPS YOLO / YOLO+B | 19,4 / 17,7 img/s |
| STOP recall (wszystkie znaki, test, conf 0,10) | 1,6% |
| SegFormer-B2 / Mask2Former F1 | 0,363 / 0,389 |
| YOLO11x COCO F1 | 0,528 |

### Nocny run (6 h): YOLO11m-seg FULL

- Etykiety: `data_derived/yolo_boxes/` ✓  
- `time_hours=4.75`, `close_mosaic=1`, batch 4 (2×GPU), smoke ✓  
- **Start:** `cd lab04/ai && ./background_process_start.sh`  
- Rano: ponownie `lab_b_pipeline.py` / notebook — dojdzie wiersz **YOLO11m-seg FT** (cache predykcji, reszta bez zmian).
