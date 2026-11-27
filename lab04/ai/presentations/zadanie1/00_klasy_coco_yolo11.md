# YOLO11 (COCO) — 80 klas detekcji

Domyślne wagi z Ultralytics (np. `yolo11m.pt`, `yolo11m-seg.pt`) są wytrenowane na **MS COCO**. Model zwraca indeks klasy **0–79** i nazwę tekstową.

## Wszystkie klasy (numer → nazwa)

| id | klasa | id | klasa | id | klasa | id | klasa |
|---:|---|---:|---|---:|---|---:|---|
| 0 | person | 20 | elephant | 40 | wine glass | 60 | dining table |
| 1 | bicycle | 21 | bear | 41 | cup | 61 | toilet |
| 2 | car | 22 | zebra | 42 | fork | 62 | tv |
| 3 | motorcycle | 23 | giraffe | 43 | knife | 63 | laptop |
| 4 | airplane | 24 | backpack | 44 | spoon | 64 | mouse |
| 5 | bus | 25 | umbrella | 45 | bowl | 65 | remote |
| 6 | train | 26 | handbag | 46 | banana | 66 | keyboard |
| 7 | truck | 27 | tie | 47 | apple | 67 | cell phone |
| 8 | boat | 28 | suitcase | 48 | sandwich | 68 | microwave |
| **9** | **traffic light** | 29 | frisbee | 49 | orange | 69 | oven |
| 10 | fire hydrant | 30 | skis | 50 | broccoli | 70 | toaster |
| **11** | **stop sign** | 31 | snowboard | 51 | carrot | 71 | sink |
| 12 | parking meter | 32 | sports ball | 52 | hot dog | 72 | refrigerator |
| 13 | bench | 33 | kite | 53 | pizza | 73 | book |
| 14 | bird | 34 | baseball bat | 54 | donut | 74 | clock |
| 15 | cat | 35 | baseball glove | 55 | cake | 75 | vase |
| 16 | dog | 36 | skateboard | 56 | chair | 76 | scissors |
| 17 | horse | 37 | surfboard | 57 | couch | 77 | teddy bear |
| 18 | sheep | 38 | tennis racket | 58 | potted plant | 78 | hair drier |
| 19 | cow | 39 | bottle | 59 | bed | 79 | toothbrush |

## Klasy istotne dla Lab B (zadanie 1)

| COCO id | Nazwa | Rola w BDD100K |
|--------:|-------|----------------|
| **9** | traffic light | Odpowiednik obiektów `traffic light` w etykietach (sygnalizatory). |
| **11** | stop sign | Tylko **znaki STOP** — w BDD jest ~3000 obiektów `traffic sign` (wiele typów tablic); COCO nie ma „speed limit”, „yield” itd. |

**Czego COCO nie ma:** pojedynczych typów tablic drogowych z BDD, stanu koloru światła, osobnych klas dla obudowy i lampy (wersja **seg** i tak zwraca jedną klasę `traffic light` na poziomie detekcji).

Wersja `-seg`: te same 80 klas w headzie detekcji + maski instancji; dla prezentacji „goły” YOLO często pokazuje się jako `yolo11m.pt` (same boxy) albo `-seg` z narysowanymi maskami — logika klas jest ta sama.

Plik tekstowy: [`coco80_names.txt`](coco80_names.txt) (generowany skryptem razem z wizualizacjami).