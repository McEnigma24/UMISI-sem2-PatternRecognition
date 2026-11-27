# Wstęp: jak działa YOLO (You Only Look Once)

Krótki szkic pod prezentację — bez fine-tuningu, model „z pudełka” na COCO.

## Idea

- **Jedna sieć, jeden przebieg** po obrazie: w przeciwieństwie do klasycznego pipeline (propozycje regionów → osobna klasyfikacja), YOLO od razu przewiduje **ramki (bounding box)** i **klasę** dla każdego miejsca w siatce wyjściowej.
- Nazwa **„You Only Look Once”**: obraz jest widziany przez sieć jeden raz (w praktyce wieloskalowo, ale bez zewnętrznego generatora propozycji jak w starszym R-CNN).

## Architektura (YOLO11, uproszczenie)

```mermaid
flowchart LR
    IMG[Obraz RGB] --> PRE[Resize / letterbox]
    PRE --> BACK[CNN backbone]
    BACK --> NECK[Neck FPN / agregacja skal]
    NECK --> HEAD[Head detekcji]
    HEAD --> OUT[Boxy + conf + klasa]
```

1. **Backbone** (np. CSP-style w YOLO11): wyciąga mapy cech o różnych rozdzielczościach.
2. **Neck**: łączy skale, żeby wykrywać małe i duże obiekty.
3. **Head**: dla każdej komórki siatki przewiduje kilka **anchor-free** predykcji: offset ramki, **objectness/confidence**, rozkład nad **80 klasami COCO**.
4. **NMS** (non-maximum suppression): usuwa zduplikowane ramki dla tego samego obiektu.

Wariant **`-seg`**: obok gałęzi detekcji jest gałąź **masek** (prototypy + współczynniki per instancja) — na slajdach można pokazać box **albo** maskę; klasy detekcji są jak w tabeli COCO.

## Co dostajemy na wyjściu

Dla każdej detekcji:

- prostokąt `(x1, y1, x2, y2)` w pikselach obrazu wejściowego,
- **confidence** (pewność, że coś jest obiektem),
- **class id** 0–79 i nazwa (np. `traffic light`).

Parametry inferencji (nie trenujemy nic):

- **`conf`** — odcina słabe detekcje (prezentacja: często 0.25; do małych świateł można zejść do 0.1).
- **`imgsz`** — dłuższy bok po skalowaniu (letterbox); większe `imgsz` często pomaga **małym** sygnalizatorom kosztem czasu.
- **`classes=[9, 11]`** — filtr: rysujemy tylko wybrane klasy COCO.

## Dlaczego „goły” YOLO na BDD ma ograniczenia (zagadka na zadanie 1)

- COCO uczy się **jednej** klasy `traffic light` i **jednej** `stop sign`, a BDD ma bogatsze etykiety znaków.
- Model dobrze znajduje **typowe** światła i **STOP**, ale nie zastępuje pełnego atlasu tablic ani koloru lampy — stąd w Lab B najpierw pokazujemy to, co widać „z pudełka”, potem ewentualny fine-tuning / hybryda.

## Co jest w folderze `outputs/`

Generowane skryptem `generate_task1_figures.py`:

| Podfolder | Zawartość |
|---------|-----------|
| `pelny_obraz_wszystkie_klasy` | Wszystkie detekcje COCO (conf domyślny), pełna rozdzielczość |
| `tylko_traffic_light` | Klasa 9 |
| `tylko_stop_sign` | Klasa 11 |
| `traffic_light_i_stop` | Obie klasy na jednym zdjęciu |
| `oryginaly` | Kopie JPEG bez rysunku (do porównania) |

Wagi: `saved_models/pretrained/downloaded/ultralytics/yolo11m-seg.pt` (ten sam rodzina co w labie; można podmienić na `yolo11m.pt` bez masek).