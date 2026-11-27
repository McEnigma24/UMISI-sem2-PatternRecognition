# Classic vs hybryda

**Test:** 830 obrazów, **2159** świateł GT, IoU ≥ 0,5. Ten sam kolor (Classic); różni się tylko lokalizacja.

**Główne zestawienie (slajd):** [`../wykresy/porownanie_tabela.png`](../wykresy/porownanie_tabela.png)

**Accuracy na zbiorze** = poprawny TP **i** poprawny kolor / wszystkie GT (nie „tylko na TP”).

- Classic: **203/2159** (9.4%)
- Hybryda: **570/2159** (26.4%)
- Fine-tuned: **716/2159** (33.2%)

**Slajd e2e:** [`../wykresy/porownanie_e2e_slajd.png`](../wykresy/porownanie_e2e_slajd.png)
**FPS (3 modele):** [`../wykresy/fps_inferencja_3modele.png`](../wykresy/fps_inferencja_3modele.png)

Oracle Classic na ramce GT (bez detektora): **56.1%** (obu)

CSV: `porownanie_lab_a_vs_hybryda.csv`, `accuracy_na_zbiorze_per_kolor.csv`, `porownanie_e2e_fps.csv`.

Wykresy: `python presentations/hybrid/generate_wykresy.py` → `../wykresy/`.
