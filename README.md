# Proiect-CV-1 — Calculator automat de scor pentru Ingenious

Concepte și Aplicații în Vederea Artificială, Tema 1 (2026-2027).

Pentru fiecare imagine `g_XX.jpg` a tablei de joc, programul scrie `g_XX.txt` cu
pozițiile și culorile celor două segmente nou plasate și scorul mutării. Pentru
fiecare joc, scrie `g_mapare_table_scor.txt` cu imaginea corespunzătoare din cele
200 de table de scor candidate.

## 1. Librării necesare

| Librărie | Versiune folosită |
|---|---|
| Python | 3.14.0 |
| opencv-python | 5.0.0.93 |
| numpy | 2.5.5 |

Restul modulelor (`argparse`, `json`, `pathlib`, `re`, `sys`, `traceback`) fac parte
din biblioteca standard Python.

Instalare într-un mediu nou, din directorul proiectului:

```
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

## 2. Structura directoarelor

Codul se află în `src/`. Datele primite (care nu sunt incluse în arhivă) trebuie puse
**lângă `src/`**, cu aceeași structură ca în arhiva cu materiale:

```
Proiect-CV-1/
  requirements.txt
  src/
    main.py            # PUNCTUL DE INTRARE: rulează toate task-urile
    get_board.py       # pas 1: detectare tablă + îndreptare (warp) la 1024x1024
    calibrate_grid.py  # pas 2: centrele celor 85 de celule pe tabla îndreptată
    detect_moves.py    # pas 3: celulele nou ocupate (diferență față de mutarea anterioară)
    classify_color.py  # pas 4: culoarea fiecărui segment (R G O B Y P)
    score.py           # pas 5: scorul mutării (reguli Ingenious, grilă hexagonală)
    score_board.py     # pas 6: potrivirea cu imaginea tablei de scor
  antrenare/table-joc/             # necesar: din el se învață culorile
  imagini_auxiliare/tabla_joc_1.jpg  # necesar: tabla goală de referință
  testare/table-joc/               # imaginile de test (1_01.jpg ... 5_20.jpg)
  testare/table-scor/              # cele 200 de table de scor candidate
```

Directorul `output/` **nu** este inclus în arhivă. La fiecare rulare, `main.py` îl
regenerează automat din `imagini_auxiliare/` și `antrenare/table-joc/`:

```
output/
  grid_map.json               # centrele celulelor
  color_ref.json              # centroizii de culoare (învățați pe antrenare)
  calib_debug/empty_warp.png  # tabla goală îndreptată (referință pentru mutarea 1)
  solutie/                    # REZULTATELE
```

Nu trebuie rulat niciun alt script înainte. Căile din cod sunt calculate față de
locația fișierelor `.py`, deci programul poate fi rulat din orice director.

## 3. Rularea codului (toate task-urile)

Toate cele patru task-uri se rulează **cu o singură comandă**, fără argumente:

```
python src/main.py
```

(sau butonul *Run* din IDE pe `src/main.py`).

La rulare, programul:

1. generează fișierele auxiliare din `output/`;
2. citește imaginile din `testare/table-joc/` dacă directorul există și conține
   imagini, altfel din `evaluare/fake_test/table-joc/`. Tablele de scor sunt citite
   din directorul `table-scor/` de lângă (`testare/table-scor/`, respectiv
   `evaluare/fake_test/table-scor/`);
3. scrie rezultatele în `output/solutie/`.

Unde se găsește rezultatul fiecărui task:

| Task | Fișiere în `output/solutie/` | Conținut |
|---|---|---|
| 1. poziția pieselor adăugate | `g_XX.txt` (100 fișiere), liniile 1–2 | `<poziție> <culoare>` pentru fiecare segment |
| 2. culoarea pieselor | `g_XX.txt`, liniile 1–2 | litera culorii: `R G O B Y P` |
| 3. scorul mutării | `g_XX.txt`, linia 3 | ex. `2G 4B`; `-` dacă mutarea nu aduce puncte |
| 4. tabla de scor | `g_mapare_table_scor.txt` (5 fișiere) | `g_XX.jpg <tab> NNNN.jpg` pe fiecare linie |

Dacă `testare/table-scor/` lipsește, task-urile 1–3 rulează normal. Se afișează
doar un avertisment, iar fișierele de mapare nu se mai scriu.

Dacă apare o eroare la o imagine, programul scrie pentru ea un rezultat implicit și
continuă cu următoarea, deci se generează întotdeauna toate cele 100 de fișiere.

Durată orientativă: ~20 s pentru generarea fișierelor auxiliare, plus ~30 s pentru 5
jocuri (din care ~15–20 s pentru citirea celor 200 de table de scor).

### Verificare cu scriptul oficial

Rezultatele din `output/solutie/` se verifică cu
`evaluare/cod_evaluare/evalueaza_solutie.py`, după ce în el se setează
`predictions_path_root` la `output/solutie/` și `gt_path_root` la directorul cu
adnotările corecte.

Rezultate obținute: 100% pe toate componentele, atât pe antrenare (100/100 mutări,
100/100 table de scor), cât și pe `fake_test` (1.60/1.60 cu `evalueaza_solutie.py`).

## 4. Script de verificare (opțional, NU este necesar la rulare)

Acuratețea clasificării culorilor pe antrenare se poate verifica separat. Scriptul
folosește fișierele generate de `main.py`, deci se rulează după cel puțin o rulare a
lui `main.py`:

```
python src/classify_color.py           # acuratețea culorilor pe antrenare
python src/classify_color.py --loo     # validare leave-one-game-out
```
