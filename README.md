# Proiect-CV-1 — Calculator automat de scor pentru Ingenious

Concepte și Aplicații în Vederea Artificială, Tema 1 (2026-2027).

Pentru fiecare imagine `g_XX.jpg` a tablei de joc, programul scrie `g_XX.txt` cu
pozițiile și culorile celor două segmente nou plasate și scorul mutării, iar pentru
fiecare joc `g_mapare_table_scor.txt` cu imaginea corespunzătoare din cele 200 de
table de scor candidate.

## 1. Librării necesare

| Librărie | Versiune folosită |
|---|---|
| Python | 3.14.0 |
| opencv-python | 5.0.0.93 |
| numpy | 2.5.5 |

Restul modulelor (`json`, `argparse`, `pathlib`, `re`, `sys`, `traceback`) fac parte
din biblioteca standard Python.

Instalare (într-un mediu nou):

```
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install opencv-python==5.0.0.93 numpy==2.5.5
```

## 2. Structura proiectului

```
src/
  main.py            # PUNCTUL DE INTRARE: rulează toate task-urile
  get_board.py       # pas 1: detectare tablă + îndreptare (warp) la 1024x1024
  calibrate_grid.py  # pas 2: centrele celor 85 de celule pe tabla îndreptată
  detect_moves.py    # pas 3: celulele nou ocupate (diferență față de mutarea anterioară)
  classify_color.py  # pas 4: culoarea fiecărui segment (R G O B Y P)
  score.py           # pas 5: scorul mutării (reguli Ingenious, grilă hexagonală)
  score_board.py     # pas 6: potrivirea cu imaginea tablei de scor
output/
  grid_map.json               # centrele celulelor
  color_ref.json              # centroizii de culoare (învățați pe antrenare)
  calib_debug/empty_warp.png  # tabla goală îndreptată (referință pt mutarea 1)
```

Cele trei fișiere din `output/` sunt incluse în arhivă. **Dacă lipsesc, `main.py` le
generează automat** la pornire (din `imagini_auxiliare/tabla_joc_1.jpg` și din
`antrenare/table-joc`), deci nu trebuie rulat niciun alt script înainte. Căile din cod
sunt calculate față de locația fișierelor `.py`, deci programul poate fi rulat din
orice director.

## 3. Rulare pe datele de testare (toate task-urile)

Datele de test trebuie să aibă aceeași structură ca `antrenare/`:

```
testare/
  table-joc/    # 1_01.jpg ... 5_20.jpg
  table-scor/   # cele 200 de imagini candidate ale tablelor de scor
```

**Cel mai simplu:** se rulează direct `src/main.py` (butonul *Run* din IDE sau
`python src/main.py`), fără argumente. Programul:

1. generează fișierele auxiliare din `output/` dacă lipsesc;
2. rulează pe `testare/table-joc` dacă directorul există și conține imagini, altfel
   pe `evaluare/fake_test/table-joc`;
3. scrie rezultatele în `output/solutie/`;
4. pentru `fake_test` și `antrenare` compară automat cu adevărul și afișează acuratețea.

Cu argumente explicite (au prioritate față de valorile implicite):

```
python src/main.py --input testare/table-joc --output rezultate/<Grupa_Nume_Prenume>
```

- `--input`  – directorul cu imaginile tablei de joc (`g_XX.jpg`);
  implicit `testare/table-joc`, altfel `evaluare/fake_test/table-joc`;
- `--output` – directorul în care se scriu rezultatele (se creează automat);
  implicit `output/solutie`;
- `--scores` – (opțional) directorul cu tablele de scor; implicit `<input>/../table-scor`;
- `--gt`     – (opțional) directorul cu adevărul, pentru evaluare; detectat automat
  pentru `fake_test` și `antrenare`.

Rulează toate task-urile odată și scrie în `--output`:

| Task | Fișiere | Conținut |
|---|---|---|
| poziții + culori + scor mutare | `g_XX.txt` (100 fișiere) | 2 linii `<poziție> <culoare>`, apoi scorul (ex. `2G 4B`; `-` dacă mutarea nu aduce puncte) |
| tabla de scor | `g_mapare_table_scor.txt` (5 fișiere) | `g_XX.jpg <tab> NNNN.jpg` pe fiecare linie |

Durată orientativă: ~30 s pentru 5 jocuri (din care ~15-20 s citirea celor 200 de
table de scor, restul câteva secunde pe joc).
Prima rulare fără fișierele auxiliare durează în plus ~20 s pentru generarea lor.

### Verificare pe datele publice

Opțiunea `--gt` compară rezultatele cu un director de adevăr și afișează acuratețea
(pentru aceste două seturi adevărul e găsit automat, deci `--gt` poate lipsi):

```
python src/main.py --input evaluare/fake_test/table-joc --output output/fake_pred --gt evaluare/fisiere_solutie/fake-test-ground-truth
python src/main.py --input antrenare/table-joc --output output/train_pred --gt antrenare/table-joc
```

Rezultate obținute: 100% pe toate componentele, atât pe antrenare (100/100 mutări,
100/100 table de scor), cât și pe `fake_test` (1.60/1.60 cu `evalueaza_solutie.py`).

## 4. Regenerarea manuală a fișierelor auxiliare (opțional, NU e necesară)

`main.py` le regenerează singur dacă lipsesc (e suficient să fie șterse). Scripturile
de mai jos fac același lucru pas cu pas și afișează în plus imagini/statistici de
verificare (necesită `antrenare/` și `imagini_auxiliare/`):

```
cd src
python get_board.py          # îndreaptă imaginile de antrenare -> output/boards/
python calibrate_grid.py     # -> output/grid_map.json, output/calib_debug/empty_warp.png
python classify_color.py     # -> output/color_ref.json (+ acuratețe pe antrenare; --loo = leave-one-game-out)
```

Scripturi de verificare pe pași individuali:

```
python src/detect_moves.py   # detectarea celulelor noi pe antrenare
python src/score.py          # calculul scorului pe adnotările de antrenare + fake_test
python src/score_board.py    # citirea/potrivirea tablelor de scor pe antrenare + fake_test
```
