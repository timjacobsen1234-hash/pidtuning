# PID Tuning Simulator

Simulator zum Einstellen von PID-Reglern (Honeywell EqA–EqE) an PT1/PT2-Prozessen mit Totzeit,
inkl. IMC-Tuning, Kennzahlenvergleich vorher/nachher, Verbesserungsvorschlägen und
Identifikation des Prozessmodells aus Sprungtest-Daten (CSV).

## Variante 1: `pid_tuning.html` (empfohlen)

Eine einzelne Datei – **Doppelklick genügt**, sie öffnet sich im Browser (Chrome, Edge, Firefox).

- keine Installation, kein Python, kein Internet nötig
- Datei einfach auf USB-Stick / per Mail mitnehmen
- Eingaben werden im Browser gespeichert; über *Exportieren/Importieren* lassen sie sich als Datei mitnehmen
- CSV-Daten verlassen den Rechner nicht

Download: auf GitHub die Datei `pid_tuning.html` öffnen → **Download raw file**.

## Variante 2: Streamlit-App (`app.py`)

```bash
pip install -r requirements.txt   # Python 3.11 oder 3.12
streamlit run app.py
```
