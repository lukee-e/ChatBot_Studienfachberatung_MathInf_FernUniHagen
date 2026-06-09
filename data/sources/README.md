# Quelldokumente

Die öffentlichen Web-Daten (`faq_web.json`, `web_general.json`) sind bereits
enthalten. Die PDF-Quelldokumente der FernUniversität sind aus urheberrechtlichen
Gründen **nicht** Teil dieses Repositories und müssen hier ergänzt werden.
Anschließend wird der Index gebaut mit:

```bash
python -m scripts.ingest_data
```

## Benötigte PDF-Dateien

Die Ingestion erkennt Dokumenttypen automatisch. Erwartet werden PDFs der
folgenden Kategorien (öffentlich auf den Seiten der FernUniversität in Hagen,
Fakultät für Mathematik und Informatik, abrufbar):

- **Modulhandbücher** der Informatik-Studiengänge (z. B. `modulhandbuch*.pdf`)
- **Prüfungsordnungen** (z. B. `pordnung*.pdf`)
- **Prüfungsinformationen / Überblicksdokumente** (z. B. `pruef_info*.pdf`, `ueberblick*.pdf`)

## Hinweis

Die konkreten Dateinamen sind nicht entscheidend – die Prozessoren in
`src/services/ingestion.py` klassifizieren anhand des Inhalts. Sobald PDFs der
oben genannten Kategorien hier liegen, kann `ingest_data` einen passenden Index
bauen.
