# Sollwertdateien für `rtt-field`

Die Dateien `*.result.json` stammen aus Fieldtracing (`reference/field/`), Stand
[`26be0ed`](https://github.com/PhotonPower/Fieldtracing/tree/26be0ed60d6793cfa1ce468b9af60f3c4eabe51c/reference/field),
übernommen mit #464 (ADR 0059, Punkt 9). Sie sind nicht von Hand zu ändern; neue Stände kommen
mit dem Fieldtracing-Commit, der sie erzeugt hat.

Hülle und Kodierung wie das Ergebnisformat (ADR 0023): `{"format": "raytatouille-result",
"schema_version": "0.1.x", "type": "FieldReference", "data": {…}}`. Felder von `data`: `case`
(Dateistamm), `description`, `source` (Test und Gleichung in Fieldtracing), `parameters`,
`inputs`, `expected` (Ergebnis desselben Algorithmus) mit `tolerance`, `reference` (unabhängiger
Wert) mit `reference_tolerance`; die Beschreibung der Fälle steht in Fieldtracing
`reference/README.md`.

Die C++-Tests lesen sie mit `libs/rtt-field/tests/field_reference.hpp`. Bis Fieldtracing seinen
Raytatouille-Pin auf 1.1.0 gesetzt und neu gerechnet hat, gilt der Stand oben (#284).
