# Changelog

Format nach [Keep a Changelog](https://keepachangelog.com/de/1.1.0/); Versionen nach SemVer.
Neue Einträge stehen bis zum nächsten Release als Fragmente in [`changelog.d/`](changelog.d/README.md)
(`python tools/changelog.py preview` zeigt den vollständigen Abschnitt [Unreleased]).

## [Unreleased]

## [1.1.0] – Nichtsequenzielles Raytracing (M9 Stufe 1), Gleichheitsbedingungen und Faltspiegel

### Hinzugefügt
- Exakte Gleichheitsbedingungen in der Optimierung: Ein Operand mit `"constraint": "equal"`
  (Schema 0.13.0) wird vom Löser exakt eingehalten statt als Strafgewicht minimiert, z. B.
  „EFL = 100 mm“ neben minimalem Spot: gedämpfter KKT-Schritt mit linearisierter Bedingung und
  Rückprojektion jedes Versuchs auf die Bedingungsfläche (ADR 0056; C++
  `LmOptions::constraint_tolerances` im Löser `levenberg_marquardt`). Auch im
  `compensator_merit` der Toleranzierung. Python `model.ConstraintKind`, `op.constraint`,
  `OptimizeOptions(constraint_tolerance=...)`, `OperandValue.constraint` (Ergebnisformat 0.1.25);
  neue Diagnosen `merit.constraint_weight`, `optim.constraint_infeasible`,
  `optim.constraint_violated`, `optim.constraints_dependent`, `optim.constraints_too_many`. Neues
  Beispiel `tests/reference/m5/singlet_constraint.rtt.json` (#196).
- Zielungsart der Optimierung als Lauf-Option: `OptimizeOptions::aiming` (Python
  `optimize(aiming=...)`, `MeritFunction(aiming=...)`, CLI `rtt optimize --aiming`), ebenso für
  die Kriterien und Kompensatoren der Toleranzierung (`TrialOptions::aiming`,
  `sensitivity`/`monte_carlo(aiming=...)`); Standard real wie bisher (ADR 0030, Nachtrag #291)
  (#291).
- Ebene Faltspiegel im paraxialen Modell und in den Analysen: Ein ebener Faltspiegel wird
  ausgefaltet, sodass erste Ordnung, Seidel, die paraxiale Zielung, Spot, die Referenzkugel für
  OPD, PSF und MTF, Felder als paraxiale Bildhöhe, Farblängsfehler, Verzeichnung,
  Bildfeldwölbung, `prescription` und Optimierung auch hinter Faltspiegeln wie beim ungefalteten
  Gegenstück rechnen; `FirstOrder` hat dafür `folds` und `image_space`. Der ZMX-Import warnt für
  solche Systeme nicht mehr mit `zmx.paraxial_unavailable` (ADR 0054 mit Nachtrag PR B1) (#357).
- Python: `FirstOrder.folds` und `FirstOrder.image_space` (`UnfoldedFrame` mit `to_global` und
  `to_unfolded`) für Pfade mit ebenen Faltspiegeln; Ergebnisformat 0.1.24 mit beiden Feldern in
  `FirstOrder` (ADR 0054, ADR 0023) (#357).
- Gekippte Objektebene bei endlichem Objekt: `object.slope = [sx, sy]` (zwei Params) legt die
  Objektebene auf z = z_obj + sx·x + sy·y; Objekthöhen und Feldwinkel liegen auf ihr, Zielung und
  Strahlanalysen folgen. Der ZMX-Import liest `TILTSURF` an Fläche 0, der Export schreibt es
  zurück. Schema 0.12.0, neue Diagnosen `object.slope_infinite` und
  `fields.image_height_tilted_object` (ADR 0055) (#358).
- `rtt::paraxial::paraxial_working_f_number`: die paraxiale Arbeits-F-Zahl allein, auch bei gekippter
  Objektebene, für den Operanden `image_fnumber` (ADR 0055) (#358).
- ZMX-Import mehrerer Konfigurationen (`MNUM` > 1): `THIC`, `CRVT`, `CONN`, `PRAM` und `APER` werden
  Zeilen der Parametertabelle mit den Konfigurationen `C1` … `Cn`; das System jeder Konfiguration
  ist bitgleich zum Import der Einzeldatei. Neuer Fehlercode `zmx.config_unsupported`
  (ADR 0044, Nachtrag #361) (#361).
- Neue Phasenschicht `chirped_grating` (Schema 0.15.0, ADR 0058): ein gechirptes Gitter, dessen
  Liniendichte quer zu den Rillen ein Polynom G(u) = Σ G_k (u/R)^k ist, z. B. für gedruckte
  Spektrometergitter. Die Koeffizienten sind Params und damit optimierbar; mit nur G_0 ist die
  Schicht bitgleich zu `linear_grating`. Python: `rt.model.ChirpedGrating` (#363).
- ZMX-Import der Flächentypen `SZERNSAG` (Zernike Standard Sag → `zernike_sag`), `FZERNSAG`
  (Zernike Fringe Sag → `zernike_fringe_sag`) und `XPOLYNOM` (Extended Polynomial →
  `xy_polynomial`), je auf ihrer Basis aus Konik bzw. gerader Asphäre. Neue Warnung
  `zmx.zernike_extrapolate` für Extrapolate = 0 mit einem Halbdurchmesser über dem
  Normierungsradius (ADR 0044, Nachtrag #430) (#430).
- ZMX-Export von genau einem Flächenterm: `zernike_sag` als `SZERNSAG`, `zernike_fringe_sag`
  als `FZERNSAG` (auf Ebene, Konik oder gerader Asphäre bis A16) und `xy_polynomial` als
  `XPOLYNOM` (auf Ebene oder Konik); Import, Export und Import geben das System bitgleich zurück
  (ADR 0045, Nachtrag #430) (#430).
- ZMX-Export eines Zernike-Terms auf einer ungeraden Asphäre mit c = 0 und nur geraden Termen
  A4 bis A16, wie sie der Import aus `SZERNSAG` oder `FZERNSAG` mit `CURV 0` macht
  (ADR 0045, Nachtrag #436) (#436).
- ZMX-Import mehrerer Konfigurationen: Dezentrierung und Kippung eines `COORDBRK` dürfen sich je
  Konfiguration ändern (etwa ein Scanspiegel), `PPAR`-Pickups werden je Konfiguration aufgelöst
  (ADR 0044, Nachtrag #440) (#440).
- `rtt-math`: zählerbasierter Zufallsgenerator Philox-4×32-10 und `uniform53` in
  `rtt/math/philox.hpp`, umgezogen aus `rtt-tolerance` (dort unter denselben Namen weiter
  verfügbar, Ziehungen bitgleich); `rtt-trace`: `intersect_surface(ray, surface, t_min)` für den
  nächsten Treffer hinter `t_min` (ADR 0057, Vorbereitung des nichtsequenziellen Raytracings,
  #450).
- Neue Bibliothek `rtt-nonseq` (ADR 0057, PR 2 von M9): Szene des nichtsequenziellen Tracers
  aus einem `CompiledSystem`. Linsen und Platten werden zu geschlossenen Körpern mit Medien je
  Seite und erzeugtem Mantel (Stufe und Ringschulter bei ungleichen Kreisradien, Bohrung bei
  Innenradius); Prismen müssen konvex sein; Spiegel, dünne Elemente, Blenden (mit absorbierendem
  Schirm) und Detektoren sind dünne Flächen. Hüllquader und BVH (SAH mit 12 Eimern) liefern den
  nächsten Treffer. Neue Diagnosecodes `nonseq.aperture_missing`, `nonseq.plate_not_convex`,
  `nonseq.rim_unsupported` und `nonseq.segment_thickness` (Erzeuger `nonseq`) (#450).
- `rtt-nonseq` (ADR 0057, PR 3 von M9): Trace-Kern `rtt::nonseq::trace` für Startstrahlen
  durch die Szene. An jedem Treffer teilt sich der Strahl nach ADR 0057, Punkt 4 (Brechung und
  Reflexion, Beugungsordnungen, o- und e-Strahl, Strahlteiler), wahlweise per Monte Carlo
  (Philox mit Seed) oder vollem Splitting mit Abbruch nach Tiefe und relativer Leistung.
  Leistungsbilanz je Quelle und Wellenlänge (Detektoren, an Flächen und im Volumen absorbiert,
  entkommen, abgeschnitten, nicht modelliert); Blöcke zu 4096 Startstrahlen machen das
  Ergebnis unabhängig von der Thread-Zahl (#450).
- `rtt-nonseq` (ADR 0057, PR 4 von M9): Quellen `rtt::nonseq::Source` (Punkt im Kegel,
  kollimiert, Lambert; Kreis oder Rechteck; zufällig mit Seed oder auf einem Raster), die ihre
  Leistung nach den Wellenlängengewichten teilen. Detektoren für die Bestrahlungsstärke
  (W/mm², ebene Detector-Fläche mit Rechteckapertur, neue Codes `nonseq.detector_aperture` und
  `nonseq.detector_shape`) und die polare Intensität entkommener Strahlen (W/sr). Strahlpfad-Report
  je Quelle mit Pfaden nach Endpunkt und Leistung; auf Wunsch jeder Treffer auf einem Detektor (#450).
- Dateiformat 0.14.0 mit dem Abschnitt `nonsequential` (ADR 0057, Punkt 9). Er beschreibt
  Quellen (Punkt, kollimiert, Lambert; Zufall oder Raster; Pose relativ zu einem Knoten),
  Detektoren (Bestrahlungsstärke auf einer Detektorfläche, polare Intensität), Körper mit
  absorbierendem Mantel, Blendenschirme und die Vorgaben des Splittings. `validate` prüft den
  Abschnitt (Codes `nonsequential.*`), die Migration 0.13 → 0.14 ändert nur die Version.
  `rtt::nonseq::trace(system, section)` rechnet direkt aus dem Modell. Referenzsysteme der
  Abnahmefälle liegen unter `tests/reference/m9/` (#450).
- Nichtsequenzielles Raytracing aus Python und auf der Kommandozeile (ADR 0057):
  `rt.nonseq.trace(system, …)` rechnet den Abschnitt `nonsequential` und liefert `NonseqResult`
  mit den Detektorfeldern als NumPy-Arrays samt Zellgrenzen, der Leistungsbilanz als Arrays, der
  Flächentabelle der Szene und dem Strahlpfad-Report. `rtt nonseq <datei>` schreibt dasselbe
  Ergebnis als JSON; das Ergebnisformat 0.1.26 bekommt dafür den Typ `NonseqResult` (#450).
- Nichtsequenzielles Raytracing, Abschluss von Stufe 1 (ADR 0057): Plots `rt.plot.irradiance`
  und `rt.plot.intensity` für die Detektorfelder, ein Handbuchkapitel mit Beispiel, ein Rezept in
  der Befehlsreferenz für Sprachmodelle und der Abnahmetest der Fälle 1–7 über die
  Referenzsysteme `tests/reference/m9/` (#450).

### Geändert
- ZMX-Import: `zmx.multi_config` meldet nicht mehr jede Datei mit mehreren Konfigurationen
  (die jetzt gelesen werden), sondern einen Konfigurationsblock, der sich nicht lesen lässt;
  `zmx.config_mismatch` und `zmx.asphere_r2` decken zusätzlich die Fälle mehrerer Konfigurationen
  bzw. der Zernike-Flächen ab. Das ist die bisher einzige Umdeutung eines Codes seit 1.0, als Ausnahme für
  Fehler des ZMX-Imports (ADR 0022, Nachtrag 1.1.0) (#361).
- Optimierung: Die Schrittweite der zentralen Differenzen skaliert bei Variablen ohne Grenze mit
  ihrem Startwert (h = ε_f^(1/3)·max(|θ|, |θ₀|)), statt mindestens 1e−3 in ihrer Einheit zu sein.
  Damit werden kleine Variablen wie Krümmungen genauer: An `m5/singlet_solve` liegt C1 1,3e−10/mm
  statt 4,7e−7/mm neben dem Optimum, mit 12 statt 15 Iterationen. Variablen mit Startwert 0 oder
  mit Grenzen rechnen wie bisher. Neue Warnung `optim.variable_stalled`, wenn eine Variable mit
  winzigem Startwert stehen bleibt (ADR 0030, Nachtrag #448) (#448).

### Behoben
- ZMX-Import mehrerer Konfigurationen: Ein Pickup, dessen Quelle sich je Konfiguration ändert,
  wurde still mit dem Wert der aktiven Konfiguration übernommen; jetzt wird ein `PPAR` je
  Konfiguration aufgelöst und alles andere mit `zmx.config_unsupported` abgewiesen
  (ADR 0044, Nachtrag #440) (#440).

### Entfernt
- Release: Das Ziel TestPyPI in `release.yml` entfällt; Releases gehen direkt auf PyPI (#437).

## [1.0.0] – Freiformflächen, CLI komplett und Handbuch (M8)

### Hinzugefügt
- Zernike-Flächenterme werden jetzt gerechnet (ADR 0051): `zernike_sag` nach Noll (orthonormal
  wie die Fit-Analyse) und neu `zernike_fringe_sag` im Fringe-Satz (ohne Normierung, 37 Terme,
  Schema 0.11). Eine Fläche mit Termen wird ein Stapel aus Basis und Termen (`geom::Stacked`);
  Schnitt, Layout, Scheitelentwicklung und Paraxialrechnung kennen ihn. Nicht
  rotationssymmetrische Terme machen die Fläche paraxial unzugänglich; Analysen laufen dann mit
  dem Bezug eines Nennsystems. Neuer Code `shape.zernike_terms_invalid`; `shape.zernike_unsupported`
  wird nicht mehr erzeugt. Die Zernike-Polynome liegen jetzt in `rtt/math/zernike.hpp`. Python:
  `ZernikeFringeSag`, `SurfaceLayout.terms` (Ergebnisformat 0.1.23) (#316).
- XY-Polynom als additiver Flächenterm `xy_polynomial` (ADR 0051, Punkt 4, Schema 0.11):
  z = Σ c_k (x/R)^i (y/R)^j ohne konstanten Term, bis Grad 20 (230 Koeffizienten), in der
  Reihenfolge des „Extended Polynomial“ von OpticStudio. Neue Codes `shape.xy_terms_invalid`,
  `shape.xy_radius_invalid` und `shape.xy_without_coefficients`; Python `XyPolynomial`; Beispiel
  `tests/reference/m8/xy_mirror.rtt.json` (#316).
- Tabellierte Pfeilhöhe als additiver Flächenterm `grid_sag` (ADR 0051, Punkt 5, Schema 0.11):
  nx × ny Werte mit Abstand und Versatz, bikubisch nach Hermite interpoliert; Ableitungen
  optional, sonst finite Differenzen zweiter Ordnung. Außerhalb des Gitters verfehlen Strahlen
  die Fläche; paraxial gibt es kein Modell, Analysen laufen mit dem Bezug eines Nennsystems.
  Neue Codes `shape.grid_size_invalid`, `shape.grid_spacing_invalid`, `shape.grid_values_invalid`,
  `shape.grid_aperture_outside` und `shape.grid_vertex_outside`; Python `GridSag`; Beispiel
  `tests/reference/m8/grid_sag_mirror.rtt.json` (#316).
- Zernike-Flächenfehler als Toleranzart `zernike` (ADR 0051, Punkt 7, Schema 0.11): ein Item an
  einer Fläche mit Apertur und dem Noll-Index `term` hängt im Versuch einen Noll-Term an, normiert
  auf den Halbdurchmesser der Apertur; alle Zernike-Items einer Fläche bilden einen Term. Der
  Versuch geht über `compile::Perturbation`, das Modell bleibt unverändert. Python
  `ToleranceKind.ZERNIKE` und `ToleranceItem.term` (#316).
- Schreiber des Ergebnisformats in C++ (ADR 0052, Punkt 1): `rtt::io::to_result_json` (Ziel
  `rtt::io_results`) schreibt `RayBatch`, `RayPaths`, `TraceStats`, `FirstOrder`, `Seidel`,
  `SpotDiagram`, `OpdMap`, `ZernikeFit`, `Mtf`, `Psf` und `OptimResult` Byte für Byte wie
  `to_json` in Python, als Grundlage der Kommandozeile `rtt trace`, `analyze` und `optimize`.
  Die Enum-Namen des Formats stehen für Bindung und Schreiber in `rtt/io/result_names.hpp` (#319).
- Kommandozeile: `rtt trace` (Strahlen einer Pupillenabtastung, `RayBatch` oder mit `--paths`
  `RayPaths`) und `rtt analyze first-order|seidel|spot|opd|zernike|psf|mtf` (ADR 0052). Die
  Ausgabe ist das JSON-Ergebnisformat, Byte für Byte wie `to_json` in Python, oder CSV für
  `trace`, `spot` und `mtf`; Optionen und Vorgaben wie in der Python-API, `--help` je Befehl,
  Exit-Codes 0, 1 und 2, `--reference` bei `spot` und `opd` (#319).
- Kommandozeile: `rtt optimize` (das optimierte System kanonisch nach `-o` oder stdout,
  `--result` mit dem `OptimResult`), Abbruch mit Strg-C für `trace`, `analyze` und `optimize`
  (keine Ausgabedatei, Exit 130; bei `optimize` `--result` mit `CANCELLED`) und `--progress`
  (ADR 0052) (#319).
- Aperturformen `regular_polygon` (Seitenzahl, Umkreisradius als Param, Drehung; z. B. ein
  Sechseck) und `polygon` (beliebiges einfaches Polygon, auch konkav) auf Flächen (Schema 0.11,
  ADR 0050). Trace, Layout, Bestrahlungsstärke, Maßreport (`ApertureKind.REGULAR_POLYGON`,
  `POLYGON`), Validierung (fünf neue Codes `surface_aperture.*`) und Python
  (`RegularPolygonAperture`, `PolygonAperture`, `SurfaceLayout.aperture_vertices`,
  Ergebnisformat 0.1.21) kennen sie; ZMX- und CSV-Export lehnen sie mit
  `export.aperture_unsupported` ab (#320).
- Obskurationen an Flächen (Schema 0.11, ADR 0050, Punkt 3): Liste `obscurations` mit Kreis,
  Rechteck und Ellipse, Versatz `decenter_x`/`decenter_y` und Drehung `rotation_deg`, Maße als
  Param; auch ohne Apertur, z. B. eine Spinne vor einem Fenster. Ein Strahl darin endet
  `Vignetted`. Eine zentrierte Kreis-Obskuration an der Blende wirkt genau wie `inner_radius`
  (Ringzellen, ε, `stop.clips_beam`). Virtuelle Strahlen in zwei Stufen:
  `trace::ObscurationTest` mit `RayBatch::set_obscuration_test()`; Referenzstrahlen ignorieren
  alle Obskurationen, die Zellen am Innenrand der Pupillenfunktion nur die zentrierten Kreise.
  Fünf neue Codes `surface_obscuration.*`. ZMX-Import und -Export von `OBSC`, `SQOB`, `ELOB` mit
  `OBDC`. Python: `CircularObscuration`, `RectangularObscuration`, `EllipticalObscuration`,
  `Surface.obscurations`, `SurfaceLayout.obscurations` (Ergebnisformat 0.1.22) (#320).
- `rtt-io`: Linsenkataloge als eigene JSON-Dateien (`raytatouille-lenses` 0.1.0) mit Schema und
  strengem Parser `rtt::io::load_lens_catalog` (ADR 0053) (#321).
- Python: Konstruktionshelfer `rt.design.singlet`, `doublet` (verkittet) und `triplet` geben ein
  vollständiges System zurück; `rt.design.load_lens_catalog` und `from_catalog` machen aus
  Linsenkatalogen Systeme; neu `rt.DesignError`, `rt.LensCatalogError` und `rt.SCHEMA_VERSION`
  (ADR 0053) (#321).
- Benutzerhandbuch für die Python-API (Deutsch, LaTeX) unter `docs/handbuch/`, auf Stand 0.10.0:
  Installation von PyPI, Dateiformat bis Schema 0.10, neue Kapitel zu Flächentypen und anamorphen
  Systemen und zur Toleranzierung, Bestrahlungsstärke, Zwischenstand der Optimierung, Pickle,
  JSON-Schemas, ZMX über die CLI; Referenz, Klassen und Diagnosecodes aus 0.10.0 erzeugt. Alle
  24 Beispiele laufen gegen das Wheel von PyPI; `tools/handbuch_beispiele.py` prüft das. Das PDF
  hängt am GitHub-Release (#322).
- Benchmark: Variante des Cooke-Tripletts mit Zernike-Freiformflächen in `rtt_bench`; relative
  Prüfung in der CI gegen 0.9.0 auf demselben Runner (`tools/bench_compare.py`, Fehler über 25 %
  langsamer); Ziel für v1.0 mit Referenzmaschine und Messung im Versions-PR (#323).
- Abnahmetest M8 `test_m8_acceptance.cpp` (Tag `[m8]`): Axicon, Q-bfs, ungerade Asphäre, Q-con,
  Zylinder und Bikonik, Zernike- und XY-Spiegel, Grid-Sag gegen die analytische Fläche, Sechseck
  und Obskurationen, je mit analytischem Sollwert, dazu der Determinismus bei 1, 4 und allen
  Threads; Bitvergleich Python ↔ C++ für die Freiformflächen aus S3 und die Aperturen aus F1
  (`test_bitwise_m8.py`) (#324).
- `rtt-py`: kompakte Befehlsreferenz für Sprachmodelle und Agenten im Paket
  (`raytatouille/llm_reference.md`, auf Englisch): Ablauf, Konventionen, Dateiformat, lauffähige
  Rezepte und ein erzeugter Index aller öffentlichen Funktionen; `rt.llm_reference()` gibt sie
  zurück, `help(raytatouille)` verweist darauf. `tools/llm_reference.py --write` erzeugt den
  Index, `test_llm_reference.py` prüft Rezepte und Index (#408).

### Geändert
- Aperturmaße sind Params (Schema 0.11.0, ADR 0050): `radius`, `inner_radius`, `half_width_x/_y`
  und `semi_axis_x/_y` nehmen eine Zahl, `{"value", "variable", "min", "max"}` oder
  `{"param": "NAME"}`. Damit lässt sich z. B. der Blendenradius bei `stop_size` optimieren (#281).
  Aperturmaße und Zeilen der Parametertabelle, an die eines gebunden ist, sind keine Toleranz- und
  keine Kompensatorziele. Dateien bis 0.10 lesen sich unverändert. **Inkompatibel:** In Python und
  C++ sind diese Felder `Param` statt `float`/`double` (Wert über `.value`), und die
  Bearbeitungsform schreibt sie als Objekte; ein Patch auf den Wert geht an
  `…/aperture/radius/value` (#320).
- CI: Der Job „Python 3.13 ci-macos-python“ führt die 24 Beispiele des Benutzerhandbuchs gegen
  das gebaute Paket aus und vergleicht ihre Ausgaben mit den abgedruckten
  (`tools/handbuch_beispiele.py`; #322).
- Benutzerhandbuch auf Stand 1.0.0 mit 25 Beispielen: Abschnitt „Freiformterme“ (paraxiale
  Behandlung, Beispiel `ex25_freiform.py`), `rt.design`, die CLI-Befehle `trace`, `analyze` und
  `optimize`, Schema 0.11, Zusage zur Stabilität nach SemVer ab 1.0 (#324).
- Python: `rt.analysis.through_focus` steht in `__all__` und gehört damit zur öffentlichen API
  (#324).

### Behoben
- `libs/rtt-py/tests/requirements.txt` lässt sich unter Python 3.11 installieren: NumPy ist
  dort auf 2.4.6 gepinnt, weil numpy 2.5 Python ≥ 3.12 verlangt (#406).

## [0.10.0] – Flächentypen, ZMX-Austausch, macOS und PyPI

### Hinzugefügt
- `rtt-compile`: `CompiledSystem::stop_surface()` und `compile::stop_event(system, path)` bestimmen die Blende an einer Stelle; alle Nutzer (Zielung, Pupillen, parabasale Operanden, Verlustzählung, Berichte) lesen nur noch diese (ADR 0039, Punkt 3; #53).
- Dateiformat 0.8: optionales Feld `aperture.stop` (`{"surface": "<id>"}`, ADR 0039). Die Apertur
  dieser Fläche einer Linse, eines Spiegels, einer Platte oder eines dünnen Elements ist die
  Systemblende, z. B. die Fassung von L2.S1 beim Cooke-Triplett; ihr Ereignis behält seine Art.
  Die Austrittspupille ist das Bild der Blende durch die Fläche selbst und alle folgenden; bei der
  Toleranzierung folgt die Blende der gestörten Fläche. `validate` meldet `stop.surface_unknown`
  und `stop.surface_kind`; `stop.multiple` gilt auch für ein `stop`-Element zusammen mit
  `aperture.stop`. Python: `SystemAperture.stop` (`SurfaceReference`). Referenzsystem
  `tests/reference/m2/cooke_triplet_surface_stop.rtt.json` (#53).
- `rtt-analysis`, Python: Radien der eingeschlossenen Energie relativ zu `radius_max` (`relative_radii`, in Python `relative=True` oder eine Anzahl k), damit die Kurve über den ganzen erlaubten Bereich nur einen Lauf braucht (#267).
- Dateiformat 0.8.0: optionales Feld `object.reference` (ADR 0038). Mit
  `{"surface": "<id>"}` liegt ein endliches Objekt `distance` vor dem nominalen Scheitel dieser
  Fläche statt vor dem globalen Ursprung; bei der Optimierung folgt es der Fläche, bei der
  Toleranzierung bleibt es am nominalen Ort. `validate` meldet
  `object.reference_surface_unknown` und `object.reference_at_infinity`; Migration von 0.7
  ändert nur die Version. `CompiledSystem::object_z()` (auch in Python `object_z`) ist die eine
  Stelle für die Lage des Objekts; Python liest `ObjectSpace.reference` (`SurfaceReference`).
  Referenzsystem `tests/reference/r3/object_reference.rtt.json` (#288).
- `object_na` real gelesen: `aperture.reading: "real"` (Schema 0.8) zielt die Strahlen auf den
  Kegel mit n_ref sin U = NA des realen Randstrahls vom axialen Objektpunkt bei der
  Referenzwellenlänge; die paraxialen Größen bleiben bei u = NA / n. Neu sind
  `rtt::trace::paraxial_stop_radius()`, `rtt::trace::ApertureError` (Python `rt.ApertureError`
  mit `.code`) für `aperture.na_unreachable`, der validate-Code `aperture.reading_not_na` und in
  Python `SystemAperture.reading` mit `ApertureReading` (ADR 0040; #296).
- `rtt-analysis`: `SpotDiagram::arrived` nennt je gestartetem Strahl, ob er die Bildfläche
  erreicht hat (nur C++, nicht im Ergebnisformat; ADR 0032, Nachtrag #299; #299).
- `rtt-bench`: misst zusätzlich das Cooke-Triplett mit geraden Asphären statt Kugeln, damit der
  Newton-Schnitt im Benchmark vorkommt; jedes Ergebnis nennt sein System (`system`) und die
  angekommenen Strahlen (`arrived`) (#313).
- `rtt-geom`, `rtt-model`, `rtt-io`, `rtt-compile`: Basisformen `odd_asphere` (`curvature`,
  `conic`, `coefficients` A1, A2, …; die Basis als Krümmung, c = 0 ist eine ebene Basis) und
  `axicon` (`angle_deg`) nach ADR 0043; Schema bleibt 0.9.0, in einer Datei vor 0.9 sind die
  neuen Typen ein Lesefehler. Das Axicon schneidet analytisch mit auslöschungsfreier
  Diskriminante; seine Spitze und eine ungerade Asphäre mit A1 ≠ 0 haben kein paraxiales Modell,
  mit A3 ≠ 0 gibt es die erste Ordnung, aber keine Seidel-Summen (#314).
- `rtt-diagnostics`: neue Codes `shape.curvature_invalid`, `shape.conic_without_curvature` und
  `shape.axicon_angle_invalid`; `shape.asphere_without_coefficients` gilt auch für die ungerade
  Asphäre (#314).
- `rtt-model`, `rtt-tolerance`: `curvature_relative` stört an der ungeraden Asphäre die Krümmung,
  C′ = C (1 + δ), und `conic` die Konik; eine Krümmung durch 0 bleibt ein gültiger Prüfling. Am
  Axicon gibt es nur `param` auf `angle_deg`; ein Prüfling, dessen Winkel das Vorzeichen wechselt
  oder 90° erreicht, ist ungültig (#314).
- `rtt-py`: Klassen `OddAsphere` und `Axicon` in `raytatouille.model`. `SurfaceLayout` bekommt
  `normalization_radius` und `axicon_angle_deg` und die Formen `odd_asphere` und `axicon`;
  Ergebnisformat 0.1.18, ältere Dateien lesen sich mit beiden Werten `None`. Beispiele unter
  `examples/rotational` (#314).
- `rtt-geom`, `rtt-model`, `rtt-io`, `rtt-compile`: Forbes-Asphären `qcon` und `qbfs`
  (`curvature`, `conic`, `normalization_radius`, `coefficients` a₀, a₁, …) nach ADR 0043; die
  Polynome werden nach Clenshaw summiert (Forbes 2010a und 2010b), Q-bfs mit Konik nach
  Forbes 2011, Gl. (2.4), und dem Gebiet φ > 0. Neue Codes `shape.normalization_radius_invalid`
  und `shape.normalization_radius_exceeded` (Apertur jenseits des Normierungsradius) (#314).
- `rtt-model`: Eine Grenze `curvature_relative` ≥ 1 ist an Flächen mit Krümmung
  (`odd_asphere`, `qcon`, `qbfs`) erlaubt, an Flächen mit Radius weiter `tolerances.limit_invalid`
  (#314).
- `rtt-py`: Klassen `QCon` und `QBfs`; `SurfaceLayout.normalization_radius` trägt ρ. Beispiele
  `qcon_singlet` und `qbfs_singlet` unter `examples/forbes` (#314).
- `rtt-geom`, `rtt-model`, `rtt-io`, `rtt-compile`: anamorphe Basisformen `biconic` (`radius_x`,
  `radius_y`, `conic_x`, `conic_y`), `toroid` (Profil `radius`, `conic`, `coefficients` und
  `radius_of_rotation`) und `cylinder` (Profil, flach in x) nach ADR 0042; Schema 0.9.0 mit
  Migration 0.8 → 0.9 (nur die Version), die neuen Typen in einer Datei vor 0.9 sind ein Lesefehler
  (#315).
- `rtt-geom`: optionales `in_domain(x, y)` (Concept `DomainShape`) für Formen, deren Gebiet kein
  Kreis ist; der Newton-Schnitt prüft damit Startpunkt und Iterierte, `max_radius()` ist die
  äußere Ausdehnung des Gebiets. `rtt-compile`: Die Profile des Layouts enden an der
  Gebietsgrenze, ohne NaN (#315).
- `rtt-model`: Toleranzklassen überspringen `curvature_relative` und `conic` an den anamorphen
  Typen mit dem neuen Grund `ClassSkip::ShapeType` (Python `SHAPE_TYPE`) (#315).
- `rtt-py`: Klassen `Biconic`, `Toroid` und `Cylinder` in `raytatouille.model`. `SurfaceLayout`
  bekommt `curvature_x` und `conic_constant_x` (x-Schnitt durch den Scheitel) und die Formen
  `biconic`, `toroid`, `cylinder`; Ergebnisformat 0.1.17, ältere Dateien lesen sich mit
  x-Schnitt gleich y-Schnitt. Beispiele unter `examples/anamorphic` (#315).
- `rtt-tolerance`: Die Vorzeichenprüfung der Radien (#293) erfasst auch `radius_x`, `radius_y` und
  `radius_of_rotation`; der Grund nennt das Feld (#315).
- `rtt-paraxial`: erste Ordnung je Schnitt für anamorphe Pfade (ADR 0042, Punkt 2): `Section`,
  `first_order_section`, `trace_ray_section` und `is_anamorphic`. Biconic, Toroid, Zylinder und die
  ideale Zylinderlinse gehen mit ihrer Krümmung bzw. Brechkraft im Schnitt x-z oder y-z ein, wenn
  ihre Hauptachsen auf x und y liegen; ein Schnitt ohne Brechkraft ist afokal. `first_order`,
  `trace_ray`, `prescription` und `seidel` lehnen anamorphe Pfade weiter ab (#315).
- `rtt-py`: `Section`, `RayAtEvent`, `first_order_section`, `trace_ray_section` und `is_anamorphic` in
  `raytatouille.paraxial` (#315).
- `rtt-trace`: Zielung je Schnitt für anamorphe Pfade (ADR 0042, Punkt 3): Eintrittspupille,
  Blendenziel und Startstrahl je Schnitt x-z und y-z, Feldwinkel bei endlichem Objekt und
  paraxiale Bildhöhen je Schnitt, Startebene mit beiden Eintrittspupillen, `AimReference` mit den
  Daten je Schnitt. Fehler für eine Eintrittspupille im Unendlichen in nur einem Schnitt,
  verschiedene Pupillenorientierung der Schnitte, bildseitige Blendenzahl, real gelesene
  `object_na` und paraxiale Bildhöhen mit afokalem Schnitt. Rotationssymmetrische Pfade zielen
  bitgleich wie bisher (#315).
- `rtt-optim`: Spot- und Strahloperanden und der Spot-Generator laufen auf anamorphen Pfaden,
  auch im Overlay der Toleranzierung; paraxiale Operanden, `opd_rms` und der
  Wellenfront-Generator melden dort `merit.operand_unsupported` (ADR 0042, Punkt 4; Nachtrag zu
  ADR 0030) (#315).
- `rtt-io`, `rtt` CLI: ZMX-Import des sequenziellen Teils nach ADR 0044, `rtt::io::import_zmx` und
  `load_zmx` (`rtt/io/zmx.hpp`) und `rtt import <datei.zmx> <ausgabe.rtt.json> --catalog <agf>...`.
  Abgebildet werden `STANDARD` und `EVENASPH` (bei c = 0 als `odd_asphere`), Linsen und
  Kittglieder, Spiegel (`ideal_mirror`), die Blende als Element oder auf einer Fläche, `CLAP` und
  `FLAP`, die Systemaperturen `ENPD`, `FNUM`, `OBNA` und `FLOA`, die Feldtypen Winkel,
  Objekthöhe und paraxiale Bildhöhe und die Einheiten MM, CM, IN und METER. Wellenlängen werden
  von Luft auf Vakuum umgerechnet, F/# und NA mit n_Luft; Gläser kommen über die `GCAT`-Kataloge.
  Merit-, Toleranz- und Konfigurationsblock werden übergangen, mehr als eine Konfiguration ist ein
  Fehler (#317).
- ZMX-Import, zweiter Teil (ADR 0044, Nachtrag PR C): Koordinatensprünge (`COORDBRK`) als Posen,
  gekippte Ebenen (`TILTSURF`, auch als gekippte Bildfläche), Faltspiegel und Spiegel außer Achse,
  die ideale Linse (`PARAXIAL`, in Luft) und Rechteck- und Ellipsenaperturen (`SQAP`, `ELAP`).
  Ein unbekanntes Schlüsselwort in einem Flächenblock ist jetzt ein Fehler. Gefaltete oder
  gekippte Systeme haben kein paraxiales Modell (#357) und geben eine Warnung (#317).
- `rtt-diagnostics`: 36 Codes `zmx.*` mit dem Erzeuger `zmx` (#317).
- `rtt-io`, `rtt` CLI: ZMX-Export eines koaxialen Systems nach ADR 0045, `rtt::io::export_zmx`
  und `save_zmx` (`rtt/io/zmx.hpp`) und `rtt export <system.rtt.json> <ausgabe.zmx> --catalog
  <agf>... [--path <name>] [--config <i>]`, die Umkehrung des Imports aus ADR 0044. Geschrieben
  wird ein Pfad einer Konfiguration: `STANDARD`, `EVENASPH` (auch für die `odd_asphere` mit c = 0),
  `PARAXIAL` für die ideale Linse, Spiegel auf der Achse mit negativen Dicken danach, gespiegelte
  Formen für Flächen mit der Achse −e_z, die Blende mit festem Halbdurchmesser, `CLAP`, `SQAP` und
  `ELAP`, Wellenlängen in Luft, F/# und NA relativ zu Luft, die `GCAT`-Kataloge in einer
  Reihenfolge, in der der Import jedes Glas in seinem Katalog findet, und Zahlen in der kürzesten
  bitgenauen Darstellung. Jede exportierte Datei liest der Import wieder (#318).
- `rtt-io`, `rtt` CLI: CSV-Flächentabelle nach ADR 0045, Punkt 7, in beide Richtungen:
  `rtt::io::write_surface_table` und `read_surface_table` (`rtt/io/surface_table.hpp`), `rtt export
  <system.rtt.json> <ausgabe.csv>` und `rtt import <tabelle.csv> <ausgabe.rtt.json> --base
  <system.rtt.json>`. Eine Zeile je Fläche des Pfades mit Form, Dicke, Material, Apertur, Blende
  und idealer Linse; Wellenlängen, Felder und Systemapertur bleiben im Basissystem. Format nach
  RFC 4180 (CRLF geschrieben, CRLF und LF gelesen, UTF-8), beschrieben in `docs/dateiformat.md`
  (#318).
- `rtt-diagnostics`: 21 Codes `export.*` mit dem Erzeuger `export` und 6 Codes `table.*` mit dem
  Erzeuger `table` (#318).
- `rtt-material`: AGF-Formeln 7 (Handbook of Optics 1), 8 (Handbook of Optics 2) und 9
  (Sellmeier 4) mit belegter Reihenfolge der CD-Koeffizienten; damit laden etwa die Kristalle
  aus `birefringent.agf`. Neue Lade-Warnung `agf.nd_mismatch`, wenn N(d) des NM-Datensatzes um
  mehr als 1·10⁻⁴ von der Formel abweicht (#334).
- `rtt-py`: `System` lässt sich pickeln (über die kanonische Dateiform, Protokoll ≥ 2), etwa für
  Multiprocessing; `copy.copy` und `copy.deepcopy` gehen dadurch ebenfalls über die Dateiform. `paraxial.first_order` und `first_order_section` nehmen wie die übrigen
  Analysen auch ein `System` (mit `materials`). `tools/check_version.py` prüft in der CI, dass
  CMake, `pyproject.toml`, `vcpkg.json` und `raytatouille.__version__` dieselbe Version nennen
  (#336).
- `rtt-io`: Der ZMX-Import liest die Flächentypen `ODDASPHE` (als `odd_asphere`), `TOROIDAL`
  (als `toroid`, mit Drehradius 0 als `cylinder`), `BICONICX` (als `biconic`, Grenzfälle als
  `cylinder` oder `plane`) und `QED_TYPE` (als `q_con` bzw. `q_bfs`, aus den Zusatzdaten
  `XDAT`). Eine Fläche mit Brechkraft nur in x wird ein um 90° gedrehter `cylinder`. Nach ADR
  0044, Nachträge #360 (#360).
- `rtt-io`: Der ZMX-Export schreibt auch gefaltete und gekippte Systeme: Faltspiegel, Spiegel
  außer Achse, gekippte und dezentrierte Elemente und gekippte Bildflächen, mit Koordinatensprüngen
  (Flag 0) und den Rahmen nach der Vorzeichenregel von OpticStudio (Dicken nach einer ungeraden
  Zahl von Spiegeln negativ). Neuer Fehler `export.frame_ambiguous`; `export.not_coaxial` gibt es
  nur noch für die Flächentabelle. In OpticStudio ungeprüft (ADR 0045, Nachtrag #366) (#366).
- `rtt-io`: Der ZMX-Export lehnt einen koaxialen Pfad ab, der gegen die Richtung läuft, die seine
  Spiegel vorgeben (z. B. hinter einem inaktiven Faltspiegel), mit `export.frame_ambiguous`, statt
  eine negative Dicke ohne Spiegel zu schreiben (ADR 0045, Nachtrag #366 vom 2026-11-16) (#366).
- `rtt-io`: Der ZMX-Export schreibt eine `odd_asphere` mit Termen bis A8 als `ODDASPHE` (`CURV` c,
  `CONI` k, `PARM 1` … `PARM 8` = A1 … A8), die Umkehrung des Imports aus #360. Eine Fläche, die
  `EVENASPH` aufnimmt (c = 0, nur gerade Terme bis A16), bleibt `EVENASPH`; nur was keine der
  beiden Formen aufnimmt, ist `export.surface_unsupported` (ADR 0045, Nachtrag #368) (#368).
- macOS 26 auf Apple Silicon ist unterstützte Plattform: Presets `ci-macos-clang` und
  `ci-macos-python`, CI-Jobs auf `macos-26` für C++ und Python, Mindestversion 26.0 als Vorgabe
  in CMake mit klarer Fehlermeldung darunter, Bauanleitung mit Homebrew (ADR 0047; #373).
- `rtt-optim`, `rtt-py`: `optimize` meldet nach jeder angenommenen Iteration den Zwischenstand
  (`on_iteration` mit `IterationState`: k, φ wie im Verlauf, Werte der Variablen und Patch von der
  Eingabe), etwa für eine Live-Anzeige in einer GUI. Ergebnisse bleiben bitgleich; eine Exception
  im Callback beendet den Lauf wie ein Abbruch mit dem letzten Stand (ADR 0030, Nachtrag #378;
  #378).
- `rtt-analysis`, `rtt-py`: Bestrahlungsstärke-Raster auf einer Fläche aus Strahltreffern
  (`irradiance_map`, `rt.analysis.irradiance_map`): einfallendes Gewicht je projizierter
  Zellfläche, aus `RayPaths` für jede Fläche und wählbares Ereignis oder aus dem `RayBatch` für
  die Bildfläche ohne Speichergrenze; neuer Ergebnistyp `IrradianceMap` im Ergebnisformat
  0.1.19 (ADR 0048; #379).
- `rtt-model`, `rtt-io`, `rtt-py`: Dateiformat 0.10.0 mit dem Schlüssel `active` an Baugruppen und
  Elementen, um Bauteile vorübergehend aus der Rechnung zu nehmen, ohne sie zu löschen (kanonisch
  nur bei `false`, in der Bearbeitungsform immer, umschaltbar per Patch mit Undo; an der Wurzel
  der Fehler `node.root_inactive`). Dateien bis 0.9 lesen sich unverändert. In Python
  `Assembly.active` und `Element.active` (ADR 0049; #380).
- `rtt-compile`, `rtt-model`, `rtt-optim`: Das Flag `active` wirkt in der Rechnung. Inaktive
  Elemente behalten Lage und Geometrie (`CompiledSurface::active`, `CompiledElement::active`),
  aber automatische Pfade überspringen sie, und explizite Pfade lassen Ereignisse an ihren Flächen
  weg. Eine inaktive Blende zählt wie keine Blende. Ein Strahl-Operand an einer inaktiven Fläche
  entfällt aus der Merit-Funktion und behält dabei seinen Platz. Alle Folgen des Abschaltens sind
  Warnungen: `paths.inactive_surface`, `paths.inactive_mirror`, `paths.image_changed`,
  `paths.all_inactive`, `stop.inactive`, `merit.surface_inactive` (ADR 0049; #380).
- `rtt-optim`, `rtt-tolerance`, `rtt-model`, `rtt-py`: Inaktive Knoten in Optimierung und
  Toleranzierung. Ein variabler Param in einem inaktiven Knoten ist keine Variable, mit der
  Warnung `optim.variable_inactive` (neu: `inactive_variables`). Klassentoleranzen entstehen dort
  nicht (Grund `ClassSkip::Inactive`). Explizite Toleranzen, Einzelwerte und Kompensatoren an
  inaktiven Knoten werden mit der Warnung `tolerances.target_inactive` übersprungen
  (`ToleranceItems::warnings`, auch in Python). Ein Kriterium an einer inaktiven Fläche entfällt
  (`CriterionValue::inactive`); der Prüfling bleibt gültig (ADR 0049; #380).
- `rtt-analysis`, `rtt-io`, `rtt-diagnostics`, `rtt-py`: Das Flag `active` im Layout
  (`SurfaceLayout.active`, `CompiledElement.active`), im Maßreport (Spalte `active`) und im
  Ergebnisformat 0.1.20; ältere Ergebnisdateien lesen sich mit `active = true`. Der ZMX/CSV-Export
  lässt inaktive Elemente mit der Warnung `export.inactive_skipped` aus, statt das System
  abzulehnen (ADR 0049, ADR 0023; #380).
- `rtt-py`: Das Paket liefert die JSON-Schemas der Dateiformate mit (`raytatouille/schema/`, beim
  Bauen aus `schema/` kopiert); `rt.schema("system" | "result" | "coatings")` gibt sie als `dict`
  zurück (#386).
- `rtt-compile`: `with_object_at_infinity(cs)` bildet aus einem übersetzten System die Variante mit
  Objekt im Unendlichen, einem Feld 0° und der Systemapertur `StopSize` für efl und bfl; Medien,
  auch das des Objektraums, Blende und Störung bleiben (ADR 0030, Nachtrag #397; #397).
- Veröffentlichung auf PyPI: `.github/workflows/release.yml` baut Wheels für CPython 3.10–3.14
  (Linux x86-64, Windows x64, macOS arm64) und ein sdist und lädt sie über Trusted Publishing nach
  TestPyPI oder PyPI. Die Wheels enthalten die Lizenztexte der eingebetteten Bibliotheken
  (`LICENSES/`; ADR 0018, Nachtrag #404; #404).

### Geändert
- `rtt-optim`: Ein Generator (`rms_spot`, `rms_wavefront`) behält im ganzen Lauf die Menge der
  Strahlen, die am Start ankommen. Eine Auswertung, in der ein Strahl verloren geht oder ein am
  Start verlorener wiederkommt, ist ungültig; die Optimierung kann die Merit-Funktion also nicht
  mehr senken, indem sie Strahlen abschattet. Ist nur eine Seite einer Jacobi-Spalte ungültig,
  rechnet der Löser einseitig; `failed` gilt erst, wenn beide Seiten ungültig sind. Das gilt auch
  für die Kompensatorläufe der Toleranzierung. Ohne solche Kanten sind alle Ergebnisse bitgleich
  (ADR 0030, Nachtrag #289; #289).
- `rtt-optim`: Die Operanden `spot_rms` und `opd_rms` behalten im ganzen Lauf die Menge der
  Strahlen, die am Start ankommen, wie die Generatoren seit #289. Abschatten senkt ihren Wert also
  nicht mehr; eine Auswertung mit anderer Strahlmenge ist ungültig, auch in Kompensatorläufen.
  `optim.rays_lost` meldet am Start verlorene Strahlen jetzt auch je Operand. Ohne solche Kanten
  sind alle Ergebnisse bitgleich (ADR 0030, Nachtrag #299; #299).
- `rtt-trace`: Scheitert die reale Zielung an einem Ziel außerhalb der Blendenapertur (überfüllte
  Blende), endet der Strahl mit `Vignetted` an der Blende statt mit `NoConvergence`, wie bei
  paraxialer Zielung. Der Strahl trägt die Blende als `last_surface`; die Analysen zählen ihn
  unter `Vignetted`, und ein `AnalysisError` nennt die Blende (ADR 0007, Nachtrag #310; #310).
- `rtt-model`: `tolerances.target_invalid` nennt bei Radius-, Krümmungs- und Konik-Toleranzen den
  Typ der Basis (z. B. `base type "plane"`) statt immer „not a plane“ (#313).
- `rtt-compile`, `rtt-model`, `rtt-io`, `rtt-py`: Kompilieren, Prüfen, Parameter, Toleranzklassen,
  Schreiben der Datei und die Python-Layoutdaten besuchen jeden Flächentyp vollständig; ein neuer
  Typ ist dort ein Übersetzungsfehler statt still eine Ebene oder gerade Asphäre (#313).
- `rtt-material`: Eine AGF-Datei ohne Glas (leer, nur Kommentare oder nur CC-Zeilen) ist jetzt ein
  `AgfError` statt still ein leerer Katalog (Entscheidung in #333). Ein Glas mit weniger als 7
  TD-Werten bleibt ein nicht unterstütztes Glas; die Begründung nennt jetzt die Zeile des
  TD-Datensatzes (`AgfGlass::thermal_line`). Pfade in Ladefehlern stehen in UTF-8, auch unter
  Windows (#333).
- `rtt-compile`, `rtt-model`: Meldungen für bisher still angenommene Fälle (#335):
  - `environment.air_out_of_range` (Warnung): AIR außerhalb des Bereichs der Ciddor-Formel;
  - `paths.transmit_medium_change` (Warnung): `transmit` an einer Fläche mit Medienwechsel;
  - `paths.segment_skipped` (Fehler): Ein Ereignis eines expliziten Pfades überspringt ein
    Linsensegment; erlaubt ist das nur bei gleichem Glas bis zur Außenfläche. Bisher gültige
    Pfade dieser Art werden damit abgelehnt;
  - `interaction.coating_reference_invalid` (Fehler in validate): Coating-Referenz nicht in
    der Form `KATALOG:NAME`; solche Dateien sind jetzt ungültig.
  `feature_tour.rtt.json` verweist jetzt auf `DEMO:AR_MGF2`.
- CI: clang-tidy prüft auch die Python-Bindungen `_core`; der Job `ci-linux-clang` baut dafür
  das Python-Paket mit (#336).
- Aufräumen aus #35 (#338): Nachtrag zu ADR 0016 (`rtt-py` und `apps/rtt-cli` dürfen `rtt-io`
  nutzen); die praktische Größe der Pupillenabtastungen im Docstring von
  `raytatouille.analysis`; `coating.no_substrate` bei Linse und Platte ist eine interne Invariante
  (`std::logic_error`), der Code bleibt für den Spiegel ohne Substrat.
- `rtt-io`: Der ZMX-Export lehnt eine ideale Linse nach einer ungeraden Zahl von Spiegeln ab
  (`export.surface_unsupported`), auch in koaxialen Systemen, die er vorher schrieb; die
  Flächentabelle schreibt sie weiter (ADR 0045, Nachtrag #366, Punkt 5) (#366).
- `rtt-math`: Neue Funktionen `bessel_j0` und `bessel_j1`. Sie nehmen `std::cyl_bessel_j`, wo die
  Standardbibliothek es hat (libstdc++, MSVC), sonst `j0`/`j1` der C-Bibliothek (libc++, macOS).
  `rtt-analysis` nutzt sie für die Encircled Energy; damit übersetzt die Bibliothek auch mit
  libc++ (ADR 0033, Nachtrag #373; #373).
- Build: Alle Ziele übersetzen mit GCC und Clang ohne FMA-Kontraktion (`-ffp-contract=off`).
  Damit rechnen die Grundrechenarten auf arm64 (z. B. macOS) wie auf x86-64, und die exakte
  Symmetrie der Pupillenzellen bleibt erhalten. Unter Linux und Windows auf x86-64 ändert sich
  nichts (ADR 0029, Nachtrag #373; #373).

### Behoben
- `rtt-tolerance`: Ein Toleranzprüfling rechnet nicht mehr still mit einem Radius, der über eine
  Zeile der Parametertabelle (auch eine Ausdruckszeile oder nur in einer Konfiguration) oder
  durch einen Kompensatorlauf sein Vorzeichen gewechselt hat, 0 oder unendlich geworden ist. Der
  Prüfling ist dann `Invalid` mit Fläche, Konfiguration und Zeile im Grund; Sensitivität und Monte
  Carlo schließen ihn wie andere ungültige Prüflinge aus (ADR 0036, Nachtrag #293; #293).
- `rtt-optim`, `rtt-tolerance`: `efl` und `bfl` eines Prüflings mit endlichem Objekt sind nicht
  mehr `merit.operand_unsupported`, sobald ein anderer Operand oder ein Kriterium Feld 1 oder höher
  nutzt (ADR 0030, Nachtrag #256; #340).
- `rtt-compile`: Werte aus der Parametertabelle werden nach dem Auflösen auf ihren Wertebereich
  geprüft, mit denselben Codes und Pointern wie ungebundene Werte (z. B. ein gebundener
  Axicon-Winkel von 95° als `shape.axicon_angle_invalid`, ein gebundener Radius 0 als
  `shape.radius_invalid`). Vorher übersetzte `compile` sie still; ein gebundener
  Normierungsradius ≤ 0 einer Radialphase war ein `std::invalid_argument` (ADR 0029, Nachtrag
  #353; #353).
- `rtt-polar`, `rtt-coating`: Die Normalkomponente q = √(n² − ξ²) nutzt die neue Funktion
  `rtt::math::principal_sqrt` (A&S 3.7.27) statt `std::sqrt` für komplexe Zahlen. Unter libc++
  (macOS) war q bei Totalreflexion nicht rein imaginär (Re q ≈ 10⁻¹⁷); die ideale Beschichtung
  erkannte die Totalreflexion dann nicht und ließ Licht durch (ADR 0046; #373).
- Build (macOS): Die Vorgabe 26.0 für `CMAKE_OSX_DEPLOYMENT_TARGET` greift jetzt auch in einem
  Build-Verzeichnis, das vor ihr angelegt wurde und die Variable als leeren Cache-Eintrag hält;
  bisher brach das Konfigurieren dort mit der Meldung zur Mindestversion ab (ADR 0047; #373).
- `rtt-optim`, `rtt-tolerance`: `efl` und `bfl` eines Prüflings mit endlichem Objekt in einem
  Medium (`object.medium`) sind nicht mehr `merit.operand_unsupported`. Die Variante mit dem
  Objekt im Unendlichen entsteht aus dem übersetzten System und behält das Medium; je Auswertung
  entfällt dabei ein `compile` je Konfiguration mit efl oder bfl (ADR 0030, Nachtrag #397; #397).
- `rtt-optim`, `rtt-tolerance`: `efl` und `bfl` eines Prüflings mit endlichem Objekt und einer
  Blende auf einer Fläche (`aperture.stop`) sind nicht mehr `merit.operand_unsupported`; die
  Variante mit dem Objekt im Unendlichen verlor die Blende (ADR 0030, Nachtrag #400; #400).

### Entfernt
- `rtt-geom`: Die virtuelle Basisklasse `Shape<T>` entfällt. Formen sind eigenständige
  `final`-Klassen und erfüllen das Concept `IntersectableShape`; der generische Newton-Schnitt
  heißt `intersect_newton<T, S>` und ist ein Template über die konkrete Form (#313).

## [0.9.0] – M7 Toleranzierung

### Hinzugefügt
- Dateiformat 0.6.0: optionaler Abschnitt `tolerances` (ADR 0035) mit Toleranzklasse
  (`coarse`, `normal`, `precise`), Überschreibungen je Knoten oder Fläche (Klasse, Einzelwert,
  Pivot), expliziten Items (Arten von `radius` bis `abbe`, Verteilungen `normal`, `uniform`,
  `endpoint`), Kompensatoren mit Verstellweg, Kompensator-Merit, Kriterien und
  Monte-Carlo-Vorgaben. Ziele über Anker (`surface`, `node`, `parameter`) plus angehängten
  Pointer `param`, nie über Indizes. Modelltypen in `rtt/model/tolerance.hpp`
  (`System::tolerances`), strenges Lesen, kanonisches Schreiben und Bearbeitungsform (Patch und
  Undo); Migration von 0.5 ändert nur die Version, ein `tolerances`-Abschnitt in einer älteren
  Datei ist ein Lesefehler. Python-Lesetypen `rt.model.ToleranceSet` (über
  `System.tolerances`), `ToleranceItem`, `ToleranceClassOverride`, `ToleranceValueOverride`,
  `TolerancePivotOverride`, `Compensator`, `Criterion`, `MonteCarloDefaults` und die Enums
  `ToleranceKind`, `ToleranceDistribution`, `ToleranceClass`. Referenzdatei
  `tests/reference/m7/achromat_tolerances.rtt.json` (#253).
- Toleranzsatz prüfen (ADR 0035, Punkt 9): `validate` meldet 16 Codes `tolerances.*` (u. a.
  unbekanntes oder unpassendes Ziel, gebundenes Param, Grenze, ids und Hash-Kollision, dieselbe
  Größe doppelt, Material, Kompensatoren, Kriterien, Monte-Carlo-Vorgaben) und `merit.*` für
  Kriterien und Kompensator-Merit. `rtt::model::class_tolerances` zählt die Items der
  Toleranzklassen mit stabilen ids, wirksamer Klasse, Einzelwerten, Vorrang expliziter Items
  und Gründen für übersprungene Arten auf; `tolerance_id_hash` ist FNV-1a 64 (RFC 9923)
  (#253).
- `rtt-compile`: Toleranz-Überlagerung `Perturbation` für `compile`. Sie enthält
  Starrkörperbewegungen (Dezentrierung, Verschiebung, Kippung um den Pivot) je Baugruppe, Element
  oder Fläche im Nennrahmen und Änderungen von n_d und ν_d je Element und Segment mit gleicher
  relativer Teildispersion. Ohne Einträge ist das Ergebnis bitgleich (ADR 0036, Punkt 1; #254).
- `rtt-trace`: Zielung mit dem Bezug eines anderen Systems. `aim_reference()` rechnet die paraxialen
  Zieldaten eines Pfads und einer Wellenlänge einmal; `aim_ray`, `make_rays` und `stop_radius`
  nehmen sie optional. Die reale Zielung konvergiert so auf eine gestörte Blende. Mit dem Bezug
  desselben Systems sind die Strahlen bitgleich (ADR 0007, Nachtrag #252; #255).
- `rtt-optim`: Merit-Funktion und Optimierung eines gestörten Toleranzprüflings. `nominal_basis()` rechnet die Daten des Nennsystems einmal; mit `TrialOverlay` übersetzen `MeritFunction` und `optimize` jede Auswertung mit der Störung, zielen mit den Daten des Nennsystems und rechnen efl, bfl, image_fnumber und magnification aus parabasalen Strahlen (ADR 0030, Nachtrag #256; #256).
- `rtt-tolerance`: ein Toleranzprüfling. `prepare()` bereitet die Prüflinge eines Satzes vor (Ziele, Glasprüfung, nominale Basis, Φ₀); `evaluate()` wendet die Störwerte als Param-Offsets und Überlagerung an, lässt die Kompensatoren laufen und wertet die Kriterien mit dem nominalen Bezug aus; `satisfies()` und `apply()`. Neue Warnung `tolerances.compensator_infeasible` (ADR 0036, Nachtrag #257; #257).
- `rtt-tolerance`: Sensitivität, RSS und inverse Sensitivität. `sensitivity()` wertet je Item die Prüflinge bei ±T aus (mit Kompensatoren und nominalem Bezug), bildet die symmetrischen Beiträge, die RSS (Burge) und die Vorhersage mit σ/T der Verteilung, verteilt den Spielraum jedes Kriteriums gleich auf die Items (T′) und bestätigt bei ±T′. Ungültige Seiten schließen das Item je Kriterium aus; eine Überladung nimmt das System und expandiert die Klassen. Neue Warnung `tolerances.rss_negative` (ADR 0036, Nachtrag #258; #258).
- `rtt-tolerance` (neue Bibliothek): Ziehung der Störwerte eines Toleranzsatzes. Philox-4×32-10 mit
  dem FNV-1a-Hash der Toleranz-id, 53-Bit-Gleichverteilung, Box–Muller und die Verteilungen
  normal (abgeschnitten bei ±T), uniform und endpoint. Ein Wert hängt nur von Seed, Prüfling und
  Item ab, nicht von Threads, Reihenfolge oder anderen Items (ADR 0036, Punkt 5; #259).
- `rtt-tolerance`: Monte Carlo. `monte_carlo()` zieht je Prüfling die Störwerte aller Items,
  wertet mit Kompensatoren und nominalem Bezug aus und fasst in Prüflingsreihenfolge zusammen:
  je Kriterium Mittel, Standardabweichung, Minimum, Maximum und Perzentile über die gültigen
  Prüflinge, Ausbeute gesamt und je Kriterium mit Wilson-Intervall. Ungültige Prüflinge stehen
  immer mit Grund im Ergebnis, die übrigen mit `keep_trials`; eine Überladung nimmt das System
  und expandiert die Klassen. Bitgleich bei jeder Thread-Zahl (ADR 0036, Nachtrag #259; #259).
- Toleranzklassen (`rtt-tolerance`): `expand(system, materials)` erzeugt aus Klasse,
  Überschreibungen und expliziten Items die vollständige Item-Liste mit Herkunft und
  übersprungenen Zielen; `class_limit` gibt die Grenze je Klasse (coarse, normal, precise), Art
  und Ebene, bei `abbe` als Anteil von ν_d des Glases (SCHOTT TIE-29). Ein ungültiger Satz wirft
  `CompileError` (ADR 0035 und 0036, Nachträge #260; #260).
- `compile::fraunhofer_indices`: n_d, n_F, n_C und ν_d eines Materials an den Linien d, F, C,
  gemeinsam für die Materialüberlagerung und die Klassengrenzen von `abbe` (#260).
- Python `rt.tolerance` (#261): `expand(system, materials=)` gibt die vollständige Item-Liste
  eines Toleranzsatzes mit Herkunft und übersprungenen Zielen (`ToleranceItems`),
  `class_limit` die Grenzen der Klassentabelle (ABBE wird abgelehnt) und `abbe_share` den
  Anteil von ν_d für abbe (auch in C++, `rtt::tolerance::abbe_share`). `sensitivity(system,
  materials=)` gibt Sensitivität, RSS, inverse Sensitivität und Bestätigungslauf
  (`ToleranceSensitivity`), `sigma_ratio` das Verhältnis σ/T einer Verteilung. Ergebnisformat
  0.1.15 mit den Typen `ToleranceItems` und `ToleranceSensitivity`. `monte_carlo(system,
  materials=, trials=)` gibt Ausbeute, Statistik je Kriterium und die Prüflinge als
  NumPy-Spalten (`MonteCarloResult`, Ergebnisformat 0.1.16). Beispiel
  `examples/python/tolerance.py`.
- Abnahme M7: 13 Fälle der Toleranzierung gegen analytische Sollwerte in
  `test_m7_acceptance.cpp` (Baugruppen, Dezentrierung, Platte, Material, Kompensator, Sensitivität
  und RSS, Monte Carlo, Tabellenzeile, Doppeldurchgang, Klassen) auf den neuen Referenzsystemen
  unter `tests/reference/m7/`; Python bitgleich zu C++ für Teile der Fälle 4, 6, 7, 8 und 13 in
  `test_bitwise_m7.py` (#262).
- `rtt-analysis`: nominaler Bezug für Spot und OPD. `nominal_reference()` rechnet die Zieldaten
  und die Austrittspupille eines Nennsystems einmal. Mit `SpotOptions::reference` bzw.
  `OpdOptions::reference` laufen `spot`, `opd_points`, `opd_map` und `opd_fan` auch an gestörten,
  nicht rotationssymmetrischen Prüflingen; mit dem Bezug desselben Systems bitgleich (ADR 0032,
  Nachtrag #265; #265).
- `rtt-model`, `rtt-io`, `rtt-compile`, `rtt-py`: Medium im Objektraum, `object.medium` (Schema 0.7, ADR 0037). Eine Punktquelle in Glas strahlt auch jenseits des Grenzwinkels Glas/Luft; die Datei liest 0.1 bis 0.6 weiter (Migration 0.6 → 0.7 ändert nur die Version). Neue Codes `object.medium_infinite` (validate) und `aperture.na_exceeds_index` (compile) (#282).

### Geändert
- Doku zur Optimierung: `function_precision` setzt nur die Differenzenschrittweite h = ε_f^(1/3)·max(|θ|, 1), keinen Konvergenztest; Schrittweite gegenüber der Schärfentiefe, `object_na` bzw. EPD als variable Apertur, Gleichheitsbedingungen wie `magnification` in die Parametertabelle (ADR 0030, Nachtrag #281; #281).
- FFT-Beugung bei zu nichtlinearer Pupillenzuordnung (ADR 0033, Nachtrag #286): `psf`,
  `through_focus`, `mtf`, `encircled_energy` und `psf_at` werfen über `mapping_limit`
  (Standard 0,05; 1 schaltet ab) einen `AnalysisError` mit dem neuen Code
  `pupil.mapping_too_nonlinear`, statt nur zu warnen. Betroffen sind Systeme, die die
  Sinusbedingung verletzen, vor allem die ideale Linse hoher NA. `AnalysisError` trägt dafür
  ein optionales `code`; Ergebnisformat 0.1.14 mit `PupilFunction.mapping_limit` (#286).

### Behoben
- `pip install .` und `pip install -e .` brechen nicht mehr beim Erzeugen von `_core.pyi` ab,
  wenn im Ziel-venv schon eine editierbare Installation liegt (Meldung `ModuleNotFoundError`
  numpy, ohne Build-Isolation `ImportError` mit einem Namen aus `_core`). Der Stub-Lauf startet
  Python jetzt ohne `site` und ohne `PYTHONPATH` (`python -S -E`), sodass der Finder der alten
  Installation das Paket nicht mehr auf den Quellbaum oder eine alte `_core` umlenkt. Wer eine
  Version bis 0.8.0 baut, entfernt eine alte editierbare Installation vorher mit
  `pip uninstall raytatouille` (#271).
- Doku: `object.distance` wird vom globalen Ursprung gemessen (Objekt bei z = −`distance`); das steht jetzt in `docs/dateiformat.md` und als `description` im JSON-Schema. Das „wie `object.distance`“ bei `object_distance` der idealen Linse meint nur das Vorzeichen (ADR 0031, Nachtrag #279; #279).
- `rtt-paraxial`: `first_order` hält lange Systeme weit vom Ursprung (z. B. ein Mikroskop mit
  30 Flächen bei z ≈ 300 mm) nicht mehr für afokal oder objektseitig telezentrisch. Die
  Rundungsschranke wuchs exponentiell mit der Flächenzahl; der Rundungsfehler der Koordinaten
  läuft jetzt in einem eigenen Kanal und geht linear ein. Das gilt auch für Pupillen und Bild im
  Unendlichen (#280).
- `rtt-trace`: Die reale Zielung konvergiert auch bei starker Pupillenaberration (Blende tief im
  System, hohe NA). Scheitert der Newton-Lauf vom paraxialen Startwert, folgt ein Rückfall per
  Continuation vom realen Hauptstrahl aus. Strahlen, die bisher konvergierten, bleiben bitgleich
  (#287).

### Entfernt
- `rtt-tolerance`: `fnv1a64` aus `random.hpp`; die Ziehung nimmt `model::tolerance_id_hash` von `validate` mit denselben Werten (#258).

## [0.8.0] – M6 Beugung

### Hinzugefügt
- Dateiformat 0.5.0: Interaktionen `ideal_lens` und `ideal_cylinder_lens` am `thin_element`
  (ADR 0031) mit `focal_length`, `object_distance` und `axis_deg`; Migration von 0.4 ändert nur
  die Version. Prüfcodes `interaction.ideal_lens_not_allowed`, `interaction.focal_length_invalid`,
  `interaction.object_distance_invalid` und `paths.ideal_lens_event`. compile löst die Linsendaten
  auf.
  Python-Lesetypen `rt.model.IdealLens` und `IdealCylinderLens`. Referenzdatei
  `tests/reference/r2/ideal_lens.rtt.json` (#178).
- `rtt-trace`: ideale Linse und ideale Zylinderlinse im Tracer (ADR 0031): Steigungsregel als
  kollineare Abbildung, exakt für jeden Strahl; optischer Weg exakt für die Auslegungs-Konjugierte
  `object_distance`; P = R(k_ein → k_aus), Gewicht unverändert; Rückweg gespiegelt (#178).
- `rtt-paraxial`: die ideale Linse als y-nu-Schritt mit φ = |n|/f (`rear_focal_length` = f, EFL =
  f/|n|), Seidel-Beiträge 0; damit zielen `make_rays`, Spot, OPD und die Optimierung durch sie.
  Die Zylinderlinse bleibt paraxial ein `ParaxialError` (nicht rotationssymmetrisch). Beispiel
  `examples/python/ideal_lens.py` (#178).
- `rtt-trace`: Pupillenabtastung `PointListPupil` mit einer expliziten Punktliste in normierten
  Pupillenkoordinaten (ADR 0032, Punkt 2), jeder Punkt gezielt wie `SinglePupilPoint`; Spot,
  Pfadanalysen und `opd_points` nehmen sie an. Python: `rt.trace.PointListPupil(px, py)` (#202).
- `rtt-analysis`: Through-Focus der OPD über `OpdOptions::focus_shift` (Referenzsphäre um
  C′ = C + Δ d_c, ADR 0032, Punkt 5) und die Zellen der Pupillenfunktion `pupil_cells(N)` mit
  Flächenanteil und Schwerpunkt in geschlossener Form (ADR 0032, Punkt 1) (#202).
- `rtt-analysis`: Pupillenfunktion `pupil_function` auf N×N Zellen mit Flächenanteil, Amplitude
  (Gauß-Apodisation als Option), W, Status und auf Wunsch der PRT-Matrix je Zelle, Zuordnung
  s ≈ s₀ + M p auf die Richtungssinus mit Kennzahl und Warnung `pupil.mapping_nonlinear`, und
  `refocus` für Through-Focus ohne erneutes Tracen (ADR 0032, Nachtrag #202). `AnalysisError`
  kann einen Ort ohne verlorenen Strahl tragen (#202).
- `rtt-analysis`: Zernike-Polynome nach Noll (`zernike`, `zernike_radial`, `noll_to_nm`,
  `noll_from_nm`) und der Zernike-Fit der Pupillenfunktion mit σ, σ_BF und der Strehl-Näherung
  nach Maréchal (`zernike_fit`, ADR 0032, Punkte 6 und 7); Warnung `zernike.pupil_incomplete` (#203).
- Neue Abhängigkeit pocketfft (BSD-3-Clause, über vcpkg; ADR 0033) für die FFT-Beugung von M6.
  Presets ohne vcpkg finden den Header mit `find_path` oder laden ihn per FetchContent auf dem
  Pin des vcpkg-Ports (`RTT_FETCH_POCKETFFT`, Standard an); die CI prüft die Pins mit
  `tools/check_pins.py`. In `rtt-analysis` intern `detail::fft1`/`fft2`: einfädig, ohne
  globalen Zustand, bitgleich bei jedem Aufruf (#204).
- `rtt-analysis`: Beugungs-PSF über FFT (`psf`, ADR 0033) mit Bildgitter senkrecht zum
  Hauptstrahl, Normierung mit der exakten Pupillenenergie, Strehl-Zahl, Maximum,
  `edge_energy_deficit`, polychromatisch auf dem Gitter der Referenzwellenlänge
  (`polychromatic_scale_error`, `outside_field`), Warnungen `psf.aliasing` und
  `psf.pupil_undersampled`; `psf_at` (direkte Summe an beliebigen Punkten, in Strehl-Einheiten)
  und `through_focus` (`ThroughFocus`: Strehl-Zahl je Fokusverschiebung über `refocus`) (#205).
- `rtt-analysis`: FFT-MTF (`mtf`, ADR 0033) tangential und sagittal bis zur Grenzfrequenz,
  komplexe OTF und 2D-Karte (monochromatisch) auf Wunsch; Kurven polychromatisch auf den
  Frequenzen der Referenz;
  Encircled Energy (`encircled_energy`) über die Pupillenverschiebungen bis `radius_max`, um C′
  oder `EeCentre::LinearPhase`; beide auch auf Ebene einer Pupillenfunktion (#206).
- `rtt-trace`: akkumulierte geometrische Transformation Q je Strahl auf Anforderung
  (`RayBatch::enable_q()`, dann `q`, `q_matrix`), Q je Ereignis nach ADR 0034 ohne
  Singularität; damit die physikalische Retardance eines ganzen Pfads über
  `physical_retardance(P, Q, k₀)`. Ohne Anforderung bleibt der Trace so schnell wie bisher.
  `RayPaths` zeichnet auf Anforderung (`polarization`) P und, mit Q im Batch, Q je Slot auf
  (#207, #76).
- Python: `RayBatch.enable_q()`, `has_q`, `q(row, col)` und `q_matrices()` für die
  akkumulierte geometrische Transformation Q; `rt.trace.trace(..., record_path=True,
  polarization=True)` zeichnet P und Q je Slot auf (`RayPaths.polarization`, `prt`, `q`).
  Ergebnisformat 0.1.9 mit diesen Schlüsseln; ältere Dateien lesen sich ohne Q (#207, #76).
- `rtt-analysis`: Jones-Pupille `jones_pupil()` (ADR 0034): je Pupillenpunkt die 2×2-Jones-Matrix
  in Doppelpol- oder Dipol-Basis mit der Phase aus W, dazu Karten von Transmission,
  Diattenuation und physikalischer Retardance mit Orientierung und Elliptizität; Option globale
  Phase am Hauptstrahl entfernen. Für rotationssymmetrische Pfade (#208).
- `rtt-analysis`: Jones-Pupille für vorgegebene Startstrahlen, `jones_pupil(system, path, start,
  chief)`, auch für gefaltete und gekippte Pfade; Phase aus der OPL bis zur Bildfläche. Warnung
  `pupil.basis_pole` für Punkte an einem Pol der Basis (#208).
- `rtt-analysis`: Option Feldamplitude der Jones-Pupille (`JonesPupilOptions::field_amplitude`):
  J ohne die Leistungsfaktoren √c der Transmissionen, aus dem Pfad zurückgerechnet; Warnungen
  `pupil.field_amplitude_absorbing` und `pupil.chief_phase_unavailable` (#208).
- `rtt-py`: Jones-Pupille aus Python, `raytatouille.analysis.jones_pupil()` in beiden Formen
  (Komfortform und vorgegebene Startstrahlen mit `start` und `chief`), Ergebnistyp `JonesPupil`
  mit `JonesBasis`; Ergebnisformat 0.1.11 mit dem Typ `JonesPupil` (#208).
- Python: `rt.analysis.opd_points`, `focus_shift` bei `opd_map`/`opd_fan`, `pupil_cells`,
  `pupil_function`, `refocus`, `zernike_fit` sowie `zernike`, `zernike_radial`, `noll_to_nm`,
  `noll_from_nm`; Ergebnisformat 0.1.8 mit `OpdPupilPoints`, `PupilCells`, `PupilFunction`
  und `ZernikeFit`; Beispiel `examples/python/wavefront.py` (#209).
- `rtt-py`: Beugung in Python: `rt.analysis.psf`, `psf_at`, `through_focus`, `mtf` und
  `encircled_energy` (auch auf einer Pupillenfunktion), `Psf.positions()`, Plots für PSF,
  MTF, Encircled Energy und Through-Focus, Beispiel `examples/python/diffraction.py`;
  Ergebnisformat 0.1.12 mit `Psf`, `ThroughFocus`, `Mtf` und `EncircledEnergy`; die Ringpupille
  in Python: `pupil_cells(grid, obscuration)`, `PupilCells.obscuration`/`inner_rim` und
  `PupilFunction.obscuration`, auch im Ergebnisformat (#209, #229).
- `rtt-analysis`: Interferogramm zweier Pfade (`interferogram`): OPL-Differenz an den Treffern
  des Bezugspfads mit Übertragung der zweiten Welle, Phase, Streifen und Intensität der
  Zweistrahl-Interferenz, Scherung und Ankunft je Startstrahl (#210).
- `rtt-py`: `rt.analysis.interferogram` mit `Interferogram`, `InterferogramPoints` und
  `InterferogramArrival`; Ergebnisformat 0.1.10 mit dem Typ `Interferogram` (#210).
- `rtt-analysis`: Stokes-Karte der Pupille, `stokes_pupil()` aus einer Jones-Pupille für einen
  Eingangszustand: Stokes-Parameter als Leistung des polarisierten Eingangs und die
  Polarisationsellipse je Punkt (#211).
- `rtt-py`: Stokes-Karte aus Python, `raytatouille.analysis.stokes_pupil(jones, e1, e2)`,
  Ergebnistyp `StokesPupil`; Ergebnisformat 0.1.13 mit dem Typ `StokesPupil` (#211).
- Abnahme M6: `test_m6_acceptance.cpp` mit PSF, Encircled Energy, MTF, Defokus-Strehl,
  Zernike, Jones-Pupille der 45°-Faltung (kollimiert und konvergent) und der idealen Linse auf
  den Referenzsystemen unter `tests/reference/m6/`; Python = C++ in `test_bitwise_m6.py`
  (#212).
- `rtt-trace`: virtuelle Referenzstrahlen für zentral abgeschattete Systeme:
  `RayBatch::set_ignore_obscurations()` lässt den Innenradius kreisförmiger Aperturen ungeprüft,
  `inside_aperture(surface, hit, ignore_inner)`, `trace::stop_radius()` gibt den Stoppradius zu
  |p| = 1 (ADR 0032, Nachtrag #229; #229).
- `rtt-analysis`: Pupillenfunktion, PSF, MTF und EE zentral abgeschatteter Systeme mit
  exakten Ringzellen: `pupil_cells(N, ε)`, ε aus dem Innenradius des Stopps
  (`PupilFunction::obscuration`), Zellen am Innenrand als virtuelle Strahlen;
  `zernike.pupil_incomplete` auf dem Ring. Abnahme gegen die analytische PSF und MTF der
  Ringpupille (ADR 0032 und 0033, Nachträge #229; #229).

### Geändert
- `rtt-trace`: Pupillenkoordinaten sind bei endlichem Objekt an der Objektraum-Steigung
  orientiert (py > 0 heißt immer: Strahl steigt gegenüber dem Hauptstrahl; Entscheidung des
  Maintainers, Nachtrag zu ADR 0007). Strahlen und Strahl-Operanden springen damit nicht mehr,
  wenn die Eintrittspupille durch das Unendliche geht (etwa bei einer Blende nahe der
  Brennebene; bisher Stufe von 1,14 mm bei `m1/telecentric_singlet`). **Geänderte Bedeutung:**
  Bei virtueller Eintrittspupille jenseits des Objekts ist der Pupillenpunkt (px, py) jetzt der
  gespiegelte EP-Punkt; Ray Fans und OPD-Karten solcher Systeme erscheinen um 180° gedreht.
  Ersetzt die Orientierung an der Referenzwellenlänge aus #96; Objekte im Unendlichen sind
  unverändert (#35).
- `rtt-trace`, `rtt-compile`: Als idealer Leiter reflektiert nur noch ein Spiegel ohne
  Material (`CompiledSurface::ideal_conductor`). Ein Spiegel mit Material, dessen Index dem des
  Mediums davor gleicht (z. B. `CONST:1.0` in `VACUUM`), reflektiert jetzt mit Fresnel gegen
  sein Material, also mit R = 0 (ADR 0034, Punkt 7; #207).
- `rtt-analysis`, `rtt-optim`: Spot, Ray Fans, OPD, Pupillenfunktion, PSF, Verzeichnung,
  Bildfeldwölbung, Farbfehler und der Spot-Bezug des Optimierers gehen bei zentral abgeschatteten
  Systemen (Ringapertur, `inner_radius`) nicht mehr mit `AnalysisError` ab: Haupt-, parabasale
  und Zonenstrahlen werden als virtuelle Referenzstrahlen ohne den Innenrand getraced, bitgleich
  zum System ohne Abschattung. `stop.clips_beam` meldet nur noch den Beschnitt am Außenrand des
  Stopps (ADR 0032, Nachtrag #229; #229).

### Behoben
- `rtt-paraxial`: `first_order` erkennt Eintrittspupille, Austrittspupille und Bild „im
  Unendlichen“ mit einer relativen Rundungsschranke wie das Afokal-Kriterium, statt mit einem
  exakten Vergleich auf 0. Eine Blende oder ein Objekt bis auf Rundung in einer Brennebene gibt
  damit keine Pupille bzw. kein Bild in rund 1e16 mm mehr (#35).

## [0.7.0] – M5 Optimierung

### Hinzugefügt
- Dateiformat und Modell: `Pose.reference` (absolut, relativ zur vorangehenden Fläche oder zum
  vorangehenden Geschwister) und `Pose.order` (`translate_first`, `rotate_first` als
  Koordinatensprung, ADR 0028); Parametertabelle `parameters` mit den Formen `value`, `values`
  und `expression`, Konfigurationen `configurations`, Grenzen `min`/`max` an Params und Zeilen
  (ADR 0029); dazu die Prüfungen in `validate` ohne Auswertung von Ausdrücken und die Lesetypen in
  Python (`Pose.reference`/`order`, `Param.param`/`min`/`max`, `System.parameters`,
  `System.configurations`) (#162).
- Dateiformat und Modell: Abschnitt `optimization` mit der Merit-Funktion (ADR 0030), Operanden
  `efl`, `bfl`, `image_fnumber`, `magnification`, `ray_x`, `ray_y`, `spot_rms`, `opd_rms`,
  `param_value` und Generatoren `rms_spot`, `rms_wavefront` mit den Standardwerten im Modell
  (`rtt/model/optimization.hpp`); Prüfungen in `validate` (`merit.*`), JSON-Schema und
  Lesetypen in Python (`System.optimization`) (#162).
- `rtt-compile`: relative Platzierung nach ADR 0028. compile setzt die globale Lage jedes Knotens
  als global(Bezug) · Pose zusammen, mit der letzten Fläche davor in Baumreihenfolge
  (`relative_to_preceding`) oder dem vorangehenden Geschwister (`relative_to_sibling`) als Bezug;
  eine Luftdicke ist damit ein einzelner Wert, auch hinter einem Faltspiegel (`rotate_first`).
  Absolut platzierte Systeme bleiben bitgleich. Die Feature-Tour platziert ihr Bild relativ zum
  Spiegel `dump` (#163).
- `rtt-model`: Auswertung der Parametertabelle (ADR 0029, `rtt/model/parameters.hpp`):
  `evaluate_parameters` (Zeilen je Konfiguration, Ausdrücke nach der Grammatik von ADR 0029,
  korrekt gerundete Literale, ohne FMA-Kontraktion), `resolve_parameters` (System einer
  Konfiguration), `for_each_param` (jedes Param mit Pointer in der Reihenfolge der
  Bearbeitungsform), `configuration_count`, `find_configuration`, `find_parameter`; validate meldet
  `parameters.expression_syntax`, `parameters.unknown_name`, `parameters.forward_reference` und
  `parameters.not_finite` (#164).
- `rtt-compile`: Konfigurationen (ADR 0029, Punkt 5). `compile(system, materials[, coatings],
  configuration)` wertet die Parametertabelle für die gewählte Spalte aus und setzt die gebundenen
  Params vor dem Zusammensetzen der Posen; ohne Bindung bleibt das Ergebnis bitgleich.
  `CompiledSystem::configuration()` und `configuration_name()` nennen die Konfiguration,
  `compile_with_ghosts` nimmt sie ebenfalls; ein ungültiger Index ist `config.unknown` (#165).
- `rtt-optim` (neu, Schicht Workflows): Levenberg-Marquardt-Kern nach ADR 0030
  (`rtt/optim/levenberg_marquardt.hpp`): kleinste Quadrate gegen einen Residuen-Callback,
  Algorithmus 3.16 von Madsen/Nielsen/Tingleff mit der Dämpfung nach Nielsen (1999), fester
  Skalierung nach MINPACK-1, Cholesky-Zerlegung nach Madsen/Nielsen/Tingleff (Algorithmus A.4),
  zentraler Differenz parallel über die Variablen und Grenzen per MINUIT-Transformation
  (`rtt/optim/bounds.hpp`, ein- und zweiseitig); Abbruch über `RunControl` mit dem letzten
  angenommenen Stand, Ergebnis bitgleich bei jeder Thread-Anzahl (#166).
- `rtt-optim`: Optimierung eines Systems gegen seine Merit-Funktion (ADR 0030, #167).
  - `optimize` liefert das neue System, einen RFC-6902-Patch, den Verlauf, die Operanden- und
    die Variablentabelle sowie Diagnosen.
  - Die Variablen sind erst die variablen Zeilen der Parametertabelle (je Konfiguration bei
    `values`), dann die variablen Params.
  - Jeder Operand (`efl`, `bfl`, `image_fnumber`, `magnification`, `ray_x`, `ray_y`, `spot_rms`,
    `opd_rms`, `param_value`) ist genau seine bestehende Analyse in der genannten Konfiguration.
  - Neue Codes: `merit.operand_unsupported`, `optim.no_variables`, `optim.no_operands`,
    `optim.evaluation_failed`, `optim.jacobian_failed`, `optim.parameter_at_bound`,
    `optim.rays_lost` (erzeugt ab #168).
  - Die Rechengenauigkeit einer Merit-Auswertung ist gemessen: `kMeritPrecision` = 1e−9.
- Referenzsysteme `m5/singlet_optim` und `m5/two_lens_gap` für die Abnahme von M5 (#167).
- `rtt-trace`: Pupillenverteilung `GaussPupil` (Gauß-Quadratur: Ringe nach Gauß-Legendre in
  ρ², gleichverteilte Arme) mit den Quadraturgewichten `gauss_pupil_weights`, auch in Python
  (`rt.trace.GaussPupil`). Spot, Pfad-Analysen und Ghost-Rangfolge lehnen sie ab, weil sie über
  ihre Strahlen ohne diese Gewichte mitteln (#168).
- `rtt-analysis`: `opd_points` gibt die OPD an den Punkten einer beliebigen Pupillenverteilung
  (auch `GaussPupil`) mit den Konventionen von `opd_map` zurück, ohne Statistik; `opd_map` und
  `opd_fan` rechnen ihre Punkte mit derselben Funktion (#168).
- `rtt-optim`: die Merit-Generatoren `rms_spot` und `rms_wavefront` mit Gauß-Quadratur in der
  Pupille (`rtt/optim/generators.hpp`); ihre Residuen stehen hinter denen der Operanden. Das
  Ergebnis von `optimize` hat eine Generatortabelle (gewichtetes RMS, Anteil, Strahlen) und
  meldet verlorene Strahlen mit `optim.rays_lost` (ADR 0030, Nachtrag #168).
- `rtt-compile`: `configuration_index(system, name)` und `compile(…, std::string_view
  configuration)`: Konfiguration per Name, ein unbekannter Name ist `config.unknown` wie ein
  ungültiger Index. `CompiledSystem::node_frames()`: für jeden Knoten (Baugruppe, Element,
  Fläche) das globale KS seines Bezugs und sein eigenes, damit eine GUI Knoten verschieben und
  absolute in relative Posen umrechnen kann (ADR 0028, Punkt 6) (#169).
- `rtt-py`: `rt.compile(…, configuration=)` und `rt.compile_with_ghosts(…, configuration=)` mit
  Index oder Name, `CompiledSystem.configuration`/`configuration_name`, `System.resolved()` (das
  System einer Konfiguration mit festen Zahlen), `System.locate_parameter()`,
  `rt.layout.node_frames()` und `rt.layout.reference_frame()`; Beispiel-Referenzsystem
  `tests/reference/m5/zoom.rtt.json` (Zoom mit zwei Konfigurationen, relativer Platzierung und
  abgeleiteter Zeile) (#169).
- Python: `rt.optim` mit `optimize` (neues System, RFC-6902-Patch für `Editor` mit Undo, Verlauf,
  Operanden-, Generator- und Variablentabelle; Abbruch als Status `CANCELLED`), `MeritFunction`,
  `variables`, `OptimizeOptions` und `OptimError`. Ergebnisformat `raytatouille-result` 0.1.7
  mit `OptimResult` (ohne das System, das sich aus dem Patch ergibt) und `MeritEvaluation`
  (Nachtrag ADR 0023). Beispiel `examples/python/optimize_singlet.py` (#169).
- Referenzdateien: `m5/singlet_optim` und `m5/two_lens_gap` tragen die Merit-Funktionen der
  M5-Abnahme im Abschnitt `optimization` (EFL 100 mm mit Gewicht 1e4 und `rms_spot`; EFL 55 mm
  und Fokus) (#169, #170).
- Abnahme M5 (`libs/rtt-optim/tests/test_m5_acceptance.cpp`, Tag `[m5]`) mit den
  Referenzsystemen `m5/singlet_solve` (Einzellinse auf minimalen RMS-Spot, die EFL von 100 mm
  hält die Parametertabelle exakt) und `m5/two_lens_gap` (Luftdicke aus der Gullstrand-Gleichung),
  Sollwerte unabhängig vom Optimierer, Toleranzen vorab hergeleitet (#170).
- Bekannte Grenze dokumentiert (ADR 0030, Nachtrag #170): Gleichheitsbedingungen als Operand mit
  großem Gewicht können `converged_step` weit vor dem Optimum ergeben; Bedingungen besser über
  die Parametertabelle halten (#196).
- `rtt-analysis`: Reports als Daten (`rtt/analysis/reports.hpp`): `raytrace_report` (Strahl ×
  Ereignis mit Ort und Richtung global und im Flächen-KS, OPL, Gewicht, Status; global bitgleich
  zu `RayPaths`), `system_report` (Systemangaben und paraxiale Prescription, ohne paraxiale
  Daten mit Warnung `report.paraxial_unavailable`) und `dimension_report` (Mittendicke,
  Randdicke beim größeren Halbdurchmesser, Halbdurchmesser und Durchmesser je Segment, aus der
  kompilierten Geometrie) (#177).
- Python: `rt.analysis.raytrace_report`, `system_report` und `dimension_report` mit den Klassen
  `RaytraceReport`, `SystemReport`, `DimensionReport` (Spalten als NumPy-Kopien) und
  `to_csv()` (`raytatouille.reports`; NaN als leeres Feld, Floats bitgleich zurücklesbar,
  Systemreport als `key,value`). Ergebnisformat `raytatouille-result` 0.1.6 mit den drei
  Reports (Nachtrag ADR 0023). Beispiel `examples/python/reports.py` (#177).

### Geändert
- Dateiformat: Schema 0.4.0 (ADR 0028, 0029). Dateien 0.1 bis 0.3 werden weiter gelesen und
  migriert; ein `pickup` fällt dabei weg, der Wert bleibt, mit der Warnung `io.pickup_dropped`.
  `rtt-io` hat dafür Überladungen von `parse_system` und `load_system` mit Warnliste;
  `rtt validate` und `rtt format` schreiben die Warnungen nach stderr, Python gibt sie beim Laden
  als `RaytatouilleWarning` aus (#162).

### Entfernt
- `rtt-model`, `rtt-py`: `Param::pickup` bzw. `Param.pickup` entfällt; an seine Stelle tritt die
  Bindung an eine Zeile der Parametertabelle (`Param::param`, ADR 0029). Pickups wurden nie
  ausgewertet (#162).

## [0.6.0] – M4 Multi-Path

### Hinzugefügt
- `rtt-analysis`: Pfadauswertung (`rtt/analysis/paths.hpp`): Transmission je Pfad
  (`path_transmission`) und OPL-Differenz zweier Pfade (`opl_difference`) für vorgegebene
  Startstrahlen, auch in gefalteten Systemen, oder über `make_rays` in rotationssymmetrischen;
  mit Verlustzählung und Abbruch/Fortschritt. Referenzdatei
  `tests/reference/m4/michelson_offset.rtt.json` (#122).
- `rtt-compile`: Ghost-Generator (`rtt/compile/ghosts.hpp`, ADR 0027): `ghost_paths` erzeugt
  aus einem Pfad alle Zweifach-Reflexions-Ghosts als explizite Pfade (N Refract-Ereignisse
  ergeben N(N − 1)/2), `compile_with_ghosts` kompiliert eine Kopie des Systems mit ihnen und
  nennt je Ghost Basispfad und Reflexionsflächen. Keine Formatänderung (#123).
- `rtt-analysis`: Ghost-Ranking (`rtt/analysis/ghosts.hpp`, Nachtrag zu ADR 0027):
  `ghost_ranking` verfolgt alle Ghosts eines Basispfads mit dessen Startstrahlen und sortiert
  sie nach der Bestrahlungsstärke am Bild relativ zum Nutzbild, mit Auflösungsgrenze des
  Detektors (Standard 5 µm); dazu paraxiale Fokuslage und Unschärfe je Ghost (#124).
- Dateiformat: Flächenfeld `diffraction_efficiency` (Leistungsanteil je Beugungsordnung, ADR 0025)
  mit Code `surface.efficiency_invalid`; Python `Surface.diffraction_efficiency` und
  `model.DiffractionEfficiency` (#125).
- `rtt-geom`: Phasenfunktionen der Phasenschichten (`rtt/geom/phase.hpp`, ADR 0025):
  `LinearGratingPhase` und `RadialPhasePolynomial` mit Phase in rad und Gradient in rad/mm,
  Summe der Schichten einer Fläche und `tangential_gradient` für die Projektion in die
  Tangentialebene, geprüft gegen Mansuripur (2007), Gl. (9)–(11) (#126).
- `rtt-trace`: neuer Strahlstatus `RayStatus::Evanescent` (ADR 0025, Punkt 7) für Beugungsordnungen
  ohne reelle Richtung, hinten an das Enum angehängt (`kRayStatusCount` = 8); in Python
  `RayStatus.EVANESCENT`. `TraceStats.rays` und `RayLosses.by_status` haben einen Eintrag mehr,
  Ergebnisformat 0.1.3 (verträglicher Zusatz, ADR 0023) (#127).
- `rtt-trace`: Beugungsordnungen an Flächen mit Phasenschicht (ADR 0025): lokale
  Gittergleichung für `refract`, `reflect` und `transmit` mit `order`, Status `Evanescent` für
  Ordnungen ohne reelle Richtung (Tir der Ordnung 0 zuerst), OPL-Beitrag m φ λ₀/(2π),
  Polarisation P = R(k₀ → k_m)·P₀, Effizienz je Ordnung (`diffraction_efficiency`) im Gewicht.
  `first_order` nimmt Phasenflächen mit Ordnung 0 an, und Ray Aiming geht durch solche Flächen
  vor der Blende (auch mit Effizienzen); für Ordnungen ≠ 0 braucht ein Pfad eigene Startstrahlen
  (ADR 0025, Punkt 4). Neues Referenzsystem `tests/reference/m4/grating_transmission.rtt.json` (#127).
- Dateiformat: einachsige Kristalle als Material `{"ordinary": …, "extraordinary": …}` und
  Elementfeld `optic_axis` (ADR 0026), mit den validate-Codes `crystal.*`; Python
  `Element.crystal`, `Element.optic_axis` und `model.CrystalMaterial` (#128).
- `rtt-material`: `UniaxialMaterial` für einachsige Kristalle aus zwei Materialien für n_O und
  n_E (ADR 0026) und `MaterialLibrary::resolve_uniaxial(ordinary, extraordinary)`, z. B. für das
  Katalogpaar `X` / `X-E`; Wellenlängenbereich als Schnittmenge beider Teile (#129).
- `rtt-polar`: Brechung in ein einachsiges Medium und aus ihm heraus (`rtt/polar/birefringence.hpp`,
  ADR 0026): Wellennormale, Energierichtung mit Walk-off, Brechzahl der o- und e-Mode nach Lam
  (2.11), (2.39), (2.41), Eigenpolarisationen und PRT-Matrizen beim Ein- und Austritt im
  Projektionsmodell von M4 (#130).
- `rtt-compile`: Kristallelemente kompilieren (ADR 0026): eigenes Medium je Kristall mit n_O, n_E
  und globaler optischer Achse, `CompiledEvent::crystal_mode`, Pfadregeln für `ordinary` und
  `extraordinary` mit den Codes `paths.crystal_mode_required`, `paths.mode_without_crystal`,
  `crystal.unsupported`, `crystal.interaction_unsupported` und `crystal.absorbing` (#131).
- `rtt-trace`: Strahlen durch einachsige Kristalle (ADR 0026): Eintritt mit `ordinary` oder
  `extraordinary`, Walk-off des e-Strahls entlang des Poynting-Vektors, optischer Weg nach Lam
  Gl. (2.17), Austritt mit `refract`, auch mit Beugungsordnung. `RayBatch` hat die Spalten
  `wave_x`, `wave_y`, `wave_z` (Wellennormale) und `mode_index`; ein Batch, der nur `dir` setzt,
  bleibt gültig. Abnahme: `tests/reference/m4/calcite_walkoff.rtt.json`. Grenze in M4: `first_order`
  und alles darauf (`make_rays` mit Ray Aiming, OPD, Komfortformen der Analysen) lehnen Pfade in
  einen Kristall ab; solche Pfade brauchen eigene Startstrahlen (#132).
- `rtt-py`: Pfadauswertung und Ghosts aus Python: `rt.analysis.path_transmission` und
  `rt.analysis.opl_difference` mit Startstrahlen (`start=`, auch für gefaltete Pfade) oder über
  `make_rays` (`field`, `wavelength`, `rays`, `aiming`), `rt.compile_with_ghosts`,
  `rt.ghost_paths` und `rt.analysis.ghost_ranking`; Ergebnisse `PathTransmission`,
  `PathOplDifference`, `GhostSystem`, `GhostRanking` mit Spalten als NumPy-Kopien, NaN für
  fehlende Diagnosewerte; Beispiel `examples/python/ghosts.py` (#133).
- Ergebnisformat `raytatouille-result` 0.1.4: `PathTransmission`, `PathOplDifference` und
  `GhostRanking` haben `to_dict()` und `to_json()` (ADR 0023, Nachtrag) (#133).
- `rtt-py`: Beugungsordnungen aus Python bitgleich zu C++ (Gitterbank `m4/grating_transmission`
  mit den Ordnungen −1, 0, +1 und der evaneszenten Ordnung +6, Reflexionsgitter,
  Beugungseffizienzen) und gegen die Gittergleichung geprüft; Beispiel
  `examples/python/grating_orders.py` (#134).
- `rtt-py`: einachsige Kristalle aus Python: `RayBatch.wave_x`/`wave_y`/`wave_z` und
  `mode_index` als beschreibbare NumPy-Ansichten, `CompiledMedium.is_crystal`,
  `reference_extraordinary`, `index_extraordinary` und `optic_axis`; Calcit-Platte bitgleich zu
  C++ und gegen die geschlossenen Formen geprüft; Beispiel
  `examples/python/calcite_double_image.py` (#134).
- Ergebnisformat `raytatouille-result` 0.1.5: `RayBatch` mit `wave_x`, `wave_y`, `wave_z` und
  `mode_index`; ältere Dateien bleiben gültig und laden mit wave = dir, mode_index = 0
  (ADR 0023, Nachtrag) (#134).
- Abnahme M4 Multi-Path (`libs/rtt-analysis/tests/test_m4_acceptance.cpp`, Tag `[m4]`):
  Michelson-Bilanz, Calcit-Walk-off (t·tan ρ), Gittergleichung mit Evaneszenz, Ghost-Ranking an
  zwei Platten und am Singlet sowie die erste
  Beugungsordnung der Feature-Tour gegen Mansuripur (7b), jeweils durch den Tracer mit
  Referenzsystem und analytischem Sollwert. Neue Referenzsysteme
  `tests/reference/m4/ghost_plates.rtt.json` und `ghost_singlet.rtt.json`; Python bitgleich zu C++
  für sie und für die Feature-Tour (#135).

### Geändert
- JSON-Schema: `weight` von Wellenlängen und Feldpunkten muss ≥ 0 sein, wie `validate` es schon
  verlangt; keine neue Schema-Version, weil das Modell unverändert bleibt (#35).
- `rtt-paraxial`: Ein Pfad gilt als afokal, wenn seine Brechkraft bis auf die Rundung null
  ist (|Φ| ≤ 16·N·u·S, S aus demselben y-nu-Trace in Beträgen), statt bei der festen Schwelle
  1e−14 /mm. Kleine, fast afokale Systeme werden damit nicht mehr fälschlich fokal, sehr
  schwache Linsen (EFL > 1e14 mm) nicht mehr fälschlich afokal (#35).
- Dateiformat: Schema 0.3.0 (ADR 0025, ADR 0026). Beugungsordnungen `order` an jedem Ereignis
  einer Fläche mit Phasenschicht; an Flächen ohne Phasenschicht meldet `validate` weiter
  `paths.order_not_allowed`. Dateien mit Schema 0.1 und 0.2 werden gelesen und migriert
  (`diffract` → `transmit` mit derselben Ordnung, die Medien bleiben gleich); `rtt format`
  schreibt sie als 0.3.0 (#125).
- `tests/reference/m0/feature_tour.rtt.json`: Die Beugungsordnungen an der Gitterfläche `G.S1` sind
  jetzt `refract` mit `order` statt `transmit` (ADR 0025, Punkt 4; Freigabe des Maintainers): Der
  Strahl tritt gebeugt in die Gitterplatte ein, statt außen zu bleiben (#135).

### Behoben
- AGF: Eine einzelne TD-Zeile mit mehr als 7 Werten ist jetzt ein `AgfError` mit Datei und Zeile,
  wie schon bei einer TD-Folgezeile; bisher scheiterte sie erst in `CatalogMaterial` ohne Ort
  (#35).

### Entfernt
- Ereignisart `diffract` (`EventKind::Diffract`, Python `EventKind.DIFFRACT`) entfernt; eine
  Beugungsordnung steht jetzt als `order` am Ereignis selbst (ADR 0025). Ältere Dateien lesen
  weiter über die Migration (#125).

## [0.5.0] – GUI-Grundlagen

### Hinzugefügt
- `rtt-material`: Materialbibliothek für eine GUI (#85, G9): `MaterialLibrary::catalogs()` und
  `catalog(name)` listen die geladenen AGF-Kataloge so, wie sie in der Datei stehen (NM-Extras
  status/exclude sub/melt freq, GC, ED, TD, MD, OD mit Resistenzklassen auch als Bereich „a-b“,
  IT); Katalog-Alias `add_catalog(path, name)` für gleichnamige Dateien; `add_catalog_text` lädt
  aus dem Speicher; `index_many` ist bitgleich zum skalaren `index`. Einheiten von ED, MD und IT
  belegt am SCHOTT-Datenblatt N-BK7 (`docs/quellen.md`).
- `rtt-py`: Modul `raytatouille.materials` mit `MaterialLibrary` (Unterklasse der C++-Bibliothek,
  `rt.MaterialLibrary`): `glasses(catalog)`, `glass(reference)` (`GlassInfo`, `ClassRange`,
  `ThermalData`, `MechanicalData`), `glass_map()` mit n_d/ν_d aus den NM-Datensätzen;
  `add_catalog(path, name=None)`, `add_catalog_text(data, name)`, `catalogs()`; `index()` nimmt
  auch NumPy-Arrays von Wellenlängen (bitgleich zum skalaren Aufruf) (#85).
- Stabile Diagnosecodes (ADR 0022, angenommen; #86):
  - Jede `Diagnostic` trägt einen Code in Punktnotation, z. B. `material.unknown`. Die Codes bleiben
    über Versionen gleich; Liste in `docs/diagnostics.md`.
  - Registry in der neuen header-only Bibliothek `rtt-diagnostics` (Schicht Basis). Ein nicht
    registrierter Code kompiliert nicht.
  - Python: `Diagnostic.code`, `CompileError.codes`, `rt.diagnostics.CODES`.
- Diagnosekanal (#86): `CompiledSystem::diagnostics()` hält die Warnungen von `validate()`. Python
  gibt sie zusätzlich als `rt.errors.RaytatouilleWarning` mit `code` und `location` aus.
- Fehlerorte (#86):
  - `CompiledSurface::location` (Python `CompiledSystem.surface_locations`) ist der JSON-Pointer
    jeder Fläche.
  - `ParaxialError` mit `surface` und `location`.
  - `AnalysisError` mit `surface`, `location`, `ray_status`, `field` und `wavelength` des verlorenen
    Strahls.
- `rtt::compile::NoStopError` mit `path_name` und `location` und die einzige Prüfung
  `rtt::compile::require_stop` (`rtt/compile/errors.hpp`). Python: `rt.NoStopError(ParaxialError,
  AnalysisError, ValueError)` (#86).
- `rtt-paraxial`: Prescription-Daten `prescription()` (`prescription.hpp`, G5).
  - Je Event Rand- und Hauptstrahl mit Höhe, Steigung und paraxialem Einfallswinkel sowie die
    Lagrange-Invariante.
  - Systemdaten: Gesamtlänge (bei Spiegeln abgewickelt), Objektabstand, paraxiales Arbeits-F/#,
    paraxiale bildseitige NA, Lagrange-Invariante und die First-Order-Daten.
  - Dieselben Strahlen wie `seidel()`. Ohne Blende oder Pupille sind die betroffenen Werte leer,
    ohne Fehler.
  - Quelle Greivenkamp, OPTI-502 Sec. 9 „Stops and Pupils“, in `docs/quellen.md`.
  - Python `rt.paraxial.prescription` mit NumPy-Arrays je Fläche (NaN für leere Werte), bitgleich
    gegen C++; Tabelle im Beispiel `examples/python/singlet.py` (#84).
- `rtt-trace`: Strahlpfad-Aufzeichnung für die GUI. `SequentialTracer::trace(..., RayPaths&,
  record_rays, max_recorded_rays)` zeichnet Position, Richtung, OPL, `weight` und Status vor dem
  ersten und nach jedem Ereignis auf; verlorene Strahlen sind über `count`, `lost_at` und NaN
  markiert. Ohne Aufzeichnung bleibt das Ergebnis bitgleich (Recorder-Policy), und der letzte
  gültige Slot ist bitgleich mit dem Endzustand. Strahlen werden über `record_rays` ausgewählt,
  ohne Auswahl höchstens `max_recorded_rays` (Standard 10 000), sonst ein Fehler mit dem
  Speicherbedarf (#80).
- `rtt-py`: `rt.trace.trace(..., record_path=True, record_rays=None, max_recorded_rays=10000)` gibt
  `(TraceStats, RayPaths)` zurück, mit NumPy-Views (N, S, 3) bzw. (N, S) ohne Kopie; bitgleich
  gegen C++; Beispiel `examples/python/ray_paths.py` (#80).
- `rtt-compile`: Geometrie-Export für das Layout (`rtt/compile/layout.hpp`).
  - `CompiledSystem::elements()` (Name, Art, Flächen, Medien, `segmented`).
  - `CompiledSurface::element`, `medium_front` und `medium_back`: in der Flächenreihenfolge des Elements, Regeln von ADR 0017.
  - `surface_sag` und `surface_normal`, vektorisiert, lokal oder global.
  - `surface_profile` in Schnittebenen parallel zur lokalen z-Achse, begrenzt durch die Apertur (der Ring ergibt zwei Stücke) und den Formbereich.
  - `element_outlines`: geschlossene Polygone der Glassegmente von Linsen und segmentierten Platten, Randkanten als Stufe (#81).
- `rtt-py`: Modul `rt.layout` mit `surfaces`, `elements`, `sag` und `normal` mit Broadcasting, `profile` und `outlines` (Schnittebene `"yz"`, `"xz"` oder Punkt und Normale); Beispiel `examples/python/layout.py` (Achromat) (#81).
- Tests aus dem Aufräumen: Der Trace lässt Feld, Pupillenkoordinaten und Wellenlänge jedes
  Strahls unverändert, auch bei verlorenen Strahlen. Die Aperturtypen `image_fnumber` und
  `object_na` sind von der Systemangabe bis zum gezielten und verfolgten Strahl geprüft (`object_na`
  paraxial gelesen, tan U = NA/n). Der Schwerpunkt des polychromatischen Spots ist mit
  dispersivem Glas als Σ w·S·c über die Wellenlängen geprüft. Der Brennpunkt der Parabel ist im
  Test hergeleitet (#35).
- `rtt-py`-Tests: Jeder Test läuft unter einem Watchdog (`faulthandler`, Standard 300 s,
  einstellbar mit `RTT_PY_TEST_TIMEOUT`, 0 schaltet ihn ab). Hängt ein Test, gibt der Watchdog die
  Tracebacks aller Threads aus und beendet den Lauf mit Status 1, auch wenn das GIL in C-Code
  gehalten wird, statt die CI bis zum Job-Limit zu blockieren. `rtt_py_pytest` setzt `MPLBACKEND=Agg` (#35).
- Lade-Warnungen der Glaskataloge (ADR 0022, Nachtrag ADR 0008):
  `rtt::material::LoadWarning{code, file, line, message}` in `AgfCatalog::warnings` und
  `MaterialLibrary::load_warnings()`; in Python `MaterialLibrary.load_warnings` und
  `RaytatouilleWarning` beim Laden; Codes `agf.duplicate_glass`, `agf.duplicate_glass_conflict`,
  `agf.preamble_skipped`, `agf.stray_line` (Erzeuger `agf`). `LoadWarning` hat `to_dict()` und
  `to_json()`; das Ergebnisformat `raytatouille-result` wird damit 0.1.1 (ADR 0023) (#71).
- Python liest den ganzen Modellbaum (ADR 0024): `System.root`, `paths`, `fields`, `aperture`
  und `object_space` liefern unveränderliche typisierte Kopien aus dem neuen Modul
  `raytatouille.model` (`Assembly`, `Element`, `Surface`, `Param`, `Pose`, Formen, Aperturen,
  Phasen, Interaktionen, `Path`, `Event` und die Aufzählungen). `Wavelength` hat `__eq__` und
  `__hash__`. Beispiel `examples/python/model_tree.py` (#82).
- `rtt-io`: Systeme mit JSON Patch (RFC 6902) ändern, mit inversen Patches für Undo (ADR 0024):
  `rtt::io::apply_patch(system, patch_json, EditCheck)` auf der Bearbeitungsform
  (`rtt::io::to_edit_json`: alle Werte geschrieben, jedes `Param` als Objekt). Die Operationen
  wendet `rtt-io` selbst an (`nlohmann::json::patch` weicht von RFC 6902 ab). Ein Patch gilt ganz
  oder gar nicht; abgelehnt wird er, wenn er Fehler von `validate()` hinzufügt (`NoNewErrors`).
  Fehler als `rtt::io::EditError` mit Code, Pointer und Operation; neue Codes `edit.*` mit
  Erzeuger `edit` (#82).
- Python ändert Systeme mit JSON Patch und Undo (ADR 0024):
  - `rt.Editor` mit `apply`, `set`, `insert`, `remove`, `move`, `undo` und `redo`; die History
    lässt sich als JSON exportieren und mit `Editor.from_history` wieder abspielen;
  - `rt.apply_patch` und `rt.apply_patch_with_inverse` als Skriptbefehle;
  - `rt.EditError` mit Code, Pointer, Operation und Diagnosen;
  - `System.to_dict()` (Bearbeitungsform), `json_at`, `locate_surface`, `locate_node`,
    `locate_path`;
  - Beispiel `examples/python/edit_undo.py` (#82).
- `rtt-trace`: Abbruch und Fortschritt für lange Rechnungen (`rtt/trace/run_control.hpp`):
  `CancelToken`, `RunControl` (Callback `progress`, Mindestabstand, Blockgröße), Exception
  `Cancelled`. Überladungen von `SequentialTracer::trace` und `make_rays` mit `RunControl`;
  Abbruch nach höchstens einem Block je Worker, Exceptions nur nach dem parallelen Teil.
  Ergebnisse bitgleich und unabhängig von Blockgröße und Threads (ADR 0004, Nachtrag) (#83).
- `rtt-analysis`: Überladungen mit `RunControl` für `spot`, `ray_fan`, `opd_map`, `opd_fan`,
  `distortion`, `field_curvature`, `longitudinal_colour` und `lateral_colour`; die alten
  Signaturen bleiben (#83).
- Benchmark `apps/rtt-bench` (Spot des Cooke-Tripletts mit 1027 Strahlen); in der CI mit
  Zeiten in der Job-Summary und einer Warnung über 30 ms, nie ein Fehler (#83).
- `rtt-py`: Abbruch und Fortschritt aus Python: `rt.CancelToken`, Schlüsselwortargumente
  `cancel=` und `progress=` (`progress(done, total, stage)`, Typ `rt.trace.ProgressCallback`)
  an `rt.trace.trace`, `rt.trace.make_rays` und den Analysen `spot`, `ray_fan`, `opd_map`,
  `opd_fan`, `distortion`, `field_curvature`, `longitudinal_colour` und `lateral_colour`;
  neue Exception `rt.errors.Cancelled`. Die Rechnung läuft ohne GIL, der Callback holt es
  sich; seine Exception wird weitergereicht (#83).
- Ergebnisformat `raytatouille-result` 0.1.0 (ADR 0023):
  - Alle Ergebnisobjekte der Python-API, auch die Geometrie (`SurfaceLayout`, `CompiledElement`),
    haben `to_dict()` und `to_json()`; `rt.results.load_json` liest die Daten bitgleich zurück
    (Arrays mit dtype und shape, NaN/±∞ als Zeichenketten, standardkonformes JSON). Die
    C++-Objekte werden nicht rekonstruiert.
  - JSON-Schema `schema/raytatouille-result.schema.json`, Beispiele je Typ unter
    `tests/reference/results/`, Beispielskript `examples/python/results.py` (#86).
- Strahlverluste als Daten: `SpotDiagram`, `RayFan`, `OpdMap` und `OpdFan` haben `losses`
  (`RayLosses`): gestartete Strahlen, Zählung je `RayStatus` und die Fläche, an der die meisten
  verlorenen Strahlen enden (#86).
- Warnungen der Analysen (ADR 0023): Feld `warnings` in denselben vier Ergebnissen, in Python
  zusätzlich als `RaytatouilleWarning`. `rays.lost`, wenn mehr Strahlen verloren gehen als
  `lost_warning_fraction` (Option, Standard 0,5); `stop.clips_beam`, wenn Strahlen an der Blende
  vignettiert werden. Neue compile-Warnung `stop.not_on_path`, wenn ein Pfad das Blendenelement
  nicht besucht (#86).
- Diagnose-Registry: `CodeInfo::producer` (validate, compile, analysis), in Python
  `rt.diagnostics.CODES[...].producer` (#86).
- Ergebnisformat `raytatouille-result` 0.1.2: `Prescription` (paraxiale Prescription-Daten, #84)
  hat `to_dict()` und `to_json()` wie die übrigen Ergebnistypen (ADR 0023) (#86).
- `rtt-trace`: Objektseitig telezentrische Systeme mit endlichem Objekt (Eintrittspupille im
  Unendlichen) lassen sich tracen.
  - Pupillenkoordinaten sind dann Objektraum-Steigungen, d ∝ (px·u_m, py·u_m, 1); der
    paraxiale Hauptstrahl läuft parallel zur Achse.
  - Beispiel `tests/reference/m1/telecentric_singlet.rtt.json`.
  - u_m = NA/n bei `object_na`, r_Blende/|s| bei `stop_size`; `entrance_pupil_diameter`,
    `image_fnumber` und Feldwinkel ergeben dort einen klaren Fehler.
  - Paraxiale Bildhöhen werden über den achsparallelen Hauptstrahl umgerechnet.
  - `rtt-analysis`: Verzeichnung und Bildfeldwölbung rechnen mit diesem Hauptstrahl; Spot,
    Fans und OPD laufen, solange die Austrittspupille endlich ist.
  - Reale Zielung: Die Schrittweite der Jacobi-Matrix hat eine Untergrenze von 1e−10 des
    Pupillenradius in Pupilleneinheiten (Nachtrag zu ADR 0007). So konvergiert sie auch bei
    sehr weit entfernter EP; bestehende Ergebnisse bleiben bitgleich (#96).
- `rtt-analysis`: OPD bei Austrittspupille im Unendlichen (bild- bzw. beidseitig
  telezentrisch): Referenz ist der Grenzfall R → ∞ der Referenzsphäre um den
  Hauptstrahl-Bildpunkt, `ReferenceSphere::radius` = +∞; OPD-Fächer und -Karte laufen,
  stetig zum endlichen Fall. Referenzsystem `tests/reference/m2/telecentric_4f.rtt.json`
  (4f-Relais aus zwei Descartes-Linsen) (#102).
- `rtt-py`: `rt.trace.make_rays(..., threads=)` begrenzt die Worker-Threads der jetzt parallelen
  Strahlzielung wie bei `rt.trace.trace`. Die Strahlen sind für jede Thread-Anzahl bitgleich
  (#119).

### Geändert
- `rtt-material`: Die AGF-Datensätze NM-Extras, MD, OD und IT werden jetzt streng gelesen statt
  übersprungen: eine falsche Feldanzahl oder ein unbekanntes Token in GC, OD, MD, IT oder den
  NM-Extras ist jetzt ein `AgfError` mit Zeile; nur die Platzhalter der Herstellerdateien (`_`, `-`)
  gelten als „nicht vorhanden“, die melt freq wird als ganze Zahl wie geschrieben gespeichert
  (Nachtrag ADR 0008). Geprüft und weiter ladbar: HOYA, OHARA, Sumita, CDGM, SCHOTT (aktuell und
  IRG), LightPath sowie weitere ältere Kataloge der Zemax-Verteilung; NIKON-HIKARI scheitert wie
  vorher an #71 (#85).
- `rtt validate` und `to_string(Diagnostic)` schreiben den Code mit: `error [code] /pointer:
  Meldung`. Ebenso die Meldung von `CompileError`. Die Exit-Codes bleiben (#86).
- **C++:** Ein Pfad ohne Blende wirft jetzt überall `rtt::compile::NoStopError` (ein
  `std::invalid_argument`) statt `ParaxialError` (`seidel()`) bzw. `AnalysisError` (OPD). Wer nur
  diese Typen fängt, fängt den Fall nicht mehr. Strahlquellen, Spot und Fächer warfen schon
  `std::invalid_argument`. In Python fangen bestehende `except ParaxialError`, `AnalysisError` und
  `ValueError` den Fall weiter, weil `NoStopError` von allen dreien erbt (#86).
- `compile()` verwirft die Warnungen von `validate()` nicht mehr (#86).
- `rtt-polar`: `prt_matrix()` und `geometric_transform()` bilden die Außenprodukte elementweise
  statt als Eigen-Lazy-Ausdruck, mit bitgleichen Ergebnissen. Die falsche GCC-Warnung
  `-Wnull-dereference` bei `-O2` tritt damit nicht mehr auf, und die Unterdrückung in `rtt-py`
  (Hilfsdatei `polar_matrix`) ist entfernt (#35).
- `rtt-material`: NIKON-HIKARI_201911 und die älteren Kataloge des Pakets ZemaxGlass laden jetzt,
  mit Lade-Warnung statt `AgfError`: identische doppelte Gläser werden zusammengelegt, verschiedene
  machen das Glas mehrdeutig (`UnknownMaterial` mit Alias-Hinweis), Textzeilen vor dem ersten
  Datensatz und ein einzelnes Wort vor dem nächsten NM werden übersprungen. Echte Datenfehler
  alter Kopien bleiben `AgfError` (#71).
- **C++:** `rtt::diagnostics::CodeInfo` hat das neue Feld `producer` zwischen `severity` und
  `summary`; eine Brace-Initialisierung von `CodeInfo` außerhalb der Registry muss angepasst
  werden (ADR 0023, #86).
- `compile()` gibt die neue Warnung `stop.not_on_path` aus; Spot, Fächer und OPD haben die
  Option `lost_warning_fraction` (in Python der Parameter gleichen Namens) (#86).
- `rtt-trace`: Pupillenkoordinaten sind an der Referenzwellenlänge orientiert (präzisiert
  #93). Liegt bei endlichem Objekt die EP einer Wellenlänge auf der anderen Seite des Objekts als
  die der Referenzwellenlänge, wird (px, py) gespiegelt verwendet, sodass ein Pupillenpunkt für
  jede Wellenlänge dieselbe Blendenseite meint; Fächer und OPD-Karten bleiben über λ
  vergleichbar. Betrifft nur Systeme mit Seitenwechsel der EP über λ (seit #93 möglich); sonst
  bitgleich (#96).
- `rtt-analysis`: Die OPL bis zur Referenzsphäre wird auslöschungsfrei gerechnet (der
  gemeinsame Term |n′|R entfällt). Bei sehr weit entfernter Austrittspupille war die OPD
  vorher durch Rundung unbrauchbar; bei bestehenden Systemen ändern sich die Werte nur in der
  Rundung (#102).
- `rtt-trace`: `make_rays` zielt die Strahlen parallel (oneTBB), mit denselben
  Zerlegungsregeln wie der Tracer, auch mit Abbruch und Fortschritt. Die Ergebnisse bleiben
  bitgleich und hängen nicht von der Thread-Anzahl ab. Ein Spot des Cooke-Tripletts mit 1027
  Strahlen dauert mit 12 Threads etwa 5 ms statt 20 ms (ADR 0004, Nachtrag) (#119).

### Behoben
- `rtt-trace`: Bei endlichem Objekt und virtueller Eintrittspupille hinter dem Objekt
  (z_EP < z_Objekt, z. B. Blende hinter dem hinteren Brennpunkt der Gruppe davor wie bei
  Mikroskopobjektiven mit Tubuslinse) starteten alle Strahlen in −z und gingen verloren.
  - Jetzt läuft der Strahl auf der Geraden durch Objektpunkt und EP-Punkt ins System, also
    in +z.
  - Die Zuordnung Pupillenkoordinate → Blendenpunkt, die reale Zielung und die
    OPD-Referenzsphäre bleiben unverändert.
  - Damit gilt auch die Feldwinkel-Konvention aus #8 (Hauptstrahl steigt bei θ_y > 0 in +y)
    für diesen Fall.
  - Für z_EP > z_Objekt sind die Startrichtungen bitgleich zu vorher (#93).
- `rtt-paraxial`: `seidel()` und `prescription()` rechnen paraxiale Bildhöhen und Feldwinkel bei
  endlichem Objekt jetzt wie `rtt-trace` bei der Referenzwellenlänge in den Hauptstrahl um, statt
  bei der übergebenen Wellenlänge. Bei einer anderen Wellenlänge als der Referenz stimmt der
  Hauptstrahl damit mit dem paraxial gezielten Strahl von `make_rays` überein; bei der
  Referenzwellenlänge ändert sich nichts (#35).
- `rtt-io`: Eine ganze Zahl außerhalb von `int` (z. B. `order` = 4294967296) ist ein
  `ParseError` mit Pointer statt still abgeschnitten (ADR 0008); das JSON-Schema nennt die
  Grenzen bei `order` (#35).
- Doku: `object_na` wird paraxial gelesen, die Randstrahlsteigung vom axialen Objektpunkt ist
  u = NA / n (Greivenkamp, OPTI-502, S. 9-34), in `system.hpp`, `docs/dateiformat.md` und im
  Python-Docstring von `SystemApertureType`; `docs/dateiformat.md` nennt jetzt Bedeutung und
  Einheit aller Aperturtypen (#35).
- `rtt-io`: Der JSON-Pointer eines `ParseError` maskiert `~` und `/` in Schlüsseln nach RFC 6901
  (`~0`, `~1`), z. B. bei einem unbekannten Schlüssel `a/b` (#82).

## [0.4.0] – M3 Polarisation

### Hinzugefügt
- Abnahme M3 (`libs/rtt-analysis/tests/test_m3_acceptance.cpp`): die M3-Zeilen der Tabelle
  „Validierung und Tests“ Ende zu Ende durch den Tracer mit konventionsfreien Größen: Fresnel an
  N-BK7 und Brewster, Totalreflexion (Grenzwinkel auf 1e−12 in ξ, s/p-Phasensprung),
  λ/4-AR aus MgF₂, verlustfreier Schichtstapel R + T = 1, Malus, λ/4 unter 45° (mit Händigkeit),
  λ/2 unter θ, Metallspiegel unter 45° als ellipsometrisches Verhältnis gegen den idealen Leiter
  (Testmetall ñ = 1,2 + 7,26i), Metall-Periskop und Fresnel-Rhombus. Referenzsysteme unter
  `tests/reference/m3/`, Testkatalog `tests/catalogs/coatings/m3.json` (#63).
- `rtt-polar` (neue Bibliothek, Schicht Physik, nur `rtt-math`): Fresnel-Amplituden r_s, r_p, t_s, t_p
  mit Phase für komplexe Indizes ñ = n + iκ, inklusive Totalreflexion (`fresnel`, kanonische Eingabe
  ξ = Re(ñ_i) sin θ_i; `fresnel_at_angle` für nicht absorbierende Einfallsmedien), Reflexions- und Transmissionsgrade (`fresnel_power`), Normalkomponente mit
  festem Wurzelzweig, Diattenuation und Phasendifferenz Δ; geprüfte Varianten `fresnel_checked`
  und `fresnel_power_checked`. Konvention (Convention A, p = k × s) mit Begründung über den
  idealen Leiter in `docs/architecture.md`; Quelle Byrnes, arXiv:1603.02720 (#56).
- `rtt-coating` (neue Bibliothek, Schicht Physik): Transfermatrix-Methode für Schichtsysteme mit
  komplexen Indizes nach Byrnes (arXiv:1603.02720), Amplituden r_s, r_p, t_s, t_p in der Basis
  [s, p, k] von `rtt-polar` (Convention A, r_p = −r_s bei senkrechtem Einfall), Leistungen R, T, A;
  Winkel als Tangentialinvariante ξ = n sinθ; Dicke in µm oder als QWOT; ideale Coatings ohne
  Retardance (AR, Strahlteiler, Spiegel r_s = −1, r_p = +1) und tabellierte Coatings (bilinear über
  Winkel und Wellenlänge). Konvention „Polarisation und Fresnel“ aus #56, Quelle Byrnes ergänzt
  in `docs/quellen.md` (#58).
- `rtt-polar`: 3D-Polarisations-Raytracing-Matrix P = O_out·diag(a_s, a_p, 1)·O_inᵀ (`prt_basis`,
  `prt_matrix`) mit deterministischer s-Richtung bei senkrechtem Einfall, geometrische Transformation
  Q (`geometric_transform`), Diattenuation aus den Singulärwerten des Transversalanteils und
  Retardance über die Polarzerlegung, gesamt und physikalisch (Q⁻¹P); Golden-Test nach Lam
  (drei Prismen); Quelle Lam, Dissertation Arizona (#57).
- `rtt-coating`: Coating-Kataloge als eigene JSON-Dateien (ADR 0019, Format
  `raytatouille-coatings` 0.1.0, `schema/raytatouille-coatings.schema.json` mit pytest):
  `CoatingDesign` mit Schichten (Materialverweis, `thickness_um` oder `qwot`) und
  Designwellenlänge, strenger Parser mit Datei und JSON-Pointer, `CoatingLibrary` mit
  `add_catalog` (Datei oder Verzeichnis, alles oder nichts) und `resolve("CATALOG:NAME")`;
  Demo-Katalog `tests/catalogs/coatings/demo.json` (#59).
- `rtt-compile`: `compile(system, materials, coatings)` löst `CoatingRef` auf, wertet die
  Schichten je Systemwellenlänge aus (`CompiledSystem::coatings()`) und legt das Substrat je
  Fläche fest (`CompiledSurface::coating`); Kompilierfehler mit Pointer für unbekannte
  Coatings und Schichtmaterialien, Wellenlängenbereiche und mehrdeutige Substratseiten.
  Beispiel `tests/reference/m3/ar_singlet.rtt.json` (#59).
- `rtt-polar`: ideale Elemente (`ideal.hpp`): allgemeine Jones-Matrix in 3D eingebettet,
  linearer Polarisator mit Extinktionsverhältnis als Leistung, linearer und zirkularer Retarder mit
  symmetrischer Phase ±δ/2, Stokes-Parameter; Händigkeit und S3-Vorzeichen nach Lam (Tab. 2.1)
  in `docs/architecture.md`; geprüfte Varianten mit `std::invalid_argument` (#60).
- `rtt-json` (neue header-only Bibliothek, Schicht Basis, nur nlohmann-json): `parse_strict` mit
  `StrictParseError { pointer, message }` als gemeinsamer strikter JSON-Leser von `rtt-io` und
  `rtt-coating` (ADR 0020, #68).
- `rtt-material`: AGF-Formeln 6 (Sellmeier 3, K₁ L₁ … K₄ L₄), 12 (Extended 2, a₀ … a₆; a₇ ≠ 0 bleibt
  ein Fehler) und 13 (Extended 3, a₀ … a₈); Reihenfolge belegt an N(d) und V(d) des freien
  NIKON-HIKARI-Katalogs. Neue Formeln `Extended2Coefficients` und `Extended3Coefficients`. CD- und
  TD-Datensätze dürfen auf Folgezeilen umbrechen, die mit einer Zahl beginnen; CD-Werte jenseits
  der von der Formel genutzten Positionen müssen 0 sein (Formeln 1, 2, 6, 12, 13). Testkatalog
  `tests/catalogs/nikon/nikon-hikari.agf`. Formeln 3, 4, 5, 7–11 bleiben unbelegt und ein klarer
  Fehler; die vollständige NIKON-HIKARI_201911.AGF lädt wegen doppelter Glasnamen noch nicht (#42).
- `rtt-trace`: Interaktionen wirken auf `prt` und `weight` (ADR 0021): Fresnel mit komplexen
  Indizes, ideale Elemente (Spiegel, AR, Strahlteiler, Polarisator, Retarder), Coatings aus dem
  Katalog (umgekehrter Stapel aus dem Substrat), Absorber und Volumenabsorption
  exp(−4πκt/λ). P ist leistungsnormiert (|P E|² = Leistungsanteil), `weight` ist die Leistung
  für eine unpolarisierte Quelle; Beispiel `tests/reference/m3/absorbing_ar_plate.rtt.json`. `apply_event` und `sequential_step` nehmen `EventMedia`
  (komplexe Indizes, Wellenlänge, Schichten); die Formen mit reellen Indizes bleiben (#61).
- `rtt-polar`: leistungsnormierte Grenzflächen-PRT-Matrizen (`interface.hpp`:
  `fresnel_prt`, `interface_prt`, `transmission_power_factors`, `tangential_invariant`) (#61).
- `rtt-compile`: `CompiledEvent::medium_beyond` (Medium hinter der Fläche, auch bei Reflect),
  `CompiledEvent::from_inside` (Strahl kommt aus dem Element, bei Coatings die Substratseite) und
  `CompiledSurface::ideal_axis` (Achse von Polarisator und Retarder global) (#61).
- `rtt-py`: Coatings und Polarisation in Python.
  - `rt.CoatingLibrary` (`add_catalog`, `in`), `rt.compile(system, materials=None,
    coatings=None)` und `rt.CoatingCatalogError`.
  - Neues Modul `rt.polar` mit `initial_directions`, `transverse_polarization`, `transmission`,
    `diattenuation`, `retardance` und `stokes` für eine verfolgte `RayBatch`, dazu
    Einzelmatrix-Funktionen (`prt_matrix`, `geometric_transform`, `diattenuation`, `retardance`,
    `physical_retardance`, `stokes`).
  - Docstrings von `prt` und `weight` nach ADR 0021.
  - Bitgleich gegen C++ mit fünf neuen Fällen.
  - Referenz `tests/reference/m3/polarizer_qwp.rtt.json` und Beispiel
    `examples/python/polarization.py` (#62).

### Geändert
- `rtt-analysis`: Spot-Gewichte enthalten jetzt die Fresnel-Verluste der Strahlen; gewichtete
  Statistiken unvergüteter Systeme verschieben sich leicht (Cooke-Triplett relativ bis 2,8·10⁻³)
  (#61).
- `rtt-compile`: `compile(system, materials)` ohne Coating-Bibliothek meldet für `CoatingRef` jetzt
  einen `CompileError` (bisher ignoriert); `rt.compile` nimmt seit #62 eine `CoatingLibrary`
  (#59, ADR 0019).
- `rtt-io`, `rtt-coating`: Doppelte JSON-Schlüssel auf jeder Ebene sind ein Fehler mit Pointer auf
  das zweite Vorkommen (bisher galt still der letzte Wert); betrifft `rtt validate`,
  `rt.System.from_json` und Coating-Kataloge (Nachtrag ADR 0008, #68).
- `rtt-polar`: Doku von `diattenuation()`: Für das leistungsnormierte P des Tracers ist sie die
  Leistungs-Diattenuation (ADR 0021, #62).

### Behoben
- `rtt-trace`: Beim Cooke-Triplet warfen Feld 1 (und `spot()`) „no start plane before surface 'L2.S1'“.
  Die Schranke für die Startebene konvergiert dort nur linear und war nach 50 Runden nicht fertig;
  jetzt gilt dann das Minimum über die Kreisscheibe mit dem Außenradius der Apertur bzw. dem
  Formgebiet der Fläche. Ein Fehler bleibt nur bei unbegrenzten Flächen ohne Apertur oder mit einer
  Apertur ab 1 km (#72).
- `rtt-io`: Eine Zahl jenseits des `double`-Bereichs (z. B. `1e400`) ergibt einen `ParseError`
  statt einer unübersetzten `nlohmann::json::out_of_range` (#68).

## [0.3.0] – M2 Materialien, Analyse

### Hinzugefügt
- `rtt-material`: Dispersionsformeln Schott, Sellmeier 1–5, Herzberger, Conrady und Cauchy als
  Funktions-Templates über `Real` mit `DispersionMaterial`; `TabulatedMaterial` (n und κ linear in
  λ); `MaterialLibrary::add` registriert Materialien unter einem Namen. Quellen in
  `docs/quellen.md` (#23).
- `rtt-material`: Import von Glaskatalogen im AGF-Format (`MaterialLibrary::add_catalog` für Datei
  oder Verzeichnis, Katalogname = Dateiname in Großbuchstaben, Verweise `KATALOG:NAME`);
  UTF-16LE mit BOM und ANSI/UTF-8, Fehler mit Datei und Zeile; Datensätze NM, CD, LD, TD, ED;
  Formelnummern 1 (Schott) und 2 (Sellmeier 1), andere mit klarem Fehler (#42). Testkatalog
  `tests/catalogs/schott.agf` mit N-BK7 und F2 aus dem freien SCHOTT-Katalog (#24).
- `rtt-analysis` (neue Bibliothek, Schicht Auswertung): Spot-Diagramm je Feld und Wellenlänge
  oder polychromatisch mit den Wellenlängengewichten des Modells (Schwerpunkt, RMS und GEO um
  Schwerpunkt und Hauptstrahl, Anteil vignettierter Strahlen) und Ray Fans tangential/sagittal
  relativ zum Hauptstrahl der Referenzwellenlänge; Datenobjekte, keine Plots. Referenzsystem
  `tests/reference/m2/paraboloid_stop.rtt.json` (#28).
- `rtt-compile`: `CompiledSystem::wavelength_weights()` mit den Wellenlängengewichten des
  Modells (#28).
- `rtt-paraxial`: Seidel-Summen S_I–S_V pro Fläche und für den Pfad aus paraxialem Rand- und
  Hauptstrahl (`seidel()`, `surface_seidel()`), mit Beiträgen von Konik und A4 und den chromatischen
  Termen C_L, C_T für ein wählbares Wellenlängenpaar; Quellen (Sasian, OPTI 517/518; arXiv:2203.02302,
  arXiv:2202.11378) in `docs/quellen.md` (#30).
- `rtt-analysis`: OPD gegen die Referenzsphäre (Zentrum am Hauptstrahl der Referenzwellenlänge,
  Radius bis zur paraxialen Austrittspupille) als Karte über die Pupille und als Fans, in Wellen
  bei der Referenzwellenlänge, mit RMS (ohne Piston) und PV; Vorzeichen nach Wyant & Creath
  (W > 0 voreilend) (#29).
- `rtt-material`: Ciddor-Luft `ciddor_air_index` und `AirMaterial` (`rtt/material/air.hpp`),
  Schott-Temperaturmodell `schott_delta_n_abs` (`rtt/material/thermal.hpp`), beide als
  Templates über `Real`; Quellen NIST (Gl. A21–A41) und SCHOTT TIE-19 in `docs/quellen.md` (#25).
- `rtt-trace`: `aim_ray` für Feldwerte außerhalb der Feldliste des Modells (für Feldverläufe,
  #31).
- `rtt-analysis`: Verzeichnung (real gegen paraxial in der Ebene des Bildflächenscheitels),
  sagittale und tangentiale Bildfeldwölbung (Nachbarstrahlen, O(δ²)), Farblängsfehler paraxial
  und real für ein Wellenlängenpaar, Farbquerfehler als Hauptstrahl je Wellenlänge; Feldverläufe
  über das relative Feld (#31).
- `rtt-py` (neue Bibliothek, Schicht Schnittstellen): Python-Paket `raytatouille` mit nanobind
  (ADR 0002) und scikit-build-core: `load`, `save`, `validate`, `System` (Name und Umgebung
  änderbar), `MaterialLibrary` (Kataloge, `index`), `compile`, `paraxial.first_order` und
  `trace` (`make_rays` mit allen Pupillenverteilungen, `trace` mit `threads`); `RayBatch`-Spalten
  als NumPy-Views ohne Kopie, die den Batch am Leben halten; C++-Fehler als Klassen aus
  `raytatouille.errors`; generierte Typ-Stubs. pytest mit Roundtrip Datei → Python → Datei und
  bitgleichem Vergleich mit C++ (`rtt_py_reference`, 1 und 4 Threads), mypy --strict; Presets
  `ci-linux-python` und `ci-windows-python`, CI-Job „Python“ (#32).
- ADR 0018: Python-Build- und Testwerkzeuge über `pyproject.toml` statt vcpkg; AGENTS.md
  Regel 4 verweist darauf (#32).
- `rtt-py`: Analysen aus Python (`raytatouille.analysis`): Spot-Diagramm, Ray Fans, OPD-Karte
  und -Fans, Farblängs- und Farbquerfehler, Verzeichnung und Bildfeldwölbung (Verlauf und
  einzelner Feldwert) sowie Seidel-Summen (`rt.paraxial.seidel`, Alias `rt.analysis.seidel`);
  `System` oder `CompiledSystem` als erstes Argument, Kurzform für Pupillenverteilungen wie
  `rays="hexapolar:12"`, `threads`; Ergebnislisten als read-only NumPy-Kopien; `rt.Field`;
  `AnalysisError`. Plots in `raytatouille.plot` mit optionalem matplotlib (`raytatouille[plot]`,
  Nachtrag zu ADR 0018). Bitgleiche Tests gegen C++ für jede Analyse, auch mit Vignettierung;
  Beispiel `examples/python/analysis.py` (#33).
- Abnahmetests M2 (`rtt-analysis`, `test_m2_acceptance.cpp`, Tag `[m2]`, #34):
  - Plankonvexlinse: S_I gleich Fit an reale Strahlen (Querabweichung und OPD), relativ 1e−3.
  - Achromat: realer Farblängsfehler gegen einen unabhängigen meridionalen Realstrahl; C_L gegen
    die paraxiale Farbe eines engen Wellenlängenpaars.
  - Cooke-Triplet als Golden-Test nach Sasian (OPTI 517 L20), verglichen mit ray-optics
    (erste Ordnung, Seidel je Fläche, 36 reale Strahlen) und Sasian.
  - Neues Referenzsystem `tests/reference/m2/cooke_triplet.rtt.json`, Glaskatalog
    `tests/catalogs/m2/schott.agf` (N-LAK9, N-SF5). Quellen in `docs/quellen.md`.

### Geändert
- `cmake`: `rtt_add_test` setzt unter MinGW den `PATH` für Testerkennung und Testläufe auf das
  Compiler-Verzeichnis (`DL_PATHS`); `ctest` startet GCC/MSYS2-Tests damit unabhängig von der
  Shell (Git Bash brachte eine falsche `libstdc++-6.dll` mit) (#47).
- `rtt-material`: `Material::index(wavelength_um, temperature_c, pressure_atm)` mit Luftdruck
  (ADR 0014, Punkt 3) und `wavelength_range_um()`; `rtt-compile` übergibt
  `environment.pressure_atm` und meldet Systemwellenlängen außerhalb des gültigen Bereichs eines
  benutzten Mediums als `CompileError` mit JSON-Pointer (#23).
- Dateiformat Schema 0.2.0: `Lens` und `Plate` mit N Flächen tragen ein Material je Segment
  (Segment i zwischen Fläche i und i + 1); `"material"` ist ein String (Kurzform für alle
  Segmente) oder ein Array mit N − 1 Einträgen. `rtt-model`: `Element::segment_materials`,
  `Element::segment_material(i)` und Validierung der Listenlänge mit JSON-Pointer; `rtt-io` liest
  und schreibt beide Formen bitgleich und migriert Dateien mit Schema 0.1; JSON-Schema angepasst;
  Referenzdateien mit `rtt format` neu geschrieben; ADR 0017; neues Beispiel
  `tests/reference/m2/achromat.rtt.json` (#26).
- `rtt-compile`: Kittglieder auf automatischen und expliziten Pfaden. Kurzform und Materialliste
  werden ausgewertet, Fehlerorte zeigen auf den Listeneintrag (`.../material/<i>`). Die Regel für
  brechende Events hängt nur vom Element ab: `Lens` (einheitlich oder gemischt) und `Plate` mit
  verschiedenen Segmentmaterialien folgen der Segmentregel (`Refract` an Fläche i: aus Segment
  i − 1 ins Segment i bzw. zurück, an der ersten und letzten Fläche ins Umgebungsmedium); eine
  `Plate` mit einheitlichem Material behält die Umschaltregel innen ↔ Umgebung an jeder Fläche.
  Der `CompileError` für eine `Lens` mit mehr als 2 Flächen auf dem automatischen Pfad entfällt;
  neu ist ein `CompileError` für eine einheitliche `Plate` mit mehr als 2 Flächen auf dem
  automatischen Pfad und, unter der Segmentregel, für eine innere Fläche zwischen verschiedenen
  Materialien, die ein Pfad von außen erreicht. Festgelegt: Elemente schachteln nicht (Element B
  betreten, während der Strahl in A ist, verlässt A) (#27).
- `rtt-model`: Test, dass ein `ThinElement` keine Materialliste annimmt (#26).
- `rtt-material`: `AIR` ist trockene Luft nach Ciddor (0 % Feuchte, 450 ppm CO₂) bei Temperatur
  und Druck des Systems statt n = 1; Katalogglas liefert die absolute Brechzahl (Daten relativ zu
  Luft bei T_ref und 1 atm, Wellenlänge in Luft) mit dn/dT nach SCHOTT TIE-19. Für Systeme in
  `AIR` sind EFL = 1/Φ und die EPD aus `image_fnumber` damit um den Faktor 1/n_Luft kleiner als
  in M1 (`docs/architecture.md`, Engine 1). Tests, deren Sollwerte für n_außen = 1 gelten, laufen
  in `VACUUM`; der Achromat-Test aus #41 bleibt in `AIR` und vergleicht f′ = n_Luft/Φ mit den
  Designwerten (#25).

### Behoben
- `rtt-trace`: Feldwerte werden bei der Referenzwellenlänge in Richtung bzw. Objektpunkt
  umgerechnet. Bisher geschah das je Strahl-Wellenlänge, sodass bei paraxialer Bildhöhe und bei
  Winkelfeldern mit endlichem Objekt jede Farbe einen anderen Feldpunkt bekam (Farbquerfehler,
  polychromatischer Spot). Fehler aus #8, gefunden in #31.
- `rtt-trace`: Aperturränder sind inklusiv mit `kApertureTolerance` = 1e−9 mm (= Aiming-Toleranz),
  außen wie innen. Randstrahlen mit |p| = 1, die exakt auf den Blendenrand gezielt werden, wurden
  bisher durch Rundung teils als vignettiert markiert (am Referenz-Singlet 7 von 36 je Feld).

## [0.2.0] – M1 Sequenzieller Kern

### Dokumentation
- `docs/quellen.md`: geprüfte Quellen mit Gleichungsnummern; Regel 6 in `AGENTS.md`, Reviewer und PR-Vorlage verweisen darauf.

### Geändert
- `rtt::math::Real` umfasst nur noch `double` (ADR 0015); der `float`-Test in `rtt-geom` entfällt.

### Hinzugefügt
- Anleitung `docs/agenten.md` und Review-Subagent `.claude/agents/physik-reviewer.md`.
- `rtt-geom`: `Shape<T>`-Schnittstelle, `Plane<T>` und `Conic<T>` (Sag, Gradient, Definitionsbereich)
  sowie analytischer Strahlschnitt mit Status `Missed` statt NaN (#3).
- `rtt-material`: Schnittstelle `Material` (komplexer Index n + iκ über Vakuumwellenlänge in µm
  und Temperatur in °C) und thread-sichere `MaterialLibrary` mit den Verweisen `VACUUM`, `AIR`
  (vorläufig n = 1), `CONST:<n>` und `CONST:<n>,<kappa>`; Kataloge folgen in M2 (#2).
- ADR 0014: Laufzeit-Interface für Materialien in `double`; Schnitt-ε = 1e−9 mm in `docs/architecture.md`.
- `rtt-geom`: gerade Asphäre `EvenAsphere<T>` und allgemeiner Newton-Schnitt für beliebige
  `Shape<T>` (Start an der Basis-Konik, Toleranz 1e−12 mm oder Rundungsgrenze des Schritts,
  höchstens 30 Schritte, Status `NoConvergence`, Iterationszahl im Ergebnis) (#4).
- `rtt-geom`: Quelle der Konik-Sag-Formel ist Forbes, Opt. Express 19(10) (2011), Gl. (2.1);
  Begründung der stabilen Form im Kommentar (#13).
- `rtt-compile`: `compile()` erzeugt ein unveränderliches `CompiledSystem` (globale Flächenlagen,
  Formen `Plane`/`Conic`, Medien je Wellenlänge, Pfade mit Medium vor und nach jedem Event,
  automatische Pfade) mit `CompileError` samt JSON-Pointer. Referenzsystem
  `tests/reference/m1/singlet_const.rtt.json` (#5).
- `rtt-trace`: `RayBatch` als Structure-of-Arrays (#5).
- ADR 0016: `CompiledSystem` in eigener Bibliothek `rtt-compile`; feste Reihenfolge
  `rtt-compile` < `rtt-paraxial` < `rtt-trace` in der Schicht Tracing.
- `rtt-trace`: sequenzieller Tracer `SequentialTracer` aus pfadunabhängigen Bausteinen
  `intersect_surface()`, `inside_aperture()` und `apply_event(ray, hit, kind)` (Schnitt im lokalen
  KS, Aperturen → `Vignetted` im sequenziellen Schritt, vektorielle Brechung und Reflexion, TIR → `Tir`,
  `Absorber` → `Absorbed`, M4-Events → `EventImpossible`, OPL mit Re(n)), `TraceStats` je Status,
  Parallelisierung mit oneTBB (`static_partitioner`, bitgleich zu einem Thread). Referenzsystem
  `tests/reference/m1/paraboloid_mirror.rtt.json` (#6).
- `rtt-compile`: `EvenAsphere` in `CompiledShape`; Mangin-Spiegel auf dem automatischen Pfad
  ergibt einen `CompileError` (#6).
- Quelle für Brechung und Reflexion in Vektorform: de Greve, „Reflections and Refractions in Ray
  Tracing“ (2006), Gl. (13), (22)–(25), Abschnitt 6; Born & Wolf §3.2.2 als ergänzende Angabe (#19).
- `rtt-paraxial`: y-nu-Trace (`trace_ray`) und Daten erster Ordnung (`first_order`): EFL, vordere
  und hintere Brennweite, BFL, FFL, Brenn- und Hauptpunkte, paraxiales Bild, Abbildungsmaßstab,
  Winkelvergrößerung, Eintritts- und Austrittspupille; Spiegel über Vorzeichenwechsel des Index;
  `ParaxialError` für nicht rotationssymmetrische Pfade (#7).
- `rtt-trace`: Strahlen aus der Systemdefinition (`sources.hpp`): Feldtypen Winkel
  (Tangens-Konvention), Objekthöhe und paraxiale Bildhöhe; Aperturtypen über die paraxiale
  Eintrittspupille; Ray Aiming real (Newton mit Dämpfung auf den Zielpunkt der Blende,
  1e−9 mm, sonst `NoConvergence`) oder paraxial; Startebene als ebene Welle vor dem System bei
  Objekt im Unendlichen; Verteilungen hexapolar, Gitter, Fächer x/y, Zufall mit Seed
  (plattformunabhängig), Einzelstrahl; `make_rays` und `aim_ray`. Referenzsystem
  `tests/reference/m1/two_lenses_stop_between.rtt.json` (Aperturtyp `stop_size`) (#8).
- Feldwinkel, Objekthöhe und normierte Pupillenkoordinaten als Konvention in
  `docs/architecture.md` (#8).

### Abhängigkeiten
- oneTBB (`tbb` in `vcpkg.json`, `libtbb-dev` für den apt-Weg), Apache-2.0, kompatibel mit MIT
  (ADR 0004, ADR 0010).

## [0.1.0] – M0 Fundament

### Hinzugefügt
- CMake-Projekt mit Presets, vcpkg-Manifest, Compiler-Warnungen, clang-tidy und Sanitizer-Optionen.
- `rtt-math`: Vektor- und Matrixtypen, Einheiten, `Isometry3` mit Pose-Konvention, `Real`-Concept.
- `rtt-model`: Datenmodell (System, Baugruppen, Elemente, Flächen-Stacks, Pfade, Parameter) und semantische Validierung.
- `rtt-io`: strikter JSON-Parser mit JSON-Pointer-Fehlern, kanonischer Writer, Dateiformat Schema 0.1.0.
- `rtt` CLI mit `validate` und `format`.
- JSON-Schema `schema/raytatouille.schema.json` mit pytest-Prüfung.
- Referenzsysteme: Singlet, Michelson-Interferometer, Feature-Tour.
- CI: Format, Schema, Linux GCC/Clang+tidy/Sanitizer, Windows MSVC.
- Dokumentation: Architektur, 13 ADRs, Agentenregeln.
