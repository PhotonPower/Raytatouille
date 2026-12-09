# Systemdateien `.rtt.json` erzeugen

Kurzanleitung für das Dateiformat, das die Engine, die CLI (`rtt`) und der Raytatouille Explorer
laden. Alle Beispiele hier wurden gegen Schema `0.18.x` geprüft (Schema 0.18). Dateien mit
Schema 0.1 bis 0.17 liest `rtt` weiter und schreibt sie mit `rtt format` als 0.18; ein `pickup` aus
einer Datei vor 0.4 fällt dabei weg, mit der Warnung `io.pickup_dropped` (siehe
„Parametertabelle“).
Die maßgebliche Beschreibung sind `schema/raytatouille.schema.json` und `docs/architecture.md`.

> Hinweis: Der Raytatouille Explorer (Streamlit-Oberfläche `rtt_explorer.py`) ist nicht Teil dieses
> Repos. Verweise darauf gelten für Nutzer dieses Werkzeugs; alles andere funktioniert mit der
> Bibliothek und der CLI allein.

## Grundregeln

- Einheiten sind fest: Längen in **mm**, Wellenlängen in **µm**, Winkel in **Grad**.
- Koordinaten sind rechtshändig, die optische Achse ist **+z**.
- Das System ist ein Baum: **Baugruppe → Element → Fläche**. Jede Ebene hat eine optionale Pose.
  Ohne weitere Angabe gilt die Position einer Fläche relativ zu ihrem Element, die eines Elements
  relativ zur Baugruppe (siehe „Relative Platzierung“ für die anderen Bezüge).
- Die Pose besteht aus `position` [x, y, z] in mm und `rotation_deg` [rx, ry, rz]. Die Rotationen
  laufen intrinsisch X → Y → Z, mit optionalem `pivot`. Standard ist: erst verschieben, dann um
  den Pivot drehen (`"order": "translate_first"`).
- Radien haben das Vorzeichen der Standardkonvention: positiv, wenn der Krümmungsmittelpunkt
  bei +z liegt. Ein fehlendes `shape` bedeutet eine Planfläche.
- Jede Fläche braucht eine eindeutige `id`. Auf sie beziehen sich Pfade, Ergebnisse und
  Fehlermeldungen.
- Ganzzahlige Felder (z. B. `events[].order`) ohne Dezimalpunkt schreiben; `1.0` ist ein Fehler,
  obwohl das JSON-Schema es zulässt.

## Aufbau auf oberster Ebene

| Feld | Pflicht | Inhalt |
| --- | --- | --- |
| `schema_version` | ja | `"0.18.0"` (Muster `0.18.x`) |
| `name` | nein | Anzeigename |
| `units` | ja | genau `{"length": "mm", "wavelength": "um"}` |
| `environment` | nein | `temperature_c`, `pressure_atm`, `medium` (Standard: Luft nach Ciddor, 20 °C, 1 atm) |
| `object` | nein | `{"at_infinity": true}` ist der Standard; sonst `distance` (mm, Param): Abstand vom Objekt zum **globalen Ursprung** längs −z. Das Objekt liegt also bei z = −`distance` im globalen System, unabhängig davon, wo die erste Fläche liegt; positiv heißt vor dem Ursprung. Soll der Abstand vor einer Fläche gelten, nennt `reference` diese Fläche (ab Schema 0.8, ADR 0038): `"reference": {"surface": "L1.S1"}` legt das Objekt `distance` vor den **nominalen Scheitel** dieser Fläche, längs −z; es zählt nur die z-Koordinate des Scheitels (das Objekt bleibt auf der globalen z-Achse). `"origin"` ist der Standard und wird nicht geschrieben. Ein Bezug nur bei endlichem Objekt (sonst `object.reference_at_infinity`) und auf eine Fläche des Systems (sonst `object.reference_surface_unknown`). Bei der Optimierung folgt das Objekt der Fläche, bei der Toleranzierung bleibt es am nominalen Ort. Optional `medium` (ab Schema 0.7, ADR 0037): Material des Objektraums als `KATALOG:NAME`, nur bei endlichem Objekt (sonst Fehler `object.medium_infinite`). Fehlt es, ist der Objektraum die Umgebung. Eine Quelle in Glas (n > 1) strahlt dann auch jenseits des Grenzwinkels Glas/Luft; `object_na` wird mit dem Index dieses Mediums gelesen (NA darf größer als 1 sein, aber nicht größer als n). Ab 0.12 (ADR 0055) optional `slope`: `[sx, sy]` (zwei Params, dimensionslos), die Neigung der Objektebene z = z_obj + sx·x + sy·y durch den axialen Objektpunkt, wie die Fläche „Tilted“ in OpticStudio (sx = tan θx, sy = tan θy); eine Objekthöhe (x, y) liegt bei diesem z, ein Feldwinkel auf dem Schnitt seines Hauptstrahls durch die EP-Mitte mit der Ebene. Nur bei endlichem Objekt; nicht mit `paraxial_image_height`; Seidel und Prescription lehnen eine gekippte Ebene ab. |
| `wavelengths` | ja | Liste von `{"um": …, "weight": …, "reference": true}`. **Genau eine** Wellenlänge ist `reference`. `weight` ≥ 0. |
| `aperture` | ja | `{"type": "epd" \| "image_fnumber" \| "object_na" \| "stop_size", "value": …}`. `epd`: Durchmesser der Eintrittspupille in mm. `image_fnumber`: F-Zahl bei unendlichen Konjugierten, EPD = |EFL| / F#, auch bei endlichem Objekt. `object_na`: objektseitige numerische Apertur, nur bei endlichem Objekt, **paraxial gelesen**: die paraxiale Randstrahlsteigung vom axialen Objektpunkt ist u = NA / n, n der Brechungsindex des Objektraums (Greivenkamp, OPTI-502, Abschn. 9, S. 9-34: NA = n sin U ≈ n u; ein realer Randstrahl mit n sin U = NA weicht bei großer NA ab). Bei paraxialer Zielung hat der Randstrahl tan U = NA / n; bei realer Zielung trifft er den paraxialen Blendenrand R_s, und sein tan U weicht um die Pupillenaberration davon ab. Optional `"reading": "real"` (ab 0.8, ADR 0040, nur bei `object_na`; `"paraxial"` ist der Standard und wird nicht geschrieben) liest die NA für die Zielung **real**: Der Randstrahl vom axialen Objektpunkt in der Meridionalebene hat bei der Referenzwellenlänge n_ref sin U = NA, n_ref der Index des Objektraums dort. Die Eintrittspupille der Zielung ist der Kegel mit diesem U, das Ziel auf der Blende der Blendentreffer dieses Strahls bei der Referenzwellenlänge, für alle Wellenlängen derselbe. Das Pupillenraster ist gleichmäßig in den Blendenkoordinaten (reale Zielung) bzw. in tan U (paraxiale Zielung), nicht in sin U. Die paraxialen Größen (`first_order`, Seidel, Bericht, Geister, `image_fnumber`) bleiben bei u = NA / n und beschreiben damit die paraxiale Lesart, bei großer NA also nicht dasselbe Bündel wie die Strahlen. Ist NA ≥ n_ref, wirft jede Zielung den Fehler `aperture.na_unreachable`; erreicht der reale Randstrahl die Blende nicht, wirft ihn die reale Zielung. Bei objektseitiger Telezentrie legen nur `object_na` und `stop_size` das Bündel fest. `stop_size` braucht kein `value` (die Blendengröße kommt aus der Apertur der Blende). Optional `"stop": {"surface": "<id>"}` (ab 0.8, ADR 0039): Die Apertur dieser Fläche ist die Systemblende, z. B. die Fassung einer Linsen- oder Spiegelfläche. Zulässig sind Flächen von `lens`, `mirror`, `plate` und `thin_element`; die Fläche braucht eine Apertur; ein System hat entweder ein `stop`-Element oder `aperture.stop`. Das Ereignis der Fläche behält seine Art (eine Linsenfläche bricht); die Blendenebene ist ihre Scheitelebene, die Austrittspupille das Bild der Blende durch die Fläche selbst und alle folgenden. Bei der Toleranzierung folgt die Blende der gestörten Fläche |
| `fields` | ja | `{"type": "angle_deg" \| "object_height" \| "paraxial_image_height", "points": [{"x":…, "y":…, "weight":…}]}`. `{}` ist der Achspunkt. `weight` ≥ 0. Hinter ebenen Faltspiegeln (ADR 0054) gilt `paraxial_image_height` in der Bildebene des ausgefalteten Pfads; im lokalen Rahmen des Detektors können x und y dann ihr Vorzeichen wechseln. |
| `configurations` | nein | Konfigurationen (ADR 0029), z. B. `[{"name": "wide"}, {"name": "tele"}]`; fehlt der Abschnitt, gibt es nur die Nominalkonfiguration. Nie leer. |
| `parameters` | nein | Parametertabelle (ADR 0029), siehe unten |
| `root` | ja | die oberste Baugruppe |
| `paths` | ja | mindestens ein Pfad, meist `{"name": "main", "events": "auto"}` |
| `optimization` | nein | Merit-Funktion (ADR 0030), siehe unten; fehlt ohne Merit-Funktion |
| `tolerances` | nein | Toleranzsatz (ADR 0035), siehe unten; fehlt ohne Toleranzen |
| `nonsequential` | nein | ab Schema 0.14: Quellen, Detektoren und Vorgaben des nichtsequenziellen Raytracings (ADR 0057), siehe unten; fehlt ohne |

## Elemente (`type`)

| Typ | Verwendung | Material |
| --- | --- | --- |
| `lens` | Linse; N Flächen ergeben N − 1 Glassegmente (Kittglieder) | `material` |
| `plate` | Platte oder Prisma (Prisma: expliziter Pfad nötig, siehe Pfade) | `material` |
| `mirror` | Spiegel; Standard-Interaktion `fresnel` (siehe unten) | optional `material` (Substrat) |
| `thin_element` | dünnes Element ohne Dicke (Polarisator, Retarder, Strahlteiler) | – |
| `stop` | freistehende Aperturblende; Blende auf einer Fläche siehe `aperture.stop` | – |
| `detector` | Bildebene | – |

**Material** ist ein Text `KATALOG:NAME`. Ein Text gilt für alle Segmente, eine Liste enthält
einen Eintrag pro Segment. Gültig sind `AIR`, `VACUUM`, `CONST:1.5168` und Katalogreferenzen
wie `SCHOTT:N-BK7`. Der Katalogname ist der Dateiname der AGF-Datei in Großbuchstaben (oder
ein Alias), die Datei lädt man beim Kompilieren oder im Explorer.

**Kristalle** (einachsig, ADR 0026, ab Schema 0.3): Das Material ist dann ein Objekt mit zwei
Verweisen für die Hauptbrechzahlen n_O und n_E, dazu die optische Achse in Elementkoordinaten
(nur `lens` und `plate`, ein Kristall für alle Segmente):

```json
"material": {"ordinary": "BIREFRINGENT:CALCITE", "extraordinary": "BIREFRINGENT:CALCITE-E"},
"optic_axis": [0.0, 1.0, 1.0]
```

Der Zemax-Katalog `birefringent.agf` legt jeden Kristall so als zwei Gläser `X` und `X-E` ab.
`rtt validate` prüft Kristall und Achse. compile übersetzt Kristalle seit #131 nach den Pfadregeln
in `docs/architecture.md` (Abschnitt „Kristalle im Pfad“): Eintritt nur mit `ordinary` oder
`extraordinary`, Austritt mit `refract`. Verfolgen lassen sich die Moden erst mit #132, bis dahin
endet der Strahl dort mit `EventImpossible`.

**Spiegel.** Ohne Angabe hat jede Fläche die Interaktion `fresnel`. Ein Spiegel **ohne** `material`
wirkt dann als idealer Leiter (r_s = −1, r_p = +1, verlustfrei), dasselbe wie `ideal_mirror`. Ein
Spiegel **mit** `material` (Substrat, z. B. `CONST:1.2,7.26` für ein Metall mit komplexem Index)
reflektiert nach Fresnel am Substrat. Ein Coating auf einem Spiegel (`{"type": "coating", …}`)
braucht das Substrat, ohne `material` ist es ein Kompilierfehler.

## Flächen

| Feld | Inhalt |
| --- | --- |
| `shape.base` | `{"type": "plane"}`, `{"type": "conic", "radius": R, "conic": k}` oder `{"type": "even_asphere", "radius": R, "conic": k, "coefficients": [A4, A6, …]}`; ab Schema 0.9 (ADR 0042) die anamorphen Formen `{"type": "biconic", "radius_x": R_x, "radius_y": R_y, "conic_x": k_x, "conic_y": k_y}`, `{"type": "toroid", "radius": R, "conic": k, "coefficients": [A4, A6, …], "radius_of_rotation": R_rot}` und `{"type": "cylinder", "radius": R, "conic": k, "coefficients": [A4, A6, …]}` sowie (ADR 0043) `{"type": "odd_asphere", "curvature": c, "conic": k, "coefficients": [A1, A2, A3, …]}`, `{"type": "axicon", "angle_deg": α}`, `{"type": "qcon", "curvature": c, "conic": k, "normalization_radius": ρ, "coefficients": [a0, a1, …]}` und `{"type": "qbfs", …}` mit denselben Schlüsseln (siehe unten) |
| `aperture` | `circular` (`radius`, optional `inner_radius`), `rectangular` (`half_width_x`, `half_width_y`), `elliptical` (`semi_axis_x`, `semi_axis_y`), ab Schema 0.11 `regular_polygon` (`sides` 3 … 1024, `circumradius` R, optional `rotation_deg` θ₀: Eckpunkt k bei R (cos φ_k, sin φ_k), φ_k = θ₀ + 360° k/`sides`, von +x nach +y; θ₀ = 0 legt den ersten Eckpunkt auf +x) oder `polygon` (`vertices`: [[x, y], …] in mm, mindestens 3, einfach, konvex oder konkav, in beliebigem Umlaufsinn; der letzte Punkt wird mit dem ersten verbunden). Der Rand gehört zur Apertur (Toleranz 1e-9 mm). Als Blende bei `stop_size` und im ZMX- und CSV-Export ist nur der Kreis abbildbar (`export.aperture_unsupported`). Alle Maße in mm außer den Eckpunkten von `polygon` sind ab Schema 0.11 Params (ADR 0050): eine Zahl, `{"value", "variable", "min", "max"}` oder `{"param": "NAME"}`; so lässt sich z. B. der Blendenradius bei `stop_size` optimieren. Aperturmaße und Zeilen der Parametertabelle, an die eines gebunden ist, sind keine Toleranz- und keine Kompensatorziele. Eine Datei vor 0.11 mit einem Objekt an einem Aperturmaß ist ein Lesefehler. |
| `obscurations` | ab Schema 0.11 (ADR 0050, Punkt 3): Liste von Obskurationen, `{"type": "circular", "radius": r}`, `{"type": "rectangular", "half_width_x": h_x, "half_width_y": h_y}` oder `{"type": "elliptical", "semi_axis_x": a, "semi_axis_y": b}`, jeweils optional `decenter_x`, `decenter_y` (Mitte in lokalen Koordinaten, mm, Standard 0) und bei Rechteck und Ellipse `rotation_deg` θ (von +x nach +y, Standard 0). Maße und Versatz sind Params, keine Toleranzziele. Ein Strahl echt im Inneren einer Obskuration endet `Vignetted` an der Fläche; der Rand gehört zur Apertur (Toleranz 1e-9 mm). Auch ohne `aperture` erlaubt (z. B. Fenster mit Spinne). Eine zentrierte Kreis-Obskuration an der Blende wirkt wie `inner_radius` (exakte Ringzellen der PSF). Die Obskurationen schneiden das Profil im Layout nicht. ZMX-Export: eine Obskuration ohne Apertur und ohne Drehung; CSV: keine. Eine Datei vor 0.11 mit dem Schlüssel ist ein Lesefehler. |
| `phases` | Phasenschichten: `{"type": "linear_grating", "lines_per_mm": G, "orientation_deg": ψ}` oder `{"type": "radial_phase", "normalization_radius": R, "coefficients": [c1, c2, …]}` (ADR 0025), ab Schema 0.15 auch `{"type": "chirped_grating", "lines_per_mm": [G0, G1, …], "normalization_radius": R, "orientation_deg": ψ}` (ADR 0058). Einheiten: G in 1/mm, ψ in Grad von der lokalen x- zur lokalen y-Achse (ψ = 0: Rillen parallel zur lokalen y-Achse), φ = 2πG(x cos ψ + y sin ψ); R in mm, Koeffizienten c_k in **rad** (nicht in Wellen, kein Faktor 2π), c1 gehört zu ρ², φ = Σ c_k ρ^{2k} mit ρ = r/R. Gechirptes Gitter: Liniendichte G(u) = Σ G_k (u/R)^k in 1/mm mit u = x cos ψ + y sin ψ (ψ wie beim linearen Gitter), φ = 2π ∫₀^u G du′; mindestens ein G_k, G_0 > 0 und R > 0 in mm (`phase.lines_per_mm_invalid`, `phase.radius_invalid`); G_k und R sind Params; mit nur G_0 ist es `linear_grating`. Die Werte gelten unverändert für jede Wellenlänge; das Vorzeichen von φ und der Ordnung nach ADR 0025, Punkte 1 bis 3 |
| `diffraction_efficiency` | nur an Flächen mit `phases`: Leistungsanteil je Beugungsordnung, z. B. `[{"order": 1, "efficiency": 0.8}]`; fehlt das Feld, hat jede Ordnung 1, sonst haben nicht aufgeführte Ordnungen 0 |
| `scatter` | ab Schema 0.16 (ADR 0060): Oberflächenstreuung im nichtsequenziellen Raytracing, siehe [unten](#oberflächenstreuung-scatter-ab-schema-016-adr-0060); sequenzielle Pfade und Analysen beachten das Feld nicht |
| `interaction` | `fresnel` (Standard), `ideal_mirror`, `ideal_anti_reflection`, `absorber`, `ideal_beam_splitter` (`reflectance_s`, `reflectance_p`), `ideal_polarizer` (`transmission_axis`, `extinction_ratio`), `ideal_retarder` (`fast_axis`, `retardance_waves`), `ideal_lens` (`focal_length`, `object_distance`), `ideal_cylinder_lens` (`focal_length`, `axis_deg`, `object_distance`; ab Schema 0.5, siehe unten) oder `{"type": "coating", "name": "KATALOG:NAME"}`. Die Achsen von Polarisator und Retarder stehen in Elementkoordinaten. |

Zahlenwerte dürfen auch als `{"value": …, "variable": true, "min": …, "max": …}` stehen: Das
markiert sie als Optimierungsvariable mit Grenzen (beide optional, in der Einheit des Werts). Ein
Zahlenwert kann stattdessen an eine Zeile der Parametertabelle gebunden sein,
`{"param": "NAME"}`, ohne eigenen Wert (siehe unten). Zernike-Terme (`shape.terms`) addieren sich
seit #316 zur Basisform (ADR 0051): `{"type": "zernike_sag", "normalization_radius": R,
"coefficients": [a_1, …]}` nach Noll (orthonormal wie die Fit-Analyse, `coefficients[0]` ist j = 1,
höchstens 231) und ab Schema 0.11 `{"type": "zernike_fringe_sag", …}` mit denselben Schlüsseln im
Fringe-Satz (ohne Normierung, am Rand 1, `coefficients[k]` ist der Fringe-Term k + 1, höchstens 37).
Zernike-Koeffizienten in mm, ρ = r/R, θ von +x gegen den Uhrzeigersinn.

Ab Schema 0.11 gibt es außerdem das XY-Polynom `{"type": "xy_polynomial", "normalization_radius":
R, "coefficients": [c_1, …]}`: z = Σ c_k (x/R)^i (y/R)^j ohne konstanten Term, in der Reihenfolge
x, y, x², xy, y², x³, … (Grad aufsteigend, je Grad die Potenz von x absteigend, wie das „Extended
Polynomial“ von OpticStudio), höchstens 230 Koeffizienten (Grad 20), in mm.

Ab Schema 0.11 außerdem die tabellierte Pfeilhöhe `{"type": "grid_sag", "nx": 41, "ny": 41,
"spacing_x": 0.5, "spacing_y": 0.5, "decenter_x": 0.0, "decenter_y": 0.0, "sag": […], "dz_dx": […],
"dz_dy": […], "d2z_dxdy": […]}`: nx × ny Punkte (je 3 bis 4096) bei x_i = decenter_x + (i − (nx −
1)/2)·spacing_x, y_j ebenso, der Wert von (i, j) an Stelle k = j·nx + i (i läuft mit x, j mit y,
beide aufsteigend; anders als die `.DAT`-Datei von OpticStudio, die links oben beginnt). `sag` in mm;
die drei Ableitungslisten (∂z/∂x, ∂z/∂y dimensionslos, ∂²z/∂x∂y in 1/mm) sind zusammen optional,
ohne sie schätzt Raytatouille die Ableitungen mit finiten Differenzen zweiter Ordnung. Alle Werte
sind Zahlen, keine Parameter. Zwischen den Punkten wird bikubisch nach Hermite interpoliert;
außerhalb des Rechtecks verfehlen Strahlen die Fläche, und das Gitter muss den Scheitel (0, 0)
enthalten. Ein Grid-Sag hat kein paraxiales Modell (ADR 0051, Punkt 5).

Alle Terme werden auch jenseits von R ausgewertet (Warnung `shape.normalization_radius_exceeded`).
Nicht rotationssymmetrische Terme machen die Fläche paraxial unzugänglich (ADR 0041, Punkt 2); dann
zielen Analysen mit dem Bezug eines Nennsystems.
Eine `plate` hat keine Terme. ZMX- und CSV-Export lehnen Terme ab. Gitter und Phasenflächen (`phases`) übernimmt die Kompilierung; der Tracer verfolgt seit #127
jede Beugungsordnung `order` nach der lokalen Gittergleichung (ADR 0025) und rechnet
`diffraction_efficiency` in das Gewicht ein; evaneszente Ordnungen enden mit dem Status
`Evanescent`. Kristalle mit `ordinary` und `extraordinary` verfolgt der Tracer seit #132
(ADR 0026).

## Anamorphe Flächen (ab Schema 0.9, ADR 0042)

Biconic, Toroid und Zylinder haben in den Schnitten x-z und y-z verschiedene Krümmungen. Sie
gelten im lokalen System der Fläche; die Drehung der Fläche um z legt die Richtung der Schnitte
fest. Alle Radien sind in mm, endlich und ≠ 0 (sonst `shape.radius_invalid`), mit dem
Vorzeichen wie bei `conic`: positiv, wenn der Krümmungsmittelpunkt bzw. die Drehachse auf der
+z-Seite des Scheitels liegt. Alle Werte sind Params.

```json
{"type": "biconic", "radius_x": 40.0, "radius_y": -60.0, "conic_x": -0.5}
{"type": "toroid", "radius": 48.0, "coefficients": [2e-6], "radius_of_rotation": 55.0}
{"type": "cylinder", "radius": -75.0}
```

- `biconic`: z = (c_x x² + c_y y²) / (1 + √(1 − (1 + k_x) c_x² x² − (1 + k_y) c_y² y²)) mit
  c_x = 1/`radius_x`, c_y = 1/`radius_y`; `conic_x` und `conic_y` sind optional (Standard 0).
  Asphärenterme gibt es nicht.
- `toroid`: Das Profil z_y(y) in der y-z-Ebene ist eine gerade Asphäre wie `even_asphere`
  (`radius`, optional `conic` und `coefficients` A4, A6, …). Es dreht sich um die Achse parallel
  zu y durch (x, z) = (0, `radius_of_rotation`). Mit `radius_of_rotation` = `radius`, ohne Konik
  und Koeffizienten ist das eine Kugel.
- `cylinder`: das Profil des Toroids ohne Drehung, also flach in x (`radius`, optional `conic`
  und `coefficients`).

Die rotationssymmetrische Paraxialrechnung (`first_order`, Seidel, Bericht) lehnt eine Fläche
mit verschiedenen Schnitten ab; ein Biconic mit gleichen Schnitten und ein Toroid als Kugel
rechnen dort wie `conic`. Die Toleranzklassen erzeugen an diesen Typen weder
`curvature_relative` noch `conic` (Grund `ShapeType`); die Toleranzarten `radius`,
`curvature_relative` und `conic` sind an ihnen `tolerances.target_invalid`.

## Ungerade Asphäre und Axicon (ab Schema 0.9, ADR 0043)

Beide sind rotationssymmetrisch um die lokale z-Achse; alle Werte sind Params. Wie die
anamorphen Formen sind sie in einer Datei vor Schema 0.9 ein Lesefehler.

```json
{"type": "odd_asphere", "curvature": 0.02, "conic": -0.5, "coefficients": [0.0, 1e-4, 2e-6]}
{"type": "axicon", "angle_deg": -5.0}
```

- `odd_asphere` (OpticStudio „Odd Asphere“): z = c r²/(1 + √(1 − (1 + k) c² r²)) + A1 r +
  A2 r² + A3 r³ + … mit r² = x² + y², A_n in mm^(1−n).
  - Die Basis trägt ihre **Krümmung** `curvature` c in mm⁻¹, keinen Radius: c ist endlich
    (sonst `shape.curvature_invalid`), 0 ist eine ebene Basis, und c bleibt als Variable auch
    durch 0 hindurch stetig. Bei einem Import ist c = 1/R; ein ZMX-Radius 0 heißt c = 0.
  - `conic` (Standard 0) wirkt bei c = 0 nicht und gibt dann die Warnung
    `shape.conic_without_curvature`. `coefficients` beginnen bei A1 und schließen A2 ein; eine
    leere Liste gibt `shape.asphere_without_coefficients`.
  - Die Scheitelkrümmung ist c + 2 A2, nicht c. Mit A1 ≠ 0 ist der Scheitel eine Kegelspitze
    ohne paraxiales Modell (`first_order` wirft); mit A3 ≠ 0 gibt es die erste Ordnung, aber
    keine Seidel-Summen.
- `axicon`: der Kegel z = r tan α mit der Spitze im Scheitel. `angle_deg` ist der Basiswinkel α
  zwischen Mantel und der Ebene z = 0, mit dem Vorzeichen einer Krümmung: α > 0 heißt, der
  Mantel steigt nach +z; α = 0 ist die Ebene. |α| < 90° (sonst `shape.axicon_angle_invalid`).
  Ein Kegel mit Konik ist eine `odd_asphere` mit A1 = tan α.
  - Die Spitze hat kein paraxiales Modell: Zielung, Pupillen, OPD und die paraxialen Operanden
    werfen für einen Pfad mit Axicon; eigene Startstrahlen mit `trace` laufen.

Toleranzen (ADR 0035, Nachtrag #314): An `odd_asphere` stört `curvature_relative` die Krümmung,
C′ = C (1 + δ), und `conic` die Konik; `radius` ist dort `tolerances.target_invalid`. Die
Klassen überspringen beide bei c = 0 mit `Plane`. Eine Krümmung, die 0 erreicht oder das
Vorzeichen wechselt, macht den Prüfling nicht ungültig; deshalb ist an einer Krümmung auch eine
Grenze `curvature_relative` ≥ 1 erlaubt (ADR 0043, Nachtrag PR C), an einem Radius nicht. Am Axicon sind `radius`,
`curvature_relative` und `conic` `tolerances.target_invalid` (Klassen: Grund `ShapeType`); der
Winkel geht über die Art `param` auf `/shape/base/angle_deg`, und ein Prüfling, dessen Winkel
das Vorzeichen wechselt oder |α| ≥ 90° erreicht, ist ungültig.

## Forbes Q-con und Q-bfs (ab Schema 0.9, ADR 0043)

Rotationssymmetrische Asphären nach G. W. Forbes mit orthogonalen Polynomen in u² und
u = r/ρ (`docs/quellen.md`). Die Basis trägt wie bei `odd_asphere` ihre Krümmung `curvature`
c in mm⁻¹ (endlich, 0 ist eine ebene Basis), `conic` k ist optional, `normalization_radius` ρ
in mm ist Pflicht (endlich und > 0, sonst `shape.normalization_radius_invalid`), die
`coefficients` a₀, a₁, … sind in mm. Alle Werte sind Params.

```json
{"type": "qcon", "curvature": 0.015625, "conic": -0.8, "normalization_radius": 12.7,
 "coefficients": [-0.05, 0.01, -0.002]}
{"type": "qbfs", "curvature": 0.0166667, "conic": -0.3, "normalization_radius": 12.7,
 "coefficients": [0.1, -0.02]}
```

- `qcon` (Forbes 2007, Gl. (2), (3), (8)): z = c r²/(1 + φ) + u⁴ Σ a_m Q^con_m(u²) mit
  φ = √(1 − (1 + k) c² r²). Forbes 2007 schreibt die Konik als „conic parameter“ ε = 1 + k.
  Die Scheitelkrümmung ist c.
- `qbfs` (Forbes 2011, Gl. (2.4)): z = c r²/(1 + φ) + u²(1 − u²)/σ · Σ a_m Q^bfs_m(u²) mit
  1/σ = √(1 − k c² r²)/φ. Mit k = 0 ist c die Krümmung der Best-Fit-Sphäre, die die Fläche im
  Scheitel und bei u = 1 trifft (Forbes 2007, Gl. (10), (11)). Die Fläche ist nur für φ > 0
  definiert; (1 + k) c² ρ² ≥ 1 ist `shape.normalization_radius_invalid`. Die Scheitelkrümmung
  ist c + 2 S(0)/ρ² mit S(0) = Σ a_m Q_m(0), nicht c.
- ρ ist bei Forbes die halbe freie Apertur. Jenseits von ρ (u > 1) werden die Polynome
  extrapoliert; reicht die Apertur der Fläche weiter als ρ (Radius, halbe Diagonale bzw. große
  Halbachse, mehr als 10⁻⁹ relativ), warnt `shape.normalization_radius_exceeded`.
- Toleranzen wie bei `odd_asphere`: `curvature_relative` stört c, `conic` stört k, `radius` ist
  `tolerances.target_invalid`; ρ und die Koeffizienten gehen über `param`.

## Gechirptes Gitter `chirped_grating` (ab Schema 0.15, ADR 0058)

Eine Phasenschicht, deren Liniendichte sich quer zu den Rillen als Polynom ändert, etwa für ein
gedrucktes Spektrometergitter mit einer Periode von etwa 644 bis 854 nm über 38 µm:

```json
"phases": [
  {"type": "chirped_grating", "lines_per_mm": [1350.0, -187.5, 12.0, -3.0],
   "normalization_radius": 0.019, "orientation_deg": 0.0}
]
```

- u = x cos ψ + y sin ψ ist die lokale Koordinate längs des Gittervektors (ψ = `orientation_deg`
  wie bei `linear_grating`, ψ = 0: Rillen parallel zur lokalen y-Achse), s = u/R.
- Liniendichte G(u) = Σ_k G_k s^k in 1/mm, `lines_per_mm[k]` gehört zu s^k; die Phase ist
  φ = 2π ∫₀^u G du′ = 2π u Σ_k G_k s^k/(k + 1), also φ(0, 0) = 0.
- Eine Beugungsordnung m folgt der lokalen Gittergleichung mit der Liniendichte am
  Auftreffpunkt (ADR 0025, Punkt 2), an einer ebenen Fläche sin β = m λ₀ G(u) − sin α.
- Mindestens ein G_k, G_0 > 0 und R > 0 (sonst `phase.lines_per_mm_invalid` bzw.
  `phase.radius_invalid`). G_k und R sind Params (variabel, Parametertabelle), ψ ist eine Zahl.
- Mit nur G_0 ist die Schicht bitgleich zu `linear_grating` mit G = G_0.

Die Migration 0.14 → 0.15 ändert nur die Version; ein `chirped_grating` in einer Datei vor 0.15
ist ein Lesefehler. Beispiel: `tests/reference/m4/chirped_grating.rtt.json`.

## Ideale Linse und ideale Zylinderlinse (ab Schema 0.5, ADR 0031)

Eine ideale Linse ohne Dicke ist eine Interaktion an der einzigen Planfläche eines
`thin_element` (ohne `shape.terms` und ohne `phases`, sonst `interaction.ideal_lens_not_allowed`):

```json
{"type": "thin_element", "name": "IL",
 "surfaces": [{"id": "IL",
               "aperture": {"type": "circular", "radius": 12.0},
               "interaction": {"type": "ideal_lens", "focal_length": 50.0,
                               "object_distance": 75.0}}]}
```

- `focal_length` (Pflicht, mm, Param): Abstand von der Linse zum hinteren Brennpunkt im
  umgebenden Medium, längs der Ausbreitung; f > 0 sammelt, f hängt nicht von der Wellenlänge ab.
  Variabel, mit Grenzen und an die Parametertabelle bindbar.
- `object_distance` (optional, mm, Param): Auslegungs-Konjugierte für den optischen Weg,
  positiv für ein reelles Objekt vor der Linse; das Vorzeichen ist dasselbe wie bei
  `object.distance`, gemessen wird aber von der Linse aus, nicht vom globalen Ursprung (ADR 0031,
  Nachtrag #279). Fehlt das Feld, liegt das Objekt im Unendlichen.
- `ideal_cylinder_lens` hat dazu `axis_deg` (Standard 0, im kanonischen Text bei 0 weggelassen):
  die Zylinderachse in lokalen Flächenkoordinaten von x nach y. Die Linse fokussiert nur in der
  Richtung (−sin ψ, cos ψ, 0); bei 0 also im yz-Schnitt, die Brennlinie liegt parallel zu x.
- An der Linse wirkt nur `transmit`; `refract` oder `reflect` dort meldet compile mit
  `paths.ideal_lens_event`, eine Linse in einem Kristall mit `crystal.unsupported`.
- **Grenze:** Die Richtung ist für jeden Strahl exakt (kollineare Abbildung). Der optische Weg,
  also die OPD, ist nur für Objekte in der Ebene von `object_distance` exakt; bei einer anderen
  Konjugierten bleibt ein Rest ∝ r⁴, im Beispiel f = 50 mm, Objekt bei 75 mm statt im
  Unendlichen etwa 11 λ am Rand. Seidel zeigt für die ideale Linse trotzdem 0. Auf einem
  Rückweg gilt die Konjugierte gegen dessen Ausbreitung.
- Paraxial ist die ideale Linse ein Schritt mit φ = |n|/f, n der Index des umgebenden Mediums:
  `rear_focal_length` = f, EFL = f/|n|, Seidel-Beiträge 0. Die Zylinderlinse ist anamorph
  (ADR 0042): `first_order` lehnt sie mit `ParaxialError` ab, `first_order_section` gibt die
  erste Ordnung je Schnitt, und Zielung und Spot laufen je Schnitt.

## Bauteile aus der Rechnung nehmen: `active` (ab Schema 0.10, ADR 0049)

Jede Baugruppe und jedes Element kann `"active": false` tragen. Der Knoten bleibt im Modell und
behält seine Geometrie (Lage, relative Bezüge, Layout), wird aber aus der Rechnung genommen;
mit `false` an einer Baugruppe gilt das für alle ihre Kinder. Standard ist `true`, die kanonische
Form schreibt den Schlüssel nur bei `false`, die Bearbeitungsform immer (ein Patch
`{"op": "replace", "path": "/root/children/2/active", "value": false}` schaltet um). An der
Wurzel ist `false` der Fehler `node.root_inactive`. Eine Datei vor 0.10 mit dem Schlüssel ist ein
Lesefehler.

```json
{"type": "plate", "name": "Filter", "active": false, "material": "SCHOTT:N-BK7", "surfaces": [ … ]}
```

Wie Pfade, Blende, Optimierung, Toleranzierung und Export inaktive Knoten behandeln, legt
ADR 0049 fest: Ein inaktiver Knoten behält Lage und Geometrie, aber kein Pfad besucht ihn, eine
inaktive Blende zählt wie keine, Variablen, Toleranzen und Kriterien an ihm entfallen, und der
ZMX/CSV-Export lässt ihn aus. Alle Folgen des Abschaltens sind Warnungen.

## Relative Platzierung (ab Schema 0.4, ADR 0028)

Jede Pose kann einen anderen Bezug als den Elternknoten haben und die Reihenfolge von Drehung und
Verschiebung umkehren. Dann ist eine Luftdicke ein einziger Wert, und alles danach wandert mit.

| Feld der Pose | Werte |
| --- | --- |
| `reference` | `absolute` (Standard: der Elternknoten), `relative_to_preceding` (die letzte Fläche davor in Baumreihenfolge, auch über Element- und Baugruppengrenzen), `relative_to_sibling` (das vorangehende Geschwister in derselben Baugruppe bzw. demselben Element) |
| `order` | `translate_first` (Standard: erst verschieben, dann um den Pivot im eigenen KS drehen), `rotate_first` (erst um den Pivot im KS des Bezugs drehen, dann längs der gedrehten Achsen verschieben: ein Koordinatensprung, z. B. hinter einem Faltspiegel) |

```json
{"type": "lens", "name": "L2",
 "pose": {"reference": "relative_to_preceding", "position": [0, 0, 12.5]}, "...": "..."}
```

Die erste Fläche eines Elements bleibt absolut, sie legt das KS des Elements fest. Die Prüfung
meldet `pose.relative_first_surface`, `pose.no_preceding` und `pose.no_sibling`. Die Kompilierung
setzt die globale Lage in Baumreihenfolge zusammen: global(X) = global(Bezug) · Pose(X) (#163).

## Parametertabelle und Konfigurationen (ab Schema 0.4, ADR 0029)

Die Tabelle `parameters` steht vor `root`. Jede Zeile hat einen `name` (`[A-Za-z_][A-Za-z0-9_]*`,
eindeutig) und genau eine Form:

| Form | Bedeutung |
| --- | --- |
| `"value": 40.0` | derselbe Wert in allen Konfigurationen |
| `"values": [20.0, 5.0]` | ein Wert je Konfiguration, in der Reihenfolge von `configurations` |
| `"expression": "TOTAL - G"` | aus früheren Zeilen berechnet (`+ - * /`, Klammern, unäres Minus; nur Namen weiter oben) |

Dazu optional `variable` (Optimierungsvariable, nicht bei `expression`) und `min`/`max` (nicht bei
`expression`). Ein Zahlenwert im Baum bindet sich mit `{"param": "NAME"}` an eine Zeile:

```json
"configurations": [{"name": "wide"}, {"name": "tele"}],
"parameters": [
  {"name": "TOTAL", "value": 40.0},
  {"name": "G", "values": [20.0, 5.0], "variable": true, "min": 2.0, "max": 30.0},
  {"name": "B", "expression": "TOTAL - G"}
],
"root": {"type": "assembly", "name": "zoom", "children": [
  {"type": "lens", "name": "L2",
   "pose": {"reference": "relative_to_preceding", "position": [0.0, 0.0, {"param": "G"}]},
   "...": "..."}
]}
```

`pickup` gibt es nicht mehr: Beim Lesen einer Datei vor 0.4 fällt er weg, der Wert bleibt, und
`rtt validate`, `rtt format` und `rt.load` melden die Warnung `io.pickup_dropped` mit der Stelle.
In einer 0.4-Datei ist `pickup` ein Fehler. compile wertet die Tabelle für die gewählte
Konfiguration aus (`compile(system, materials, coatings, configuration)`, #165); ein Index jenseits
der Konfigurationen ist `config.unknown`.

## Merit-Funktion `optimization` (ab Schema 0.4, ADR 0030)

Der Abschnitt steht nach `paths` und hat zwei Listen, `operands` und `generators`; eine leere Liste
und der ganze Abschnitt ohne Einträge fallen weg. Ein Operand liefert einen Wert v, sein Residuum ist
√w·(v − t). Ein Generator erzeugt Residuen je Strahl mit dem Ziel 0. Die Einstellungen des Lösers
(Toleranzen, Iterationen) stehen nicht in der Datei, sie sind Argumente des Laufs.

Gemeinsame Schlüssel:

- `target` (Pflicht bei Operanden, Einheit des Werts; Generatoren haben kein `target`);
- `weight` (Standard 1, ≥ 0);
- `constraint` (ab Schema 0.13, ADR 0056): `"equal"` macht den Operanden zur **exakten Bedingung**
  v = t. Der Löser hält sie in jedem angenommenen Schritt ein (KKT-Schritt mit Rückprojektion), statt
  ein gewichtetes Residuum zu minimieren; sie zählt nicht zur Merit-Funktion φ. Eine Bedingung hat
  kein `weight` (Lesefehler; über die API `merit.constraint_weight`). Erlaubt in `optimization` und
  im `compensator_merit` der Toleranzierung, nicht im Operanden eines Kriteriums. Die Toleranz ist ein
  Laufparameter (`OptimizeOptions.constraint_tolerance`, Standard 10⁻¹² relativ). Höchstens so viele
  Bedingungen wie Variablen, und es muss etwas zu minimieren bleiben (Operand oder Generator);
- `configuration` (Name einer Konfiguration; fehlt: Konfiguration 0, also die erste bzw. die
  Nominalkonfiguration);
- `path` (Name eines Pfads; nicht bei `param_value`).
- **Indizes:** `field` ist ein Index in `fields.points` (Standard 0), `wavelength` ein Index in
  `wavelengths`; fehlt `wavelength`, gilt die Referenzwellenlänge.
- **Pupillenkoordinaten** `px`, `py` (Standard 0) sind normiert wie bei `make_rays`: Der
  Einheitskreis ist der Rand der paraxialen Eintrittspupille, +y ist meridional.

| `type` | Wert | Eigene Schlüssel (Standard) |
| --- | --- | --- |
| `efl`, `bfl` | paraxiale Brenn- bzw. Schnittweite, mm | `wavelength` |
| `image_fnumber`, `magnification` | bildseitige F-Zahl bzw. Abbildungsmaßstab, dimensionslos | `wavelength` |
| `ray_x`, `ray_y` | x bzw. y eines realen Strahls im lokalen KS einer Fläche, mm | `surface` (Pflicht), `occurrence`, `field`, `px`, `py`, `wavelength` |
| `spot_rms` | RMS-Spotradius eines Felds, mm | `field`, `wavelength`, `polychromatic` (false), `reference` (`centroid` oder `chief`), `rings` (6, hexapolar) |
| `opd_rms` | RMS der Wellenfront eines Felds, Wellen | `field`, `wavelength`, `grid` (33) |
| `param_value` | Wert einer Zeile der Parametertabelle | `parameter` (Pflicht) |

Generatoren `rms_spot` (zwei Residuen je Strahl, Bezug `reference`) und `rms_wavefront` (eines je
Strahl, in Wellen) tasten die Pupille mit Gauß-Quadratur ab: `rings` (3, höchstens 500) Ringe in ρ²,
`arms` (6) Arme je Ring. `fields` und `wavelengths` wählen Felder bzw. Wellenlängen per Index;
fehlen sie, gelten alle mit ihren Gewichten. Eine leere Liste ist ein Fehler.

`occurrence` (0-basiert) wählt bei `ray_x`/`ray_y` das Ereignis, wenn der Pfad die Fläche mehrmals
trifft (Doppeldurchgang, Geisterbild); ein automatischer Pfad trifft jede Fläche einmal.
`polychromatic: true` nimmt alle Wellenlängen mit ihren Gewichten und verträgt kein `wavelength`.
Die Namen, Indexbereiche, Gewichte und Abtastungen prüft `rtt validate` (Codes `merit.*`).

```json
"optimization": {
  "operands": [
    {"type": "efl", "path": "main", "target": 100.0, "constraint": "equal"},
    {"type": "ray_y", "path": "main", "surface": "IMG", "field": 1, "py": 1.0, "target": 0.0},
    {"type": "param_value", "parameter": "G", "configuration": "tele", "target": 5.0, "weight": 0.1}
  ],
  "generators": [{"type": "rms_spot", "path": "main", "fields": [0, 1]}]
}
```

## Toleranzsatz `tolerances` (ab Schema 0.6, ADR 0035)

Der Abschnitt steht nach `optimization`; alle Schlüssel sind optional, leere Listen und ein Satz
ohne Einträge fallen weg. Er beschreibt, was toleriert wird. Die Analyse (Sensitivität, Monte
Carlo) und ihre Laufparameter (Threads, Perzentile, LM-Optionen) stehen nicht in der Datei
(ADR 0036).

| Schlüssel | Inhalt |
| --- | --- |
| `class` | Toleranzklasse des Systems: `coarse`, `normal`, `precise` oder `none` (wie fehlend) |
| `overrides` | Überschreibungen je Knoten oder Fläche: Klasse, Einzelwert oder Pivot |
| `items` | explizite Toleranzen |
| `compensators` | Kompensatoren mit Verstellweg |
| `compensator_merit` | Merit-Funktion der Kompensatoren, aufgebaut wie `optimization`; fehlt sie, gilt `optimization` |
| `criteria` | Kriterien: Operanden mit Grenzen |
| `monte_carlo` | Vorgaben `seed` und `trials` |

**Ziele** werden über Anker adressiert, nie über Indizes: genau einer von `surface` (Flächen-`id`),
`node` (Name eines Elements oder einer Baugruppe, nicht der Wurzel) und `parameter` (Name einer
Zeile der Parametertabelle). Ein Param wird als Anker plus angehängter Pointer `param` adressiert,
relativ zum Objekt des Ankers in der Bearbeitungsform, z. B. `{"surface": "L1.S2", "param":
"/shape/base/coefficients/0"}` oder `{"node": "image", "param": "/pose/position/2"}`. So bleiben
Ziele gültig, wenn Knoten eingefügt oder verschoben werden.

**Items** haben `id`, ein Ziel, `kind`, `limit` (Grenze T > 0; die Störung liegt in [−T, T]) und
`distribution`: `normal` (Standard, σ = T/2, abgeschnitten bei ±T), `uniform` oder `endpoint`
(±T). Die `id` bestimmt die Zufallsfolge eines Items; sie darf nicht mit `class:` beginnen (das
ist der Namensraum der erzeugten Items).

| `kind` | Ziel | Einheit | Wirkung |
| --- | --- | --- | --- |
| `radius` | Fläche mit Konik oder gerader Asphäre | mm | R′ = R + ΔR |
| `curvature_relative` | wie `radius` | dimensionslos | C′ = C (1 + δ) |
| `conic` | wie `radius` | dimensionslos | κ′ = κ + Δκ |
| `thickness` | Fläche oder Knoten | mm | Offset auf `pose.position[2]`; relativ platzierte Folgeknoten wandern mit |
| `param` | Anker + `param` | Einheit des Params | Offset auf den Wert des Params (z. B. Asphärenkoeffizient) |
| `parameter` | Zeile | Einheit der Zeile | Offset auf die Zeile, in allen Konfigurationen derselbe |
| `decenter_x`, `decenter_y`, `shift_z` | Fläche oder Knoten | mm | starre Verschiebung im Nennrahmen des Ziels und seines Teilbaums |
| `tilt_x_deg`, `tilt_y_deg`, `tilt_z_deg` | Fläche oder Knoten | Grad | starre Drehung um die Achse des Nennrahmens durch den Pivot |
| `index`, `abbe` | Element mit isotropem Material (Klassen: nur Lens und Plate) | dimensionslos | Δn_d bzw. Δν_d; `segment` (0-basiert) bei einer Liste `material`; eine Liste aus lauter gleichen Einträgen ist ein Material, dort gilt nur `segment` 0 |
| `zernike` (ab Schema 0.11) | Fläche mit Apertur, dazu `term` | mm | hängt an die Fläche den Noll-Term j = `term` (2 bis 231) mit dem Koeffizienten δ an, normiert auf den Halbdurchmesser der Apertur (Umkreisradius wie im Maßreport); alle Zernike-Items einer Fläche bilden einen Term hinter ihren eigenen Termen (ADR 0051, Punkt 7). Keine Klasse erzeugt ihn. Nicht rotationssymmetrische Terme laufen mit dem Bezug des Nennsystems. Terme mit m = 0 (z. B. Z₄) haben einen konstanten Anteil und verschieben den Scheitel, also auch die Mittendicke im Maßreport, wie ein von Hand angehängter Term |

`thickness` ist ein Maß (Offset auf ein Param), `shift_z` eine Lage (starr): Eine Dickentoleranz
schiebt relativ platzierte Folgeknoten mit, eine starre Verschiebung nicht. Params auf
Systemebene (Objektabstand, Systemapertur) sind keine Toleranz- und keine Kompensatorziele,
ebenso eine Zeile der Parametertabelle, von der sie abhängen (direkt gebunden oder über Ausdrücke).

**Klassen und Überschreibungen.** Die Klasse erzeugt Items aus einer festen Tabelle der
Bibliothek (Flächen: `curvature_relative`, `conic` an Asphären, `thickness` ab der zweiten
Fläche; Elemente: `thickness`, `decenter_x/y`, `tilt_x/y_deg`, bei Lens und Plate `index` und
`abbe`; Baugruppen: `decenter_x/y`, `shift_z`, `tilt_x/y_deg`). Ein Eintrag in `overrides` hat
genau eine von drei Formen:

- `{"node": …, "class": …}`: andere Klasse für den Knoten und seinen Teilbaum; `none` schaltet die
  Erzeugung dort ab. Der nächste Vorfahr gewinnt.
- `{"node" | "surface": …, "kind": …, "limit": …}` (optional `distribution`, `segment`): ein
  Einzelwert für eine erzeugte Art an genau diesem Ziel.
- `{"node" | "surface": …, "pivot": [x, y, z]}`: der Pivot der Kippungen dieses Ziels (mm, in
  seinen Koordinaten), nicht vererbt; ohne Eintrag gilt der Pivot seiner Pose.

Vorrang: explizites Item > Einzelwert > Klasse des nächsten Vorfahren > `class` des Systems,
verglichen wird die gestörte Größe (ein `radius`-Item ersetzt das erzeugte `curvature_relative`
derselben Fläche).

**Kompensatoren** sind ein ungebundenes Param (Anker plus `param`) oder eine Zeile der Form
`value` (`parameter`), mit `travel_min` < 0 < `travel_max` relativ zum Wert des Prüflings vor der
Kompensation. **Kriterien** haben `id`, `operand` (ein Operand wie in `optimization`, aber ohne
`target` und `weight`) und mindestens eine Grenze: `min`, `max` (absolut) oder `max_change`
(|Wert − Nennwert|). **`monte_carlo`**: `seed` ganzzahlig in [0, 2⁵³ − 1], `trials` in [1, 2³²].

Was zusammenpasst (Art und Ziel, Segment, Grenzen, ids, Kompensatoren, Bereiche), prüft
`rtt validate` (Codes `tolerances.*`); der Leser prüft nur Schlüssel und Typen. Eine Datei vor
Schema 0.6 mit `tolerances` ist ein Lesefehler.

```json
"tolerances": {
  "class": "normal",
  "overrides": [
    {"node": "objective", "class": "precise"},
    {"surface": "L1.S2", "kind": "curvature_relative", "limit": 0.005},
    {"node": "objective", "pivot": [0.0, 0.0, 9.5]}
  ],
  "items": [
    {"id": "S3-wedge", "surface": "L1.S3", "kind": "tilt_x_deg", "limit": 0.02},
    {"id": "bfd", "parameter": "BFD", "kind": "parameter", "limit": 0.1, "distribution": "endpoint"}
  ],
  "compensators": [{"parameter": "BFD", "travel_min": -1.0, "travel_max": 1.0}],
  "criteria": [
    {"id": "spot-edge", "operand": {"type": "spot_rms", "path": "main", "field": 2}, "max": 0.03},
    {"id": "efl", "operand": {"type": "efl", "path": "main"}, "max_change": 0.5}
  ],
  "monte_carlo": {"seed": 20261012, "trials": 200}
}
```

Vollständiges Beispiel: `tests/reference/m7/achromat_tolerances.rtt.json`.

## Nichtsequenzielles Raytracing `nonsequential` (ab Schema 0.14, ADR 0057)

Der Abschnitt nennt Quellen, Detektoren und Vorgaben für das nichtsequenzielle Raytracing. Dabei
trifft ein Strahl die nächste Fläche in seinem Weg und kann sich dort teilen. Sequenzielle Pfade
und Analysen beachten den Abschnitt nicht. Alle Schlüssel sind optional:

| Schlüssel | Standard | Bedeutung |
|---|---|---|
| `splitting` | `"monte_carlo"` | `monte_carlo`: ein Zweig je Ereignis, gewählt nach Gewicht; `full`: jeder Zweig mit Gewicht > 0 |
| `seed` | 0 | Schlüssel des Zufallsgenerators (Philox-4×32-10), 0 … 2⁵³ − 1 |
| `max_depth` | 64 | ein Zweig endet nach so vielen Ereignissen, > 0 |
| `min_relative_power` | 1e-6 | ein Zweig endet unter diesem Anteil seines Startgewichts, ≥ 0 |
| `report_min_share` | 1e-4 | Pfade mit kleinerem Anteil an der Quellleistung fehlen im Strahlpfad-Report, [0, 1] |
| `sources` | `[]` | Quellen, siehe unten |
| `detectors` | `[]` | Detektoren, siehe unten |
| `bodies` | `[]` | `{"element": "L1", "rim": "absorber"}`: der erzeugte Mantel einer Linse oder Platte absorbiert statt Fresnel (`rim`: `fresnel`, Standard, oder `absorber`); ab Schema 0.18 dazu `volume_scatter` (siehe [unten](#volumenstreuung-volume_scatter-ab-schema-018-adr-0062)) |
| `stops` | `[]` | `{"element": "STO", "screen_scale": 3}`: der Schirm einer Blende reicht bis zum `screen_scale`-fachen Aperturmaß (Standard 2, > 1) |
| `scatter_rays` | 1 | ab Schema 0.16: Proben je gestreutem Zweig bei `splitting: full`, ≥ 1 (ADR 0060, Punkt 3) |
| `roulette` | aus | ab Schema 0.16: `{"threshold": w_rr}`, Russisches Roulette unter dem Gewicht w_rr > 0 (ADR 0060, Punkt 5); höchstens `min_relative_power` wirkt es nie (Warnung `nonsequential.roulette_ineffective`) |

**Quellen.** Jede Quelle hat einen Namen (eindeutig unter den Quellen) und eine Art `kind`:

- `point`: ein Punkt im Ursprung, Richtungen gleichverteilt im Kegel `max_angle_deg` um +z
  (Standard 180, Bereich (0°, 180°]);
- `collimated`: Richtung +z, Orte gleichverteilt über `shape`;
- `lambert`: Orte über `shape`, Richtungen kosinusgewichtet bis `max_angle_deg` (Standard 90,
  Bereich (0°, 90°]).

`shape` schreibt sich wie eine Apertur: `{"type": "circular", "radius": r}` oder
`{"type": "rectangular", "half_width_x": h_x, "half_width_y": h_y}`, in mm (Entscheidung 13 auf
#450). Dazu kommen:

- `power` in W (> 0) und `rays`, die Zahl der Startstrahlen je Wellenlänge (1 … 2⁴⁰);
- `sampling`: `random` (Standard) oder `grid`. Das Raster hat ⌈√N⌉² Strahlen, eine Lambert-Quelle
  mit Fläche ⌈N^(1/4)⌉⁴;
- `wavelengths`: Indizes in `wavelengths`; ohne die Liste alle. Die Leistung teilt sich nach den
  Gewichten der Wellenlängen auf;
- `pose`: wie bei Knoten, aber nur mit Zahlen (keine Params, kein `reference`, Entscheidung 14
  auf #450), lokal → global, die Strahlrichtung längs der lokalen +z-Achse;
- `relative_to`: ein JSON-Pointer auf einen Knoten des Baums, z. B. `"/root/children/1"` oder
  `"/root/children/1/surfaces/0"`. Die Pose gilt dann relativ zu dessen globalem Rahmen. Bewegt
  eine Konfiguration oder eine Toleranz den Knoten, bewegt sich die Quelle mit.

**Detektoren.** Jeder Detektor hat einen Namen (eindeutig unter den Detektoren) und eine Art:

- `irradiance`: zählt auf der Fläche `surface` eines Elements der Art `detector`. Die Fläche ist
  eine Ebene ohne Terme mit Rechteckapertur. `pixels` ist [n_x, n_y] (Standard [1, 1]). Mit
  `transparent: true` zählt der Detektor den Strahl und lässt ihn durch, sonst absorbiert er ihn.
  Ein Detektorelement ohne Eintrag absorbiert ebenfalls und zählt nur in der Leistungsbilanz.
- `intensity`: polare Intensität im Fernfeld der Strahlen, die keine Fläche mehr treffen. θ wird
  gegen die lokale +z-Achse der Pose gemessen, bis `theta_max_deg` (Standard 90, Bereich
  (0°, 180°]), φ gegen ihre +x-Achse. `bins` ist [n_θ, n_φ] (Standard [1, 1]). `pose` und
  `relative_to` gelten wie bei den Quellen; nur die Drehung zählt.

Was `validate` prüft (Codes `nonsequential.*`, siehe `docs/diagnostics.md`): leere und doppelte
Namen, die Bereiche aller Zahlen, Flächen, Elemente und Pointer, die es nicht gibt, einen
Irradiance-Detektor auf einer Fläche, die zu keinem aktiven Detektorelement gehört, zwei Detektoren
auf derselben Fläche mit verschiedenem `transparent`, und doppelte Einträge unter `bodies` oder
`stops`.

```json
"nonsequential": {
  "splitting": "full",
  "sources": [
    {"name": "LED", "kind": "lambert", "pose": {"position": [0.0, 0.0, -5.0]},
     "relative_to": "/root/children/0", "shape": {"type": "circular", "radius": 0.5},
     "max_angle_deg": 60.0, "power": 0.1, "rays": 100000, "wavelengths": [0]}
  ],
  "detectors": [
    {"name": "screen", "kind": "irradiance", "surface": "IMG", "pixels": [100, 100]},
    {"name": "far", "kind": "intensity", "theta_max_deg": 90.0, "bins": [90, 36]}
  ],
  "bodies": [{"element": "L1", "rim": "absorber"}],
  "stops": [{"element": "stop", "screen_scale": 3.0}]
}
```

Die Migration 0.13 → 0.14 ändert nur die Version. Der Abschnitt in einer Datei vor 0.14 ist ein
Lesefehler. Beispiele: `tests/reference/m9/` (die Abnahmefälle von ADR 0057, Punkt 11).

## Oberflächenstreuung `scatter` (ab Schema 0.16, ADR 0060)

Eine Fläche kann im nichtsequenziellen Raytracing streuen. Das optionale Feld hat vier optionale
Einträge:

```json
"scatter": {
  "reflect": {"type": "lambert", "rho": 0.01},
  "transmit": {"type": "abg", "a": 0.001, "b": 0.0001, "g": 2.0},
  "target": {"element": "image"},
  "q": 0.3
}
```

- `reflect` streut in den Halbraum des reflektierten Zweigs (auch bei Totalreflexion),
  `transmit` in den des gebrochenen Zweigs.
- Modelle, alle Parameter Zahlen (keine Params, keine Toleranzziele):
  - `{"type": "lambert", "rho": ρ}`, BSDF ρ/π, 0 ≤ ρ ≤ 1;
  - `{"type": "gauss", "tis": T, "sigma": s}`, Gauß in den Richtungskosinus um die spiegelnde
    Richtung mit dem 1/e-Radius s > 0, Integral T über die ganze Ebene, 0 ≤ T ≤ 1;
  - `{"type": "abg", "a": A, "b": B, "g": g}`, BSDF A/(B + |β − β₀|^g) in 1/sr, A ≥ 0, B > 0,
    g ≥ 0;
  - `{"type": "table", "name": "KATALOG:NAME"}`, eine tabellierte BSDF (Katalog
    `raytatouille-bsdf`, ADR 0060, Punkt 6).
- `target`: Zielhilfe, entweder `{"element": NAME}` (die umschließende Kugel des Elements) oder
  `{"sphere": {"centre": [x, y, z], "radius": r}}` in globalen Koordinaten, mm, r > 0. `q` ist
  der Anteil der Proben, die zum Ziel gezogen werden, 0 < q < 1, Standard 0,5; `q` ohne `target`
  ist ein Fehler.

Was `validate` prüft (Codes `scatter.*`, siehe `docs/diagnostics.md`): die Bereiche der Parameter
und von `q`, den Radius der Kugel, ein Ziel, das kein Element nennt, die Form `KATALOG:NAME` und
eine Zielhilfe ohne Modell. Streuung an einer Seite ohne Zweig gibt eine Warnung: `transmit` an
einem Absorber, einem idealen Spiegel oder einer Fläche eines Elements `mirror` (die Rückseite
absorbiert), `reflect` an einem Absorber, idealen Polarisator, Retarder, einer idealen Linse oder
Zylinderlinse und jede Streuung an einer Detektorfläche. Sequenzielle Pfade, Analysen und Optimierung beachten `scatter` nicht.

**Wirkung im nichtsequenziellen Tracer** (ADR 0060, Punkte 2 und 3): Ein Zweig mit dem Gewicht
w auf einer Seite mit Modell teilt sich in den spiegelnden Zweig w·(1 − TIS) und den gestreuten
Zweig w·TIS. Bei Monte Carlo wird einer davon nach Gewicht gewählt; beim vollen Splitting wird
der gestreute Zweig zu `scatter_rays` Proben mit je w·TIS/n. Jede Beugungsordnung streut um ihre
eigene Richtung. Eine Fläche zwischen gleichen Medien, auch die Öffnung einer Blende, streut mit
einem `transmit`-Modell (sonst durchläuft der Strahl sie ohne Ereignis); eine Blende ohne
Apertur hat im Tracer keine Fläche und streut nicht. Erzeugte Flächen
(Mantel, Schulter) und Detektorflächen streuen nicht; Streuung an einem Kristallelement ist ein
Fehler beim Kompilieren (`scatter.crystal`).

**Zielhilfe** (ADR 0060, Punkt 4): Mit `target` wird eine Streurichtung mit der Wahrscheinlichkeit
`q` gleichverteilt aus dem Kegel zur Zielkugel gezogen, sonst aus dem Modell. Bei einem Element
als Ziel ist das die Kugel um den Hüllquader seiner Flächen. Das Gewicht der Probe ist das
MIS-Gewicht; der Erwartungswert bleibt gleich, die Streuung um ihn wird kleiner, wenn das Ziel
klein ist. Den Unterschied zum nominalen Gewicht bucht die Bilanzspur `target`. Liegt der
Trefferpunkt in der Zielkugel, wird nur aus dem Modell gezogen.

**Russisches Roulette** (ADR 0060, Punkt 5): Ein Zweig mit einem Gewicht unter `threshold`
überlebt mit der Wahrscheinlichkeit Gewicht/`threshold` und bekommt das Gewicht `threshold`.
Das gilt für alle Zweige, nicht nur für gestreute. Die getötete Leistung und den Gewinn der
Überlebenden bucht die Bilanzspur `roulette` mit Vorzeichen; die Bilanz bleibt Lauf für Lauf
geschlossen.

Annahmen des Modells: Ein gestreuter Strahl ist unpolarisiert. Fresnel-Faktoren und
Beschichtungen gelten beim spiegelnden Winkel, nicht beim Streuwinkel.

`lambert` streut TIS = ρ mit Richtungen kosinusgewichtet um die Flächennormale. `gauss` und
`abg` streuen um die spiegelnde Richtung β⃗₀; ihr TIS ist das Integral von f über den
Einheitskreis der Richtungskosinus und wird deshalb bei streifendem Einfall kleiner (keine
Renormierung). Die Richtungen werden genau im Kreis gezogen. Ein ABg-Modell, dessen TIS bei
senkrechtem Einfall, 2πA∫₀¹ r/(B + r^g) dr, über 1 liegt, ist ein Fehler
(`scatter.parameter_invalid` an `…/a`).

**Tabellen** (`{"type": "table", "name": "KATALOG:NAME"}`, ADR 0060, Punkt 6) kommen aus einem
BSDF-Katalog im Format `raytatouille-bsdf` (Schema `schema/raytatouille-bsdf.schema.json`,
Version 0.1.0). Er wird wie die Beschichtungskataloge geladen; `validate` und der Roundtrip
brauchen ihn nicht, `compile` löst den Bezug auf. Je Eintrag:

- `theta_i_deg`: Einfallswinkel in Grad, aufsteigend in [0°, 90°);
- `phi_i_deg` (optional, anisotrope Rauheit): Azimute des Einfalls in Grad, aufsteigend in
  [0°, 360°);
- `wavelengths_um`: Wellenlängen in µm, aufsteigend, > 0;
- `cells`: n Zellen je Achse auf [−1, 1]² in den Richtungskosinus α, β der Streurichtung;
- `theta_s_max_deg`: der Gültigkeitskegel, Standard 90°;
- `bsdf`: die diffuse BSDF in sr⁻¹ als Array `{"dtype": "float64", "shape": [...], "values":
  [...]}` in C-Ordnung mit der Form [n_φ,] n_θ, n_λ, n, n (Zeile β, Spalte α);
- optional `standard_error` (gleiche Form), `specular` (gemessener spiegelnder Anteil, Form
  [n_φ,] n_θ, n_λ) und `provenance` (`solver`, `version`, `realizations`, `sigma_um`,
  `correlation_length_um`, `material`).

Ohne `phi_i_deg` liegt +α in der Einfallsebene, längs der Tangentialkomponente der spiegelnden
Richtung; mit `phi_i_deg` stehen α, β in den lokalen Achsen der Fläche (+β = n × +α mit der
Flächennormalen n). Ein Zellwert gilt für den
Teil der Zelle im Kreis mit Radius sin θ_s,max. `compile` interpoliert linear auf die
Wellenlängen des Systems und meldet als Fehler:

- eine Systemwellenlänge außerhalb der Tabelle (`scatter.table_wavelength`);
- TIS > 1 oder gemessenen spiegelnden Anteil + TIS > 1 (`scatter.table_tis`);
- eine Tabelle, die nicht geladen ist (`scatter.table_unknown`).

Deckt eine Tabelle nicht 0° bis mindestens 85° ab, warnt `compile` (`scatter.table_range`);
außerhalb gilt der nächste Tabellenwert. Zwischen den Einfallswinkeln (und Azimuten) mischt der
Tracer die Nachbarn mit den linearen Gewichten; das ergibt genau die linear interpolierte BSDF.
Große Arrays in `.npy`-Nebendateien liest Raytatouille noch nicht. Den Katalog lädt man mit
`rtt nonseq … --bsdf <datei|verzeichnis>` (ebenso `rtt trace` und `rtt analyze`) oder in Python
mit `rt.BsdfLibrary` und `bsdfs=` an `rt.compile` und `rt.nonseq.trace`. Ohne ihn kompiliert ein
System mit `table` nicht (`scatter.table_unknown`). In `rtt optimize`, der Optimierung und
Toleranzierung in Python und `rt.compile_with_ghosts` lässt sich noch kein BSDF-Katalog
übergeben; ein System mit `table` kompiliert dort deshalb nicht. Beispiel:
`tests/catalogs/bsdf/demo.json`.

Die Migration 0.15 → 0.16 ändert nur die Version. `scatter`, `scatter_rays` und `roulette` in
einer Datei vor 0.16 sind Lesefehler. Beispiel: `tests/reference/m9/plate_scatter.rtt.json`.

## Netzkörper `nonsequential.meshes` (ab Schema 0.17, ADR 0061)

Ein Netzkörper ist ein geschlossenes Dreiecksnetz, etwa aus Nurbforge (`nurbforge.mesh.bem_mesh`
mit `order=1`). Innen liegt sein Material, außen die Umgebung. Nur der nichtsequenzielle Tracer
sieht ihn; sequenzielle Pfade, Paraxialrechnung, Layout und Analysen ignorieren ihn. Jedes
Dreieck hat seine eigene ebene Normale, es gibt keine geglätteten Normalen.

```json
"nonsequential": {
  "meshes": [{
    "name": "Würfel",
    "pose": {"position": [0, 0, 20]},
    "relative_to": "/root/children/0",
    "material": "SCHOTT:N-BK7",
    "interaction": {"type": "fresnel"},
    "nodes": [0, 0, 0, 1, 0, 0, 1, 1, 0, …],
    "triangles": [0, 2, 3, 0, 3, 1, …]
  }]
}
```

| Schlüssel | Pflicht | Inhalt |
|---|---|---|
| `name` | ja | eindeutig unter den Netzen |
| `pose`, `relative_to` | nein | wie bei einer Quelle: nur Zahlen, relativ zum globalen Rahmen des Knotens unter dem JSON-Pointer `relative_to`, sonst global; keine Toleranzen |
| `material` | bei `fresnel` und `coating` | Materialbezug wie bei Elementen; wirkungslos bei `absorber` und `ideal_mirror`. Das Kristallobjekt eines Elements lehnt `validate` ab (`nonsequential.mesh_crystal`). |
| `interaction` | nein | wie an einer Fläche: `{"type": "fresnel"}` (Standard), `{"type": "absorber"}`, `{"type": "ideal_mirror"}` oder `{"type": "coating", "name": "KATALOG:NAME"}`; bei `coating` ist das Material das Substrat |
| `scatter` | nein | Streuung wie an einer Fläche (Abschnitt oben) |
| `volume_scatter` | nein | ab Schema 0.18: Streuung im Volumen des Netzes ([unten](#volumenstreuung-volume_scatter-ab-schema-018-adr-0062)) |
| `nodes` | ja | Ecken x0, y0, z0, x1, … in mm, flach (ein Array (N, 3) zeilenweise) |
| `triangles` | ja | Dreiecke als 0-basierte Indizes i0, j0, k0, …, gegen den Uhrzeigersinn von außen gesehen; höchstens 2²¹ Dreiecke |

`validate` prüft jedes Netz; alle Befunde sind Fehler. Geprüft werden:

- Länge der Listen (Vielfache von 3, mindestens ein Dreieck): `nonsequential.mesh_list`;
- Größe: `nonsequential.mesh_size`;
- endliche Ecken (`nonsequential.mesh_node`) und gültige Indizes (`nonsequential.mesh_index`);
- keine Dreiecke mit doppelter Ecke oder Fläche 0 und keine Komponente ohne Volumen:
  `nonsequential.mesh_degenerate`;
- geschlossen, also jede Kante genau zweimal: `nonsequential.mesh_open`;
- einheitlich orientiert, also jede gerichtete Kante höchstens einmal:
  `nonsequential.mesh_orientation`;
- die Orientierung jeder Komponente passend zu ihrer Schachtelung (außen nach außen, ein
  Hohlraum nach innen, eine Insel im Hohlraum wieder nach außen): `nonsequential.mesh_nesting`;
- Material und Interaktion: `nonsequential.mesh_crystal`, `nonsequential.mesh_material`,
  `nonsequential.mesh_interaction`.

Die Schachtelung bestimmt die verallgemeinerte Windungszahl (Jacobson et al. 2013). Viele Komponenten sind günstig, solange sie nicht ineinander liegen; eine Schale mit vielen Hohlräumen kostet ihre Dreieckszahl je Hohlraum. Nicht geprüft
werden Selbstdurchdringung und das Verhältnis zu anderen Körpern: Netze berühren und schachteln
sich nicht, weder untereinander noch mit Elementkörpern, und dünne Elemente liegen nicht in einem
Netz (ADR 0061, Punkt 6). Die Migration 0.16 → 0.17 ändert nur die Version; `meshes` in einer
Datei vor 0.17 ist ein Lesefehler. Beispiel: `tests/reference/m9/mesh_cube.rtt.json` (Würfel aus
Nurbforge).

## Volumenstreuung `volume_scatter` (ab Schema 0.18, ADR 0062)

Ein Körper kann im Volumen streuen: Der Strahl legt eine freie Weglänge aus einem
Streukoeffizienten zurück und ändert dann seine Richtung nach einer Phasenfunktion. Anwendungen
sind Diffusoren, trübe Medien und Streulicht in Gläsern. Das optionale Feld steht an einem Eintrag
von `nonsequential.bodies` (Linse oder Platte, in allen Segmenten gleich) und von
`nonsequential.meshes`:

```json
"bodies": [{"element": "Diffusor", "volume_scatter": {
  "mu_s": 0.5,
  "phase": {"type": "henyey_greenstein", "g": 0.8}
}}]
```

| Schlüssel | Pflicht | Inhalt |
|---|---|---|
| `mu_s` | ja | Streukoeffizient μ_s in 1/mm, endlich und > 0, für alle Wellenlängen |
| `phase` | ja | Objekt mit `type`; bisher nur `"henyey_greenstein"` mit `g` ∈ (−1, 1) (Mittelwert ⟨cos θ⟩ des Ablenkwinkels; g > 0 streut vorwärts, g = 0 isotrop; MCML Gl. (3.18)) |

Die Absorption bleibt beim komplexen Index des Materials; Streuweglänge und Dämpfung sind
unabhängig. `validate` prüft μ_s und g (Fehler `nonsequential.volume_scatter_invalid`), lehnt einen
Kristallkörper ab (`nonsequential.volume_scatter_crystal`) und warnt vor einem Körper, in den kein
Strahl kommt, weil alle seine Flächen `absorber` oder `ideal_mirror` sind
(`nonsequential.volume_scatter_unreachable`). Die Migration 0.17 → 0.18 ändert nur die Version;
`volume_scatter` in einer Datei vor 0.18 ist ein Lesefehler.

**Stand:** Modell, Datei und Python-Klassen (`model.VolumeScatter`, `model.HenyeyGreenstein`) gibt
es mit PR 1 von ADR 0062. Der Tracer streut seit PR 2 im Volumen: Er zieht in jedem Stück im Körper
die freie Weglänge aus μ_s und die Richtung aus der Henyey-Greenstein-Funktion; die Absorption des
komplexen Index wirkt unabhängig davon. Der gestreute Strahl gilt als unpolarisiert (Annahme des
Modells, wie bei der Oberflächenstreuung, ADR 0060, Punkt 2). Das Ergebnisformat trägt die Bilanzspur
`volume_scattered` und den Pfadschritt `VOLUME_SCATTER` erst mit PR 3. Beispiel:
`tests/reference/m9/volume_diffuser.rtt.json`.

## Pfade

`"events": "auto"` besucht alle Flächen in Baumreihenfolge: Linsen und Platten brechen, Spiegel
reflektieren, dünne Elemente, Blenden und Detektoren lassen durch. Zwei Fälle lehnt "auto" mit einem
Kompilierfehler ab: eine Platte aus einem Material mit mehr als zwei Flächen (Prisma, Würfel) und
ein Spiegel mit Substrat und mehreren Flächen (Mangin-Spiegel). Dort und wo "auto" sonst nicht
reicht (Strahlteiler, Doppeldurchgang), steht eine explizite Liste:

```json
"events": [{"surface": "P.S1"}, {"surface": "P.S2", "kind": "reflect"}]
```

`kind` ist `refract` (Standard), `reflect`, `transmit`, `ordinary` oder `extraordinary`. Eine
Beugungsordnung steht als `"order": m` an einem beliebigen Ereignis einer Fläche mit `phases`
(ADR 0025), z. B. `{"surface": "G.S1", "kind": "reflect", "order": 1}` für ein
Reflexionsgitter; an Flächen ohne Phasenschicht ist `order` ≠ 0 ein Fehler. Die frühere Art
`diffract` (bis Schema 0.2) liest `rtt` als `transmit` mit derselben Ordnung.

## Beispiel 1: Plankonvex-Singlet

Das ist die kleinste sinnvolle Datei (f ≈ 100 mm; geprüft: EFL = 100,0527 mm in Luft, der
Standardumgebung). Die Blende liegt bei z = 0, die Linse bei z = 5 mm, ihre zweite Fläche 4 mm
dahinter, der Detektor im paraxialen Fokus bei z = 106,442 mm.

```json
{
  "schema_version": "0.18.0",
  "name": "Plankonvex-Singlet",
  "units": {"length": "mm", "wavelength": "um"},
  "wavelengths": [{"um": 0.4861}, {"um": 0.5876, "reference": true}, {"um": 0.6563}],
  "aperture": {"type": "epd", "value": 20.0},
  "fields": {"type": "angle_deg", "points": [{}, {"y": 3.5}, {"y": 5.0}]},
  "root": {"type": "assembly", "name": "system", "children": [
    {"type": "stop", "name": "stop",
     "surfaces": [{"id": "STO", "aperture": {"type": "circular", "radius": 10.0}}]},
    {"type": "lens", "name": "L1", "pose": {"position": [0, 0, 5.0]}, "material": "CONST:1.5168",
     "surfaces": [
       {"id": "L1.S1", "shape": {"base": {"type": "conic", "radius": 51.68}},
        "aperture": {"type": "circular", "radius": 12.7}},
       {"id": "L1.S2", "pose": {"position": [0, 0, 4.0]},
        "aperture": {"type": "circular", "radius": 12.7}}]},
    {"type": "detector", "name": "image", "pose": {"position": [0, 0, 106.442]},
     "surfaces": [{"id": "IMG"}]}
  ]},
  "paths": [{"name": "main", "events": "auto"}]
}
```

## Beispiel 2: verkittetes Dublett mit Katalogglas

Eine Linse mit drei Flächen und zwei Segmenten. `material` ist eine Liste mit einem Eintrag
je Segment. Die Positionen der Flächen sind relativ zum Element (4,0 mm und 6,5 mm hinter der
ersten Fläche). Es braucht einen Katalog mit N-LAK9 und N-SF5 (EFL ≈ 60,59 mm).

```json
{"type": "lens", "name": "L1", "pose": {"position": [0, 0, 5.0]},
 "material": ["SCHOTT:N-LAK9", "SCHOTT:N-SF5"],
 "surfaces": [
   {"id": "L1.S1", "shape": {"base": {"type": "conic", "radius": 62.0}}},
   {"id": "L1.S2", "pose": {"position": [0, 0, 4.0]},
    "shape": {"base": {"type": "conic", "radius": -44.0}}},
   {"id": "L1.S3", "pose": {"position": [0, 0, 6.5]},
    "shape": {"base": {"type": "conic", "radius": -130.0}}}]}
```

## Beispiel 3: Hohlspiegel mit Blende

Der Spiegel liegt bei z = 0 und der Detektor im Fokus bei z = −100 mm. Die Blende davor ist nötig,
sonst lassen sich keine Strahlen über die Pupille erzeugen. Die Schnittweite (BFL) ist |R|/2 =
100 mm; die EFL ist 1/Φ und in Luft |R|/(2 n_Luft) ≈ 99,97 mm.

```json
"children": [
  {"type": "stop", "name": "stop", "pose": {"position": [0, 0, -30.0]},
   "surfaces": [{"id": "STO", "aperture": {"type": "circular", "radius": 10.0}}]},
  {"type": "mirror", "name": "M",
   "surfaces": [{"id": "M",
     "shape": {"base": {"type": "conic", "radius": -200.0, "conic": -1.0}},
     "aperture": {"type": "circular", "radius": 20.0},
     "interaction": {"type": "ideal_mirror"}}]},
  {"type": "detector", "name": "focus", "pose": {"position": [0, 0, -100.0]},
   "surfaces": [{"id": "F"}]}
]
```

## Dateien per Python-Skript erzeugen

Am robustesten baut man das Dictionary im Code und schreibt es mit `json.dump`. Dieses Skript
(geprüft, EFL = 97,631 mm für R1 = 100, R2 = −100) erzeugt ein Singlet aus Parametern:

```python
import json

def singlet(r1, r2, dicke, glas="CONST:1.5168", epd=20.0, bild_abstand=95.0, halbdurchmesser=12.7):
    """Eine Linse hinter einer Blende. Radien in mm (0 = plan), Dicke in mm."""
    ap = {"type": "circular", "radius": halbdurchmesser}

    def flaeche(id_, radius, z=None):
        f = {"id": id_, "aperture": ap}
        if z:
            f["pose"] = {"position": [0, 0, z]}
        if radius:
            f["shape"] = {"base": {"type": "conic", "radius": radius}}
        return f

    z_linse = 5.0
    return {
        "schema_version": "0.18.0", "name": f"Singlet R1={r1} R2={r2}",
        "units": {"length": "mm", "wavelength": "um"},
        "wavelengths": [{"um": 0.4861}, {"um": 0.5876, "reference": True}, {"um": 0.6563}],
        "aperture": {"type": "epd", "value": epd},
        "fields": {"type": "angle_deg", "points": [{}, {"y": 5.0}]},
        "root": {"type": "assembly", "name": "system", "children": [
            {"type": "stop", "name": "stop",
             "surfaces": [{"id": "STO", "aperture": {"type": "circular", "radius": epd / 2}}]},
            {"type": "lens", "name": "L1", "pose": {"position": [0, 0, z_linse]}, "material": glas,
             "surfaces": [flaeche("L1.S1", r1), flaeche("L1.S2", r2, z=dicke)]},
            {"type": "detector", "name": "image",
             "pose": {"position": [0, 0, z_linse + dicke + bild_abstand]}, "surfaces": [{"id": "IMG"}]},
        ]},
        "paths": [{"name": "main", "events": "auto"}],
    }

with open("meine_linse.rtt.json", "w", encoding="utf-8") as f:
    json.dump(singlet(100.0, -100.0, 5.0), f, indent=2)
```

Alternativ: im Explorer unter **System bauen** eine Flächentabelle ausfüllen und über
**System-Datei → Als .rtt.json speichern** die fertige Datei herunterladen.

## Flächentabelle (CSV, ADR 0045, Punkt 7)

Eine Linsentabelle für Tabellenprogramme. Sie enthält nur die Flächen eines koaxialen Systems;
Wellenlängen, Felder, Systemapertur und Umgebung bleiben in der `.rtt.json`-Datei. Beim Einlesen
ersetzt die Tabelle Baum, Objekt und Blende eines Basissystems.

```powershell
rtt export system.rtt.json linsen.csv --catalog schott.agf          # schreiben
rtt import linsen.csv neu.rtt.json --base system.rtt.json --catalog schott.agf
```

C++: `rtt::io::write_surface_table`, `read_surface_table` in `rtt/io/surface_table.hpp`.

**Format** (RFC 4180, Abschnitt 2):
- UTF-8, Komma als Trenner, jede Zeile mit gleich vielen Feldern.
- Geschrieben wird CRLF, gelesen werden CRLF und LF; ein BOM wird übergangen.
- Felder mit Komma, Anführungszeichen oder Zeilenumbruch stehen in Anführungszeichen, ein
  Anführungszeichen darin wird verdoppelt.
- Leerzeichen gehören zum Feld: `" 50"` ist keine Zahl.
- Zahlen in der kürzesten Form, die beim Lesen denselben Wert gibt.

**Kopfzeile:** genau diese Spalten, gelesen in beliebiger Reihenfolge. Eine fehlende, unbekannte
oder doppelte Spalte ist der Fehler `table.column`.

| Spalte | Inhalt |
|---|---|
| `row` | `object` (erste Zeile nach der Kopfzeile) oder `surface` |
| `surface` | Flächen-ID |
| `element`, `kind` | Elementname und Art (`lens`, `plate`, `mirror`, `thin_element`, `stop`, `detector`); aufeinanderfolgende Zeilen mit demselben Namen bilden ein Element |
| `shape` | `plane`, `conic`, `even_asphere` |
| `radius`, `conic` | R in mm, Konik |
| `a4` … `a16` | Asphärenkoeffizienten in mm^(1−n) |
| `thickness` | Abstand zum Scheitel der nächsten Zeile längs z in mm, nach einem Spiegel negativ; beim Objekt der Abstand zur ersten Fläche oder `Infinity`; in der letzten Zeile leer |
| `material` | Medium hinter der Fläche (`KATALOG:NAME`, `CONST:…`, leer = Umgebung); bei Spiegeln, Blenden, dünnen Elementen, Detektoren und der letzten Fläche einer Linse leer; beim Objekt das Objektmedium |
| `aperture`, `aperture_1`, `aperture_2` | `circular` (Radius, Innenradius), `rectangular` bzw. `elliptical` (Halbbreiten x, y) oder leer |
| `stop` | `true` an der Blende, sonst leer |
| `focal_length`, `object_distance` | ideale Linse eines dünnen Elements, mm |

**Regeln:**
- Die Objektzeile enthält nur `thickness` und `material`.
- Ein leeres `conic`, `a4` … `a16` oder ein leerer Innenradius ist 0, und 0 wird dort leer
  geschrieben. Ein leerer `radius` gehört zu `plane`.
- `stop` = `true` an einer Zeile der Art `stop` macht das Element zur Blende, an jeder anderen
  Zeile setzt es `aperture.stop` auf ihre ID.
- Beim Einlesen entsteht die kanonische Form: flacher Baum, erstes Element bei z = 0, alle
  weiteren Elemente und Flächen `relative_to_preceding` mit (0, 0, t), ein automatischer Pfad.
  Spiegel werden `ideal_mirror`.
- Die Tabelle hält nur Werte: Optimierungsvariablen und Grenzen der Parameter, Pivot und
  Reihenfolge der Posen und ein ausdrücklich gesetztes Objektmedium gleich der Umgebung
  entfallen ohne Warnung.
- Eine leere Zeile am Ende der Datei wird übergangen.
- Was im Basissystem auf den alten Baum verweist, entfällt mit der Warnung `table.base_dropped`:
  weitere Pfade, `optimization`, `tolerances`, `parameters`, `configurations`. Gebundene Werte des
  Basissystems behalten den Wert der Konfiguration 0.
- **Fehler** tragen die Zeile, in der das Feld beginnt, und die Nummer des Feldes (`table.parse`,
  `table.column`, `table.value`, `table.duplicate`), siehe `docs/diagnostics.md`. Am Ende laufen
  `validate` und `compile`; ein Fehler dort wird `table.invalid_result`.
- **Schreiben:** nur koaxiale Systeme, mit denselben Fehlern `export.*` wie der ZMX-Export.
  Anders als dort sind `CONST:`, `VACUUM`, jede Umgebung und eine ideale Linse mit
  `object_distance` erlaubt. Eine `odd_asphere` und andere Formen sind `export.surface_unsupported`.
- **Excel mit deutscher Einstellung** schreibt `;` und Dezimalkomma; das gibt `table.parse` mit
  einem Hinweis. Als CSV mit Komma und Dezimalpunkt speichern. Tabellenprogramme speichern oft nur
  15 Stellen; das ist eine Grenze des Programms, nicht des Formats.

## Linsenkataloge (`raytatouille-lenses`, ADR 0053)

Ein Linsenkatalog ist eine eigene JSON-Datei mit Lagerlinsen: Einzellinsen, verkittete Dubletts
und Tripletts. Er beschreibt nur Linsen, keine Blende und keine Systemdaten; die Konstruktionshelfer
der Python-API (`rt.design.from_catalog`) machen aus einem Eintrag ein System. Herstellerdaten
gehören nicht ins Repository; das Beispiel `tests/catalogs/lenses/demo.json` hat ausgedachte
Namen. Eine feste Dateiendung gibt es nicht, erkannt wird das Format an `format`.

```json
{
  "format": "raytatouille-lenses", "schema_version": "0.1.0", "catalog": "DEMO",
  "lenses": [
    {"name": "ACH-25-100", "kind": "doublet", "description": "Achromat, f etwa 100 mm",
     "radii": [61.5, -35.2, -136.9], "thicknesses": [6.0, 3.0],
     "materials": ["SCHOTT:N-BK7", "SCHOTT:F2"], "diameter": 25.4}
  ]
}
```

| Schlüssel | singlet | doublet (verkittet) | triplet |
| --- | --- | --- | --- |
| `radii` (mm, `null` = plan, nicht 0) | 2 | 3 | 6 |
| `thicknesses` (mm, > 0) | 1 | 2 | 3 |
| `gaps` (mm, ≥ 0, Luftabstände) | fehlt | fehlt | 2 |
| `materials` (`KATALOG:NAME`, nicht leer) | 1 | 2 | 3 |

- Radien in Reihenfolge entlang +z mit dem Vorzeichen des Systemformats (Krümmungsmittelpunkt in +z:
  positiv). `gaps` zählt vom Scheitel der hinteren Fläche einer Linse zum Scheitel der nächsten.
- `diameter` (optional, mm, > 0) ist der freie Durchmesser jeder Fläche; `description` ist
  optional.
- Katalog- und Linsennamen sind nicht leer und enthalten kein `:`; Linsennamen sind im Katalog
  eindeutig.
- Die Materialien werden erst beim Kompilieren aufgelöst.
- Der Parser ist strikt wie bei System- und Coating-Dateien: Unbekannte Schlüssel, falsche Typen und
  falsche Anzahlen sind Fehler mit Datei und JSON-Pointer (`LensCatalogError`). Das Schema steht in
  `schema/raytatouille-lenses.schema.json`.

C++: `rtt::io::load_lens_catalog`, `parse_lens_catalog` in `rtt/io/lens_catalog.hpp`.

## Prüfen und laden

```powershell
rtt validate meine_linse.rtt.json                  # Format und Konsistenz
python -c "import raytatouille as rt; s = rt.load('meine_linse.rtt.json'); print(rt.validate(s))"
python -m streamlit run rtt_explorer.py            # dann links "Datei hochladen"
```

Das JSON-Schema des Formats liefert das Python-Paket mit: `rt.schema()` gibt es als `dict` zurück
(ebenso `rt.schema("result")` und `rt.schema("coatings")`), etwa für Editoren mit Auswahllisten und
Beschreibungen.

Eine leere Liste bei `rt.validate` heißt, es gibt keine Befunde. Fehler nennen den JSON-Pointer der
betroffenen Stelle, z. B. `/root/children/1/surfaces/1/id`. Für Glaskataloge und Coatings
(`KATALOG:NAME`) braucht `rt.compile` die passenden Bibliotheken, der Explorer lädt sie anhand der
Referenzen in der Datei aus `tests/catalogs` oder aus hochgeladenen Dateien.

## Häufige Fehler

| Meldung oder Symptom | Ursache |
| --- | --- |
| `exactly one wavelength must be the reference, found 0` | keine oder mehrere Wellenlängen mit `"reference": true` |
| `duplicate surface id` | zwei Flächen mit gleicher `id` |
| `unknown material reference 'SCHOTT:…'` | Glas fehlt im geladenen Katalog (oder falscher Katalogname) |
| `the path has no stop to aim at` | Es gibt keine Blende. Spot, Fans und OPD brauchen eine, im Explorer hilft ein freies Bündel. |
| `Zernike sag terms are not supported before M8` | Zernike-Terme sind im Schema, werden aber noch nicht kompiliert |
| `tilted against the z axis` | Das System ist gekippt, paraxiale Daten und Seidel gibt es nur für rotationssymmetrische Systeme. Spot und Trace gehen trotzdem. |
| Die Fläche erscheint im Layout riesig | Fläche ohne `aperture`: Die Bibliothek schneidet sie an ihrem Formbereich (halbe Kugel). `aperture` angeben. |
