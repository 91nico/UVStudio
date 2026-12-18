# UV Studio

Windows-Desktop-App für KI-gestütztes UV-Unwrapping von 3D-Modellen für Blender-Workflows.

## Funktionen
- **Import per Drag-and-drop:** `.fbx` (direkt über ufbx, ohne Blender), `.obj`, `.glb`/`.gltf`, `.ply`, `.stl`. Quads und N-Gons bleiben erhalten.
- **KI-Objekterkennung:** CLIP ViT-B/32 läuft lokal über ONNX Runtime und erkennt das Objekt per Zero-Shot aus 5 gerenderten Ansichten. Messbare Formmerkmale wie harte Kanten, Planarität und Genus fließen zusätzlich ein. Aus dem Ergebnis wählt die App ein Unwrap-Profil: Organisch, Hard Surface, Architektur, Rotationskörper, Gelände oder Stoff.
- **Automatische Seams:** harte Kanten nach Profilwinkel plus Chart-Segmentierung durch xatlas.
- **Entfaltung:** xatlas (immer verfügbar) oder optional Blender (Angle Based, Conformal, Minimum Stretch).
- **Island-Packing:** einheitliche Texeldichte, Ausrichtung auf das kleinste Rechteck, Skyline-Packing mit Padding in Pixeln.
- **Verzerrungsanalyse:** Stretch-Heatmap, Flächen- und Winkelverzerrung, gespiegelte Dreiecke, UV-Abdeckung.
- **Export:** `.obj` und `.glb` direkt, `.fbx` mit UVMap und markierten Seams über Blender. Dazu ein UV-Layout als PNG.

## Start (Entwicklung)
Voraussetzung: Python 3.10–3.12 (64 bit). Danach `run.bat` doppelklicken. Beim ersten Start legt das Skript eine virtuelle Umgebung an und installiert die Abhängigkeiten.

## EXE bauen
`build.bat` ausführen. Das Ergebnis liegt unter `dist\UVStudio\UVStudio.exe` und kann komplett weitergegeben werden.

## KI-Modell
Beim ersten Start der Analyse wird das Modell einmalig von Hugging Face geladen (`Xenova/clip-vit-base-patch32`, etwa 150 MB). Es wird unter `%LOCALAPPDATA%\UVStudio\models` gespeichert. Danach läuft die Analyse vollständig offline.

## Blender (optional)
Blender wird nur für den FBX-Export und das Blender-Unwrap-Backend gebraucht. Die App sucht es automatisch unter `C:\Program Files\Blender Foundation\Blender *`, in Steam und im PATH. Alternativ lässt sich der Pfad in den Einstellungen oder über die Umgebungsvariable `BLENDER_PATH` festlegen. OBJ und GLB importiert Blender direkt, auch ohne FBX-Export.

## Hinweise
- FBX speichert keine Seam-Markierungen. Beim FBX-Export markiert Blender die Seams im Mesh, beim erneuten Import sind sie aber nicht mehr enthalten. Die UVs bleiben erhalten.
- Die FBX-Analyse mit ufbx läuft in einem eigenen Hilfsprozess, weil die ufbx-Bindings beim Aufräumen abstürzen können.
