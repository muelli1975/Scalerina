# Scalerina 1.2 · Entwicklungsstand

[Programmordner, Dokumentation und Prüfablauf](docs/standards/Gestaltungs-und-Bedienstandard_0.18.md#programmordner-und-projektstruktur)

Maßgeblich ist der [gemeinsame Gestaltungs- und Bedienstandard 0.18](docs/standards/Gestaltungs-und-Bedienstandard_0.18.md). Er enthält die Regeln für Ausgabeprofile, Abstände, Bedienhilfen, Vorschau und Fensterstart. Die folgenden Nachweise sind versionsgebunden.

## Geltungsbereich und Nachweise

- [Startgeschwindigkeit und Bedienbarkeit](docs/standards/Gestaltungs-und-Bedienstandard_0.18.md#startgeschwindigkeit-und-bedienbarkeit) gelten für die Paketprüfung. Für alle geöffneten Menüs gilt [Variante A](docs/standards/Gestaltungs-und-Bedienstandard_0.18.md#native-menüs-variante-a). Die Regeln für die getrennte [Eingabe und Ausgabe](docs/standards/Gestaltungs-und-Bedienstandard_0.18.md#eingabe-und-ausgabe) und [ExifTool und Bildmetadaten](docs/standards/Gestaltungs-und-Bedienstandard_0.18.md#exiftool-und-bildmetadaten) bleiben bestehen. Fassung 0.16 legt die beiden Varianten für [Status und Fortschritt](docs/standards/Gestaltungs-und-Bedienstandard_0.18.md#status-und-fortschritt) fest. Fassung 0.15 ergänzt die [Rückmeldung direkt am Auslöser](docs/standards/Gestaltungs-und-Bedienstandard_0.18.md#rückmeldung-direkt-am-auslöser). Weiterhin gelten die Regeln für den [sichtbaren Tastaturfokus](docs/standards/Gestaltungs-und-Bedienstandard_0.18.md#sichtbarer-tastaturfokus) und die [Sicherheitsabfrage beim Zurücksetzen](docs/standards/Gestaltungs-und-Bedienstandard_0.18.md#sicherheitsabfrage-beim-zurücksetzen). Der Tk-Baustein 0.18 bündelt Menüfarben und Auswahlzeichen.

- Die [lokale Normfassung 0.18](docs/standards/Gestaltungs-und-Bedienstandard_0.18.md) entspricht dem festen Stand in StereoFine (Commit `78209c7eee2a6316dc1345de2f730cd257e7cc18`). Die Git-Dateikennung lautet `7f51aba5e1a486b8cf0d0396dcc9bd83e749d094`. Der Abgleich funktioniert ohne Netzwerk.
- Die Konstante `STANDARD` in [`ui_standard.py`](src/scalerina/ui_standard.py) nennt die Fassung des gemeinsamen Tk-Bausteins. Die Hintergrundgrafik der Schaltflächen misst wie bei RestoRenate 1.8 intern 64 × 64 Pixel. Das Bildelement fordert weiterhin 14 × 14 Pixel Platz an. Der Innenbereich enthält zwölf vollständige Strichfolgen für den Fokusrahmen. Für Kopfzeilen und das Anwendungsfenster ist der jeweilige Aufrufer zuständig.
- Die Messfassung verwendet dieselben Steuerelemente und dieselbe DPI-Behandlung wie das reguläre Programm. Nur die interne Messung wird ergänzt.
- Die Windows-Messung 0.5 prüft in der Messfassung zusätzliche interne Zustände. Die reguläre Fassung wird von außen auf Fensterstart, Bedienung und Schließen geprüft. Maßgeblich sind die tatsächlich ausgeführten Fälle mit Archivprüfsumme. Eine bestandene Quellprüfung lässt noch keine Aussage über den Paketstart zu.
- `python tests/test_ui_actions.py` prüft Normkopie, Baustein, Pflichtaktionen und Gegenproben. Bei einer neuen Fassung Referenz, lokale Kopie und Prüfwerte gemeinsam aktualisieren. Vor dem Austausch die unten aufgeführten Besonderheiten am Programm nachprüfen.

## Besonderheiten und Prüffälle

Die Liste erhält zusätzliche Höhe. Die Zeitachse behält ihre eigene Tastatursteuerung. Pause und Abbruch bleiben getrennte Aktionen.

## Zuständigkeiten bei der Bedienung

Die Anwendung bestimmt Beschriftung, Aktion und Sperren. Das lokale Theme legt für Standardschaltflächen den Innenabstand von 9 × 5 fest. Beim Einblenden zeichnet `ui_standard.py` die Rollen. `Standard04Keys` behandelt Leertaste, Eingabe und Eingabe am Nummernblock vor der Klassenbindung. Gedrückthalten darf die Aktion nur einmal auslösen.

| Element | Aufruf | Besonderheit |
| --- | --- | --- |
| Start | `start_export` in `src/scalerina/app.py` | Primäre Taste für den Export |
| Pause oder Fortsetzen | `toggle_pause` | Neutrale Taste, nur bei möglicher Pause oder gültigem Fortsetzungsstand. Bei Abbruch oder Konflikt gesperrt |
| Abbrechen | `cancel_button` | Eigene Taste mit Rolle Gefahr für den laufenden Export |
| Schließen | Dialogaktion oder Escape | Beendet nur den Dialog |
| Ganzes Video | `full_box` und Beschriftung | Bei laufendem Auftrag und im Ordnermodus gesperrt |

Die Kästchen haben regulär 24 × 24 logische Pixel. Das lokale Theme verbindet Kästchen und Beschriftung zu einem Tabziel. Die Leertaste schaltet den Wert. Tab und Umschalt+Tab müssen verborgene und gesperrte Optionen überspringen. `tests/checkbox_controls.py` prüft Klick, Fokus, Haken, gesperrte Werte, Maße und Sichtbarkeit in einer scrollbaren Liste bei drei Skalierungen. Die kompakte Größe im Test ist ein zusätzlicher Prüffall.

## Prüfung der Dialoge und Pakete

Vor dem Einblenden müssen Dialogtasten dieselben Maße anfordern wie im sichtbaren Fenster. Die Tasten der Hauptanwendung verwenden die gemeinsame Tastatursteuerung. Eigenständig geöffnete Dialoge behalten die lokale Steuerung.

Für den Vergleich der Reaktionszeiten und des Speicherbedarfs unter Windows gilt `[response-test] LAUFNUMMER SHA256`. Die Prüfsumme gehört zur ZIP-Datei der regulären Fassung. Die Prüfung vergleicht die beiden Programme auf demselben Desktop.

Beim erneuten Öffnen eines Dialogs darf eine weitere Taste den bereits eingerichteten Stil im selben Tk-Thema nicht neu konfigurieren. Die Maße, die Schriften und die sichtbaren Zustände müssen sich mit denen der ersten Taste decken.

## Wartung

Die lokalen Module [ui_standard.py](src/scalerina/ui_standard.py) ermöglichen den Offline-Betrieb. [Die gemeinsamen Tests](tests/test_ui_standard.py) prüfen den festgelegten Quellstand und die Interaktion mit Tk. Für die grafischen Tests wird eine aktive Anzeige benötigt.

Änderungen an den gemeinsamen Regeln zuerst in der zentralen Referenz dokumentieren. Bei einer Übernahme die Module mit dem gemeinsamen Stand vergleichen, Prüfsummen abgleichen und die Bedienung am jeweiligen Programm prüfen.

## Abnahme vor einer Veröffentlichung

Abschnitt 9 der Referenz gilt auch für diese Fassung. Am fertigen Paket den ersten sichtbaren Fensteraufbau und wiederholt geöffnete Dialoge prüfen. Auf Deutsch und Englisch die längste mitgelieferte Auswahl geöffnet und geschlossen messen. Mit Full HD bei 100 %, 125 % und 150 % beginnen. Maus, Tab in beiden Richtungen, Eingabetasten, laufende Aufträge und Abbruch prüfen. Die automatisierten Quelltests decken nur einen Teil dieser Abnahme ab.
