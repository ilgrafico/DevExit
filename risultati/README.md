# Esportazioni finali

Le cartelle `public-apis` e `yt-dlp` contengono esclusivamente i risultati della versione 1.5.0 delle regole di analisi.

- `report.html`: consultazione interattiva locale.
- `autori.csv`: esportazione delle valutazioni e delle evidenze.
- `revisione_manuale.csv`: scheda per annotazioni umane, non ground truth validata.
- `metadati.json`: repository, data di osservazione, soglie, modello e impronta del codice; estratto descrittivo senza percorsi dell'ambiente originale.

`sintesi.json` raccoglie i riepiloghi dei due studi finali. Le date di osservazione sono l'8 ottobre 2026, rispettivamente alle 17:19:00 UTC e alle 23:30:11 UTC. Le date di osservazione identificano il limite temporale dei dati analizzati.

Non utilizzare queste cartelle come destinazioni di ripresa del programma: non contengono cache e dataset intermedi. Per nuovi studi scegliere una cartella distinta sotto `codice/esperimenti/`.
