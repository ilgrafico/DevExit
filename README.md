# Progetto di tesi — Carmine Leo

**Comprendere il rage quitting degli sviluppatori attraverso i fattori socio-tecnici nel software open source**

Università degli Studi di Salerno · Laurea in Informatica  
Carmine Leo 
Relatore: Prof. Fabio Palomba 
Anno accademico 2025/2026 · Versione delle regole di analisi: 1.5.0

## Contenuto

- `codice/`: programma Python, script dei singoli passaggi, requisiti e test.
- `risultati/`: report HTML e tabelle delle due sperimentazioni finali.
- `MANIFEST_SHA256.txt`: impronte dei file del progetto per verificarne l'integrità.

Per leggere i risultati non occorrono Python, credenziali o una nuova raccolta dati.

Il programma individua segnali compatibili con un possibile abbandono e indizi di sentiment negativo. Le segnalazioni non costituiscono una diagnosi delle motivazioni personali né una probabilità validata di rage quitting.

La cartella comprende gli esiti finali e il codice necessario per nuove analisi. Non comprende ambienti virtuali, pesi del modello, cache delle API, cloni Git o dataset intermedi. I risultati archiviati sono esportazioni consultabili: non consentono di riprendere le esecuzioni originali. Una nuova raccolta può produrre risultati diversi perché GitHub e il repository cambiano nel tempo.

## Utilizzo

I comandi seguenti sono per Windows e PowerShell. Per avviare nuove analisi servono Python 3.13, Git e una connessione a Internet. La raccolta può richiedere diverse ore.

### Preparare l'ambiente

Dalla cartella principale del progetto, eseguire:

```powershell
cd codice
python --version
git --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Non è necessario attivare l'ambiente virtuale: i comandi successivi usano direttamente il suo interprete Python.

### Avviare un'analisi

Per usare la modalità guidata:

```powershell
.\.venv\Scripts\python.exe avvia_analisi.py
```

Seguire le richieste del programma per indicare il repository GitHub. Quando viene richiesto, inserire un token personale GitHub: i caratteri non vengono mostrati durante l'inserimento e il token non viene salvato nei risultati. Non inserirlo nei file del progetto.

In alternativa, questo comando avvia una nuova analisi CPU di esempio:

```powershell
.\.venv\Scripts\python.exe avvia_analisi.py https://github.com/public-apis/public-apis --output esperimenti/public_apis --device cpu --nuovo
```

Con `--nuovo` la cartella di destinazione deve essere vuota. Al termine, il report si trova in `esperimenti/public_apis/report.html`. Al primo avvio viene scaricato il modello CodeBERT, quindi è necessaria la connessione a Internet.

### Eseguire un'analisi con GPU NVIDIA

Verificare che siano installati Python 3.13, Git e un driver NVIDIA compatibile con CUDA 12.6. Dalla cartella principale del progetto, eseguire questi comandi in PowerShell:

```powershell
cd codice
python --version
git --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-cuda.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print('CUDA disponibile:', torch.cuda.is_available())"
```

Prima di proseguire, controllare che l’ultima riga mostri `CUDA disponibile: True`. Se mostra `False`, verificare la compatibilità del driver NVIDIA con CUDA 12.6.

Avviare quindi una nuova analisi di esempio:

```powershell
.\.venv\Scripts\python.exe avvia_analisi.py https://github.com/public-apis/public-apis --output esperimenti/public_apis_gpu --device gpu --batch-size 16 --nuovo
```

Quando richiesto, inserire il token GitHub. La cartella indicata con `--output` deve essere vuota; il report sarà salvato in `esperimenti/public_apis_gpu/report.html`. Al primo avvio viene scaricato il modello CodeBERT.

Se l’esecuzione si interrompe, ripetere lo stesso comando usando la medesima cartella di destinazione e togliendo `--nuovo`. Se la GPU esaurisce la memoria, riprendere con `--batch-size 4` oppure usare la configurazione CPU.

### Riprendere un'analisi interrotta

Ripetere il comando usando la stessa cartella di destinazione e togliendo `--nuovo`. Il programma riutilizza i passaggi già completati e i dati ancora validi. Conservare l'intera cartella dell'esperimento per poterlo riprendere.