# Deploy di un modello predittivo per la stima dei tempi di consegna

## Descrizione del progetto

L'azienda **LogiFast Solutions** è un fornitore logistico che gestisce consegne urbane e interurbane per e-commerce e rivenditori. Il caso d'uso è la previsione del tempo di consegna (time-to-delivery) per ciascun ordine dal ritiro alla consegna finale, al fine di informare clienti e operatori, ottimizzare le rotte e ridurre costi operativi e reclami.

Obiettivo didattico: validare ed effettuare il deploy di un modello di machine learning già addestrato che predice i tempi di consegna, esponendolo tramite una API REST implementata in Flask. Il progetto integra elementi di base di MLOps (versionamento, automazione e monitoraggio) e simula un flusso realistico di ML in produzione.

## Valore per l'azienda e benefici

- Migliore esperienza cliente: previsioni di consegna più accurate aumentano la trasparenza e la soddisfazione.
- Operazioni più efficienti: previsione precisa consente assegnazione dinamica delle risorse e pianificazione delle rotte.
- Riduzione dei costi: meno reinvii, ritiro di ordini e gestione dei reclami.
- Insight aziendali: monitoraggio e versionamento consentono miglioramenti continui del processo decisionale.
- Valore aggiunto: tracciamento del modello e alert su degradazione delle performance favoriscono affidabilità e scalabilità.

## Ambito e vincoli

- Input: le informazioni disponibili all'atto della presa in carico dell'ordine, cioè luogo di ritiro, luogo di consegna, data e ora del ritiro, peso del collo e livello di servizio.
- Output: stima del tempo di consegna **espressa in minuti**, con eventuale intervallo di confidenza o score di affidabilità.
- Requisiti non funzionali: latenza di risposta adeguata per uso operativo, interfaccia REST accessibile, logging minimo delle richieste e delle predizioni.
- Consegna tecnica: applicazione Flask che espone le API e un pacchetto di documentazione e artefatti (vedi sezione consegna).

## Materiale fornito

In questa cartella trovate tutto il necessario:

| File | Contenuto |
|---|---|
| `delivery.pkl` | il modello serializzato, già addestrato |
| `delivery_train.csv` | 9.000 ordini storici usati per l'addestramento |
| `delivery_test.csv` | 3.000 ordini tenuti da parte, su cui misurare le prestazioni |
| `model_metadata.json` | metadati del modello, leggibili senza caricare il pickle |
| `train_delivery_model.py` | lo script che ha generato i dati e addestrato il modello |

I due CSV hanno le colonne `order_id`, `pickup_location`, `delivery_location`, `pickup_datetime`, `weight`, `service_type` e `delivery_minutes`, dove l'ultima è la variabile target.

> I dati sono **sintetici** e generati dallo script incluso. Servono a rendere il progetto completo e riproducibile, non rappresentano traffico reale.

## Modello

### Versioni richieste

L'artefatto è stato serializzato con **scikit-learn 1.10.0**. Un pickle di scikit-learn si carica in modo affidabile solo con la stessa versione con cui è stato scritto, quindi fissatela nel vostro `requirements.txt`:

```
scikit-learn==1.10.0
pandas>=2.0
numpy>=1.26
```

### Caricamento

```python
import pickle
model = pickle.load(open("delivery.pkl", "rb"))
print(model.metadata_["model_version"], model.metadata_["target_unit"])
```

L'oggetto è una `Pipeline` scikit-learn che porta i propri metadati nell'attributo `metadata_`, cioè versione, data di addestramento, unità di misura della target, valori ammessi per i campi categorici e metriche sul set di test. È da lì che potete alimentare l'endpoint di versione e metadati, senza scrivere niente a mano.

### Campi in ingresso dell'API

Il servizio riceve questi cinque campi:

- `pickup_location`, stringa con la città di origine
- `delivery_location`, stringa con la città di destinazione
- `pickup_datetime`, stringa con data e ora del ritiro
- `weight`, numero in virgola mobile, peso del collo in chilogrammi
- `service_type`, stringa, `"Express"` oppure `"Premium"`

### Dal contratto dell'API all'ingresso del modello

Il modello **non** consuma `pickup_datetime` come stringa. Prima di chiamarlo dovete ricavarne due valori, l'ora del ritiro e il giorno della settimana, e passare sei colonne:

```python
import pandas as pd

def prepara(records):
    df = pd.DataFrame(records)
    ts = pd.to_datetime(df["pickup_datetime"])
    return pd.DataFrame({
        "pickup_location":  df["pickup_location"].astype(str),
        "delivery_location": df["delivery_location"].astype(str),
        "service_type":     df["service_type"].astype(str),
        "weight":           pd.to_numeric(df["weight"]).astype(float),
        "pickup_hour":      ts.dt.hour.astype(int),
        "pickup_dayofweek": ts.dt.day_of_week.astype(int),   # 0 = lunedì
    })

minuti = model.predict(prepara([ordine]))[0]
```

Questa trasformazione è l'unico punto di contatto fra il contratto dell'API e l'ingresso del modello, ed è descritta anche dentro `model.metadata_["feature_derivation"]`. Applicarla in modo diverso fra addestramento e servizio è uno degli errori più comuni in produzione, quindi documentatela e verificatela con un test.

### Validazione dell'input

`pickup_location`, `delivery_location` e `service_type` sono categorici con un elenco chiuso di valori ammessi, che trovate in `model.metadata_["allowed_values"]`. Un valore fuori elenco **non genera un errore**, viene semplicemente codificato come sconosciuto e la predizione cambia senza che nessuno se ne accorga. Il vostro endpoint deve quindi rifiutare esplicitamente i valori non ammessi, con un codice HTTP coerente.

### Prestazioni di riferimento

Sul set di test fornito il modello ottiene circa 116 minuti di MAE, 164 di RMSE, 12,2% di MAPE e R² 0,92, contro un MAE di 455 minuti per una baseline che predice sempre la media. I valori esatti sono in `model.metadata_["metrics_test"]`. Ricalcolateli voi, non copiateli.

## Obiettivi del progetto

1. Valutazione del modello sul set di test fornito, con un report delle metriche.
2. API REST in Flask che espone:
   - endpoint di predizione per singole richieste e batch,
   - endpoint di health/status,
   - endpoint per ottenere versione del modello e metadati.
3. Documentazione che descrive schema dei dati, formato delle richieste/risposte, metriche e criterio di versione.
4. Artefatti di alto livello:
   - strategia di versionamento per dati e modelli,
   - flusso di automazione proposto (build/test/deploy concettuale),
   - piano di monitoraggio in produzione (metriche, alert, drift detection).
5. Report finale che illustra analisi esplorativa, scelta delle metriche, valutazione e piano di rollout.

Importante: la consegna tecnica deve essere implementata tramite Flask (API REST). Non è richiesta una pipeline di deploy reale, ma la soluzione deve esplicitare come i componenti verrebbero integrati in un flusso di produzione.

## Specifica API REST (alto livello)

- POST /predict
  - Input: JSON con i cinque campi (`pickup_location`, `delivery_location`, `pickup_datetime`, `weight`, `service_type`)
  - Output: JSON contenente la stima del tempo di consegna **in minuti**, con l'unità dichiarata esplicitamente nella risposta, più intervallo di confidenza opzionale e score di affidabilità.
- POST /predict/batch
  - Input: lista di record come sopra.
  - Output: lista di predizioni correlate agli input.
- GET /health
  - Output: stato operativo del servizio (OK/ERROR) e timestamp.
- Endpoint di versione e metadati
  - Output: quanto esposto da `model.metadata_`, in particolare versione del modello, data di addestramento, unità della target e versione dei dati.

## Elementi MLOps da includere

- Versionamento:
  - strategia per versionare dataset (snapshot o identificatori) e artefatti del modello (ID/versione).
  - tracciare metadati del training (parametri, metriche, data, commit). Lo script `train_delivery_model.py` e i digest in `model_metadata.json` vi danno il punto di partenza.
- Automazione:
  - pipeline concettuale per qualità dati, training, test e validazione.
  - processi automatizzati per test di regressione modello e validazione pre‑deploy.
- Monitoraggio:
  - logging delle richieste e delle predizioni, raccolta delle metriche runtime e delle metriche di qualità.
  - alerting su degrado prestazioni o drift significativo.
- Governance:
  - criterio per rollback a versioni precedenti del modello.
  - piano per ri‑addestramento (trigger basati su degrado o nuova disponibilità dati).

Nota: il progetto richiede la progettazione e la documentazione di questi elementi; non è necessario implementare un intero ecosistema MLOps reale.

## Criteri di accettazione (alto livello)

- Il servizio Flask risponde correttamente agli endpoint documentati.
- Documentazione completa che include schema dei dati, specifica API, strategia di versionamento, piano di automazione e monitoraggio.
- Fornitura di test di integrazione elementari che dimostrano l'esecuzione dell'API (descritti e forniti, non necessariamente automatizzati).
- File di consegna contenente codice Flask (senza dipendenze o percorsi hardcoded), notebook di esplorazione e validazione, modello serializzato e README con istruzioni di avvio di alto livello.
