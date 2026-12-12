"""
LogiFast Solutions - stima del tempo di consegna
Generazione del dataset sintetico e addestramento del modello di produzione.

Questo script e' la fonte di verita' del modello: rigenera in modo deterministico
il dataset di training e di test, addestra la pipeline, ne misura le prestazioni
sul test e serializza l'artefatto con i metadati di training al suo interno.

    python train_delivery_model.py [cartella_di_output]

Il tempo di consegna e' espresso in MINUTI, dal ritiro alla consegna finale.
"""

import hashlib
import json
import math
import pickle
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

SEME = 20261211
VERSIONE_MODELLO = "2.0.0"
VERSIONE_DATI = "2026-12-11"
N_TRAIN = 9000
N_TEST = 3000

# ---------------------------------------------------------------- geografia

CITTA = {
    "Ancona":          (43.6158, 13.5189, "continente"),
    "Bari":            (41.1171, 16.8719, "continente"),
    "Bologna":         (44.4949, 11.3426, "continente"),
    "Cagliari":        (39.2238,  9.1217, "sardegna"),
    "Catania":         (37.5079, 15.0830, "sicilia"),
    "Firenze":         (43.7696, 11.2558, "continente"),
    "Genova":          (44.4056,  8.9463, "continente"),
    "Lecce":           (40.3515, 18.1750, "continente"),
    "Milano":          (45.4642,  9.1900, "continente"),
    "Napoli":          (40.8518, 14.2681, "continente"),
    "Palermo":         (38.1157, 13.3615, "sicilia"),
    "Perugia":         (43.1107, 12.3908, "continente"),
    "Pescara":         (42.4618, 14.2161, "continente"),
    "Reggio Calabria": (38.1113, 15.6473, "continente"),
    "Roma":            (41.9028, 12.4964, "continente"),
    "Salerno":         (40.6824, 14.7681, "continente"),
    "Sassari":         (40.7259,  8.5556, "sardegna"),
    "Torino":          (45.0703,  7.6869, "continente"),
    "Trapani":         (38.0176, 12.5365, "sicilia"),
    "Verona":          (45.4384, 10.9916, "continente"),
}
NOMI_CITTA = sorted(CITTA)
SERVIZI = ["Express", "Premium"]

# quota di ordini per citta' di ritiro: gli hub grandi muovono piu' volume
PESO_HUB = {
    "Milano": 3.2, "Roma": 2.8, "Bologna": 2.4, "Torino": 1.6, "Napoli": 1.6,
    "Firenze": 1.4, "Verona": 1.3, "Genova": 1.1, "Bari": 1.0,
}


def distanza_km(a, b):
    """Distanza ortodromica fra due citta', in chilometri."""
    lat1, lon1, _ = CITTA[a]
    lat2, lon2, _ = CITTA[b]
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def tratte_marittime(a, b):
    """Numero di tratte marittime fra due citta' (0, 1 o 2)."""
    za, zb = CITTA[a][2], CITTA[b][2]
    if za == zb:
        return 0
    return 1 if "continente" in (za, zb) else 2


# ---------------------------------------------------- processo generativo

def tempo_di_consegna(rng, origine, destinazione, ritiro, peso, servizio):
    """Minuti dal ritiro alla consegna finale.

    Il tempo si compone di presa in carico in hub, transito su strada,
    eventuali tratte marittime, attesa del primo collegamento utile
    quando il ritiro cade fuori dalla finestra di partenza, e consegna
    sull'ultimo miglio.
    """
    km_strada = distanza_km(origine, destinazione) * 1.27  # fattore di percorso

    # transito: in citta' si viaggia piano, sulle lunghe percorrenze molto meglio
    if km_strada < 35:
        velocita = 19.0
    else:
        velocita = 48.0 + 22.0 * min(km_strada, 900.0) / 900.0
    transito = km_strada / velocita * 60.0

    # tratte marittime: traghetto piu' attesa di imbarco
    marittime = tratte_marittime(origine, destinazione)
    transito += marittime * (330.0 + rng.uniform(0, 240))

    # presa in carico e ultimo miglio, crescono col peso del collo
    handling = 48.0 + 0.95 * peso + rng.uniform(0, 25)

    # finestra di partenza: i mezzi di linea partono fra le 6 e le 18
    ora = ritiro.hour + ritiro.minute / 60.0
    if ora >= 18.0:
        attesa = (24.0 - ora + 6.0) * 60.0
    elif ora < 6.0:
        attesa = (6.0 - ora) * 60.0
    else:
        attesa = 25.0 + 12.0 * (ora - 6.0)  # piu' tardi si ritira, piu' coda in hub

    # fine settimana: gli hub lavorano a regime ridotto
    giorno = ritiro.weekday()
    if giorno == 5:       # sabato
        attesa += 300.0 if ora >= 12.0 else 60.0
    elif giorno == 6:     # domenica
        attesa += 640.0
    elif giorno == 4 and ora >= 16.0:  # venerdi' sera
        attesa += 420.0

    # livello di servizio
    if servizio == "Express":
        transito *= 0.79
        attesa *= 0.55
    else:  # Premium, consegna su fascia oraria concordata
        attesa += 95.0
        handling += 20.0

    # colli oltre i 150 kg richiedono mezzo dedicato
    if peso > 150:
        handling += 90.0 + 0.4 * (peso - 150)

    totale = transito + handling + attesa
    totale *= rng.lognormal(mean=0.0, sigma=0.11)   # variabilita' operativa
    totale += rng.normal(0, 9)
    return max(35.0, totale)


def genera(n, rng, primo_ordine):
    pesi = np.array([PESO_HUB.get(c, 1.0) for c in NOMI_CITTA], dtype=float)
    pesi /= pesi.sum()

    righe = []
    inizio = datetime(2026, 1, 5, 6, 0, 0)
    for i in range(n):
        origine = rng.choice(NOMI_CITTA, p=pesi)
        # circa un ordine su cinque resta dentro la stessa citta' (consegna urbana)
        if rng.random() < 0.19:
            destinazione = origine
        else:
            destinazione = rng.choice([c for c in NOMI_CITTA if c != origine])

        ritiro = inizio + timedelta(
            days=int(rng.integers(0, 300)),
            hours=int(rng.integers(5, 22)),
            minutes=int(rng.integers(0, 60)),
        )
        # distribuzione del peso: in larga maggioranza colli leggeri,
        # piu' una quota di pallet e carichi che richiedono mezzo dedicato
        if rng.random() < 0.82:
            peso = float(rng.lognormal(mean=1.30, sigma=0.95))
        else:
            peso = float(rng.uniform(55.0, 480.0))
        peso = float(np.round(min(480.0, max(0.2, peso)), 2))
        servizio = "Express" if rng.random() < 0.63 else "Premium"

        minuti = tempo_di_consegna(rng, origine, destinazione, ritiro, peso, servizio)
        righe.append({
            "order_id": f"LF{primo_ordine + i:07d}",
            "pickup_location": origine,
            "delivery_location": destinazione,
            "pickup_datetime": ritiro.strftime("%Y-%m-%d %H:%M:%S"),
            "weight": peso,
            "service_type": servizio,
            "delivery_minutes": float(np.round(minuti, 1)),
        })
    return pd.DataFrame(righe)


# -------------------------------------------- contratto di trasformazione

CAMPI_API = ["pickup_location", "delivery_location", "pickup_datetime", "weight", "service_type"]
COLONNE_MODELLO = ["pickup_location", "delivery_location", "service_type",
                   "weight", "pickup_hour", "pickup_dayofweek"]


def prepara(df):
    """Dai cinque campi dell'API alle sei colonne attese dal modello.

    pickup_datetime viene letto e sostituito da ora del ritiro e giorno della
    settimana. Questa e' l'unica trasformazione fra il contratto dell'API e
    l'ingresso del modello, e va applicata identica in fase di servizio.
    """
    ts = pd.to_datetime(df["pickup_datetime"])
    fuori = pd.DataFrame({
        "pickup_location": df["pickup_location"].astype(str),
        "delivery_location": df["delivery_location"].astype(str),
        "service_type": df["service_type"].astype(str),
        "weight": pd.to_numeric(df["weight"]).astype(float),
        "pickup_hour": ts.dt.hour.astype(int),
        "pickup_dayofweek": ts.dt.day_of_week.astype(int),
    })
    return fuori[COLONNE_MODELLO]


def costruisci_modello():
    categoriche = ["pickup_location", "delivery_location", "service_type"]
    numeriche = ["weight", "pickup_hour", "pickup_dayofweek"]
    pre = ColumnTransformer(
        transformers=[
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categoriche),
            ("num", "passthrough", numeriche),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    stimatore = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=400,
        learning_rate=0.07,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=0.5,
        categorical_features=[0, 1, 2],
        # un collo piu' pesante non puo' risultare piu' veloce, a parita' di tutto il resto
        monotonic_cst=[0, 0, 0, 1, 0, 0],
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=25,
        random_state=SEME,
    )
    return Pipeline([("preprocess", pre), ("regressor", stimatore)])


def sha256(percorso):
    h = hashlib.sha256()
    with open(percorso, "rb") as f:
        for blocco in iter(lambda: f.read(1 << 16), b""):
            h.update(blocco)
    return h.hexdigest()


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEME)
    train = genera(N_TRAIN, rng, 1000000)
    test = genera(N_TEST, rng, 2000000)

    f_train = out / "delivery_train.csv"
    f_test = out / "delivery_test.csv"
    train.to_csv(f_train, index=False)
    test.to_csv(f_test, index=False)

    modello = costruisci_modello()
    modello.fit(prepara(train), train["delivery_minutes"].to_numpy())

    stime = modello.predict(prepara(test))
    y = test["delivery_minutes"].to_numpy()
    rmse = float(np.sqrt(mean_squared_error(y, stime)))
    metriche = {
        "mae_minuti": round(float(mean_absolute_error(y, stime)), 2),
        "rmse_minuti": round(rmse, 2),
        "mape_percento": round(float(np.mean(np.abs((y - stime) / y)) * 100), 2),
        "r2": round(float(r2_score(y, stime)), 4),
    }

    modello.metadata_ = {
        "model_name": "logifast-delivery-time-estimator",
        "model_version": VERSIONE_MODELLO,
        "trained_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "framework": "scikit-learn",
        "framework_version": sklearn.__version__,
        "algorithm": "HistGradientBoostingRegressor",
        "target": "delivery_minutes",
        "target_unit": "minutes",
        "target_description": "tempo dal ritiro alla consegna finale, in minuti",
        "api_input_fields": CAMPI_API,
        "model_input_columns": COLONNE_MODELLO,
        "feature_derivation": {
            "pickup_hour": "ora (0-23) estratta da pickup_datetime",
            "pickup_dayofweek": "giorno della settimana (0=lunedi, 6=domenica) estratto da pickup_datetime",
        },
        "allowed_values": {
            "pickup_location": NOMI_CITTA,
            "delivery_location": NOMI_CITTA,
            "service_type": SERVIZI,
        },
        "weight_range_kg": [float(train["weight"].min()), float(train["weight"].max())],
        "metrics_test": metriche,
        "training_rows": int(len(train)),
        "test_rows": int(len(test)),
        "data_version": VERSIONE_DATI,
        "random_state": SEME,
        "training_script": "train_delivery_model.py",
        "dataset_sha256": {
            "delivery_train.csv": sha256(f_train),
            "delivery_test.csv": sha256(f_test),
        },
        "prediction_interval_hint": (
            "un intervallo al 95% si puo' approssimare con stima +/- 1.96 * rmse_minuti"
        ),
    }

    f_pkl = out / "delivery.pkl"
    with open(f_pkl, "wb") as f:
        pickle.dump(modello, f, protocol=5)

    (out / "model_metadata.json").write_text(
        json.dumps(modello.metadata_, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"scritto {f_train}  ({len(train)} righe)")
    print(f"scritto {f_test}   ({len(test)} righe)")
    print(f"scritto {f_pkl}    (sha256 {sha256(f_pkl)})")
    print("metriche sul test:", json.dumps(metriche))
    print("baseline media   :", round(float(np.mean(np.abs(y - train['delivery_minutes'].mean()))), 2), "MAE")


if __name__ == "__main__":
    main()
