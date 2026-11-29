# LangDetect — Détection de Langue (17 langues, NLP & DistilBERT)

Projet d'identification automatique de la langue d'un texte parmi 17 langues, basé sur le **Language Detection Dataset** de Basil Saji (10 257 textes après nettoyage) et déployé via une application web **Flask** (HTML, CSS, JavaScript) utilisant le modèle **DistilBERT multilingue fine-tuné** (`distilbert-base-multilingual-cased`).

## Résumé de la démarche expérimentale

Le notebook `notebooks/Language_Detection_17_langues_final.ipynb` (exécuté sur Google Colab) couvre quatre expérimentations sur un découpage stratifié 70 % / 15 % / 15 % (7 179 train / 1 539 validation / 1 539 test, `SEED = 42`) :

1. Prétraitement (validation) : comparaison `Brut` (98,63 %), `Normalisation` (98,83 %) et `Sans ponctuation` (98,97 % F1 macro).
2. Vectorisation (validation) : comparaison `BoW` (96,37 %), `TF-IDF mots` (97,42 %), `Word2Vec` (97,56 %) et `TF-IDF caractères` (98,97 % F1 macro).
3. Classification (validation) : comparaison `Random Forest` (96,86 %), `Logistic Regression` (98,97 %), `DistilBERT figé` avec centroïdes (99,36 %) et `DistilBERT fine-tuning` (99,48 % F1 macro).
4. Robustesse (test, 1 539 textes) : `Original` (99,47 %), `Faute simulée` (99,20 %), `Court` 40 caractères (99,18 %) et `Sans accents latins` (99,10 % F1 macro).

Modèle final retenu sur le jeu de test indépendant (1 539 textes) :
- `distilbert-base-multilingual-cased` fine-tuné (2 époques, `lr = 2e-5`, `max_length = 128`, texte original sans TF-IDF ni nettoyage classique).
- Accuracy : 99,42 % | Precision macro : 99,49 % | Recall macro : 99,46 % | F1-score macro : 99,47 % (1 530 / 1 539 corrects, 9 erreurs).

## Arborescence du projet

```text
project_nlp/
├── app/
│   ├── app.py                                    # Serveur web Flask (routes HTML & API)
│   ├── model_service.py                          # Service DistilBERT fine-tuné (17 langues)
│   ├── templates/
│   │   └── index.html                            # Interface éditoriale LangDetect
│   └── static/
│       ├── css/style.css                         # Charte crème / rose poudré / terracotta
│       ├── js/app.js                             # Interactions, upload CSV/TXT et graphiques
│       └── img/confusion_matrix.png              # Matrice de confusion réelle du test
├── language_detection_export/                    # Artefacts exportés depuis Google Colab
│   ├── config.joblib                             # Métadonnées + liste ordonnée des 17 langues
│   └── bert/                                     # Modèle DistilBERT fine-tuné + tokenizer
├── notebooks/
│   └── Language_Detection_17_langues_final.ipynb # Notebook final exécuté
├── data/
│   └── .gitkeep
├── .gitignore
├── README.md
└── requirements.txt
```

## Récupération du modèle entraîné depuis Google Colab

Le dossier `language_detection_export/` contient les poids du modèle fine-tuné (~540 Mo) et n'est pas versionné dans Git. Pour l'utiliser en local :

1. Dans Google Colab, après avoir exécuté la cellule 8 du notebook `Language_Detection_17_langues_final.ipynb`, compressez le dossier exporté :
   ```python
   !zip -r language_detection_export.zip language_detection_export
   from google.colab import files
   files.download("language_detection_export.zip")
   ```
2. Décompressez l'archive directement dans `project_nlp/` afin d'obtenir :
   - `project_nlp/language_detection_export/config.joblib`
   - `project_nlp/language_detection_export/bert/config.json`
   - `project_nlp/language_detection_export/bert/model.safetensors` (ou `pytorch_model.bin`)
   - `project_nlp/language_detection_export/bert/tokenizer.json` / `tokenizer_config.json` / `vocab.txt`

## Installation en local

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Note Python : Python 3.11 – 3.13 est recommandé pour installer également `gensim` par wheel précompilé. Pour exécuter uniquement l'application web (`app/app.py`), `gensim` n'est pas requis (l'inférence repose sur `flask`, `torch`, `transformers`, `joblib` et `pandas`).

## Lancement de l'application LangDetect

Depuis le dossier `project_nlp/` :

```powershell
.\.venv\Scripts\python.exe app/app.py
```

L'application est ensuite accessible sur `http://127.0.0.1:5000`.
