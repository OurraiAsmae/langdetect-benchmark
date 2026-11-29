"""Serveur web Flask pour l'application LangDetect."""

from __future__ import annotations

import io
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, jsonify, render_template, request

try:
    from app.model_service import (
        EXAMPLE_TEXTS,
        EXPERIMENTAL_DATA,
        detector_service,
        language_metadata,
    )
except ImportError:
    from model_service import (
        EXAMPLE_TEXTS,
        EXPERIMENTAL_DATA,
        detector_service,
        language_metadata,
    )

APP_DIR = Path(__file__).resolve().parent
app = Flask(
    __name__,
    template_folder=str(APP_DIR / "templates"),
    static_folder=str(APP_DIR / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 Mo max pour l'import de fichiers


def _parse_uploaded_file(file_storage) -> tuple[str, pd.DataFrame, str]:
    """Lit un fichier .txt ou .csv téléversé et renvoie (type, dataframe, colonne_par_défaut)."""
    filename = (file_storage.filename or "").lower()
    raw_bytes = file_storage.read()
    if not raw_bytes:
        raise ValueError("Le fichier importé est vide.")

    if filename.endswith(".txt"):
        text_content = raw_bytes.decode("utf-8", errors="replace")
        lines = [line for line in text_content.splitlines() if line.strip()]
        if not lines:
            raise ValueError("Le fichier texte ne contient aucune ligne non vide.")
        return "txt", pd.DataFrame({"texte": lines}), "texte"

    if filename.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw_bytes))
        if df.empty:
            raise ValueError("Le fichier CSV est vide.")
        default_col = str(df.columns[0])
        for col in df.columns:
            if str(col).strip().lower() in {"text", "texte", "sentence", "content"}:
                default_col = str(col)
                break
        return "csv", df, default_col

    raise ValueError("Format non pris en charge. Veuillez importer un fichier .csv ou .txt.")


@app.route("/")
def index():
    model_ready = detector_service.ensure_loaded()
    languages_list = [
        language_metadata(lbl)
        for lbl in (detector_service.labels or [])
    ]
    return render_template(
        "index.html",
        model_ready=model_ready,
        examples=EXAMPLE_TEXTS,
        experimental_data=EXPERIMENTAL_DATA,
        languages_list=languages_list,
    )


@app.route("/api/health", methods=["GET"])
def api_health():
    ready = detector_service.ensure_loaded()
    return jsonify(
        {
            "status": "ok",
            "model_ready": ready,
            "num_languages": len(detector_service.labels),
        }
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", ""))
    if not text.strip():
        return jsonify({"error": "Veuillez saisir un texte avant de lancer l'analyse."}), 400

    if not detector_service.ensure_loaded():
        return (
            jsonify(
                {
                    "error": (
                        "Le modèle entraîné n'est pas disponible. "
                        "Veuillez placer le dossier d'export du notebook avant de relancer l'application."
                    )
                }
            ),
            503,
        )

    result = detector_service.predict_single(text, top_k=3)
    return jsonify(result)


@app.route("/api/preview-file", methods=["POST"])
def api_preview_file():
    if "file" not in request.files:
        return jsonify({"error": "Aucun fichier reçu."}), 400

    try:
        file_type, df, default_col = _parse_uploaded_file(request.files["file"])
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    preview_df = df.head(5).fillna("")
    return jsonify(
        {
            "file_type": file_type,
            "columns": [str(c) for c in df.columns],
            "default_column": default_col,
            "total_rows": int(len(df)),
            "preview_rows": preview_df.to_dict(orient="records"),
        }
    )


@app.route("/api/predict-file", methods=["POST"])
def api_predict_file():
    if "file" not in request.files:
        return jsonify({"error": "Aucun fichier reçu."}), 400

    if not detector_service.ensure_loaded():
        return jsonify({"error": "Le modèle entraîné n'est pas disponible."}), 503

    try:
        file_type, df, default_col = _parse_uploaded_file(request.files["file"])
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    selected_col = request.form.get("column") or default_col
    if selected_col not in df.columns:
        return jsonify({"error": f"Colonne introuvable : {selected_col}"}), 400

    raw_texts = df[selected_col].fillna("").astype(str).tolist()
    non_empty_mask = [bool(t.strip()) for t in raw_texts]
    valid_texts = [t for t, keep in zip(raw_texts, non_empty_mask) if keep]

    if not valid_texts:
        return jsonify({"error": "Aucun texte non vide détecté dans la colonne choisie."}), 400

    batch_preds, total_ms = detector_service.predict_batch(valid_texts)
    pred_iter = iter(batch_preds)

    labels_col: list[str] = []
    fr_col: list[str] = []
    code_col: list[str] = []
    conf_col: list[float] = []
    rows_out: list[dict[str, Any]] = []

    for idx, (raw_text, keep) in enumerate(zip(raw_texts, non_empty_mask), start=1):
        if keep:
            item = next(pred_iter)
            labels_col.append(item["label"])
            fr_col.append(item["name_fr"])
            code_col.append(item["code"])
            conf_col.append(item["confidence_pct"])
            rows_out.append(
                {
                    "index": idx,
                    "text": raw_text[:180] + ("..." if len(raw_text) > 180 else ""),
                    "language": item["label"],
                    "language_fr": item["name_fr"],
                    "code": item["code"],
                    "confidence_pct": item["confidence_pct"],
                }
            )
        else:
            labels_col.append("")
            fr_col.append("")
            code_col.append("")
            conf_col.append(0.0)

    export_df = df.copy()
    export_df["langue_predite"] = labels_col
    export_df["langue_fr"] = fr_col
    export_df["code_langue"] = code_col
    export_df["confiance_pct"] = conf_col
    csv_content = export_df.to_csv(index=False)

    counts = Counter(lbl for lbl in labels_col if lbl)
    total_valid = len(valid_texts)
    distribution = []
    for raw_label, count in counts.most_common():
        meta = language_metadata(raw_label)
        distribution.append(
            {
                "label": raw_label,
                "name_fr": meta["fr"],
                "code": meta["code"],
                "count": int(count),
                "share_pct": round(100.0 * count / total_valid, 1),
            }
        )

    return jsonify(
        {
            "file_type": file_type,
            "column": selected_col,
            "total_texts": total_valid,
            "total_ms": round(total_ms, 1),
            "avg_ms": round(total_ms / max(total_valid, 1), 2),
            "distribution": distribution,
            "rows": rows_out[:200],
            "truncated": len(rows_out) > 200,
            "csv_content": csv_content,
        }
    )


if __name__ == "__main__":
    # Préchargement du modèle au démarrage du serveur
    detector_service.ensure_loaded()
    app.run(host="127.0.0.1", port=5000, debug=False)
