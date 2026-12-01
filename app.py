import io
import csv
import hashlib
import time
from datetime import datetime, timezone

import numpy as np
import streamlit as st
import torch
from PIL import Image
from supabase import create_client
from torch import nn
from torchvision import models, transforms

MODEL_BUCKET = "bcs-models"
MODEL_OBJECT = "models/bcs_mobilenet_v3_flexible.pt"

VIEW_ORDER = ["Dorso-caudale", "Arrière", "Latérale gauche", "Latérale droite"]
RACE_OPTIONS = ["Holstein", "Pie rouge", "Jersey", "Montbéliarde", "Blanc-Bleu Belge", "Autre", "Inconnue"]
PHYSIO_OPTIONS = ["Début de lactation (0–60 j)", "Milieu de lactation (61–180 j)", "Fin de lactation (>180 j)", "Tarissement", "Génisse", "Inconnu"]
META_FIELDS = {"race": "Race", "stade_lactation": "Stade physiologique", "poids_kg": "Poids (kg)", "parite": "Parité", "jours_en_lait": "Jours en lait (DIM)"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

st.set_page_config(page_title="BCS Predictor — Flexible multi-vues", page_icon="🐄", layout="wide")


def _secret(*names):
    for name in names:
        value = st.secrets.get(name, "")
        if value:
            return value
    raise RuntimeError("Secret manquant : " + " ou ".join(names))


@st.cache_resource
def get_supabase():
    return create_client(
        _secret("SUPABASE_URL"),
        _secret("SUPABASE_SECRET_KEY", "SUPABASE_KEY"),
    )


class FlexibleMultiViewMobileNet(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.mobilenet_v3_small(weights=None)
        self.features = base.features
        self.avgpool = base.avgpool
        self.feature_dim = base.classifier[0].in_features
        self.regressor = nn.Sequential(
            nn.Linear((self.feature_dim + 1) * len(VIEW_ORDER), 512),
            nn.Hardswish(),
            nn.Dropout(0.25),
            nn.Linear(512, 128),
            nn.Hardswish(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )

    def encode(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, x, mask):
        b, v, c, h, w = x.shape
        f = self.encode(x.reshape(b * v, c, h, w))
        f = f.reshape(b, v, self.feature_dim)
        f = f * mask.unsqueeze(-1)
        z = torch.cat([f, mask.unsqueeze(-1)], dim=-1).reshape(b, -1)
        return self.regressor(z).squeeze(1)


@st.cache_resource(show_spinner="Chargement du modèle flexible…")
def load_predictor():
    payload = get_supabase().storage.from_(MODEL_BUCKET).download(MODEL_OBJECT)
    bundle = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)

    if bundle.get("architecture") != "mobilenet_v3_small_flexible_multiview":
        raise RuntimeError("Le fichier de modèle n'est pas le modèle flexible attendu.")

    if bundle.get("view_order", VIEW_ORDER) != VIEW_ORDER:
        raise RuntimeError("Ordre des vues incompatible.")
    bundle["model_sha256"] = hashlib.sha256(payload).hexdigest()
    model = FlexibleMultiViewMobileNet()
    model.load_state_dict(bundle["state_dict"])
    model.eval()

    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(int(bundle.get("input_size", 224))),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return model, tf, bundle


def round_quarter(x):
    return round(x * 4) / 4


def predict(images_by_view, model, tf, bundle):
    tensors = []
    mask = []

    blank = torch.zeros(3, int(bundle.get("input_size", 224)), int(bundle.get("input_size", 224)))
    for view in VIEW_ORDER:
        img = images_by_view.get(view)
        if img is None:
            tensors.append(blank)
            mask.append(0.0)
        else:
            tensors.append(tf(img.convert("RGB")))
            mask.append(1.0)

    x = torch.stack(tensors).unsqueeze(0)
    m = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        raw = float(model(x, m).item())

    raw = float(np.clip(raw, bundle.get("score_min", 1.0), bundle.get("score_max", 5.0)))
    return raw, round_quarter(raw), int(sum(mask))


PHOTO_BUCKET = "bcs-photos"

@st.cache_data(ttl=60, show_spinner=False)
def list_acquisitions():
    rows = []
    page = 500
    offset = 0
    while True:
        data = (get_supabase().table("acquisitions")
                .select("acquisition_id,animal_id,exploitation,date_acquisition,heure_acquisition,vue_photo,photo_path,quality_status,race,stade_lactation,poids_kg,parite,jours_en_lait")
                .eq("quality_status", "accepted")
                .in_("vue_photo", VIEW_ORDER)
                .order("acquisition_id")
                .range(offset, offset + page - 1).execute().data or [])
        rows.extend(data)
        if len(data) < page:
            break
        offset += len(data)
    return rows

@st.cache_data(ttl=120, show_spinner=False, max_entries=256)
def fetch_photo(path):
    return get_supabase().storage.from_(PHOTO_BUCKET).download(path)


def decode_image(payload):
    with Image.open(io.BytesIO(payload)) as im:
        # Même orientation brute que le script d'entraînement existant.
        return im.convert("RGB")


def csv_bytes(rows):
    if not rows:
        return b""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), delimiter=";")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")


def metadata_form(key, records=None):
    """One editable metadata record per prediction; never write to acquisitions."""
    records = records or []
    defaults = {}
    conflicts = []
    for field in META_FIELDS:
        values = []
        for r in records:
            value = r.get(field)
            if value is None or value == "":
                continue
            if field == "poids_kg":
                value = float(value)
                if value == 0:
                    continue
            elif field in ("parite", "jours_en_lait"):
                value = int(value)
            else:
                value = str(value)
            if value not in values:
                values.append(value)
        defaults[field] = values[0] if len(values) == 1 else None
        if len(values) > 1:
            conflicts.append(META_FIELDS[field] + " : " + ", ".join(map(str, values)))
    st.markdown("#### Métadonnées de l’animal")
    st.caption("Une seule fiche pour toutes les vues. Champs facultatifs ; les données inconnues restent non renseignées. Ces valeurs sont exportées mais ne modifient pas le modèle ni la base d’acquisition.")
    if conflicts:
        st.warning("Métadonnées discordantes entre les photographies. Vérifiez et renseignez les champs concernés : " + " ; ".join(conflicts))
    def categorical(field, options):
        initial = defaults[field]
        opts = [None] + list(options)
        if initial is not None and initial not in opts:
            opts.append(initial)
        return st.selectbox(META_FIELDS[field], opts, index=opts.index(initial), format_func=lambda x: "Non renseigné" if x is None else x, key=f"{key}_{field}")
    def numeric(field, lo, hi, step):
        initial = defaults[field]
        if initial is not None and not lo <= initial <= hi:
            st.warning(f"{META_FIELDS[field]} hors plage : {initial}. Vérifiez la valeur.")
            initial = None
        return st.number_input(META_FIELDS[field], min_value=lo, max_value=hi, value=initial, step=step, key=f"{key}_{field}", placeholder="Non renseigné")
    a,b = st.columns(2)
    with a:
        race = categorical("race", RACE_OPTIONS)
        parity = numeric("parite", 0, 15, 1)
        dim = numeric("jours_en_lait", 0, 1000, 1)
    with b:
        stage = categorical("stade_lactation", PHYSIO_OPTIONS)
        weight = numeric("poids_kg", 0.0, 1500.0, 1.0)
    return dict(race=race, stade_lactation=stage, poids_kg=weight if weight else None, parite=parity, jours_en_lait=dim)


st.title("BCS Cattle Predictor — multi-vues")
st.caption("Une identification par animal, une prédiction pour 1 à 4 vues.")
try:
    model, tf, bundle = load_predictor()
except Exception as exc:
    st.error("Le modèle flexible ne peut pas être chargé. Vérifiez le fichier modèle et les secrets Supabase.")
    st.code(str(exc))
    st.stop()

if "bcs_history" not in st.session_state:
    st.session_state.bcs_history = []
if "bcs_start" not in st.session_state:
    st.session_state.bcs_start = None
if "bcs_trial" not in st.session_state:
    st.session_state.bcs_trial = 0

with st.sidebar:
    st.subheader("Chronométrage")
    st.caption("Démarrer avant l'identification et la sélection / prise des photos. Le temps écoulé inclut les manipulations et les attentes.")
    if st.button("Nouvel essai / démarrer le chronomètre"):
        st.session_state.bcs_trial += 1
        st.session_state.bcs_start = time.perf_counter()
        st.rerun()
    st.write("Chronomètre démarré" if st.session_state.bcs_start is not None else "Chronomètre non démarré")
    st.caption("L'historique est conservé dans cette session navigateur uniquement. Exportez-le avant de fermer ou redémarrer l'application.")
    if st.session_state.bcs_history:
        st.download_button("Exporter les prédictions (CSV)", csv_bytes(st.session_state.bcs_history), "bcs_predictions.csv", "text/csv")
    if st.button("Recharger les données et le modèle"):
        list_acquisitions.clear()
        fetch_photo.clear()
        load_predictor.clear()
        st.rerun()

trial = st.session_state.bcs_trial
mode = st.radio("Source des photographies", ["Base d'acquisition Supabase", "Nouvelle acquisition"], horizontal=True, key=f"mode_{trial}")
images = {}
source_ids = {}
animal = ""
farm = ""
session_date = ""
metadata = dict.fromkeys(META_FIELDS)
if mode == "Base d'acquisition Supabase":
    st.caption("Seules les photos acceptées au contrôle qualité sont proposées. Aucun score de référence n'est lu ni affiché.")
    try:
        records = list_acquisitions()
    except Exception as exc:
        st.error("Impossible de lire la table acquisitions.")
        st.code(str(exc))
        st.stop()
    animals = sorted({(str(r['exploitation']), str(r['animal_id'])) for r in records})
    choice = st.selectbox("Animal enregistré", animals, index=None, format_func=lambda x: f"{x[1]} — {x[0]}", key=f"animal_{trial}")
    if choice is not None:
        farm, animal = choice
        animal_rows = [r for r in records if (str(r['exploitation']), str(r['animal_id'])) == choice]
        dates = sorted({str(r['date_acquisition']) for r in animal_rows}, reverse=True)
        session_date = st.selectbox("Date d'acquisition", dates, key=f"date_{trial}_{choice}")
        rows = [r for r in animal_rows if str(r['date_acquisition']) == session_date]
        st.caption("Les vues sont regroupées par exploitation, animal et date. Si plusieurs prises existent le même jour, vérifiez qu'elles appartiennent à la même séance.")
        metadata = metadata_form(f"meta_{trial}_{choice}_{session_date}", rows)
        cols = st.columns(2)
        for i, view in enumerate(VIEW_ORDER):
            with cols[i % 2]:
                st.subheader(view)
                options = sorted([r for r in rows if r['vue_photo'] == view], key=lambda r: (str(r['heure_acquisition']), str(r['acquisition_id'])))
                if not options:
                    st.info("Vue indisponible")
                    continue
                if len(options) > 1:
                    st.warning("Plusieurs photos pour cette vue : sélectionner explicitement celle de la séance souhaitée.")
                chosen = st.selectbox("Photographie", options, index=0 if len(options)==1 else None,
                    format_func=lambda r: f"{r['heure_acquisition']} — {str(r['acquisition_id'])[:8]}", key=f"photo_{trial}_{choice}_{session_date}_{i}")
                if chosen is None:
                    continue
                if st.checkbox("Utiliser cette vue", value=True, key=f"use_{trial}_{chosen['acquisition_id']}"):
                    try:
                        images[view] = decode_image(fetch_photo(chosen['photo_path']))
                        source_ids[view] = str(chosen['acquisition_id'])
                        st.image(images[view], use_container_width=True)
                    except Exception as exc:
                        st.warning(f"Photo non disponible : {exc}")
else:
    animal = st.text_input("Identification de la vache", key=f"new_animal_{trial}").strip()
    farm = st.text_input("Exploitation (facultatif)", key=f"new_farm_{trial}").strip()
    session_date = str(st.date_input("Date de la séance", key=f"new_date_{trial}"))
    metadata = metadata_form(f"new_meta_{trial}_{animal}_{farm}_{session_date}")
    cols = st.columns(2)
    for i, view in enumerate(VIEW_ORDER):
        with cols[i % 2]:
            st.subheader(view)
            method = st.radio("Source", ["Importer", "Appareil photo"], horizontal=True, key=f"method_{trial}_{i}")
            f = (st.file_uploader("Importer une photo", type=["jpg", "jpeg", "png"], key=f"file_{trial}_{i}") if method == "Importer" else st.camera_input("Prendre la photo", key=f"camera_{trial}_{i}"))
            if f is not None:
                try:
                    payload = f.getvalue()
                    images[view] = decode_image(payload)
                    source_ids[view] = hashlib.sha256(payload).hexdigest()
                    st.image(images[view], use_container_width=True)
                except Exception as exc:
                    st.warning(f"Image illisible : {exc}")
    st.caption("Les nouvelles photos sont utilisées pour la prédiction uniquement ; elles ne sont pas ajoutées à la base d'apprentissage.")

n = len(images)
if not n:
    st.info("Sélectionnez au moins une vue.")
else:
    st.write(f"**{n} vue(s) disponible(s) sur 4**")
    if n < 4:
        st.warning("Prédiction partielle : la précision dépend des vues disponibles.")
    if len(set(source_ids.values())) != n:
        st.error("Une même photo a été fournie plusieurs fois. Corrigez la sélection.")
    elif st.button("Déterminer le BCS", type="primary", use_container_width=True, disabled=not bool(animal)):
        started = time.perf_counter()
        try:
            raw, rounded, n_used = predict(images, model, tf, bundle)
        except Exception as exc:
            st.error(f"Erreur de prédiction : {exc}")
            st.stop()
        finished = time.perf_counter()
        start = st.session_state.bcs_start
        row = dict(animal_id=animal, exploitation=farm, date_acquisition=session_date,
                   **metadata, source=mode, prediction_utc=datetime.now(timezone.utc).isoformat(),
                   n_views=n_used, views=" | ".join(v for v in VIEW_ORDER if v in images),
                   photo_identifiers=" | ".join(f"{v}: {source_ids[v]}" for v in VIEW_ORDER if v in source_ids),
                   bcs_raw=round(raw, 6), bcs_rounded=rounded,
                   preparation_s=round(started-start, 3) if start is not None else "",
                   prediction_s=round(finished-started, 3),
                   total_s=round(finished-start, 3) if start is not None else "",
                   model_trained_at=bundle.get("trained_at_utc", ""), model_sha256=bundle["model_sha256"])
        st.session_state.bcs_history.append(row)
        st.session_state.bcs_start = None
        st.session_state.bcs_result = row

result = st.session_state.get("bcs_result")
if result:
    st.divider()
    st.subheader(f"Dernière prédiction — {result['animal_id']} — {result['date_acquisition']}")
    c1,c2,c3 = st.columns(3)
    c1.metric("BCS estimé", f"{result['bcs_rounded']:.2f}")
    c2.metric("Calcul (s)", f"{result['prediction_s']:.3f}")
    c3.metric("Temps total (s)", str(result['total_s']) if result['total_s'] != "" else "Non mesuré")
    st.caption(f"Score continu : {result['bcs_raw']:.3f} | {result['n_views']} vue(s) | {result['views']}")
    st.caption(" | ".join(f"{label} : {result.get(field) if result.get(field) is not None else 'Non renseigné'}" for field, label in META_FIELDS.items()))
    if result['preparation_s'] != "":
        st.write(f"Préparation : {result['preparation_s']:.3f} s")
    st.download_button("Exporter cette prédiction", csv_bytes([result]), "bcs_prediction.csv", "text/csv")

with st.expander("Performances de validation du modèle chargé"):
    st.write(f"Entraînement : {bundle.get('trained_at_utc', 'non renseigné')}")
    perf = bundle.get("validation_metrics_by_n_views", {})
    for k in ["4", "3", "2", "1"]:
        if k in perf:
            m = perf[k]
            st.write(f"{k} vue(s) — MAE {m['mae']:.3f} | ±0,25 : {100*m['within_0_25']:.1f} % | ±0,50 : {100*m['within_0_50']:.1f} %")
    st.caption("Ces performances historiques ne constituent pas une garantie individuelle ni une validation prospective.")
if st.session_state.bcs_history:
    with st.expander("Historique de cette session"):
        st.dataframe(st.session_state.bcs_history, use_container_width=True)
        st.download_button("Exporter tout l'historique", csv_bytes(st.session_state.bcs_history), "bcs_predictions.csv", "text/csv", key="export_all")
st.warning("Prototype de recherche : validation indépendante nécessaire. Réserver l'accès à des utilisateurs autorisés.")
