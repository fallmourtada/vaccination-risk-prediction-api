from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np

app = FastAPI()

# Charger le modèle
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Schéma des données pour Swagger
class MomData(BaseModel):
    niveau_instruction: str
    nombre_enfants: int
    retard_vaccinal: str
    distance_centre_sante: float
    acces_transport: str
    zone_residence: str
    niveau_revenu_menage: str

# Mappings identiques à Streamlit
mapping_instruction = {"Aucun": 0, "Primaire": 1, "Secondaire": 2, "Supérieur": 3}
mapping_oui_non = {"Non": 0, "Oui": 1}
mapping_zone = {"Urbaine": 0, "Rurale": 1}
mapping_revenu = {"Bas": 0, "Moyen": 1, "Élevé": 2}

@app.post("/predict")
def predict(data: MomData):
    input_array = np.array([[
        mapping_instruction[data.niveau_instruction],
        data.nombre_enfants,
        mapping_oui_non[data.retard_vaccinal],
        data.distance_centre_sante,
        mapping_oui_non[data.acces_transport],
        mapping_zone[data.zone_residence],
        mapping_revenu[data.niveau_revenu_menage]
    ]])

    prediction = int(model.predict(input_array)[0])  # convertir en int Python
    proba = model.predict_proba(input_array)[0] * 100

    classes = ["Faible risque", "Risque modéré", "Haut risque"]

    return {
        "prediction": classes[prediction],
        "probabilities": {
            classes[0]: float(proba[0]),  # convertir numpy.float32 → float
            classes[1]: float(proba[1]),
            classes[2]: float(proba[2])
        }
    }

@app.get("/")
def home():
    return {"message": "API risque prediction active"}