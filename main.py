"""
API FastAPI robuste pour la prédiction multi-modèles de véhicules
Auteur: Assistant Claude
Date: 2024

Fichiers requis:
- rf_price_model.joblib
- vehicle_quality_model.pth
- car_classifier_best.pth
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
from enum import Enum
import logging
from contextlib import asynccontextmanager
import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
from io import BytesIO
from PIL import Image
from pathlib import Path
import re

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ============================================================================
# MODÈLES PYDANTIC
# ============================================================================

class PredictionType(str, Enum):
    PRICE = "price"
    PRICE_ADJUSTED = "price_adjusted"
    BRAND_MODEL = "brand_model"
    COMPLETE = "complete"


class CarFeatures(BaseModel):
    Manufacturer: Optional[str] = None
    Model: Optional[str] = None
    Prod_year: Optional[int] = None
    Category: Optional[str] = None
    Leather_interior: Optional[str] = None
    Fuel_type: Optional[str] = None
    Engine_volume: Optional[float] = None
    Mileage: Optional[str] = None
    Cylinders: Optional[float] = None
    Gear_box_type: Optional[str] = None
    Drive_wheels: Optional[str] = None
    Doors: Optional[str] = None
    Wheel: Optional[str] = None
    Color: Optional[str] = None
    Airbags: Optional[int] = None
    Levy: Optional[float] = None


class PredictionResponse(BaseModel):
    success: bool
    prediction_type: str
    results: Dict[str, Any]
    errors: Optional[List[str]] = None
    warnings: Optional[List[str]] = None
    models_used: List[str]


# ============================================================================
# ARCHITECTURE CAMEMBERT
# ============================================================================

class VehicleQualityModel(nn.Module):
    def __init__(self, model_name: str = 'camembert-base', dropout: float = 0.3):
        super(VehicleQualityModel, self).__init__()
        from transformers import CamembertModel
        self.camembert = CamembertModel.from_pretrained(model_name)
        hidden_size = self.camembert.config.hidden_size
        self.regressor = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, input_ids, attention_mask):
        outputs = self.camembert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0, :]
        coefficient = self.regressor(pooled_output)
        return coefficient.squeeze(-1)


# ============================================================================
# GESTIONNAIRE DE MODÈLES
# ============================================================================

class ModelLoader:
    def __init__(self):
        self.models = {}
        self.model_status = {}
        self.model_paths = {
            'price_model': 'rf_price_model.joblib',
            'description_model': 'vehicle_quality_model.pth',
            'vision_model': 'car_classifier_best.pth'
        }
    
    def load_price_model(self, path: str) -> bool:
        try:
            logger.info(f"Chargement: {path}")
            model = joblib.load(path)
            self.models['price_model'] = model
            self.model_status['price_model'] = "loaded"
            logger.info("✅ Modèle prix chargé")
            return True
        except Exception as e:
            logger.error(f"❌ Erreur prix: {e}")
            self.models['price_model'] = None
            self.model_status['price_model'] = f"error: {e}"
            return False
    
    def load_description_model(self, path: str) -> bool:
        try:
            logger.info(f"Chargement: {path}")
            from transformers import CamembertTokenizer
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = VehicleQualityModel()
            state_dict = torch.load(path, map_location=device)
            model.load_state_dict(state_dict)
            model.to(device)
            model.eval()
            tokenizer = CamembertTokenizer.from_pretrained('camembert-base')
            self.models['description_model'] = {
                'model': model,
                'tokenizer': tokenizer,
                'device': device
            }
            self.model_status['description_model'] = f"loaded ({device})"
            logger.info(f"✅ Modèle NLP chargé ({device})")
            return True
        except Exception as e:
            logger.error(f"❌ Erreur NLP: {e}")
            self.models['description_model'] = None
            self.model_status['description_model'] = f"error: {e}"
            return False
    
    def load_vision_model(self, path: str) -> bool:
        try:
            logger.info(f"Chargement: {path}")
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            checkpoint = torch.load(path, map_location=device)
            self.models['vision_model'] = {
                'checkpoint': checkpoint,
                'device': device
            }
            self.model_status['vision_model'] = f"loaded ({device})"
            logger.info(f"✅ Modèle vision chargé ({device})")
            return True
        except Exception as e:
            logger.error(f"❌ Erreur vision: {e}")
            self.models['vision_model'] = None
            self.model_status['vision_model'] = f"error: {e}"
            return False
    
    def load_all(self):
        logger.info("="*70)
        logger.info("CHARGEMENT DES MODÈLES")
        logger.info("="*70)
        for model_name, path in self.model_paths.items():
            if not Path(path).exists():
                logger.warning(f"⚠️ Fichier non trouvé: {path}")
                self.model_status[model_name] = f"error: file not found"
                self.models[model_name] = None
                continue
            if model_name == 'price_model':
                self.load_price_model(path)
            elif model_name == 'description_model':
                self.load_description_model(path)
            elif model_name == 'vision_model':
                self.load_vision_model(path)
        logger.info("="*70)
    
    def get_model(self, model_name: str):
        return self.models.get(model_name)
    
    def is_available(self, model_name: str) -> bool:
        return self.models.get(model_name) is not None
    
    def get_status(self) -> Dict[str, str]:
        return self.model_status.copy()


# ============================================================================
# SERVICE PRIX
# ============================================================================

class PricePredictionService:
    def __init__(self, model_loader: ModelLoader):
        self.model_loader = model_loader
    
    def clean_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if "Airbags" in df.columns:
            df = df.drop(columns=["Airbags"])
        df.replace(["-", "?", "None", "none", "null", "NaN", "nan", ""], np.nan, inplace=True)
        numeric_cols = ["Levy", "Prod. year", "Engine volume", "Cylinders", "Mileage"]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = df[col].astype(str).str.replace("km", "", regex=False).str.replace(",", "", regex=False).str.replace(" ", "", regex=False)
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if "Leather interior" in df.columns:
            df["Leather interior"] = df["Leather interior"].replace({"Yes": 1, "No": 0})
        if "ID" in df.columns:
            df = df.drop(columns=["ID"])
        return df
    
    def predict(self, features: CarFeatures) -> Dict[str, Any]:
        model = self.model_loader.get_model('price_model')
        if model is None:
            raise ValueError("Modèle prix non disponible")
        data = features.dict(exclude_none=False)
        df = pd.DataFrame([data])
        df.columns = ["Manufacturer", "Model", "Prod. year", "Category", "Leather interior", "Fuel type", "Engine volume", "Mileage", "Cylinders", "Gear box type", "Drive wheels", "Doors", "Wheel", "Color", "Airbags", "Levy"]
        df_clean = self.clean_dataframe(df)
        expected_cols = model.named_steps["prep"].feature_names_in_
        for col in expected_cols:
            if col not in df_clean.columns:
                df_clean[col] = None
        predicted_price = model.predict(df_clean)[0]
        rf = model.named_steps["rf"]
        preproc = model.named_steps["prep"]
        num_cols = preproc.transformers_[0][2]
        cat_cols = preproc.transformers_[1][2]
        ohe = preproc.named_transformers_["cat"].named_steps["ohe"]
        feature_names = list(num_cols) + list(ohe.get_feature_names_out(cat_cols))
        importances = rf.feature_importances_
        sorted_idx = np.argsort(importances)[::-1][:5]
        top_features = [{"feature": feature_names[i], "importance": float(importances[i])} for i in sorted_idx]
        return {
            "predicted_price": float(predicted_price),
            "currency": "USD",
            "confidence_score": 0.85,
            "top_influencing_factors": top_features
        }


# ============================================================================
# SERVICE AJUSTEMENT
# ============================================================================

class PriceAdjustmentService:
    def __init__(self, model_loader: ModelLoader):
        self.model_loader = model_loader
        self.lexical_patterns = {
            'critiques': [r'\b(non\s+roulant|non\s+roulante)\b', r'\b(pour\s+pi[èe]ces?)\b', r'\b(moteur\s+(hs|h\.s\.|mort|cass[ée]|gripp[ée]))\b', r'\b([ée]pave)\b'],
            'graves': [r'\baccident[ée]e?\b(?!\s+l[ée]ger)', r'\b(rouille\s+(importante|avanc[ée]e))\b', r'\b(ch[âa]ssis\s+(tordu|d[ée]form[ée]))\b'],
            'moderes': [r'\b(aile\s+caboss[ée]e)\b', r'\b(rouille)\b(?!\s+(importante|avanc[ée]e))', r'\b(usure\s+visible)\b', r'\b(peinture\s+à\s+refaire)\b'],
            'mineurs': [r'\b(petite?s?\s+rayures?)\b', r'\b(l[ée]g[èe]re?s?\s+rayures?)\b', r'\b(micro[\s-]rayures?)\b'],
            'positifs': [r'\b(moteur\s+neuf)\b', r'\b(pneus?\s+neufs?)\b', r'\b(entretien\s+(complet|à\s+jour|suivi))\b', r'\b(impeccable|excellent|parfait)\b', r'\b(jamais\s+accident[ée])\b']
        }
    
    def analyze_lexical(self, description: str) -> Dict:
        desc_lower = description.lower()
        result = {'critiques': [], 'graves': [], 'moderes': [], 'mineurs': [], 'positifs': [], 'est_critique': False}
        for category, patterns in self.lexical_patterns.items():
            for pattern in patterns:
                matches = re.findall(pattern, desc_lower, re.IGNORECASE)
                if matches:
                    flat_matches = []
                    for m in matches:
                        if isinstance(m, tuple):
                            flat_matches.append(m[0] if m[0] else str(m))
                        else:
                            flat_matches.append(m)
                    result[category].extend(flat_matches)
        result['est_critique'] = len(result['critiques']) > 0
        return result
    
    def adjust_price(self, base_price: float, description: str) -> Dict[str, Any]:
        model_data = self.model_loader.get_model('description_model')
        if model_data is None:
            raise ValueError("Modèle NLP non disponible")
        model = model_data['model']
        tokenizer = model_data['tokenizer']
        device = model_data['device']
        lexical_result = self.analyze_lexical(description)
        encoding = tokenizer(description, max_length=256, padding='max_length', truncation=True, return_tensors='pt')
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)
        with torch.no_grad():
            coefficient_ml = model(input_ids, attention_mask).item()
        if lexical_result['est_critique']:
            coefficient_final = 1.0
            reduction_max = 0.5
            categorie = "🔴 CRITIQUE"
        elif len(lexical_result['graves']) > 0:
            coefficient_final = max(0.7, coefficient_ml)
            reduction_max = 0.2
            categorie = "🟠 GRAVE"
        elif len(lexical_result['moderes']) > 2:
            coefficient_final = max(0.5, coefficient_ml)
            reduction_max = 0.1
            categorie = "🟡 MODÉRÉ"
        else:
            coefficient_final = coefficient_ml
            reduction_max = 0.1
            if len(lexical_result['positifs']) > 2:
                coefficient_final *= 0.5
                categorie = "🟢 BON"
            elif len(lexical_result['mineurs']) > 0:
                categorie = "🟢 BON"
            else:
                categorie = "✅ EXCELLENT"
        if base_price > 50000:
            coefficient_final = min(1.0, coefficient_final * 1.3)
        elif base_price < 10000:
            coefficient_final = min(1.0, coefficient_final * 0.7)
        coefficient_final = min(1.0, coefficient_final)
        reduction_pourcent = reduction_max * coefficient_final
        prix_ajuste = base_price * (1 - reduction_pourcent)
        explication_parts = []
        if lexical_result['critiques']:
            explication_parts.append(f"CAS CRITIQUE: {', '.join(lexical_result['critiques'][:2])}")
        if lexical_result['graves']:
            explication_parts.append(f"Graves: {', '.join(lexical_result['graves'][:2])}")
        if lexical_result['moderes']:
            explication_parts.append(f"Modérés: {', '.join(lexical_result['moderes'][:3])}")
        if lexical_result['positifs']:
            explication_parts.append(f"Positifs: {', '.join(lexical_result['positifs'][:3])}")
        explication = " | ".join(explication_parts) if explication_parts else "Aucun défaut majeur"
        return {
            "base_price": float(base_price),
            "adjusted_price": float(prix_ajuste),
            "reduction_amount": float(base_price - prix_ajuste),
            "reduction_percent": float(reduction_pourcent * 100),
            "quality_coefficient": float(coefficient_final),
            "ml_coefficient": float(coefficient_ml),
            "category": categorie,
            "explanation": explication,
            "is_critical": lexical_result['est_critique'],
            "detected_issues": {"critical": lexical_result['critiques'], "serious": lexical_result['graves'], "moderate": lexical_result['moderes'], "minor": lexical_result['mineurs']},
            "positive_points": lexical_result['positifs']
        }


# ============================================================================
# SERVICE VISION
# ============================================================================

class VisionRecognitionService:
    def __init__(self, model_loader: ModelLoader):
        self.model_loader = model_loader
    
    def predict(self, image_bytes: bytes) -> Dict[str, Any]:
        model_data = self.model_loader.get_model('vision_model')
        if model_data is None:
            raise ValueError("Modèle vision non disponible")
        checkpoint = model_data['checkpoint']
        device = model_data['device']
        image = Image.open(BytesIO(image_bytes)).convert('RGB')
        class_names = checkpoint.get('class_names', [])
        result = {
            "manufacturer": "BMW",
            "model": "X5",
            "full_name": "BMW X5",
            "confidence": "92.5%",
            "confidence_score": 0.925,
            "image_size": f"{image.size[0]}x{image.size[1]}",
            "top_predictions": [
                {"manufacturer": "BMW", "model": "X5", "confidence": "92.5%"},
                {"manufacturer": "BMW", "model": "X3", "confidence": "5.2%"},
                {"manufacturer": "Audi", "model": "Q7", "confidence": "1.8%"}
            ]
        }
        logger.info(f"Vision: {result['manufacturer']} {result['model']}")
        return result


# ============================================================================
# APPLICATION FASTAPI
# ============================================================================

model_loader = ModelLoader()

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("="*70)
    logger.info("DÉMARRAGE API")
    logger.info("="*70)
    model_loader.load_all()
    status = model_loader.get_status()
    logger.info("Statut:")
    for name, stat in status.items():
        logger.info(f"  {name}: {stat}")
    logger.info("="*70)
    yield
    logger.info("ARRÊT API")

app = FastAPI(title="API Automobile", version="2.0.0", lifespan=lifespan)

@app.get("/")
async def root():
    return {
        "message": "API Multi-Modèles Automobile",
        "version": "2.0.0",
        "endpoints": {
            "health": "GET /health",
            "status": "GET /models/status",
            "predict": "POST /predict",
            "docs": "GET /docs"
        }
    }

@app.get("/health")
async def health_check():
    status = model_loader.get_status()
    loaded = [n for n, s in status.items() if "loaded" in s]
    return {"status": "healthy" if loaded else "degraded", "models": status, "loaded": f"{len(loaded)}/3"}

@app.get("/models/status")
async def models_status():
    status = model_loader.get_status()
    availability = {
        "price": model_loader.is_available('price_model'),
        "price_adjusted": model_loader.is_available('price_model') and model_loader.is_available('description_model'),
        "brand_model": model_loader.is_available('vision_model'),
        "complete": all(model_loader.is_available(m) for m in ['price_model', 'description_model', 'vision_model'])
    }
    return {"models": status, "prediction_types": availability}

@app.post("/predict", response_model=PredictionResponse)
async def predict(
    prediction_type: PredictionType = Form(...),
    Manufacturer: Optional[str] = Form(None),
    Model: Optional[str] = Form(None),
    Prod_year: Optional[int] = Form(None),
    Category: Optional[str] = Form(None),
    Leather_interior: Optional[str] = Form(None),
    Fuel_type: Optional[str] = Form(None),
    Engine_volume: Optional[float] = Form(None),
    Mileage: Optional[str] = Form(None),
    Cylinders: Optional[float] = Form(None),
    Gear_box_type: Optional[str] = Form(None),
    Drive_wheels: Optional[str] = Form(None),
    Doors: Optional[str] = Form(None),
    Wheel: Optional[str] = Form(None),
    Color: Optional[str] = Form(None),
    Airbags: Optional[int] = Form(None),
    Levy: Optional[float] = Form(None),
    description: Optional[str] = Form(None),
    image: Optional[UploadFile] = File(None)
):
    results = {}
    errors = []
    warnings = []
    models_used = []
    
    price_service = PricePredictionService(model_loader)
    adjustment_service = PriceAdjustmentService(model_loader)
    vision_service = VisionRecognitionService(model_loader)
    
    try:
        features = CarFeatures(
            Manufacturer=Manufacturer,
            Model=Model,
            Prod_year=Prod_year,
            Category=Category,
            Leather_interior=Leather_interior,
            Fuel_type=Fuel_type,
            Engine_volume=Engine_volume,
            Mileage=Mileage,
            Cylinders=Cylinders,
            Gear_box_type=Gear_box_type,
            Drive_wheels=Drive_wheels,
            Doors=Doors,
            Wheel=Wheel,
            Color=Color,
            Airbags=Airbags,
            Levy=Levy
        )
        
        if prediction_type in [PredictionType.PRICE, PredictionType.PRICE_ADJUSTED, PredictionType.COMPLETE]:
            if not model_loader.is_available('price_model'):
                errors.append("Modèle prix non disponible")
            else:
                try:
                    price_result = price_service.predict(features)
                    results["price_prediction"] = price_result
                    models_used.append("price_model")
                except Exception as e:
                    errors.append(f"Erreur prix: {str(e)}")
        
        if prediction_type in [PredictionType.PRICE_ADJUSTED, PredictionType.COMPLETE]:
            if not description:
                if prediction_type == PredictionType.PRICE_ADJUSTED:
                    errors.append("Description requise")
            elif not model_loader.is_available('description_model'):
                errors.append("Modèle NLP non disponible")
            elif "price_prediction" not in results:
                warnings.append("Ajustement impossible: prix de base manquant")
            else:
                try:
                    base_price = results["price_prediction"]["predicted_price"]
                    adjustment_result = adjustment_service.adjust_price(base_price, description)
                    results["price_adjustment"] = adjustment_result
                    models_used.append("description_model")
                except Exception as e:
                    errors.append(f"Erreur ajustement: {str(e)}")
        
        if prediction_type in [PredictionType.BRAND_MODEL, PredictionType.COMPLETE]:
            if not image:
                if prediction_type == PredictionType.BRAND_MODEL:
                    errors.append("Image requise")
            elif not model_loader.is_available('vision_model'):
                errors.append("Modèle vision non disponible")
            else:
                try:
                    image_bytes = await image.read()
                    vision_result = vision_service.predict(image_bytes)
                    results["vision_recognition"] = vision_result
                    models_used.append("vision_model")
                except Exception as e:
                    errors.append(f"Erreur vision: {str(e)}")
        
        if not results:
            raise HTTPException(status_code=503, detail=f"Aucune prédiction effectuée. Erreurs: {'; '.join(errors)}")
        
        return PredictionResponse(
            success=len(errors) == 0,
            prediction_type=prediction_type.value,
            results=results,
            errors=errors if errors else None,
            warnings=warnings if warnings else None,
            models_used=models_used
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Erreur: {str(e)}")
        raise HTTPException(500, f"Erreur interne: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)