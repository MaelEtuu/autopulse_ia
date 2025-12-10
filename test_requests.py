"""
Script de test pour l'API Multi-Modèles Automobile
Teste les 3 modèles séparément et en mode complet

Usage:
    python test_requests.py

Prérequis:
    pip install requests
"""

import requests
import json
from pathlib import Path


# Configuration
API_URL = "http://localhost:8000"
IMAGE_PATH = "test_car.jpg"  # Remplacez par votre image de test


def print_response(response, title):
    """Affiche une réponse de manière formatée"""
    print("\n" + "=" * 80)
    print(f"🧪 {title}")
    print("=" * 80)
    print(f"Status: {response.status_code}")
    
    try:
        data = response.json()
        print(json.dumps(data, indent=2, ensure_ascii=False))
    except:
        print(response.text)
    
    print("=" * 80)


def test_health():
    """Test 0: Vérifier l'état de santé de l'API"""
    print("\n" + "🏥 " * 20)
    print("TEST 0: HEALTH CHECK")
    print("🏥 " * 20)
    
    response = requests.get(f"{API_URL}/health")
    print_response(response, "Health Check")
    
    response = requests.get(f"{API_URL}/models/status")
    print_response(response, "Models Status")


def test_1_price_prediction():
    """Test 1: Prédiction de prix seule (Random Forest)"""
    print("\n" + "💰 " * 20)
    print("TEST 1: PRÉDICTION DE PRIX (Random Forest)")
    print("💰 " * 20)
    
    data = {
        'prediction_type': 'price',
        'Manufacturer': 'HONDA',
        'Model': 'Civic',
        'Prod_year': 2017,
        'Category': 'Sedan',
        'Leather_interior': 'No',
        'Fuel_type': 'Petrol',
        'Engine_volume': 2.0,
        'Mileage': '60000 km',
        'Cylinders': 4.0,
        'Gear_box_type': 'Manual',
        'Drive_wheels': 'Front',
        'Doors': '04-May',
        'Wheel': 'Left wheel',
        'Color': 'Blue',
        'Airbags': 5,
        'Levy': 1200
    }
    
    response = requests.post(f"{API_URL}/predict", data=data)
    print_response(response, "Test 1: Prédiction de prix")
    
    return response


def test_2_price_adjustment():
    """Test 2: Ajustement de prix avec description (CamemBERT)"""
    print("\n" + "📝 " * 20)
    print("TEST 2: AJUSTEMENT DE PRIX AVEC DESCRIPTION (CamemBERT)")
    print("📝 " * 20)
    
    # Test 2A: Description positive
    print("\n🟢 Test 2A: Description POSITIVE")
    data_positive = {
        'prediction_type': 'price_adjusted',
        'Manufacturer': 'LEXUS',
        'Model': 'RX 350',
        'Prod_year': 2018,
        'Category': 'Jeep',
        'Leather_interior': 'Yes',
        'Fuel_type': 'Hybrid',
        'Engine_volume': 3.5,
        'Mileage': '40000 km',
        'Cylinders': 6.0,
        'Gear_box_type': 'Automatic',
        'Drive_wheels': '4x4',
        'Doors': '04-May',
        'Wheel': 'Left wheel',
        'Color': 'White',
        'Levy': 2100,
        'description': 'Véhicule en excellent état, jamais accidenté, moteur neuf, pneus neufs, entretien complet suivi, garantie constructeur.'
    }
    
    response = requests.post(f"{API_URL}/predict", data=data_positive)
    print_response(response, "Test 2A: Description POSITIVE")
    
    # Test 2B: Description avec défauts mineurs
    print("\n🟡 Test 2B: Description DÉFAUTS MINEURS")
    data_minor = {
        'prediction_type': 'price_adjusted',
        'Manufacturer': 'FORD',
        'Model': 'Kuga',
        'Prod_year': 2016,
        'Category': 'Jeep',
        'Leather_interior': 'No',
        'Fuel_type': 'Diesel',
        'Engine_volume': 2.0,
        'Mileage': '95000 km',
        'Cylinders': 4.0,
        'Gear_box_type': 'Automatic',
        'Drive_wheels': '4x4',
        'Levy': 1800,
        'description': 'Petites rayures sur le pare-choc, léger choc à l\'arrière, quelques traces d\'usure.'
    }
    
    response = requests.post(f"{API_URL}/predict", data=data_minor)
    print_response(response, "Test 2B: Description DÉFAUTS MINEURS")
    
    # Test 2C: Description avec défauts graves
    print("\n🟠 Test 2C: Description DÉFAUTS GRAVES")
    data_serious = {
        'prediction_type': 'price_adjusted',
        'Manufacturer': 'HYUNDAI',
        'Model': 'Tucson',
        'Prod_year': 2015,
        'Category': 'SUV',
        'Fuel_type': 'Petrol',
        'Engine_volume': 2.0,
        'Mileage': '120000 km',
        'Levy': 1500,
        'description': 'Véhicule accidenté, aile cabossée, rouille importante sur les portières, peinture à refaire.'
    }
    
    response = requests.post(f"{API_URL}/predict", data=data_serious)
    print_response(response, "Test 2C: Description DÉFAUTS GRAVES")
    
    # Test 2D: Description CRITIQUE (non roulant)
    print("\n🔴 Test 2D: Description CRITIQUE (NON ROULANT)")
    data_critical = {
        'prediction_type': 'price_adjusted',
        'Manufacturer': 'RENAULT',
        'Model': 'Clio',
        'Prod_year': 2010,
        'Category': 'Hatchback',
        'Fuel_type': 'Diesel',
        'Engine_volume': 1.5,
        'Mileage': '200000 km',
        'Levy': 800,
        'description': 'Véhicule non roulant, moteur HS, boîte cassée, pour pièces uniquement.'
    }
    
    response = requests.post(f"{API_URL}/predict", data=data_critical)
    print_response(response, "Test 2D: Description CRITIQUE")


def test_3_brand_model_recognition():
    """Test 3: Reconnaissance marque/modèle (CNN)"""
    print("\n" + "📸 " * 20)
    print("TEST 3: RECONNAISSANCE MARQUE/MODÈLE (CNN)")
    print("📸 " * 20)
    
    # Vérifier que l'image existe
    if not Path(IMAGE_PATH).exists():
        print(f"\n⚠️  ATTENTION: Image de test non trouvée: {IMAGE_PATH}")
        print("   Créez une image de test ou modifiez IMAGE_PATH dans le script")
        print("   Test ignoré.\n")
        return
    
    with open(IMAGE_PATH, 'rb') as f:
        files = {'image': f}
        data = {'prediction_type': 'brand_model'}
        
        response = requests.post(f"{API_URL}/predict", files=files, data=data)
        print_response(response, "Test 3: Reconnaissance d'image")


def test_4_complete_analysis():
    """Test 4: Analyse complète (tous les modèles)"""
    print("\n" + "🎯 " * 20)
    print("TEST 4: ANALYSE COMPLÈTE (3 MODÈLES)")
    print("🎯 " * 20)
    
    # Test avec image si disponible
    files = None
    if Path(IMAGE_PATH).exists():
        files = {'image': open(IMAGE_PATH, 'rb')}
        print("✅ Image incluse dans le test")
    else:
        print("⚠️  Image non trouvée, test sans reconnaissance visuelle")
    
    data = {
        'prediction_type': 'complete',
        'Manufacturer': 'BMW',
        'Model': 'X5',
        'Prod_year': 2019,
        'Category': 'Jeep',
        'Leather_interior': 'Yes',
        'Fuel_type': 'Diesel',
        'Engine_volume': 3.0,
        'Mileage': '45000 km',
        'Cylinders': 6.0,
        'Gear_box_type': 'Automatic',
        'Drive_wheels': '4x4',
        'Doors': '04-May',
        'Wheel': 'Left wheel',
        'Color': 'Black',
        'Levy': 3500,
        'description': 'Excellent état général, entretien suivi en concession, pneus neufs, quelques micro-rayures.'
    }
    
    response = requests.post(f"{API_URL}/predict", files=files, data=data)
    print_response(response, "Test 4: Analyse complète")
    
    if files:
        files['image'].close()


def test_5_error_handling():
    """Test 5: Gestion des erreurs"""
    print("\n" + "❌ " * 20)
    print("TEST 5: GESTION DES ERREURS")
    print("❌ " * 20)
    
    # Test 5A: Prédiction sans données
    print("\n🔴 Test 5A: Prédiction PRICE sans features")
    data = {'prediction_type': 'price'}
    response = requests.post(f"{API_URL}/predict", data=data)
    print_response(response, "Test 5A: Sans features")
    
    # Test 5B: Ajustement sans description
    print("\n🔴 Test 5B: Prédiction PRICE_ADJUSTED sans description")
    data = {
        'prediction_type': 'price_adjusted',
        'Manufacturer': 'TOYOTA',
        'Model': 'Corolla',
        'Prod_year': 2020
    }
    response = requests.post(f"{API_URL}/predict", data=data)
    print_response(response, "Test 5B: Sans description")
    
    # Test 5C: Reconnaissance sans image
    print("\n🔴 Test 5C: Prédiction BRAND_MODEL sans image")
    data = {'prediction_type': 'brand_model'}
    response = requests.post(f"{API_URL}/predict", data=data)
    print_response(response, "Test 5C: Sans image")


def run_all_tests():
    """Exécute tous les tests"""
    print("\n")
    print("🚗 " * 30)
    print("🚗  TESTS API MULTI-MODÈLES AUTOMOBILE")
    print("🚗 " * 30)
    
    try:
        # Test 0: Health check
        #test_health()
        
        # Test 1: Prédiction de prix
        #test_1_price_prediction()
        
        # Test 2: Ajustement de prix
        #test_2_price_adjustment()
        
        # Test 3: Reconnaissance d'image
        test_3_brand_model_recognition()
        
        # Test 4: Analyse complète
        #test_4_complete_analysis()
        
        # Test 5: Gestion des erreurs
        #test_5_error_handling()
        
        print("\n")
        print("✅ " * 30)
        print("✅  TOUS LES TESTS TERMINÉS")
        print("✅ " * 30)
        print("\n")
        
    except requests.exceptions.ConnectionError:
        print("\n❌ ERREUR: Impossible de se connecter à l'API")
        print(f"   Vérifiez que l'API est lancée sur {API_URL}")
        print("   Lancez l'API avec: python main.py")
    except Exception as e:
        print(f"\n❌ ERREUR INATTENDUE: {e}")


# ============================================================================
# EXEMPLES CURL (pour tests en ligne de commande)
# ============================================================================

CURL_EXAMPLES = """
# ============================================================================
# 📋 EXEMPLES DE REQUÊTES CURL
# ============================================================================

# Test 1: Prédiction de prix
curl -X POST "http://localhost:8000/predict" \\
  -F "prediction_type=price" \\
  -F "Manufacturer=HONDA" \\
  -F "Model=Civic" \\
  -F "Prod_year=2017" \\
  -F "Category=Sedan" \\
  -F "Fuel_type=Petrol" \\
  -F "Engine_volume=2.0" \\
  -F "Mileage=60000 km" \\
  -F "Cylinders=4.0"

# Test 2: Ajustement de prix avec description
curl -X POST "http://localhost:8000/predict" \\
  -F "prediction_type=price_adjusted" \\
  -F "Manufacturer=LEXUS" \\
  -F "Model=RX 350" \\
  -F "Prod_year=2018" \\
  -F "Fuel_type=Hybrid" \\
  -F "Engine_volume=3.5" \\
  -F "Mileage=40000 km" \\
  -F "description=Excellent état, jamais accidenté, pneus neufs"

# Test 3: Reconnaissance d'image
curl -X POST "http://localhost:8000/predict" \\
  -F "prediction_type=brand_model" \\
  -F "image=@test_car.jpg"

# Test 4: Analyse complète
curl -X POST "http://localhost:8000/predict" \\
  -F "prediction_type=complete" \\
  -F "Manufacturer=BMW" \\
  -F "Model=X5" \\
  -F "Prod_year=2019" \\
  -F "Fuel_type=Diesel" \\
  -F "Engine_volume=3.0" \\
  -F "Mileage=45000 km" \\
  -F "description=Bon état général, quelques rayures" \\
  -F "image=@test_car.jpg"

# Health check
curl http://localhost:8000/health

# Status des modèles
curl http://localhost:8000/models/status
"""


def print_curl_examples():
    """Affiche les exemples CURL"""
    print(CURL_EXAMPLES)


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Test de l\'API Multi-Modèles')
    parser.add_argument('--curl', action='store_true', help='Afficher les exemples CURL')
    parser.add_argument('--url', default='http://localhost:8000', help='URL de l\'API')
    parser.add_argument('--image', default='laferrari.jpg', help='Chemin de l\'image de test')
    
    args = parser.parse_args()
    
    API_URL = args.url
    IMAGE_PATH = args.image
    
    if args.curl:
        print_curl_examples()
    else:
        run_all_tests()