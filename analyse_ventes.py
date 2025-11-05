import pandas as pd
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report
from typing import List, Optional

# --- 1. Configuration ---
# Fichiers
INPUT_FILE_PATH = '20210614 Ecommerce sales.xlsb'
CLEANED_OUTPUT_FILE_PATH = 'donnees_nettoyees_ecommerce.xlsx'
OUTPUT_FILE_PATH = 'resultats_analyse_ecommerce.xlsx'

# Noms des colonnes (à modifier si nécessaire)
COL_DESCRIPTION = 'Libellé produit'
COL_NATURE = 'Nature'

# Paramètres pour l'extraction d'attributs
COLORS_TO_EXTRACT = [
    'blanc', 'noir', 'gris', 'rouge', 'bleu', 'vert', 'jaune', 'marron',
    'beige', 'taupe', 'rose', 'orange', 'violet', 'chêne', 'hêtre', 'noyer', 'anthracite'
]

# Liste manuelle des mots à ignorer en français pour assurer la compatibilité
FRENCH_STOP_WORDS = [
    'a', 'ai', 'aie', 'aient', 'aies', 'ait', 'alors', 'as', 'au', 'aucun', 'aura', 'aurai', 'auraient', 'aurais', 'aurait', 'auras', 'aurez', 'auriez', 'aurions', 'aurons', 'auront', 'aussi', 'autre', 'aux', 'avaient', 'avais', 'avait', 'avec', 'avez', 'aviez', 'avions', 'avons', 'ayant', 'ayez', 'ayons', 'bon', 'car', 'ce', 'ceci', 'cela', 'ces', 'cet', 'cette', 'ceux', 'chaque', 'ci', 'comme', 'comment', 'd', 'dans', 'de', 'des', 'du', 'elle', 'elles', 'en', 'encore', 'es', 'est', 'et', 'eu', 'eue', 'eues', 'eurent', 'eus', 'eusse', 'eussent', 'eusses', 'eussiez', 'eussions', 'eut', 'eux', 'fais', 'faisaient', 'faisant', 'fait', 'faites', 'fois', 'font', 'hors', 'ici', 'il', 'ils', 'j', 'je', 'juste', 'l', 'la', 'le', 'les', 'leur', 'leurs', 'lui', 'm', 'ma', 'maintenant', 'mais', 'mes', 'mien', 'mienne', 'miennes', 'miens', 'moi', 'moins', 'mon', 'mot', 'même', 'n', 'ne', 'ni', 'nom', 'nos', 'notre', 'nous', 'on', 'ont', 'ou', 'où', 'par', 'parce', 'pas', 'peut', 'peu', 'plupart', 'pour', 'pourquoi', 'qu', 'quand', 'que', 'quel', 'quelle', 'quelles', 'quels', 'qui', 's', 'sa', 'sans', 'se', 'sera', 'serai', 'seraient', 'serais', 'serait', 'seras', 'serez', 'seriez', 'serions', 'serons', 'seront', 'ses', 'soient', 'sois', 'soit', 'sommes', 'son', 'sont', 'soyons', 'suis', 'sur', 't', 'ta', 'tandis', 'te', 'tel', 'tels', 'tes', 'toi', 'ton', 'tous', 'tout', 'tu', 'un', 'une', 'valeur', 'vos', 'votre', 'vous', 'y', 'à', 'ça', 'étaient', 'étais', 'était', 'étant', 'étiez', 'étions', 'été', 'étée', 'étées', 'étés', 'êtes', 'être'
]

def load_data(file_path: str) -> Optional[pd.DataFrame]:
    """
    Charge les données depuis un fichier .xlsb et effectue les vérifications initiales.

    Args:
        file_path: Chemin vers le fichier Excel (.xlsb).

    Returns:
        Un DataFrame pandas si le chargement réussit, sinon None.
    """
    print("Chargement du fichier Excel...")
    try:
        df = pd.read_excel(file_path, engine='pyxlsb')
        print("Fichier chargé avec succès.")
    except FileNotFoundError:
        print(f"ERREUR : Le fichier '{file_path}' n'a pas été trouvé.")
        print("Veuillez vous assurer que le fichier est dans le même dossier que le script.")
        return None
    except Exception as e:
        print(f"Erreur lors du chargement du fichier : {e}")
        return None

    # Vérification que les colonnes nécessaires existent
    if COL_DESCRIPTION not in df.columns or COL_NATURE not in df.columns:
        print(f"ERREUR : Les colonnes '{COL_DESCRIPTION}' ou '{COL_NATURE}' n'ont pas été trouvées.")
        print(f"Colonnes disponibles : {df.columns.tolist()}")
        return None

    # Nettoyage simple : s'assurer que les descriptions et natures sont des chaînes de caractères
    df[COL_DESCRIPTION] = df[COL_DESCRIPTION].astype(str).fillna('')
    df[COL_NATURE] = df[COL_NATURE].astype(str).fillna('')
    return df

def train_and_predict_categories(df: pd.DataFrame) -> pd.DataFrame:
    """
    Entraîne un modèle de classification et prédit les catégories pour tout le dataset.

    Args:
        df: Le DataFrame contenant les données.

    Returns:
        Le DataFrame mis à jour avec les prédictions et corrections.
    """
    print("\n--- Début de l'algorithme de correction des catégories ---")
    
    # Filtrer les catégories valides pour l'entraînement (ignorer les lignes vides)
    df_train = df[df[COL_NATURE] != ''].copy()
    if df_train.empty:
        print("AVERTISSEMENT : Aucune donnée d'entraînement disponible. L'étape de classification est ignorée.")
        df['categorie_predite'] = ''
        df['nature_corrigee'] = df[COL_NATURE]
        return df

    # Pour la stratification, nous avons besoin d'au moins 2 membres par classe.
    # Comptons les occurrences de chaque catégorie.
    class_counts = df_train[COL_NATURE].value_counts()
    
    # Identifions les catégories qui ont au moins 2 membres.
    valid_classes_for_stratification = class_counts[class_counts >= 2].index.tolist()
    
    # Filtrons les données d'entraînement pour ne garder que ces catégories.
    df_train_stratify = df_train[df_train[COL_NATURE].isin(valid_classes_for_stratification)]

    # Diviser les données en un ensemble d'entraînement et de test pour évaluer le modèle
    # Nous utilisons le dataframe filtré pour la division stratifiée.
    X = df_train_stratify[COL_DESCRIPTION]
    y = df_train_stratify[COL_NATURE]
    
    X_train_text, X_test_text, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y, shuffle=True)

    # Préparation des données pour le modèle
    vectorizer = TfidfVectorizer(stop_words=FRENCH_STOP_WORDS, max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train_text)
    X_test_vec = vectorizer.transform(X_test_text)

    # Entraînement du modèle
    model = LinearSVC(random_state=42, dual=False, max_iter=1000)
    print("Entraînement du modèle de classification...")
    model.fit(vectorizer.transform(df_train[COL_DESCRIPTION]), df_train[COL_NATURE]) # Entraînement sur toutes les données valides

    # Évaluation du modèle sur l'ensemble de test
    print("\n--- Rapport de performance du modèle de classification ---")
    y_pred = model.predict(X_test_vec)
    print(classification_report(y_test, y_pred))
    
    # Prédiction sur l'ensemble des données
    print("Prédiction des catégories pour l'ensemble du dataset...")
    X_all = vectorizer.transform(df[COL_DESCRIPTION])
    predicted_categories = model.predict(X_all)

    # --- Règle de "Bon Sens" pour corriger les erreurs évidentes de l'IA ---
    # Si le nom de la catégorie d'origine est dans la description, on annule la prédiction de l'IA si elle est différente.
    # Cela évite que "Commode [...]" soit classé en "Bibliotheque".
    def apply_sanity_check(row):
        original_nature = str(row[COL_NATURE]).lower()
        description = str(row[COL_DESCRIPTION]).lower()
        predicted_nature = str(row['predicted_category_temp'])

        # Si la catégorie d'origine a un nom (n'est pas vide) ET que ce nom est dans la description
        if original_nature and original_nature in description:
            return row[COL_NATURE] # On force le retour à la catégorie d'origine
        return predicted_nature # Sinon, on fait confiance à la prédiction

    df['predicted_category_temp'] = predicted_categories
    predicted_categories = df.apply(apply_sanity_check, axis=1)
    df['categorie_predite'] = predicted_categories
    df['correction_necessaire'] = df[COL_NATURE] != df['categorie_predite']
    
    # Utilisation de np.where pour une meilleure performance que .apply()
    df['nature_corrigee'] = np.where(
        df['correction_necessaire'], 
        df['categorie_predite'], 
        df[COL_NATURE]
    )
    
    nb_corrections = df['correction_necessaire'].sum()
    print(f"Nombre de lignes potentiellement mal catégorisées identifiées : {nb_corrections}")
    return df

def extract_attributes(df: pd.DataFrame, colors: List[str]) -> pd.DataFrame:
    """
    Extrait les dimensions et les couleurs des descriptions de produits.

    Args:
        df: Le DataFrame contenant les données.
        colors: Une liste de couleurs à rechercher.

    Returns:
        Le DataFrame mis à jour avec les attributs extraits.
    """
    print("\n--- Début de l'algorithme d'extraction d'attributs ---")

    def _extract_dimensions(description: str) -> Optional[str]:
        match = re.search(r'(\d+\s*[x*]\s*\d+)', description, re.IGNORECASE)
        return match.group(1).replace(' ', '').lower() if match else None

    def _extract_color(description: str) -> Optional[str]:
        regex_colors = r'\b(' + '|'.join(colors) + r')\b'
        match = re.search(regex_colors, description, re.IGNORECASE)
        return match.group(1).lower() if match else None

    print("Extraction des dimensions et des couleurs...")
    df['dimension_extraite'] = df[COL_DESCRIPTION].apply(_extract_dimensions)
    df['couleur_extraite'] = df[COL_DESCRIPTION].apply(_extract_color)
    print("Extraction terminée.")
    return df

def save_results(df: pd.DataFrame, output_path: str):
    """
    Sauvegarde le DataFrame final dans un fichier Excel.

    Args:
        df: Le DataFrame final à sauvegarder.
        output_path: Chemin du fichier de sortie.
    """
    print(f"\nSauvegarde des résultats dans le fichier '{output_path}'...")
    try:
        df.to_excel(output_path, index=False, engine='openpyxl')
        print("Analyse terminée et fichier de résultats créé avec succès !")
    except Exception as e:
        print(f"ERREUR lors de la sauvegarde du fichier : {e}")

def save_cleaned_data(df: pd.DataFrame, output_path: str):
    """
    Crée et sauvegarde un DataFrame nettoyé.

    Le DataFrame nettoyé remplace la colonne 'Nature' par les valeurs corrigées
    et supprime les colonnes d'analyse intermédiaires.

    Args:
        df: Le DataFrame contenant toutes les données et analyses.
        output_path: Chemin du fichier de sortie pour les données nettoyées.
    """
    print(f"\nCréation et sauvegarde du fichier de données nettoyées dans '{output_path}'...")
    try:
        df_cleaned = df.copy()
        # Remplacer la colonne Nature originale par la version corrigée
        df_cleaned[COL_NATURE] = df_cleaned['nature_corrigee']
        # Supprimer les colonnes de travail/analyse
        cols_to_drop = ['predicted_category_temp', 'categorie_predite', 'correction_necessaire', 'nature_corrigee']
        df_cleaned = df_cleaned.drop(columns=[col for col in cols_to_drop if col in df_cleaned.columns])
        df_cleaned.to_excel(output_path, index=False, engine='openpyxl')
        print("Fichier de données nettoyées créé avec succès !")
    except Exception as e:
        print(f"ERREUR lors de la sauvegarde du fichier de données nettoyées : {e}")

def main():
    """
    Fonction principale orchestrant l'ensemble du processus d'analyse.
    """
    # 1. Charger les données
    df = load_data(INPUT_FILE_PATH)
    if df is None:
        return # Arrête l'exécution si les données ne peuvent pas être chargées

    # 2. Corriger les catégories
    df = train_and_predict_categories(df)

    # 3. Extraire les attributs
    df = extract_attributes(df, COLORS_TO_EXTRACT)

    # 4. Sauvegarder les résultats d'analyse détaillés
    save_results(df, OUTPUT_FILE_PATH)

    # 5. Sauvegarder le fichier de données nettoyées
    save_cleaned_data(df, CLEANED_OUTPUT_FILE_PATH)


if __name__ == '__main__':
    main()
