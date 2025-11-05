import pytest
import pandas as pd
import os
from analyse_ventes import extract_attributes, train_and_predict_categories, save_cleaned_data

# --- Fixtures pour les données de test ---

@pytest.fixture
def extraction_sample_df():
    """Jeu de données de test pour l'extraction d'attributs."""
    data = {
        'Libellé produit': [
            "Matelas mousse 140x190 cm",                               # Cas standard dimension
            "Table basse en chêne massif",                            # Pas de dimension, couleur bois
            "Canapé d'angle convertible GRIS",                        # Couleur en majuscules
            "Chaise de bureau ergonomique noire",                     # Couleur standard
            "Bibliothèque 120 * 80 cm",                               # Dimension avec '*' et espaces
            "Tapis 200x300cm sans couleur",                           # Dimension collée
            "Produit sans attributs pertinents",                      # Cas négatif
            "Housse de couette BLEUE 220x240",                        # Couleur et dimension
            "Table 100X100",                                          # Dimension en majuscules
        ]
    }
    return pd.DataFrame(data)

@pytest.fixture
def category_sample_df():
    """Jeu de données de test pour la prédiction de catégorie."""
    data = {
        'Libellé produit': [
            "Magnifique Canapé en tissu beige",      # L'IA devrait prédire 'Canapé'
            "Table basse en bois de chêne",          # L'IA devrait prédire 'Table'
            "Commode en bois avec 3 tiroirs",        # 'Commode' est dans le nom, la règle doit conserver l'original
            "Produit sans catégorie",                # Catégorie originale vide
            "Fauteuil relax en cuir noir",           # L'IA pourrait se tromper, mais la règle ne s'applique pas
            "Ensemble de 4 chaises de salle à manger", # L'IA devrait prédire 'Chaise'
        ],
        'Nature': [
            "Bibliotheque",                          # Catégorie manifestement fausse
            "Chaise",                                # Catégorie manifestement fausse
            "Commode",                               # Catégorie correcte, utilisée pour tester la règle de "bon sens"
            "",                                      # Catégorie vide
            "Fauteuil",                              # Catégorie correcte
            "Chaise",                                # Catégorie correcte
        ]
    }
    return pd.DataFrame(data)

# --- Tests pour l'extraction d'attributs ---

def test_attribute_extraction(extraction_sample_df):
    """
    Teste la fonction extract_attributes sur un jeu de données d'exemples.
    """
    colors = ['blanc', 'noir', 'gris', 'bleu', 'chêne']
    result_df = extract_attributes(extraction_sample_df.copy(), colors)

    # Résultats attendus
    expected_dimensions = {
        0: '140x190',
        4: '120*80',
        5: '200x300',
        7: '220x240',
        8: '100x100'
    }
    expected_colors = {
        1: 'chêne',
        2: 'gris',
        3: 'noir',
        7: 'bleu'
    }

    # Vérification des dimensions
    for index, dim in expected_dimensions.items():
        assert result_df.loc[index, 'dimension_extraite'] == dim

    # Vérification des couleurs
    for index, color in expected_colors.items():
        assert result_df.loc[index, 'couleur_extraite'] == color

    # Vérifier qu'un cas sans attribut est bien vide (NaN)
    assert pd.isna(result_df.loc[6, 'dimension_extraite'])
    assert pd.isna(result_df.loc[6, 'couleur_extraite'])

# --- Tests pour la correction des catégories ---

def test_category_prediction_and_correction(category_sample_df):
    """
    Teste la fonction train_and_predict_categories, en particulier la logique de correction.
    """
    df = category_sample_df
    result_df = train_and_predict_categories(df.copy())

    # Vérifier que les colonnes nécessaires ont été ajoutées
    expected_cols = ['categorie_predite', 'correction_necessaire', 'nature_corrigee']
    for col in expected_cols:
        assert col in result_df.columns

    # 1. Test de la règle de "bon sens" : 'Commode' est dans le libellé
    commode_row = result_df[result_df['Libellé produit'].str.contains("Commode")]
    assert commode_row['Nature'].iloc[0] == "Commode"
    # La nature corrigée doit être identique à l'originale, car la règle s'applique
    assert commode_row['nature_corrigee'].iloc[0] == "Commode"
    # Aucune correction ne devrait être nécessaire
    assert not commode_row['correction_necessaire'].iloc[0]

    # 2. Test d'une correction par l'IA : 'Canapé'
    canape_row = result_df[result_df['Libellé produit'].str.contains("Canapé")]
    assert canape_row['Nature'].iloc[0] == "Bibliotheque" # L'original était faux
    # La nature corrigée doit être la prédiction de l'IA (qui est 'Canapé' car c'est la catégorie la plus plausible dans les données d'entraînement)
    assert canape_row['nature_corrigee'].iloc[0] == "Canapé"
    # Une correction était donc nécessaire
    assert canape_row['correction_necessaire'].iloc[0]

    # 3. Test d'une ligne où la catégorie originale est vide
    empty_nature_row = result_df[result_df['Nature'] == ""]
    # La nature corrigée doit être la prédiction de l'IA
    assert empty_nature_row['nature_corrigee'].iloc[0] == empty_nature_row['categorie_predite'].iloc[0]
    # La correction est nécessaire si la prédiction n'est pas vide
    assert empty_nature_row['correction_necessaire'].iloc[0] == (empty_nature_row['categorie_predite'].iloc[0] != "")

# --- Test pour la sauvegarde des données nettoyées ---

def test_save_cleaned_data(tmp_path):
    """
    Teste la fonction save_cleaned_data pour s'assurer que le fichier de sortie
    est correct.
    """
    # Créer un DataFrame de test avec toutes les colonnes d'analyse
    data = {
        'Libellé produit': ['Canapé A'],
        'Nature': ['Bibliotheque'],
        'predicted_category_temp': ['Canapé'],
        'categorie_predite': ['Canapé'],
        'correction_necessaire': [True],
        'nature_corrigee': ['Canapé'],
        'dimension_extraite': ['200x90'],
        'couleur_extraite': ['gris']
    }
    df = pd.DataFrame(data)
    
    output_file = tmp_path / "cleaned_data.xlsx"
    save_cleaned_data(df, str(output_file))

    # Vérifier que le fichier a été créé
    assert os.path.exists(output_file)

    # Lire le fichier et vérifier son contenu
    df_cleaned = pd.read_excel(output_file)
    
    # La colonne 'Nature' doit être mise à jour
    assert df_cleaned['Nature'].iloc[0] == 'Canapé'
    
    # Les colonnes d'analyse doivent être supprimées
    assert 'nature_corrigee' not in df_cleaned.columns
    assert 'categorie_predite' not in df_cleaned.columns
