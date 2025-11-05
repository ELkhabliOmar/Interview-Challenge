# Projet d'Analyse de Données E-commerce

Ce projet a été réalisé dans le cadre d'un challenge technique pour un entretien. Il met en œuvre un script Python pour nettoyer, enrichir et analyser des données de ventes.

Ce projet contient un script Python pour analyser un fichier de ventes d'un site d'e-commerce spécialisé dans l'ameublement.

## Objectifs du script

1.  **Correction des Catégories** : Un algorithme d'apprentissage automatique (Machine Learning) identifie les produits dont la catégorie (`nature`) semble incorrecte par rapport à leur description et propose une correction.
2.  **Extraction d'Attributs** : Un algorithme basé sur des expressions régulières parcourt la description des produits pour en extraire la **dimension** (ex: "140x190") et la **couleur**.

## Comment utiliser

### 1. Prérequis

- Avoir Python 3.6 ou une version plus récente installé.
- Placer votre fichier de données `20210614 Ecommerce sales.xlsb` dans le même dossier que ces fichiers.

### 2. Installation

Ouvrez un terminal (ou une invite de commandes) dans le dossier du projet et exécutez la commande suivante pour installer toutes les bibliothèques nécessaires.

L'utilisation de `py -m pip` (ou `python3 -m pip` sur macOS/Linux) est recommandée pour éviter les problèmes de PATH.

```bash
py -m pip install -r requirements.txt
```

### 3. Exécution du script

Pour lancer l'analyse complète, exécutez la commande suivante dans votre terminal :

```bash
py analyse_ventes.py
```

### 4. Sorties (Outputs)

Le script génère deux fichiers Excel :

1.  `resultats_analyse_ecommerce.xlsx` : Un rapport d'analyse détaillé contenant les colonnes originales, les catégories prédites par l'IA, les attributs extraits et des indicateurs sur les corrections apportées.
2.  `donnees_nettoyees_ecommerce.xlsx` : Un fichier de données nettoyées, prêt à l'emploi. Il a la même structure que le fichier d'entrée, mais avec la colonne `Nature` directement corrigée et les nouvelles colonnes `dimension_extraite` et `couleur_extraite`.

### 5. Tests

Pour vérifier que le code fonctionne correctement, vous pouvez lancer la suite de tests avec `pytest` :

```bash
py -m pytest
```

## Architecture

### 1. Architecture Générale (Vue d'ensemble)

![Architecture Overview](architecture/interview_challenge_nricher_omar_el-khabli-architecture_overview.drawio.png)

Ce diagramme illustre le flux de données global et les principaux composants du script.

1.  **Données d'Entrée (Input Data)** : Le processus commence avec le fichier `20210614 Ecommerce sales.xlsb`, qui sert de source de données unique.
2.  **Script Python (`analyse_ventes.py`)** : C'est le cœur du projet. Il orchestre l'ensemble du processus en exécutant cinq fonctions principales en séquence :
    *   `load_data()`: Lit le fichier Excel d'entrée dans un DataFrame Pandas.
    *   `train_and_predict_categories()`: Applique un modèle de machine learning pour corriger les catégories de produits.
    *   `extract_attributes()`: Utilise des expressions régulières pour trouver les dimensions et les couleurs des produits.
    *   `save_results()`: Sauvegarde l'analyse détaillée, incluant toutes les colonnes intermédiaires (comme `categorie_predite`), dans le premier fichier de sortie.
    *   `save_cleaned_data()`: Crée une version propre des données avec les corrections appliquées et la sauvegarde dans le second fichier de sortie.
3.  **Sorties (Outputs)** : Le script produit deux fichiers Excel distincts :
    *   `resultats_analyse_ecommerce.xlsx` : Un fichier détaillé pour l'analyse et la traçabilité, montrant à la fois les données originales et corrigées.
    *   `donnees_nettoyees_ecommerce.xlsx` : Un fichier propre et prêt à l'emploi où la colonne `Nature` est directement mise à jour et les colonnes d'analyse intermédiaires sont supprimées.

### 2. Workflow : Correction des Catégories

![Workflow de Correction des Catégories](architecture/interview_challenge_nricher_omar_el-khabli-workflow_category_correction.drawio.png)

Ce diagramme détaille l'algorithme de machine learning utilisé pour identifier et corriger les catégories de produits.

1.  **Entrée (Input)** : La fonction reçoit le DataFrame principal.
2.  **Filtrage des données** : Elle filtre d'abord les données pour créer un jeu d'entraînement, en utilisant uniquement les lignes où la colonne `Nature` (catégorie) n'est pas vide.
3.  **Division Entraînement/Test** : Les données filtrées sont divisées en jeux d'entraînement et de test. Cela se fait de manière stratifiée pour garantir que la proportion de chaque catégorie est la même dans les deux jeux, ce qui est crucial pour une évaluation équilibrée du modèle.
4.  **Vectorisation** : Les descriptions de produits (données textuelles) sont converties en vecteurs numériques à l'aide de `TfidfVectorizer`. Cette technique accorde plus de poids aux mots importants pour une description spécifique, plutôt qu'aux mots qui apparaissent fréquemment dans toutes les descriptions (comme "de", "la", "et").
5.  **Entraînement du modèle** : Un modèle `LinearSVC` (Classification Linéaire à Vaste Marge) est entraîné sur les données textuelles vectorisées pour apprendre la relation entre les mots de la description d'un produit et sa catégorie.
    *   **Justification du choix de `LinearSVC`** : Cet algorithme a été choisi pour son excellente performance et sa rapidité sur les tâches de classification de texte. Il est particulièrement efficace avec des données de grande dimension (beaucoup de mots uniques) et "sparse" (chaque description ne contient qu'un petit sous-ensemble de tous les mots possibles), ce qui est typique des données textuelles après une vectorisation TF-IDF.
6.  **Prédiction** : Le modèle entraîné est ensuite utilisé pour prédire la catégorie de **chaque ligne** du jeu de données original.
7.  **Règle de "Bon Sens" (Sanity Check)** : Une règle métier critique est appliquée. Pour chaque ligne, le script vérifie si le nom de la catégorie d'origine (par exemple, "Commode") est mentionné dans la description du produit.
    *   **Oui** : Si le nom est présent, la catégorie d'origine est conservée. Cela empêche le modèle de faire des erreurs évidentes, comme reclasser une "Table basse" en autre chose.
    *   **Non** : Si le nom n'est pas présent, la catégorie prédite par le modèle est conservée.
8.  **Sortie (Output)** : La fonction retourne le DataFrame mis à jour, contenant désormais de nouvelles colonnes pour la catégorie prédite (`categorie_predite`) et la catégorie finale corrigée (`nature_corrigee`).

### 3. Workflow : Extraction d'Attributs

![Workflow d'Extraction des attributs](architecture/interview_challenge_nricher_omar_el-khabli-workflow_attribute_extraction.drawio.png)

Ce diagramme montre le processus plus simple, basé sur des règles, pour extraire les dimensions et les couleurs.

1.  **Entrée (Input)** : La fonction reçoit le DataFrame et une liste prédéfinie de couleurs à rechercher.
2.  **Extraction des dimensions** : Pour chaque ligne, elle applique une expression régulière (`(\d+\s*[x*]\s*\d+)`) à la colonne `Libellé produit` pour trouver des motifs comme "140x190" ou "120 * 80". Si une correspondance est trouvée, elle est stockée dans la colonne `dimension_extraite`.
3.  **Extraction de la couleur** : Elle applique ensuite une seconde expression régulière construite à partir de la liste de couleurs (par exemple, `\b(blanc|noir|gris|...)\b`) à la même colonne `Libellé produit`. Le `\b` garantit qu'elle ne correspond qu'à des mots entiers (par exemple, elle trouvera "noir" mais pas "noirci"). Si une couleur est trouvée, elle est stockée dans la colonne `couleur_extraite`.
4.  **Sortie (Output)** : La fonction retourne le DataFrame mis à jour avec les deux nouvelles colonnes d'attributs.
