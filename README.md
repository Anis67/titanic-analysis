# 🚢 Projet d'Analyse des Données du Titanic

## 📋 Description

Projet d'analyse de données réalisé dans le cadre du TP "Prise en main VS Code et Git pour la Data Science". Ce projet explore le célèbre dataset du Titanic pour analyser les facteurs de survie des passagers.

## 🎯 Objectifs

- Analyser les caractéristiques démographiques des passagers
- Identifier les facteurs influençant la survie
- Créer des visualisations pertinentes
- Pratiquer Git et VS Code pour la data science

## 📊 Dataset

Le dataset contient des informations sur les passagers du Titanic :
- **PassengerId** : Identifiant unique
- **Survived** : Survie (0 = Non, 1 = Oui)
- **Pclass** : Classe du billet (1, 2, 3)
- **Name** : Nom du passager
- **Sex** : Sexe
- **Age** : Âge
- **SibSp** : Nombre de frères/sœurs/conjoints à bord
- **Parch** : Nombre de parents/enfants à bord
- **Ticket** : Numéro de billet
- **Fare** : Tarif
- **Cabin** : Numéro de cabine
- **Embarked** : Port d'embarquement (C = Cherbourg, Q = Queenstown, S = Southampton)

## 🛠️ Installation

### Prérequis
- Python 3.8+
- Git

### Étapes d'installation

1. **Cloner le repository**
```bash
git clone https://github.com/VOTRE_USERNAME/data-analysis-tp.git
cd data-analysis-tp
```

2. **Créer l'environnement virtuel**
```bash
python -m venv venv
```

3. **Activer l'environnement**
```bash
# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

4. **Installer les dépendances**
```bash
pip install -r requirements.txt
```

5. **Ajouter le fichier de données**
- Placer le fichier `titanic.csv` dans le dossier `data/raw/`

## 🚀 Utilisation

Lancer l'analyse complète :
```bash
python src/data_analysis.py
```

Le script va :
1. Charger et nettoyer les données
2. Afficher les statistiques descriptives
3. Générer les visualisations dans `titanic_analysis_results.png`

## 📁 Structure du projet

```
data-analysis-tp/
├── data/
│   └── raw/
│       ├── .gitkeep
│       └── titanic.csv        # À ajouter manuellement
├── notebooks/                  # Notebooks Jupyter pour exploration
├── src/
│   └── data_analysis.py       # Script principal d'analyse
├── .gitignore
├── README.md
└── requirements.txt
```

## 📈 Analyses réalisées

### Statistiques descriptives
- Distribution des variables numériques
- Répartition par sexe, classe, port d'embarquement
- Taux de survie global et par catégories

### Visualisations
1. Distribution de l'âge des passagers
2. Nombre de survivants vs non survivants
3. Taux de survie selon le sexe
4. Taux de survie selon la classe
5. Taux de survie selon le port d'embarquement
6. Matrice de corrélation
7. Distribution des tarifs selon la classe
8. Taux de survie par groupe d'âge
9. Répartition hommes/femmes

## 🔍 Résultats clés

Les analyses révèlent que :
- Le taux de survie varie significativement selon le sexe
- La classe du billet influence fortement les chances de survie
- L'âge joue un rôle dans la probabilité de survie
- Les femmes et les enfants ont eu la priorité lors de l'évacuation

## 🛠️ Technologies utilisées

- **Python 3.8+**
- **pandas** : Manipulation de données
- **numpy** : Calculs numériques
- **matplotlib** : Visualisations
- **seaborn** : Visualisations statistiques avancées
- **Git** : Gestion de version
- **VS Code** : Environnement de développement

## 📝 Conventions Git

Ce projet suit les conventions de commit suivantes :
- `feat:` Nouvelle fonctionnalité
- `fix:` Correction de bug
- `docs:` Documentation
- `style:` Formatage du code
- `refactor:` Refactorisation
- `test:` Ajout de tests

## 👤 Auteur

Projet réalisé dans le cadre du TP Data Science.

## 📄 Licence

Ce projet est à but éducatif.

## 🔜 Prochaines étapes

- [ ] Ajouter des tests unitaires
- [ ] Créer un notebook Jupyter interactif
- [ ] Implémenter un modèle de prédiction de survie
- [ ] Ajouter une analyse plus approfondie des cabines
- [ ] Créer un dashboard interactif
