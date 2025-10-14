"""
Module d'analyse de données - Titanic Dataset
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def load_and_clean_data(filepath="C:\\Users\\mugiw\\Desktop\\data_analysis_tp\\data\\raw\\titanic(4).csv"):
    """Charge et nettoie les données du Titanic"""
    # Fixer la seed pour la reproductibilité
    np.random.seed(42)
    
    df = pd.read_csv(filepath)
    
    # Nettoyage des données
    df.drop_duplicates(subset="PassengerId", inplace=True)
    df['Age'].fillna(df["Age"].mean(), inplace=True)
    df['Cabin'].fillna('Unknown', inplace=True)
    df.dropna(subset=['Embarked'], inplace=True)
    
    # Création de groupes d'âge
    df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 30, 50, 80],
                            labels=['Enfant', 'Adolescent', 'Jeune adulte', 'Adulte', 'Senior'])
    
    return df


def analyze_data(df):
    """Analyse descriptive des données"""
    print("=" * 50)
    print("ANALYSE DESCRIPTIVE DU TITANIC")
    print("=" * 50)
    
    # 1️⃣ Statistiques descriptives des variables numériques
    print("\n📊 Statistiques descriptives :")
    print(df.describe())
    
    # 2️⃣ Répartition des passagers selon le sexe
    print("\n👥 Répartition par sexe :")
    print(df['Sex'].value_counts(normalize=True) * 100)
    
    # 3️⃣ Répartition selon la classe (Pclass)
    print("\n🎫 Répartition par classe :")
    print(df['Pclass'].value_counts(normalize=True) * 100)
    
    # 4️⃣ Répartition selon le port d'embarquement (Embarked)
    print("\n⚓ Répartition par port d'embarquement :")
    print(df['Embarked'].value_counts(normalize=True) * 100)
    
    # 5️⃣ Taux de survie global
    taux_survie_global = df['Survived'].mean() * 100
    print(f"\n💚 Taux de survie global : {taux_survie_global:.2f}%")
    
    # 6️⃣ Taux de survie en fonction du sexe
    print("\n💚 Taux de survie par sexe :")
    print(df.groupby('Sex')['Survived'].mean() * 100)
    
    # 7️⃣ Taux de survie en fonction de la classe
    print("\n💚 Taux de survie par classe :")
    print(df.groupby('Pclass')['Survived'].mean() * 100)
    
    # 8️⃣ Taux de survie moyen selon tranches d'âge
    print("\n💚 Taux de survie par groupe d'âge :")
    print(df.groupby('AgeGroup')['Survived'].mean() * 100)
    
    return df


def advanced_analysis(df):
    """Analyse avancée avec corrélations et insights"""
    print("\n" + "=" * 50)
    print("ANALYSE AVANCÉE")
    print("=" * 50)
    
    # Matrice de corrélation
    print("\n📊 Matrice de corrélation :")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    correlation = df[numeric_cols].corr()
    print(correlation)
    
    # Visualisation de la matrice de corrélation
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0, 
                fmt='.2f', square=True, linewidths=1)
    plt.title('Matrice de corrélation des variables numériques', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
    print("\n✅ Matrice de corrélation sauvegardée dans 'correlation_matrix.png'")
    plt.show()
    
    # Analyse croisée : Survie selon Sexe ET Classe
    print("\n🔍 Analyse croisée : Taux de survie par Sexe et Classe :")
    cross_analysis = df.groupby(['Sex', 'Pclass'])['Survived'].mean() * 100
    print(cross_analysis)
    
    # Visualisation de l'analyse croisée
    plt.figure(figsize=(10, 6))
    cross_df = df.groupby(['Pclass', 'Sex'])['Survived'].mean().unstack()
    cross_df.plot(kind='bar', color=['lightcoral', 'skyblue'])
    plt.title('Taux de survie par Classe et Sexe', fontsize=14, fontweight='bold')
    plt.xlabel('Classe')
    plt.ylabel('Taux de survie')
    plt.legend(title='Sexe')
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig('survival_by_class_sex.png', dpi=300, bbox_inches='tight')
    print("✅ Graphique sauvegardé dans 'survival_by_class_sex.png'")
    plt.show()
    
    return df


def export_to_csv(df, output_dir='results'):
    """Exporte les statistiques de survie en CSV"""
    import os
    
    # Créer le dossier results s'il n'existe pas
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"✅ Dossier '{output_dir}/' créé")
    
    # Statistiques de survie par catégorie
    stats = []
    
    # Par sexe
    sex_stats = df.groupby('Sex')['Survived'].agg(['mean', 'count']).reset_index()
    sex_stats['Category'] = 'Sex'
    sex_stats.columns = ['Value', 'Survival_Rate', 'Count', 'Category']
    stats.append(sex_stats[['Category', 'Value', 'Survival_Rate', 'Count']])
    
    # Par classe
    class_stats = df.groupby('Pclass')['Survived'].agg(['mean', 'count']).reset_index()
    class_stats['Category'] = 'Class'
    class_stats['Pclass'] = class_stats['Pclass'].astype(str)
    class_stats.columns = ['Value', 'Survival_Rate', 'Count', 'Category']
    stats.append(class_stats[['Category', 'Value', 'Survival_Rate', 'Count']])
    
    # Par port d'embarquement
    embarked_stats = df.groupby('Embarked')['Survived'].agg(['mean', 'count']).reset_index()
    embarked_stats['Category'] = 'Embarked'
    embarked_stats.columns = ['Value', 'Survival_Rate', 'Count', 'Category']
    stats.append(embarked_stats[['Category', 'Value', 'Survival_Rate', 'Count']])
    
    # Par groupe d'âge
    age_stats = df.groupby('AgeGroup')['Survived'].agg(['mean', 'count']).reset_index()
    age_stats['Category'] = 'AgeGroup'
    age_stats['AgeGroup'] = age_stats['AgeGroup'].astype(str)
    age_stats.columns = ['Value', 'Survival_Rate', 'Count', 'Category']
    stats.append(age_stats[['Category', 'Value', 'Survival_Rate', 'Count']])
    
    # Combiner toutes les statistiques
    final_stats = pd.concat(stats, ignore_index=True)
    
    # Sauvegarder en CSV
    output_file = f'{output_dir}/survival_stats.csv'
    final_stats.to_csv(output_file, index=False)
    
    print(f"\n✅ Statistiques exportées dans '{output_file}'")
    print(f"📊 {len(final_stats)} lignes exportées")
    
    return final_stats


def visualize_data(df):
    """Crée des visualisations des données"""
    # Style des graphiques
    sns.set(style="whitegrid")
    
    # Créer une figure avec plusieurs subplots
    fig = plt.figure(figsize=(16, 12))
    
    # 1️⃣ Histogramme de l'âge des passagers
    plt.subplot(3, 3, 1)
    sns.histplot(data=df, x='Age', bins=20, kde=True, color='steelblue')
    plt.title("Distribution de l'âge des passagers")
    plt.xlabel("Âge")
    plt.ylabel("Nombre de passagers")
    
    # 2️⃣ Countplot du nombre de survivants vs non survivants
    plt.subplot(3, 3, 2)
    sns.countplot(data=df, x='Survived', palette='pastel')
    plt.title("Nombre de survivants vs non survivants")
    plt.xlabel("Survived (0 = Non, 1 = Oui)")
    plt.ylabel("Nombre de passagers")
    
    # 3️⃣ Comparaison du taux de survie selon le sexe
    plt.subplot(3, 3, 3)
    sns.barplot(data=df, x='Sex', y='Survived', palette='muted')
    plt.title("Taux de survie selon le sexe")
    plt.xlabel("Sexe")
    plt.ylabel("Taux de survie")
    
    # 4️⃣ Comparaison du taux de survie selon la classe
    plt.subplot(3, 3, 4)
    sns.barplot(data=df, x='Pclass', y='Survived', palette='cool')
    plt.title("Taux de survie selon la classe")
    plt.xlabel("Classe (Pclass)")
    plt.ylabel("Taux de survie")
    
    # 5️⃣ Comparaison du taux de survie selon le port d'embarquement
    plt.subplot(3, 3, 5)
    sns.barplot(data=df, x='Embarked', y='Survived', palette='Set2')
    plt.title("Taux de survie selon le port d'embarquement")
    plt.xlabel("Port d'embarquement")
    plt.ylabel("Taux de survie")
    
    # 6️⃣ Heatmap de corrélation entre les variables numériques
    plt.subplot(3, 3, 6)
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Matrice de corrélation")
    
    # 7️⃣ Distribution des tarifs selon la classe
    plt.subplot(3, 3, 7)
    sns.boxplot(data=df, x='Pclass', y='Fare', palette='pastel')
    plt.title("Distribution des tarifs selon la classe")
    plt.xlabel("Classe")
    plt.ylabel("Tarif")
    
    # 8️⃣ Taux de survie par groupe d'âge
    plt.subplot(3, 3, 8)
    df.groupby('AgeGroup')['Survived'].mean().plot(kind='bar', color='teal')
    plt.title("Taux de survie par groupe d'âge")
    plt.xlabel("Groupe d'âge")
    plt.ylabel("Taux de survie")
    plt.xticks(rotation=45)
    
    # 9️⃣ Distribution de la répartition hommes/femmes
    plt.subplot(3, 3, 9)
    df['Sex'].value_counts().plot(kind='pie', autopct='%1.1f%%', colors=['lightblue', 'pink'])
    plt.title("Répartition Hommes/Femmes")
    plt.ylabel("")
    
    plt.tight_layout()
    plt.savefig('titanic_analysis_results.png', dpi=300, bbox_inches='tight')
    print("\n✅ Graphiques sauvegardés dans 'titanic_analysis_results.png'")
    plt.show()


if __name__ == "__main__":
    print("🚢 *** PROJET TITANIC - ANALYSE DES DONNÉES *** 🚢\n")
    
    # Charger et nettoyer les données
    print("📥 Chargement et nettoyage des données...")
    df = load_and_clean_data()
    print(f"✅ {len(df)} lignes chargées\n")
    
    # Analyse des données
    print("🔍 Analyse des données...")
    df = analyze_data(df)
    
    # Création des visualisations
    print("\n📊 Création des visualisations...")
    visualize_data(df)
    
    # Analyse avancée
    print("\n🔬 Analyse avancée...")
    df = advanced_analysis(df)
    
    # Export des résultats en CSV
    print("\n💾 Export des statistiques...")
    export_to_csv(df)
    
    print("\n✅ Analyse terminée !")