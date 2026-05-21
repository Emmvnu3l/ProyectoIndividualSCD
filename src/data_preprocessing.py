import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.preprocessing import StandardScaler


def plot_categorical_distribution(df, column, title, palette="muted"):
    plt.figure(figsize=(10, 6))
    ax = sns.countplot(x=column, data=df, palette=palette, order=df[column].value_counts().index, legend=False)
    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel(column, fontsize=12)
    plt.ylabel('Número de Pasajeros', fontsize=12)
    for p in ax.patches:
        ax.annotate(f'{p.get_height()}', (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', xytext=(0, 9), textcoords='offset points',
                    fontweight='bold')
    plt.show()

def plot_numerical_distribution(df, column, title, bins=30, color='dodgerblue'):
    """
    Genera un histograma para la distribución de una variable numérica.

    Args:
        df (pd.DataFrame): El DataFrame.
        column (str): El nombre de la columna a visualizar.
        title (str): El título del gráfico.
        bins (int, optional): El número de bins del histograma. Defaults to 30.
        color (str, optional): El color del histograma. Defaults to 'dodgerblue'.
    """
    plt.figure(figsize=(12, 6))
    sns.histplot(data=df, x=column, kde=True, bins=bins, color=color)
    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel(column, fontsize=12)
    plt.ylabel('Frecuencia', fontsize=12)
    plt.show()

def plot_survival_by_category(df, column, hue_column, title, palette=None):
    if palette is None:
        palette = ['#e74c3c', '#2ecc71']
    plt.figure(figsize=(10, 6))
    sns.countplot(x=column, hue=hue_column, data=df, palette=palette)
    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel(column, fontsize=12)
    plt.ylabel('Número de Pasajeros')
    plt.legend(title='Supervivencia', labels=['No Sobrevivió', 'Sobrevivió'])
    plt.show()

def summarize_nulls(df):
    """
    Imprime un resumen de los valores nulos en el DataFrame.

    Args:
        df (pd.DataFrame): El DataFrame a analizar.
    """
    print("--- Conteo de Valores Nulos por Columna ---")
    null_counts = df.isnull().sum()
    if null_counts.sum() > 0:
        print(null_counts[null_counts > 0])
    else:
        print("No se encontraron valores nulos en el dataset.")


def translate_columns(df, translation_map):
    return df.rename(columns=translation_map)


# 2.- Limpieza y preprocesamiento de datos

def imputar_nulos(df):
    """Imputa valores nulos en Edad (media) y Puerto_Embarque (moda)."""
    df = df.copy()
    if 'Edad' in df.columns:
        df['Edad'] = df['Edad'].fillna(df['Edad'].mean())
    if 'Puerto_Embarque' in df.columns:
        df['Puerto_Embarque'] = df['Puerto_Embarque'].fillna(df['Puerto_Embarque'].mode()[0])
    return df

def eliminar_columnas_inutiles(df, columnas_a_eliminar=None):
    """Elimina columnas que no aportan al modelo."""
    df = df.copy()
    if columnas_a_eliminar is None:
        columnas_a_eliminar = ['ID_Pasajero', 'Nombre', 'Ticket', 'Cabina']
    return df.drop(columns=columnas_a_eliminar, errors='ignore')

def encoding(df):
    """Codifica variables categóricas: Sexo (0/1) y Puerto_Embarque (one-hot)."""
    df = df.copy()
    if 'Sexo' in df.columns:
        df['Sexo'] = df['Sexo'].map({'male': 0, 'female': 1})
    if 'Puerto_Embarque' in df.columns:
        df = pd.get_dummies(df, columns=['Puerto_Embarque'], drop_first=True)
    return df

def scaling(df, columnas_numericas=None):
    """Escala variables numéricas usando StandardScaler."""
    df = df.copy()
    if columnas_numericas is None:
        columnas_numericas = ['Edad', 'Tarifa']
    scaler = StandardScaler()
    df[columnas_numericas] = scaler.fit_transform(df[columnas_numericas])
    return df

