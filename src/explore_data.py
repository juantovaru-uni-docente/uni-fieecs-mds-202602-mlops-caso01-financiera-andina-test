import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

df = pd.read_csv("data/raw/clientes.csv")

print("\nPRIMEROS REGISTROS")
print(df.head(10).to_string())

print("\nESTADISTICAS DESCRIPTIVAS")
print(df.describe().round(2))

print("\nVALORES NULOS")
print(df.isnull().sum())

print("\nIDENTIFICADORES DUPLICADOS")
print(df["customer_id"].duplicated().sum())

print("\nDISTRIBUCION DE CLASES")
print(
    df["incumplimiento"]
    .value_counts(normalize=True)
)

Path("reports").mkdir(exist_ok=True)

df[[
    "edad",
    "ingreso_mensual",
    "deuda_total",
    "atrasos_previos"
]].hist(
    figsize=(12, 7),
    bins=30
)

plt.tight_layout()
plt.savefig(
    "reports/data_distribution.png",
    dpi=150
)
plt.close()

print("\nReporte gráfico generado")