import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
N = 10000

rng = np.random.default_rng(SEED)

edad = rng.integers(18, 71, N)

ingreso = np.clip(
    rng.lognormal(
        mean=8.0,
        sigma=0.5,
        size=N
    ),
    500,
    30000
).round(2)

deuda = (
    ingreso * rng.uniform(0, 8, N)
).round(2)

atrasos = np.clip(
    rng.poisson(1.2, N),
    0,
    20
)

deuda_vencida = (
    deuda * rng.uniform(0, 0.25, N)
).round(2)

antiguedad = np.minimum(
    rng.integers(0, 31, N),
    edad - 18
)

ratio = deuda / ingreso

logit = (
    -3.5
    + 0.45 * ratio
    + 0.55 * atrasos
    - 0.04 * antiguedad
)

probabilidad = 1 / (1 + np.exp(-logit))

incumplimiento = rng.binomial(
    1,
    probabilidad
)

df = pd.DataFrame({
    "customer_id": [
        f"CLI-{i:05d}"
        for i in range(1, N + 1)
    ],
    "edad": edad,
    "ingreso_mensual": ingreso,
    "deuda_total": deuda,
    "deuda_vencida": deuda_vencida,
    "atrasos_previos": atrasos,
    "antiguedad_laboral": antiguedad,
    "incumplimiento": incumplimiento
})

output = Path("data/raw/clientes.csv")
output.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output, index=False)

print("Dataset generado:", df.shape)
print("Semilla:", SEED)
print("Tasa de incumplimiento:",
      df["incumplimiento"].mean())