import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import het_breuschpagan
import scipy.stats as stats

# Cargar datos
df = pd.read_excel(r"C:\Proyectos\Ciencia de datos\ACT 4\rlm_ejercicio3.xlsx")

# Variables
X = df[["X1_Seguidores", "X2_Playlists"]]
y = df["Y_Reproducciones"]

# Medias
print("Media X1:", X["X1_Seguidores"].mean())
print("Media X2:", X["X2_Playlists"].mean())
print("Media Y:", y.mean())

# Modelo
X_const = sm.add_constant(X)
modelo = sm.OLS(y, X_const).fit()

# Coeficientes
a = modelo.params["const"]
b1 = modelo.params["X1_Seguidores"]
b2 = modelo.params["X2_Playlists"]

print(f"Ecuación: Y = {a:.2f} + {b1:.2f}*X1 + {b2:.2f}*X2")

# Predicciones
pred = modelo.predict(X_const)

# Residuales
res = y - pred

# Desviación estándar
print("Std residuales:", res.std())

# Correlación
print(df.corr())

# R2
print("R2:", modelo.rsquared)

# RMSE
rmse = np.sqrt(mean_squared_error(y, pred))
print("RMSE:", rmse)

# Summary
print(modelo.summary())

#  Paso 18: gráfica residuos vs predichos
plt.scatter(pred, res)
plt.axhline(y=0)
plt.xlabel("Predichos")
plt.ylabel("Residuales")
plt.show()

# Paso 19: Durbin Watson
print("\nDurbin Watson:", durbin_watson(res))
dw = durbin_watson(res)

if 1.5 <= dw <= 2.5:
    print("\n✔️ No hay autocorrelación, el modelo cumple el supuesto de independencia")
elif dw < 1.5:
    print("\n❌ Autocorrelación positiva, el modelo NO es confiable")
else:
    print("\n❌ Autocorrelación negativa, el modelo NO es confiable")

# Paso 20: Breusch Pagan
bp = het_breuschpagan(res, X_const)
print("P-value BP:", bp[1])

#  Paso 21: QQ plot
stats.probplot(res, dist="norm", plot=plt)
plt.show()

#hola
