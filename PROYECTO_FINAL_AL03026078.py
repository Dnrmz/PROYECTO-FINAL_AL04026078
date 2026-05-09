import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import het_breuschpagan
import scipy.stats as stats
import sys

print("Iniciando ejecución del script...")

try:
    # Paso 1: Cargar datos (usar primeras 10,000 filas para evitar problemas de memoria)
    print("\nPaso 1: Cargar datos")
    df = pd.read_excel(r"C:\Users\HP\Downloads\Ejercicio1_spotify_history2.xlsx", nrows=10000)
    print(f"Datos cargados exitosamente. Filas: {len(df)}, Columnas: {len(df.columns)}")

    # Verificar columnas requeridas
    required_cols = ['shuffle', 'skipped', 'ms_played']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"Error: Columnas faltantes: {missing_cols}")
        print(f"Columnas disponibles: {list(df.columns)}")
        sys.exit(1)

    print("Columnas requeridas encontradas correctamente")

except Exception as e:
    print(f"Error en Paso 1: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

try:
    # Paso 2: Variables independientes y dependiente
    print("\nPaso 2: Definir variables del modelo")
    # Convertir variables booleanas a numéricas
    X = df[["shuffle", "skipped"]].astype(int)
    y = df["ms_played"]
    print("Variables definidas correctamente")

    # Paso 3: Calcular medias de las variables
    print("\nPaso 3: Calcular medias")
    print("Media shuffle:", float(X["shuffle"].mean()))
    print("Media skipped:", float(X["skipped"].mean()))
    print("Media ms_played:", float(y.mean()))

    # Paso 4: Agregar constante al modelo
    print("\nPaso 4: Agregar constante al modelo")
    X_const = sm.add_constant(X)

    # Paso 5: Crear modelo de regresión lineal múltiple
    print("\nPaso 5: Crear modelo de regresión lineal múltiple")
    modelo = sm.OLS(y, X_const).fit()
    print("Modelo creado exitosamente")

    # Paso 6: Coeficientes del modelo
    print("\nPaso 6: Coeficientes del modelo")
    a = modelo.params["const"]
    b1 = modelo.params["shuffle"]
    b2 = modelo.params["skipped"]
    print(f"ms_played = {a:.4f} + {b1:.4f}*shuffle + {b2:.4f}*skipped")

    # Paso 9: Predicciones
    print("\nPaso 9: Predicciones")
    pred = modelo.predict(X_const)

    predicciones_df = pd.DataFrame({
        "shuffle": X["shuffle"],
        "skipped": X["skipped"],
        "ms_played_real": y,
        "ms_played_predicho": pred
    })

    print(predicciones_df.head(10).to_string(index=False))
    print(f"\nSe generaron {len(predicciones_df)} predicciones")

    # Paso 9: Predicciones específicas
    print("\nPaso 9: Predicciones específicas")
    casos_especificos = pd.DataFrame({
        "const": [1, 1, 1],
        "shuffle": [0, 1, 0],
        "skipped": [0, 0, 1]
    })
    pred_esp = modelo.predict(casos_especificos)
    print("Predicción (shuffle=0, skipped=0):", float(pred_esp.iloc[0]))
    print("Predicción (shuffle=1, skipped=0):", float(pred_esp.iloc[1]))
    print("Predicción (shuffle=0, skipped=1):", float(pred_esp.iloc[2]))

    # Paso 11: Residuales
    print("\nPaso 11: Residuales")
    res = y - pred
    print("Residual mínimo:", float(res.min()))
    print("Residual máximo:", float(res.max()))
    print("Existen residuales negativos:", bool((res < 0).any()))

    # Paso 12: Desviación estándar de residuales
    print("\nPaso 12: Desviación estándar de residuales")
    print("res.std():", float(res.std()))

    # Paso 13: Correlación de Pearson
    print("\nPaso 13: Correlación de Pearson")
    print("Matriz de correlación completa:")
    print(df[required_cols].corr())
    print("Correlación shuffle vs ms_played:", float(df["shuffle"].corr(df["ms_played"])))
    print("Correlación skipped vs ms_played:", float(df["skipped"].corr(df["ms_played"])))

    # Paso 14: R²
    print("\nPaso 14: R²")
    print("R²:", float(modelo.rsquared))
    print("Porcentaje explicado:", float(modelo.rsquared * 100), "%")

    # Paso 15: RMSE
    print("\nPaso 15: RMSE")
    rmse = np.sqrt(mean_squared_error(y, pred))
    print("RMSE:", float(rmse))

    # Paso 16 y 17: Reporte OLS
    print("\nPaso 16 y 17: Reporte OLS")
    print(modelo.summary())

    # Paso 19: Durbin-Watson
    dw = durbin_watson(res)
    print("\nPaso 19: Durbin-Watson")
    print("Durbin Watson:", float(dw))
    if 1.5 <= dw <= 2.5:
        print("Independencia se cumple: Durbin-Watson entre 1.5 y 2.5")
    else:
        print("Independencia NO se cumple: Durbin-Watson fuera de 1.5-2.5")

    # Paso 20: Breusch-Pagan
    print("\nPaso 20: Breusch-Pagan")
    bp_test = het_breuschpagan(res, X_const)
    p_value_bp = bp_test[1]
    print("Breusch-Pagan p-value:", float(p_value_bp))
    if p_value_bp > 0.05:
        print("Homocedasticidad: p > 0.05")
    else:
        print("Heterocedasticidad: p <= 0.05")

    # Paso 21: QQ Plot
    print("\nPaso 21: QQ Plot")

    # Paso 18: Residuos vs Predichos
    print("\nPaso 18: Residuos vs Predichos")

    # Paso 10: Dashboard final
    print("\nPaso 10: Dashboard final")
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Dashboard Modelo Regresión Spotify")

    # Gráfica 1: Residuos vs Predichos
    axs[0, 0].scatter(pred, res, alpha=0.6)
    axs[0, 0].axhline(y=0, color="red", linewidth=2)
    axs[0, 0].set_xlabel("Valores Predichos")
    axs[0, 0].set_ylabel("Residuales")
    axs[0, 0].set_title("Residuos vs Predichos")

    # Gráfica 2: QQ Plot de residuales
    stats.probplot(res, dist="norm", plot=axs[0, 1])
    axs[0, 1].set_title("QQ Plot")

    # Gráfica 3: Histograma de residuales
    axs[1, 0].hist(res, bins=20, edgecolor="black", alpha=0.7)
    axs[1, 0].set_xlabel("Residuales")
    axs[1, 0].set_ylabel("Frecuencia")
    axs[1, 0].set_title("Histograma de Residuales")

    # Gráfica 4: Real vs Predicho
    axs[1, 1].scatter(y, pred, alpha=0.6)
    min_val = min(y.min(), pred.min())
    max_val = max(y.max(), pred.max())
    axs[1, 1].plot([min_val, max_val], [min_val, max_val], color="red", linewidth=2)
    axs[1, 1].set_xlabel("Real")
    axs[1, 1].set_ylabel("Predicho")
    axs[1, 1].set_title("Real vs Predicho")

    plt.tight_layout()
    plt.savefig("dashboard_AL03026078.png")
    print("Dashboard guardado como 'dashboard_AL03026078.png'")
    plt.show()

    print("\n¡Ejecución completada exitosamente!")

except Exception as e:
    print(f"Error durante la ejecución: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)