import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import het_breuschpagan
import scipy.stats as stats

# -------------------------------------------------------------
# 1. Cargar datos del dataset de Spotify
# -------------------------------------------------------------
# Asegúrate de cambiar la ruta al archivo con el dataset real de Spotify.
df = pd.read_excel(r"C:\Proyectos\Ciencia de datos\ACT 4\spotify_dataset.xlsx")

# -------------------------------------------------------------
# 2. Selección de variables para regresión lineal múltiple
#    X1 = shuffle
#    X2 = skipped
#    Y  = ms_played
# -------------------------------------------------------------
X = df[["shuffle", "skipped"]]
y = df["ms_played"]

# -------------------------------------------------------------
# 3. Inspección inicial de los datos
# -------------------------------------------------------------
print("=== Inspección inicial de variables ===")
print(f"Media shuffle: {X['shuffle'].mean():.4f}")
print(f"Media skipped: {X['skipped'].mean():.4f}")
print(f"Media ms_played: {y.mean():.4f}")

# Calcular matriz de correlación de Pearson
matriz_correlacion = df[["shuffle", "skipped", "ms_played"]].corr()

# Extraer correlaciones específicas con ms_played
corr_shuffle_ms_played = matriz_correlacion.loc["shuffle", "ms_played"]
corr_skipped_ms_played = matriz_correlacion.loc["skipped", "ms_played"]
corr_shuffle_skipped = matriz_correlacion.loc["shuffle", "skipped"]

# Identificar la variable con mayor correlación con Y
correlaciones_con_y = {
    "shuffle": abs(corr_shuffle_ms_played),
    "skipped": abs(corr_skipped_ms_played)
}
var_mayor_corr = max(correlaciones_con_y, key=correlaciones_con_y.get)
valor_mayor_corr = correlaciones_con_y[var_mayor_corr]

print("\n=== Análisis de correlaciones (Pearson) ===")
print(f"\n1. Correlación shuffle - ms_played: {corr_shuffle_ms_played:.4f}")
if abs(corr_shuffle_ms_played) >= 0.7:
    print("   ✔️ Correlación FUERTE: shuffle influye significativamente en ms_played")
elif abs(corr_shuffle_ms_played) >= 0.4:
    print("   ⚠️ Correlación MODERADA: shuffle tiene cierta influencia en ms_played")
else:
    print("   ⚠️ Correlación DÉBIL: shuffle tiene poca influencia directa en ms_played")

print(f"\n2. Correlación skipped - ms_played: {corr_skipped_ms_played:.4f}")
if abs(corr_skipped_ms_played) >= 0.7:
    print("   ✔️ Correlación FUERTE: skipped influye significativamente en ms_played")
elif abs(corr_skipped_ms_played) >= 0.4:
    print("   ⚠️ Correlación MODERADA: skipped tiene cierta influencia en ms_played")
else:
    print("   ⚠️ Correlación DÉBIL: skipped tiene poca influencia directa en ms_played")

print(f"\n3. Correlación shuffle - skipped: {corr_shuffle_skipped:.4f}")
if abs(corr_shuffle_skipped) >= 0.5:
    print("   ⚠️ Las variables predictoras están CORRELACIONADAS entre sí")
    print("   Esto podría indicar multicolinealidad en el modelo")
else:
    print("   ✔️ Las variables predictoras son prácticamente INDEPENDIENTES")

print(f"\n4. Variable con mayor correlación con ms_played:")
print(f"   {var_mayor_corr.upper()} (r = {valor_mayor_corr:.4f})")
print(f"   Esta es la variable más influyente para predecir ms_played")
print("=========================================\n")

# -------------------------------------------------------------
# 4. Ajuste del modelo OLS con constante
# -------------------------------------------------------------
X_const = sm.add_constant(X)
modelo = sm.OLS(y, X_const).fit()

# -------------------------------------------------------------
# 5. Coeficientes del modelo
# -------------------------------------------------------------
intercept = modelo.params["const"]
coef_shuffle = modelo.params["shuffle"]
coef_skipped = modelo.params["skipped"]

# Cálculo de predicciones y métricas
predicciones = modelo.predict(X_const)
rmse = np.sqrt(mean_squared_error(y, predicciones))
r2 = modelo.rsquared
r2_porcentaje = r2 * 100
r2_ajustado = modelo.rsquared_adj

# Estadísticas de ms_played para contextualizar RMSE
media_y = y.mean()
desv_y = y.std()
min_y = y.min()
max_y = y.max()
rango_y = max_y - min_y

# Proporción de RMSE respecto a la media y rango
rmse_vs_media = (rmse / media_y) * 100 if media_y != 0 else 0
rmse_vs_rango = (rmse / rango_y) * 100 if rango_y != 0 else 0

print("=== Resultados del modelo OLS ===")
print(f"\nEcuación estimada:")
print(f"ms_played = {intercept:.2f} + {coef_shuffle:.2f}*shuffle + {coef_skipped:.2f}*skipped")

print(f"\n=== Métricas de desempeño ===")
print(f"\n1. Coeficiente de determinación (R²):")
print(f"   R² = {r2:.4f}")
print(f"   R² (porcentaje) = {r2_porcentaje:.2f}%")
if r2 >= 0.8:
    print("   ✔️ Excelente: El modelo explica más del 80% de la variabilidad en ms_played")
elif r2 >= 0.6:
    print("   ✔️ Bueno: El modelo explica entre 60-80% de la variabilidad en ms_played")
elif r2 >= 0.4:
    print("   ⚠️ Moderado: El modelo explica entre 40-60% de la variabilidad en ms_played")
else:
    print("   ❌ Débil: El modelo explica menos del 40% de la variabilidad en ms_played")

print(f"\n2. R² ajustado:")
print(f"   R² ajustado = {r2_ajustado:.4f}")
if abs(r2 - r2_ajustado) < 0.05:
    print("   ✔️ El modelo no está sobreajustado (penalización mínima)")
else:
    print("   ⚠️ Diferencia notable entre R² y R² ajustado, posible sobreajuste")

print(f"\n3. Error cuadrático medio (RMSE):")
print(f"   RMSE = {rmse:.4f} ms")
print(f"   Media de ms_played = {media_y:.4f} ms")
print(f"   Desviación estándar de ms_played = {desv_y:.4f} ms")
print(f"   Rango de ms_played: {min_y:.4f} - {max_y:.4f} ms")

print(f"\n4. Interpretación del RMSE:")
print(f"   RMSE como % de la media: {rmse_vs_media:.2f}%")
print(f"   RMSE como % del rango: {rmse_vs_rango:.2f}%")
if rmse_vs_media < 10:
    print("   ✔️ RMSE es pequeño respecto a la media (error relativo bajo)")
elif rmse_vs_media < 20:
    print("   ⚠️ RMSE es moderado respecto a la media")
else:
    print("   ❌ RMSE es grande respecto a la media (error relativo alto)")

print(f"\n5. Conclusión general del modelo:")
if r2 >= 0.6 and rmse_vs_media < 20:
    print("   ✔️ El modelo tiene un desempeño ACEPTABLE para predicciones")
elif r2 >= 0.4:
    print("   ⚠️ El modelo tiene un desempeño MODERADO, considerar mejoras")
else:
    print("   ❌ El modelo tiene desempeño DEFICIENTE, revisar variables o metodología")
print("=================================\n")

# -------------------------------------------------------------
# 6. Residuos y diagnóstico
# Cálculo de residuales y análisis detallado (predicciones ya calculadas)
residuos = y - predicciones

# Análisis de residuales
residual_minimo = residuos.min()
residual_maximo = residuos.max()
residuos_negativos = (residuos < 0).sum()
residuos_totales = len(residuos)
porcentaje_negativos = (residuos_negativos / residuos_totales) * 100
std_residuos = residuos.std()
media_residuos = residuos.mean()

print("=== Diagnóstico detallado de residuos ===")
print(f"\n1. Rango de residuales:")
print(f"   Residual mínimo: {residual_minimo:.4f}")
print(f"   Residual máximo: {residual_maximo:.4f}")
print(f"   Rango total: {residual_maximo - residual_minimo:.4f}")

print(f"\n2. Frecuencia de residuales negativos:")
print(f"   Residuales negativos: {residuos_negativos} de {residuos_totales}")
print(f"   Porcentaje: {porcentaje_negativos:.2f}%")

print(f"\n3. Interpretación de residuales negativos:")
print(f"   Un residual NEGATIVO significa que la predicción fue MAYOR al valor real.")
print(f"   Es decir, el modelo sobrestimó ms_played en esos casos.")
print(f"   Ejemplo: si ms_played real = 100 ms y predicción = 150 ms,")
print(f"   entonces residual = 100 - 150 = -50 (modelo sobrestimó).")

print(f"\n4. Dispersión de residuales:")
print(f"   Media de residuales: {media_residuos:.4f}")
print(f"   Desviación estándar: {std_residuos:.4f}")

print(f"\n5. Interpretación de la desviación estándar:")
if std_residuos < 100:
    print(f"   La desviación estándar de {std_residuos:.4f} es BAJA.")
    print(f"   ✔️ El modelo tiene predicciones consistentes y cercanas al valor real.")
elif std_residuos < 500:
    print(f"   La desviación estándar de {std_residuos:.4f} es MODERADA.")
    print(f"   ⚠️ El modelo tiene dispersión razonable, pero hay variabilidad.")
else:
    print(f"   La desviación estándar de {std_residuos:.4f} es ALTA.")
    print(f"   ❌ El modelo tiene predicciones muy dispersas.")

print(f"\n6. Conclusión:")
print(f"   El modelo predice ms_played con un error promedio de ±{std_residuos:.4f} ms.")
print(f"   {porcentaje_negativos:.2f}% de las observaciones son sobrestimadas por el modelo.")
print(f"   Número de observaciones: {residuos_totales}")
print("=================================================\n")

# -------------------------------------------------------------
# 7. Residuos vs valores predichos
# Nota: Se incluye en el dashboard final

# -------------------------------------------------------------
# 8. Prueba de autocorrelación de Durbin-Watson
# -------------------------------------------------------------
dw = durbin_watson(residuos)
print("=== Prueba de autocorrelación: Durbin-Watson ===")
print(f"Estadístico Durbin-Watson: {dw:.4f}")
print("Interpretación (rango esperado: 0-4):")
print("  - Valor ~2: No hay autocorrelación")
print("  - Valor <2: Autocorrelación positiva")
print("  - Valor >2: Autocorrelación negativa")

if 1.5 <= dw <= 2.5:
    print(f"\n✔️ RESULTADO: Independencia confirmada (DW = {dw:.4f})")
    print("   Los residuos son independientes.")
    print("   El supuesto de independencia se CUMPLE.")
    independencia = True
elif dw < 1.5:
    print(f"\n⚠️ RESULTADO: Posible autocorrelación positiva (DW = {dw:.4f})")
    print("   Los residuos pueden estar correlacionados positivamente.")
    print("   El modelo puede subestimar la variabilidad.")
    print("   El supuesto de independencia se INCUMPLE.")
    independencia = False
else:
    print(f"\n⚠️ RESULTADO: Posible autocorrelación negativa (DW = {dw:.4f})")
    print("   Los residuos pueden estar correlacionados negativamente.")
    print("   El supuesto de independencia se INCUMPLE.")
    independencia = False
print("=================================\n")

# -------------------------------------------------------------
# Paso 9: Predicciones específicas
# -------------------------------------------------------------
# 1) Calcular todas las predicciones del dataset
# 2) Agregar columnas de Prediccion y Residual
resultados_df = df[["shuffle", "skipped", "ms_played"]].copy()
resultados_df["Prediccion"] = predicciones
resultados_df["Residual"] = residuos

# Predicciones específicas usando la ecuación del modelo
valores_especificos = pd.DataFrame(
    {
        "shuffle": [0, 1, 0],
        "skipped": [0, 0, 1],
    }
)
valores_especificos["Prediccion"] = (
    intercept
    + coef_shuffle * valores_especificos["shuffle"]
    + coef_skipped * valores_especificos["skipped"]
)

# Identificar la predicción más cercana y más lejana al valor real
resultados_df["AbsResidual"] = resultados_df["Residual"].abs()
fila_mas_cercana = resultados_df.loc[resultados_df["AbsResidual"].idxmin()]
fila_mas_lejana = resultados_df.loc[resultados_df["AbsResidual"].idxmax()]

print("=== Predicciones específicas ===")
print(valores_especificos.to_string(index=False))
print("=================================\n")

print("=== Tabla de predicciones del dataset ===")
print(resultados_df.drop(columns=["AbsResidual"]).to_string(index=False))
print("=================================\n")

print("=== Predicción más cercana al valor real ===")
print(f"shuffle: {fila_mas_cercana['shuffle']} | skipped: {fila_mas_cercana['skipped']}")
print(f"Valor real ms_played: {fila_mas_cercana['ms_played']:.4f}")
print(f"Predicción: {fila_mas_cercana['Prediccion']:.4f}")
print(f"Residual: {fila_mas_cercana['Residual']:.4f}")
print("=================================\n")

print("=== Predicción más lejana al valor real ===")
print(f"shuffle: {fila_mas_lejana['shuffle']} | skipped: {fila_mas_lejana['skipped']}")
print(f"Valor real ms_played: {fila_mas_lejana['ms_played']:.4f}")
print(f"Predicción: {fila_mas_lejana['Prediccion']:.4f}")
print(f"Residual: {fila_mas_lejana['Residual']:.4f}")
print("=================================\n")

# -------------------------------------------------------------
# 10. Prueba de heterocedasticidad Breusch-Pagan
# -------------------------------------------------------------
bp_test = het_breuschpagan(residuos, X_const)
bp_pvalue = bp_test[1]
print("=== Prueba de Breusch-Pagan ===")
print(f"P-value Breusch-Pagan: {bp_pvalue:.4f}")
if bp_pvalue < 0.05:
    print("❌ Hay evidencia de heterocedasticidad.")
else:
    print("✔️ No hay evidencia significativa de heterocedasticidad.")
print("=================================\n")

# -------------------------------------------------------------
# 11. Gráfica QQ plot de residuos
# Nota: Se incluye en el dashboard final

# -------------------------------------------------------------
# 12. Resumen completo del modelo
# -------------------------------------------------------------
print("=== Resumen estadístico del modelo ===")
print(modelo.summary())
print("======================================")

# Análisis de significancia estadística
pvalue_shuffle = modelo.pvalues["shuffle"]
pvalue_skipped = modelo.pvalues["skipped"]
f_statistic = modelo.fvalue
f_pvalue = modelo.f_pvalue
r2_adj_final = modelo.rsquared_adj

print("\n=== Análisis de significancia estadística ===")
print(f"\n1. P-values de las variables (significancia individual):")
print(f"   Shuffle p-value: {pvalue_shuffle:.6f}")
if pvalue_shuffle < 0.05:
    print("   ✔️ SIGNIFICATIVO: shuffle tiene un efecto estadístico significativo en ms_played")
    print("   La variable debe MANTENER en el modelo")
else:
    print("   ❌ NO SIGNIFICATIVO: shuffle NO tiene un efecto estadístico significativo")
    print("   Considera ELIMINAR la variable del modelo")

print(f"\n   Skipped p-value: {pvalue_skipped:.6f}")
if pvalue_skipped < 0.05:
    print("   ✔️ SIGNIFICATIVO: skipped tiene un efecto estadístico significativo en ms_played")
    print("   La variable debe MANTENER en el modelo")
else:
    print("   ❌ NO SIGNIFICATIVO: skipped NO tiene un efecto estadístico significativo")
    print("   Considera ELIMINAR la variable del modelo")

print(f"\n2. Significancia estadística del modelo completo:")
print(f"   F-statistic: {f_statistic:.4f}")
print(f"   Prob(F-statistic): {f_pvalue:.6f}")
if f_pvalue < 0.05:
    print("   ✔️ El modelo completo es ESTADÍSTICAMENTE SIGNIFICATIVO (p < 0.05)")
    print("   Al menos una variable tiene efecto significativo en la predicción de ms_played")
else:
    print("   ❌ El modelo completo NO es estadísticamente significativo (p >= 0.05)")
    print("   Las variables no explican significativamente la variabilidad en ms_played")

print(f"\n3. Resumen de significancia individual:")
variables_significativas = 0
if pvalue_shuffle < 0.05:
    variables_significativas += 1
if pvalue_skipped < 0.05:
    variables_significativas += 1

print(f"   Variables significativas: {variables_significativas}/2")
if variables_significativas == 2:
    print("   ✔️ Ambas variables son significativas - modelo bien especificado")
elif variables_significativas == 1:
    print("   ⚠️ Una variable es significativa - considera revisar la otra")
else:
    print("   ❌ Ninguna variable es significativa - modelo puede no ser válido")

print(f"\n4. R² ajustado (penalización por variables):")
print(f"   R² ajustado: {r2_adj_final:.4f}")
if r2_adj_final >= 0.5:
    print("   ✔️ Modelo tiene buena capacidad predictiva después de ajuste")
else:
    print("   ⚠️ Modelo tiene capacidad predictiva limitada incluso después de ajuste")
print("=================================\n")

# ===================================================================
# 13. Dashboard con 4 gráficas
# ===================================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Gráfica 1: Dispersión - Shuffle vs ms_played
axes[0, 0].scatter(df["shuffle"], df["ms_played"], color="#1f77b4", edgecolor="k", alpha=0.6)
axes[0, 0].set_title("Dispersión: Shuffle vs ms_played", fontsize=12, fontweight="bold")
axes[0, 0].set_xlabel("Shuffle")
axes[0, 0].set_ylabel("ms_played")
axes[0, 0].grid(True, linestyle="--", alpha=0.5)

# Gráfica 2: Dispersión - Skipped vs ms_played
axes[0, 1].scatter(df["skipped"], df["ms_played"], color="#ff7f0e", edgecolor="k", alpha=0.6)
axes[0, 1].set_title("Dispersión: Skipped vs ms_played", fontsize=12, fontweight="bold")
axes[0, 1].set_xlabel("Skipped")
axes[0, 1].set_ylabel("ms_played")
axes[0, 1].grid(True, linestyle="--", alpha=0.5)

# Gráfica 3: Residuales vs valores predichos
axes[1, 0].scatter(predicciones, residuos, color="green", edgecolor="k", alpha=0.6)
axes[1, 0].axhline(y=0, color="red", linestyle="--", linewidth=1.5)
axes[1, 0].set_title("Residuales vs Valores Predichos", fontsize=12, fontweight="bold")
axes[1, 0].set_xlabel("Valores predichos de ms_played")
axes[1, 0].set_ylabel("Residuales")
axes[1, 0].grid(True, linestyle="--", alpha=0.5)

# Gráfica 4: QQ-plot
stats.probplot(residuos, dist="norm", plot=axes[1, 1])
axes[1, 1].set_title("QQ-Plot de los residuos", fontsize=12, fontweight="bold")
axes[1, 1].grid(True, linestyle="--", alpha=0.5)

# Ajustar espacios y guardar
plt.tight_layout()
plt.savefig("dashboard_AL03026078.png", dpi=300, bbox_inches="tight")
print("\n✔️  Dashboard guardado como 'dashboard_AL03026078.png'\n")
plt.show()
