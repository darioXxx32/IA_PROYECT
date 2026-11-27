# Final defense

[Presentation PDF](presentation.pdf) · [Editable Beamer source](presentation.tex) · [Final paper](../informe_final/FINAL_RESULTS_REPORT.pdf) · [Classroom commands](../guia_tecnica/REPRODUCIR_EXPERIMENTOS.md)

The first 16 slides form the main presentation. Slides 17 to 19 support questions. The deck uses assets stored in this folder.

## Guion de exposición

| Diapositivas | Qué explicar |
|---|---|
| 1–3 | «Quise medir qué cambia cuando tres granjas simuladas tienen diferentes proporciones de enfermedades. Particioné el entrenamiento y reservé las mismas imágenes de prueba dentro de cada comparación». |
| 4–6 | «En RabbitMQ el coordinador manda pesos y cada granja devuelve su actualización. En HTTP comparé un coordinador permanente con uno que rota entre granjas. FedProx modifica la función que optimiza cada granja y la ponderación decide cuánto aporta cada actualización». |
| 7–10 | Presentar primero la matriz completa de 100 imágenes por clase y luego la de 150 para `alpha=0.5`. Explicar por qué el CNN centralizado sirve como referencia y por qué las semillas emparejadas ayudan a interpretar diferencias pequeñas. |
| 11–12 | Mostrar los nueve pares con pesos idénticos y la prueba de caída de HTTP. Después mostrar las corridas con la Raspberry y la PC por Wi‑Fi. Distinguir el timeout de arranque del timeout durante la ronda. |
| 13–14 | Explicar el ensayo de diez épocas locales y sus diferencias con la matriz de tres semillas. Mostrar el dashboard y la latencia de LeafLab. |
| 15–16 | Explicar los resultados de PlantDoc y cerrar con qué aprendimos sobre heterogeneidad, coordinación y pérdida de un worker. |
| 17–19 | Usar el anillo, las referencias y las diferencias frente a la propuesta para responder preguntas. |

## Preguntas para preparar

- **¿Por qué se turna el agregador?** Para medir si cambiar la autoridad de cada ronda altera el resultado con los mismos datos, orden de agregación y regla de promedio. En los nueve pares, los tensores finales fueron idénticos.
- **¿Qué ocurre si falta una granja?** El ensayo HTTP requería las tres respuestas y abortó la segunda ronda. RabbitMQ tiene una política de quórum configurable que se probó por separado.
- **¿Qué diferencia a FedProx de los pesos iguales?** FedProx cambia el entrenamiento dentro de una granja. Los pesos iguales cambian cómo se combinan las actualizaciones recibidas.
- **¿Qué aporta el proyecto frente a la literatura?** Una comparación emparejada entre dos formas de coordinar el mismo aprendizaje, con registros de mensajes y un caso de fallo reproducible.
- **¿Por qué hay resultados distintos para la CNN centralizada?** El 51,54 % proviene de tres semillas con 150 imágenes de entrenamiento por clase y 780 ejemplos de prueba. El 9,23 % corresponde al ensayo de una semilla con 12 imágenes de entrenamiento por clase y 195 ejemplos de prueba.
- **¿Qué mide la estabilidad?** La desviación estándar del cambio en accuracy de validación entre rondas consecutivas. Una curva plana también puede corresponder a un modelo que aprende poco. Para interpretarla, muestro la accuracy y el macro-F1 junto con la estabilidad.
- **¿Encontramos el mejor valor de μ?** Las comparaciones completas usan μ = 0,01. El barrido de cuatro valores quedó parcial y la elección óptima sigue abierta.
- **¿Qué ocurre si el coordinador falla?** Los ensayos prueban ausencia de un worker y preservación del último modelo confirmado. El coordinador mantiene su estado local y el prototipo carece de conmutación automática.
- **¿Puede usarse LeafLab para diagnosticar en campo?** PlantDoc mostró 4,10 % de accuracy media para los tres checkpoints archivados y 0,85 % para el nuevo checkpoint. La medición en la Pi verifica el tiempo de inferencia con el modelo empaquetado. Ambos resultados sustentan el uso como prototipo de investigación.

## Evidencia para las preguntas de la defensa

| Qué mostrar | Dónde está el registro del proyecto |
|---|---|
| Mensajes con pesos reales y quórum RabbitMQ | [Configuración CNN](../../federated/configs/config-worker-validation.json) y [pasadas con sus JSON y salidas de terminal](../../servidor/operacion/results/evidence/run-summary.md). |
| Coordinador fijo y rotativo con el mismo protocolo HTTP | [Matriz de nueve pares](../../federated/results/architecture-matrix-20261121/REPORT.md) y [CSV de corridas](../../federated/results/architecture-matrix-20261121/runs.csv). |
| Fallo de Farm 3 en la ronda 2 | [Reporte con la última versión conservada](../../federated/results/dropout-comparison-20261121/REPORT.md). |
| Prueba con Raspberry Pi y Windows por Wi‑Fi | [Seis corridas, capturas HDMI y registros de las granjas](../../federated/results/raspberry-pi-lan/REPORT.md). |
| Evaluación con 150 imágenes de entrenamiento por clase y transferencia externa | [Comparación emparejada de tres semillas](../../federated/results/expanded-budget-150-alpha05/centralized-baseline-final/REPORT.md) y [evaluación PlantDoc](../../federated/results/external-validation/plantdoc/REPORT.md). |
| Validación con diez épocas locales | [Suplemento S1](../informe_final/evidence/S1/README.md) con métricas, configuraciones, logs y huellas SHA-256. |

## Compile

From this directory, run:

```powershell
latexmk -pdf -interaction=nonstopmode -halt-on-error presentation.tex
```

The [final report package](../informe_final/README.md) contains the manuscript and its compilation instructions.
