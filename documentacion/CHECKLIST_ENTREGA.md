# Checklist de entrega y funcionamiento

Revisión de entrega actualizada el **26 de noviembre de 2026**. Una casilla marcada indica una comprobación ejecutada o una revisión de los archivos guardados, según lo que diga cada punto.

## Cobertura de la rúbrica de presentación

| Criterio | Puntos | Evidencia en la defensa |
|---|---:|---|
| Problema, motivación y contribución | 2 | Las diapositivas 2 y 16 plantean la pregunta de investigación y explican la contribución de comparar calidad del modelo y coordinación bajo condiciones controladas. |
| Metodología y diseño | 2 | Las diapositivas 3–7 explican la división de datos, las topologías AMQP y HTTP, las reglas de agregación y las variables controladas. |
| Experimentos y resultados | 2 | Las diapositivas 7–15 cubren referencias centralizadas, matrices federadas, reglas de ponderación, HTTP, RabbitMQ, PlantDoc y la validación de diez épocas. El anillo se muestra en el respaldo 17. |
| Análisis y conclusiones | 2 | Las diapositivas 9, 11–13 y 15–16 interpretan diferencias por semilla, fallos, versiones confirmadas y límites de la transferencia externa. El respaldo 19 delimita el alcance frente a la propuesta. |
| Comunicación y preguntas | 2 | La presentación tiene una secuencia principal de 16 diapositivas y tres de respaldo. El guion incluye preguntas con respuestas verificables y el arranque en PowerShell tiene una guía independiente. La claridad oral se evalúa durante la defensa. |

[Presentación final](final_slides/presentation.pdf) · [Guion y preguntas](final_slides/README.md) · [Informe MDPI](informe_final/FINAL_RESULTS_REPORT.pdf) · [Comandos de clase](guia_tecnica/REPRODUCIR_EXPERIMENTOS.md)

## Trazabilidad de la propuesta al artículo final

| Entregable del proyecto final | Verificación |
|---|---|
| Metodología implementada | Se documentan el inventario, la protección frente a duplicados exactos, los cuatro regímenes de partición y el flujo real de pesos. Los tres nodos representan granjas simuladas. |
| Evaluación experimental | Se completaron las matrices de 60 y 100 imágenes por clase en los cuatro repartos. La matriz de 150 cubre tres semillas con α = 0,5. La validación de diez épocas locales cubre los casos de aprendizaje, sistemas e inferencia del alcance final. |
| Benchmarks y métricas | La CNN centralizada usa el mismo conjunto de prueba dentro de cada par. IID es el control para heterogeneidad. PlantDoc se usa como benchmark externo. El artículo incluye accuracy, macro-F1, ejemplos de recall y estabilidad, bytes, rondas confirmadas y latencia. |
| Resultados, fallos y limitaciones | Se analiza la caída HTTP y el modelo conservado, los timeouts AMQP sin modelo nuevo y la baja transferencia a PlantDoc. Los límites de inferencia, red, datos y número de semillas están explícitos. |
| Reproducibilidad | La guía y el suplemento S1 incluyen comandos, configuraciones, registros por ronda, manifiestos, el checkpoint central evaluado en PlantDoc y 212 huellas verificadas. La procedencia y los derechos de redistribución de la copia local de entrenamiento siguen sin confirmarse. |
| Contribución identificada | El estudio separa la calidad de clasificación del comportamiento del coordinador y compara el agregador fijo y rotativo con los mismos pesos iniciales, datos y reglas de agregación. |

La propuesta contemplaba un barrido de cuatro coeficientes μ y una intervención de caída en la ronda 5. El barrido quedó parcial. La prueba emparejada principal inyectó la caída en la ronda 2. El artículo documenta ambos alcances. Las demás particiones de la matriz de 150 imágenes quedaron fuera del análisis por falta de pares completos.

[Suplemento técnico S1](informe_final/evidence/S1/README.md) · [Resultados verificables](informe_final/evidence/S1/summary.json)

## Aplicaciones y pruebas de software

- [x] **Suite federada.** Pasaron las 82 pruebas automatizadas. Cubren particiones, agregación, serialización, comunicación HTTP, reportes de caída, importación de corridas de la Pi al dashboard y comportamiento de la app.
- [x] **Dashboard en inglés.** Chrome mostró las ocho fichas de la validación, las épocas de cada granja, los seis casos de la Pi y las dos evaluaciones en PlantDoc.
- [x] **Interfaz en Chrome.** En la revisión del dashboard en inglés pasaron las cinco pestañas, la selección de corrida, la recarga, la descarga JSON y la comprobación del ancho móvil. El panel en vivo se revisó con un heartbeat simulado.
- [x] **App local de fotos.** LeafLab cargó el modelo empaquetado y verificó su SHA-256. En Chrome se comprobaron la foto de ejemplo, la carga de un archivo, tres predicciones por HTTP, el manejo de una imagen inválida y el diseño móvil. Al abrir el HTML desde el explorador, se muestran los pasos para iniciar el servidor. En la Raspberry Pi se midieron 100 inferencias con 7.26 ms de mediana y 8.01 ms de p95. La app sigue siendo una demostración de investigación.

## Comunicación y guardado de modelos

- [x] **Raspberry Pi y PC por Wi‑Fi.** Dos corridas completas y dos parciales guardaron ocho rondas en total. Los dos casos de timeout dejaron cero checkpoints. El [reporte de red local](../federated/results/raspberry-pi-lan/REPORT.md) incluye respuestas de las granjas, resultados del coordinador y capturas HDMI.

- [x] **HTTP con coordinador fijo.** La corrida `9d543282b8a0` completó dos rondas con las tres granjas. Se guardaron el JSON, el modelo, los checkpoints y el reporte.
- [x] **HTTP con agregador rotativo.** La corrida `b7bc8add9fee` completó dos rondas con las tres granjas. Farm 1 agregó la primera, y Farm 2 la segunda. Los tensores finales coincidieron exactamente con los del coordinador fijo.
- [x] **Fallo de una granja por HTTP.** Farm 3 falló en la segunda ronda. Las corridas `2e83687628ed` (fija) y `2b6e876db0eb` (rotativa) abortaron esa ronda y conservaron la versión 1.
- [x] **Caída en las rondas 1, 2 y 3.** Las dos arquitecturas HTTP conservaron las versiones 0, 1 y 2, respectivamente. En la tercera ronda, Farm 3 era el agregador rotativo y rechazó el relevo antes de distribuir instrucciones. [Registro de verificación](../federated/results/final-verification.json).
- [x] **Salida de pruebas fuera del repositorio.** Corregí la generación de reportes para aceptar carpetas de salida externas. Las tres pruebas anteriores terminaron y escribieron su evidencia en carpetas temporales. Los resultados del informe se conservan en el repositorio.
- [x] **RabbitMQ con quórum completo.** Tres workers se conectaron al broker temporal. La corrida `4e064625f22f` completó una ronda y aceptó 3/3 actualizaciones.
- [x] **RabbitMQ con quórum parcial.** Con Farm 3 detenida y omitida de la convocatoria, la corrida `deaedbe0754c` completó la ronda con 2/3 actualizaciones y estado `partial_quorum`.
- [x] **Historial y checkpoints de RabbitMQ.** Se comprobaron dos `run_id` distintos, dos JSON conservados, el modelo global por corrida y los checkpoints de cada granja participante.
- [x] **Servidor antes de los clientes.** El [arranque por roles](../servidor/README.md) se probó con un broker local con usuario y host virtual dedicados. Chrome mostró `0/3`, `1/3` y `2/3` antes de entrenar. Se excluyó un cliente con arquitectura distinta. Con tres clientes compatibles, el coordinador completó la ronda y el dashboard agregó la corrida. También se verificaron el quórum parcial y el vencimiento de la espera sin iniciar entrenamiento.

## Dataset y evidencia experimental

- [x] **Datos disponibles.** Los manifiestos del caso de 150 imágenes por clase referencian 5,850 imágenes de entrenamiento, 780 de validación y 780 de prueba. Se comprobó que las 7,410 rutas existen, que los splits no comparten rutas y que cada índice de entrenamiento se asigna a una sola granja.
- [x] **Comparaciones guardadas.** Revisé los CSV de los experimentos centralizado, FedAvg y FedProx. Hay 12 pares para 60 imágenes por clase, 12 para 100 y 3 para 150 en la condición `alpha=0.5`. Cada fila usa 780 ejemplos de prueba.
- [x] **Gossip en anillo.** El resultado guardado registra cuatro rondas y 12 transferencias de estados en memoria. Se presenta como una simulación.
- [x] **Evidencia de la demo disponible.** Los JSON y registros de las corridas originales de RabbitMQ están enlazados en el [resumen de la demo](../servidor/operacion/results/evidence/run-summary.md). La comprobación nueva usó un broker y una carpeta de resultados temporales.

## Documentación

- [x] **Cifras y archivos revisados.** Comprobé las cinco familias de resultados, el registro de las seis pruebas en red local, los datos de inferencia y las 7.410 rutas de imágenes del experimento ampliado. [Resumen verificable](../federated/results/final-verification.json)

- [x] **Documentos organizados.** El informe, la presentación y la guía tienen sus fuentes LaTeX, PDF y recursos en carpetas separadas. El [índice de documentación](README.md) enlaza los tres.

## Secuencia para la prueba en clase

La opción principal usa el coordinador y el dashboard de la Raspberry Pi, con las tres granjas en Windows. La [guía técnica](guia_tecnica/guia_tecnica.pdf) contiene los comandos. Los pasos siguientes sirven para la alternativa en una PC de la [demo en vivo](../servidor/operacion/README.md).

1. Confirma que `docker info` responde. Arranca el broker de la demo y espera a que esté listo.
2. Inicia el dashboard y tres workers. En **Live status**, comprueba que las tres granjas esperan una ronda.
3. Lanza el coordinador con quórum 3. Comprueba el progreso y busca la corrida terminada en el selector.
4. Abre el JSON y confirma tres participantes, el modelo global y los checkpoints bajo el nuevo `run_id`.
5. Repite con quórum 2 y la tercera granja omitida. Comprueba `partial_quorum` y dos actualizaciones aceptadas.

## Comandos básicos

Desde la raíz, en PowerShell:

```powershell
& .\venv\Scripts\python.exe -m unittest discover -s federated/tests -q
& .\venv\Scripts\python.exe -m federated.monitoring.dashboard_server --results federated/results --host 127.0.0.1 --port 8768
```

El dashboard usa `http://127.0.0.1:8768`. Los pasos para levantar los procesos de la demo y la app están en el [README de la demo](../servidor/operacion/README.md). Las métricas completas y los artefactos de reproducción están en el [catálogo de resultados](../federated/results/README.md).
