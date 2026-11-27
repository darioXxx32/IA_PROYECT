# Clasificación federada de enfermedades foliares

Desarrollé este proyecto en Yachay Tech University para estudiar cómo cambia la clasificación de imágenes de hojas cuando tres granjas simuladas entrenan con distribuciones distintas de etiquetas. Comparé una CNN centralizada con FedAvg y FedProx, y evalué por separado qué ocurre al rotar el agregador o perder la respuesta de una granja.

## Materias

Segundo semestre de 2026 · Yachay Tech University

| Materia | Código | Docente | Parte del proyecto |
|---|---|---|---|
| Aprendizaje Automático | ECMC-COM-1110 | Juan Pablo Astudillo León | Particiones reproducibles, entrenamiento de la CNN y comparación de optimizadores y ponderaciones. |
| Sistemas Distribuidos | ECMC1019 | Francisco Javier Hidrobo Torres | Coordinación HTTP y RabbitMQ, agregador rotativo, quórum, fallos y pruebas entre Windows y Raspberry Pi. |
| Inteligencia Artificial | ECMC1010 | Manuel Eugenio Morocho Cayamcela | Clasificación, evaluación externa con PlantDoc e inferencia local con LeafLab. |

## Entrega y resultados

- [Artículo MDPI](documentacion/informe_final/FINAL_RESULTS_REPORT.pdf) · [Fuente LaTeX y recursos](documentacion/informe_final/README.md)
- [Diapositivas de defensa](documentacion/final_slides/presentation.pdf) · [Guion](documentacion/final_slides/README.md)
- [Guía técnica](documentacion/guia_tecnica/guia_tecnica.pdf) · [Comandos de reproducción](documentacion/guia_tecnica/REPRODUCIR_EXPERIMENTOS.md)
- [Catálogo de experimentos y resultados](federated/results/README.md) · [Registros de la validación de diez épocas](documentacion/informe_final/evidence/S1/README.md)

| Comparación | Resultado observado |
|---|---|
| CNN centralizada, FedAvg y FedProx | Con 150 imágenes de entrenamiento por clase, tres semillas y Dirichlet α = 0.5, la exactitud media en test fue 51.54 %, 14.91 % y 15.85 %, respectivamente. |
| HTTP fijo y rotativo | Los pesos finales coincidieron en los nueve pares. En el ensayo de caída, ambas variantes abortaron la ronda 2 y conservaron la versión 1. |
| RabbitMQ sobre Wi‑Fi | La Raspberry Pi coordinó ocho rondas confirmadas durante la validación de diez épocas locales. Los ensayos de espera inicial y de plazo de ronda confirmaron cero rondas. |
| PlantDoc y LeafLab | Los tres modelos de 150 imágenes por clase promediaron 4.10 % en PlantDoc. La mediana de inferencia de LeafLab en la Pi fue 7.20 ms en la validación final. |

## Punto de entrada de cada experimento

| Experimento | Archivo o módulo inicial | Qué hace |
|---|---|---|
| FedAvg y FedProx con 60, 100 y 150 imágenes por clase | [run_replicates.py](federated/experiments/run_replicates.py) | Prepara corridas emparejadas y ejecuta el entrenamiento local de las granjas en secuencia. |
| CNN centralizada | [run_pooled_replicate_baseline.py](federated/experiments/run_pooled_replicate_baseline.py) | Entrena una CNN por semilla con el conjunto seleccionado completo y conserva el mismo holdout. |
| Peso por muestra e igual por granja | [run_aggregation_matrix.py](federated/experiments/run_aggregation_matrix.py) | Empareja resultados de FedAvg ponderado con las corridas de peso igual. |
| HTTP fijo y rotativo | [run_architecture_matrix.py](federated/experiments/run_architecture_matrix.py) | Lanza procesos independientes y coteja los pesos finales bajo la misma configuración. |
| Caída de una granja por HTTP | [run_dropout_comparison.py](federated/experiments/run_dropout_comparison.py) | Inyecta la misma falla en ambos modos y verifica la versión que queda guardada. |
| RabbitMQ local | [servidor](servidor/README.md) y [clientes](clientes/README.md) | Arranca un coordinador y tres procesos de granja que intercambian pesos por AMQP. |
| RabbitMQ entre Pi y Windows | [run_pi_lan_experiment.py](servidor/operacion/run_pi_lan_experiment.py) | Ejecuta el coordinador sobre la Pi y los workers en Windows. Registra quórum, plazos y resultados. |
| Agregación jerárquica | [prepare_data.py](federated/data_prep/prepare_data.py) y [run_experiment.py](federated/learning/run_experiment.py) | Prepara los manifiestos y simula la agregación primero por región y luego globalmente. |
| Anillo dirigido | [run_gossip_ring.py](federated/experiments/run_gossip_ring.py) | Simula en memoria la mezcla de pesos entre granjas vecinas. |
| Evaluación externa | [download_plantdoc_test.py](federated/external_validation/download_plantdoc_test.py) y [evaluate_plantdoc.py](federated/external_validation/evaluate_plantdoc.py) | Verifica las imágenes de PlantDoc y evalúa los checkpoints congelados en 236 fotos. |
| Inferencia LeafLab | [package_farm_model.py](federated/edge/package_farm_model.py) y [benchmark_farm_device.py](federated/edge/benchmark_farm_device.py) | Empaqueta el modelo y mide la latencia de la misma ruta de inferencia en cada dispositivo. |

## Cómo está organizado el código

| Componente | Responsabilidad |
|---|---|
| [Preparación de datos](federated/data_prep/) | Audita archivos por SHA-256, separa entrenamiento, validación y test, y escribe las asignaciones a granjas. |
| [Entrenamiento](federated/learning/) | Define LeafCNN, actualizaciones locales, las reglas de agregación, las métricas y el guardado de modelos. |
| [Comunicación](federated/communication/) | Serializa tensores, implementa el coordinador y los workers de RabbitMQ, y gestiona los modos HTTP fijo y rotativo. |
| [Monitoreo](federated/monitoring/) | Sirve el dashboard de estados en vivo y resultados históricos. |
| [Inferencia local](federated/edge/) | Empaqueta, verifica y carga el modelo de LeafLab para predecir sobre una foto. |
| [Análisis](federated/analysis/) y [pruebas](federated/tests/) | Resume corridas, comprueba sus comparaciones y prueba los contratos del sistema. |

La [referencia por archivo, clase y función](documentacion/guia_tecnica/REFERENCIA_PYTHON.md) amplía este mapa. El [mapa del proyecto](federated/PROJECT_MAP.md) enlaza los artefactos que respaldan cada resultado.

## Ejecutar después de clonar

Desde la raíz del repositorio, en PowerShell:

```powershell
python -m venv venv
$py = '.\venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py -m unittest discover -s federated/tests -v
```

Para abrir el [dashboard de resultados guardados](http://127.0.0.1:8769/) y [LeafLab](http://127.0.0.1:8780/), ejecuta cada servicio en una terminal:

```powershell
& .\venv\Scripts\python.exe -m federated.monitoring.dashboard_server --results federated/results --port 8769
& .\venv\Scripts\python.exe -m federated.edge.farm_app
```

El repositorio incluye el modelo empaquetado de LeafLab, el código, las configuraciones, los manifiestos y los resultados de referencia. Para volver a entrenar, coloca tu copia del conjunto de imágenes en `dataset/` y revisa la [preparación de datos](federated/README.md). Las [instrucciones para RabbitMQ](servidor/README.md) cubren Docker, el coordinador y las terminales de las tres granjas. Los checkpoints intermedios y los resultados nuevos se generan en el equipo que ejecuta cada corrida.
