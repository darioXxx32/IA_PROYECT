# Entender FarmFL desde cero

FarmFL estudia cómo entrenar una red que reconoce clases de hojas cuando tres granjas tienen proporciones de enfermedades distintas. También estudia cómo se comunican las granjas, quién combina sus modelos y qué pasa cuando una deja de responder. El sistema incluye un dashboard de seguimiento y LeafLab, una aplicación local que usa un modelo previamente entrenado.

Para seguir el código archivo por archivo, abre la [referencia de módulos, clases y funciones](REFERENCIA_PYTHON.md). Allí aparecen las rutas actuales, incluidas las funciones internas que reciben mensajes y las pruebas.

## 1. Las tres cosas que conviene distinguir

| Concepto | Ejemplo del proyecto |
|---|---|
| **Datos** | Una foto y su etiqueta, por ejemplo `Apple___Apple_scab`. |
| **Modelo** | La CNN y sus pesos. Los pesos son números que cambian al entrenar. Dada una foto, la CNN produce una puntuación para cada clase. |
| **Protocolo** | Las reglas que dicen quién envía esos pesos, cómo se reconoce la ronda, quién acepta la actualización y cuándo se guarda el nuevo modelo. |

Una **granja** es un proceso que representa a un participante con su propia lista de imágenes y su copia local de la CNN. En los ensayos en una PC, tres procesos compartieron la computadora. En la prueba por Wi-Fi, la Raspberry Pi ejecutó el coordinador y RabbitMQ, y los tres procesos de granja se ejecutaron en Windows. En el entrenamiento federado pasan pesos y metadatos por la red. Las imágenes de entrenamiento las abre cada trabajador en su equipo.

```text
dataset/ → manifiestos JSON → índices de cada granja → entrenamiento local
                                    ↑                        ↓
                           pesos globales iniciales     pesos locales
                                    ↑                        ↓
                            siguiente ronda ← coordinador/agregador
                                                       ↓
                                     checkpoints + métricas → dashboard

LeafLab sigue otro camino: foto elegida → modelo empaquetado → tres etiquetas.
```

## 2. Qué hay en la raíz y sus subcarpetas

| Carpeta o archivo | Para qué lo abrimos |
|---|---|
| [`dataset/`](../../../dataset/) | Contiene las imágenes originales agrupadas por clase. Los JSON guardan rutas hacia estas fotos. |
| [`servidor/`](../../../servidor/README.md) | Punto de entrada del coordinador fijo en RabbitMQ. `__main__.py` establece los valores iniciales y llama al coordinador del paquete federado. |
| [`servidor/operacion/`](../../../servidor/operacion/README.md) | Configuraciones de ejecución, preparación, inicio de RabbitMQ, pruebas y reproducción LAN. Sus resultados históricos de operación están en `results/`. |
| [`clientes/`](../../../clientes/README.md) | Punto de entrada para iniciar una granja. El parámetro `--farm` identifica qué índices debe leer y qué cola debe escuchar. |
| [`federated/`](../../../federated/PROJECT_MAP.md) | Código que hace el trabajo. Se divide por función en la tabla de abajo. |
| [`documentacion/`](../../../documentacion/README.md) | `informe_final/` guarda el artículo, el ZIP y la plantilla MDPI. `guia_defensa_bilingue/` prepara la exposición desde el artículo. `guia_tecnica/` guarda la guía operativa y este material de estudio. |
| `venv/` y `requirements.txt` | El entorno local de Python y la lista de dependencias. El archivo de requisitos de la raíz incluye el de `federated/`. |
| `.git/` y `.gitignore` | Historial local de Git y reglas para excluir salidas generadas, cachés y entornos. |

### Subcarpetas de `federated/`

| Subcarpeta | Flujo que atiende |
|---|---|
| `data_prep/` | Audita el dataset, genera la división reproducible y convierte cada foto seleccionada en un tensor. |
| `learning/` | Define la CNN, entrena, evalúa, agrega pesos y guarda checkpoints. |
| `communication/rabbitmq/` | Coordinador fijo y granjas que intercambian mensajes mediante el broker RabbitMQ. |
| `communication/http/` | Coordinador fijo que llama a servidores HTTP levantados por cada granja. |
| `communication/rotating/` | Servidor HTTP por granja, con agregador de turno y control de versiones. |
| `communication/serialization.py` | Formato que permite enviar tensores como bytes por AMQP o HTTP. |
| `monitoring/` | Estados en vivo, lectura de resultados y dashboard en `dashboard_web/`. |
| `edge/` | Contiene LeafLab, el empaquetado del modelo y las mediciones de inferencia. La interfaz está en `farm_app_web/`. |
| `experiments/` | Lanza corridas cortas y matrices, casos de fallo y el anillo simulado. |
| `analysis/` | Lee corridas guardadas para compararlas y producir tablas, diagnósticos y figuras. |
| `external_validation/` | Descarga el conjunto de prueba de PlantDoc y evalúa modelos entrenados previamente. |
| `configs/` | Parámetros por defecto y configuraciones con nombre para cada propósito. |
| `tests/` | Pruebas automatizadas de datos, modelo, transporte, fallos y aplicaciones. |
| `results/` | Evidencia de investigación, separada por familia, semilla y escenario. |

En el directorio base, `PROJECT_MAP.md` orienta sobre el código. `README.md` reúne los comandos de reproducción, `REPORT.md` explica el análisis, `LIVE_DASHBOARD.md` detalla los estados en vivo, `FARM_APP_PLAN.md` describe LeafLab, y `VALIDATION_PLAN.md` y `FINALIZATION_CHECKLIST.md` registran el alcance y las comprobaciones. `FINAL_RELEASE_MANIFEST.json` guarda una lista seleccionada de archivos con su tamaño y SHA-256. Sirve para comprobar si los archivos de la entrega coinciden con el inventario que se verificó.

En `servidor/operacion/results/` encontrarás `local/` para la verificación secuencial, `rabbitmq/` para los manifiestos y la corrida con tres granjas, `rabbitmq-dropout/` para la corrida parcial y `evidence/` para los logs y el resumen de ambas. En investigación, el [catálogo de resultados](../../../federated/results/README.md) identifica las carpetas por propósito. Dentro de una matriz, `configs/` guarda los ajustes de cada réplica, y los directorios `<partición>/seed-<número>/` guardan datos y resultados de una combinación.

En documentación, cada `.tex` es el archivo editable y cada `.pdf` es el documento compilado. `informe_final/Definitions/` contiene la clase `mdpi.cls`, estilos de bibliografía y recursos de la plantilla. Las capturas se guardan en `informe_final/evidence/dashboard-captures/`. `guia_tecnica/figures/` guarda la figura que inserta la guía técnica.

### Configuraciones y scripts que se ven en el explorador

| Archivo | Uso |
|---|---|
| `federated/configs/config.json` | Ajustes iniciales del ensayo local. Las salidas se escriben en `federated/results/local-run/`. |
| `config-dedup-pilot-alpha05.json` | Prepara una división sin duplicados entre conjuntos. También sirve de base para generar réplicas. |
| `config-aggregation-comparison.json` | Comparación pequeña de centralizado y dos formas de combinar las actualizaciones en una partición. |
| `config-architecture-smoke.json` y `config-http-validation.json` | Ajustes de los ensayos de comparación de arquitecturas y de la prueba HTTP fija, respectivamente. |
| `config-topology-validation.json` | Configuración que activa el ensayo jerárquico con gateways simulados. |
| `config-worker-validation.json` | Ensayo de workers RabbitMQ con una muestra pequeña y varias rondas. |
| `servidor/operacion/config-rabbitmq.json` | Perfil que cargan `python -m servidor` y `python -m clientes`. El directorio de entrada es `servidor/operacion/results/rabbitmq/data/`. |
| `servidor/operacion/config-local.json` | Perfil de verificación de una ronda en un proceso. Ejecuta centralizado, FedAvg y FedProx con IID. |
| `prepare_data.ps1` | Desde `servidor/operacion/`, ejecuta el preparador para los dos perfiles operativos. |
| `start_broker.ps1` | Inicia el contenedor RabbitMQ de la ejecución local y comprueba que esté listo. |
| `run_unit_tests.ps1` | Entra a la raíz y ejecuta las pruebas de `federated/tests/`. |
| `run_pi_lan_experiment.py` | Orquesta los ensayos Pi–Windows por SSH y reúne los resultados. Comprueba la configuración y las huellas de los manifiestos antes de arrancar. |

En Python, `python -m servidor` ejecuta `servidor/__main__.py`. Un `__init__.py` identifica un paquete. Los de este proyecto contienen documentación breve del paquete. `main()` es la entrada de un script, y una función cuyo nombre empieza con `_` normalmente es una ayuda interna del propio módulo.

## 3. Desde el dataset hasta una granja

### Paso 1. Inventario y separación de fotos

La auditoría completa contó **61.486 imágenes legibles en 39 clases**. Las clases incluyen enfermedades, hojas sanas y la etiqueta de fondo. `audit_dataset.py` verificó los archivos y agrupó por SHA-256 las copias con el mismo contenido. Encontró **190 grupos de duplicados exactos** que incluían **402 archivos**. Dos fotos visualmente similares, o una copia recortada o recomprimida, pueden tener huellas distintas.

`prepare_data.py` mezcla los archivos de cada clase con `split_seed` y forma candidatos para entrenamiento, validación y prueba. Reúne las copias exactas dentro de un solo conjunto y aplica los límites por clase. El fichero de auditoría entra como `duplicate_groups_file`. La validación sirve para observar el progreso y ajustar la calibración cuando corresponde. El conjunto de prueba se reserva para calcular las métricas finales. [Auditoría completa](../../../federated/results/dataset_audit_full.json) · [Preparador](../../../federated/data_prep/prepare_data.py#L34)

| Configuración | Entrenamiento por clase | Entrenamiento total | Validación | Prueba |
|---|---:|---:|---:|---:|
| Operación RabbitMQ | 12 | 468 | 195 | 195 |
| Estudio de 60 | 60 | 2.340 | 780 | 780 |
| Estudio de 100 | 100 | 3.900 | 780 | 780 |
| Estudio de 150 | 150 | 5.850 | 780 | 780 |

La corrida mayor selecciona 190 imágenes por clase entre los tres conjuntos. Las matrices de 60, 100 y 150 usan **las mismas fotos de validación y prueba**. La primera semilla controla qué fotos entran a cada conjunto. `partition_seed` controla el reparto entre granjas, y `seed` controla la inicialización y el azar del entrenamiento. En las réplicas se mantiene fija la separación y se varían la semilla de entrenamiento y la de partición.

### Paso 2. Reparto del entrenamiento

`train.json` ya está definido antes de aplicar Dirichlet. Para cada etiqueta, el preparador asigna las posiciones de ese JSON a tres listas. Las tres listas juntas cubren todas las posiciones de entrenamiento una vez.

| Partición | Regla por etiqueta |
|---|---|
| `iid` | Reparte la clase lo más cerca posible de un tercio por granja. |
| `dirichlet_alpha_1.0` | Sortea tres proporciones que suman 1, una para cada granja. |
| `dirichlet_alpha_0.5` | Aplica el mismo sorteo con un parámetro que favorece proporciones más concentradas. |
| `dominant_85_7.5` | Una granja recibe alrededor del 85 % de esa clase. Las otras reciben alrededor del 7,5 % cada una. La dominante cambia con la etiqueta. |

Primero se multiplica cada proporción por la cantidad de imágenes de la etiqueta. Se toman las partes enteras y se reparten las unidades que falten a las fracciones mayores. Esto se construye una vez al preparar cada partición. En la corrida de 150 con `seed-20261108`, las 150 fotos de Apple Scab quedaron **0 / 1 / 149** en el reparto con α = 0,5. El conjunto global de entrenamiento sigue balanceado por etiqueta y las granjas ven mezclas distintas. Ese es el **non-IID** simulado que estudia el proyecto. [Partición de la corrida](../../../federated/results/expanded-budget-150-alpha05/dirichlet_alpha_0.5/seed-20261108/data/partition-dirichlet_alpha_0.5.json) · [Distribución Dirichlet de NumPy](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.dirichlet.html)

### Paso 3. Leer un JSON sin confundirse

JSON es texto estructurado. `{ }` contiene campos con sus nombres. `[ ]` es una lista y conserva el orden. Un número sin comillas es numérico. `true`, `false` y `null` representan valores booleanos y ausencia de valor. La ruta, el ID de granja y el nombre de la clase son cadenas entre comillas.

El siguiente objeto corresponde a la posición 0 de `train.json` en la corrida de 150.

```json
{
  "path": "Apple___Apple_scab/image (933).JPG",
  "label": 0,
  "class_name": "Apple___Apple_scab"
}
```

El **índice 0** identifica una foto por su posición en la lista. El **label 0** identifica la clase, por lo que se repite en todas las fotos de Apple Scab. `path` se concatena con `dataset/` para abrir el JPG.

El documento de partición tiene una lista `clients`. Cada objeto incluye `client_id`, `sample_count`, `class_counts`, `train_indices` y `test_indices`. En la misma corrida, la primera posición de `farm-1.train_indices` es **4007**. El cargador busca `train.json[4007]` y abre `Squash___Powdery_mildew/image (615).JPG`. Con `test_indices` la búsqueda se hace en **`test.json`**. Esas porciones del test se usan para métricas por granja simulada. El modelo global también se evalúa sobre el test completo. [Manifiesto de entrenamiento](../../../federated/results/expanded-budget-150-alpha05/dirichlet_alpha_0.5/seed-20261108/data/train.json) · [Cargador](../../../federated/data_prep/data.py#L13)

### Otros archivos de datos y resultados

| Archivo | Lectura práctica |
|---|---|
| `config*.json` | Parámetros que recibe un programa. `dataset` es la raíz de fotos, `output_dir` indica dónde preparar datos, `partition` selecciona un reparto y `rounds`, `local_epochs`, `batch_size`, `learning_rate` y `fedprox_mu` indican cómo entrenar. El coordinador puede recibir opciones de ejecución además del JSON. |
| `train.json`, `validation.json`, `test.json` | Listas de fotos y etiquetas separadas por propósito. |
| `data/summary.json` | Orden de etiquetas, semillas, tamaños, conteos por granja y política de duplicados. |
| `data/partition-*.json` | Distintas formas de repartir la misma lista. Cada corrida lee el archivo que corresponde a su configuración. |
| `plan.json`, `configs/`, `progress.json` | Guardan las combinaciones por correr, su configuración específica y, donde aplica, el progreso de la matriz. |
| `experiment_results.json` | En el runner local, `models` contiene una entrada por método. `rounds[].validation` contiene métricas del modelo agregado de esa ronda, y `global_test` contiene la evaluación final. |
| `fedavg-<partición>-<run_id>.json`, `http-*.json`, `rotating-*.json` | Resultado de una corrida con mensajes reales. Busca `rounds`, `participants`, `sample_count`, `global_test` y el contador de comunicación. Cada transporte define su alcance de bytes. |
| `replicate-summary.json`, `extended-diagnostics.json`, `*.csv`, `*.svg` | Resultados derivados de varias corridas. El CSV se abre como tabla y el SVG como figura. |
| `.pt`, `.ckpt` | Tensores guardados por PyTorch. En estas corridas, el `.pt` final suele guardar el estado del modelo. Un checkpoint añade datos como ronda, arquitectura, configuración y, en varios casos, el estado del optimizador. |
| `metadata.json` de LeafLab | Orden de etiquetas, dimensiones, temperatura, versión, hash del modelo y métricas del paquete. |
| `live/coordinator.json` y `live/workers/farm-*.json` | Instantáneas del estado de procesos. Se actualizan a lo largo de la ejecución y tienen un plazo de frescura. |
| `REPORT.md`, `logs/` y capturas | Interpretación, registro de consola y evidencia visual. Los registros antiguos conservan los nombres y rutas que tenían el día de la corrida. |

## 4. Qué aprende la CNN y quién modifica los pesos

La CNN recibe un lote de imágenes con forma `[B, 3, 48, 48]`. El cargador abre cada imagen con Pillow, convierte a RGB, redimensiona a 48 × 48 y divide los píxeles por 255. La primera convolución aprende patrones de píxeles cercanos. Las capas siguientes combinan esos patrones. En `leaf_cnn`, los canales de las tres convoluciones son **16, 32 y 48**. Las primeras dos reducciones MaxPool transforman 48 en 24 y 24 en 12. El promedio adaptativo lleva cada canal a un valor. Una capa lineal produce un *logit* por clase. `leaf_cnn_wide` duplica los canales. Para promediar estados, las granjas de una ronda deben compartir arquitectura, formas de tensores y orden de etiquetas. [Modelo](../../../federated/learning/model.py)

Un **batch** es un grupo de fotos procesadas juntas. Una **época local** es un recorrido por la lista de entrenamiento de una granja. Una **ronda federada** comprende la recepción de un modelo, el trabajo local y la combinación de actualizaciones. En las matrices principales usamos 20 rondas y una época local por ronda. La pérdida base es entropía cruzada, que penaliza dar poca puntuación a la clase correcta. Durante el entrenamiento, la propagación hacia atrás calcula los gradientes y **Adam** modifica los pesos dentro de cada granja. [Entrenamiento local](../../../federated/learning/run_experiment.py#L67)

### Centralizado, FedAvg y FedProx

En el **centralizado**, un solo entrenador usa toda la lista `train.json` seleccionada. Sirve como referencia con acceso conjunto a los datos. En el **federado**, cada granja parte de la misma versión global y entrena con su propio subconjunto. Un agregador combina lo que recibió para obtener la versión siguiente. [Baseline y runner federado](../../../federated/learning/run_experiment.py)

**FedAvg ponderado.** Si S es el conjunto de granjas aceptadas, n_k es cuántas fotos representa la granja k, y w_k son sus pesos al terminar de entrenar, el nuevo modelo es la suma de cada w_k multiplicado por n_k dividido para la suma de n de las granjas aceptadas. Si Farm 1 trae 40 ejemplos y Farm 2 trae 60, sus pesos pesan 40 % y 60 %, respectivamente. La regla **`equal_client`** asignaría 50 % a cada granja. Así podemos probar por separado si dar más peso a quien tiene más imágenes ayuda en este reparto. [Agregación del proyecto](../../../federated/learning/aggregation.py) · [FedAvg, McMahan et al.](https://proceedings.mlr.press/v54/mcmahan17a.html)

**FedProx.** La granja sigue usando la pérdida de clasificación y agrega `(μ / 2) × ||w_local − w_global_inicial||²`. Si los pesos locales se alejan, aumenta ese término y su gradiente empuja en dirección al punto de partida. `μ` regula cuánto pesa esa presión. En la matriz principal usamos 0,01. El agregador puede seguir haciendo el mismo promedio ponderado. La comparación permite ver qué ocurre con el desempeño, condicionado al reparto y al entrenamiento usados. [FedProx, Li et al.](https://proceedings.mlsys.org/paper_files/paper/2020/hash/1f5fe83998a09396ebe6477d9475ba0c-Abstract.html)

El **client drift** describe el alejamiento de una actualización local respecto al punto de partida compartido. FedProx usa la distancia cuadrática durante el entrenamiento. El proyecto guarda checkpoints y métricas, incluido el **recall por etiqueta** del modelo evaluado. La revisión de los resultados confirmó que el drift por etiqueta no se registró como una métrica experimental independiente.

La **agregación jerárquica** combina primero las granjas que pertenecen a un gateway y luego combina gateways ponderando por los datos que representan. Puede dar el mismo promedio que una sola reducción ponderada si cada grupo conserva su número de ejemplos. Aquí esa ruta se ejecutó dentro de un proceso de simulación. [Ensayo de topología](../../../federated/results/topology-validation/experiment_results.json)

## 5. Qué viaja por RabbitMQ en una ronda

1. El coordinador carga la configuración, los manifiestos y el modelo inicial. Si se configuró la espera de arranque, reúne mensajes de granjas listas y compatibles.
2. Envía un **FitIns** a cada granja invitada. El mensaje incluye `run_id`, `round`, `model_version`, `farm_id`, arquitectura, partición, método, tasa de aprendizaje, épocas locales y los tensores del modelo compartido.
3. Cada granja comprueba que la instrucción le corresponde, carga los pesos del mensaje y entrena sobre sus índices locales. Guarda el estado local.
4. La granja devuelve un **FitRes** con la identidad de la ronda, su `sample_count`, métricas locales y sus tensores entrenados. RabbitMQ transporta el mensaje. El coordinador verifica identidad y evita contar dos respuestas de la misma granja.
5. Al alcanzar el **quórum**, el coordinador agrega las respuestas aceptadas y guarda el checkpoint global. Si el plazo vence con menos respuestas válidas que el quórum, la ronda termina con un error. La salida final contiene las métricas de prueba y los bytes de aplicación contabilizados.

En la ronda 1, `model_version: 0` identifica el estado inicial. Al confirmarla se guarda la versión 1, que sería el punto de partida de la ronda 2. `run_id` distingue sesiones diferentes y protege de aceptar una respuesta que pertenece a otra corrida. [Coordinador RabbitMQ](../../../federated/communication/rabbitmq/rabbitmq_coordinator.py#L124) · [Código de la granja](../../../federated/communication/rabbitmq/rabbitmq_worker.py#L89)

### Broker, colas y confirmaciones

- **RabbitMQ** es el middleware. Recibe mensajes de un proceso y los encamina a la cola que corresponda. El **coordinador** ejecuta el protocolo de ronda y toma la decisión de agregar.
- **Exchange directo `fl.final.control`.** Cada orden usa la granja como llave de enrutamiento y llega a `fl.final.command.<farm>`.
- **Exchange de tópicos `fl.final.updates`.** Los trabajadores publican los resultados de ronda. El coordinador los recibe en una cola temporal.
- **Exchange de tópicos `fl.final.status`.** Lleva estado de las granjas para el arranque y el seguimiento.
- **Confirmación y ACK.** La confirmación del publicador indica que el broker recibió la publicación. El ACK de consumo informa que el receptor terminó de manejar el mensaje. La aceptación de una actualización en la ronda es otra decisión, tomada por el coordinador.
- **Serialización.** El formato compartido envía cuatro bytes con la longitud del JSON, el JSON de metadatos y los tensores comprimidos en NPZ. Al leer NPZ se usa `allow_pickle=False`. Un SHA-256, si aparece en un artefacto, identifica contenido para comprobar integridad.

Hay dos plazos. **Espera de arranque** mide cuánto damos para que un número de granjas compatibles esté listo. **Plazo de la ronda** comienza al enviar el trabajo y limita la espera de actualizaciones. En la alternativa de quórum 2, el ensayo omitió intencionalmente la granja 3. Con las dos respuestas válidas, quedó una ronda parcial. La implementación opera con un coordinador por host virtual. Los experimentos de fallo se enfocan en trabajadores y la versión de la ronda, con un solo coordinador activo. [Evidencia LAN y timeouts](../../../federated/results/raspberry-pi-lan/REPORT.md)

## 6. Qué cambia con HTTP fijo, rotación y anillo

| Modo | Quién lleva el estado de la ronda | Cómo circulan los pesos |
|---|---|---|
| Centralizado | Un entrenador | Procesa los datos agrupados dentro de una sola ejecución. |
| Federado secuencial | `run_experiment.py` simula el coordinador y las granjas | Recorre las granjas en el mismo proceso y combina sus estados en memoria. |
| RabbitMQ fijo | Coordinador fijo | Pika y RabbitMQ transportan FitIns/FitRes. Admite el quórum configurado. |
| HTTP fijo | Coordinador fijo | El coordinador consulta `GET /health` y llama a `POST /fit` en cada granja. Cada granja devuelve su estado en la respuesta HTTP. Se requieren las granjas convocadas en el ensayo. |
| HTTP rotativo | Granja elegida por orden fijo para esa ronda | La granja de turno entrena y reúne resultados, envía `/commit` y transfiere el modelo a la siguiente granja mediante `/aggregate-round`. |
| Anillo | Cada granja conserva su propio modelo | Simula en memoria que cada granja envía al sucesor y mezcla su modelo con el del predecesor en partes iguales. |

En el rotativo el cálculo del turno es **(ronda − 1) módulo número de granjas**. Para tres granjas el orden es Farm 1, Farm 2, Farm 3 y Farm 1 otra vez. El lanzador entrega la primera orden y recoge la evidencia al terminar. Los siguientes relevos se hacen entre granjas. Todas siguen un orden ya acordado. El código verifica versiones y puede reconocer la repetición exacta de un commit. La tolerancia evaluada fue conservar la última versión confirmada ante una caída de trabajador. [Protocolo rotativo](../../../federated/communication/rotating/rotating_protocol.py) · [Nodo rotativo](../../../federated/communication/rotating/rotating_node.py#L184)

En el anillo se usan **estados de la misma ronda** para toda la mezcla. Actualizar Farm 1 y luego usar inmediatamente ese nuevo estado en Farm 2 cambiaría el algoritmo. El runner forma una instantánea, aplica la mezcla y recién entonces registra la nueva versión. El desacuerdo RMS del anillo compara parámetros de vecinos, que es una medición distinta del recall de una clase. [Mezcla de anillo](../../../federated/experiments/gossip_ring.py)

## 7. Cómo interpretar métricas sin confundirlas

| Métrica | Pregunta que responde |
|---|---|
| Accuracy | De todas las fotos, ¿cuántas clasificó correctamente? |
| Recall de una etiqueta | De las fotos que **sí eran de esa clase**, ¿cuántas reconoció? Si acertó 4 de 20, el recall es 20 %. |
| Precision de una etiqueta | De las fotos que **predijo como esa clase**, ¿cuántas eran realmente de ella? |
| Macro-F1 | ¿Cómo rinden las clases si cada clase presente pesa igual? Para cada etiqueta combina precision y recall con una media armónica y luego promedia por clase. |
| Pérdida | ¿Cuánto penaliza el objetivo las puntuaciones del modelo? En entrenamiento FedProx incluye su término proximal. |
| Estabilidad SΔacc | ¿Cuánto varían los cambios consecutivos de accuracy de validación? Una curva plana puede dar 0 incluso si su accuracy es baja. |
| Jensen–Shannon y entropía | ¿Cuán distintas son las mezclas de etiquetas entre granjas y cuán concentrada está cada mezcla? Describen el reparto preparado. |
| ECE | ¿Se corresponden los niveles de confianza con las fracciones de aciertos? Compara ambos valores dentro de grupos de confianza. |
| Bytes y tiempo | ¿Cuántos bytes contó el programa y cuánto tardó el tramo medido? Los contadores publicados excluyen las cabeceras y las retransmisiones de red según el protocolo. |

Las filas de una **matriz de confusión** representan la clase real y las columnas la predicción. La diagonal son los aciertos. Se guarda un vector de recall y otro de soporte en ese mismo orden de etiquetas. En los estudios de 60, 100 y 150 hay 20 fotos de prueba por etiqueta. En la semilla 20261108 del estudio de 150, *Potato Early Blight* tuvo 2 de 20 con FedAvg y 4 de 20 con FedProx. La media del CSV resume varias semillas y se interpreta junto con el soporte y la dispersión. [Cálculo de métricas](../../../federated/learning/metrics.py) · [CSV por clase](../../../federated/results/expanded-budget-150-alpha05/per-class-recall.csv)

Para leer **SΔacc**, imagina tres rondas con accuracy de 20 %, 22 % y 20 %. Los cambios son +2 y −2 puntos porcentuales. Su desviación es 2 puntos. La métrica refleja la variación de los cambios y puedes leerla junto con el nivel de precisión alcanzado.

Para medir **generalización**, se mantienen separadas las fotos locales de prueba y PlantDoc. Los modelos de PlantDoc se evaluaron directamente sobre 236 fotos de un conjunto externo de 27 etiquetas mapeadas a las clases locales. Los tres modelos eran centralizados, entrenados con el presupuesto de 150 imágenes por clase del estudio local. El resultado da evidencia de la caída de desempeño al cambiar de conjunto. [Evaluación PlantDoc](../../../federated/results/external-validation/plantdoc/REPORT.md)

## 8. Dashboard y LeafLab

El **dashboard** llama a `/api/data` para leer resultados guardados y a `/api/live` para leer estados frescos de procesos. En Windows, los puntos de entrada `servidor` y `clientes` guardan sus nuevos resultados y estados bajo `servidor/results/`. Los ensayos guardados de operación están bajo `servidor/operacion/results/` y las matrices de investigación bajo `federated/results/`. Elige la raíz de resultados según lo que quieras mostrar.

`live_status.py` escribe primero un archivo temporal y luego reemplaza la instantánea. Un proceso puede aparecer conectándose, listo y esperando ronda, entrenando, publicando, recolectando o finalizado según su rol. Un heartbeat fresco indica que el proceso emite actualizaciones. El historial de una ronda guarda su quórum aunque después se cierren las granjas. Cada interfaz web contiene `index.html` para estructura, `styles.css` para presentación y `app.js` para datos e interacción. [API del dashboard](../../../federated/monitoring/dashboard_server.py#L856) · [Guía en vivo](../../../federated/LIVE_DASHBOARD.md)

**LeafLab** carga el paquete `model.pt` + `metadata.json` del modelo centralizado que fue seleccionado por semilla. Comprueba el SHA-256, procesa una foto en memoria y devuelve tres clases ordenadas. La aplicación aplica **temperature scaling**. Divide todos los logits por una temperatura positiva ajustada con validación y calcula softmax. Esto cambia las probabilidades, manteniendo su orden. El paquete reporta alrededor de **41,03 % de accuracy** en el conjunto de prueba local. El resultado externo de **4,10 %** corresponde a un estudio separado con tres modelos centralizados del presupuesto de 150. La aplicación es un prototipo de investigación. [Paquete de LeafLab](../../../federated/results/repeated-seed/centralized-baseline/farm-app-package/metadata.json) · [Calibración, Guo et al.](https://proceedings.mlr.press/v70/guo17a.html)

La prueba de inferencia en la **Raspberry Pi 4** usó una imagen de prueba por clase y **100 llamadas cronometradas** tras el calentamiento. Registró **7,26 ms de mediana** y **8,01 ms de p95**. Midió desde los bytes de la foto en memoria hasta las tres predicciones. Abrir la imagen desde disco, enviarla por HTTP y dibujar la respuesta en el navegador quedan fuera de esa medición. [Medición completa](../../../federated/results/raspberry-pi-lan/device-benchmark.json)

## 9. Qué experimento se hizo y qué demuestra

Cada fila tiene su propio conjunto de configuraciones y evidencia. Para leer una comparación empieza por el reporte de la carpeta, luego abre el CSV o JSON por semilla y busca el `run_id` si necesitas el log o el checkpoint.

| Experimento | Qué variamos y qué aprendimos | Evidencia |
|---|---|---|
| FedAvg vs. FedProx con 60 imágenes por clase | 3 semillas × 4 repartos. Cada par compartió inicialización, granjas y test. Incluye tres modelos centralizados de referencia. | [60 por clase](../../../federated/results/repeated-seed/centralized-baseline/REPORT.md) |
| Repetición con 100 imágenes por clase | Misma idea, con más datos de entrenamiento y el mismo test. El centralizado promedió 47,52 % de accuracy. | [100 por clase](../../../federated/results/repeated-seed-100train/centralized-baseline/REPORT.md) |
| Piloto de 150 con una semilla | Verificó el presupuesto ampliado antes de ejecutar las réplicas. La cifra de una semilla describe ese piloto. | [Piloto de viabilidad](../../../federated/results/expanded-budget-pilot-150train/REPORT.md) |
| Estudio de 150 imágenes por clase | Tres semillas solo en Dirichlet α = 0,5. Accuracy media: 51,54 % centralizado, 14,91 % FedAvg y 15,85 % FedProx. Las diferencias de los métodos federados varían con la semilla. El intento más amplio quedó documentado aparte. | [Comparación de 150](../../../federated/results/expanded-budget-150-alpha05/centralized-baseline-final/REPORT.md) · [Intento interrumpido](../../../federated/results/expanded-budget-150matrix/ABORTED.md) |
| Peso por muestra frente a peso por granja | 12 pares, tres semillas y cuatro repartos con FedAvg. Coincidieron en el IID balanceado. El mejor promedio varió según el reparto non-IID. | [Matriz de agregación](../../../federated/results/aggregation-matrix/REPORT.md) · [Ensayo de una semilla](../../../federated/results/aggregation-comparison-alpha05/REPORT.md) |
| HTTP fijo vs. rotativo | Pruebas cortas y nueve pares de la matriz. Con las mismas entradas y el mismo orden de agregación, los pesos finales coincidieron tensor por tensor en los nueve pares. El baseline centralizado de esta matriz tiene su propio presupuesto. | [HTTP fijo](../../../federated/results/http-validation/REPORT.md) · [Prueba corta comparativa](../../../federated/results/architecture-comparison/REPORT.md) · [Matriz](../../../federated/results/architecture-matrix-20261121/REPORT.md) |
| Caída de una granja en HTTP | La granja 3 falla en la ronda 2. Fijo y rotativo conservaron la versión 1. Verificaciones adicionales reprodujeron el fallo en las rondas 1 y 3. | [Fallo emparejado](../../../federated/results/dropout-comparison-20261121/REPORT.md) · [Verificación final](../../../federated/results/final-verification.json) |
| RabbitMQ de una PC | Conserva experiencias de mensajería, actualizaciones reales de tres procesos, quórum completo, quórum parcial y resultados visibles en el dashboard. | [Evidencia operativa](../../../servidor/operacion/results/evidence/run-summary.md) · [Validación de workers](../../../federated/results/rabbitmq-worker-validation/) |
| Raspberry Pi por Wi-Fi | Se movieron broker y coordinador a otro equipo. Hubo cuatro corridas exitosas con ocho rondas en total y dos casos de timeout que terminaron sin checkpoint. | [Informe y capturas LAN](../../../federated/results/raspberry-pi-lan/REPORT.md) |
| Jerarquía y anillo | La jerarquía prueba dos niveles de promedio. El anillo simula 12 transferencias dirigidas en cuatro rondas entre tres modelos locales. | [Topología jerárquica](../../../federated/results/topology-validation/) · [Anillo](../../../federated/results/gossip-ring-20261122/REPORT.md) |
| PlantDoc y LeafLab en Pi | PlantDoc mide desempeño al cambiar de conjunto. LeafLab en Pi mide cuánto tarda una inferencia local del paquete elegido. | [PlantDoc](../../../federated/results/external-validation/plantdoc/REPORT.md) · [Tiempos de inferencia](../../../federated/results/raspberry-pi-lan/device-benchmark.json) |

El barrido amplio de `mu` aparece como trabajo incompleto. `run_mu_sweep.py` permite preparar ese diseño. Los resultados cerrados de FedAvg/FedProx se reportan con `mu=0.01`. Los ensayos de una o pocas rondas verifican comunicación y persistencia. Las comparaciones de 20 rondas sostienen el análisis de entrenamiento dentro del dataset seleccionado.

## 10. La primera vez que abras el código

1. Abre [la configuración operativa](../../../servidor/operacion/config-rabbitmq.json) y localiza `dataset`, `output_dir`, `partition`, `rounds` y `local_epochs`.
2. Abre [el resumen de datos operativo](../../../servidor/operacion/results/rabbitmq/data/summary.json). Luego abre la partición y elige un `train_indices` de Farm 1. Búscalo en `train.json`.
3. Abre [el cargador](../../../federated/data_prep/data.py). Sigue la ruta de la foto hasta `__getitem__` y el retorno del tensor y su etiqueta.
4. Abre [el punto de entrada del servidor](../../../servidor/__main__.py) y [el punto de entrada de la granja](../../../clientes/__main__.py). Sigue sus imports y encuentra la instrucción, el entrenamiento y la respuesta.
5. Abre [un resultado real de RabbitMQ](../../../servidor/operacion/results/rabbitmq/fedavg-dirichlet_alpha_0.5-61411fd9ecf7.json). Verifica los tres participantes, las 468 muestras y la ronda 1 guardada.
6. Abre [el informe final](../../Informes/informe_final/FINAL_RESULTS_REPORT.pdf) cuando ya puedas explicar la ronda de punta a punta. El [catálogo de funciones](REFERENCIA_PYTHON.md) sirve para revisar el módulo cuyo comportamiento quieras estudiar ese día.

### Comandos principales

Desde la raíz, con Docker Desktop activo, inicia el broker. Si te faltan los manifiestos, prepara primero los datos. La [guía de operación](../../../servidor/operacion/README.md) explica la preparación y el montaje por Wi-Fi.

```powershell
powershell -ExecutionPolicy Bypass -File .\servidor\operacion\prepare_data.ps1
powershell -ExecutionPolicy Bypass -File .\servidor\operacion\start_broker.ps1
```

Para ejecutar todo en una PC Windows, en **cada terminal** del coordinador o de una granja carga los valores del broker local.

```powershell
$env:RABBITMQ_HOST = '127.0.0.1'
$env:RABBITMQ_PORT = '5673'
```

Después ejecuta un proceso en cada terminal.

```powershell
& .\venv\Scripts\python.exe -m servidor
& .\venv\Scripts\python.exe -m clientes --farm farm-1
& .\venv\Scripts\python.exe -m clientes --farm farm-2
& .\venv\Scripts\python.exe -m clientes --farm farm-3
& .\venv\Scripts\python.exe -m federated.monitoring.dashboard_server --results servidor/results --port 8769
& .\venv\Scripts\python.exe -m federated.edge.farm_app
```

Cada línea de proceso se inicia en su propia terminal. El monitor de esa corrida se abre en `http://127.0.0.1:8769`. LeafLab usa `http://127.0.0.1:8780`. La configuración de la Raspberry y el broker Wi-Fi está en la [guía del servidor](../../../servidor/README.md).

## 11. Cómo explicarlo en la defensa

**¿Qué problema investigamos?** Estudiamos el efecto de repartir etiquetas de forma desigual y de cambiar la manera de coordinar la misma tarea de entrenamiento.

**¿Qué aportamos?** Implementamos y comparamos un coordinador fijo y un agregador rotativo con entradas emparejadas. Registramos pesos finales, tamaños de mensajes, comportamiento ante caídas y una prueba de mensajería entre Windows y Raspberry Pi.

**¿Dónde se entrena?** Cada granja entrena con sus índices locales y el modelo global recibido. El agregador combina tensores y guarda la nueva versión.

**¿Por qué medir recall por clase?** La accuracy global puede ocultar etiquetas que el modelo rara vez reconoce. El recall muestra cuántos casos reales de cada etiqueta acertamos.

**¿Qué se puede afirmar de LeafLab?** El paquete funciona como prototipo local y se midió su tiempo de inferencia en la Pi. La evaluación de PlantDoc revela una fuerte caída de desempeño al cambiar de conjunto y limita el alcance agronómico del estudio.
