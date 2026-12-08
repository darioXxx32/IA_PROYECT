# Comandos de clase para los ocho experimentos

Estos pasos usan PowerShell desde la raíz del proyecto. Hay nueve pasos de clase porque el entrenamiento centralizado de referencia se ejecuta aparte de FedAvg y FedProx. Ambos se ven en la misma ficha. Las corridas cortas usan el dataset existente y un presupuesto pequeño. Las fichas también incluyen la evidencia de las matrices del informe.

[Grabaciones de reproducibilidad en Google Drive](https://drive.google.com/drive/folders/1j6hI72FxRhjFumkT9oBf2rmdwaRQbynk?usp=sharing)

## Preparación común

Pega este bloque en cada terminal de Windows que abras. Usa la ruta de tu copia si es distinta.

```powershell
# Abre PowerShell en la raíz del repositorio IA_PROYECT.
$py = '.\venv\Scripts\python.exe'
```

Si todavía no existe el entorno, sigue la [instalación desde un clon](../../../README.md#run-after-cloning). Las imágenes de entrenamiento deben estar en `dataset/` con sus carpetas de etiquetas. El resultado de la auditoría de duplicados ya está en `federated/results/dataset_audit_full.json`.

**Terminal D · Dashboard.** Déjala abierta. Si ya responde el puerto `8773`, abre el navegador directamente.

```powershell
New-Item -ItemType Directory -Path 'servidor/results' -Force | Out-Null
& $py -m federated.monitoring.dashboard_server --results servidor/results --also-results outputs/video-plantvillage --host 127.0.0.1 --port 8773
```

Abre [Experiments](http://127.0.0.1:8773/experiments.html). En **Live dashboard** se ven las granjas, el quórum y las curvas de la ronda RabbitMQ. En **Experiments** cada ficha indica la etapa y va incorporando resultados. Las cifras del test aparecen después de evaluar el modelo que se guardó.

**Broker para los pasos 1, 3 y 6 en Windows.** Abre Docker Desktop y, en cualquier terminal, ejecuta una vez:

```powershell
powershell -ExecutionPolicy Bypass -File .\servidor\operacion\start_broker.ps1
```

Pega estas variables tanto en la terminal del coordinador como en las tres de granja para las pruebas manuales en Windows:

```powershell
$env:RABBITMQ_HOST = '127.0.0.1'
$env:RABBITMQ_PORT = '5673'
$env:RABBITMQ_VHOST = '/'
$env:RABBITMQ_USER = 'guest'
$env:RABBITMQ_PASSWORD = 'guest'
```

## 1. FedAvg y FedProx con tres granjas

**Terminal C · Coordinador.** Ejecuta el comando y espera `Ready farms: 0/3`. El coordinador corre FedAvg y luego FedProx. La opción `--local-epochs 10` fija el valor que hereda cada granja. `--rounds 2` fija dos rondas por método.

```powershell
& $py -m federated.experiments.run_catalog training --manual-farms --federated-only --dirichlet-alpha 0.5 --rounds 2 --local-epochs 10
```

**F1, F2 y F3 · Configuración de la corrida.** Pega primero estas líneas en cada terminal de granja después de que C esté esperando granjas. Repítelas al pasar al experimento de ponderación para tomar la configuración nueva.

```powershell
$active = Get-Content 'servidor/results/live/coordinator.json' -Raw | ConvertFrom-Json
$run = $active.config.output_dir
```

**Ejecuta una línea por granja.** F1 y F3 heredan diez épocas del coordinador. F2 ejecuta doce como ejemplo de un presupuesto distinto. Quita `--local-epochs 12` de F2 para reproducir la corrida del artículo, que mantuvo diez en las tres granjas. El coordinador también imprime las tres órdenes con rutas completas.

```powershell
# F1
& $py -m clientes --farm farm-1 --config "$run/config.json" --partition $active.partition --checkpoint-dir "$run" --keep-waiting
# F2
& $py -m clientes --farm farm-2 --config "$run/config.json" --partition $active.partition --checkpoint-dir "$run" --local-epochs 12 --keep-waiting
# F3
& $py -m clientes --farm farm-3 --config "$run/config.json" --partition $active.partition --checkpoint-dir "$run" --keep-waiting
```

Muestra las granjas en [Live dashboard](http://127.0.0.1:8773/). Al salir `Comparison saved`, detén las tres con `Ctrl+C`. La [ficha de entrenamiento](http://127.0.0.1:8773/experiments.html?id=training) muestra FedAvg, FedProx y la columna **Farm epochs (last round)**.

## 2. CNN centralizada de referencia

**Terminal C.** Entrena una CNN con todas las imágenes del split de entrenamiento del piloto. Este comando usa veinte épocas y el mismo split de 468/195/195 imágenes de las pasadas federadas cortas.

```powershell
& $py -m federated.experiments.run_catalog centralized --epochs 20
```

En la [ficha de entrenamiento](http://127.0.0.1:8773/experiments.html?id=training), **Standalone centralized CNN** indica el progreso y **Centralized CNN results** muestra accuracy y macro-F1. Para reproducir la matriz científica de 150 imágenes de entrenamiento por clase y tres semillas, usa `& $py -m federated.experiments.run_catalog training --full`. Guarda la ruta que imprime ese comando si necesitas sus checkpoints en el paso de PlantDoc.

## 3. Peso por muestra y peso igual por granja

1. Abre la ficha [Sample-weighted vs. equal-client averaging](http://127.0.0.1:8773/experiments.html?id=aggregation).
2. **Terminal C.** Ejecuta el lanzador. Después de preparar los manifiestos imprime tres comandos nuevos para las granjas.

```powershell
& $py -m federated.experiments.run_catalog aggregation --manual-farms --dirichlet-alpha 0.5 --rounds 20 --local-epochs 10
```

**F1, F2 y F3.** Espera `Ready farms: 0/3`, vuelve a cargar `$active` y `$run` como en el paso 1 y pega una línea por terminal. Usa diez épocas en las tres granjas para esta comparación.

```powershell
# F1
& $py -m clientes --farm farm-1 --config "$run/config.json" --partition $active.partition --checkpoint-dir "$run" --local-epochs 10 --keep-waiting
# F2
& $py -m clientes --farm farm-2 --config "$run/config.json" --partition $active.partition --checkpoint-dir "$run" --local-epochs 10 --keep-waiting
# F3
& $py -m clientes --farm farm-3 --config "$run/config.json" --partition $active.partition --checkpoint-dir "$run" --local-epochs 10 --keep-waiting
```

El coordinador ejecuta FedAvg ponderado por muestras y luego FedAvg con igual peso por granja. Cada pasada completa 20 rondas con diez épocas locales por granja. Ambas usan la misma partición y semilla. En **Overview → RabbitMQ training by round** se añade un punto después de cada ronda confirmada. Durante la segunda pasada se dibujan juntas sus métricas de validación en vivo y la curva guardada de la primera pasada. Al aparecer `Comparison saved`, detén las tres granjas con `Ctrl+C`.

En la ficha, lee las dos filas de **Latest run**. En **Research reference** observa que la matriz IID balanceada coincide para ambas reglas y que la diferencia cambia según el esquema no IID. Puedes repetir con `--dirichlet-alpha 0.1` en los pasos 1 y 3. Las órdenes de las granjas reciben la misma partición del coordinador.

## 4. HTTP con coordinador fijo y agregador rotativo

**Terminal C.** Ejecuta el comparador. Este inicia y cierra los tres procesos HTTP de granja de cada arquitectura. El camino fijo usa un coordinador permanente. En el camino rotativo, el lanzador entrega la primera ronda y las granjas se pasan el modelo entre ellas.

```powershell
& $py -m federated.experiments.run_catalog topology --rounds 3 --local-epochs 10 --results outputs/video-plantvillage
```

En la ficha [Fixed vs. rotating HTTP coordinator](http://127.0.0.1:8773/experiments.html?id=topology), revisa los líderes por ronda y `Final tensors equal: True` al terminar. El lanzador usa su configuración HTTP propia. Puedes mantener abierto el dashboard de Windows durante la ejecución.

## 5. Caída de la granja 3 por HTTP

**Terminal C.** El lanzador inicia los procesos HTTP y provoca la respuesta `503` de `farm-3` al recibir la orden de la segunda ronda.

```powershell
& $py -m federated.experiments.run_catalog dropout --rounds 3 --local-epochs 10 --results outputs/video-plantvillage
```

En [HTTP farm dropout](http://127.0.0.1:8773/experiments.html?id=dropout), ambas filas deben mostrar `farm-3`, ronda abortada `2` y última versión guardada `1`. El lanzador guarda logs y el JSON comparativo junto a los artefactos de ambos casos.

## 6. RabbitMQ en Windows y Raspberry Pi

### Windows con las granjas en sus propias terminales

**Terminal C · Preparación.** Ejecuta una vez con el broker iniciado. Abre **Live dashboard** y elige **Live** cuando aparezca.

```powershell
& $py -m federated.data_prep.prepare_data --config servidor/operacion/config-rabbitmq.json --dirichlet-alpha 0.5
& $py -m servidor --algorithm fedavg --dirichlet-alpha 0.5 --rounds 2 --local-epochs 10 --quorum 3
```

**Terminales F1, F2 y F3.** Ejecuta cada línea en su propia terminal cuando C indique que espera granjas. Estas granjas se mantienen abiertas para las pasadas siguientes.

```powershell
# F1
& $py -m clientes --farm farm-1 --dirichlet-alpha 0.5 --keep-waiting
# F2
& $py -m clientes --farm farm-2 --dirichlet-alpha 0.5 --keep-waiting
# F3
& $py -m clientes --farm farm-3 --dirichlet-alpha 0.5 --keep-waiting
```

Espera el JSON final en C. Pulsa `Ctrl+C` en **F3**. Ahora el contador refleja dos granjas activas. Mantén F1 y F2 abiertas y ejecuta estas dos pasadas sucesivas en **C**:

```powershell
# Se guardan dos rondas con las dos granjas invitadas.
& $py -m servidor --algorithm fedavg --dirichlet-alpha 0.5 --rounds 2 --local-epochs 10 --dropout farm-3 --quorum 2

# Con tres respuestas requeridas, vence la espera inicial con dos granjas listas.
& $py -m servidor --algorithm fedavg --dirichlet-alpha 0.5 --rounds 1 --quorum 3 --worker-wait-timeout 25 --local-epochs 10
```

Deja que termine cada línea antes de la siguiente. Observa `partial_quorum` y `Startup timeout: 2/3` en C. Detén F1 y F2 al acabar. Las corridas confirmadas aparecen con nombre fechado en el selector principal. Para guardar ambos casos confirmados juntos en la ficha [RabbitMQ on Windows and Raspberry Pi](http://127.0.0.1:8773/experiments.html?id=rabbitmq), ejecuta el lanzador automático en C:

```powershell
& $py -m federated.experiments.run_catalog rabbitmq --rounds 2 --local-epochs 10
```

### Raspberry Pi con granjas en Windows

**Terminal C · Windows.** Comprueba el broker ya instalado en la Pi. Desde Windows, el lanzador conecta por SSH con `dario`, inicia el coordinador en la Pi y gestiona los procesos de granja en Windows. Introduce la contraseña de SSH cuando se solicite. Antes de comenzar, detén cualquier entrenamiento en la Pi que esté en curso.

```powershell
& $py -m pip install paramiko
Test-NetConnection 192.168.1.25 -Port 5673
& $py -m federated.experiments.run_catalog rabbitmq --pi-host 192.168.1.25 --local-epochs 10
```

Esta opción usa la instalación existente en `/home/dario/farmfl-final`, el acceso SSH de confianza y el archivo de conexiones de la Pi. Si el puerto aparece cerrado y el contenedor existente está detenido, inicia sesión con `ssh dario@192.168.1.25`, ejecuta `sudo docker start farmfl-final-broker` si el contenedor está instalado y repite la comprobación. El lanzador copia los resultados a la ficha en Windows. Verás seis casos, ocho rondas confirmadas y dos timeouts con cero modelos guardados.

## 7. Jerarquía y anillo

**Terminal C.** El lanzador prepara una partición IID y ejecuta ambas simulaciones en la misma PC. La jerarquía agrega en dos niveles; el anillo conserva tres modelos y mezcla estados entre vecinos en memoria.

```powershell
& $py -m federated.experiments.run_catalog simulation --rounds 4 --local-epochs 10
```

En [Hierarchical averaging and directed ring](http://127.0.0.1:8773/experiments.html?id=simulation) aparecen las métricas de ambos y los `12 in-memory exchanges` del anillo. Se muestran dos evaluaciones distintas, un modelo global en la jerarquía y la media de tres modelos en el anillo.

## 8. Evaluación externa con PlantDoc

**Terminal C.** Usa los tres checkpoints centralizados de 150 imágenes por etiqueta guardados en el equipo. Si faltan las fotos de PlantDoc, ejecuta primero la descarga del conjunto de prueba fijado por el proyecto.

```powershell
& $py -m federated.external_validation.download_plantdoc_test
& $py -m federated.experiments.run_catalog plantdoc
```

Si faltan los checkpoints, ejecuta `training --full` como en el paso 2. Cuando termine, copia la ruta que imprimió en `Results:` a `$trainingRun` y evalúa esas tres carpetas:

```powershell
$trainingRun = 'RUTA_IMPRESA_POR_TRAINING_FULL'
$models = 20261108,20261109,20261110 | ForEach-Object { Join-Path $trainingRun "baseline/seed-$_" }
& $py -m federated.experiments.run_catalog plantdoc --plantdoc-models @models
```

En [PlantDoc external evaluation](http://127.0.0.1:8773/experiments.html?id=plantdoc) revisa accuracy top-1, macro-F1, ECE y la fila **Mean**. La evaluación usa 236 imágenes de 27 etiquetas mapeadas y los pesos guardados.

## 9. LeafLab e inferencia en la Raspberry Pi

**Terminal A · Aplicación.** Inicia el servicio con el modelo empaquetado y abre [LeafLab](http://127.0.0.1:8780/). Pulsa **Use sample image** o selecciona `federated/edge/farm_app_web/sample-leaf.jpg`. Luego pulsa **Analyze image**.

```powershell
& $py -m federated.edge.farm_app --port 8780
```

**Terminal C · Medición.** Ejecuta la primera línea para medir la PC, o la segunda para medir la Pi. Mantén A abierta mientras presentas la inferencia web.

```powershell
& $py -m federated.experiments.run_catalog leaflab
& $py -m federated.experiments.run_catalog leaflab --pi-host 192.168.1.25
```

En [LeafLab inference](http://127.0.0.1:8773/experiments.html?id=leaflab) verás el dispositivo, número de inferencias, mediana y p95 de la ejecución. La app muestra la predicción y sus tres puntuaciones. El benchmark mide el procesamiento de la imagen y el modelo en el dispositivo. La subida desde el navegador queda fuera del cronómetro.

## Archivos de salida

Los lanzadores imprimen su carpeta al iniciar. Cada pasada tiene su identificador en `servidor/results/experiment-catalog/`. Los comandos directos `-m servidor` guardan sus corridas en `servidor/results/rabbitmq/`. El [artículo MDPI](../../Informes/informe_final/FINAL_RESULTS_REPORT.pdf) presenta las medidas verificadas, el presupuesto de cada comparación y las limitaciones.
