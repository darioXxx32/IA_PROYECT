# Servidor de entrenamiento federado

Esta carpeta es el punto de entrada del coordinador. La implementación compartida está en `federated/`. RabbitMQ recibe las conexiones de las granjas y entrega mensajes al coordinador. El coordinador elige cuándo empezar, combina los modelos y guarda el resultado. LeafLab se inicia aparte con `python -m federated.edge.farm_app` para analizar fotos con un modelo ya empaquetado.

## Demo en una computadora Windows

Ejecuta los comandos desde la raíz del proyecto. Las configuraciones y los scripts están en [operacion](operacion/README.md). Inicia el broker en el puerto `5673` y, si faltan los manifiestos en `servidor/operacion/results/rabbitmq/data/`, prepáralos.

```powershell
powershell -ExecutionPolicy Bypass -File .\servidor\operacion\start_broker.ps1
& .\venv\Scripts\python.exe -m federated.data_prep.prepare_data --config servidor/operacion/config-rabbitmq.json
```

En la terminal del servidor:

```powershell
$env:RABBITMQ_PORT = '5673'
& .\venv\Scripts\python.exe -m servidor
```

El coordinador muestra `Ready farms: 0/3` y enumera las granjas pendientes. Abre luego tres terminales para las granjas y cambia `--farm` a `farm-1`, `farm-2` y `farm-3`:

```powershell
$env:RABBITMQ_PORT = '5673'
& .\venv\Scripts\python.exe -m clientes --farm farm-1
```

En otra terminal, inicia el monitor y abre [el dashboard del servidor](http://127.0.0.1:8769/):

```powershell
& .\venv\Scripts\python.exe -m federated.monitoring.dashboard_server --results servidor/results --port 8769
```

Por defecto el servidor espera a tres granjas con la partición y arquitectura configuradas hasta que estén listas o pulses `Ctrl+C`. Para acotar esa espera, usa por ejemplo `--worker-wait-timeout 30`. Al reunirlas, envía los pesos de la primera ronda y empieza el plazo de 90 segundos para aceptar sus actualizaciones. Para una corrida de dos granjas, inicia el servidor con `--dropout farm-3 --quorum 2`.

El contador **farms online** se actualiza cada segundo, incluso si el selector tiene un experimento histórico. En RabbitMQ, cada ronda confirmada registra accuracy y pérdida de validación global, accuracy medida sobre el conjunto de entrenamiento de cada granja que respondió y duración de la ronda, incluida la evaluación cuando está disponible. El test global se calcula al final. Si abres los clientes con `--keep-waiting`, puedes mostrar las curvas terminadas y pulsar `Ctrl+C` en una granja para observar cómo cambia el contador de `3/3` a `2/3`.

`servidor/results/rabbitmq/` guarda los JSON, los modelos globales y los checkpoints. `servidor/results/live/` contiene el estado temporal del dashboard. Cada invocación del servidor crea una corrida. Después de guardar el modelo final, el coordinador avisa a sus granjas para que salgan. Para reutilizar una granja en varias corridas, arráncala con `--keep-waiting`. Ejecuta un solo coordinador a la vez por host virtual de RabbitMQ.

### Probar RabbitMQ sin el dataset de hojas

En la raíz del repositorio, con las [dependencias instaladas](../README.md#run-after-cloning) y Docker en ejecución, prepara la configuración con imágenes sintéticas. Hazlo antes de abrir las cuatro terminales de entrenamiento.

```powershell
$py = '.\venv\Scripts\python.exe'
& $py -m federated.experiments.prepare_quickstart
& $py -m federated.data_prep.prepare_data --config outputs/quickstart/config.json
powershell -ExecutionPolicy Bypass -File .\servidor\operacion\start_broker.ps1
```

En cada terminal, desde la raíz, define `$py = '.\venv\Scripts\python.exe'` y `$env:RABBITMQ_PORT = '5673'`. Ejecuta una de las líneas siguientes por terminal.

```powershell
& $py -m clientes --farm farm-1 --config outputs/quickstart/config.json
& $py -m clientes --farm farm-2 --config outputs/quickstart/config.json
& $py -m clientes --farm farm-3 --config outputs/quickstart/config.json
& $py -m servidor --config outputs/quickstart/config.json --rounds 2 --quorum 3 --worker-wait-timeout 60
```

El coordinador guarda dos rondas con tres actualizaciones cada una. El [dashboard](http://127.0.0.1:8769/) las muestra con `--results servidor/results`. Usa los valores resultantes para comprobar mensajes, participación y checkpoints. Las imágenes representan cuadrados de colores.

## Comandos por escenario en una PC

Con el broker y el dashboard abiertos, copia este bloque al comienzo de **cada terminal** de PowerShell. Si ya hay clientes en ejecución, detén cada uno en su terminal antes de volver a iniciarlo con el mismo identificador.

```powershell
# Abre PowerShell en la raíz del repositorio IA_PROYECT.
$env:RABBITMQ_HOST = '127.0.0.1'
$env:RABBITMQ_PORT = '5673'
$py = '.\venv\Scripts\python.exe'
```

### Catálogo de ocho experimentos

La [guía de reproducción por terminal](../documentacion/guia_tecnica/REPRODUCIR_EXPERIMENTOS.md) indica cuándo iniciar el coordinador, las tres granjas, el broker y la app, y qué observar en cada ficha.

Abre [Experiments](http://127.0.0.1:8769/experiments.html) en el dashboard. Cada ficha muestra el comando, el estado de la última corrida, sus métricas y la referencia del estudio. El lanzador guarda cada corrida en su propia carpeta fechada bajo `servidor/results/experiment-catalog/`. Si cambias `--results`, usa la misma ruta para el dashboard y el lanzador.

```powershell
& $py -m federated.experiments.run_catalog training --manual-farms --rounds 2 --local-epochs 3
& $py -m federated.experiments.run_catalog aggregation --manual-farms --rounds 2 --local-epochs 3
& $py -m federated.experiments.run_catalog topology
& $py -m federated.experiments.run_catalog dropout
& $py -m federated.experiments.run_catalog rabbitmq
& $py -m federated.experiments.run_catalog simulation --rounds 4 --local-epochs 1
& $py -m federated.experiments.run_catalog plantdoc
& $py -m federated.experiments.run_catalog leaflab
```

Los comandos `training` y `aggregation` ejecutan pilotos cortos. Puedes añadir `--rounds 5 --local-epochs 3 --dirichlet-alpha 0.1` en ambos. `training --full` reproduce la matriz de tres semillas y 150 imágenes de entrenamiento por etiqueta en α = 0.5. Para `rabbitmq`, inicia antes el broker local con `.\servidor\operacion\start_broker.ps1`. El lanzador abre sus propios procesos de granja y prueba quórum completo y parcial. `leaflab` mide el equipo actual. La app de fotos se inicia en otra terminal con `& $py -m federated.edge.farm_app` y se abre en [LeafLab](http://127.0.0.1:8780/).

Para usar la Raspberry Pi, añade `--pi-host 192.168.1.25` al comando `rabbitmq` o `leaflab`. El primero usa la instalación existente de la Pi y su broker en el puerto `5673`. El segundo ejecuta el benchmark en la Pi y copia las métricas al dashboard local. Ambos necesitan la clave SSH del equipo registrada como confiable y autenticación de `dario`. Instala el cliente SSH de Python en el entorno con `& $py -m pip install paramiko`.

### Ronda completa con FedAvg

Ejecuta una línea por terminal. Las primeras tres son las granjas y la última corresponde al servidor.

```powershell
& $py -m clientes --farm farm-1 --local-epochs 3
& $py -m clientes --farm farm-2 --local-epochs 3
& $py -m clientes --farm farm-3 --local-epochs 3
& $py -m servidor --algorithm fedavg --rounds 2 --local-epochs 3 --quorum 3
```

`--rounds` fija cuántas veces se coordina el entrenamiento. `--local-epochs` en el servidor fija cuántas veces recorre cada granja sus imágenes por ronda. El cliente hereda ese valor si omite su propia opción. Si la indica, usa su propio valor y el resultado guarda las épocas ejecutadas por cada granja aceptada en `accepted_local_epochs`. Para comparar FedAvg con FedProx, conserva las mismas épocas y partición y repite el comando del servidor con `--algorithm fedprox`. Para probar el promedio igual por granja, conserva `--algorithm fedavg` y añade `--aggregation-rule equal_client`.

### Detener una granja con Ctrl+C durante una ronda

Arranca las granjas 1 y 2 con las órdenes anteriores. Arranca la granja 3 con 1000 épocas para tener tiempo de interrumpirla. Usa una ronda y un plazo corto en el servidor.

```powershell
# Terminal de Granja 3
& $py -m clientes --farm farm-3 --local-epochs 1000

# Terminal del servidor
& $py -m servidor --rounds 1 --local-epochs 3 --quorum 3 --timeout 30
```

Cuando la granja 3 muestre `training round=1`, pulsa **Ctrl+C en esa terminal**. Si todavía no había enviado su actualización, el servidor muestra `farm-3 stopped in round 1: no update received` y el panel en vivo pierde una granja activa. Al vencer el plazo, el servidor muestra `received 2; missing updates: farm-3` y esa ronda queda sin checkpoint global. Si la granja ya había enviado su actualización, el coordinador puede contarla en esa ronda. Para volver a operar con el quórum completo, inicia la granja 3 otra vez con tres épocas y lanza una nueva corrida.

### Completar una ronda con dos granjas

Con las granjas 1 y 2 listas, ejecuta en el servidor:

```powershell
& $py -m servidor --rounds 1 --local-epochs 3 --dropout farm-3 --quorum 2
```

El servidor omite a Granja 3 y guarda `partial_quorum` cuando acepta las dos actualizaciones. Para los experimentos de entrenamiento repetido, HTTP fijo y rotativo, y anillo, consulta los [comandos de reproducción](../federated/README.md).

### Cambiar la concentración de Dirichlet desde PowerShell

`--dirichlet-alpha` controla el reparto de etiquetas entre las granjas. Un valor menor tiende a concentrar cada etiqueta en menos granjas. El parámetro proximal de FedProx es `mu` en la configuración y tiene otro propósito. Para comparar el reparto con FedAvg, conserva las mismas rondas, épocas, semillas y conjuntos de imágenes.

Prepara los valores una vez antes de iniciar los procesos:

```powershell
& $py -m federated.data_prep.prepare_data --config servidor/operacion/config-rabbitmq.json --dirichlet-alpha 0.1 0.5 1.0
```

Usa **el mismo valor de `$alpha` en las cuatro terminales**. Pega una línea de ejecución por terminal después de definir la variable en esa terminal:

```powershell
$alpha = '0.1'
# Granja 1
& $py -m clientes --farm farm-1 --dirichlet-alpha $alpha --local-epochs 10
# Granja 2
& $py -m clientes --farm farm-2 --dirichlet-alpha $alpha --local-epochs 10
# Granja 3
& $py -m clientes --farm farm-3 --dirichlet-alpha $alpha --local-epochs 10
# Servidor
& $py -m servidor --algorithm fedavg --dirichlet-alpha $alpha --rounds 15 --local-epochs 10 --quorum 3 --pass-number 1
```

Repite con `$alpha = '0.5'` y `--pass-number 2`, luego con `$alpha = '1.0'` y `--pass-number 3`. Reinicia cada cliente para cambiar su partición. Si omites `--pass-number`, el servidor elige el siguiente número del día. El resultado JSON y el modelo `.pt` comparten el nombre `fedavg-AAAA-MM-DD-pasada-NN-dirichlet_alpha_VALOR-ID`. El identificador final conserva corridas independientes si repites un número de pasada.

Al finalizar, cada granja imprime `FINAL` con su nombre de corrida, rondas aceptadas, épocas acumuladas, última accuracy y pérdida de entrenamiento. El campo `global_model_test_slice` evalúa el modelo **global** final sobre la porción de test asignada a esa granja. El servidor imprime los tres resúmenes y los guarda en el JSON. En el dashboard la corrida aparece por su nombre en el selector.

### Lanzar un algoritmo o una arquitectura directamente

En el dashboard, la opción **Live** aparece en cuanto se inicia el coordinador RabbitMQ. Muestra el algoritmo y la partición antes de la primera ronda. Mientras llegan resultados, el panel muestra validación y rondas confirmadas. Una vez guardados el modelo y su evaluación, aparecen las métricas de test de esa pasada.

Para comparar estos coordinadores RabbitMQ directamente, inicia las tres granjas con `--dirichlet-alpha 0.5 --local-epochs 10`. El último comando ejecuta la referencia FedAvg ponderada por muestras.

```powershell
# FedProx con la misma partición y presupuesto
& $py -m servidor --algorithm fedprox --mu 0.01 --dirichlet-alpha 0.5 --rounds 15 --local-epochs 10 --quorum 3

# FedAvg con el mismo peso para cada granja
& $py -m servidor --algorithm fedavg --aggregation-rule equal_client --dirichlet-alpha 0.5 --rounds 15 --local-epochs 10 --quorum 3

# FedAvg ponderado por muestras
& $py -m servidor --algorithm fedavg --aggregation-rule sample_weighted --dirichlet-alpha 0.5 --rounds 15 --local-epochs 10 --quorum 3
```

Los experimentos HTTP arrancan y cierran sus propios procesos de granja. Ejecútalos desde la raíz y utiliza una carpeta nueva para cada repetición.

```powershell
$stamp = Get-Date -Format 'yyyy-MM-dd-HHmmss'

# Comparar el coordinador HTTP fijo y el agregador HTTP rotativo
& $py -m federated.experiments.run_architecture_comparison --algorithm fedavg --partition dirichlet_alpha_0.5 --output-dir "servidor/results/http-topology-$stamp"

# Comparar ambos caminos cuando farm-3 falla en la ronda 2
& $py -m federated.experiments.run_dropout_comparison --algorithm fedavg --drop-farm farm-3 --drop-on-round 2 --output-dir "servidor/results/http-dropout-$stamp"
```

Ambos comandos HTTP aceptan `--algorithm fedprox`. Para demostrar una caída con RabbitMQ, usa [detener una granja con Ctrl+C](#detener-una-granja-con-ctrlc-durante-una-ronda) o [quórum parcial](#completar-una-ronda-con-dos-granjas). Para la referencia centralizada y la simulación en anillo, consulta los [ejecutores de entrenamiento y simulación](../federated/README.md).

## Ejecutarlo en una Raspberry Pi

Para probar el coordinador en una Raspberry Pi, usa Raspberry Pi OS de 64 bits y crea el entorno de Python en la Pi. La instalación de PyTorch depende de que exista una distribución compatible con el sistema y la versión de Python de la Pi. Consulta la [documentación de Raspberry Pi OS](https://www.raspberrypi.com/documentation/computers/os.html).

1. Copia las carpetas `servidor/`, `clientes/` y el código de `federated/`, incluida su configuración de dependencias. Conserva `servidor/operacion/config-rabbitmq.json` y copia `servidor/operacion/results/rabbitmq/data/` desde el equipo que preparó la partición. Evita copiar el `venv` de Windows.
2. En la máquina que corre el coordinador, coloca las imágenes de `test.json` bajo `dataset/` con las rutas relativas del manifiesto. Cada granja necesita las imágenes que le asigna `partition-dirichlet_alpha_0.5.json` a partir de `train.json`. Mantén una copia idéntica de los manifiestos en los equipos. Preparar los datos por separado a partir de subconjuntos distintos cambiaría los índices.
3. Usa un broker accesible en la red local y crea un usuario dedicado con permisos sobre el host virtual de la demo. Los equipos remotos requieren una cuenta distinta de `guest`. Usa una red local controlada para esta prueba. Consulta la [guía de acceso de RabbitMQ](https://www.rabbitmq.com/docs/access-control).
4. En la Pi, desde la raíz de los archivos copiados, instala las dependencias y arranca el rol que le corresponda:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r federated/requirements.txt
export RABBITMQ_HOST=192.168.1.50
export RABBITMQ_PORT=5672
export RABBITMQ_VHOST=/farmfl
export RABBITMQ_USER=farmfl
read -rsp "RabbitMQ password: " RABBITMQ_PASSWORD
export RABBITMQ_PASSWORD
python -m servidor
```

Sustituye la dirección, el puerto, el host virtual y el usuario por los del broker configurado. Si la Pi hace de granja, usa `python -m clientes --farm farm-1` con el identificador que le corresponda. En el montaje ya verificado, la Pi ejecuta el coordinador y RabbitMQ y la PC ejecuta las tres granjas. La Pi tiene la guía en `~/farmfl-final/DEFENSA.md`. Consulta el [experimento en dos equipos por Wi‑Fi](../federated/results/raspberry-pi-lan/REPORT.md).

Si quieres ejecutar solo LeafLab en la Pi, copia además `federated/results/repeated-seed/centralized-baseline/farm-app-package/`. El servicio de fotos se inicia con `python -m federated.edge.farm_app` y atiende solicitudes HTTP locales sin RabbitMQ.

Al actualizar una instalación anterior de la Pi, copia los paquetes de `federated/` junto con `servidor/` y `clientes/`. Conserva el directorio de resultados y los parámetros de red de tus lanzadores. Si el script del dashboard usa la ruta anterior, actualiza su módulo a `federated.monitoring.dashboard_server`. Para LeafLab, usa `federated.edge.farm_app`.
